# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""MTP fusion, causal training, weight sharing and adapter contracts."""

from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn
import yaml

from hyper_parallel.components.modules import (
    MultiTokenPrediction, MTPLayer, MTPLayerOutput, build_mtp, mtp_sequence, prepare_mtp_inputs,
)
from hyper_parallel.components.losses import compute_mtp_loss
from hyper_parallel.data.text.text_transform import PlaintextTransform
from hyper_parallel.trainer.config.resolver import resolve_config


class TinyCausalDecoder(nn.Module):
    """Small actual attention block to test causality and gradient propagation."""

    def __init__(self, hidden_size: int = 4) -> None:
        """Create learnable QKV and output projections."""
        super().__init__()
        self.projection = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.output = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, states: torch.Tensor, *, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Use causal attention; optionally exercise model-owned position metadata."""
        if position_ids is not None:
            if position_ids.shape != states.shape[:2]:
                raise ValueError("position_ids must match the current depth")
            states = states + position_ids.unsqueeze(-1).to(states) * 0.01
        query, key, value = self.projection(states).chunk(3, dim=-1)
        scores = (query @ key.transpose(-1, -2)) / query.shape[-1] ** 0.5
        future_mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=states.device).triu(1)
        attention = scores.masked_fill(future_mask, float("-inf")).softmax(-1) @ value
        return states + self.output(attention)


def _build_configured_mtp(mtp_num_layers: int | None = None) -> MultiTokenPrediction | None:
    """Exercise a model-owned YAML target using the public depth factory."""
    return build_mtp(
        mtp_num_layers, layer_factory=lambda _: MTPLayer(4, TinyCausalDecoder()),
    )


class TestMTP(unittest.TestCase):
    """Test behavior rather than only the module wiring."""

    def setUp(self) -> None:
        """Build two independent MTP depths and shared model parameters."""
        torch.manual_seed(42)
        self.embedding = nn.Embedding(13, 4)
        self.head = nn.Linear(4, 13, bias=False)
        self.model = MultiTokenPrediction([MTPLayer(4, TinyCausalDecoder()) for _ in range(2)])
        self.tokens = torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])
        self.hidden = torch.randn(2, 5, 4, requires_grad=True)

    def test_embedding_first_and_projection_conversion(self) -> None:
        """Swapping input blocks requires swapping weight columns, not norm roles."""
        layer = MTPLayer(2, nn.Identity(), norm_factory=lambda _: nn.Identity())
        with torch.no_grad():
            layer.eh_proj.weight.copy_(torch.tensor([[1., 2., 10., 20.], [3., 4., 30., 40.]]))
        hidden = torch.tensor([[[1., 2.]]])
        embedding = torch.tensor([[[3., 4.]]])
        torch.testing.assert_close(layer(hidden, embedding), torch.tensor([[[61., 135.]]]))
        swapped_weight = torch.cat(layer.eh_proj.weight.chunk(2, dim=1)[::-1], dim=1)
        converted = torch.cat((hidden, embedding), dim=-1) @ swapped_weight.T
        torch.testing.assert_close(layer(hidden, embedding), converted)

    def test_depths_use_future_ground_truth(self) -> None:
        """Depth 1 uses t[i+1], depth 2 uses t[i+2], without generated tokens."""
        observed = []
        handle = self.embedding.register_forward_pre_hook(lambda _, args: observed.append(args[0].clone()))
        try:
            output = self.model(self.hidden, self.tokens, embedding=self.embedding, head=self.head)
        finally:
            handle.remove()
        torch.testing.assert_close(observed[0], self.tokens[:, 1:])
        torch.testing.assert_close(observed[1], self.tokens[:, 2:])
        self.assertEqual([tuple(x.shape) for x in output.logits], [(2, 4, 13), (2, 3, 13)])

    def test_window_end_loss_and_gradients(self) -> None:
        """
        Feature: Teacher forcing over an S+1 data window
        Description: Compare aligned targets from the plaintext transform with the shrinking objective.
        Expectation: Every depth keeps its last EOS label and produces identical loss and gradients.
        """
        tokenizer = SimpleNamespace(encode=Mock(return_value=list(range(4))), eos_token_id=4)
        row = PlaintextTransform(tokenizer, max_seq_len=4)({"text": "sample"})[0]
        ids, labels = row["input_ids"][None], row["labels"][None]
        prepared = prepare_mtp_inputs(ids, num_depths=3, position_ids=ids, next_token_labels=labels,
                                      token_mask=torch.ones_like(ids, dtype=torch.bool))
        logits = [torch.randn(1, 4, 5, requires_grad=True) for _ in range(3)]
        short = [value[:, :-depth] for depth, value in enumerate(logits, 1)]
        for depth, targets in enumerate(prepared.targets, 1):
            torch.testing.assert_close(targets[:, :-depth], labels[:, depth:])
            self.assertEqual(targets[0, -depth - 1].item(), 4)
        for mode in ("sequence", "valid_tokens"):
            fixed = compute_mtp_loss(logits, labels, normalization=mode, per_depth_targets=prepared.targets)
            expected = compute_mtp_loss(short, labels, normalization=mode)
            torch.testing.assert_close(fixed, expected)
            torch.testing.assert_close(torch.autograd.grad(fixed, logits), torch.autograd.grad(expected, logits))

    def test_prompt_mask_preserves_conditioning(self) -> None:
        """
        Feature: Separate supervision and physical token masks
        Description: Shift prompt and response tokens over two packed documents.
        Expectation: Only supervised targets in the same document contribute to CE.
        """
        ids = torch.arange(6)[None]
        mask = torch.tensor([[0., 0., 1., 0., 1., 1.]])
        prepared = prepare_mtp_inputs(ids, num_depths=2, position_ids=ids, next_token_labels=ids + 1,
                                      loss_mask=mask, document_ends=(3, 6))
        self.assertEqual(prepared.input_ids[0].tolist(), [[1, 2, 0, 4, 5, 0]])
        self.assertEqual(prepared.targets[0].tolist(), [[-100, -100, -100, 5, 6, -100]])
        self.assertEqual(prepared.targets[1].tolist(), [[-100, -100, -100, 6, -100, -100]])
        with self.assertRaisesRegex(ValueError, "loss_mask"):
            prepare_mtp_inputs(ids, num_depths=2, position_ids=ids, loss_mask=mask)

    def test_fixed_length_packed_fields(self) -> None:
        """
        Feature: Packed MTP fields
        Description: Shift two prediction steps across documents with padding.
        Expectation: Conditioning and supervision stop at padding and document boundaries.
        """
        tokens = torch.arange(7).unsqueeze(0)
        prepared = prepare_mtp_inputs(
            tokens, num_depths=2, position_ids=torch.tensor([[0, 1, 2, 0, 1, 2, 3]]),
            next_token_labels=tokens + 1, document_ends=(3, 7), token_mask=tokens < 6, ignore_index=-1,
        )
        first, second = prepared.decoder_kwargs
        self.assertEqual(prepared.input_ids[0].tolist(), [[1, 2, 0, 4, 5, 0, 0]])
        self.assertEqual(prepared.targets[0].tolist(), [[2, -1, -1, 5, -1, -1, -1]])
        self.assertEqual(first["position_ids"].tolist(), [[1, 2, 0, 1, 2, 0, 0]])
        self.assertEqual(first["sequence_ids"].tolist(), [[0, 0, 0, 1, 1, 1, 1]])
        self.assertEqual(prepared.input_ids[1].tolist(), [[2, 0, 0, 5, 0, 0, 0]])
        self.assertEqual(prepared.targets[1].tolist(), [[-1] * 7])
        self.assertEqual(second["token_mask"].tolist(), [[True, False, False, True, False, False, False]])
        self.assertEqual(second["actual_seq_len"], (3, 7))

    def test_cp_halo_batches_depths_and_peers(self) -> None:
        """
        Feature: Batched CP halo exchange for aligned MTP inputs
        Description: Place the final target's validity bit beyond the immediate neighbor.
        Expectation: A single exchange transfers the fields from both required peers.
        """
        group, request = Mock(), Mock()
        sequence = mtp_sequence(context={"cp_size": 3})
        binding = Mock()
        binding.mesh_binding.mesh_context.cp_size = 3
        binding.mesh_binding.axis_mesh.return_value.get_group.return_value = group
        sequence.bind_parallel(binding)
        binding.mesh_binding.axis_mesh.assert_called_once_with("cp")
        tokens = torch.tensor([[0, 1], [6, 7]])
        receive_buffers = {}
        exchange = Mock(return_value=[request])

        def receive(_op: object, buffer: torch.Tensor, peer: int, borrowed_group: Mock) -> torch.Tensor:
            """Record halo destinations by peer until the shared request completes."""
            self.assertIs(borrowed_group, group)
            receive_buffers[peer] = buffer
            return buffer

        def complete() -> None:
            """Populate the two neighboring shards at wait time."""
            receive_buffers[7].copy_(torch.tensor([[[2, 2, 3, 1], [3, 3, 4, 1]], [[8, 0, 9, 1], [9, 1, 10, 1]]]))
            receive_buffers[9].copy_(torch.tensor([[[4, 4, 5, 0]], [[10, 2, 11, 1]]]))

        request.wait.side_effect = complete
        with patch.multiple("torch.distributed", get_rank=Mock(return_value=0), get_world_size=Mock(return_value=3),
                            get_global_rank=Mock(side_effect=[7, 9]), P2POp=receive, batch_isend_irecv=exchange):
            prepared = sequence(
                tokens, position_ids=tokens, num_depths=2, next_token_labels=tokens + 1,
                token_mask=torch.ones_like(tokens, dtype=torch.bool), document_ends=(6, 8, 12),
            )
        exchange.assert_called_once()
        request.wait.assert_called_once_with()
        self.assertEqual(prepared.input_ids[0].tolist(), [[1, 2], [7, 0]])
        self.assertEqual(prepared.input_ids[1].tolist(), [[2, 3], [0, 0]])
        self.assertEqual(prepared.targets[1].tolist(), [[3, -100], [-100, -100]])
        self.assertEqual(prepared.decoder_kwargs[0]["token_mask"].tolist(), [[True, True], [True, False]])

    def test_prepared_ids_keep_full_length_without_sharing(self) -> None:
        """
        Feature: Aligned inputs without index sharing
        Description: Compare fixed-length predictions with the shrinking loop.
        Expectation: Each step preserves the input shape and matches the original valid positions.
        """
        prepared = prepare_mtp_inputs(self.tokens, position_ids=self.tokens, num_depths=2)
        self.assertEqual(prepared.targets, ())
        fixed = self.model(self.hidden, prepared.input_ids, embedding=self.embedding)
        original = self.model(self.hidden, self.tokens, embedding=self.embedding)
        for depth, states in enumerate(fixed.hidden_states, 1):
            self.assertEqual(states.shape, self.hidden.shape)
            torch.testing.assert_close(states[:, :-depth], original.hidden_states[depth - 1])

    def test_uses_post_normalized_state_for_next_depth(self) -> None:
        """A changed post_norm scale propagates to the next depth's input."""
        with torch.no_grad():
            self.model.layers[0].post_norm.weight.copy_(torch.tensor([0.5, 1., 2., 3.]))
        observed = []
        handle = self.model.layers[1].register_forward_pre_hook(lambda _, args: observed.append(args[0]))
        try:
            output = self.model(self.hidden, self.tokens, embedding=self.embedding)
        finally:
            handle.remove()
        torch.testing.assert_close(observed[0], output.hidden_states[0][:, :-1])

    def test_future_tokens_cannot_leak_into_earlier_prediction(self) -> None:
        """Perturb the last token and trunk position without changing earlier logits."""
        baseline = self.model(self.hidden, self.tokens, embedding=self.embedding, head=self.head)
        tokens = self.tokens.clone()
        tokens[:, -1] = 12
        hidden = self.hidden.detach().clone()
        hidden[:, -1] += 100
        changed = self.model(hidden, tokens, embedding=self.embedding, head=self.head)
        for original, modified in zip(baseline.logits, changed.logits):
            torch.testing.assert_close(original[:, :-1], modified[:, :-1])

    def test_shared_head_embedding_and_trunk_receive_gradients(self) -> None:
        """All objectives update the actual shared parameters, not detached copies."""
        output = self.model(self.hidden, self.tokens, embedding=self.embedding, head=self.head)
        labels = (self.tokens + 1) % 13
        loss = compute_mtp_loss(output.logits, labels)
        loss.backward()
        for tensor in [self.hidden, self.embedding.weight, self.head.weight, *self.model.parameters()]:
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)
        registered = {id(param) for param in self.model.parameters()}
        self.assertNotIn(id(self.embedding.weight), registered)
        self.assertNotIn(id(self.head.weight), registered)

    def test_hidden_only_path_matches_shared_head_path(self) -> None:
        """An adapter may compute chunk loss without materializing logits here."""
        hidden_output = self.model(self.hidden, self.tokens, embedding=self.embedding)
        full_output = self.model(self.hidden, self.tokens, embedding=self.embedding, head=self.head)
        self.assertEqual(hidden_output.logits, ())
        for states, logits in zip(hidden_output.hidden_states, full_output.logits):
            torch.testing.assert_close(self.head(states), logits)

    def test_per_depth_position_metadata(self) -> None:
        """Do not reuse an unsliced S-position tensor for the shorter depths."""
        kwargs = [{"position_ids": torch.arange(5)[k:].expand(2, -1)} for k in (1, 2)]
        output = self.model(self.hidden, self.tokens, embedding=self.embedding, decoder_kwargs=kwargs)
        self.assertEqual(output.hidden_states[-1].shape, (2, 3, 4))

    def test_layer_norms_and_depth_parameters_are_independent(self) -> None:
        """Only the externally supplied embedding/head should be shared."""
        first, second = self.model.layers
        self.assertIsNot(first.enorm.weight, first.hnorm.weight)
        self.assertIsNot(first.hnorm.weight, first.post_norm.weight)
        self.assertIsNot(first.eh_proj.weight, second.eh_proj.weight)

    def test_checkpoint_roundtrip(self) -> None:
        """Standalone MTP state dict reload preserves the prediction."""
        restored = copy.deepcopy(self.model)
        restored.load_state_dict(self.model.state_dict())
        baseline = self.model(self.hidden, self.tokens, embedding=self.embedding, head=self.head)
        reloaded = restored(self.hidden, self.tokens, embedding=self.embedding, head=self.head)
        for expected, actual in zip(baseline.logits, reloaded.logits):
            torch.testing.assert_close(actual, expected)

    def test_decoder_state_requires_explicit_output(self) -> None:
        """
        Feature: Model-owned prediction state
        Description: Return an ordinary attention tuple, then a stateful layer followed by a tensor-only layer.
        Expectation: Ambiguous tuples are rejected and ordinary outputs clear previous state.
        """
        layer = self.model.layers[0]
        with patch.object(layer.mtp_block, "forward", return_value=(self.hidden, None)):
            with self.assertRaisesRegex(TypeError, "MTPLayerOutput"):
                layer(self.hidden, self.hidden)
        layers = [nn.Identity() for _ in range(3)]
        with patch.object(layers[0], "forward", return_value=MTPLayerOutput(self.hidden, None)):
            with self.assertRaisesRegex(ValueError, "fixed-length"):
                MultiTokenPrediction(layers[:1])(self.hidden, self.tokens, embedding=self.embedding)
        state = object()
        with patch.object(layers[0], "forward", return_value=MTPLayerOutput(self.hidden, state)), \
                patch.object(layers[1], "forward", return_value=self.hidden) as second, \
                patch.object(layers[2], "forward", return_value=self.hidden) as third:
            MultiTokenPrediction(layers, state_starts=(0,))(self.hidden, (self.tokens,) * 3, embedding=self.embedding)
            self.assertEqual(second.call_args.kwargs, {"mtp_state": state, "mtp_step": 1})
            self.assertEqual(third.call_args.kwargs, {"mtp_state": None, "mtp_step": 2})

    def test_explicit_state_for_plain_decoder(self) -> None:
        """A decoder without an attention member receives the first step and each reset explicitly."""
        calls = []

        class Decoder(nn.Module):
            """A minimal stateful adapter without DSA dependencies."""

            def forward(self, hidden, embeddings, *, mtp_state, mtp_step):
                """Record the group-local input and publish this step."""
                calls.append((mtp_step, mtp_state))
                return MTPLayerOutput(hidden + embeddings, mtp_step)

        model = build_mtp(3, layer_factory=lambda _: Decoder(), mtp_share_parameters=True, state_starts=(0, 2))
        model(self.hidden, (self.tokens,) * 3, embedding=self.embedding)
        self.assertEqual(calls, [(0, None), (1, 0), (2, None)])
        for starts in ((1,), (0, 0), (0, 3), (0, True), (0, 2, 1)):
            with self.subTest(starts=starts), self.assertRaisesRegex(ValueError, "state_starts"):
                MultiTokenPrediction([Decoder()], mtp_num_layers=3, mtp_share_parameters=True, state_starts=starts)

    def test_invalid_prepared_inputs(self) -> None:
        """
        Feature: MTP input validation
        Description: Supply inconsistent depths, misaligned tokens, external state and an invalid mask.
        Expectation: Each invalid input raises a descriptive error before the decoder runs.
        """
        prepared = prepare_mtp_inputs(self.tokens, num_depths=2, position_ids=self.tokens)
        with self.assertRaisesRegex(ValueError, "already supplies"):
            self.model(self.hidden, prepared, embedding=self.embedding, decoder_kwargs=[{}, {}])
        with self.assertRaisesRegex(ValueError, "one input tensor"):
            self.model(self.hidden, (self.tokens,), embedding=self.embedding)
        with self.assertRaisesRegex(ValueError, "aligned"):
            self.model(self.hidden, (self.tokens, self.tokens[:, 1:]), embedding=self.embedding)
        with self.assertRaisesRegex(ValueError, "mtp_state"):
            self.model(self.hidden, (self.tokens,) * 2, embedding=self.embedding,
                       decoder_kwargs=[{}, {"mtp_state": object()}])
        with self.assertRaisesRegex(ValueError, "token_mask"):
            prepare_mtp_inputs(self.tokens, num_depths=2, position_ids=self.tokens, token_mask=self.tokens)

    def test_invalid_inputs(self) -> None:
        """Reject incompatible depth, shape and metadata before running decoders."""
        with self.assertRaisesRegex(ValueError, "at least one"):
            MultiTokenPrediction([])
        for hidden_size in (0, -1, True, 2.5):
            with self.subTest(hidden_size=hidden_size), self.assertRaises(ValueError):
                MTPLayer(hidden_size, nn.Identity())
        for eps in (0., -1., float("nan"), float("inf")):
            with self.subTest(eps=eps), self.assertRaisesRegex(ValueError, "positive and finite"):
                MTPLayer(4, nn.Identity(), rms_norm_eps=eps)
        with self.assertRaisesRegex(ValueError, "identical shapes"):
            self.model.layers[0](self.hidden, self.hidden[:, :-1])
        with self.assertRaisesRegex(ValueError, "aligned"):
            self.model(self.hidden, self.tokens[:, :-1], embedding=self.embedding)
        with self.assertRaisesRegex(ValueError, "greater than"):
            self.model(self.hidden[:, :2], self.tokens[:, :2], embedding=self.embedding)
        with self.assertRaisesRegex(ValueError, "one mapping"):
            self.model(self.hidden, self.tokens, embedding=self.embedding, decoder_kwargs=[{}])


class TestMTPConfiguration(unittest.TestCase):
    """Check YAML depth selection and unchanged layer-list construction."""

    def test_yaml_depth_controls_predictions_and_gradients(self) -> None:
        """Resolve the actual model target, then train the configured MTP depths."""
        for depth in (1, 2):
            with self.subTest(depth=depth):
                config = resolve_config(yaml.safe_load(f"""
model:
  _target_: {__name__}._build_configured_mtp
  mtp_num_layers: {depth}
optimizer:
  _target_: torch.optim.AdamW
  lr: 0.001
"""))
                mtp = config.model.build()
                self.assertEqual(len(mtp.layers), depth)
                tokens = torch.tensor([[0, 1, 2, 3, 4]])
                hidden = torch.randn(1, 5, 4, requires_grad=True)
                embedding, head = nn.Embedding(13, 4), nn.Linear(4, 13, bias=False)
                output = mtp(hidden, tokens, embedding=embedding, head=head)
                self.assertEqual([value.shape[1] for value in output.logits], list(range(4, 4 - depth, -1)))
                compute_mtp_loss(output.logits, tokens + 1).backward()
                for parameter in [hidden, *embedding.parameters(), *head.parameters(), *mtp.parameters()]:
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                if depth == 2:
                    self.assertIsNot(
                        mtp.layers[0].mtp_block.projection.weight, mtp.layers[1].mtp_block.projection.weight,
                    )

    def test_disabled_depth_does_not_construct_layers(self) -> None:
        """Omitted, null and zero YAML values disable MTP without allocating layers."""
        for field in ("", "  mtp_num_layers: null", "  mtp_num_layers: 0"):
            with self.subTest(field=field):
                config = resolve_config(yaml.safe_load(
                    f"model:\n  _target_: {__name__}._build_configured_mtp\n{field}\n"
                    "optimizer:\n  _target_: torch.optim.AdamW\n  lr: 0.001\n"
                ))
                self.assertIsNone(config.model.build())
        factory = Mock(side_effect=AssertionError("disabled MTP must not build layers"))
        self.assertIsNone(build_mtp(layer_factory=factory))
        self.assertIsNone(build_mtp(0, layer_factory=factory))
        factory.assert_not_called()

    def test_factory_matches_explicit_layer_list(self) -> None:
        """The count factory preserves parameter names and numerical behavior."""
        layers = [MTPLayer(4, TinyCausalDecoder()) for _ in range(2)]
        explicit = MultiTokenPrediction(layers)
        factory = Mock(side_effect=lambda depth: copy.deepcopy(layers[depth]))
        configured = build_mtp(2, layer_factory=factory)
        self.assertEqual([call.args[0] for call in factory.call_args_list], [0, 1])
        self.assertEqual(explicit.state_dict().keys(), configured.state_dict().keys())
        hidden, tokens = torch.randn(1, 5, 4), torch.tensor([[0, 1, 2, 3, 4]])
        embedding = nn.Embedding(13, 4)
        expected = explicit(hidden, tokens, embedding=embedding)
        actual = configured(hidden, tokens, embedding=embedding)
        for got, want in zip(actual.hidden_states, expected.hidden_states):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_invalid_depth_rejected_before_layer_creation(self) -> None:
        """Negative, bool and noninteger depths are configuration errors."""
        factory = Mock()
        for depth in (-1, True, False, 1.5, "2"):
            with self.subTest(depth=depth), self.assertRaisesRegex(ValueError, "mtp_num_layers"):
                build_mtp(depth, layer_factory=factory)
        factory.assert_not_called()

    def test_recurrent_parameters_match_sum_of_untied_gradients(self) -> None:
        """
        Feature: Recurrent MTP parameters
        Description: Compare one layer used three times with three identical copies and reload its weights.
        Expectation: Outputs match and each tied gradient equals the sum over independent layers.
        """
        factory = Mock(side_effect=lambda _: MTPLayer(4, TinyCausalDecoder()))
        tied = build_mtp(3, layer_factory=factory, mtp_share_parameters=True)
        factory.assert_called_once_with(0)
        self.assertEqual((len(tied.layers), tied.mtp_num_layers), (1, 3))
        self.assertTrue(all(name.startswith("layers.0.") for name in tied.state_dict()))
        untied = MultiTokenPrediction([copy.deepcopy(tied.layers[0]) for _ in range(3)])
        restored = build_mtp(3, layer_factory=factory, mtp_share_parameters=True)
        restored.load_state_dict(tied.state_dict(), strict=True)
        hidden, tokens = torch.randn(1, 6, 4), torch.arange(6)[None]
        embedding = nn.Embedding(8, 4)
        outputs = [model(hidden, tokens, embedding=embedding).hidden_states for model in (tied, untied, restored)]
        self.assertEqual([h.shape[1] for h in outputs[0]], [5, 4, 3])
        torch.testing.assert_close(outputs[0], outputs[1])
        torch.testing.assert_close(outputs[0], outputs[2])
        for states in outputs[:2]:
            sum(value.sum() for value in states).backward()
        for name, param in tied.layers[0].named_parameters():
            expected = sum(dict(layer.named_parameters())[name].grad for layer in untied.layers)
            torch.testing.assert_close(param.grad, expected, msg=name)
        with self.assertRaisesRegex(ValueError, "mtp_share_parameters"):
            build_mtp(3, layer_factory=factory, mtp_share_parameters=1)
        with self.assertRaisesRegex(ValueError, "greater than"):
            tied(hidden[:, :3], tokens[:, :3], embedding=embedding)
