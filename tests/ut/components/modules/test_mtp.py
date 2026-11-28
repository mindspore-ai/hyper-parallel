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
from unittest.mock import Mock

import torch
from torch import nn
import yaml

from hyper_parallel.components.modules import MultiTokenPrediction, MTPLayer, MTPProjection, build_mtp
from hyper_parallel.components.modules.module_family import FamilyShardingContext, get_family_build_info
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.family_layout import collect_owned_layouts, validate_owned_layouts
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.components.losses import compute_mtp_loss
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
        for original, copied in zip(self.model.layers, restored.layers):
            self.assertIsNot(original.eh_proj.weight, copied.eh_proj.weight)
            self.assertIs(get_family_build_info(copied.eh_proj).request.target, MTPProjection)
        baseline = self.model(self.hidden, self.tokens, embedding=self.embedding, head=self.head)
        reloaded = restored(self.hidden, self.tokens, embedding=self.embedding, head=self.head)
        for expected, actual in zip(baseline.logits, reloaded.logits):
            torch.testing.assert_close(actual, expected)

    def test_projection_family_owns_only_the_fusion_matrix(self) -> None:
        """The common layer declares fusion layout without claiming decoder or normalization weights."""
        layer = self.model.layers[0]
        context = FamilyShardingContext(("tp", "cp"), {"tp": 2, "cp": 2}, {}, True)
        owned = collect_owned_layouts(layer, context)
        self.assertEqual(set(owned.specs), {"eh_proj"})
        self.assertEqual(owned.owned_names, {"eh_proj.weight"})
        self.assertIs(type(layer.eh_proj), nn.Linear)
        layout = owned.specs["eh_proj"]
        self.assertEqual(layout.params, {"weight": {"tp": Replicate(), "cp": Replicate()}})
        self.assertEqual(layout.in_src, {"input": {"tp": Shard(1), "cp": Shard(1)}})
        self.assertEqual(layout.out_dst, {"output": {"tp": Shard(1), "cp": Shard(1)}})
        validate_owned_layouts(layer, SimpleNamespace(modules=owned.specs), owned, context)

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


class TestMTPProjection(unittest.TestCase):
    """Public projection family retains loaded Linear state and construction metadata."""

    def test_projection_retains_linear_bias_freezing_and_dtype(self) -> None:
        """The projection family shares loaded tensors and preserves optional bias and freezing."""
        for bias in (False, True):
            source = nn.Linear(16, 8, bias=bias, dtype=torch.float64)
            source.weight.requires_grad_(False)
            source._pangu_init_role = "input"
            source.eval()
            reference = copy.deepcopy(source)
            member = MTPProjection(module=source)
            self.assertIs(member, source)
            self.assertIs(type(member), nn.Linear)
            self.assertFalse(member.training)
            self.assertFalse(member.weight.requires_grad)
            self.assertEqual(member.weight.dtype, torch.float64)
            self.assertEqual(member._pangu_init_role, "input")
            self.assertEqual(set(member.state_dict()), set(reference.state_dict()))
            model = nn.Sequential(member)
            prepare_model_components(model, {"tp_size": 2, "cp_size": 1, "ep_size": 1})
            self.assertIs(model[0], source)
            value = torch.randn(2, 3, 16, dtype=torch.float64, requires_grad=True)
            copied = value.detach().clone().requires_grad_()
            actual, expected = member(value), reference(copied)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            actual.sum().backward()
            expected.sum().backward()
            torch.testing.assert_close(value.grad, copied.grad, rtol=0, atol=0)
            if bias:
                torch.testing.assert_close(member.bias.grad, reference.bias.grad, rtol=0, atol=0)
