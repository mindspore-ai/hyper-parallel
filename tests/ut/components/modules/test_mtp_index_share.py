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
"""CPU sparse-attention references for GLM-style repeated MTP IndexShare/KVShare."""

import copy
from contextlib import contextmanager, ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.utils.checkpoint import DefaultDeviceType

from hyper_parallel.core.activation_memory.api import checkpoint as hp_checkpoint
from hyper_parallel.components.modules import DeepseekSparseAttention, MTPLayer, MultiTokenPrediction, build_mtp
from hyper_parallel.components.modules.attention.deepseek_sparse_attention import deepseek_sparse_attention as dsa
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.cp_deepseek_sparse_attention import (
    CPDeepseekSparseAttentionModule,
)


def _config(layer_idx=4, index_topk=2, index_share_for_mtp_iteration=True):
    return SimpleNamespace(
        hidden_size=8, num_attention_heads=2, q_lora_rank=4, kv_lora_rank=4,
        qk_rope_head_dim=2, qk_nope_head_dim=2, v_head_dim=4,
        index_n_heads=2, index_head_dim=4, index_topk=index_topk, num_hidden_layers=4,
        layer_idx=layer_idx, model_type="deepseek_v32", dsa_loss_coeff=0.0,
        index_share_for_mtp_iteration=index_share_for_mtp_iteration, rotary_interleaved=False,
    )


def _rotate(query, key, positions, *, interleaved):
    """Use a differentiable CPU rotation to expose accidental K re-rotation."""
    del interleaved
    if positions is None:
        return query, key
    cosine, sine = positions

    def rotate(value):
        if value is None:
            return None
        left, right = value.chunk(2, dim=-1)
        return value * cosine.unsqueeze(2) + torch.cat((-right, left), -1) * sine.unsqueeze(2)

    return rotate(query), rotate(key)


class _DSADecoder(nn.Module):
    def __init__(
        self, *, cp_rank=None, overlap=False, hp_checkpoint_attention=False, index_topk=2,
        index_share_for_mtp_iteration=True,
    ):
        super().__init__()
        self.hp_checkpoint_attention = hp_checkpoint_attention
        if cp_rank is None:
            self.attn = DeepseekSparseAttention(config=_config(
                index_topk=index_topk,
                index_share_for_mtp_iteration=index_share_for_mtp_iteration,
            ))
        else:
            self.attn = CPDeepseekSparseAttentionModule(
                config=_config(
                    index_topk=index_topk,
                    index_share_for_mtp_iteration=index_share_for_mtp_iteration,
                ),
                kv_cp_size=2, cp_comm_overlap=overlap,
            )
            context = Mock(size=2, rank=cp_rank)
            context.gather_sequence.side_effect = lambda value, dim: (torch.cat((value, value), dim), None)
            context.launch_gather_sequence.side_effect = lambda value, dim: SimpleNamespace(
                wait=lambda: (torch.cat((value, value), dim), None),
            )
            self.attn._cp_context = context

    def forward(self, hidden_states, **kwargs):
        positions = kwargs.get("position_ids")
        if positions is not None:
            angle = positions.float().unsqueeze(-1).expand(-1, -1, 2)
            kwargs["position_embeddings"] = (angle.cos(), angle.sin())
        if self.hp_checkpoint_attention:
            return hp_checkpoint(self.attn, hidden_states, use_reentrant=False, **kwargs)[0]
        return self.attn(hidden_states, **kwargs)[0]


def _select(index_query, _key, _weights, query_ends, key_ends, topk, **_kwargs):
    """Select document-local key zero and the causal rightmost key, padding with -1."""
    routes = []
    q_start = k_start = 0
    for q_end, k_end in zip(query_ends.tolist(), key_ends.tolist()):
        for row in range(q_end - q_start):
            last = row + (k_end - k_start) - (q_end - q_start)
            routes.append([0, last if last > 0 else -1])
        q_start, k_start = q_end, k_end
    indices = torch.tensor(routes, dtype=torch.int32, device=index_query.device).unsqueeze(1)
    return indices[..., :topk], None, None, None


def _attention(query, key, qrope, krope, topk, scale, q_ends, k_ends, **_kwargs):
    """Execute real indexed gather, softmax and V reduction for each packed document."""
    q, k, qr, kr = (value.flatten(0, 1) for value in (query, key, qrope, krope))
    outputs = []
    q_start = k_start = 0
    for q_end, k_end in zip(q_ends.tolist(), k_ends.tolist()):
        for row in range(q_start, q_end):
            indices = topk[row, 0].long()
            indices = indices[indices >= 0]
            if indices.numel() == 0 or bool((indices >= k_end - k_start).any()):
                raise AssertionError("Invalid shared KV coordinates")
            selected_key = k[k_start:k_end][indices]
            selected_rope = kr[k_start:k_end][indices]
            scores = ((q[row] * selected_key).sum(-1) + (qr[row] * selected_rope).sum(-1)) * scale
            outputs.append((scores.softmax(0).unsqueeze(-1) * selected_key).sum(0))
        q_start, k_start = q_end, k_end
    return torch.stack(outputs).reshape_as(query), query.new_zeros(1), query.new_ones(1)


class TestMTPIndexShare(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(DefaultDeviceType.set_device_type, DefaultDeviceType.get_device_type())
        DefaultDeviceType.set_device_type("cpu")
        torch.manual_seed(19)
        self.embedding = nn.Embedding(16, 8)
        self.tokens = torch.tensor([[0, 1, 2, 3, 4, 5, 6]])
        self.hidden = torch.randn(1, 7, 8, requires_grad=True)

    @staticmethod
    def _model(depth=3, **kwargs):
        layers = [MTPLayer(8, _DSADecoder(**kwargs)) for _ in range(depth)]
        return MultiTokenPrediction(layers, index_share_for_mtp_iteration=True)

    @contextmanager
    def _kernels(self):
        with ExitStack() as stack:
            indexer = stack.enter_context(patch.object(dsa, "dsa_indexer", side_effect=_select))
            sparse = stack.enter_context(patch.object(dsa, "dsa_sparse_attention", side_effect=_attention))
            stack.enter_context(patch.object(dsa, "_apply_attention_rope", side_effect=_rotate))
            stack.enter_context(patch.object(dsa, "_apply_index_rope", side_effect=lambda q, k, *_a, **_kw: (q, k)))
            yield indexer, sparse

    def test_consumers_keep_trajectory_routes_and_first_step_kv(self):
        """Changing the query position must not select a later target trajectory."""
        model = self._model()
        attentions = [layer.mtp_block.attn for layer in model.layers]
        with self._kernels() as (indexer, sparse), ExitStack() as stack:
            projections = [
                stack.enter_context(patch.object(attn.linear_qkv, "forward", wraps=attn.linear_qkv.forward))
                for attn in attentions
            ]
            kv_norms = [
                stack.enter_context(patch.object(attn.kv_a_layernorm, "forward", wraps=attn.kv_a_layernorm.forward))
                for attn in attentions
            ]
            result = model(self.hidden, self.tokens, embedding=self.embedding)
            result.hidden_states[-1].square().sum().backward()
        self.assertEqual(indexer.call_count, 1)
        self.assertEqual([norm.call_count for norm in kv_norms], [1, 0, 0])
        self.assertEqual(
            [projection.call_args_list[0].kwargs.get("query_size") for projection in projections],
            [None, 4, 4],
        )
        producer = sparse.call_args_list[0].args
        for step, call in enumerate(sparse.call_args_list):
            consumer = call.args
            self.assertIs(consumer[1], producer[1])
            self.assertIs(consumer[3], producer[3])
            torch.testing.assert_close(consumer[4], producer[4][:6 - step])
            self.assertEqual(consumer[7].tolist(), [6])
        self.assertTrue(all(attn.linear_qkv.weight.grad is not None for attn in attentions))
        self.assertGreater(sum(attn.linear_qkv.weight.grad[:4].abs().sum().item() for attn in attentions[1:]), 0)
        self.assertTrue(torch.isfinite(self.hidden.grad).all())

    def test_packed_rows_stay_on_their_original_trajectory(self):
        """Document prefixes shrink independently while the KV bank stays intact."""
        with self._kernels() as (_, sparse):
            result = self._model(2)(self.hidden, self.tokens, embedding=self.embedding, packed_seq_lengths=(3, 4))
            result.hidden_states[-1].square().sum().backward()
        first, later = (call.args for call in sparse.call_args_list)
        torch.testing.assert_close(later[4], first[4][torch.tensor([0, 2, 3])])
        self.assertEqual(later[6].tolist(), [1, 3])
        self.assertEqual(later[7].tolist(), [2, 5])
        self.assertIs(first[1], later[1])

    def test_checkpoint_matches_outputs_and_every_gradient(self):
        """Shared KV edges must survive producer and consumer checkpoint replay."""
        for packed in (None, (3, 4)):
            with self.subTest(packed=packed), self._kernels():
                model = self._model(2)
                replay = self._model(2)
                replay.load_state_dict(model.state_dict())
                reference_input = self.hidden.detach().clone().requires_grad_()
                replay_input = reference_input.detach().clone().requires_grad_()
                reference_embedding = copy.deepcopy(self.embedding)
                replay_embedding = copy.deepcopy(self.embedding)
                expected = model(reference_input, self.tokens, embedding=reference_embedding,
                                 packed_seq_lengths=packed)
                actual = replay(replay_input, self.tokens, embedding=replay_embedding,
                                packed_seq_lengths=packed, checkpoint_layers=True)
                sum(value.square().sum() for value in expected.hidden_states).backward()
                sum(value.square().sum() for value in actual.hidden_states).backward()
                for left, right in zip(expected.hidden_states, actual.hidden_states):
                    torch.testing.assert_close(left, right)
                torch.testing.assert_close(reference_input.grad, replay_input.grad)
                torch.testing.assert_close(reference_embedding.weight.grad, replay_embedding.weight.grad)
                for (name, left), (_, right) in zip(model.named_parameters(), replay.named_parameters()):
                    torch.testing.assert_close(left.grad, right.grad, msg=name)

    def test_hp_checkpoint_attention_replay_preserves_mtp_state(self):
        """HP replay must retain step-zero KV/Top-K and match every gradient."""
        with self._kernels():
            model = self._model(2)
            replay = MultiTokenPrediction(
                [MTPLayer(8, _DSADecoder(hp_checkpoint_attention=True)) for _ in range(2)],
                index_share_for_mtp_iteration=True,
            )
            replay.load_state_dict(model.state_dict())
            reference_input = self.hidden.detach().clone().requires_grad_()
            replay_input = reference_input.detach().clone().requires_grad_()
            reference_embedding = copy.deepcopy(self.embedding)
            replay_embedding = copy.deepcopy(self.embedding)

            expected = model(reference_input, self.tokens, embedding=reference_embedding)
            actual = replay(replay_input, self.tokens, embedding=replay_embedding)
            sum(value.square().sum() for value in expected.hidden_states).backward()
            sum(value.square().sum() for value in actual.hidden_states).backward()

        for left, right in zip(expected.hidden_states, actual.hidden_states):
            torch.testing.assert_close(left, right)
        torch.testing.assert_close(reference_input.grad, replay_input.grad)
        torch.testing.assert_close(reference_embedding.weight.grad, replay_embedding.weight.grad)
        for (name, left), (_, right) in zip(model.named_parameters(), replay.named_parameters()):
            torch.testing.assert_close(left.grad, right.grad, msg=name)

    def test_hp_checkpoint_around_mtp_rebuilds_forward_local_state(self):
        """Whole-call replay must rebuild sparse or dense producer state."""
        for dense in (False, True):
            with self.subTest(dense=dense), self._kernels(), patch.object(
                dsa,
                "_deepseek_v32_dense_attention",
                side_effect=lambda _module, _index, states, _lengths, **_kwargs:
                    states[0].repeat_interleave(2, dim=-1),
            ):
                model = self._model(2)
                replay = self._model(2)
                replay.load_state_dict(model.state_dict())
                for candidate in (model, replay):
                    for layer in candidate.layers:
                        layer.mtp_block.attn.dsa_dense_warm_up = dense
                reference_input = self.hidden.detach().clone().requires_grad_()
                replay_input = reference_input.detach().clone().requires_grad_()
                reference_embedding = copy.deepcopy(self.embedding)
                replay_embedding = copy.deepcopy(self.embedding)

                expected = model(reference_input, self.tokens, embedding=reference_embedding).hidden_states
                actual = hp_checkpoint(
                    lambda value: replay(value, self.tokens, embedding=replay_embedding).hidden_states,
                    replay_input,
                    use_reentrant=False,
                )
                sum(value.square().sum() for value in expected).backward()
                sum(value.square().sum() for value in actual).backward()

            for left, right in zip(expected, actual):
                torch.testing.assert_close(left, right)
            torch.testing.assert_close(reference_input.grad, replay_input.grad)
            torch.testing.assert_close(reference_embedding.weight.grad, replay_embedding.weight.grad)
            for (name, left), (_, right) in zip(model.named_parameters(), replay.named_parameters()):
                torch.testing.assert_close(left.grad, right.grad, msg=name)

    def test_future_and_other_document_tokens_do_not_change_prediction(self):
        """An MTP trajectory keeps its original context even as its query advances."""
        with self._kernels():
            model = self._model(2)
            expected = model(self.hidden, self.tokens, embedding=self.embedding, packed_seq_lengths=(3, 4))
            changed = self.hidden.detach().clone()
            changed[:, 1:] += 10
            tokens = self.tokens.clone()
            tokens[:, 3:] = 15
            actual = model(changed, tokens, embedding=self.embedding, packed_seq_lengths=(3, 4))
            torch.testing.assert_close(expected.hidden_states[-1][:, 0], actual.hidden_states[-1][:, 0])

    def test_cp_consumers_skip_gather_on_both_ranks(self):
        """Use the real CP operand path with differentiable mocked transport."""
        for rank in (0, 1):
            for overlap in (False, True):
                with self.subTest(rank=rank, overlap=overlap), self._kernels() as (_, sparse):
                    model = self._model(2, cp_rank=rank, overlap=overlap)
                    start = 1 + rank * 6
                    kwargs = [{"position_ids": torch.arange(start + step, start + 6).unsqueeze(0)}
                              for step in range(2)]
                    output = model(self.hidden, self.tokens, embedding=self.embedding, decoder_kwargs=kwargs)
                    output.hidden_states[-1].square().sum().backward()
                    context = model.layers[0].mtp_block.attn._cp_context
                    self.assertEqual(context.launch_gather_sequence.call_count if overlap
                                     else context.gather_sequence.call_count, 3)
                    first, later = (call.args for call in sparse.call_args_list)
                    self.assertIs(first[1], later[1])
                    self.assertEqual(later[7].tolist(), [(rank + 1) * 6])
                    torch.testing.assert_close(later[4], first[4][:5])

    def test_cp_packed_consumers_reuse_step_zero_bank(self):
        """Packed CP documents keep producer key coordinates across MTP steps."""
        for rank in (0, 1):
            with self.subTest(rank=rank), self._kernels() as (_, sparse):
                model = self._model(2, cp_rank=rank)
                hidden = self.hidden[:, :7].detach().clone().requires_grad_()
                tokens = self.tokens[:, :7]
                positions = [
                    torch.arange(rank * 6, rank * 6 + 6).unsqueeze(0),
                    torch.arange(rank * 6 + 1, rank * 6 + 6).unsqueeze(0),
                ]
                output = model(
                    hidden, tokens, embedding=self.embedding,
                    decoder_kwargs=[
                        {"actual_seq_len": [6, 12], "position_ids": positions[0]},
                        {"actual_seq_len": [5, 10], "position_ids": positions[1]},
                    ],
                )
                output.hidden_states[-1].square().sum().backward()
                self.assertEqual(sparse.call_count, 2)
                first, later = (call.args for call in sparse.call_args_list)
                self.assertIs(first[1], later[1])
                torch.testing.assert_close(later[4], first[4][:5])
                self.assertTrue(torch.isfinite(hidden.grad).all())

    def test_unavailable_cp_trajectory_is_rejected(self):
        """Do not silently pick a different producer when query ownership moves."""
        with self._kernels():
            model = self._model(2, cp_rank=1)
            kwargs = [{"position_ids": torch.arange(7, 13).unsqueeze(0)},
                      {"position_ids": torch.arange(6, 11).unsqueeze(0)}]
            with self.assertRaisesRegex(ValueError, "trajectory row"):
                model(self.hidden, self.tokens, embedding=self.embedding, decoder_kwargs=kwargs)

    def test_dense_warmup_and_fresh_forward(self):
        """Warm-up computes each step's KV and never publishes a sparse state."""
        model = self._model(2)
        attentions = [layer.mtp_block.attn for layer in model.layers]
        banks = []

        def dense(_module, _index_states, states, _lengths, **_kwargs):
            banks.append(states[1])
            return states[0].repeat_interleave(2, dim=-1)

        with self._kernels() as (indexer, sparse), patch.object(
            dsa, "_deepseek_v32_dense_attention", side_effect=dense,
        ):
            for attn in attentions:
                attn.dsa_dense_warm_up = True
            model(self.hidden, self.tokens, embedding=self.embedding)
            self.assertEqual(indexer.call_count, 0)
            self.assertEqual(len(banks), 2)
            self.assertIsNot(banks[0], banks[1])
            for attn in attentions:
                attn.dsa_dense_warm_up = False
            for _ in range(2):
                model(self.hidden, self.tokens, embedding=self.embedding)
            self.assertEqual(indexer.call_count, 2)
            self.assertIsNot(sparse.call_args_list[0].args[1], sparse.call_args_list[2].args[1])

    def test_index_share_keeps_independent_mtp_layers(self):
        """IndexShare/KVShare does not tie MTP parameters across iterations."""
        factory = Mock(side_effect=lambda _: MTPLayer(8, _DSADecoder()))
        model = build_mtp(3, layer_factory=factory, index_share_for_mtp_iteration=True)
        self.assertEqual([call.args[0] for call in factory.call_args_list], [0, 1, 2])
        self.assertTrue(all(layer is not model.layers[0] for layer in model.layers[1:]))

    def test_mtp_requires_index_share_at_every_iteration(self):
        """Every MTP DSA iteration participates in the shared-state chain."""
        layers = [
            MTPLayer(8, _DSADecoder()),
            MTPLayer(8, _DSADecoder(index_share_for_mtp_iteration=False)),
        ]
        with self.assertRaisesRegex(ValueError, "DSA attention at every MTP iteration"):
            MultiTokenPrediction(layers, index_share_for_mtp_iteration=True)


if __name__ == "__main__":
    unittest.main()
