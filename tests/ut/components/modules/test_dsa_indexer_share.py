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
"""CPU tests of sharing ownership, invocation isolation and autograd replay."""

from contextlib import contextmanager, ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
from torch import nn
from torch.utils.checkpoint import DefaultDeviceType

from hyper_parallel.core.activation_memory.api import checkpoint
from hyper_parallel.components.modules.attention.deepseek_sparse_attention import (
    deepseek_sparse_attention as impl,
)
from hyper_parallel.components.modules import DeepseekSparseAttention
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.cp_deepseek_sparse_attention import (
    CPDeepseekSparseAttentionModule, CPSparseAttentionSequenceMetadata, _gather_key_banks,
)
from hyper_parallel.components.ops import ops
from hyper_parallel.models.module_build import prepare_model_components


def config(**overrides):
    """Small native dimensions, independent of Transformers or an accelerator."""
    values = {
        "hidden_size": 16, "num_attention_heads": 2, "q_lora_rank": 8, "kv_lora_rank": 8,
        "qk_rope_head_dim": 4, "qk_nope_head_dim": 4, "v_head_dim": 4, "index_n_heads": 2,
        "index_head_dim": 8, "index_topk": 4, "num_hidden_layers": 3,
        "dsa_indexer_types": ["full", "shared", "shared"], "dsa_loss_coeff": 0.3,
        "rotary_interleaved": False, "model_type": "deepseek_v32",
    }
    return SimpleNamespace(**(values | overrides))


def select(query, key, weights, *_args, **_kwargs):
    """CPU selection surrogate; assertions separately inspect the reused selection."""
    indices = torch.arange(4, dtype=torch.int32).expand(query.shape[0] * query.shape[1], 1, 4).clone()
    return indices, query.flatten(0, 1), key.flatten(0, 1), weights.flatten(0, 1)


def sparse(query, key, qrope, krope, indices, scale, *_args, **_kwargs):
    """Differentiable CPU attention with detached teacher statistics."""
    del indices
    qfull, kfull = torch.cat((query, qrope), -1), torch.cat((key, krope), -1)
    scores = torch.einsum("bqhd,bkhd->bhqk", qfull, kfull) * scale
    scores = scores.masked_fill(~torch.ones(scores.shape[-2:], dtype=torch.bool).tril(), -torch.inf)
    output = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), key)
    return output, scores.amax(-1).detach(), torch.ones_like(scores[..., 0]).detach()


def dense(query, key, value, *lengths, scale, need_stats):
    """Dense CPU kernel boundary with real Q/K/V projections."""
    del lengths
    scores = torch.einsum("bqhd,bkhd->bhqk", query, key) * scale
    output = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), value)
    if not need_stats:
        return output, None, None
    return output, scores.amax(-1).detach(), scores.sum(-1).detach()


def sparse_loss(query, key, weights, *args, **_kwargs):
    """Known objective with each served teacher's different magnitude."""
    return args[-1] * (1 + args[0].square().mean()) * sum(t.square().mean() for t in (query, key, weights))


def dense_loss(query, key, weights, *args, loss_coeff, **_kwargs):
    """The same known objective for dense warm-up."""
    if _kwargs["student_lse"] is not None:
        _kwargs["student_lse"](query, key, weights, *args[-2:])
    return loss_coeff * (1 + args[0].square().mean()) * sum(
        tensor.square().mean() for tensor in (query, key, weights)
    )


@contextmanager
def kernels():
    """Mock only unavailable accelerator kernels, retaining projections/autograd."""
    with ExitStack() as stack:
        index = stack.enter_context(patch.object(impl, "dsa_indexer_packed", side_effect=select))
        attention = stack.enter_context(patch.object(impl, "deepseek_sparse_attention_absorbed", side_effect=sparse))
        loss = stack.enter_context(patch.object(impl, "dsa_indexer_kl_packed", side_effect=sparse_loss))
        flash = stack.enter_context(patch.object(impl, "multi_latent_attention_with_stats", side_effect=dense))
        dense_kl = stack.enter_context(patch.object(impl, "dsa_indexer_kl_dense", side_effect=dense_loss))
        yield index, attention, flash, loss, dense_kl


class Stack(nn.Module):
    """Native kwargs loop matching the HF model's sharing transport."""

    def __init__(self, *, mode="served", warmup=False, recompute=False, reentrant=False, roles=None):
        super().__init__()
        options = {} if roles is None else {"dsa_indexer_types": roles, "num_hidden_layers": len(roles)}
        model_config = config(dsa_index_share_loss=mode, dsa_dense_warm_up=warmup, **options)
        self.layers = nn.ModuleList([
            DeepseekSparseAttention(config=model_config, layer_idx=i)
            for i in range(model_config.num_hidden_layers)
        ])
        self.recompute = recompute
        self.reentrant = reentrant

    def forward(self, hidden, **kwargs):
        """Pass each layer the immutable result of the preceding layer."""
        index_state = None
        for layer in self.layers:
            layer_kwargs = {**kwargs, "index_state": index_state}
            if self.recompute:
                result = checkpoint(layer, hidden, use_reentrant=self.reentrant, **layer_kwargs)
            else:
                result = layer(hidden, **layer_kwargs)
            attention, _, index_state = result
            hidden = hidden + attention
        return hidden


class TestIndexerShare(unittest.TestCase):
    """Validate the new behavior without importing NPU kernels."""

    def setUp(self) -> None:
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(DefaultDeviceType.set_device_type, DefaultDeviceType.get_device_type())
        DefaultDeviceType.set_device_type("cpu")
        torch.manual_seed(42)

    def test_native_packed_backends(self) -> None:
        """Real packed kernels preserve the shared student gradients under recomputation."""
        self.addCleanup(ops.set_backends, ops.get_backends())
        for warmup in (False, True):
            with self.subTest(warmup=warmup):
                expected = {("attention", "mla_with_stats", "native"),
                            ("dsa_indexer_kl", "packed_dense_teacher", "native")} if warmup else {
                    ("dsa_indexer", "packed_causal_topk", "native"),
                    ("deepseek_sparse_attention", "absorbed_with_stats", "native"),
                    ("dsa_indexer_kl", "packed_sparse_teacher", "native"),
                }
                reference = Stack(warmup=warmup)
                candidate = Stack(warmup=warmup, recompute=True)
                candidate.load_state_dict(reference.state_dict(), strict=True)
                inputs = torch.randn(1, 4, 16)
                outputs = []
                for model, selections in ((reference, {key: "native" for key, _, _ in expected}), (candidate, {})):
                    ops.set_backends(selections)
                    value = inputs.clone().requires_grad_()
                    result = model(value, actual_seq_len=[2, 4])
                    result.square().mean().backward()
                    hits = {(key, variant, "sdpa" if key == "attention" and not selections else backend)
                            for key, variant, backend in expected}
                    self.assertTrue(hits.issubset(ops.used_backends()), ops.used_backends())
                    gradients = {name: param.grad for name, param in model.named_parameters()}
                    self.assertTrue(any(grad is not None and grad.count_nonzero() for name, grad in gradients.items()
                                        if "indexer" in name))
                    torch.optim.SGD(model.parameters(), lr=.01, foreach=False).step()
                    outputs.append((result, value.grad, gradients, model.state_dict()))
                torch.testing.assert_close(*outputs)

    def test_config_resolves_leaders_and_short_group(self) -> None:
        """Cover periodic configuration, its aliases, and explicit role precedence."""
        cases = (
            (config(num_hidden_layers=5, dsa_indexer_types=None, dsa_index_topk_freq=3), (0, 0, 0, 3, 3)),
            (config(num_hidden_layers=6, dsa_indexer_types=None, index_topk_freq=4, index_skip_topk_offset=3),
             (0, 1, 2, 2, 2, 2)),
            (config(dsa_index_topk_freq=1), (0, 0, 0)),
        )
        for model_config, expected in cases:
            with self.subTest(expected=expected):
                layers = [DeepseekSparseAttention(config=model_config, layer_idx=i) for i in range(len(expected))]
                self.assertEqual(tuple(layer._index_share_leader for layer in layers), expected)
                self.assertEqual([layer.indexer is not None for layer in layers], [
                    i == leader for i, leader in enumerate(expected)
                ])
                self.assertAlmostEqual(layers[-1].aux_loss_coefficient, 0.3 / expected.count(expected[-1]))

    def test_default_and_all_full_keep_independent_indexers(self) -> None:
        """The default mode and an all-Full layout both preserve the two-value return."""
        for roles in (None, ["full", "full"]):
            with self.subTest(roles=roles), kernels() as (index, _, _, loss, _):
                model_config = config(num_hidden_layers=2, dsa_indexer_types=roles)
                hidden = torch.randn(1, 4, 16)
                for i in range(2):
                    layer = DeepseekSparseAttention(config=model_config, layer_idx=i)
                    hidden, _ = layer(hidden)
                self.assertEqual(index.call_count, 2)
                self.assertEqual(loss.call_count, 2)

    def test_shared_configuration_requires_valid_layer_idx(self) -> None:
        """Invalid global layer IDs fail before allocating shared parameters."""
        for layer_idx in (None, -1, 3):
            with self.subTest(layer_idx=layer_idx), self.assertRaisesRegex(ValueError, "global layer_idx"):
                DeepseekSparseAttention(config=config(), layer_idx=layer_idx)

    def test_conversion_uses_source_layer_idx(self) -> None:
        """Conversion retains both source layer identity and the owned projection weights."""
        source = nn.Module()
        source.config = config(layer_idx=2)
        template = DeepseekSparseAttention(config=source.config, layer_idx=0)
        source.q_a_proj = nn.Linear(16, 8, bias=False)
        source.kv_a_proj_with_mqa = nn.Linear(16, 12, bias=False)
        for name in ("q_a_layernorm", "kv_a_layernorm", "q_b_proj", "kv_b_proj", "o_proj", "indexer"):
            setattr(source, name, getattr(template, name))
        source.layer_idx, source.layer_number = 0, 1
        for removed, expected in ((None, 0), ("layer_idx", 1), ("layer_number", 2)):
            with self.subTest(layer_idx=expected):
                if removed is not None:
                    delattr(source, removed)
                converted = DeepseekSparseAttention(module=source, layer_idx=0)
                self.assertEqual(converted.layer_idx, expected)
                self.assertIs(converted.q_b_proj.weight, source.q_b_proj.weight)
                self.assertIs(converted.indexer, source.indexer if expected == 0 else None)

    def test_glm_source_contract_is_rejected(self) -> None:
        """The original GLM decoder requires a different attention return contract."""
        source = nn.Module()
        source.config = config(model_type="glm_moe_dsa")
        with self.assertRaisesRegex(TypeError, "three-value output"):
            DeepseekSparseAttention(module=source)

    def test_full_shared_state_and_kl(self) -> None:
        """Check Top-K reuse, dense warm-up, and the Shared layer's gradient into Full."""
        for mode in ("served", "leader"):
            for warmup in (False, True):
                with self.subTest(mode=mode, warmup=warmup), kernels() as (index, sparse_attn, flash, loss, dense_kl):
                    full, shared = Stack(mode=mode, warmup=warmup).layers[:2]
                    hidden = torch.randn(1, 4, 16)
                    _, _, state = full(hidden, actual_seq_len=[2, 4])
                    output, _, reused = shared(hidden, index_state=state, actual_seq_len=[2, 4])
                    served = mode == "served"
                    self.assertIs(reused, state)
                    self.assertEqual(len(state.projections), 3 if served else 0)
                    self.assertEqual(index.call_count, 0 if warmup else 1)
                    self.assertAlmostEqual(full.aux_loss_coefficient, 0.1 if served else 0.3)
                    self.assertAlmostEqual(shared.aux_loss_coefficient, 0.1 if served else 0.0)
                    if warmup:
                        self.assertIsNone(state.topk)
                        self.assertEqual([call.kwargs["need_stats"] for call in flash.call_args_list], [True, served])
                    else:
                        self.assertFalse(state.topk.requires_grad)
                        self.assertIs(sparse_attn.call_args.args[4], state.topk)
                    self.assertEqual((dense_kl if warmup else loss).call_count, 2 if served else 1)

                    output.square().mean().backward()
                    grad = full.indexer.wk.weight.grad
                    if served:
                        self.assertGreater(grad.abs().sum(), 0)
                    else:
                        self.assertIsNone(grad)

    def test_checkpoint_replays_interleaved_forwards(self) -> None:
        """Compare forward values and all gradients across groups and pending micro-batches."""
        roles = ["full", "shared", "full", "shared", "shared"]
        for mode, reentrant in (("leader", False), ("served", False), ("served", True)):
            for warmup in (False, True):
                with self.subTest(mode=mode, warmup=warmup, reentrant=reentrant), kernels():
                    baseline = Stack(roles=roles, mode=mode, warmup=warmup)
                    candidate = Stack(roles=roles, mode=mode, warmup=warmup, recompute=True, reentrant=reentrant)
                    candidate.load_state_dict(baseline.state_dict())
                    inputs = [torch.randn(1, 4, 16, requires_grad=True) for _ in range(2)]
                    replay_inputs = [value.detach().clone().requires_grad_() for value in inputs]
                    expected = [baseline(value) for value in inputs]
                    actual = [candidate(value) for value in replay_inputs]
                    sum(value.square().mean() for value in expected).backward()
                    sum(value.square().mean() for value in actual).backward()
                    for left, right in zip(expected, actual):
                        torch.testing.assert_close(left, right)
                    for left, right in zip(inputs, replay_inputs):
                        torch.testing.assert_close(left.grad, right.grad)
                    for left, right in zip(baseline.parameters(), candidate.parameters()):
                        torch.testing.assert_close(left.grad, right.grad)

    def test_indexer_exclusion_is_scoped_to_each_checkpoint(self) -> None:
        """Two pending batches need two selections, and both still train the Indexer."""
        for warmup in (False, True):
            with self.subTest(warmup=warmup), kernels() as (index, _, _, _, _):
                layer = DeepseekSparseAttention(
                    config=config(dsa_dense_warm_up=warmup), layer_idx=0, exclude_indexer_recompute=True,
                )
                inputs = [torch.randn(1, 4, 16, requires_grad=True) for _ in range(2)]
                with patch("hyper_parallel.components.ops.impl.dsa._dsa_dense.dsa_dense_indexer_lse",
                           return_value=(torch.zeros(1), torch.ones(1))) as stats:
                    outputs = [checkpoint(layer, value, use_reentrant=False)[0] for value in inputs]
                    sum(output.square().mean() for output in outputs).backward()
                self.assertEqual(index.call_count, 0 if warmup else 2)
                self.assertEqual(stats.call_count, 2 if warmup else 0)
                self.assertIsNotNone(layer.indexer.wq_b.weight.grad)
                self.assertIsNotNone(layer.indexer.wk.weight.grad)

    def test_shared_rejects_missing_state_and_stage_mismatch(self) -> None:
        """Catch absent producer state and mixed sparse/dense execution."""
        full, shared = Stack().layers[:2]
        hidden = torch.randn(1, 4, 16)
        with kernels():
            with self.assertRaisesRegex(ValueError, "requires state from Full layer 0"):
                shared(hidden)
            _, _, state = full(hidden)
            shared.dsa_dense_warm_up = True
            with self.assertRaisesRegex(ValueError, "matching stage"):
                shared(hidden, index_state=state)

    def test_cp_promotion_keeps_indexer_ownership(self) -> None:
        """Deferred promotion retains Full and Shared parameter ownership and KL scales."""
        for layer_idx in (0, 1):
            with self.subTest(layer_idx=layer_idx):
                source = DeepseekSparseAttention(config=config(), layer_idx=layer_idx, kv_cp_size=2)
                promoted, _ = prepare_model_components(source, {"cp_size": 2})
                self.assertIsInstance(promoted, CPDeepseekSparseAttentionModule)
                self.assertEqual(promoted.layer_idx, layer_idx)
                self.assertEqual(promoted.aux_loss_coefficient, source.aux_loss_coefficient)
                self.assertEqual(promoted.indexer is not None, layer_idx == 0)
                self.assertEqual(dict(source.named_parameters()).keys(), dict(promoted.named_parameters()).keys())
                for name, parameter in promoted.named_parameters():
                    self.assertIs(parameter, dict(source.named_parameters())[name])

    def test_cp_shared_gathers_only_main_banks(self) -> None:
        """Shared layers exchange both main KV banks and reuse the gathered Indexer key."""
        for leader in (True, False):
            for overlap in (True, False):
                with self.subTest(leader=leader, overlap=overlap):
                    context = MagicMock()
                    tensors = tuple(torch.randn(1, 4, 2, 8, requires_grad=True) for _ in range(7))
                    index_states = tensors[:3] if leader else ()
                    metadata = CPSparseAttentionSequenceMetadata(6, torch.tensor([4]), torch.tensor([6]))
                    context.gather_sequence.side_effect = lambda x, dim: (torch.cat((x, x), dim=dim), None)

                    def launch(x, dim):
                        receipt = MagicMock()
                        receipt.wait.return_value = (torch.cat((x, x), dim=dim), None)
                        return receipt

                    context.launch_gather_sequence.side_effect = launch
                    ready_index, attention = _gather_key_banks(context, overlap, index_states, tensors[3:], metadata)
                    calls = context.launch_gather_sequence if overlap else context.gather_sequence
                    self.assertEqual(calls.call_count, 3 if leader else 2)
                    self.assertEqual(attention[1].shape[1], 6)
                    self.assertEqual(attention[3].shape[1], 6)
                    self.assertIs(attention[0], tensors[3])
                    self.assertEqual(len(ready_index), 3 if leader else 0)
                    (attention[1].sum() + attention[3].sum()).backward()
                    self.assertIsNotNone(tensors[4].grad)
                    self.assertIsNotNone(tensors[6].grad)

    def test_planned_cp_shared_skips_indexer_exchange(self) -> None:
        """Prepared CP routes still exchange only main banks for a Shared layer."""
        module = CPDeepseekSparseAttentionModule(
            config=config(), layer_idx=1, kv_cp_size=2, cp_comm_overlap=True,
            main_kv_comm="all_to_all_v", index_k_comm="all_to_all_v",
            indexer_load_balance="greedy", indexer_balance_block_size=4,
        )
        metadata = CPSparseAttentionSequenceMetadata(
            4, torch.tensor([4]), torch.tensor([4]), batch_plan=object(),
        )
        hidden = torch.randn(1, 4, 16, requires_grad=True)
        inputs = module.prepare_attention_inputs(hidden, None, metadata, use_dense=False)
        self.assertEqual(inputs.index_states, ())
        main = (inputs.attention_states[1], inputs.attention_states[3])
        pending = SimpleNamespace(wait=lambda: main)
        with patch.object(module, "_launch_main_banks", return_value=pending) as launch_main, \
                patch.object(module, "_launch_worker_inputs") as launch_worker, \
                patch.object(module, "_launch_index_bank") as launch_index:
            ready = module.exchange_attention(inputs)
        launch_main.assert_called_once()
        launch_worker.assert_not_called()
        launch_index.assert_not_called()
        self.assertEqual(ready.index_states, ())
        (ready.attention_states[1].sum() + ready.attention_states[3].sum()).backward()
        self.assertIsNotNone(module.linear_qkv.weight.grad)
        self.assertIsNone(module.indexer)
