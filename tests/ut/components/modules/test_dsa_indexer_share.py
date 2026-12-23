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
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
from torch import nn
from torch.utils.checkpoint import DefaultDeviceType

from hyper_parallel.core.activation_memory.api import checkpoint, checkpoint_wrapper
from hyper_parallel.components.modules.attention.deepseek_sparse_attention import (
    deepseek_sparse_attention as impl,
)
from hyper_parallel.components.modules import (
    DeepseekSparseAttention, MTPLayer, MTPLayerOutput, mtp_sequence, prepare_mtp_inputs,
)
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.cp_deepseek_sparse_attention import (
    CPDeepseekSparseAttentionModule, CPSparseAttentionSequenceMetadata, _gather_key_banks,
)
from hyper_parallel.components.modules.linear.linear_family import replace_mxfp8_linear
from hyper_parallel.components.ops import ops
from hyper_parallel.components.quantization.functional.base_linear_func import LinearStrategy
from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.dsa_mtp import build_dsa_mtp
from hyper_parallel.models.module_build import prepare_model_components


def config(**overrides: object) -> SimpleNamespace:
    """Small native dimensions, independent of Transformers or an accelerator."""
    values = {
        "hidden_size": 16, "num_attention_heads": 2, "q_lora_rank": 8, "kv_lora_rank": 8,
        "qk_rope_head_dim": 4, "qk_nope_head_dim": 4, "v_head_dim": 4, "index_n_heads": 2,
        "index_head_dim": 8, "index_topk": 4, "num_hidden_layers": 3,
        "dsa_indexer_types": ["full", "shared", "shared"], "dsa_loss_coeff": 0.3,
        "rotary_interleaved": False, "model_type": "deepseek_v32",
    }
    return SimpleNamespace(**(values | overrides))


def select(query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor,
           *_args: object, **_kwargs: object) -> tuple[torch.Tensor, ...]:
    """CPU selection surrogate; assertions separately inspect the reused selection."""
    indices = torch.arange(4, dtype=torch.int32).expand(query.shape[0] * query.shape[1], 1, 4).clone()
    return indices, query.flatten(0, 1), key.flatten(0, 1), weights.flatten(0, 1)


def sparse(query: torch.Tensor, key: torch.Tensor, qrope: torch.Tensor, krope: torch.Tensor,
           indices: torch.Tensor, scale: float, *_args: object, **_kwargs: object) -> tuple[torch.Tensor, ...]:
    """Differentiable CPU attention with detached teacher statistics."""
    del indices
    qfull, kfull = torch.cat((query, qrope), -1), torch.cat((key, krope), -1)
    scores = torch.einsum("bqhd,bkhd->bhqk", qfull, kfull) * scale
    scores = scores.masked_fill(~torch.ones(scores.shape[-2:], dtype=torch.bool).tril(), -torch.inf)
    output = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), key)
    return output, scores.amax(-1).detach(), torch.ones_like(scores[..., 0]).detach()


def dense(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *lengths: tuple,
          scale: float, need_stats: bool) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Dense CPU kernel boundary with real Q/K/V projections."""
    del lengths
    scores = torch.einsum("bqhd,bkhd->bhqk", query, key) * scale
    output = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), value)
    if not need_stats:
        return output, None, None
    return output, scores.amax(-1).detach(), scores.sum(-1).detach()


def sparse_loss(query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor,
                *args: torch.Tensor, **_kwargs: object) -> torch.Tensor:
    """Known objective with each served teacher's different magnitude."""
    return args[-1] * (1 + args[0].square().mean()) * sum(t.square().mean() for t in (query, key, weights))


def dense_loss(query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor,
               *args: torch.Tensor, loss_coeff: float, **_kwargs: object) -> torch.Tensor:
    """The same known objective for dense warm-up."""
    if _kwargs["student_lse"] is not None:
        _kwargs["student_lse"](query, key, weights, *args[-2:])
    return loss_coeff * (1 + args[0].square().mean()) * sum(
        tensor.square().mean() for tensor in (query, key, weights)
    )


@contextmanager
def kernels() -> Iterator[tuple[MagicMock, ...]]:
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

    def forward(self, hidden: torch.Tensor, **kwargs: object) -> torch.Tensor:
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


class PredictionDecoder(nn.Module):
    """Propagate the attention state across the model-owned decoder boundary."""

    def __init__(self, step: int, model_config: SimpleNamespace) -> None:
        super().__init__()
        self.attn = DeepseekSparseAttention(config=model_config, layer_idx=step)

    def forward(self, hidden: torch.Tensor, *, mtp_state: impl.IndexShareState | None = None,
                mtp_step: int | None = None, **kwargs: object) -> torch.Tensor | MTPLayerOutput:
        """Map the decoder's opaque prediction state to the DSA call."""
        output, _, *state = self.attn(hidden, index_state=mtp_state, index_step=mtp_step, **kwargs)
        return MTPLayerOutput(hidden + output, state[0]) if state else hidden + output


def prediction_layer(step: int, options: SimpleNamespace) -> MTPLayer:
    """Construct the model-owned decoder from the adapter's attention options."""
    return MTPLayer(16, PredictionDecoder(step, options))


def prediction_attention(options: SimpleNamespace, **kwargs: object) -> nn.ModuleList:
    """Isolate actual attention members for projection and communication checks."""
    return build_dsa_mtp(
        options, layer_factory=lambda i, cfg: DeepseekSparseAttention(config=cfg, layer_idx=i, **kwargs),
    ).layers


class TestIndexerShare(unittest.TestCase):
    """Validate the new behavior without importing NPU kernels."""

    def setUp(self) -> None:
        """Isolate RNG and checkpoint defaults from other tests."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(DefaultDeviceType.set_device_type, DefaultDeviceType.get_device_type())
        DefaultDeviceType.set_device_type("cpu")
        torch.manual_seed(42)

    def test_native_packed_backends(self) -> None:
        """
        Feature: Native packed DSA kernels
        Description: Compare ordinary execution with activation checkpoint replay.
        Expectation: Both paths preserve the shared student's parameter gradients and updates.
        """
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
                torch.testing.assert_close(outputs[0], outputs[1])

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
        """
        Feature: CP exchange of shared Indexer keys
        Description: Compare synchronous and overlapped gathers in Full and Shared layers.
        Expectation: Shared layers gather both main KV banks and reuse the Indexer key.
        """
        for leader in (True, False):
            for overlap in (True, False):
                with self.subTest(leader=leader, overlap=overlap):
                    context = MagicMock()
                    tensors = tuple(torch.randn(1, 4, 2, 8, requires_grad=True) for _ in range(7))
                    index_states = tensors[:3] if leader else ()
                    metadata = CPSparseAttentionSequenceMetadata(6, torch.tensor([4]), torch.tensor([6]))
                    context.gather_sequence.side_effect = lambda x, dim: (torch.cat((x, x), dim=dim), None)

                    def launch(x: torch.Tensor, dim: int) -> MagicMock:
                        """Emulate a pending gather over two identical shards."""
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

    def test_mtp_reuses_post_gather_banks_and_only_projects_query(self) -> None:
        """
        Feature: MTP sharing after CP gather
        Description: Backpropagate a consumer loss through the shared Top-K and KV bank.
        Expectation: Only the producer projects KV and the consumer still receives query gradients.
        """
        model_config = config(mtp_num_layers=2, index_share_for_mtp_iteration=True, attention_bias=True)
        producer, consumer = prediction_attention(model_config, kv_cp_size=2)
        producer, consumer = [prepare_model_components(m, {"cp_size": 2})[0] for m in (producer, consumer)]
        context = MagicMock(size=2, rank=1)
        context.gather_sequence.side_effect = lambda value, dim: (torch.cat((value, value), dim), None)
        producer._cp_context = consumer._cp_context = context
        hidden = torch.randn(1, 4, 16)
        with kernels() as (index, attention, _, loss, _):
            _, _, state = producer(hidden, actual_seq_len=[3, 8])
            output, _, returned = consumer(hidden, actual_seq_len=[3, 8], index_state=state)
            output.sum().backward()
        self.assertEqual((context.gather_sequence.call_count, index.call_count, loss.call_count), (3, 1, 1))
        self.assertIs(returned, state)
        self.assertEqual(state.leader, 0)
        self.assertEqual(state.kv_bank[0].shape[1], 5)
        self.assertIs(attention.call_args.args[1], state.kv_bank[0])
        self.assertIs(attention.call_args.args[3], state.kv_bank[1])
        self.assertIs(attention.call_args.args[4], state.topk)
        self.assertIsNone(consumer.kv_a_layernorm.weight.grad)
        rows = consumer.q_lora_rank
        for layer, has_kv_grad in ((producer, True), (consumer, False)):
            gradient = layer.linear_qkv.weight.grad
            self.assertEqual(bool(gradient[rows:].count_nonzero()), has_kv_grad)
        self.assertGreater(consumer.linear_qkv.weight.grad[:rows].norm().item(), 0)

    def test_replaced_latent_projection_preserves_shared_kv(self) -> None:
        """
        Feature: Low-precision replacement for a KV-sharing decoder
        Description: Bind a CPU strategy through the real Linear replacement entry point.
        Expectation: The replaced projection runs normally and the consumer uses only its query rows.
        """
        options = config(mtp_num_layers=2, mtp_dsa_indexer_types=["full", "shared"], mtp_share_parameters=True,
                         mtp_share_kv_cache=True, attention_bias=True)
        layer = prediction_attention(options)[0]
        hidden = torch.randn(1, 4, 16)
        strategy = MagicMock(spec=LinearStrategy)
        strategy.forward.side_effect = lambda _, inputs, weight: inputs @ weight.T
        original = layer.linear_qkv
        with kernels(), torch.no_grad():
            _, _, state = layer(hidden)
            expected, _, _ = layer(hidden, index_state=state, index_step=1)
            factory = "hyper_parallel.components.modules.linear.linear_family.build_linear_strategy"
            with patch(factory, return_value=strategy):
                layer.linear_qkv = replace_mxfp8_linear(module=original, module_fqn="mtp.linear_qkv", context={})
            self.assertIs(layer.linear_qkv.weight, original.weight)
            actual, _, returned = layer(hidden, index_state=state, index_step=1)
            self.assertIs(returned.kv_bank, state.kv_bank)
            strategy.forward.assert_called_once()
            torch.testing.assert_close(actual, expected)

    def test_prediction_stack_through_model_facade(self) -> None:
        """Materialize the default norms and run a tied group with framework-owned sequence metadata."""
        options = config(model_type="test_dsa_prediction", architectures=["PredictionModel"],
                         mtp_num_layers=2, mtp_dsa_indexer_types=["full", "shared"],
                         mtp_share_parameters=True, mtp_share_kv_cache=True)

        def factory(settings, *, context):
            """Assemble the adapter through the ordinary model factory contract."""
            return nn.ModuleDict({
                "sequence": mtp_sequence(context=context),
                "mtp": build_dsa_mtp(settings, layer_factory=prediction_layer),
                "embedding": nn.Embedding(16, 16),
            })

        spec = ModelAdapterSpec("PredictionModel", options.model_type)
        with patch("hyper_parallel.models._transformers.auto_model._current_device", return_value=torch.device("cpu")):
            model = HyperAutoModelForCausalLM.from_config(
                options, model_factory=factory, model_spec=spec, torch_dtype=torch.float32,
            )
        layer = model.mtp.layers[0]
        for norm in (layer.enorm, layer.hnorm, layer.post_norm):
            torch.testing.assert_close(norm.weight, torch.ones_like(norm.weight))
        ids = torch.arange(8)[None]
        batch = model.sequence(ids, position_ids=ids, num_depths=2, document_ends=(3, 8))
        self.addCleanup(ops.set_backends, ops.get_backends())
        ops.set_backends(dict.fromkeys(("rms_norm", "dsa_indexer", "deepseek_sparse_attention", "dsa_indexer_kl"),
                                       "native"))
        result = model.mtp(model.embedding(ids), batch, embedding=model.embedding)
        result.hidden_states[-1].sum().backward()
        self.assertTrue(torch.isfinite(model.embedding.weight.grad).all())
        self.assertGreater(layer.mtp_block.attn.indexer.wk.weight.grad.norm().item(), 0)

    def test_mtp_config_is_scoped_to_prediction_layers(self) -> None:
        """Changing the prediction schedule must not alter the trunk's parameters or layer numbering."""
        options = config(num_nextn_predict_layers=2, mtp_dsa_indexer_types=["full", "shared"],
                         mtp_share_parameters=True, mtp_share_kv_cache=True)
        factory = MagicMock(side_effect=prediction_layer)
        model = build_dsa_mtp(options, layer_factory=factory)
        self.assertEqual((model.mtp_num_layers, len(model.layers), model.state_starts), (2, 1, (0,)))
        factory.assert_called_once()
        self.assertEqual(factory.call_args.args[0], 0)
        self.assertEqual(options.num_hidden_layers, 3)
        self.assertEqual(options.dsa_indexer_types, ["full", "shared", "shared"])
        self.assertFalse(hasattr(options, "dsa_index_share_kv"))
        options.mtp_dsa_indexer_types = ["invalid"]
        self.assertIsNone(DeepseekSparseAttention(config=options, layer_idx=2).indexer)
        with self.assertRaisesRegex(ValueError, "mtp_dsa_indexer_types"):
            build_dsa_mtp(options, layer_factory=factory)
        factory.assert_called_once()

    def test_masked_teacher_kl_matches_trimmed_queries(self) -> None:
        """
        Feature: Per-teacher query validity under dense and sparse Indexer KL
        Description: Compare a padded two-step group with a reference that trims each teacher independently.
        Expectation: Each teacher uses its own denominator and invalid queries never train the shared student.
        """
        self.addCleanup(ops.set_backends, ops.get_backends())
        ops.set_backends(dict.fromkeys(("rope", "rms_norm", "dsa_indexer", "deepseek_sparse_attention",
                                        "dsa_indexer_kl", "attention"), "native"))
        hidden = torch.randn(1, 6, 16)
        ids = torch.arange(6)[None]
        prepared = prepare_mtp_inputs(ids, num_depths=2, position_ids=ids, token_mask=ids < 5)
        for dense_stage in (False, True):
            options = config(mtp_num_layers=2, mtp_share_parameters=True, mtp_share_kv_cache=True,
                             mtp_dsa_indexer_types=["full", "shared"], dsa_dense_warm_up=dense_stage)
            layer = prediction_attention(options)[0]

            def gradients(valid_masks: tuple[torch.Tensor | None, ...], length: int) -> tuple[torch.Tensor, ...]:
                """Run the two attention calls with explicit per-teacher masks."""
                loss, state = 0, None
                for index, mask in enumerate(valid_masks):
                    output, _, state = layer(hidden[:, :length], token_mask=mask, index_state=state, index_step=index)
                    loss = loss + output.sum()
                return torch.autograd.grad(loss, tuple(layer.indexer.parameters()))

            masks = tuple(step["token_mask"] for step in prepared.decoder_kwargs)
            with self.subTest(dense=dense_stage):
                actual = gradients(masks, 6)
                first = gradients((None,), 4)
                second = gradients((None,), 3)
                expected = tuple(a + b for a, b in zip(first, second))
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
                self.assertGreater(sum(g.abs().sum() for g in actual), 0)
                empty = gradients((ids < 0, ids < 0), 6)
                self.assertTrue(all(g.count_nonzero() == 0 for g in empty))

    def test_mtp_dense_warmup_and_stage_change(self) -> None:
        """
        Feature: MTP dense warm-up
        Description: Switch the second prediction step to sparse attention after a dense pass.
        Expectation: Both dense indexers train and the sparse step rejects the stale state.
        """
        first, second = prediction_attention(config(mtp_num_layers=2, index_share_for_mtp_iteration=True))
        first.dsa_dense_warm_up = second.dsa_dense_warm_up = True
        hidden = torch.randn(1, 4, 16)
        with kernels() as (index, _, flash, _, loss):
            _, _, state = first(hidden)
            _, _, returned = second(hidden, index_state=state)
            self.assertIs(returned, state)
            self.assertIsNone(state.kv_bank)
            self.assertEqual((index.call_count, flash.call_count, loss.call_count), (0, 2, 2))
            second.dsa_dense_warm_up = False
            with self.assertRaisesRegex(ValueError, "matching stage"):
                second(hidden, index_state=state)
            with self.assertRaisesRegex(ValueError, "Full layer 0"):
                second(hidden)

    def test_mtp_recompute_keeps_step_zero_gradients(self) -> None:
        """
        Feature: MTP checkpoint replay
        Description: Compare two independent three-step forwards with and without recomputation.
        Expectation: Recomputation preserves input and parameter gradients across all steps.
        """
        model = build_dsa_mtp(config(mtp_num_layers=3, index_share_for_mtp_iteration=True),
                              layer_factory=prediction_layer)
        embedding = nn.Embedding(8, 16)
        inputs = [torch.randn(1, 6, 16, requires_grad=True) for _ in range(2)]
        tokens = torch.arange(6).unsqueeze(0)
        prepared = prepare_mtp_inputs(tokens, num_depths=3, position_ids=tokens)
        results = []
        for recompute in (False, True):
            if recompute:
                model.layers = nn.ModuleList(checkpoint_wrapper(layer) for layer in model.layers)
            with kernels() as (index, attention, *_):
                states = [
                    model(hidden, prepared.input_ids, embedding=embedding,
                          decoder_kwargs=prepared.decoder_kwargs).hidden_states
                    for hidden in inputs
                ]
                self.assertEqual(index.call_count, 2)
                banks = [call.args[1] for call in attention.call_args_list]
                self.assertEqual(len(banks), 6)
                self.assertIsNot(banks[0], banks[3])
                for step, bank in enumerate(banks):
                    self.assertIs(bank, banks[step // 3 * 3])
                gradients = torch.autograd.grad(
                    sum(output[-1].sum() for output in states),
                    (*inputs, embedding.weight, *model.parameters()), allow_unused=True,
                )
                results.append((states, gradients))
        torch.testing.assert_close(results[0], results[1])

    def test_mtp_starts_each_group_without_previous_state(self) -> None:
        """
        Feature: Logical prediction groups across physical layers
        Description: Observe decoder inputs across two adjacent Full steps and a final Shared step.
        Expectation: Only consumers receive state, including when the same decoder runs every step.
        """
        tokens = torch.arange(8)[None]
        prepared = prepare_mtp_inputs(tokens, position_ids=tokens, num_depths=5)
        hidden, embedding = torch.randn(1, 8, 16), nn.Embedding(8, 16)
        for tied in (False, True):
            options = config(mtp_num_layers=5, mtp_share_parameters=tied,
                             mtp_dsa_indexer_types=["full", "shared", "full", "full", "shared"])
            model = build_dsa_mtp(options, layer_factory=prediction_layer)
            observed = []

            def record(decoder: nn.Module, _args: tuple, kwargs: dict) -> None:
                """Observe the actual state crossing the decoder boundary."""
                state = kwargs["mtp_state"]
                observed.append((kwargs["mtp_step"], decoder.attn.layer_idx, state.leader if state else None))

            for layer in model.layers:
                layer.mtp_block.register_forward_pre_hook(record, with_kwargs=True)
            with self.subTest(tied=tied), kernels():
                actual = model(hidden, prepared, embedding=embedding)
                expected = [(i, 0 if tied else i, owner) for i, owner in enumerate((None, 0, None, None, 3))]
                self.assertEqual(observed, expected)
                original = model(
                    hidden, prepared.input_ids, embedding=embedding, decoder_kwargs=prepared.decoder_kwargs,
                )
                torch.testing.assert_close(actual.hidden_states, original.hidden_states)
                self.assertEqual(observed, expected * 2)
                with self.assertRaisesRegex(ValueError, "fixed-length"):
                    model(hidden, tokens, embedding=embedding)
                self.assertEqual(observed, expected * 2)

    def test_mtp_groups_and_recurrent_replay(self) -> None:
        """
        Feature: MTP group changes during checkpoint replay
        Description: Interleave two forwards with group sizes two and three and compare replay gradients.
        Expectation: Each group reuses its own selection and scales KL by the actual group size.
        """
        roles = ["full", "shared", "full", "shared", "shared"]
        tokens = torch.arange(6)[None]
        prepared = prepare_mtp_inputs(tokens, num_depths=5, position_ids=tokens)
        embedding = nn.Embedding(8, 16)
        hidden = [torch.randn(1, 6, 16, requires_grad=True) for _ in range(2)]
        for tied, kv in ((False, False), (True, False), (True, True)):
            options = config(mtp_num_layers=5, mtp_dsa_indexer_types=roles, mtp_share_parameters=tied,
                             mtp_share_kv_cache=kv)
            model = build_dsa_mtp(options, layer_factory=prediction_layer)
            self.assertEqual([layer.mtp_block.attn.indexer is not None for layer in model.layers],
                             [True] if tied else [True, False, True, False, False])
            results = []
            for replay in (False, True):
                if replay:
                    model.layers = nn.ModuleList(checkpoint_wrapper(layer) for layer in model.layers)
                with self.subTest(tied=tied, kv=kv, replay=replay), kernels() as (index, attention, _, loss, _):
                    states = [model(h, prepared.input_ids, embedding=embedding,
                                    decoder_kwargs=prepared.decoder_kwargs).hidden_states for h in hidden]
                    self._check_prediction_groups(index, attention, loss, kv)
                    gradients = torch.autograd.grad(sum(group[-1].sum() for group in states),
                                                    (*hidden, embedding.weight, *model.parameters()))
                    results.append((states, gradients))
            if len(results) == 2:
                torch.testing.assert_close(results[0], results[1])

    def _check_prediction_groups(self, index: MagicMock, attention: MagicMock, loss: MagicMock, kv: bool) -> None:
        """Check two independent forwards with two Full steps and unequal group sizes."""
        self.assertEqual(index.call_count, 4)
        self.assertEqual(len({id(call.args[4]) for call in attention.call_args_list}), 4)
        self.assertEqual(len({id(call.args[1]) for call in attention.call_args_list}), 4 if kv else 10)
        for i, call in enumerate(attention.call_args_list):
            leader = (i // 5) * 5 + (0 if i % 5 < 2 else 2)
            self.assertIs(call.args[4], attention.call_args_list[leader].args[4])
            self.assertAlmostEqual(loss.call_args_list[i].args[-1], 0.3 / (2 if i % 5 < 2 else 3))

    def test_mtp_topk_only_gathers_current_kv_and_validates_owner(self) -> None:
        """
        Feature: MTP Top-K reuse with independent KV
        Description: Run two groups on simulated CP shards and pass stale or mismatched state.
        Expectation: Shared steps gather their own KV and reject state from a different group or layout.
        """
        options = config(mtp_num_layers=4, mtp_dsa_indexer_types=["full", "shared", "full", "shared"],
                         dsa_index_share_loss="leader")
        layers = prediction_attention(options, context={"cp_size": 2}, kv_cp_size=2)
        context = MagicMock(size=2, rank=1)
        context.gather_sequence.side_effect = lambda value, dim: (torch.cat((value, value), dim), None)
        for layer in layers:
            layer._cp_context = context
        hidden = torch.randn(1, 4, 16)
        with kernels() as (index, attention, _, loss, _):
            _, _, first = layers[0](hidden)
            output, _, state = layers[1](hidden, index_state=first)
            output.sum().backward()
            self.assertIs(state, first)
            self.assertIsNone(first.kv_bank)
            self.assertEqual((context.gather_sequence.call_count, index.call_count, loss.call_count), (5, 1, 1))
            self.assertIsNot(attention.call_args.args[1], attention.call_args_list[0].args[1])
            self.assertIs(attention.call_args.args[4], first.topk)
            self.assertIsNone(layers[0].kv_a_layernorm.weight.grad)
            self.assertGreater(layers[1].kv_a_layernorm.weight.grad.norm(), 0)
            with self.assertRaisesRegex(ValueError, "Full layer 2"):
                layers[3](hidden, index_state=first)
            with self.assertRaisesRegex(ValueError, "document lengths"):
                layers[1](hidden, index_state=first, actual_seq_len=(3, 8))
            _, _, second = layers[2](hidden, index_state=first)
            self.assertEqual(second.leader, 2)
            self.assertIsNot(first, second)

    def test_mtp_explicit_warmup_serves_dense_teachers(self) -> None:
        """
        Feature: Dense warm-up with recurrent MTP
        Description: Share student projections and KV between two dense attention calls.
        Expectation: Two teachers train one student without running Top-K selection.
        """
        options = config(mtp_num_layers=2, mtp_dsa_indexer_types=["full", "shared"], mtp_share_parameters=True,
                         mtp_share_kv_cache=True, dsa_dense_warm_up=True)
        layer = prediction_attention(options)[0]
        hidden = torch.randn(1, 4, 16)
        with kernels() as (index, _, flash, _, loss):
            _, _, state = layer(hidden)
            output, _, returned = layer(hidden, index_state=state, index_step=1)
            output.sum().backward()
            self.assertIs(returned, state)
            self.assertIsNone(state.topk)
            self.assertEqual((index.call_count, flash.call_count, loss.call_count), (0, 2, 2))
            self.assertEqual(loss.call_args.args[0].data_ptr(), loss.call_args_list[0].args[0].data_ptr())
            self.assertGreater(layer.indexer.wk.weight.grad.norm(), 0)

    def test_mtp_role_configuration(self) -> None:
        """
        Feature: MTP role validation
        Description: Build invalid and all-Full schedules under a backbone with shared roles.
        Expectation: Invalid schedules fail and independent steps keep the ordinary two-value result.
        """
        invalid = (
            {"mtp_dsa_indexer_types": []}, {"mtp_dsa_indexer_types": ["shared", "full"]},
            {"mtp_dsa_indexer_types": ["full", "unknown"]}, {"mtp_dsa_indexer_types": ["full"]},
            {"mtp_share_kv_cache": True}, {"mtp_share_kv_cache": 1}, {"mtp_share_parameters": "yes"},
            {"mtp_dsa_indexer_types": ["full", "shared"], "mtp_share_kv_cache": True},
            {"mtp_dsa_indexer_types": ["full", "full"], "mtp_share_parameters": True, "mtp_share_kv_cache": True},
        )
        for settings in invalid:
            with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, "mtp_"):
                prediction_attention(config(mtp_num_layers=2, **settings))
        for roles in (None, ["full", "full"]):
            options = config(mtp_num_layers=2, mtp_dsa_indexer_types=roles)
            with kernels() as (index, *_):
                for layer in prediction_attention(options):
                    self.assertEqual(len(layer(torch.randn(1, 4, 16))), 2)
                self.assertEqual(index.call_count, 2)

    def test_mtp_legacy_switch_overrides(self) -> None:
        """
        Feature: Legacy MTP IndexShare compatibility
        Description: Set the old switch with a KV opt-out or a new all-Full schedule.
        Expectation: KV can be recomputed and the explicit schedule takes precedence.
        """
        hidden = torch.randn(1, 4, 16)
        options = config(mtp_num_layers=2, index_share_for_mtp_iteration=True, mtp_share_kv_cache=False)
        with kernels() as (index, attention, *_):
            first, second = prediction_attention(options)
            _, _, state = first(hidden)
            self.assertIsNone(state.kv_bank)
            self.assertIsNotNone(second.indexer)
            second(hidden, index_state=state)
            self.assertEqual(index.call_count, 1)
            self.assertIsNot(attention.call_args.args[1], attention.call_args_list[0].args[1])
        options = config(mtp_num_layers=2, index_share_for_mtp_iteration=True, mtp_dsa_indexer_types=["full", "full"])
        with kernels() as (index, *_):
            for layer in prediction_attention(options):
                self.assertEqual(len(layer(hidden)), 2)
            self.assertEqual(index.call_count, 2)

    def test_planned_cp_mtp_uses_owner_selection_once(self) -> None:
        """
        Feature: Recurrent MTP on the shared DSA CP plan
        Description: Execute two Full/Shared groups with overlapping owner selection and a tied decoder.
        Expectation: Each Full selects once during exchange and each Shared reuses its group's post-gather KV.
        """
        options = config(mtp_num_layers=4, mtp_share_parameters=True, mtp_share_kv_cache=True,
                         mtp_dsa_indexer_types=["full", "shared", "full", "shared"])
        layer = prediction_attention(options, kv_cp_size=2, cp_comm_overlap=True, context={"cp_size": 2})[0]
        context = MagicMock(size=2, rank=1)
        context.launch_gather_sequence.side_effect = lambda value, dim: SimpleNamespace(
            wait=lambda: (torch.cat((value, value), dim), None),
        )
        layer._cp_context = context
        hidden = torch.randn(1, 4, 16, requires_grad=True)
        state = None
        with kernels() as (index, attention, *_):
            for step in range(4):
                hidden, _, state = layer(hidden, index_state=state, index_step=step, actual_seq_len=(3, 8))
                self.assertEqual(state.leader, 2 * (step // 2))
                self.assertIs(attention.call_args.args[4], state.topk)
                self.assertIs(attention.call_args.args[1], state.kv_bank[0])
            hidden.sum().backward()
            self.assertEqual(index.call_count, 2)
            self.assertEqual(context.launch_gather_sequence.call_count, 6)
            self.assertIsNotNone(layer.indexer.wk.weight.grad)
