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
"""Independent sink attention and explicit fused-operator selection checks."""

import unittest
from contextlib import ExitStack
from itertools import product
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import torch
from torch import nn

from hyper_parallel.components.modules.linear import LowPrecisionLinear
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressor import CSA2Compressor
from hyper_parallel.components.quantization.config import LowPrecisionConfig, LowPrecisionDtypeScheme
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.functional.hifloat8_linear_func import HiFloat8LinearStrategy
from hyper_parallel.trainer.config.resolver import resolve_config
from hyper_parallel.trainer.config.replacement import ReplacementTarget
from hyper_parallel.core.dtensor.placement_types import Shard

from hyper_parallel.components.functional import sparse_flash_mla as attention_ops
from hyper_parallel.distributed.context_parallel.compressed_document import document_compression_plan
from hyper_parallel.components.modules import CompressedSparseAttention2
from hyper_parallel.components.modules.module_family import FamilyShardingContext, get_family_build_info
from hyper_parallel.distributed.module_binding import MeshBinding, ParallelBinding, validate_parallel_module
from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import indexer as attention
from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import indexer_kl_loss as loss_impl
from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import (
    compressed_sparse_attention2_family as family,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import (
    compressed_sparse_attention2 as attention_impl,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressed_sparse_attention2 import (
    reference_sparse_attention,
)
from hyper_parallel.components.quantization.quantizers.csa2 import csa2_cache as cache_ops
from hyper_parallel.components.quantization.quantizers.csa2 import CSA2CacheQuantizer
from hyper_parallel.distributed.context_parallel.indexer_balance import indexer_task_plan, indexer_route
from hyper_parallel.distributed.context_parallel.sequence_dispatch import document_prefix_route, sliding_window_route
from hyper_parallel.trainer.config import PlanOverride, ReplaceAction, Target, entries_to_module_replacements
from tests.ut.components.quantization.csa2_cpu_reference import install_cache_standins
from hyper_parallel.models.replacement import _apply_module_replacement_actions
from tests.common.mark_utils import arg_mark


def _source(index_source=False):
    """Provide only the source contract, without importing a Transformers model."""
    module = nn.Module()
    values = {"config": SimpleNamespace(o_groups=1, qk_rope_head_dim=0), "layer_idx": 0,
              "num_heads": 1, "num_key_value_groups": 1, "compress_ratio": int(index_source),
              "is_kv_source": index_source, "is_index_source": index_source, "kv_source_layer_idx": 0,
              "index_source_layer_idx": 0, "candidate_source_layer_idx": None, "head_dim": 512,
              "sliding_window": 128, "scaling": 512**-.5}
    for name, value in values.items():
        setattr(module, name, value)
    module.sinks = nn.Parameter(torch.zeros(1))
    if index_source:
        module.indexer = nn.Module()
        module.indexer.q_b_proj = nn.Linear(2, 128)
        module.indexer.weights_proj = nn.Linear(2, 1)
        values = {"compress_ratio": 1, "num_heads": 1, "head_dim": 128, "index_topk": 512, "owns_key": True,
                  "is_candidate_source": False, "uses_candidates": False, "candidate_topk_blocks": 1,
                  "candidate_block_size": 1, "loss_coeff": .001}
        for name, value in values.items():
            setattr(module.indexer, name, value)
    return attention_impl.CompressedSparseAttention2Module(module=module)


def _projection_source(index_source: bool = True) -> nn.Module:
    """Extend the lightweight CSA source with block-aligned projection parameters."""
    source = _source(index_source)
    for name in ("q_a_proj", "q_b_proj", "kv_proj", "o_b_proj", "o_a_proj"):
        setattr(source, name, nn.Linear(32, 64, bias=False))
    if index_source:
        source.indexer.q_b_proj = nn.Linear(32, 128, bias=False)
    return source


def _cpu_quantize(tensor: torch.Tensor, *, rowwise: bool, colwise: bool) -> SimpleNamespace:
    """Replace device quantization while preserving the actual Linear autograd path."""
    return SimpleNamespace(value=tensor.detach().clone(), rowwise=rowwise, colwise=colwise, update_usage=Mock())


def _cpu_quant_matmul(left: SimpleNamespace, right: SimpleNamespace, *,
                    layout: str, output_dtype: torch.dtype) -> torch.Tensor:
    """Evaluate each production strategy matrix layout without device kernels."""
    lhs = left.value.T if layout[0] == "T" else left.value
    rhs = right.value.T if layout[1] == "T" else right.value
    return (lhs @ rhs).to(output_dtype)


class TestSharedCompressedFusionPolicy(unittest.TestCase):
    """Explicit fusion must either run native code or explain why it cannot."""

    # Check internal dispatch boundaries before optional device kernels execute.
    # pylint: disable=protected-access

    def setUp(self) -> None:
        """Prepare small causal inputs for dispatch checks."""
        self.query = torch.ones(1, 2, 8, 128)
        self.key = torch.ones(1, 2, 128)
        self.weights = torch.ones(1, 2, 8)
        self.indices = torch.tensor([[[0, -1], [0, 1]]], dtype=torch.int32)

    def test_indexer_requires_native_when_explicitly_selected(self):
        """Unsupported CPU inputs cannot silently satisfy native mode."""
        kwargs = {"compress_ratio": 1, "sparse_count": 2}
        reference = attention.compressed_causal_topk(self.query, self.key, self.weights, **kwargs)
        torch.testing.assert_close(reference, self.indices)
        with self.assertRaisesRegex(RuntimeError, "Fused LightningIndexer requires NPU inputs; got device=cpu"):
            attention.compressed_causal_topk(self.query, self.key, self.weights, use_fused=True, **kwargs)
        cases = (({"reduce_sum": lambda value: value}, NotImplementedError, "TP score reduction"),
                 ({"minimum_key_indices": torch.zeros(1, 2, dtype=torch.int32)}, ValueError, "query_segments"))
        for options, error, message in cases:
            with self.subTest(options=options), self.assertRaisesRegex(error, message):
                attention.compressed_causal_topk(self.query, self.key, self.weights,
                                                use_fused=True, **kwargs, **options)

    def test_kl_required_mode_never_invokes_reference(self):
        """Reject unsupported active KL before entering the reference function."""
        with patch.object(loss_impl._SharedCompressedIndexerKLLoss, "apply") as reference:
            with self.assertRaisesRegex(RuntimeError, "Fused KL requires NPU inputs; got device=cpu"):
                loss_impl.shared_compressed_indexer_kl_loss(
                    self.query, self.key, self.weights, torch.ones(1, 1, 2, 128), self.key,
                    self.indices, torch.zeros(1), attention_scale=1., loss_coeff=1.,
                    use_fused=True, query_segments=((0, 2, 0, 2, 0),),
                )
            reference.assert_not_called()

    def test_attention_required_mode_never_invokes_fallback(self):
        """Unsupported explicit fusion must leave the reference path untouched."""
        module = CompressedSparseAttention2(module=_source(), use_fused_ops=True)
        query = torch.ones(1, 1, 2, 512)
        with patch.object(attention_impl, "reference_sparse_attention") as reference:
            with self.assertRaisesRegex(RuntimeError, "fused attention is required.*layer=0"):
                module._run_sparse_attention(query, query, None, None, 0, 2, None, ((0, 2, 0, 2, 0),))
            reference.assert_not_called()

    def test_cpu_baseline_never_loads_optional_operators(self):
        """The eager baseline produces gradients without querying optional packages."""
        module = CompressedSparseAttention2(module=_source(), use_fused_ops=False)
        query = torch.ones(1, 1, 2, 512, requires_grad=True)
        with patch.object(
                attention_ops, "_load_attention_ops", side_effect=AssertionError("native package queried"),
        ):
            output = module._run_sparse_attention(query, query, None, None, 0, 2, None, ((0, 2, 0, 2, 0),))
            output.sum().backward()
            self.assertTrue(bool(output.isfinite().all()))
            self.assertTrue(bool(query.grad.isfinite().all()))

    def test_native_failure_is_not_converted_to_reference_execution(self):
        """A native exception is propagated after successful dispatch checks."""
        module = CompressedSparseAttention2(module=_source(), use_fused_ops=True)
        query = torch.ones(1, 1, 2, 512)
        with patch.object(attention_impl, "supports_fused_attention_inputs", return_value=True):
            with patch.object(attention_impl, "sparse_flash_mla", side_effect=RuntimeError("native failure")):
                with self.assertRaisesRegex(RuntimeError, "^native failure$"):
                    module._run_sparse_attention(query, query, None, None, 0, 2, None, ((0, 2, 0, 2, 0),))

    def test_attention_prefix_banks_have_canonical_bsnd_strides(self):
        """Check singleton stride normalization without requiring native kernels.

        Feature: SMLA BSND input adaptation.
        Description: Inspect raw/compressed prefixes for B=1/B=2 and r0/r1/r2.
        Expectation: Strides are canonical and values are unchanged; B=1 raw shares storage.
        """
        for batch, ratio in ((1, 0), (1, 1), (1, 2), (2, 2)):
            with self.subTest(batch=batch, ratio=ratio):
                query = torch.zeros(batch, 8, 4, 512, dtype=torch.bfloat16)
                raw = torch.arange(batch * 64 * 512).reshape(batch, 1, 64, 512).to(torch.bfloat16)
                main = raw[:, 0, :32].contiguous()
                indices = torch.zeros(batch, 4, 2, dtype=torch.int32)
                prefix = 4 // max(ratio, 1)
                with patch.object(attention_ops._SparseFlashMla, "apply") as native:
                    attention_ops._bsnd_sparse_flash_mla(
                        query, raw, main, indices, torch.zeros(8), 1., ratio, 128, 0,
                        (0, 4, 0, prefix, 0),
                    )
                native_raw, native_main = native.call_args.args[1:3]
                self.assertEqual(native_raw.stride(), (4 * 512, 512, 512, 1))
                torch.testing.assert_close(native_raw.squeeze(2), raw[:, 0, :4], rtol=0, atol=0)
                if batch == 1:
                    self.assertEqual(native_raw.data_ptr(), raw.data_ptr())
                if ratio:
                    self.assertEqual(native_main.stride(), (prefix * 512, 512, 512, 1))
                    torch.testing.assert_close(native_main.squeeze(2), main[:, :prefix], rtol=0, atol=0)
                else:
                    self.assertIsNone(native_main)

    def test_replacement_config_selects_fused_kernels(self):
        """Resolve the original baseline and fused kernels through the same replacement Target."""
        for use_fused_ops in (False, True):
            with self.subTest(use_fused_ops=use_fused_ops):
                entry = PlanOverride(
                    match="model.layers.*.self_attn",
                    replace=ReplaceAction(
                        kind="module", source_type="torch.nn.Module",
                        implementation=Target(
                            CompressedSparseAttention2,
                            target_path="hyper_parallel.components.modules.CompressedSparseAttention2",
                            use_fused_ops=use_fused_ops,
                        ),
                    ),
                )
                factory = entries_to_module_replacements([entry])[0].factory
                source = _source(True)
                parameters = {name: id(value) for name, value in source.named_parameters()}
                module = factory(module=source, module_fqn="model.layers.0.self_attn", context={})
                self.assertEqual(module.use_fused_ops, use_fused_ops)
                self.assertEqual(module.indexer.use_fused, use_fused_ops)
                self.assertEqual({name: id(value) for name, value in module.named_parameters()}, parameters)
        default = CompressedSparseAttention2(module=_source(True))
        self.assertFalse(default.use_fused_ops)
        self.assertFalse(default.indexer.use_fused)
        for value in ("false", "true", "auto", None, 0, 1):
            with self.subTest(invalid=value), self.assertRaisesRegex(TypeError, "use_fused_ops"):
                CompressedSparseAttention2(module=_source(), use_fused_ops=value)

    def test_candidate_execution_is_rejected_without_reference_fallback(self):
        """A candidate producer or consumer cannot enter its reference branch."""
        for produces, consumes in ((True, False), (False, True)):
            with self.subTest(produces=produces, consumes=consumes):
                source = _source(True)
                source.indexer.is_candidate_source = produces
                source.indexer.uses_candidates = consumes
                module = CompressedSparseAttention2(module=source, use_fused_ops=True)
                with self.assertRaisesRegex(NotImplementedError, "candidate-pool"):
                    module.indexer._select_indices(self.query, self.key, self.weights, None, 0, None, None, None)

    def test_zero_loss_does_not_require_an_unused_kernel(self):
        """A zero objective is not an attempted fused calculation."""
        query = self.query.clone().requires_grad_()
        loss = loss_impl.shared_compressed_indexer_kl_loss(
            query, self.key, self.weights, torch.ones(1, 1, 2, 128), self.key,
            self.indices, torch.zeros(1), attention_scale=1., loss_coeff=0.,
            use_fused=True,
        )
        loss.backward()
        torch.testing.assert_close(loss, torch.tensor(0.))
        torch.testing.assert_close(query.grad, torch.zeros_like(query))


def _selected_attention(query, key_value, indices, sinks, scale):
    """Enumerate visible keys without constructing the production dense mask."""
    batches = []
    for batch in range(query.shape[0]):
        rows = []
        for row in range(query.shape[2]):
            visible = indices[batch, row]
            visible = visible[visible >= 0].unique().long()
            keys = key_value[batch, 0].index_select(0, visible)
            scores = query[batch, :, row] @ keys.T * scale
            scores = torch.cat((scores, sinks[:, None]), dim=-1)
            probabilities = scores.softmax(dim=-1, dtype=torch.float32)
            rows.append(probabilities[:, :-1] @ keys)
        batches.append(torch.stack(rows))
    return torch.stack(batches)


class TestCompressedAttentionReference(unittest.TestCase):
    """The unfused path preserves sink, duplicate-index and empty-row semantics."""

    def test_selected_formula_and_all_gradients(self):
        """Compare a selected-key oracle with duplicate, padded and empty rows."""
        torch.manual_seed(1016)
        values = [torch.randn(2, 3, 4, 5), torch.randn(2, 1, 6, 5), torch.tensor([-3., 0., 8.])]
        indices = torch.tensor([
            [[-1, -1, -1, -1], [0, 0, 1, -1], [2, 3, -1, -1], [1, 3, 4, 5]],
            [[0, -1, -1, -1], [1, 2, -1, -1], [0, 3, 3, -1], [2, 4, 5, -1]],
        ])
        reference = [value.clone().requires_grad_() for value in values]
        candidate = [value.clone().requires_grad_() for value in values]
        expected = _selected_attention(reference[0], reference[1], indices, reference[2], .4)
        actual = reference_sparse_attention(candidate[0], candidate[1], indices, candidate[2], .4)
        gradient = torch.randn_like(expected)
        expected.backward(gradient)
        actual.backward(gradient)
        torch.testing.assert_close(actual, expected)
        for current, target in zip(candidate, reference):
            torch.testing.assert_close(current.grad, target.grad)
        torch.testing.assert_close(actual[0, 0], torch.zeros_like(actual[0, 0]), rtol=0, atol=0)


class TestNaturalDocumentCompression(unittest.TestCase):
    """Odd documents retain their tokens without creating cross-document compressed keys."""

    def test_pool_and_rotary_positions_match_independent_documents(self):
        """A length-three document and a length-five document produce one and two keys."""
        key = torch.arange(16, dtype=torch.float32).reshape(1, 8, 2).requires_grad_()
        gate = torch.zeros_like(key, requires_grad=True)
        packed = SharedCompressedPackedSequence(torch.tensor([0, 3, 8]), 0, 8, 8)
        plan = packed.block_plan(2)
        actual = attention_impl.CSA2Compressor.pool(torch.cat((key, gate), dim=-1), plan)
        expected = torch.stack((key[:, :2].mean(1), key[:, 3:5].mean(1), key[:, 5:7].mean(1)), dim=1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.sum().backward()
        expected_grad = torch.full_like(key, .5)
        expected_grad[:, [2, 7]] = 0
        torch.testing.assert_close(key.grad, expected_grad, rtol=0, atol=0)
        positions = torch.arange(8).reshape(1, 8, 1).float()
        cos, sin = packed.compressed_positions(plan, (positions, -positions))
        torch.testing.assert_close(cos.flatten(), torch.tensor([0., 3., 5.]), rtol=0, atol=0)
        torch.testing.assert_close(sin, -cos, rtol=0, atol=0)

    def test_causal_topk_excludes_other_documents_and_incomplete_blocks(self):
        """Compressed coordinates use cumulative complete blocks, not global token division."""
        packed = SharedCompressedPackedSequence(torch.tensor([0, 3, 8]), 0, 8, 8)
        packed = packed.prepare(torch.device("cpu"), (1, 2))
        selected = attention.compressed_causal_topk(
            torch.ones(1, 8, 1, 2), torch.ones(1, 3, 2), torch.ones(1, 8, 1),
            compress_ratio=2, sparse_count=3, query_segments=packed.indexer_segments(2),
            minimum_key_indices=packed.minimum_key_indices(torch.device("cpu"), 2),
        )
        expected = torch.tensor([[[-1, -1, -1], [0, -1, -1], [0, -1, -1], [-1, -1, -1],
                                  [1, -1, -1], [1, -1, -1], [1, 2, -1], [1, 2, -1]]], dtype=torch.int32)
        torch.testing.assert_close(selected, expected, rtol=0, atol=0)

    def test_cross_rank_block_ownership_includes_empty_owners(self):
        """The last-token owner completes each group, even when another owner has no group."""
        plans = [document_compression_plan((0, 3, 8), 2, 2, 4, rank) for rank in range(4)]
        self.assertEqual(plans[0].counts, (1, 0, 1, 1))
        expected_starts = ([0], [], [3], [5])
        for plan, starts in zip(plans, expected_starts):
            actual = (plan.indices(torch.device("cpu"))[1] + plan.route.global_start).tolist()
            self.assertEqual(actual, starts)
        for sender, source in enumerate(plans):
            for receiver, target in enumerate(plans):
                self.assertEqual(source.route.input_splits[receiver], target.route.output_splits[sender])

    def test_fused_empty_bank_retains_the_collective_gradient(self):
        """An all-empty prefix uses native SWA and returns an explicit zero bank gradient."""
        contract = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(1, 8, 1, 512))
        self.assertTrue(attention_ops.supports_fused_attention_inputs(contract, 2, 128, 0))
        source = _source(True)
        source.compress_ratio = 2
        module = CompressedSparseAttention2(module=source, use_fused_ops=True)
        query = torch.ones(1, 1, 1, 512, requires_grad=True)
        key = torch.empty(1, 0, 512, requires_grad=True)
        indices = torch.empty(1, 1, 0, dtype=torch.int32)
        with patch.object(attention_impl, "supports_fused_attention_inputs", return_value=True):
            with patch.object(attention_impl, "sparse_flash_mla", return_value=query.transpose(1, 2)):
                output = module._run_sparse_attention(  # pylint: disable=protected-access
                    query, query, key, indices, 0, 1, None, ((0, 1, 0, 0, 1),),
                )
        output.sum().backward()
        self.assertIsNotNone(key.grad)
        torch.testing.assert_close(key.grad, torch.zeros_like(key), rtol=0, atol=0)


    def test_bsnd_natural_document_start_and_bank_offsets(self):
        """Canonical K ID two belongs to raw document six, despite compact prefix routing."""
        query = torch.zeros(1, 8, 2, 512, dtype=torch.bfloat16)
        raw = torch.arange(3, 8, dtype=torch.bfloat16).view(1, 1, 5, 1).expand(1, 1, 5, 512).contiguous()
        main = torch.arange(1, 3, dtype=torch.bfloat16).view(1, 2, 1).expand(1, 2, 512).contiguous()
        indices = torch.full((1, 2, 1), 2, dtype=torch.int32)
        with patch.object(attention_ops._SparseFlashMla, "apply") as native:  # pylint: disable=protected-access
            attention_ops._bsnd_sparse_flash_mla(  # pylint: disable=protected-access
                query, raw, main, indices, torch.zeros(8), 1., 2, 128, 6,
                (0, 2, 2, 3, 0), raw_key_offset=3, main_key_offset=1, raw_document_starts=((0, 6),),
            )
        native_raw, native_main, selected = native.call_args.args[1:4]
        torch.testing.assert_close(native_raw[:, :, 0], raw[:, 0, 3:5], rtol=0, atol=0)
        torch.testing.assert_close(native_main[:, :, 0], main[:, 1:2], rtol=0, atol=0)
        torch.testing.assert_close(selected, torch.zeros_like(selected), rtol=0, atol=0)
        self.assertEqual(native_raw.stride(), (1024, 512, 512, 1))
        self.assertEqual(native_main.stride(), (512, 512, 512, 1))

    def test_tnd_natural_document_ranges_use_raw_coordinates(self):
        """Packed native segments combine document-local raw ranges with compact K prefixes."""
        query = torch.zeros(1, 8, 4, 512, dtype=torch.bfloat16)
        raw = torch.arange(3, 8, dtype=torch.bfloat16).view(1, 1, 5, 1).expand(1, 1, 5, 512).contiguous()
        main = torch.arange(1, 3, dtype=torch.bfloat16).view(1, 2, 1).expand(1, 2, 512).contiguous()
        indices = torch.tensor([[[1], [1], [-1], [2]]], dtype=torch.int32)
        with patch.object(attention_ops._SparseFlashMlaTND, "apply",  # pylint: disable=protected-access
                          side_effect=lambda *args: args[0]) as native:
            output = attention_ops.sparse_flash_mla(
                query, raw, main, indices, torch.zeros(8), 1., 2, 128, 4,
                ((0, 2, 1, 2, 1), (2, 4, 2, 3, 0)), raw_key_offset=3, main_key_offset=1,
                raw_document_starts=((0, 3), (2, 6)),
            )
        native_raw, native_main = native.call_args.args[1:3]
        torch.testing.assert_close(native_raw[:, 0], raw[0, 0], rtol=0, atol=0)
        torch.testing.assert_close(native_main[:, 0], main[0], rtol=0, atol=0)
        torch.testing.assert_close(output, query.transpose(1, 2), rtol=0, atol=0)

    def test_fused_topk_width_uses_global_compact_key_count(self):
        """Logical K is three for documents 3/3/2, even when this rank stores only two keys."""
        source = _source(True)
        source.compress_ratio = 2
        module = CompressedSparseAttention2(module=source, use_fused_ops=True)
        query = torch.ones(1, 1, 4, 512)
        bank = torch.ones(1, 2, 512)
        indices = torch.full((1, 4, 3), -1, dtype=torch.int32)
        with patch.object(attention_impl, "supports_fused_attention_inputs", return_value=True):
            with patch.object(attention_impl, "sparse_flash_mla", return_value=query.transpose(1, 2)) as native:
                output = module._run_sparse_attention(  # pylint: disable=protected-access
                    query, query, bank, indices, 4, 8, None, ((0, 2, 1, 2, 1), (2, 4, 2, 3, 0)),
                    raw_key_offset=3, main_key_offset=1, raw_document_starts=((0, 3), (2, 6)), global_key_length=3,
                )
        native.assert_called_once()
        torch.testing.assert_close(output, query.transpose(1, 2), rtol=0, atol=0)


class TestPackedCacheAttentionRouting(unittest.TestCase):
    """Packed KV changes the bank values while retaining each attention implementation."""

    def setUp(self) -> None:
        """Install CPU codecs only for routing and STE tests."""
        install_cache_standins(self)
        source = _source()
        source.num_heads = 2
        source.sinks = nn.Parameter(torch.tensor([-.2, .3], dtype=torch.bfloat16))
        source.sliding_window = 3
        source.scaling = .2
        self.source = source

    def test_shared_state_read_keeps_main_kv_packed_until_consumer(self):
        """Reuse the existing read API without eagerly decoding the Main cache."""
        state = attention_impl.SharedCompressedAttentionState()
        main = torch.randn(1, 3, 32, dtype=torch.bfloat16)
        packed = CSA2CacheQuantizer("main_kv").quantize(main)
        state.publish_compressed_kv(0, packed)
        with patch.object(attention_impl.CSA2CacheQuantizer, "dequantize", side_effect=AssertionError("eager decode")):
            self.assertIs(state.require_compressed_kv(0, 1), packed)

        state.publish_compressed_kv(2, main)
        self.assertIs(state.require_compressed_kv(2, 3), main)

    def test_unfused_uses_reference_for_packed_multibatch_and_preserves_gradients(self):
        """Both KV producers and the sink receive the original reference gradient."""
        torch.manual_seed(37)
        module = CompressedSparseAttention2(module=self.source, use_fused_ops=False)
        query = torch.randn(2, 2, 3, 32, dtype=torch.bfloat16, requires_grad=True)
        raw = torch.randn(2, 1, 5, 32, dtype=torch.bfloat16, requires_grad=True)
        main = torch.randn(2, 3, 32, dtype=torch.bfloat16, requires_grad=True)
        raw_cache = CSA2CacheQuantizer("swa_kv").quantize(raw)
        main_cache = CSA2CacheQuantizer("main_kv").quantize(main)
        topk = torch.tensor([[[0, 1], [1, 2], [2, -1]], [[0, -1], [1, 1], [2, 0]]])
        with patch.object(attention_impl, "reference_sparse_attention", wraps=reference_sparse_attention) as reference:
            output = module._run_sparse_attention(  # pylint: disable=protected-access
                query, raw_cache, main_cache, topk, 2, 5, None, ((0, 3, 0, 3, 0),),
            )
        reference.assert_called_once()
        self.assertIs(type(reference.call_args.args[1]), torch.Tensor)
        gradients = torch.autograd.grad(output.float().square().sum(), (query, raw, main, module.sinks))

        query_ref = query.detach().requires_grad_()
        raw_ref = CSA2CacheQuantizer.dequantize(raw_cache).detach().requires_grad_()
        main_ref = CSA2CacheQuantizer.dequantize(main_cache).detach().requires_grad_()
        sinks_ref = module.sinks.detach().requires_grad_()
        bank, indices = module._build_sparse_indices(  # pylint: disable=protected-access
            raw_ref, main_ref, topk, 3, 2, 5, None,
        )
        expected = reference_sparse_attention(query_ref, bank, indices, sinks_ref, .2)
        expected_gradients = torch.autograd.grad(
            expected.float().square().sum(), (query_ref, raw_ref, main_ref, sinks_ref),
        )
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        for observed, target in zip(gradients, expected_gradients):
            torch.testing.assert_close(observed, target, rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_fused_decodes_packed_banks_before_original_smla_and_keeps_ste(self):
        """
        Feature: CSA2 cache QAT integration.
        Description: The fused call receives BF16 banks and its gradient reaches both producers.
        Expectation: Cache decoding, gradient ownership and supported parallel axes follow the configured policy.
        """
        self.source.compress_ratio = 2
        module = CompressedSparseAttention2(module=self.source, use_fused_ops=True)
        query = torch.ones(1, 2, 2, 32, dtype=torch.bfloat16, requires_grad=True)
        raw = torch.ones(1, 1, 3, 32, dtype=torch.bfloat16, requires_grad=True)
        main = torch.ones(1, 2, 32, dtype=torch.bfloat16, requires_grad=True)
        topk = torch.zeros(1, 2, 2, dtype=torch.int32)

        def fused_stub(q: torch.Tensor, raw_bank: torch.Tensor, main_bank: torch.Tensor,
                       indices: torch.Tensor, sinks: torch.Tensor, *args: Any) -> torch.Tensor:
            """Use a differentiable stand-in for SMLA's Q/KV/sink outputs."""
            del indices, args
            return (q.transpose(1, 2) + raw_bank.mean(dim=2).unsqueeze(1)
                    + main_bank.mean(dim=1).view(1, 1, 1, 32) + sinks.view(1, 1, 2, 1))

        with patch.object(attention_impl, "supports_fused_attention_inputs", return_value=True):
            with patch.object(attention_impl, "sparse_flash_mla", side_effect=fused_stub) as fused:
                output = module._run_sparse_attention(  # pylint: disable=protected-access
                    query, CSA2CacheQuantizer("swa_kv").quantize(raw), CSA2CacheQuantizer("main_kv").quantize(main),
                    topk, 0, 4, None, ((0, 2, 0, 2, 0),),
                )
        fused.assert_called_once()
        self.assertIs(type(fused.call_args.args[1]), torch.Tensor)
        self.assertIs(type(fused.call_args.args[2]), torch.Tensor)
        output.sum().backward()
        for value in (query, raw, main, module.sinks):
            self.assertIsNotNone(value.grad)
            self.assertTrue(torch.count_nonzero(value.grad))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_fused_forward_shares_main_decode_without_teacher_gradients(self):
        """
        Feature: CSA2 cache QAT integration.
        Description: One layer reuses its decoded Main bank while shared storage remains packed.
        Expectation: Cache decoding, gradient ownership and supported parallel axes follow the configured policy.
        """
        module = CompressedSparseAttention2(module=_source(index_source=True), use_fused_ops=True)
        query = torch.ones(1, 1, 2, 32, dtype=torch.bfloat16, requires_grad=True)
        main = torch.ones(1, 2, 32, dtype=torch.bfloat16, requires_grad=True)
        cache = CSA2CacheQuantizer("main_kv").quantize(main)
        indices = torch.zeros(1, 2, 2, dtype=torch.int32)
        student = torch.ones(1, 2, 1, 16, requires_grad=True)
        indexed = SimpleNamespace(index_query=student, index_key=torch.ones(1, 2, 16),
                                  merge_weight=torch.ones(1, 2, 1), topk_indices=indices)
        inputs = SimpleNamespace(query=query, key_value=torch.ones(1, 1, 2, 32, dtype=torch.bfloat16),
                                 indexer_output=indexed, raw_key_offset=0)
        document = SimpleNamespace(query_segments=((0, 2, 0, 2, 0),), query_offset=0, global_length=2,
                                   segment_starts=None, raw_document_starts=(), global_key_length=2)
        state = attention_impl.SharedCompressedAttentionState()
        state.publish_compressed_kv(0, cache)
        state.publish_topk_indices(0, indices)

        def attention_stub(q: torch.Tensor, _raw: torch.Tensor, bank: torch.Tensor,
                           *_args: Any) -> torch.Tensor:
            """Keep the decoded Main bank connected to the attention output."""
            return q.transpose(1, 2) + bank.mean(dim=1).view(1, 1, 1, 32)

        def teacher_stub(index_q: torch.Tensor, _key: torch.Tensor, _weights: torch.Tensor,
                         _q: torch.Tensor, bank: torch.Tensor, *_args: Any) -> torch.Tensor:
            """Keep the Indexer gradient while the teacher bank is detached."""
            return index_q.sum() * bank.float().sum()

        with (
            patch.multiple(module, _validate_forward_inputs=Mock(return_value=(state, None, 1, 2)),
                           prepare_document_inputs=Mock(return_value=document),
                           prepare_attention_inputs=Mock(return_value=None),
                           exchange_attention=Mock(return_value=inputs), _project_output=lambda output, *_args: output),
            patch.object(attention_impl, "supports_fused_attention_inputs", return_value=True),
            patch.object(attention_impl, "sparse_flash_mla", side_effect=attention_stub) as attention_call,
            patch.object(loss_impl, "validate_fused_kl_inputs"),
            patch.object(loss_impl, "sparse_lightning_indexer_kl_loss", side_effect=teacher_stub) as teacher_call,
            patch.object(cache_ops, "dequantize_main_kv", wraps=cache_ops.dequantize_main_kv) as decode,
        ):
            output, _ = module(torch.ones(1, 2, 2), {"compress": (None, None)}, None, None)
        decode.assert_called_once()
        teacher_bank = teacher_call.call_args.args[4]
        attention_bank = attention_call.call_args.args[2]
        self.assertEqual(teacher_bank.data_ptr(), attention_bank.data_ptr())
        self.assertFalse(teacher_bank.requires_grad)
        self.assertTrue(attention_bank.requires_grad)
        self.assertIs(state.require_compressed_kv(0, 1), cache)
        output.sum().backward()
        torch.testing.assert_close(main.grad, torch.ones_like(main), rtol=0, atol=0)
        torch.testing.assert_close(query.grad, torch.ones_like(query), rtol=0, atol=0)
        self.assertTrue(torch.count_nonzero(student.grad))


class TestPackedCacheIndexerKL(unittest.TestCase):
    """KL reads the Main teacher at the granularity required by its implementation."""

    def setUp(self) -> None:
        """Use CPU codecs while exercising the real KL and cache boundaries."""
        install_cache_standins(self)

    def test_reference_kl_decodes_only_selected_main_rows_and_matches_dense_gradients(self):
        """Sparse teacher reads preserve loss and student gradients across batches and empty rows."""
        torch.manual_seed(41)
        query = torch.randn(2, 3, 2, 16, requires_grad=True)
        key = torch.randn(2, 5, 16, requires_grad=True)
        weights = torch.randn(2, 3, 2, requires_grad=True)
        dense_inputs = tuple(value.detach().clone().requires_grad_() for value in (query, key, weights))
        main = torch.randn(2, 5, 16, requires_grad=True)
        cache = CSA2CacheQuantizer("main_kv").quantize(main)
        dense_main = CSA2CacheQuantizer.dequantize(cache).detach()
        teacher_query = torch.randn(2, 2, 3, 16, requires_grad=True)
        sinks = torch.tensor([.1, -.2], requires_grad=True)
        indices = torch.tensor([[[0, 2, 2], [-1, -1, -1], [4, 1, -1]],
                                [[3, 0, -1], [1, 4, 2], [-1, -1, -1]]])
        options = {"attention_scale": .25, "loss_coeff": .7, "query_chunk_size": 2}

        dense_loss = loss_impl.shared_compressed_indexer_kl_loss(
            *dense_inputs, teacher_query, dense_main, indices, sinks, **options,
        )
        with patch.object(loss_impl.CSA2CacheQuantizer, "dequantize", side_effect=AssertionError("dense KL read")):
            with patch.object(cache_ops, "dequantize_main_kv", wraps=cache_ops.dequantize_main_kv) as unpack:
                packed_loss = loss_impl.shared_compressed_indexer_kl_loss(
                    query, key, weights, teacher_query, cache, indices, sinks, **options,
                )
        self.assertEqual(unpack.call_count, 2)
        self.assertEqual([call.args[0].shape for call in unpack.call_args_list],
                         [torch.Size((2, 2, 3, 9)), torch.Size((2, 1, 3, 9))])
        torch.testing.assert_close(packed_loss, dense_loss, rtol=0, atol=0)
        packed_gradients = torch.autograd.grad(packed_loss, (query, key, weights))
        dense_gradients = torch.autograd.grad(dense_loss, dense_inputs)
        for observed, expected in zip(packed_gradients, dense_gradients):
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
        self.assertIsNone(main.grad)
        self.assertIsNone(teacher_query.grad)
        self.assertIsNone(sinks.grad)

    @staticmethod
    def _low_precision_inputs(dtype, scale_format="e4m3", teacher_length=4):
        """Build repeated, invalid, and rank-local out-of-range teacher rows."""
        torch.manual_seed(43)
        query = torch.randn(2, 5, 2, 16, dtype=dtype, requires_grad=True)
        key = torch.randn(2, 6, 16, dtype=dtype, requires_grad=True)
        weights = torch.randn(2, 5, 2, dtype=dtype, requires_grad=True)
        teacher_query = torch.randn(2, 2, 5, 16, dtype=dtype, requires_grad=True)
        main = torch.randn(2, teacher_length, 16, dtype=dtype, requires_grad=True)
        cache = CSA2CacheQuantizer("main_kv", scale_format).quantize(main)
        rows = torch.tensor([[0, 2, 2, -1, 3, 5], [-1, -1, -1, -1, -1, -1],
                             [4, 1, 1, 0, -1, 3], [1, 3, 0, 0, 2, -1],
                             [2, 2, 5, 4, -1, 0]])
        rows = torch.cat((rows, rows[:, :2]), dim=-1)
        indices = torch.stack((rows, rows.flip(0)))
        sinks = torch.tensor([.1, -.2], dtype=dtype, requires_grad=True)
        return (query, key, weights, teacher_query, cache, indices, sinks), main

    def test_reference_kl_reuses_bounded_low_precision_bank_with_exact_gradients(self):
        """Reuse BF16/FP16 decode rounding with exact loss and student gradients."""
        options = {"attention_scale": .25, "loss_coeff": .7, "query_chunk_size": 2}
        for dtype in (torch.bfloat16, torch.float16):
            for scale_format in ("e4m3", "e8m7"):
                with self.subTest(dtype=dtype, scale_format=scale_format):
                    inputs, main = self._low_precision_inputs(dtype, scale_format)
                    students = inputs[:3]
                    teachers = (main, inputs[3], inputs[6])
                    with patch.object(loss_impl, "_MAX_FP32_BANK_BYTES", 0):
                        old_loss = loss_impl.shared_compressed_indexer_kl_loss(*inputs, **options)
                    old_grads = torch.autograd.grad(old_loss, (*students, *teachers), allow_unused=True)
                    with patch.object(cache_ops, "dequantize_main_kv", wraps=cache_ops.dequantize_main_kv) as codec:
                        with patch.object(loss_impl.CSA2CacheQuantizer, "dequantize_selected",
                                          side_effect=AssertionError("repeated selected decode")):
                            new_loss = loss_impl.shared_compressed_indexer_kl_loss(*inputs, **options)
                    new_grads = torch.autograd.grad(new_loss, (*students, *teachers), allow_unused=True)

                    self.assertEqual(codec.call_count, 1)
                    self.assertEqual(codec.call_args.args[0].shape, inputs[4].packed.shape)
                    self.assertEqual(codec.call_args.args[2], dtype)
                    torch.testing.assert_close(new_loss, old_loss, rtol=0, atol=0)
                    for observed, expected in zip(new_grads[:3], old_grads[:3]):
                        torch.testing.assert_close(observed, expected, rtol=0, atol=0)
                    self.assertEqual(new_grads[3:], (None, None, None))
                    self.assertEqual(old_grads[3:], (None, None, None))
                    self.assertTrue(torch.equal(new_grads[0][0, 1], torch.zeros_like(new_grads[0][0, 1])))
                    self.assertTrue(torch.equal(new_grads[2][0, 1], torch.zeros_like(new_grads[2][0, 1])))

    def test_packed_teacher_sentinels_match_selected_codec_at_every_boundary(self):
        """Sentinel gathers preserve local rows, duplicates, and both out-of-range directions."""
        for dtype in (torch.bfloat16, torch.float16):
            for scale_format in ("e4m3", "e8m7"):
                with self.subTest(dtype=dtype, scale_format=scale_format):
                    inputs, _ = self._low_precision_inputs(dtype, scale_format)
                    cache = inputs[4].detach()
                    indices = torch.tensor([[[-7, -1, 0, 3, 4, 99, 2, 2]]], dtype=torch.int32)
                    indices = indices.expand(2, -1, -1)
                    with torch.no_grad():
                        expected = CSA2CacheQuantizer.dequantize_selected(cache, indices).float()
                        bank = loss_impl._prepare_packed_teacher_bank(cache, selected_count=100)
                        self.assertEqual(bank.shape, (2, 6, 16))
                        self.assertEqual(bank.dtype, torch.float32)
                        self.assertTrue(torch.equal(bank[:, 0], torch.zeros_like(bank[:, 0])))
                        self.assertTrue(torch.equal(bank[:, -1], torch.zeros_like(bank[:, -1])))
                        decoded = CSA2CacheQuantizer.dequantize(cache).float()
                        torch.testing.assert_close(bank[:, 1:-1], decoded, rtol=0, atol=0)
                        observed = loss_impl.gather_selected_keys(
                            bank, indices.clamp(min=-1, max=cache.shape[1]).long() + 1,
                        )
                    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
                    self.assertFalse(bank.requires_grad)

    def test_reference_kl_respects_fp32_bank_cap_and_strict_selected_budget(self):
        """Decode once only within both byte budgets, keeping FP32 selected reads."""
        options = {"attention_scale": .25, "loss_coeff": .7, "query_chunk_size": 2}
        cases = ((torch.bfloat16, 8, 768, True), (torch.bfloat16, 8, 767, False),
                 (torch.bfloat16, 6, 768, False), (torch.bfloat16, 5, 768, False),
                 (torch.float32, 8, 768, False))
        for dtype, topk, cap_bytes, full_decode in cases:
            with self.subTest(dtype=dtype, topk=topk, cap_bytes=cap_bytes):
                inputs, _ = self._low_precision_inputs(dtype)
                inputs = (*inputs[:5], inputs[5][..., :topk], inputs[6])
                with patch.object(loss_impl, "_MAX_FP32_BANK_BYTES", cap_bytes):
                    with patch.object(loss_impl.CSA2CacheQuantizer, "dequantize",
                                      wraps=loss_impl.CSA2CacheQuantizer.dequantize) as full:
                        with patch.object(loss_impl.CSA2CacheQuantizer, "dequantize_selected",
                                          wraps=loss_impl.CSA2CacheQuantizer.dequantize_selected) as selected:
                            loss = loss_impl.shared_compressed_indexer_kl_loss(*inputs, **options)
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(full.call_count, int(full_decode))
                self.assertEqual(selected.call_count, 0 if full_decode else 3)

    def test_reference_kl_empty_teacher_matches_zero_rows_without_decoding(self):
        """An empty received teacher still supplies zero rows for valid student IDs."""
        inputs, main = self._low_precision_inputs(torch.bfloat16, teacher_length=0)
        options = {"attention_scale": .25, "loss_coeff": .7, "query_chunk_size": 2}
        dense_inputs = (*inputs[:4], torch.zeros_like(inputs[1]), *inputs[5:])
        expected = loss_impl.shared_compressed_indexer_kl_loss(*dense_inputs, **options)
        expected_grads = torch.autograd.grad(expected, inputs[:3])
        with patch.object(loss_impl.CSA2CacheQuantizer, "dequantize", side_effect=AssertionError("empty full read")):
            with patch.object(cache_ops, "dequantize_main_kv", side_effect=AssertionError("empty codec read")):
                observed = loss_impl.shared_compressed_indexer_kl_loss(*inputs, **options)
        observed_grads = torch.autograd.grad(observed, (*inputs[:3], main), allow_unused=True)
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)
        for actual, reference in zip(observed_grads[:3], expected_grads):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        self.assertIsNone(observed_grads[3])

    def test_reference_kl_empty_queries_and_student_bank_skip_teacher_decode(self):
        """Empty work returns connected zero student gradients without reading bytes."""
        for empty in ("queries", "student_bank"):
            with self.subTest(empty=empty):
                inputs, main = self._low_precision_inputs(torch.bfloat16)
                query, key, weights, teacher_query, cache, indices, sinks = inputs
                if empty == "queries":
                    query = query[:, :0].detach().requires_grad_()
                    weights = weights[:, :0].detach().requires_grad_()
                    teacher_query = teacher_query[:, :, :0]
                    indices = indices[:, :0]
                else:
                    key = key[:, :0].detach().requires_grad_()
                    indices = torch.full_like(indices, -1)
                with patch.object(loss_impl.CSA2CacheQuantizer, "dequantize",
                                  side_effect=AssertionError("empty full read")):
                    with patch.object(loss_impl.CSA2CacheQuantizer, "dequantize_selected",
                                      side_effect=AssertionError("empty selected read")):
                        loss = loss_impl.shared_compressed_indexer_kl_loss(
                            query, key, weights, teacher_query, cache, indices, sinks,
                            attention_scale=.25, loss_coeff=.7, query_chunk_size=2,
                        )
                grads = torch.autograd.grad(loss, (query, key, weights, main), allow_unused=True)
                self.assertEqual(loss.item(), 0.0)
                for grad in grads[:3]:
                    self.assertTrue(torch.equal(grad, torch.zeros_like(grad)))
                self.assertIsNone(grads[3])

    def test_fused_kl_decodes_full_main_once_and_detaches_teacher(self):
        """The existing fused interface receives a floating, detached Main bank."""
        query = torch.randn(1, 2, 2, 16, requires_grad=True)
        key = torch.randn(1, 5, 16, requires_grad=True)
        weights = torch.randn(1, 2, 2, requires_grad=True)
        teacher_query = torch.randn(1, 2, 2, 16, requires_grad=True)
        main = torch.randn(1, 5, 16, requires_grad=True)
        cache = CSA2CacheQuantizer("main_kv").quantize(main)
        indices = torch.tensor([[[0, 2], [1, 4]]], dtype=torch.int32)
        sinks = torch.zeros(2, requires_grad=True)
        with patch.object(loss_impl, "validate_fused_kl_inputs") as validate:
            with patch.object(loss_impl, "sparse_lightning_indexer_kl_loss", return_value=query.sum()) as fused:
                with patch.object(cache_ops, "dequantize_main_kv", wraps=cache_ops.dequantize_main_kv) as unpack:
                    result = loss_impl.shared_compressed_indexer_kl_loss(
                        query, key, weights, teacher_query, cache, indices, sinks,
                        attention_scale=.25, loss_coeff=.7, query_segments=((0, 2, 0, 5, 0),), use_fused=True,
                    )
        validate.assert_called_once()
        fused.assert_called_once()
        self.assertIs(result, fused.return_value)
        self.assertEqual(unpack.call_count, 1)
        self.assertEqual(unpack.call_args.args[0].shape, torch.Size((1, 5, 9)))
        self.assertIs(type(fused.call_args.args[4]), torch.Tensor)
        self.assertEqual(fused.call_args.args[4].shape, main.shape)
        self.assertFalse(fused.call_args.args[3].requires_grad)
        self.assertFalse(fused.call_args.args[4].requires_grad)
        self.assertFalse(fused.call_args.args[6].requires_grad)


class TestSharedCompressedCPPlans(unittest.TestCase):
    """Check CPU-only configuration and document routing without operator packages."""

    def test_balance_options(self):
        """Greedy defaults to 2048; irrelevant or invalid options are rejected."""
        self.assertEqual(CompressedSparseAttention2(module=
            _source(), context={"cp_size": 2}, indexer_load_balance="greedy").indexer_balance_block_size, 2048)
        cases = (
            ({"indexer_balance_block_size": 2048}, "requires indexer_load_balance"),
            ({"indexer_load_balance": "zigzag", "indexer_balance_block_size": 2048}, "requires indexer"),
            ({"indexer_load_balance": "hybrid"}, "explicit positive"),
            ({"main_kv_comm": "invalid"}, "main_kv_comm"),
        )
        for options, message in cases:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                CompressedSparseAttention2(module=_source(), **options)

    def test_task_coverage_and_row_budget(self):
        """All real rows appear once, including leading zigzag remainders."""
        lengths, size = (10, 182, 64), 8
        ratio = 2
        for mode in ("zigzag", "greedy", "hybrid"):
            block = 8 if mode != "zigzag" else None
            threshold = 128 if mode == "hybrid" else None
            plan = indexer_task_plan(lengths, size, ratio, mode, block, threshold)
            rows = [(task.document, row) for tasks in plan for task in tasks
                    for row in range(task.start, task.end)]
            self.assertEqual(sorted(rows), [(doc, row) for doc, length in enumerate(lengths)
                                            for row in range(length)])
            for rank, tasks in enumerate(plan):
                route = indexer_route(lengths, size, rank, ratio, mode, block, threshold)
                count = sum(task.length for task in tasks)
                self.assertEqual(route.query_count, count)
                self.assertLessEqual(count, 32 if mode == "zigzag" else 64)
            routes = [indexer_route(lengths, size, rank, ratio, mode, block, threshold)
                      for rank in range(size)]
            for owner in range(size):
                for worker in range(size):
                    self.assertEqual(routes[owner].input_splits[worker], routes[worker].output_splits[owner])

    def test_document_bank_routes(self):
        """Halo and main-prefix routes match independently derived document bounds."""
        boundaries, local, size = (0, 10, 192, 256), 32, 8
        for ratio in (0, 1, 2):
            routes = [sliding_window_route(boundaries, local, size, rank, 8) if ratio == 0
                      else document_prefix_route(boundaries, local, size, rank, ratio) for rank in range(size)]
            for rank, route in enumerate(routes):
                document_start = max(start for start in boundaries if start <= rank * local)
                expected_start = max(document_start, rank * local - 7) if ratio == 0 else document_start // ratio
                self.assertEqual(route.global_start, expected_start)
                self.assertEqual(route.global_end, (rank+1) * local // max(1, ratio))
                for peer in range(size):
                    self.assertEqual(route.input_splits[peer], routes[peer].output_splits[rank])
        natural = document_prefix_route((0, 11, 256), local, size, 0, 2)
        self.assertEqual((natural.global_start, natural.global_end), (0, 15))


class TestCSA2Family(unittest.TestCase):
    """Check selection, identity, layouts and single communication ownership on CPU."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_source_identity_and_shared_local_cp_entries(self):
        """
        Feature: Shared local and CP construction entries.
        Description: Both fusion settings preserve source state through the same topology-specific constructor.
        Expectation: Parameters, buffers, frozen state and training modes survive every allowed selection.
        """
        for size in (1, 2):
            for fused in (False, True):
                with self.subTest(cp=size, fused=fused):
                    source = CompressedSparseAttention2(module=_source(True))
                    source.register_buffer("calibration", torch.ones(1), persistent=False)
                    source.sinks.requires_grad_(False)
                    source.eval()
                    source.indexer.q_b_proj.train()
                    selected = CompressedSparseAttention2(
                        module=source, context={"cp_size": size}, use_fused_ops=fused,
                    )
                    expected = "cp" if size > 1 else "local"
                    self.assertEqual(get_family_build_info(selected).resolved.variant, expected)
                    self.assertEqual(selected.use_fused_ops, fused)
                    self.assertEqual(source.state_dict().keys(), selected.state_dict().keys())
                    for name, parameter in source.named_parameters():
                        self.assertIs(selected.get_parameter(name), parameter)
                    self.assertIs(selected.calibration, source.calibration)
                    self.assertFalse(selected.training)
                    self.assertTrue(selected.indexer.q_b_proj.training)
                    self.assertFalse(selected.sinks.requires_grad)
                    self.assertNotIn("calibration", selected.state_dict())

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_low_precision_members_preserve_parameters_and_projection_scope(self, mxfp8_probe, hif8_probe) -> None:
        """
        Feature: CSA2 MXFP8 projection replacement.
        Description: All four members convert only the agreed projections, preserving parameter identity and modes.
        Expectation: Selected projections, retained parameters and validation follow the configured contract.
        """
        for format_name, strategy_type in (("mxfp8", MXFP8LinearStrategy), ("hif8", HiFloat8LinearStrategy)):
            for cp_size in (1, 2):
                for fused in (False, True):
                    for index_source in (False, True):
                        with self.subTest(cp_size=cp_size, fused=fused, index_source=index_source):
                            source = _projection_source(index_source).eval()
                            source.q_a_proj.weight.requires_grad_(False)
                            source.q_b_proj.train()
                            original = dict(source.named_parameters())
                            selected = CompressedSparseAttention2(
                                module=source, context={"cp_size": cp_size}, use_fused_ops=fused,
                                linear_format=format_name,
                                low_precision_linears=(
                                    "q_a_proj", "q_b_proj", "kv_proj", "o_b_proj", "indexer.q_b_proj",
                                ),
                            )
                            expected = "low_precision"
                            self.assertEqual(get_family_build_info(selected).resolved.variant, expected)
                            self.assertIs(get_family_build_info(selected).resolved.constructor,
                                          family._build_low_precision)
                            self.assertEqual(isinstance(selected, family.CPCompressedSparseAttention2), cp_size > 1)
                            self.assertEqual(selected.use_fused_ops, fused)
                            self.assertEqual(set(dict(selected.named_parameters())), set(original))
                            for name, parameter in original.items():
                                self.assertIs(selected.get_parameter(name), parameter)
                            names = ("q_a_proj", "q_b_proj", "kv_proj", "o_b_proj")
                            if index_source:
                                names += ("indexer.q_b_proj",)
                                self.assertIs(type(selected.indexer.weights_proj), nn.Linear)
                            for name in names:
                                projection = selected.get_submodule(name)
                                self.assertIsInstance(projection, LowPrecisionLinear)
                                self.assertIsInstance(projection.strategy, strategy_type)
                            self.assertIs(type(selected.o_a_proj), nn.Linear)
                            self.assertFalse(selected.q_a_proj.weight.requires_grad)
                            self.assertTrue(selected.q_b_proj.training)
                            self.assertFalse(selected.training)
        self.assertTrue(mxfp8_probe.called)
        self.assertTrue(hif8_probe.called)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_linear_format_uses_real_replacement_pipeline(self, runtime_probe) -> None:
        """
        Feature: CSA2 MXFP8 projection replacement.
        Description: An explicit Linear format selects CSA internally without a conflicting child replacement rule.
        Expectation: Selected projections, retained parameters and validation follow the configured contract.
        """
        config = resolve_config({
            "model": {"_target_": "torch.nn.Identity"},
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.01},
            "training": {"low_precision": {"enabled": False}},
            "plan_overrides": [{"match": "attn", "replace": {"kind": "module", "implementation": {
                "_target_": "hyper_parallel.components.modules.CompressedSparseAttention2",
                "linear_format": "mxfp8",
                "low_precision_linears": ["q_a_proj", "o_b_proj"]}}}],
        })
        config = resolve_config(config.to_dict())
        self.assertFalse(config.training.low_precision.enabled)
        rules = entries_to_module_replacements(config.plan_overrides, low_precision_config=config.training.low_precision)
        for cp_size, ep_size in ((1, 1), (2, 8)):
            with self.subTest(cp_size=cp_size, ep_size=ep_size):
                model = nn.Module()
                model.attn = _projection_source()
                model.attn.q_b_proj = nn.Linear(31, 64, bias=False)
                original_weight = model.attn.q_a_proj.weight
                context = {"cp": cp_size > 1, "cp_size": cp_size, "ep": ep_size > 1, "ep_size": ep_size,
                           "low_precision": None}
                selected = _apply_module_replacement_actions(
                    model, rules, context=context, weights_mapping=[],
                )[0].attn
                self.assertIsInstance(selected.q_a_proj, LowPrecisionLinear)
                self.assertIs(selected.q_a_proj.weight, original_weight)
                self.assertIsInstance(selected.o_b_proj, LowPrecisionLinear)
                expected_variant = "low_precision"
                self.assertEqual(get_family_build_info(selected).resolved.variant, expected_variant)
                for name in ("q_b_proj", "kv_proj", "indexer.q_b_proj"):
                    self.assertIs(type(selected.get_submodule(name)), nn.Linear)
                with self.assertRaisesRegex(NotImplementedError, "do not support parallel axes"):
                    _apply_module_replacement_actions(
                        nn.Module(), rules, weights_mapping=[],
                        context={"cp": True, "low_precision": LowPrecisionConfig(enabled=True)},
                    )
        self.assertTrue(runtime_probe.called)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_linear_format_rejects_scheme_and_legacy_format_arguments(self) -> None:
        """
        Feature: Independent CSA2 Linear precision configuration.
        Description: Linear formats do not reuse named W/A schemes or their individual format arguments.
        Expectation: Unsupported configuration is rejected before replacing any Linear.
        """
        for name, value in (("weight_format", "mxfp8"), ("act_format", "mxfp8"),
                            ("is_fake_quantize", True)):
            with self.subTest(name=name), self.assertRaisesRegex(TypeError, name):
                CompressedSparseAttention2(module=_projection_source(), **{name: value})
        target = ReplacementTarget(
            CompressedSparseAttention2,
            target_path="hyper_parallel.components.modules.CompressedSparseAttention2",
            low_precision_dtype_scheme="attention", low_precision_linears=["q_a_proj"],
        )
        with self.assertRaisesRegex(TypeError, "unknown replacement arguments"):
            target.bind_dtype_scheme(LowPrecisionDtypeScheme())
        for name, value in (("use_fused_ops", 1), ("linear_format", True)):
            with self.subTest(name=name), self.assertRaisesRegex(TypeError, name):
                CompressedSparseAttention2(module=_projection_source(), **{name: value})

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_projection_subsets_across_local_cp_and_indexer_roles(self, runtime_probe) -> None:
        """
        Feature: CSA2 MXFP8 projection replacement.
        Description: Only selected, owned projections use low-precision Linear on every CSA member.
        Expectation: Selected projections, retained parameters and validation follow the configured contract.
        """
        for cp_size in (1, 2):
            for fused in (False, True):
                for index_source in (False, True):
                    for names in (("q_a_proj", "o_b_proj"), ("indexer.q_b_proj",)):
                        with self.subTest(cp=cp_size, fused=fused, index_source=index_source, names=names):
                            source = _projection_source(index_source)
                            scheme = LowPrecisionDtypeScheme()
                            selected = CompressedSparseAttention2(
                                module=source, context={"cp_size": cp_size, "low_precision": scheme},
                                use_fused_ops=fused, linear_format="mxfp8",
                                low_precision_linears=names,
                            )
                            actual = {name for name, child in selected.named_modules()
                                      if isinstance(child, LowPrecisionLinear)}
                            expected = set(names) - ({"indexer.q_b_proj"} if not index_source else set())
                            self.assertEqual(actual, expected)
        self.assertTrue(runtime_probe.called)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_unknown_projection_path_is_rejected(self, runtime_probe) -> None:
        """
        Feature: CSA2 MXFP8 projection replacement.
        Description: Missing relative module paths raise an explicit error before calling the Linear factory.
        Expectation: Selected projections, retained parameters and validation follow the configured contract.
        """
        for name in ("q_a_prjo", "indexer.wk", "indexer.q_b_prjo"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "does not exist"):
                CompressedSparseAttention2(
                    module=_projection_source(False), linear_format="mxfp8",
                    low_precision_linears=(name,),
                )
        runtime_probe.assert_not_called()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_extended_linear_paths_preserve_parameters_across_members(self, mxfp8_probe, hif8_probe) -> None:
        """
        Feature: CSA2 configurable low-precision Linear paths.
        Description: Compressor and Indexer projections can be selected using explicit relative module paths.
        Expectation: Local and CP members convert selected modules while retaining parameters and untouched projections.
        """
        names = ("compressor.wkv", "compressor.wgate", "indexer.weights_proj", "indexer.wk")
        for format_name, cp_size, fused in product(("mxfp8", "hif8"), (1, 2), (False, True)):
            with self.subTest(format_name=format_name, cp_size=cp_size, fused=fused):
                source = _projection_source()
                source.compressor = CSA2Compressor(
                    SimpleNamespace(hidden_size=32, head_dim=64, rms_norm_eps=1e-6), 2,
                    apply_rope=attention_impl._apply_v41_rope,
                )
                source.indexer.weights_proj = nn.Linear(32, 64, bias=False)
                source.indexer.wk = nn.Linear(32, 64, bias=False)
                source.compressor.wgate.eval()
                original = dict(source.named_parameters())
                selected = CompressedSparseAttention2(
                    module=source, context={"cp_size": cp_size}, use_fused_ops=fused,
                    linear_format=format_name, low_precision_linears=names,
                )
                actual = {name for name, child in selected.named_modules() if isinstance(child, LowPrecisionLinear)}
                self.assertEqual(actual, set(names))
                self.assertEqual(selected.state_dict().keys(), original.keys())
                for name, parameter in original.items():
                    self.assertIs(selected.get_parameter(name), parameter)
                self.assertFalse(selected.compressor.wgate.training)
                self.assertIs(type(selected.q_a_proj), nn.Linear)
                self.assertIs(type(selected.o_a_proj), nn.Linear)
        self.assertTrue(mxfp8_probe.called)
        self.assertTrue(hif8_probe.called)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_grouped_output_projection_is_explicitly_unsupported(self, runtime_probe) -> None:
        """
        Feature: CSA2 configurable low-precision Linear paths.
        Description: o_a_proj bypasses Linear.forward and therefore cannot use the generic replacement.
        Expectation: The requested o_a_proj target fails explicitly before constructing any low-precision strategy.
        """
        with self.assertRaisesRegex(NotImplementedError, "o_a_proj.*grouped BMM"):
            CompressedSparseAttention2(
                module=_projection_source(), linear_format="mxfp8",
                low_precision_linears=["q_a_proj", "o_a_proj"],
            )
        runtime_probe.assert_not_called()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_non_linear_target_does_not_install_partial_replacements(self, runtime_probe) -> None:
        """
        Feature: CSA2 configurable low-precision Linear paths.
        Description: A real module path that names a non-Linear cannot be replaced.
        Expectation: The Linear factory rejects the target without installing earlier prepared replacements.
        """
        source = _projection_source()
        original_query = source.indexer.q_b_proj
        with self.assertRaisesRegex(TypeError, "indexer.*must be exact nn.Linear"):
            CompressedSparseAttention2(
                module=source, linear_format="mxfp8",
                low_precision_linears=["indexer.q_b_proj", "indexer"],
            )
        self.assertIs(source.indexer.q_b_proj, original_query)
        self.assertIs(type(source.indexer.q_b_proj), nn.Linear)
        self.assertTrue(runtime_probe.called)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_projection_selection_requires_precision_and_valid_names(self) -> None:
        """
        Feature: CSA2 MXFP8 projection replacement.
        Description: Reject malformed selections and explicit lists without a low-precision configuration.
        Expectation: Selected projections, retained parameters and validation follow the configured contract.
        """
        for cp_size, fused in product((1, 2), (False, True)):
            source = _projection_source()
            selected = CompressedSparseAttention2(
                module=source, context={"cp_size": cp_size}, use_fused_ops=fused,
            )
            self.assertFalse(any(isinstance(child, LowPrecisionLinear) for child in selected.modules()))
            for format_name in ("mxfp8", "hif8"):
                with self.subTest(cp_size=cp_size, fused=fused, format_name=format_name):
                    with self.assertRaisesRegex(ValueError, "must be explicitly configured"):
                        CompressedSparseAttention2(
                            module=source, context={"cp_size": cp_size}, use_fused_ops=fused,
                            linear_format=format_name,
                        )
        for projections in ([], (), "q_a_proj", {"q_a_proj": True}, [None], [1], [""], [" "],
                            ["q_a_proj", "q_a_proj"]):
            with self.subTest(projections=projections), self.assertRaisesRegex(ValueError, "low_precision_linears"):
                CompressedSparseAttention2(
                    module=_projection_source(), linear_format="mxfp8",
                    low_precision_linears=projections,
                )
        with self.assertRaisesRegex(ValueError, "requires linear_format"):
            CompressedSparseAttention2(module=_projection_source(), low_precision_linears=["q_a_proj"])

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_mxfp8_invalid_projection_does_not_install_partial_replacements(self, runtime_probe) -> None:
        """
        Feature: CSA2 MXFP8 projection replacement.
        Description: An unaligned late projection fails before changing an adopted Indexer child.
        Expectation: Selected projections, retained parameters and validation follow the configured contract.
        """
        source = _projection_source()
        source.indexer.q_b_proj = nn.Linear(31, 128, bias=False)
        with self.assertRaisesRegex(ValueError, "indexer.q_b_proj.*not tile aligned"):
            CompressedSparseAttention2(
                module=source, linear_format="mxfp8",
                low_precision_linears=(
                    "q_a_proj", "q_b_proj", "kv_proj", "o_b_proj", "indexer.q_b_proj",
                ),
            )
        self.assertIs(type(source.q_a_proj), nn.Linear)
        self.assertIs(type(source.indexer.q_b_proj), nn.Linear)
        self.assertTrue(runtime_probe.called)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_mxfp8_rejects_unsupported_formats_and_topologies(self, runtime_probe) -> None:
        """
        Feature: CSA2 MXFP8 projection replacement.
        Description: TP reaches the projection factory; PP and unsupported precision retain their own checks.
        Expectation: Selected projections, retained parameters and validation follow the configured contract.
        """
        source = _projection_source()
        selected = CompressedSparseAttention2(
            module=source, context={"tp_size": 2}, linear_format="mxfp8",
            low_precision_linears=(
                "q_a_proj", "q_b_proj", "kv_proj", "o_b_proj", "indexer.q_b_proj",
            ),
        )
        self.assertIsInstance(selected.q_b_proj, LowPrecisionLinear)
        self.assertTrue(runtime_probe.called)
        with self.assertRaisesRegex(NotImplementedError, "pipeline parallelism"):
            CompressedSparseAttention2(
                module=_projection_source(), context={"pp": True, "pp_size": 2},
                linear_format="mxfp8",
                low_precision_linears=(
                    "q_a_proj", "q_b_proj", "kv_proj", "o_b_proj", "indexer.q_b_proj",
                ),
            )
        for linear_format in ("mxfp4", "w4a8", "unknown"):
            with self.subTest(linear_format=linear_format), self.assertRaises(ValueError):
                CompressedSparseAttention2(
                    module=source, linear_format=linear_format, low_precision_linears=["q_a_proj"],
                )

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_projection_training_quantizes_updated_floating_weights(self, mxfp8_probe, hif8_probe) -> None:
        """
        Feature: CSA2 low-precision projection replacement.
        Description: Both formats use updated floating weights through two real autograd and optimizer steps.
        Expectation: CPU kernel substitutes preserve outputs, input and weight gradients, and parameter updates.
        """
        for format_name in ("mxfp8", "hif8"):
            with self.subTest(format_name=format_name):
                source = _projection_source()
                reference = nn.Linear(32, 64, bias=False)
                reference.load_state_dict(source.q_a_proj.state_dict())
                selected = CompressedSparseAttention2(
                    module=source, linear_format=format_name,
                    low_precision_linears=["q_a_proj"],
                )
                projection = selected.q_a_proj
                strategy = projection.strategy
                optimizer = torch.optim.SGD(projection.parameters(), lr=0.01, foreach=False, fused=False)
                reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01, foreach=False, fused=False)
                quantizers = ((strategy.quantizer,) if format_name == "mxfp8" else
                              (strategy.input_quantizer, strategy.weight_quantizer, strategy.grad_output_quantizer))
                with ExitStack() as stack:
                    mocks = [stack.enter_context(patch.object(q, "quantize", side_effect=_cpu_quantize))
                             for q in quantizers]
                    weight_quantize = mocks[0] if format_name == "mxfp8" else mocks[1]
                    stack.enter_context(patch.object(strategy, "matmul", side_effect=_cpu_quant_matmul))
                    for step in range(2):
                        inputs = torch.ones(2, 3, 32, requires_grad=True)
                        reference_inputs = inputs.detach().clone().requires_grad_()
                        weight_before = projection.weight.detach().clone()
                        optimizer.zero_grad()
                        reference_optimizer.zero_grad()
                        output = projection(inputs)
                        expected = reference(reference_inputs)
                        torch.testing.assert_close(output, expected)
                        output.sum().backward()
                        expected.sum().backward()
                        torch.testing.assert_close(inputs.grad, reference_inputs.grad)
                        torch.testing.assert_close(projection.weight.grad, reference.weight.grad)
                        weight_calls = [call for call in weight_quantize.call_args_list
                                        if call.args[0] is projection.weight]
                        self.assertEqual(len(weight_calls), step + 1)
                        optimizer.step()
                        reference_optimizer.step()
                        torch.testing.assert_close(projection.weight, reference.weight)
                        self.assertFalse(torch.equal(projection.weight, weight_before))
        self.assertTrue(mxfp8_probe.called)
        self.assertTrue(hif8_probe.called)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    def test_hif8_linear_format_accepts_non_mx_aligned_projection(self, runtime_probe) -> None:
        """
        Feature: CSA2 HiF8 projection selection.
        Description: The HiF8 Linear format selects non-block-aligned projections through the replacement pipeline.
        Expectation: Both local and CP construction retain the HiF8 strategy and original parameters.
        """
        config = resolve_config({
            "model": {"_target_": "torch.nn.Identity"},
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.01},
            "training": {"low_precision": {"enabled": False}},
            "plan_overrides": [{"match": "attn", "replace": {"kind": "module", "implementation": {
                "_target_": "hyper_parallel.components.modules.CompressedSparseAttention2",
                "linear_format": "hif8", "low_precision_linears": ["q_a_proj"],
            }}}],
        })
        rules = entries_to_module_replacements(config.plan_overrides, low_precision_config=config.training.low_precision)
        for cp_size in (1, 2):
            with self.subTest(cp_size=cp_size):
                model = nn.Module()
                model.attn = _projection_source()
                model.attn.q_a_proj = nn.Linear(31, 63)
                weight, bias = model.attn.q_a_proj.weight, model.attn.q_a_proj.bias
                selected = _apply_module_replacement_actions(
                    model, rules, weights_mapping=[], context={"cp": cp_size > 1, "cp_size": cp_size},
                )[0].attn
                self.assertIsInstance(selected.q_a_proj.strategy, HiFloat8LinearStrategy)
                self.assertIs(selected.q_a_proj.weight, weight)
                self.assertIs(selected.q_a_proj.bias, bias)
                expected = "low_precision"
                self.assertEqual(get_family_build_info(selected).resolved.variant, expected)
        selected = CompressedSparseAttention2(
            module=_projection_source(), linear_format="hif8", low_precision_linears=["q_a_proj"],
            context={"low_precision": LowPrecisionDtypeScheme()},
        )
        self.assertIsInstance(selected.q_a_proj.strategy, HiFloat8LinearStrategy)
        self.assertTrue(runtime_probe.called)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_low_precision_linears_preserve_cache_qat_policies(self, mxfp8_probe, hif8_probe) -> None:
        """
        Feature: CSA2 projection and cache quantization composition.
        Description: Independent Linear formats retain the shared cache policy through local and CP builders.
        Expectation: Selected projections and all owned cache strategies bind without replacing each other's config.
        """
        for format_name, cp_size, fused, index_source in product(
                ("mxfp8", "hif8"), (1, 2), (False, True), (False, True)):
            with self.subTest(format_name=format_name, cp_size=cp_size, fused=fused, index_source=index_source):
                config = resolve_config({
                    "model": {"_target_": "torch.nn.Identity"},
                    "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.01},
                    "training": {"low_precision": {"enabled": True, "dtype_schemes": {
                        "indexer_qk": {"act_format": "mxfp4"},
                        "main_kv": {"act_format": "fp4_e2m1", "scale_format": "e4m3"},
                        "swa_kv": {"act_format": "fp8_e4m3"},
                    }}},
                    "plan_overrides": [{"match": "attn", "replace": {"kind": "module", "implementation": {
                        "_target_": "hyper_parallel.components.modules.CompressedSparseAttention2",
                        "linear_format": format_name, "use_fused_ops": fused,
                        "low_precision_linears": ["q_a_proj", "indexer.q_b_proj"],
                    }}}],
                })
                policy = config.training.low_precision
                rules = entries_to_module_replacements(
                    config.plan_overrides, low_precision_enabled=True, low_precision_config=policy,
                )
                model = nn.Module()
                model.attn = _projection_source(index_source)
                source_weight = model.attn.q_a_proj.weight
                context = {"cp": cp_size > 1, "cp_size": cp_size, "low_precision": policy}
                selected = _apply_module_replacement_actions(model, rules, context=context, weights_mapping=[])[0].attn
                self.assertIsInstance(selected.q_a_proj, LowPrecisionLinear)
                strategy_type = HiFloat8LinearStrategy if format_name == "hif8" else MXFP8LinearStrategy
                self.assertIsInstance(selected.q_a_proj.strategy, strategy_type)
                self.assertIs(selected.q_a_proj.weight, source_weight)
                self.assertIs(type(selected.kv_proj), nn.Linear)
                self.assertIs(selected._main_kv_qat_strategy.format_config, policy.main_kv)
                self.assertIs(selected._swa_kv_qat_strategy.format_config, policy.swa_kv)
                if index_source:
                    self.assertIsInstance(selected.indexer.q_b_proj, LowPrecisionLinear)
                    self.assertIsNotNone(selected.indexer._qk_policy)
        self.assertTrue(mxfp8_probe.called)
        self.assertTrue(hif8_probe.called)


    def test_complete_layout_and_invalid_override(self):
        """Every parameter is owned; invalid TP/CP placement overrides are rejected."""
        module = CompressedSparseAttention2(module=_source(True))
        context = FamilyShardingContext(("tp", "cp"), {"tp": 1, "cp": 2}, {})
        layout = family._sharding(module=module, module_fqn="", member=None, context=context)
        self.assertEqual(set(layout.params), set(dict(module.named_parameters())))
        validate_parallel_module(module, family._parallel_spec(module=module, member=None), layout, context)
        layout.params["sinks"] = {"cp": Shard(0)}
        with self.assertRaisesRegex(ValueError, "CSA2"):
            validate_parallel_module(module, family._parallel_spec(module=module, member=None), layout, context)

    def test_binding_keeps_class_forward_and_rejects_duplicate_owner(self):
        """Binding must not monkeypatch forward or permit a second communication owner."""
        module = CompressedSparseAttention2(module=_source(), context={"cp_size": 2})
        binding = ParallelBinding(MeshBinding(SimpleNamespace(tp_size=1)),
                                  cp_context=SimpleNamespace(size=2, rank=1))
        before = module.forward.__func__
        module.bind_parallel(binding)
        self.assertIs(module.forward.__func__, before)
        self.assertNotIn("forward", module.__dict__)
        # Document-local RoPE positions do not change the physical CP row offset.
        self.assertEqual(module.query_partition(2, torch.tensor([[0, 1]])), (2, 4))
        with self.assertRaisesRegex(ValueError, "already bound"):
            module.bind_parallel(binding)

    def test_unsupported_selectors_and_unbound_cp_fail(self):
        """Reject unsupported topology/kernel combinations before any collective runs."""
        source = CompressedSparseAttention2(module=_source())
        with self.assertRaises((ValueError, TypeError)):
            CompressedSparseAttention2(module=source, use_fused_ops="true")
        with self.assertRaisesRegex(NotImplementedError, "TP=1"):
            CompressedSparseAttention2(module=source, context={"tp_size": 2}, use_fused_ops=True)
        cp = CompressedSparseAttention2(module=source, context={"cp_size": 2})
        with self.assertRaisesRegex(RuntimeError, "must be bound"):
            cp.query_partition(2, torch.arange(2).unsqueeze(0))
