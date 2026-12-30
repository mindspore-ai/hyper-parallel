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
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from hyper_parallel.components.losses.indexer_kl import IndexerKLStep
from hyper_parallel.components.modules.linear import LowPrecisionLinear
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.functional.hifloat8_linear_func import HiFloat8LinearStrategy
from hyper_parallel.trainer.config.resolver import resolve_config
from hyper_parallel.core.dtensor.placement_types import Shard

from hyper_parallel.components.ops.impl.dsa import _sparse_flash_mla as attention_ops
from hyper_parallel.distributed.context_parallel.batch_plan import CPBatchPlanConfig, prepare_cp_batch
from hyper_parallel.distributed.context_parallel.compressed_document import document_compression_plan
from hyper_parallel.components.modules import CompressedSparseAttention2
from hyper_parallel.components.modules.module_family import (
    FamilyShardingContext, get_family_build_info, validate_family_context,
)
from hyper_parallel.distributed.module_binding import MeshBinding, ParallelBinding, validate_parallel_module
from hyper_parallel.components.ops import DsaQueryLayout, dsa_indexer, dsa_indexer_kl, ops
from hyper_parallel.components.ops.impl.dsa import indexer_kl as loss_impl, sparse_attention as sparse_ops
from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import (
    compressed_sparse_attention2_family as family,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.indexer import CSA2IndexerOutput
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import (
    compressed_sparse_attention2 as attention_impl,
)
from hyper_parallel.components.ops.impl.dsa.sparse_attention import (
    reference_sparse_attention, build_sliding_window_indices,
)
from hyper_parallel.components.quantization.quantizers.csa2 import csa2_cache as cache_ops
from hyper_parallel.components.quantization.quantizers.csa2 import CSA2CacheQuantizer
from hyper_parallel.components.quantization.tensor.quantized_tensor import QuantizedTensor
from hyper_parallel.distributed.context_parallel.indexer_balance import indexer_task_plan, indexer_route
from hyper_parallel.distributed.context_parallel.index_key_dispatch import index_key_plan
from hyper_parallel.distributed.context_parallel.sequence_dispatch import document_prefix_route, sliding_window_route
from hyper_parallel.trainer.config import entries_to_module_replacements
from hyper_parallel.models.replacement import _apply_module_replacement_actions
from tests.ut.components.quantization.csa2_cpu_reference import install_cache_standins
from tests.ut.components.quantization.test_memory_contracts import IdentityQuantizer
from tests.ut.components.quantization.test_mxfp8_memory import IdentityMXOps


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


def _cpu_quant_matmul(left: QuantizedTensor, right: QuantizedTensor, *,
                     layout: str, output_dtype: torch.dtype) -> torch.Tensor:
    """Evaluate each production strategy matrix layout without device kernels."""
    lhs = left.col_data.T if layout[0] == "T" else left.row_data
    rhs = right.row_data.T if layout[1] == "T" else right.col_data
    return (lhs.float() @ rhs.float()).to(output_dtype)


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

    def test_padded_kl_matches_unpadded_loss_and_all_student_gradients(self):
        """Padding between documents and at the tail must contribute neither mass nor gradients."""
        module = CompressedSparseAttention2(module=_source(True))
        generator = torch.Generator().manual_seed(461)
        query = torch.randn(1, 1, 8, 4, generator=generator)
        main = torch.randn(1, 8, 4, generator=generator)
        inputs = [torch.randn(1, *shape, generator=generator, requires_grad=True)
                  for shape in ((8, 2, 4), (8, 4), (8, 2))]
        ids = torch.tensor([[[0, -1], [0, 1], [2, -1], [2, 3], [4, -1], [4, 5], [4, 6], [4, 7]]])
        mask = torch.tensor([[True, True, False, False, True, True, True, False]])
        segments = ((0, 2, 0, 2, 0), (2, 4, 2, 4, 0), (4, 8, 4, 8, 0))
        output = CSA2IndexerOutput(ids, inputs[1], None, inputs[0], inputs[2])
        valid = mask[0]
        reference = CSA2IndexerOutput(
            ids[:, valid], inputs[1], None, inputs[0][:, valid], inputs[2][:, valid],
        )
        with patch.object(attention_impl, "aux_loss_auto_scale", side_effect=lambda _, loss, **kw: loss):
            expected = module._apply_indexer_loss(
                reference, query[:, :, valid], main, ((0, 2, 0, 2, 0), (2, 5, 4, 7, 0)),
            )
            expected_grads = torch.autograd.grad(expected, inputs)
            self.assertGreater(expected.item(), 0)
            for compact in (True, False):
                part = attention_impl.KLQueryPartition.build(mask, None, compact=compact)
                actual = module._apply_indexer_loss(output, query, main, segments, partition=part)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(torch.autograd.grad(actual, inputs), expected_grads)
            empty = attention_impl.KLQueryPartition.build(~torch.ones_like(mask), None, compact=True)
            zero = module._apply_indexer_loss(output, query, main, segments, partition=empty)
            self.assertEqual(zero.item(), 0)
            for grad in torch.autograd.grad(zero, inputs):
                self.assertEqual(grad.count_nonzero().item(), 0)

    def test_step_kl_uses_true_count_with_compact_and_masked_kernels(self) -> None:
        """The kernel divisor may include masked rows even though the step denominator excludes them."""
        module = CompressedSparseAttention2(module=_source(True))
        step = IndexerKLStep(module, global_query_mean=True, data_size=2)
        query = torch.randn(1, 1, 4, 4)
        main = torch.randn(1, 4, 4)
        inputs = [torch.randn(1, *shape, requires_grad=True) for shape in ((4, 2, 4), (4, 4), (4, 2))]
        ids = torch.tensor([[[-1, -1], [0, 1], [2, -1], [2, 3]]])
        inputs_kl = CSA2IndexerOutput(ids, inputs[1], None, inputs[0], inputs[2])
        mask = torch.tensor([[True, True, False, False]])
        segments = ((0, 2, 0, 2, 0), (2, 4, 2, 4, 0))
        reference = loss_impl.native_dsa_indexer_kl(
            inputs[0][:, :2], inputs[1], inputs[2][:, :2], query[:, :, :2], main, ids[:, :2], module.sinks,
            attention_scale=module.scaling, loss_coeff=module.indexer.loss_coeff,
        )
        expected = torch.autograd.grad(reference, inputs)
        for compact, valid in ((False, mask), (True, mask), (True, torch.zeros_like(mask))):
            step.begin(True)
            with step.microbatch(), patch("torch.distributed.all_reduce") as reduce:
                part = attention_impl.KLQueryPartition.build(valid, object(), compact=compact, local_only=True)
                out = module._apply_indexer_loss(inputs_kl, query, main, segments, partition=part)
                gradients = torch.autograd.grad(out.sum() * 0, inputs)
            reduce.assert_not_called()
            count = int(valid.sum())
            self.assertEqual(step.queries.item(), count)
            torch.testing.assert_close(step.local_objective(query), reference.detach() * count)
            for grad, ref in zip(gradients, expected):
                torch.testing.assert_close(grad, ref * (count * 2))

    def test_native_tp_teacher_matches_full_heads_and_student_gradients(self) -> None:
        """Combine unequal sink masses before normalization without reducing replicated student scores."""
        student = (torch.ones(1, 1, 1, 1, requires_grad=True),
                   torch.tensor([[[1.], [2.]]], requires_grad=True), torch.ones(1, 1, 1, requires_grad=True))
        teacher = torch.tensor([2., -2.]).view(1, 2, 1, 1)
        keys = torch.tensor([[[1.], [-1.]]])
        sinks = torch.tensor([5., -5.])
        ids = torch.tensor([[[0, 1]]])
        expected = dsa_indexer_kl(*student, teacher, keys, ids, sinks, attention_scale=1., loss_coeff=.5)
        remote = torch.tensor([-2., 2., -5.]).softmax(0)[:2]
        reduce = Mock(side_effect=lambda mass: mass + remote)
        actual = dsa_indexer_kl(*student, teacher[:, :1], keys, ids, sinks[:1],
                                attention_scale=1., loss_coeff=.5, teacher_reduce_sum=reduce)
        reduce.assert_called_once()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, student), torch.autograd.grad(expected, student))

    def test_kl_partition_rejects_invalid_owner_mask(self) -> None:
        """Only boolean masks aligned to the local Indexer rows may filter KL."""
        partition = attention_impl.KLQueryPartition
        with self.assertRaisesRegex(ValueError, "bool token_valid_mask"):
            partition.build(torch.ones(1, 2), None, compact=True)
        part = partition.build(torch.ones(1, 4, dtype=torch.bool), None, compact=True)
        with self.assertRaisesRegex(ValueError, "must match the owner's Indexer queries"):
            part.select(self.query, self.weights, self.query.transpose(1, 2), self.indices, None, 1)

    def test_kl_partition_keeps_remote_prefix_and_empty_prefix_rows(self):
        """A partially visible document keeps its offset when trailing queries are removed."""
        group = object()
        module = CompressedSparseAttention2(module=_source(True), context={"cp_size": 2})
        cp = SimpleNamespace(size=2, rank=1, mesh=SimpleNamespace(get_group=lambda: group))
        module.bind_parallel(ParallelBinding(MeshBinding(SimpleNamespace(tp_size=1)), cp_context=cp))
        mask = torch.tensor([[True, True, True, False, False]])
        with patch("torch.distributed.all_reduce", side_effect=lambda tensor, group: tensor.add_(5)) as reduce:
            part = attention_impl.KLQueryPartition.build(mask, module.kl_group(), compact=True)
        reduce.assert_called_once()
        self.assertIs(reduce.call_args.kwargs["group"], group)
        self.assertEqual(part.fraction.item(), 3 / 8)
        self.assertEqual(part.groups, (group,))
        query = torch.ones(1, 5, 2, 4)
        values = part.select(query, query, query.transpose(1, 2), query,
                             ((0, 1, 0, 0, 1), (1, 5, 4, 8, 1)), 2)
        self.assertEqual(values[-1], ((0, 1, 0, 0, 1), (1, 3, 4, 7, 1)))

    def test_index_key_transport_reaches_family_and_shared_consumers(self):
        """The CP member owns dispatch and rejects incompatible shared bank layouts."""
        binding = ParallelBinding(MeshBinding(SimpleNamespace(tp_size=1)),
                                  cp_context=SimpleNamespace(size=2, rank=0))
        for transport in ("all_gather", "all_to_all_v"):
            with self.subTest(transport=transport):
                module = CompressedSparseAttention2(module=_source(True), context={"cp_size": 2},
                                                     index_k_comm=transport)
                module.bind_parallel(binding)
                self.assertEqual(module.indexer.index_k_comm, transport)
                plan = module.indexer._resolve_key_plan((3, 5), None, None)
                self.assertEqual(plan is not None, transport == "all_to_all_v")
                module.indexer.owns_key = False
                self.assertEqual(module.indexer._resolve_key_plan((3, 5), plan, None), plan)
                if plan is not None:
                    module.indexer.index_k_comm = "all_gather"
                    with self.assertRaisesRegex(ValueError, "Full/Reindex"):
                        module.indexer._resolve_key_plan((3, 5), plan, None)
                    module.indexer.index_k_comm = transport
                    module.indexer.owns_key = True
                    module.indexer.is_candidate_source = True
                    with self.assertRaisesRegex(NotImplementedError, "ordinary causal selection"):
                        module.indexer._resolve_key_plan((3, 5), None, None)
        with self.assertRaisesRegex(ValueError, "index_k_comm"):
            CompressedSparseAttention2(module=_source(), index_k_comm="invalid")

    def test_compact_index_key_aligns_kl_with_either_main_bank_layout(self):
        """Compacting either bank must preserve teacher and student key coordinates."""
        module = CompressedSparseAttention2(module=_source(index_source=True))
        plan = index_key_plan((3, 5), 2, 1, 1, "greedy", 2)
        main = torch.arange(8 * 128, dtype=torch.float32).view(1, 8, 128)
        compact = main[:, plan.global_positions(main.device)].clone().requires_grad_()
        selected = torch.tensor([[[3, -1], [7, 4]]], dtype=torch.int32)
        output = CSA2IndexerOutput(
            selected, compact.detach(), None, self.query, self.weights,
            key_plan=plan, owner_index_key=plan.owner_view(compact), owner_key_offset=plan.owner_range[0],
        )
        segments = ((0, 2, 3, 8, 3),)
        expected_segments = ((0, 2, 0, 5, 3),)
        gathered = CSA2IndexerOutput(selected, main.clone().requires_grad_(), None, self.query, self.weights)
        for student, offset in ((output, 0), (output, 3), (gathered, 3)):
            with self.subTest(compact_index=student is output, main_key_offset=offset):
                with patch.object(attention_impl, "dsa_indexer_kl",
                                  return_value=torch.zeros(())) as loss:
                    module._apply_indexer_loss(student, self.query, main[:, offset:], segments, offset)
                args, kwargs = loss.call_args
                torch.testing.assert_close(args[1], main[:, 3:], rtol=0, atol=0)
                torch.testing.assert_close(args[4], main[:, 3:], rtol=0, atol=0)
                torch.testing.assert_close(args[5], torch.tensor([[[0, -1], [4, 1]]], dtype=torch.int32))
                self.assertEqual(kwargs["layout"].segments, expected_segments)
                self.assertTrue(args[1].requires_grad)
        with self.assertRaisesRegex(ValueError, "does not cover the original owner's KL prefix"):
            module._apply_indexer_loss(output, self.query, main[:, 4:], segments, 4)

    def test_explicit_cann_rejects_cpu(self):
        """An incompatible explicit backend cannot dispatch a CPU reference."""
        self.addCleanup(ops.set_backends, ops.get_backends())
        layout = DsaQueryLayout(segments=((0, 2, 0, 2, 0),))
        actual = dsa_indexer(self.query, self.key, self.weights, layout=layout, sparse_count=2)
        torch.testing.assert_close(actual, self.indices)
        ops.set_backends(dict.fromkeys(("dsa_indexer", "dsa_indexer_kl", "deepseek_sparse_attention"), "cann"))
        with self.assertRaisesRegex(RuntimeError, "dsa_indexer=.*cpu"):
            dsa_indexer(self.query, self.key, self.weights, layout=layout, sparse_count=2)
        with self.assertRaisesRegex(RuntimeError, "dsa_indexer_kl=.*cpu"):
            dsa_indexer_kl(self.query, self.key, self.weights, torch.ones(1, 1, 2, 128), self.key,
                           self.indices, torch.zeros(1), attention_scale=1., loss_coeff=1., layout=layout)
        module = CompressedSparseAttention2(module=_source())
        query = torch.ones(1, 1, 2, 512)
        with self.assertRaisesRegex(RuntimeError, "deepseek_sparse_attention=.*cpu"):
            module._run_sparse_attention(query, query, None, None, 0, 2, None, layout.segments)

    def test_cann_kl_rejects_student_score_reduction(self) -> None:
        """The fused KL kernel needs all student heads even when teacher heads are split."""
        layout = DsaQueryLayout(segments=((0, 2, 0, 2, 0),))
        with self.assertRaisesRegex(ValueError, "complete student heads"):
            loss_impl._cann_kl(
                self.query.bfloat16(), self.key.bfloat16(), self.weights, self.query.transpose(1, 2),
                self.key, self.indices, torch.zeros(8), attention_scale=1., loss_coeff=1.,
                layout=layout, reduce_sum=Mock(),
            )

    def test_cann_accepts_main_head_shards_and_rejects_candidate_pool(self):
        """Feature: Independent main attention heads under TP.
        Description: Exercise sharded heads with a local sink vector and both selection layouts.
        Expectation: Ordinary selection calls the kernel, hierarchical selection remains unsupported.
        """
        layout = DsaQueryLayout(segments=((0, 2, 0, 2, 0),), head_sharded=True)
        query = torch.ones(1, 8, 2, 512, dtype=torch.bfloat16)
        with patch.object(sparse_ops, "supports_fused_attention_inputs", return_value=True), \
                patch.object(sparse_ops, "sparse_flash_mla", return_value=query) as kernel:
            output = sparse_ops._cann_attention(query, self.key, None, None, torch.zeros(8), scale=1.,
                                                window=128, layout=layout, global_sequence_length=2)
            self.assertIs(output, query)
            for sharded in (False, True):
                candidate = replace(layout, head_sharded=sharded, candidate_pool=True)
                with self.assertRaisesRegex(ValueError, "ordinary TopK"):
                    sparse_ops._cann_attention(query, self.key, None, None, torch.zeros(8), scale=1.,
                                               window=128, layout=candidate, global_sequence_length=2)
            kernel.assert_called_once()

    def test_cpu_baseline_never_loads_optional_operators(self):
        """The eager baseline produces gradients without querying optional packages."""
        module = CompressedSparseAttention2(module=_source())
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
        module = CompressedSparseAttention2(module=_source())
        query = torch.ones(1, 1, 2, 512)
        with patch.object(sparse_ops, "_select_for_call", return_value=sparse_ops._cann_attention), patch.object(
                sparse_ops, "supports_fused_attention_inputs", return_value=True):
            with patch.object(sparse_ops, "sparse_flash_mla", side_effect=RuntimeError("native failure")):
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

    def test_replacement_uses_process_configuration(self):
        """The same CSA2 layer consults the active backend on every call."""
        self.addCleanup(ops.set_backends, ops.get_backends())
        module = CompressedSparseAttention2(module=_source(True))
        for config in ({}, {"dsa_indexer": "native"}):
            ops.set_backends(config)
            indices, candidates = module.indexer._select_indices(
                self.query, self.key, self.weights, None, 0, None, None, None,
            )
            torch.testing.assert_close(indices, self.indices)
            self.assertIsNone(candidates)
            self.assertIn(("dsa_indexer", "compressed_causal_topk", "native"), ops.used_backends())

    def test_zero_loss_does_not_require_an_unused_kernel(self):
        """A zero objective is not an attempted fused calculation."""
        query = self.query.clone().requires_grad_()
        loss = dsa_indexer_kl(
            query, self.key, self.weights, torch.ones(1, 1, 2, 128), self.key,
            self.indices, torch.zeros(1), attention_scale=1., loss_coeff=0.,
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
        selected = dsa_indexer(
            torch.ones(1, 8, 1, 2), torch.ones(1, 3, 2), torch.ones(1, 8, 1),
            sparse_count=3, layout=DsaQueryLayout(
                compress_ratio=2, segments=packed.indexer_segments(2),
                minimum_key_indices=packed.minimum_key_indices(torch.device("cpu"), 2),
            ),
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
        module = CompressedSparseAttention2(module=source)
        query = torch.ones(1, 1, 1, 512, requires_grad=True)
        key = torch.empty(1, 0, 512, requires_grad=True)
        indices = torch.empty(1, 1, 0, dtype=torch.int32)
        with patch.object(sparse_ops, "_select_for_call", return_value=sparse_ops._cann_attention), patch.object(
                sparse_ops, "supports_fused_attention_inputs", return_value=True):
            with patch.object(sparse_ops, "sparse_flash_mla", return_value=query.transpose(1, 2)):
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
        module = CompressedSparseAttention2(module=source)
        query = torch.ones(1, 1, 4, 512)
        bank = torch.ones(1, 2, 512)
        indices = torch.full((1, 4, 3), -1, dtype=torch.int32)
        with patch.object(sparse_ops, "_select_for_call", return_value=sparse_ops._cann_attention), patch.object(
                sparse_ops, "supports_fused_attention_inputs", return_value=True):
            with patch.object(sparse_ops, "sparse_flash_mla", return_value=query.transpose(1, 2)) as native:
                output = module._run_sparse_attention(  # pylint: disable=protected-access
                    query, query, bank, indices, 4, 8, None, ((0, 2, 1, 2, 1), (2, 4, 2, 3, 0)),
                    raw_key_offset=3, main_key_offset=1, global_key_length=3,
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
        module = CompressedSparseAttention2(module=self.source)
        query = torch.randn(2, 2, 3, 32, dtype=torch.bfloat16, requires_grad=True)
        raw = torch.randn(2, 1, 5, 32, dtype=torch.bfloat16, requires_grad=True)
        main = torch.randn(2, 3, 32, dtype=torch.bfloat16, requires_grad=True)
        raw_cache = CSA2CacheQuantizer("swa_kv").quantize(raw)
        main_cache = CSA2CacheQuantizer("main_kv").quantize(main)
        topk = torch.tensor([[[0, 1], [1, 2], [2, -1]], [[0, -1], [1, 1], [2, 0]]])
        with patch.object(sparse_ops, "reference_sparse_attention", wraps=reference_sparse_attention) as reference:
            output = module._run_sparse_attention(  # pylint: disable=protected-access
                query, raw_cache, main_cache, topk, 2, 5, None, ((0, 3, 0, 5, 0),),
            )
        reference.assert_called_once()
        self.assertIs(type(reference.call_args.args[1]), torch.Tensor)
        gradients = torch.autograd.grad(output.float().square().sum(), (query, raw, main, module.sinks))

        query_ref = query.detach().requires_grad_()
        raw_ref = CSA2CacheQuantizer.dequantize(raw_cache).detach().requires_grad_()
        main_ref = CSA2CacheQuantizer.dequantize(main_cache).detach().requires_grad_()
        sinks_ref = module.sinks.detach().requires_grad_()
        bank = torch.cat((raw_ref, main_ref.unsqueeze(1)), dim=2)
        window = build_sliding_window_indices(2, 3, 3, query.device, query_offset=2, key_length=5)
        indices = torch.cat((window, torch.where(topk >= 0, topk + 5, -1)), dim=-1)
        expected = reference_sparse_attention(query_ref, bank, indices, sinks_ref, .2)
        expected_gradients = torch.autograd.grad(
            expected.float().square().sum(), (query_ref, raw_ref, main_ref, sinks_ref),
        )
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        for observed, target in zip(gradients, expected_gradients):
            torch.testing.assert_close(observed, target, rtol=0, atol=0)

    def test_fused_decodes_packed_banks_before_original_smla_and_keeps_ste(self):
        """The fused call receives BF16 banks and its gradient reaches both producers."""
        self.source.compress_ratio = 2
        module = CompressedSparseAttention2(module=self.source)
        query = torch.ones(1, 2, 2, 32, dtype=torch.bfloat16, requires_grad=True)
        raw = torch.ones(1, 1, 3, 32, dtype=torch.bfloat16, requires_grad=True)
        main = torch.ones(1, 2, 32, dtype=torch.bfloat16, requires_grad=True)
        topk = torch.zeros(1, 2, 2, dtype=torch.int32)

        def fused_stub(q, raw_bank, main_bank, indices, sinks, *args):
            """Use a differentiable stand-in for SMLA's Q/KV/sink outputs."""
            del indices, args
            return (q.transpose(1, 2) + raw_bank.mean(dim=2).unsqueeze(1)
                    + main_bank.mean(dim=1).view(1, 1, 1, 32) + sinks.view(1, 1, 2, 1))

        with patch.object(sparse_ops, "_select_for_call", return_value=sparse_ops._cann_attention), patch.object(
                sparse_ops, "supports_fused_attention_inputs", return_value=True):
            with patch.object(sparse_ops, "sparse_flash_mla", side_effect=fused_stub) as fused:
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

    def test_fused_forward_shares_main_decode_without_teacher_gradients(self):
        """One layer reuses its decoded Main bank while shared storage remains packed."""
        module = CompressedSparseAttention2(module=_source(index_source=True))
        query = torch.ones(1, 1, 2, 32, dtype=torch.bfloat16, requires_grad=True)
        main = torch.ones(1, 2, 32, dtype=torch.bfloat16, requires_grad=True)
        cache = CSA2CacheQuantizer("main_kv").quantize(main)
        indices = torch.zeros(1, 2, 2, dtype=torch.int32)
        student = torch.ones(1, 2, 1, 16, requires_grad=True)
        indexed = SimpleNamespace(owner_index_key=None, index_query=student, index_key=torch.ones(1, 2, 16),
                                  merge_weight=torch.ones(1, 2, 1), topk_indices=indices)
        inputs = SimpleNamespace(query=query, key_value=torch.ones(1, 1, 2, 32, dtype=torch.bfloat16),
                                 indexer_output=indexed, raw_key_offset=0)
        document = SimpleNamespace(query_segments=((0, 2, 0, 2, 0),), query_offset=0, global_length=2,
                                   segment_starts=None, raw_document_starts=(), global_key_length=2)
        state = attention_impl.SharedCompressedAttentionState()
        state.publish_compressed_kv(0, cache)
        state.publish_topk_indices(0, indices)

        def attention_stub(q, raw_bank, bank, *_args):
            del raw_bank
            return q.transpose(1, 2) + bank.mean(dim=1).view(1, 1, 1, 32)

        def teacher_stub(index_q, index_key, merge_weight, teacher_query, bank, *_args):
            del index_key, merge_weight, teacher_query
            return index_q.sum() * bank.float().sum()

        with (
            patch.multiple(module, _validate_forward_inputs=Mock(return_value=(state, None, 1, 2)),
                           prepare_document_inputs=Mock(return_value=document),
                           prepare_attention_inputs=Mock(return_value=None),
                           exchange_attention=Mock(return_value=inputs), _project_output=lambda output, *_args: output),
            patch.object(sparse_ops, "_select_for_call", return_value=sparse_ops._cann_attention), patch.object(
                sparse_ops, "supports_fused_attention_inputs", return_value=True),
            patch.object(sparse_ops, "sparse_flash_mla", side_effect=attention_stub) as attention_call,
            patch.object(loss_impl, "_select_for_call", return_value=loss_impl._cann_kl),
            patch.object(loss_impl, "_indexer_kl_input_error", return_value=None),
            patch.object(loss_impl, "validate_fused_kl_inputs"),
            patch.object(loss_impl, "sparse_lightning_indexer_kl_loss", side_effect=teacher_stub) as teacher_call,
            patch.object(cache_ops, "dequantize_main_kv", wraps=cache_ops.dequantize_main_kv) as decode,
        ):
            output, _ = module(torch.ones(1, 2, 2), {"compress": (None, None)}, None, None,
                               kl_token_valid_mask=torch.ones(1, 2, dtype=torch.bool))
        self.assertEqual(state.kl_partition.groups, ())
        self.assertIs(teacher_call.call_args.args[0], student)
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

        dense_loss = dsa_indexer_kl(
            *dense_inputs, teacher_query, dense_main, indices, sinks, **options,
        )
        with patch.object(loss_impl.CSA2CacheQuantizer, "dequantize", side_effect=AssertionError("dense KL read")):
            with patch.object(cache_ops, "dequantize_main_kv", wraps=cache_ops.dequantize_main_kv) as unpack:
                packed_loss = dsa_indexer_kl(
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
                        old_loss = dsa_indexer_kl(*inputs, **options)
                    old_grads = torch.autograd.grad(old_loss, (*students, *teachers), allow_unused=True)
                    with patch.object(cache_ops, "dequantize_main_kv", wraps=cache_ops.dequantize_main_kv) as codec:
                        with patch.object(loss_impl.CSA2CacheQuantizer, "dequantize_selected",
                                          side_effect=AssertionError("repeated selected decode")):
                            new_loss = dsa_indexer_kl(*inputs, **options)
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
                            loss = dsa_indexer_kl(*inputs, **options)
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(full.call_count, int(full_decode))
                self.assertEqual(selected.call_count, 0 if full_decode else 3)

    def test_reference_kl_empty_teacher_matches_zero_rows_without_decoding(self):
        """An empty received teacher still supplies zero rows for valid student IDs."""
        inputs, main = self._low_precision_inputs(torch.bfloat16, teacher_length=0)
        options = {"attention_scale": .25, "loss_coeff": .7, "query_chunk_size": 2}
        dense_inputs = (*inputs[:4], torch.zeros_like(inputs[1]), *inputs[5:])
        expected = dsa_indexer_kl(*dense_inputs, **options)
        expected_grads = torch.autograd.grad(expected, inputs[:3])
        with patch.object(loss_impl.CSA2CacheQuantizer, "dequantize", side_effect=AssertionError("empty full read")):
            with patch.object(cache_ops, "dequantize_main_kv", side_effect=AssertionError("empty codec read")):
                observed = dsa_indexer_kl(*inputs, **options)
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
                        loss = dsa_indexer_kl(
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
        with patch.object(loss_impl, "_select_for_call", return_value=loss_impl._cann_kl), patch.object(
                loss_impl, "_indexer_kl_input_error", return_value=None), patch.object(
                loss_impl, "validate_fused_kl_inputs") as validate:
            with patch.object(loss_impl, "sparse_lightning_indexer_kl_loss", return_value=query.sum()) as fused:
                with patch.object(cache_ops, "dequantize_main_kv", wraps=cache_ops.dequantize_main_kv) as unpack:
                    result = dsa_indexer_kl(
                        query, key, weights, teacher_query, cache, indices, sinks,
                        attention_scale=.25, loss_coeff=.7, layout=DsaQueryLayout(segments=((0, 2, 0, 5, 0),)),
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
                self.assertEqual(count, sum(lengths) // size)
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

    def test_context_requires_matching_cp_and_tp(self) -> None:
        """Both the communication axis and declared topology axes must match the job."""
        for built_cp, job_cp in ((1, 2), (2, 1), (2, 4)):
            with self.subTest(built_cp=built_cp, job_cp=job_cp):
                module = CompressedSparseAttention2(module=_source(True), context={"cp_size": built_cp})
                validate_family_context(module, {"cp_size": built_cp})
                with self.assertRaisesRegex(ValueError, rf"cp={built_cp}, job requires {job_cp}"):
                    validate_family_context(module, {"cp_size": job_cp})
                with self.assertRaisesRegex(ValueError, "tp=1, job requires 2"):
                    validate_family_context(module, {"cp_size": built_cp, "tp_size": 2})

    def test_rejects_obsolete_or_incomplete_source_without_mutation(self) -> None:
        """Regression case.

        Feature: V4.1 adoption.
        Description: Reject invalid sources.
        Expectation: Source state is preserved.
        """
        for obsolete in (True, False):
            with self.subTest(obsolete=obsolete):
                source = _source()
                parameter = source.sinks
                if obsolete:
                    source.q_b_norm = nn.Identity()
                    message = "q_b_norm"
                else:
                    del source.compress_ratio
                    message = "compress_ratio"
                with self.assertRaisesRegex(ValueError, message):
                    CompressedSparseAttention2(module=source)
                self.assertIs(source.sinks, parameter)
                self.assertEqual(hasattr(source, "q_b_norm"), obsolete)

    def test_source_identity_and_local_tp_cp_class_entries(self) -> None:
        """Source state survives local, TP and CP class selection."""
        for cp_size, tp_size in product((1, 2), (1, 2)):
            with self.subTest(cp=cp_size, tp=tp_size):
                source = CompressedSparseAttention2(module=_source(True))
                source.register_buffer("calibration", torch.ones(1), persistent=False)
                source.sinks.requires_grad_(False)
                source.eval()
                source.indexer.q_b_proj.train()
                selected = CompressedSparseAttention2(
                    module=source, context={"cp_size": cp_size, "tp_size": tp_size},
                )
                expected = "cp" if cp_size > 1 else "tp" if tp_size > 1 else "local"
                expected_class = {"local": family.QuantizedCompressedSparseAttention2Module,
                                  "tp": family._TPCompressedSparseAttention2,
                                  "cp": family.CPCompressedSparseAttention2}[expected]
                resolved = get_family_build_info(selected).resolved
                self.assertEqual(resolved.variant, expected)
                self.assertIs(resolved.constructor, expected_class)
                self.assertIs(type(selected), expected_class)
                self.assertEqual(source.state_dict().keys(), selected.state_dict().keys())
                for name, parameter in source.named_parameters():
                    self.assertIs(selected.get_parameter(name), parameter)
                self.assertIs(selected.calibration, source.calibration)
                self.assertFalse(selected.training)
                self.assertTrue(selected.indexer.q_b_proj.training)
                self.assertFalse(selected.sinks.requires_grad)
                self.assertNotIn("calibration", selected.state_dict())

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_linear_replacement_pipeline(self, mxfp8_probe: Mock, hif8_probe: Mock) -> None:
        """Explicit paths preserve parameters, modes and independent cache QAT through the config pipeline."""
        del mxfp8_probe, hif8_probe
        names = ["q_a_proj", "indexer.q_b_proj", "compressor.wkv"]
        for fmt, strategy in (("mxfp8", MXFP8LinearStrategy), ("hif8", HiFloat8LinearStrategy)):
            config = resolve_config({
                "model": {"_target_": "torch.nn.Identity"},
                "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.01},
                "training": {"low_precision": {"enabled": True, "dtype_schemes": {
                    "main_kv": {"act_format": "fp4_e2m1", "scale_format": "e4m3"},
                    "swa_kv": {"act_format": "fp8_e4m3"}, "indexer_qk": {"act_format": "mxfp4"},
                }}},
                "plan_overrides": [{"match": "attn", "replace": {"kind": "module", "implementation": {
                    "_target_": "hyper_parallel.components.modules.CompressedSparseAttention2",
                    "linear_format": fmt, "quantized_linears": names,
                }}}],
            })
            policy = config.training.low_precision
            rules = entries_to_module_replacements(config.plan_overrides, low_precision_config=policy)
            for cp_size, index_source in product((1, 2), (False, True)):
                with self.subTest(fmt=fmt, cp_size=cp_size, index_source=index_source):
                    model = nn.Module()
                    model.attn = _projection_source(index_source).eval()
                    model.attn.compressor = nn.Module()
                    model.attn.compressor.wkv = nn.Linear(32, 64)
                    if index_source:
                        model.attn.indexer.q_b_proj.train()
                    model.attn.q_a_proj.weight.requires_grad_(False)
                    original = dict(model.attn.named_parameters())
                    context = {"cp_size": cp_size, "cp": cp_size > 1, "low_precision": policy}
                    selected = _apply_module_replacement_actions(
                        model, rules, context=context, weights_mapping=[],
                    )[0].attn
                    expected = set(names) - ({"indexer.q_b_proj"} if not index_source else set())
                    actual = {name for name, child in selected.named_modules() if isinstance(child, LowPrecisionLinear)}
                    self.assertEqual(actual, expected)
                    self.assertEqual(selected.state_dict().keys(), original.keys())
                    for name, parameter in original.items():
                        self.assertIs(selected.get_parameter(name), parameter)
                    self.assertIsInstance(selected.q_a_proj.strategy, strategy)
                    self.assertFalse(selected.training)
                    self.assertFalse(selected.q_a_proj.weight.requires_grad)
                    self.assertEqual(isinstance(selected, family.CPCompressedSparseAttention2), cp_size > 1)
                    self.assertIs(selected._main_kv_qat_strategy.format_config, policy.main_kv)
                    self.assertIs(selected._swa_kv_qat_strategy.format_config, policy.swa_kv)
                    if index_source:
                        self.assertTrue(selected.indexer.q_b_proj.training)
                        self.assertIsNotNone(selected.indexer._qk_policy)

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_invalid_linear_selection_leaves_source_unchanged(self, runtime_probe: Mock) -> None:
        """Reject malformed, unsupported and unaligned targets without installing partial replacements."""
        del runtime_probe
        cases = (
            ({"linear_format": "mxfp8"}, ValueError, "explicitly configured"),
            ({"quantized_linears": ["q_a_proj"]}, ValueError, "requires linear_format"),
            ({"linear_format": "unknown", "quantized_linears": ["q_a_proj"]}, ValueError, "linear_format"),
        )
        for options, error, message in cases:
            with self.subTest(options=options), self.assertRaisesRegex(error, message):
                CompressedSparseAttention2(module=_projection_source(), **options)
        for names, error, message in (([], ValueError, "quantized_linears"),
                                      (["q_a_proj", "q_a_proj"], ValueError, "quantized_linears"),
                                      (["q_a_proj", "missing"], ValueError, "does not exist"),
                                      (["q_a_proj", "o_a_proj"], NotImplementedError, "grouped BMM"),
                                      (["indexer.q_b_proj", "indexer"], TypeError, "exact nn.Linear"),
                                      (["indexer.q_b_proj", "q_b_proj"], ValueError, "not tile aligned")):
            source = _projection_source()
            source.q_b_proj = nn.Linear(31, 64)
            original = source.indexer.q_b_proj
            with self.subTest(names=names), self.assertRaisesRegex(error, message):
                CompressedSparseAttention2(module=source, linear_format="mxfp8", quantized_linears=names)
            self.assertIs(source.indexer.q_b_proj, original)
            self.assertIs(type(source.q_a_proj), nn.Linear)

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_projection_training_reuses_and_refreshes_prepared_weights(
            self, mxfp8_probe: Mock, hif8_probe: Mock) -> None:
        """Prepare once, reuse in compute, and refresh from the updated FP32 main weight."""
        for format_name in ("mxfp8", "hif8"):
            with self.subTest(format_name=format_name):
                source = _projection_source()
                reference = nn.Linear(32, 64, bias=False)
                reference.load_state_dict(source.q_a_proj.state_dict())
                selected = CompressedSparseAttention2(
                    module=source, linear_format=format_name,
                    quantized_linears=["q_a_proj"],
                )
                projection = selected.q_a_proj
                strategy = projection.strategy
                main_weight = nn.Parameter(projection.weight.detach().float().clone())
                optimizer = torch.optim.SGD([main_weight], lr=0.01, foreach=False, fused=False)
                reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01, foreach=False, fused=False)
                quantizers = ((strategy.quantizer,) if format_name == "mxfp8" else
                              (strategy.input_quantizer, strategy.weight_quantizer, strategy.grad_output_quantizer))
                with ExitStack() as stack:
                    weight_quantizer = quantizers[0] if format_name == "mxfp8" else quantizers[1]
                    if format_name == "mxfp8":
                        stack.enter_context(patch.object(weight_quantizer, "_npu_ops", IdentityMXOps()))
                    else:
                        for quantizer in quantizers:
                            stack.enter_context(patch.object(
                                quantizer, "quantize", side_effect=IdentityQuantizer().quantize))
                    prepare = stack.enter_context(patch.object(
                        weight_quantizer, "quantize_parameter", wraps=weight_quantizer.quantize_parameter))
                    stack.enter_context(patch.object(strategy, "matmul", side_effect=_cpu_quant_matmul))
                    # Pylint cannot resolve these PyTorch tensor/builtin callables.
                    # pylint: disable=not-callable
                    projection.weight = nn.Parameter(prepare(main_weight.detach().to(torch.bfloat16)))
                    projection.weight.quantizer = weight_quantizer
                    prepared_weight = projection.weight
                    row_data, col_data = prepared_weight.row_data, prepared_weight.col_data
                    for step in range(2):
                        inputs = torch.ones(2, 3, 32, dtype=torch.bfloat16, requires_grad=True)
                        reference_inputs = inputs.detach().clone().requires_grad_()
                        weight_before = main_weight.detach().clone()
                        optimizer.zero_grad()
                        projection.zero_grad(set_to_none=True)
                        reference_optimizer.zero_grad()
                        output = projection(inputs)
                        expected = torch.nn.functional.linear(reference_inputs, reference.weight.to(torch.bfloat16))
                        # pylint: enable=not-callable
                        torch.testing.assert_close(output, expected)
                        output.sum().backward()
                        expected.sum().backward()
                        torch.testing.assert_close(inputs.grad, reference_inputs.grad)
                        torch.testing.assert_close(projection.weight.grad.float(), reference.weight.grad)
                        self.assertEqual(prepare.call_count, step + 1)
                        main_weight.grad = projection.weight.grad.float()
                        optimizer.step()
                        reference_optimizer.step()
                        with torch.no_grad():
                            projection.weight.copy_(main_weight)
                        self.assertEqual(prepare.call_count, step + 2)
                        self.assertIs(projection.weight, prepared_weight)
                        self.assertIs(projection.weight.row_data, row_data)
                        self.assertIs(projection.weight.col_data, col_data)
                        torch.testing.assert_close(main_weight, reference.weight)
                        torch.testing.assert_close(row_data, reference.weight.to(torch.bfloat16))
                        torch.testing.assert_close(col_data, row_data)
                        self.assertFalse(torch.equal(main_weight, weight_before))
        self.assertTrue(mxfp8_probe.called)
        self.assertTrue(hif8_probe.called)

    def test_quantized_index_key_rejects_prefix_transport_before_binding(self):
        """An unsupported packed cache route must fail before submitting collectives."""
        source = CompressedSparseAttention2(module=_source(index_source=True))
        policy = Mock()
        source.indexer.set_qk_policy(policy)
        gathered = CompressedSparseAttention2(module=source, context={"cp_size": 2})
        self.assertIs(gathered.indexer._qk_policy, policy)
        with self.assertRaisesRegex(NotImplementedError, "quantized Index K"):
            CompressedSparseAttention2(module=source, context={"cp_size": 2}, index_k_comm="all_to_all_v")

    def test_prepared_plan_is_bound_to_call_and_validates_document_and_transport(self):
        """Keep two live micro-batch plans independent and reject stale metadata."""
        module = CompressedSparseAttention2(module=_source(True), context={"cp_size": 2},
                                            index_k_comm="all_to_all_v")
        module.bind_parallel(ParallelBinding(MeshBinding(SimpleNamespace(tp_size=1)),
                                             cp_context=SimpleNamespace(size=2, rank=1)))
        config = CPBatchPlanConfig(2, 1, ratios=(1,), windows=(128,), index_k_comm="all_to_all_v")
        documents = []
        for lengths in ((3, 5), (1, 7)):
            packed = SharedCompressedPackedSequence(torch.tensor([0, lengths[0], 8]), 4, 4, 8)
            document = module.prepare_document_inputs(torch.zeros(1, 4, 2), torch.arange(4).unsqueeze(0), packed)
            plan = prepare_cp_batch(lengths, config)
            bound = module.attach_batch_plan(document, plan)
            self.assertIsNone(document.batch_plan)
            self.assertIs(bound.batch_plan, plan)
            self.assertIs(module.indexer_runtime_options(bound, attention_impl.SharedCompressedAttentionState())[
                "prepared_batch"], plan)
            documents.append(bound)
        self.assertEqual(documents[0].batch_plan.lengths, (3, 5))
        with self.assertRaisesRegex(ValueError, "document lengths"):
            module.attach_batch_plan(documents[1], documents[0].batch_plan)
        mismatched = prepare_cp_batch((3, 5), replace(config, index_k_comm="all_gather"))
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            module.attach_batch_plan(documents[0], mismatched)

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

    def test_tp_rejects_uneven_main_heads_or_output_groups(self) -> None:
        """TP still shards both main projections when the Indexer is replicated."""
        context = FamilyShardingContext(("tp", "cp"), {"tp": 2, "cp": 1}, {})
        for heads, groups in ((3, 2), (4, 1)):
            with self.subTest(heads=heads, groups=groups):
                source = _projection_source()
                source.num_heads = heads
                source.config.o_groups = groups
                module = CompressedSparseAttention2(module=source, context={"tp_size": 2})
                layout = family._sharding(module=module, module_fqn="", member=None, context=context)
                with self.assertRaisesRegex(ValueError, "main heads and output groups must be divisible by TP"):
                    validate_parallel_module(module, family._parallel_spec(module=module, member=None), layout, context)

    def test_tp_keeps_complete_indexer_heads(self):
        """Feature: Shared Indexer TP layout
        Description: Bind a sharded main attention and a replicated Indexer with both loss layouts.
        Expectation: The loss value stays fixed and only the SUM layout divides replica gradients.
        """
        for loss_parallel, divisor in ((True, 2), (False, 1)):
            source = _projection_source()
            source.num_heads = source.config.o_groups = 2
            source.sinks = nn.Parameter(torch.zeros(2))
            source.indexer.global_num_heads = 1
            module = CompressedSparseAttention2(module=source, context={"tp_size": 2})
            context = FamilyShardingContext(("tp", "cp"), {"tp": 2, "cp": 1}, {})
            layout = family._sharding(module=module, module_fqn="", member=None, context=context)
            family._validate_layout(module=module, sharding=layout, context=context)
            for name in ("indexer.q_b_proj.weight", "indexer.weights_proj.weight"):
                self.assertTrue(layout.params[name]["tp"].is_replicate())
            self.assertEqual(layout.params["sinks"]["tp"], Shard(0))
            self.assertEqual(layout.params["q_b_proj.weight"]["tp"], Shard(0))
            module.bind_parallel(SimpleNamespace(mesh_binding=SimpleNamespace(
                mesh_context=SimpleNamespace(tp_size=2, loss_parallel=loss_parallel),
                axis_mesh=lambda _axis: SimpleNamespace(get_group=lambda: None),
            )))
            loss = torch.tensor(1.5, requires_grad=True)
            query = torch.zeros(1, 1, 2, 512)
            student = CSA2IndexerOutput(
                index_query=query.transpose(1, 2), index_key=query[:, 0], merge_weight=torch.ones(1, 2, 1),
                topk_indices=torch.tensor([[[0], [1]]]), candidate_blocks=None,
            )
            with patch.object(attention_impl, "dsa_indexer_kl", return_value=loss) as adapter, \
                    patch.object(attention_impl, "aux_loss_auto_scale", side_effect=lambda _, aux: aux):
                actual = module._apply_indexer_loss(student, query, query[:, 0], ((0, 2, 0, 2, 0),))
            self.assertIsNone(adapter.call_args.kwargs.get("reduce_sum"))
            self.assertIs(adapter.call_args.kwargs["teacher_reduce_sum"], module.head_reducer())
            torch.testing.assert_close(actual, loss)
            actual.backward()
            torch.testing.assert_close(loss.grad, torch.tensor(1. / divisor))

    def test_tp_indexer_selects_locally_and_rejects_sharded_projections(self):
        """A replicated student needs no score reduction before TopK."""
        source = _projection_source()
        source.num_heads = source.config.o_groups = 2
        module = CompressedSparseAttention2(module=source, context={"tp_size": 2})
        module.bind_parallel(SimpleNamespace(mesh_binding=SimpleNamespace(
            mesh_context=SimpleNamespace(tp_size=2, loss_parallel=False),
            axis_mesh=lambda _axis: SimpleNamespace(get_group=lambda: None),
        )))
        tensor = torch.ones(1, 2, 2)
        document = attention_impl.CSA2DocumentInputs(None, 0, 2, None, None, None, None, 2)
        selected = CSA2IndexerOutput(torch.tensor([[[0], [1]]]), tensor, None, tensor, tensor)
        with patch.object(module.indexer, "forward", return_value=selected) as indexer:
            module._run_indexer(tensor, tensor, tensor, {"compress": (tensor, tensor)},
                                attention_impl.SharedCompressedAttentionState(), document)
        self.assertIsNone(indexer.call_args.kwargs.get("reduce_sum"))
        context = FamilyShardingContext(("tp", "cp"), {"tp": 2, "cp": 1}, {})
        layout = family._sharding(module=module, module_fqn="", member=None, context=context)
        layout.params["indexer.weights_proj.weight"]["tp"] = Shard(0)
        with self.assertRaisesRegex(ValueError, "CSA2"):
            family._validate_layout(module=module, sharding=layout, context=context)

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
            CompressedSparseAttention2(module=source, context={"tp_size": 2}, indexer_load_balance="zigzag")
        cp = CompressedSparseAttention2(module=source, context={"cp_size": 2})
        with self.assertRaisesRegex(RuntimeError, "must be bound"):
            cp.query_partition(2, torch.arange(2).unsqueeze(0))
