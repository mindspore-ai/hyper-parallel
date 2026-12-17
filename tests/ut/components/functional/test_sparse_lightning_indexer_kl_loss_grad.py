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
"""Numerical and interface regressions for compressed Indexer/KL fusion."""

import sys
import unittest
from types import ModuleType
from unittest.mock import patch

import torch
from torch.utils.checkpoint import DefaultDeviceType

from hyper_parallel.components.ops.impl.dsa import _lightning_indexer as indexer_ops
from hyper_parallel.components.ops.impl.dsa import _sparse_flash_mla as attention_ops
from hyper_parallel.components.ops.impl.dsa import _sparse_lightning_indexer_kl_loss_grad as kl_ops
from hyper_parallel.components.ops.impl.dsa._lightning_indexer import (
    _bsnd_indexer_metadata, _load_indexer_op, _load_indexer_metadata_op, lightning_indexer, sort_key_indices,
)
from hyper_parallel.components.ops.impl.dsa._sparse_flash_mla import (
    _attention_metadata, _SparseFlashMla, _load_attention_ops,
)
from hyper_parallel.components.csa_layout import _device_lengths, csa_tnd_plan, pack_ranges, causal_prefix_plan
from hyper_parallel.components.ops.impl.dsa._sparse_lightning_indexer_kl_loss_grad import (
    _SparseLightningIndexerKLLoss, _load_kl_ops, _stable_prediction_log, causal_attention_teacher,
    compressed_attention_teacher,
)
from hyper_parallel.core.activation_memory import CheckpointPolicy, checkpoint
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence,
)
from hyper_parallel.components.ops import dsa_indexer_kl, compressed_sparse_teacher
from hyper_parallel.components.ops.impl import compressed_sparse_teacher as teacher_ops
from hyper_parallel.components.ops.impl.dsa import _utils as sparse_utils
from hyper_parallel.components.ops.impl.dsa._utils import gather_selected_keys, gather_selected_keys_fp32, teacher_bank
from hyper_parallel.components.ops import DsaQueryLayout, dsa_indexer


def _emulate_cann(lse, norm):
    """Use CPU test doubles for the CANN kernels at the dispatcher boundary."""
    def run(query, key, indices, sinks, **kwargs):
        kernels = (lse, unittest.mock.Mock(), norm, unittest.mock.Mock())
        return teacher_ops._cann_mass(query, key, indices, sinks, kwargs["scale"], kwargs["sequence_layout"], kernels)
    return patch.object(teacher_ops, "_select_for_call", return_value=run)


def _scalar_reference(query, key, weights, attention_query, main_key, indices, sinks):
    """Independent differentiable student and detached dense selected teacher."""
    batch = torch.arange(query.shape[0]).view(-1, 1, 1)
    valid = indices >= 0
    selected = indices.clamp_min(0).long()
    dots = torch.einsum("bqhd,bqkd->bqhk", query, key[batch, selected]).relu()
    logits = (dots * weights.unsqueeze(-1)).sum(2).masked_fill(~valid, -1e9)
    with torch.no_grad():
        scores = torch.einsum("bhqd,bqkd->bhqk", attention_query, main_key[batch, selected]) * .5
        scores.masked_fill_(~valid.unsqueeze(1), -1e9)
        sink = sinks.view(1, -1, 1, 1).expand(*scores.shape[:-1], 1)
        teacher = torch.cat((scores, sink), -1).softmax(-1)[..., :-1]
        teacher = teacher.masked_fill(~valid.unsqueeze(1), 0).sum(1)
        teacher /= teacher.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    return (teacher * (teacher.clamp_min(torch.finfo(torch.float32).tiny).log()
                       - logits.log_softmax(-1))).sum() * (.7 / (query.shape[0]*query.shape[1]))


class TestSparseLightningIndexerKL(unittest.TestCase):
    """Cover padding, repeated keys, head weights, autocast and teacher underflow."""

    def test_attention_cache_supports_inference_then_training(self):
        """A validation forward must not poison residuals saved by later training."""
        metadata_modes = []

        def _metadata(*_args, **_kwargs):
            metadata_modes.append(torch.is_inference_mode_enabled())
            return torch.zeros(1, dtype=torch.int32)

        def _forward(query, **_kwargs):
            return query.clone(), torch.zeros(query.shape[:-1])

        def _backward(query, grad, *_args, **kwargs):
            del query
            torch.testing.assert_close(kwargs["metadata"], torch.ones(1, dtype=torch.int32))
            return (grad, torch.zeros_like(kwargs["ori_kv"]), torch.zeros_like(kwargs["cmp_kv"]),
                    torch.zeros_like(kwargs["sinks"]), None, None)

        operators = (_forward, _backward, _metadata)
        _attention_metadata.cache_clear()
        self.addCleanup(_attention_metadata.cache_clear)
        with (
            patch.object(attention_ops, "_load_attention_ops", return_value=operators),
            patch.object(attention_ops, "_uses_attention_grad_metadata", return_value=True),
            patch.object(
                attention_ops, "_load_attention_grad_metadata_op",
                return_value=lambda *_args, **_kwargs: torch.ones(1, dtype=torch.int32),
            ) as grad_metadata_loader,
        ):
            for ratio in (1, 2):
                query = torch.ones(1, 2, 1, 3, requires_grad=True)
                raw = torch.ones_like(query)
                main = torch.ones(1, 1, 1, 3)
                indices = torch.zeros(1, 2, 1, 1, dtype=torch.int32)
                sinks = torch.zeros(1)
                with torch.inference_mode():
                    _SparseFlashMla.apply(query, raw, main, indices, sinks, 1., ratio, 0, 128)
                actual = _SparseFlashMla.apply(query, raw, main, indices, sinks, 1., ratio, 0, 128)
                actual.sum().backward()
                torch.testing.assert_close(query.grad, torch.ones_like(query))
        grad_metadata_loader.assert_called()
        self.assertEqual(metadata_modes, [False, False])

    def test_original_token_attention_reuses_metadata_and_masks_empty_rows(self):
        """Original-token BSND/TND use the same A5 backward, without modifying routes."""
        def forward(query, **kwargs):
            self.assertIsNone(kwargs.get("cmp_kv"))
            return query.clone(), query.new_zeros(query.shape[:-1])

        def backward(query, grad, output, lse, **kwargs):
            del query, output, lse
            torch.testing.assert_close(kwargs["metadata"], torch.ones(1, dtype=torch.int32))
            return grad, torch.zeros_like(kwargs["ori_kv"]), None, torch.zeros_like(kwargs["sinks"]), None, None

        metadata = unittest.mock.Mock(return_value=torch.zeros(1, dtype=torch.int32))
        for layout in (None, causal_prefix_plan((1, 1), (2, 2))):
            with (
                self.subTest(layout=layout),
                patch.object(attention_ops, "_load_attention_ops", return_value=(forward, backward, metadata)),
                patch.object(attention_ops, "_uses_attention_grad_metadata", return_value=True),
                patch.object(attention_ops, "_load_attention_grad_metadata_op", return_value=metadata),
            ):
                metadata.side_effect = [torch.zeros(1, dtype=torch.int32), torch.ones(1, dtype=torch.int32)]
                query = torch.ones(1, 2, 2, 3, requires_grad=True)
                key = torch.ones(1, 4, 1, 3, requires_grad=True)
                indices = torch.tensor([[[[-1, -1]], [[0, -1]]]], dtype=torch.int32)
                original = indices.clone()
                lengths = torch.tensor([[[0], [1]]], dtype=torch.int32)
                output, lse = attention_ops.indexed_sparse_flash_mla(query, key, indices, lengths, .5, layout)
                self.assertFalse(lse.requires_grad)
                self.assertTrue(lse[:, 0].isneginf().all())
                torch.testing.assert_close(indices, original)
                torch.testing.assert_close(output[:, 0], torch.zeros_like(output[:, 0]))
                output.sum().backward()
                torch.testing.assert_close(query.grad[:, 0], torch.zeros_like(query.grad[:, 0]))
                torch.testing.assert_close(query.grad[:, 1], torch.ones_like(query.grad[:, 1]))
                self.assertEqual(metadata.call_args.kwargs["max_seqlen_ori_kv"], 4 if layout is None else 2)
                metadata.reset_mock()

    def test_attention_grad_metadata_is_enabled_only_on_a5(self):
        """Select the backward planner from the SoC generation, not quantization."""
        self.addCleanup(attention_ops._uses_attention_grad_metadata.cache_clear)
        cases = (
            ("Ascend950PR", True),
            ("Ascend950DT", True),
            ("Ascend910_9599", True),
            ("Ascend910B", False),
            ("Ascend910_93", False),
        )
        for device_name, expected in cases:
            with self.subTest(device_name=device_name):
                attention_ops._uses_attention_grad_metadata.cache_clear()
                with patch.object(attention_ops.torch, "npu", create=True) as npu:
                    npu.get_device_name.return_value = device_name
                    actual = attention_ops._uses_attention_grad_metadata(torch.device("cpu"))
                self.assertEqual(actual, expected)

    def test_attention_grad_metadata_matches_device_contract(self):
        """A2/A3 omit backward metadata while A5 builds it for BSND and TND."""
        metadata = torch.zeros(1, dtype=torch.int32)
        grad_metadata = torch.ones(1, dtype=torch.int32)
        plan = csa_tnd_plan(((0, 2, 0, 1, 0),), 2)
        self.assertIsNotNone(plan)
        for cached in (_attention_metadata, attention_ops._tnd_attention_metadata):
            self.addCleanup(cached.cache_clear)

        for uses_grad_metadata in (False, True):
            with self.subTest(uses_grad_metadata=uses_grad_metadata):
                for cached in (_attention_metadata, attention_ops._tnd_attention_metadata):
                    cached.cache_clear()
                with (
                    patch.object(
                        attention_ops, "_load_attention_ops",
                        return_value=(None, None, lambda *_args, **_kwargs: metadata),
                    ),
                    patch.object(
                        attention_ops, "_uses_attention_grad_metadata", return_value=uses_grad_metadata,
                    ),
                    patch.object(
                        attention_ops, "_load_attention_grad_metadata_op",
                        return_value=lambda *_args, **_kwargs: grad_metadata,
                    ) as grad_metadata_loader,
                ):
                    bsnd = _attention_metadata(torch.device("cpu"), 1, 2, 1, 3, 2, 1, 1, 2, 0, 128)
                    tnd = attention_ops._tnd_attention_metadata(
                        plan, torch.device("cpu"), 1, 3, ((0, 2),), 2, 128, True, 1,
                    )
                if uses_grad_metadata:
                    torch.testing.assert_close(bsnd[-1], grad_metadata)
                    torch.testing.assert_close(tnd[-1], grad_metadata)
                    self.assertEqual(grad_metadata_loader.call_count, 2)
                else:
                    self.assertIsNone(bsnd[-1])
                    self.assertIsNone(tnd[-1])
                    grad_metadata_loader.assert_not_called()

    def test_indexer_metadata_cache_reuses_only_matching_shapes(self):
        """Reuse BSND plans across inference/training; invalidate changed causal prefixes."""
        _bsnd_indexer_metadata.cache_clear()
        self.addCleanup(_bsnd_indexer_metadata.cache_clear)
        arguments = (torch.device("cpu"), 2, 32, 8, 128, 64, 4, 2, 1)
        with patch.object(indexer_ops, "_uses_indexer_metadata", return_value=True), \
                patch.object(indexer_ops, "_load_indexer_metadata_op") as loader:
            loader.return_value.side_effect = lambda *_args, **_kwargs: torch.zeros(1, dtype=torch.int32)
            with torch.inference_mode():
                cached = _bsnd_indexer_metadata(*arguments)
            self.assertIs(_bsnd_indexer_metadata(*arguments), cached)
            self.assertFalse(any(value.is_inference() for value in cached))
            self.assertEqual(loader.return_value.call_count, 1)
            changed_residual = _bsnd_indexer_metadata(*arguments[:-1], 0)
            changed_prefix = _bsnd_indexer_metadata(*arguments[:5], 65, *arguments[6:])
            self.assertIsNot(changed_residual, cached)
            self.assertIsNot(changed_prefix, cached)
            torch.testing.assert_close(changed_residual[0], torch.zeros(2, dtype=torch.int32))
            self.assertEqual(loader.return_value.call_count, 3)
        _bsnd_indexer_metadata.cache_clear()
        with patch.object(indexer_ops, "_uses_indexer_metadata", return_value=False), \
                patch.object(indexer_ops, "_load_indexer_metadata_op") as loader:
            cached = _bsnd_indexer_metadata(*arguments)
            self.assertIs(_bsnd_indexer_metadata(*arguments), cached)
            self.assertIsNone(cached[1])
            loader.assert_not_called()

    def test_attention_preserves_logical_topk_width(self):
        """SMLA must not interpret KL padding as additional selected keys."""
        widths = []

        def _metadata(*_args, **kwargs):
            widths.append(kwargs["cmp_topk"])
            return torch.zeros(1, dtype=torch.int32)

        def _forward(query, **kwargs):
            self.assertEqual(kwargs["cmp_sparse_indices"].shape[-1], widths[-1])
            return query.clone(), torch.zeros(query.shape[:-1])

        for cached in (_attention_metadata, attention_ops._tnd_attention_metadata):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)
        query = torch.ones(1, 8, 4, 512, dtype=torch.bfloat16)
        raw = torch.ones(1, 1, 132, 512, dtype=torch.bfloat16)
        main = torch.ones(1, 66, 512, dtype=torch.bfloat16)
        segments = ((0, 2, 0, 65, 0), (2, 4, 65, 66, 0))
        with (
            patch.object(attention_ops, "_load_attention_ops", return_value=(_forward, None, _metadata)),
            patch.object(attention_ops, "_uses_attention_grad_metadata", return_value=True),
            patch.object(
                attention_ops, "_load_attention_grad_metadata_op",
                return_value=lambda *_args, **_kwargs: torch.ones(1, dtype=torch.int32),
            ) as grad_metadata_loader,
        ):
            for width in (4, 64, 512):
                indices = torch.full((1, 4, width), -1, dtype=torch.int32)
                indices[:, :2, :min(width, 64)] = torch.arange(min(width, 64))
                indices[:, 3, 0] = 65
                for document_segments in (((0, 4, 0, 66, 0),), segments):
                    attention_ops.sparse_flash_mla(
                        query, raw, main, indices, torch.zeros(8), 512**-.5, 2, 128, 128, document_segments,
                    )
        grad_metadata_loader.assert_called()
        self.assertEqual(widths, [4, 4, 64, 64, 512, 512])

    def test_swa_only_attention_disables_compressed_mask(self):
        """BSND and packed TND must pass the native no-Main-KV mask contract."""
        metadata_modes = []
        forward_modes = []
        backward_modes = []

        def _metadata(*_args, **kwargs):
            metadata_modes.append(kwargs["cmp_mask_mode"])
            return torch.zeros(1, dtype=torch.int32)

        def _forward(query, **kwargs):
            forward_modes.append(kwargs["cmp_mask_mode"])
            self.assertIsNone(kwargs.get("cmp_kv"))
            return query.clone(), torch.zeros(query.shape[:-1])

        def _backward(query, grad, *_args, **kwargs):
            del query
            backward_modes.append(kwargs["cmp_mask_mode"])
            self.assertIsNone(kwargs.get("cmp_kv"))
            torch.testing.assert_close(kwargs["metadata"], torch.ones(1, dtype=torch.int32))
            return grad, torch.zeros_like(kwargs["ori_kv"]), None, torch.zeros_like(kwargs["sinks"]), None, None

        for cached in (_attention_metadata, attention_ops._tnd_attention_metadata):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)
        query = torch.ones(1, 8, 4, 512, dtype=torch.bfloat16, requires_grad=True)
        raw = torch.ones(1, 1, 4, 512, dtype=torch.bfloat16)
        sinks = torch.zeros(8)
        segments = (((0, 4, 0, 0, 0),), ((0, 2, 0, 0, 0), (2, 4, 0, 0, 0)))
        with (
            patch.object(attention_ops, "_load_attention_ops", return_value=(_forward, _backward, _metadata)),
            patch.object(attention_ops, "_uses_attention_grad_metadata", return_value=True),
            patch.object(
                attention_ops, "_load_attention_grad_metadata_op",
                return_value=lambda *_args, **_kwargs: torch.ones(1, dtype=torch.int32),
            ) as grad_metadata_loader,
        ):
            for document_segments in segments:
                output = attention_ops.sparse_flash_mla(
                    query, raw, None, None, sinks, 512**-.5, 0, 128, 0, document_segments,
                )
                output.sum().backward()
        grad_metadata_loader.assert_called()
        self.assertEqual(metadata_modes, [0, 0])
        self.assertEqual(forward_modes, [0, 0])
        self.assertEqual(backward_modes, [0, 0])

    def test_underflow_recovery_ignores_invalid_slots_and_empty_rows(self):
        """Only valid zero probabilities need stable recomputation."""
        query = torch.ones(1, 3, 1, 2)
        key = torch.tensor([[[1., 1.], [0., 0.]]])
        weights = torch.tensor([[[1000.], [1.], [1.]]])
        indices = torch.tensor([[[0, 1, -1], [0, -1, -1], [-1, -1, -1]]])
        prediction = torch.tensor([[[1., 0., 0.], [1., 0., 0.], [0., 0., 0.]]])
        actual = _stable_prediction_log(prediction, query, key, weights, indices, 1)
        torch.testing.assert_close(actual, torch.tensor([[[0., -2000., 0.], [0., 0., 0.], [0., 0., 0.]]]))

    def test_prefix_teacher_matches_selected_teacher(self):
        """Cover partial/full transition, a zero row, and odd CP offsets."""
        torch.manual_seed(975)
        for ratio, offset, length in ((1, 0, 19), (2, 0, 33), (2, 7, 19)):
            width = 8
            key_length = (offset+length)//ratio
            query = torch.randn(1, 3, length, 8)
            key = torch.randn(1, key_length, 8)
            sinks = torch.tensor([-2., 1., 4.])
            indices = torch.full((1, length, width), -1, dtype=torch.int64)
            for row in range(length):
                selected = torch.randperm((offset+row+1)//ratio)[:width].sort().values
                indices[0, row, :selected.numel()] = selected
            expected = compressed_attention_teacher(query, key, indices, sinks, .5)
            for chunk_size in (1, 4, 256):
                actual = causal_attention_teacher(
                    query, key, indices, sinks, .5, ratio, (offset+length)%ratio, chunk_size,
                )
                torch.testing.assert_close(actual, expected)

    def test_tp_teacher_reduces_once_before_normalizing(self):
        """Feature: TP teacher normalization
        Description: Split two heads with very different sink probabilities.
        Expectation: One SUM of unnormalized mass matches the full teacher.
        """
        indices = torch.tensor([[[-1, -1], [0, -1], [0, -1], [0, 1], [0, 1], [1, 2]]])
        key = torch.tensor([[[1.], [-1.], [0.]]])
        query = torch.tensor([2., -2.]).view(1, 2, 1, 1).expand(1, 2, 6, 1)
        sinks = torch.tensor([5., -5.])
        expected = compressed_attention_teacher(query, key, indices, sinks, 1.)
        remote_mass = unittest.mock.Mock(side_effect=lambda mass: mass)
        compressed_attention_teacher(query[:, 1:], key, indices, sinks[1:], 1., remote_mass)
        reduce = unittest.mock.Mock(side_effect=lambda mass: mass + remote_mass.call_args.args[0])
        actual = causal_attention_teacher(query[:, :1], key, indices, sinks[:1], 1., 2, 0, 1, reduce)
        reduce.assert_called_once()
        torch.testing.assert_close(actual, expected)

    def test_fused_teacher_uses_only_selected_keys_and_sinks(self):
        """Feature: Selected-key teacher
        Description: Emulate LSE and L1Norm with a short bank, an empty row and multiple Q blocks.
        Expectation: The detached target matches explicit selected-key attention.
        """
        query = torch.randn(2, 3, 5, 4, requires_grad=True)
        key = torch.randn(2, 2, 4, requires_grad=True)
        sinks = torch.tensor([-2., 1., 4.], requires_grad=True)
        indices = torch.tensor([[[-1, -1], [0, -1], [0, -1], [0, 1], [0, 1]]]).expand(2, 5, 2)
        expected = compressed_attention_teacher(query, key, indices, sinks, .5)

        def _scores(q, k, slots, lengths, scale):
            selected = gather_selected_keys(k.squeeze(2), slots.squeeze(2).long())
            logits = torch.einsum("bqhd,bqkd->bqhk", q, selected) * scale
            mask = torch.arange(slots.shape[-1]) >= lengths.unsqueeze(-1)
            return logits.masked_fill(mask, float("-inf"))

        def _lse(q, *, ori_kv, ori_sparse_indices, ori_topk_length, softmax_scale, **kwargs):
            self.assertGreaterEqual(ori_kv.shape[1], q.shape[1])
            self.assertEqual(kwargs["ori_mask_mode"], 0)
            self.assertNotIn("cmp_kv", kwargs)
            logits = _scores(q, ori_kv, ori_sparse_indices, ori_topk_length, softmax_scale)
            sink = kwargs["sinks"].view(1, 1, -1, 1).expand(*logits.shape[:-1], 1)
            return None, torch.cat((logits, sink), -1).logsumexp(-1).unsqueeze(1)

        def _norm(q, k, normalizer, *, sparse_indices, topk_length, softmax_scale, **kwargs):
            self.assertEqual(k.shape[1], key.shape[1])
            self.assertEqual(kwargs["mask_mode"], 0)
            logits = _scores(q, k, sparse_indices, topk_length, softmax_scale)
            return (logits - normalizer.squeeze(1).unsqueeze(-1)).exp().mean(2, keepdim=True)

        with patch.object(teacher_ops, "_LSE_QUERY_BLOCK", 3), \
                _emulate_cann(_lse, _norm):
            actual = causal_attention_teacher(query, key, indices, sinks, .5, 2, 1, 1)
        torch.testing.assert_close(actual, expected)
        self.assertFalse(actual.requires_grad)

    def test_teacher_uses_compact_strides_for_owner_prefix(self):
        """Feature: Fused teacher with an Index K owner prefix
        Description: Narrow the main bank at a nonzero offset for a singleton batch.
        Expectation: Both native kernels see the compact BSND strides and share the sliced storage.
        """
        bank = torch.randn(1, 16, 4)
        key = bank[:, 3:9]
        query = torch.randn(1, 2, 2, 4)
        ids = torch.tensor([[[0, 1], [1, 5]]], dtype=torch.int32)
        lse = unittest.mock.Mock(return_value=(None, torch.zeros(1, 1, 2, 2)))
        norm = unittest.mock.Mock(return_value=torch.ones(1, 2, 1, 2))
        with _emulate_cann(lse, norm):
            causal_attention_teacher(query, key, ids, torch.zeros(2), .5, 1, 0, 2)
        for native_key in (lse.call_args.kwargs["ori_kv"], norm.call_args.args[1]):
            self.assertEqual(native_key.stride(), (24, 4, 4, 1))
            self.assertEqual(native_key.data_ptr(), key.data_ptr())

    def test_teacher_validates_causal_prefix_before_dispatch(self):
        """Feature: Compressed sparse teacher input checks
        Description: Supply invalid routing metadata and an impossible compressed prefix.
        Expectation: Reject mismatched inputs before any implementation runs.
        """
        query = torch.ones(1, 1, 3, 2)
        key = torch.ones(1, 1, 2)
        ids = torch.zeros(1, 3, 1, dtype=torch.int32)
        sinks = torch.zeros(1)
        with patch.object(teacher_ops, "_select_for_call") as dispatch:
            with self.assertRaisesRegex(ValueError, "exceeds its causal prefix"):
                compressed_sparse_teacher(query, key, ids, sinks, scale=.5, ratio=2)
            with self.assertRaisesRegex(ValueError, "int32 or int64"):
                compressed_sparse_teacher(query, key, ids.float(), sinks, scale=.5, ratio=2, residual=1)
            plan = csa_tnd_plan(((0, 3, 0, 1, 0),), 2)
            with self.assertRaisesRegex(ValueError, "exceeds its causal prefix"):
                compressed_sparse_teacher(query, key, ids, sinks, scale=.5, ratio=2, sequence_layout=plan)
        dispatch.assert_not_called()

    def test_missing_teacher_op_only_fails_when_requested(self):
        """Feature: Optional teacher dependencies
        Description: Load a native package without L1Norm.
        Expectation: The default teacher runs and explicit fusion raises a clear error.
        """
        module = ModuleType("cann_ops_transformer")
        module.sparse_flash_mla = module.sparse_flash_mla_metadata = unittest.mock.Mock()
        with patch.dict(sys.modules, {"cann_ops_transformer": module}):
            args = (torch.ones(1, 1, 1, 1), torch.ones(1, 1, 1), torch.zeros(1, 1, 1, dtype=torch.long),
                    torch.zeros(1), 1., 1, 0, 1)
            torch.testing.assert_close(causal_attention_teacher(*args), torch.ones(1, 1, 1))
            with self.assertRaisesRegex(RuntimeError, "missing operator sparse_flash_mla_softmax_l1_norm"):
                teacher_ops._load_cann()

    def test_packed_kl_batches_teacher_reduction(self):
        """Feature: Packed KL
        Description: Pass two nonempty documents and a document with no compressed key.
        Expectation: Both nonempty documents share a single TP SUM and keep their own padding.
        """
        segments = ((0, 1, 0, 0, 1), (1, 3, 0, 1, 0), (3, 5, 1, 2, 0))
        indices = torch.tensor([[[-1], [-1], [0], [-1], [1]]])
        query = torch.randn(1, 5, 2, 4)
        key = torch.randn(1, 2, 4)
        reduce = unittest.mock.Mock(side_effect=lambda mass: mass * 2)
        with patch.object(kl_ops._SparseLightningIndexerKLLossTND, "apply", return_value=torch.tensor(5.)) as native:
            actual = kl_ops.sparse_lightning_indexer_kl_loss(
                query, key, torch.ones(1, 5, 2), query.transpose(1, 2), key, indices, torch.zeros(2),
                .5, .1, 1, 2, segments, teacher_reduce_sum=reduce,
            )
        reduce.assert_called_once()
        target = native.call_args.args[4]
        self.assertEqual(target.shape, (4, 512))
        torch.testing.assert_close(target.sum(-1), torch.tensor([0., 1., 0., 1.]))
        torch.testing.assert_close(actual, torch.tensor(.1))

    def test_fused_teacher_batches_packed_documents(self):
        """Feature: TND selected teacher
        Description: Mix a CP tail, an empty prefix and a short bank with an odd residual.
        Expectation: One LSE, L1Norm and TP SUM preserve local IDs and the original loss divisor.
        """
        segments = ((0, 2, 1, 4, 0), (2, 3, 4, 4, 1), (3, 8, 5, 7, 1), (8, 12, 7, 9, 0))
        ids = torch.tensor([[[1, 2], [2, 3], [-1, -1], [-1, -1], [5, -1], [5, -1], [5, 6], [5, 6],
                             [-1, -1], [7, -1], [7, -1], [7, 8]]])
        query = torch.randn(1, 12, 2, 4, requires_grad=True)
        key = torch.randn(1, 9, 4, requires_grad=True)
        sinks = torch.tensor([-2., 3.])
        active = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        expected = compressed_attention_teacher(query.transpose(1, 2), key, ids, sinks, .5)[0, active]
        boundaries = torch.tensor([0, 2, 7, 11], dtype=torch.int32)

        def _scores(q, k, slots, lengths, offsets):
            base = torch.tensor(offsets).repeat_interleave(boundaries.diff().long())
            picked = k[base[:, None] + slots[:, 0].long(), 0]
            scores = torch.einsum("thd,tkd->thk", q, picked) * .5
            return scores.masked_fill(torch.arange(512) >= lengths.unsqueeze(-1), -torch.inf)

        def _lse(q, *, ori_kv, ori_sparse_indices, ori_topk_length, **kwargs):
            self.assertEqual(kwargs["layout_q"], "TND")
            torch.testing.assert_close(kwargs["cu_seqlens_q"], torch.tensor([0, 11], dtype=torch.int32))
            torch.testing.assert_close(kwargs["cu_seqlens_ori_kv"], torch.tensor([0, 11], dtype=torch.int32))
            self.assertEqual(ori_kv.shape[0], 11)
            torch.testing.assert_close(q, query[0, active])
            torch.testing.assert_close(kwargs["sinks"], sinks)
            scores = _scores(q, ori_kv, ori_sparse_indices, ori_topk_length, [0, 0, 0])
            sink = sinks.view(1, 2, 1).expand(q.shape[0], -1, -1)
            return None, torch.cat((scores, sink), -1).logsumexp(-1).unsqueeze(0)

        def _norm(q, k, lse, *, sparse_indices, topk_length, **kwargs):
            self.assertEqual(kwargs["layout_k"], "TND")
            torch.testing.assert_close(kwargs["cu_seqlens_q"], boundaries)
            torch.testing.assert_close(kwargs["cu_seqlens_k"], torch.tensor([0, 3, 5, 7], dtype=torch.int32))
            torch.testing.assert_close(k[:, 0], key[0, [1, 2, 3, 5, 6, 7, 8]])
            scores = _scores(q, k, sparse_indices, topk_length, [0, 3, 5])
            return (scores - lse[0].unsqueeze(-1)).exp().mean(1, keepdim=True)

        lse, norm = unittest.mock.Mock(side_effect=_lse), unittest.mock.Mock(side_effect=_norm)
        native = unittest.mock.Mock(return_value=torch.tensor(12.))
        reduce = unittest.mock.Mock(side_effect=lambda mass: mass * 2)
        with patch.object(teacher_ops, "_LSE_QUERY_BLOCK", 1), \
                _emulate_cann(lse, norm), \
                patch.object(kl_ops._SparseLightningIndexerKLLossTND, "apply", native):
            loss = kl_ops.sparse_lightning_indexer_kl_loss(
                query, key, torch.ones(1, 12, 2), query.transpose(1, 2), key, ids, sinks,
                .5, .1, 1, 2, segments, teacher_reduce_sum=reduce,
            )
        lse.assert_called_once()
        norm.assert_called_once()
        native.assert_called_once()
        reduce.assert_called_once()
        target = native.call_args.args[4]
        self.assertFalse(target.requires_grad)
        torch.testing.assert_close(target, torch.nn.functional.pad(expected, (0, 510)))
        torch.testing.assert_close(loss, torch.tensor(.1))

    def test_indexer_keeps_whole_document_query_segment(self):
        """Long and short documents share one TND call without a Python Q-length cap."""
        segments = ((0, 8193, 0, 8193, 0), (8193, 8196, 8193, 8196, 0))
        query = torch.ones(1, 8196, 1, 128)
        key = torch.ones(1, 8196, 128)
        weights = torch.ones(1, 8196, 1)

        def _indexer(queries, keys, merge_weights, topk, **kwargs):
            del keys, merge_weights
            self.assertEqual(kwargs["layout_q"], "TND")
            self.assertEqual(kwargs["cu_seqlens_q"].tolist(), [0, 8193, 8196])
            self.assertEqual(kwargs["cu_seqlens_k"].tolist(), [0, 8193, 8196])
            return torch.zeros(queries.shape[0], 1, topk, dtype=torch.int32), None

        with patch.object(indexer_ops, "_uses_indexer_metadata", return_value=False), \
                patch.object(indexer_ops, "_load_indexer_op") as loader:
            loader.return_value.side_effect = _indexer
            actual = lightning_indexer(query, key, weights, 1, 4, segments)
        self.assertEqual(loader.return_value.call_count, 1)
        self.assertEqual(loader.return_value.call_args_list[0].args[0].shape[0], 8196)
        torch.testing.assert_close(actual[:, :8193], torch.zeros_like(actual[:, :8193]))
        torch.testing.assert_close(actual[:, 8193:], torch.full_like(actual[:, 8193:], 8193))

    def test_indexer_and_kl_prefix_keys_have_canonical_bsnd_strides(self):
        """Both native consumers receive canonical, value-preserving key prefixes.

        Feature: BSND key layout adaptation.
        Description: Capture LI/KL arguments for singleton and multi-batch slices.
        Expectation: Canonical strides, unchanged values and no B=1 data copy.
        """
        for batch, prefix in ((1, 1), (1, 7), (2, 1), (2, 7)):
            with self.subTest(batch=batch, prefix=prefix):
                length = min(4, prefix)
                query = torch.zeros(batch, length, 2, 128)
                bank = torch.arange(batch * 64 * 128).reshape(batch, 64, 128).float()
                weights = torch.ones(batch, length, 2)
                selected = torch.full((batch, length, 512), -1, dtype=torch.int32)
                selected[..., 0] = 0
                with patch.object(indexer_ops, "_bsnd_indexer_metadata", return_value=(None, None)), \
                        patch.object(indexer_ops, "_load_indexer_op") as loader:
                    loader.return_value.return_value = (torch.zeros(batch, length, 1, 2, dtype=torch.int32), None)
                    lightning_indexer(query, bank, weights, 1, 2, ((0, length, 3, 3+prefix, 0),))
                    indexer_key = loader.return_value.call_args.args[1]
                with patch.object(kl_ops, "_kl_metadata", return_value=({}, None)), \
                        patch.object(kl_ops, "_load_kl_ops") as loader:
                    kernel = loader.return_value = (unittest.mock.Mock(), None)
                    kernel[0].return_value = (query, bank[:, 3:3+prefix].unsqueeze(2), weights,
                                              torch.ones(batch, length, 1, 512))
                    _SparseLightningIndexerKLLoss.apply(
                        query, bank[:, 3:3+prefix], weights, selected, torch.zeros(batch, length, 512), 1., 4, 1, 0,
                    )
                    kl_key = kernel[0].call_args.args[1]
                for native_key in (indexer_key, kl_key):
                    self.assertEqual(native_key.stride(), (prefix * 128, 128, 128, 1))
                    torch.testing.assert_close(native_key.squeeze(2), bank[:, 3:3+prefix], rtol=0, atol=0)
                    if batch == 1:
                        self.assertEqual(native_key.data_ptr(), bank[:, 3:3+prefix].data_ptr())

    def test_packed_snapshot_keeps_old_geometry_after_input_mutation(self):
        """Saved activations retain their own document boundaries."""
        boundaries = torch.tensor([0, 12, 32, 64])
        source = SharedCompressedPackedSequence(boundaries, 7, 26, 64)
        old = source.prepare(torch.device("cpu"), (1, 2))
        expected = old.indexer_segments(2)
        boundaries[1] = 16
        new = source.prepare(torch.device("cpu"), (1, 2))
        self.assertIsNot(old, new)
        self.assertEqual(old.indexer_segments(2), expected)
        self.assertNotEqual(old.indexer_segments(2), new.indexer_segments(2))

    def test_loss_and_gradient_match_scalar_objective(self):
        """Forward precomputation honors the scalar derivative and outer seed."""
        for autocast in (False, True):
            for underflow in (False, True):
                with self.subTest(autocast=autocast, underflow=underflow):
                    torch.manual_seed(1418)
                    inputs = [torch.randn(2, 3, 2, 4)*.2, torch.randn(2, 5, 4)*.2,
                              torch.randn(2, 3, 2)*.1]
                    actual_inputs = [value.clone().requires_grad_() for value in inputs]
                    oracle_inputs = [value.clone().requires_grad_() for value in inputs]
                    aq = (torch.randn(2, 3, 3, 4)*.3).requires_grad_()
                    ak = (torch.randn(2, 5, 4)*.3).requires_grad_()
                    sinks = torch.full((3,), 1000. if underflow else .7, requires_grad=True)
                    indices = torch.tensor([[[0, 0, 3], [-1, -1, -1], [4, -1, 2]],
                                            [[4, 2, -1], [0, 1, 3], [-1, 2, -1]]])
                    expected = _scalar_reference(*oracle_inputs, aq, ak, indices, sinks)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                        actual = dsa_indexer_kl(
                            *actual_inputs, aq, ak, indices, sinks,
                            attention_scale=.5, loss_coeff=.7, query_chunk_size=2,
                        )
                    seed = torch.tensor(.37)
                    actual.backward(seed)
                    expected.backward(seed)
                    torch.testing.assert_close(actual, expected)
                    for value, reference in zip(actual_inputs, oracle_inputs):
                        torch.testing.assert_close(value.grad, reference.grad)
                    self.assertIsNone(aq.grad)
                    self.assertIsNone(ak.grad)
                    self.assertIsNone(sinks.grad)

    def test_flat_gather_keeps_batch_and_duplicate_gradient(self):
        """Noncontiguous banks retain independent batch offsets and repeated-key SUM."""
        bank = torch.arange(48.).reshape(2, 4, 6).transpose(1, 2).requires_grad_()
        indices = torch.tensor([[[0, 0, 5], [3, 1, 4]], [[5, 2, 5], [4, 0, 2]]])
        actual = gather_selected_keys(bank, indices)
        expected = bank[torch.arange(2).view(-1, 1, 1), indices]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        grad = torch.randn_like(actual)
        left = torch.autograd.grad(actual, bank, grad, retain_graph=True)[0]
        right = torch.autograd.grad(expected, bank, grad)[0]
        torch.testing.assert_close(left, right)


class TestBoundedIndexerTemporaries(unittest.TestCase):
    """Preserve discrete selections and teacher math while bounding large tensors."""

    def test_index_sort_preserves_values_at_float32_integer_boundary(self):
        """Adjacent IDs above 2**24 must never collapse into one float value."""
        for maximum in (2**24, 2**24+1, 2**25):
            with self.subTest(maximum=maximum):
                values = torch.tensor([[maximum, maximum-1, -1, 0, maximum-2]], dtype=torch.int64)
                torch.testing.assert_close(sort_key_indices(values, maximum), values.sort(-1).values,
                                           rtol=0, atol=0)

    def test_gather_cast_chooses_small_bank_and_keeps_large_bank_unconverted(self):
        """The long-bank fallback returns the same FP32 values without a full cast."""
        for keys in (4, 128):
            bank = torch.arange(keys*8).reshape(1, keys, 8).bfloat16()
            indices = torch.tensor([[[0, 1, 1, 2]*8]])
            with patch.object(sparse_utils, "_MAX_FP32_BANK_BYTES", 512):
                prepared = teacher_bank(bank, indices.numel())
                self.assertEqual(prepared.dtype, torch.float32 if keys == 4 else torch.bfloat16)
                actual = gather_selected_keys_fp32(bank, indices)
            torch.testing.assert_close(actual, gather_selected_keys(bank, indices).float(), rtol=0, atol=0)

    def test_teacher_keeps_per_head_sink_and_final_normalization(self):
        """Keep all heads and selected keys, including empty and underflow rows."""
        torch.manual_seed(975)
        query = torch.randn(2, 5, 3, 8)
        bank = torch.randn(2, 13, 8).bfloat16()
        indices = torch.tensor([[[0, 0, 4, 12, -1], [-1]*5, [2, 3, 8, -1, -1]],
                                [[1, 9, 3, 2, 0], [4, -1, 5, -1, 6], [2, 2, 3, 5, 9]]])
        valid = indices >= 0
        selected = bank[torch.arange(2).view(-1, 1, 1), indices.clamp_min(0)].float()
        for underflow in (False, True):
            sinks = torch.full((5,), 1000.) if underflow else torch.linspace(-2, 3, 5)
            logits = (torch.einsum("bhqd,bqkd->bhqk", query, selected)*.5).masked_fill(~valid[:, None], -1e9)
            sink = sinks.view(1, -1, 1, 1).expand(2, 5, 3, 1)
            expected = torch.cat((logits, sink), -1).softmax(-1)[..., :-1]
            expected = expected.masked_fill(~valid[:, None], 0).sum(1)
            expected /= expected.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
            actual = compressed_attention_teacher(query, bank, indices, sinks, .5)
            torch.testing.assert_close(actual, expected)

    def test_discrete_selection_keeps_global_topk_ties_without_autograd(self):
        """Dense scalar-score TopK remains the oracle even for all-equal scores."""
        torch.manual_seed(1435)
        for tied in (False, True):
            query = torch.randn(1, 7, 3, 8).requires_grad_()
            key = torch.randn(1, 19, 8).requires_grad_()
            weights = (torch.zeros(1, 7, 3) if tied else torch.randn(1, 7, 3)).requires_grad_()
            with torch.no_grad():
                scores = torch.matmul(query, key.transpose(1, 2).unsqueeze(1)).relu()
                scores = (scores * weights.unsqueeze(-1)).sum(2)
                visible = (torch.arange(7)+8)//2
                scores.masked_fill_(torch.arange(19).view(1, 1, -1) >= visible.view(1, -1, 1), -float("inf"))
                top = scores.topk(5, sorted=False)
                expected = top.indices.masked_fill(~top.values.isfinite(), 19).sort(-1).values
                expected = expected.masked_fill(expected == 19, -1).int()
            saved = []
            with torch.autograd.graph.saved_tensors_hooks(
                    lambda tensor, saved=saved: saved.append(tensor) or tensor, lambda x: x,
            ):
                actual = dsa_indexer(
                    query, key, weights, layout=DsaQueryLayout(compress_ratio=2, query_offset=7), sparse_count=5,
                )
            self.assertEqual(saved, [])
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class TestSparseLightningIndexerKLInterface(unittest.TestCase):
    """Keep probability recovery compatible with strict selective recomputation."""

    def test_attention_grad_metadata_loader_reports_missing_entry(self):
        """Missing A5 metadata bindings retain the import cause and setup guidance."""
        loader = attention_ops._load_attention_grad_metadata_op
        self.addCleanup(loader.cache_clear)
        for module in (None, ModuleType("cann_ops_transformer")):
            loader.cache_clear()
            with self.subTest(module=module), patch.dict(sys.modules, {"cann_ops_transformer": module}):
                with self.assertRaisesRegex(RuntimeError, "Ascend 950/A5 requires") as error:
                    loader()
                self.assertIsInstance(error.exception.__cause__, ImportError)
                self.assertIn("hyper_parallel/components/functional/README.md", str(error.exception))

    def test_attention_grad_metadata_loader_prefers_registered_dispatcher(self):
        """Use the registered op when available, otherwise preserve the package binding."""
        loader = attention_ops._load_attention_grad_metadata_op
        self.addCleanup(loader.cache_clear)
        module = ModuleType("cann_ops_transformer")
        package_entry = unittest.mock.Mock()
        module.sparse_flash_mla_grad_metadata = package_entry
        for dispatcher in (None, lambda: None):
            loader.cache_clear()
            with (
                self.subTest(dispatcher_available=dispatcher is not None),
                patch.dict(sys.modules, {"cann_ops_transformer": module}),
                patch.object(torch.ops.cann_ops_transformer, "sparse_flash_mla_grad_metadata",
                             dispatcher, create=True),
            ):
                expected = dispatcher if dispatcher is not None else package_entry
                self.assertIs(loader(), expected)
                self.assertIs(loader(), expected)

    def test_underflow_recovery_preserves_selective_checkpoint_cache(self):
        """Recover underflowed probabilities during strict SAC replay."""
        self.addCleanup(DefaultDeviceType.set_device_type, DefaultDeviceType.get_device_type())
        # CPU inputs otherwise inherit the installed accelerator's checkpoint default.
        DefaultDeviceType.set_device_type("cpu")
        query = torch.tensor([[[[1., 1.]]]], requires_grad=True)
        key = torch.tensor([[[1., 1.], [-1., -1.]]])
        weights = torch.tensor([[[1000.]]])
        indices = torch.tensor([[[0, 1]]])
        prediction = torch.tensor([[[1., 0.]]])

        def _contraction(equation, queries, keys):
            """Expose the same cache/version aliasing on a CPU matmul backend."""
            self.assertEqual(equation, "bqhd,bqkd->bqhk")
            return torch.mm(queries[0, 0], keys[0, 0].T).unsqueeze(0).unsqueeze(0)

        def _region(value):
            return _stable_prediction_log(prediction, value, key, weights, indices, 1).sum()

        def _policy(context, op, *_args, **_kwargs):
            del context  # Same policy on save and recompute passes.
            return (CheckpointPolicy.MUST_SAVE
                    if op is torch.ops.aten.mm.default else CheckpointPolicy.MUST_RECOMPUTE)

        # CPU einsum can hide mutation behind an unsafe view. Regular views
        # preserve the cached matmul version counter, as in the NPU failure.
        with patch("torch.einsum", side_effect=_contraction):
            loss = checkpoint(
                _region, query, use_reentrant=False,
                policy_fn=_policy,
            )
            loss.backward()
        torch.testing.assert_close(loss, torch.tensor(-2000.), rtol=0, atol=0)
        torch.testing.assert_close(query.grad, torch.full_like(query, -1000.), rtol=0, atol=0)

    def test_missing_extension_reports_installation_requirement(self):
        """Each direct loader reports its required entry and preserves the import cause."""
        loaders = (_load_indexer_op, _load_indexer_metadata_op,
                   _load_kl_ops, _load_attention_ops)
        for loader in loaders:
            loader.cache_clear()
            self.addCleanup(loader.cache_clear)
            with self.subTest(loader=loader.__name__), patch.dict(sys.modules, {"cann_ops_transformer": None}):
                with self.assertRaisesRegex(RuntimeError, "The CANN backend requires cann_ops_transformer") as error:
                    loader()
                self.assertIsInstance(error.exception.__cause__, ModuleNotFoundError)
                self.assertIn("hyper_parallel/components/functional/README.md", str(error.exception))
                self.assertNotIn("https://", str(error.exception))

    def test_installed_package_must_export_the_requested_entries(self):
        """Package presence alone is insufficient; LI does not require unrelated entries."""
        module = ModuleType("cann_ops_transformer")
        indexer_entry = object()
        module.lightning_indexer = indexer_entry
        loaders = (_load_indexer_op, _load_indexer_metadata_op,
                   _load_kl_ops, _load_attention_ops)
        for loader in loaders:
            loader.cache_clear()
            self.addCleanup(loader.cache_clear)
        with patch.dict(sys.modules, {"cann_ops_transformer": module}):
            self.assertIs(_load_indexer_op(), indexer_entry)
            for loader in loaders[1:]:
                with self.subTest(loader=loader.__name__):
                    with self.assertRaisesRegex(RuntimeError, "The CANN backend requires") as error:
                        loader()
                    self.assertIsInstance(error.exception.__cause__, ImportError)


class TestCSATNDPlan(unittest.TestCase):
    """Cover the physical packing contract without optional native operators."""

    def tearDown(self) -> None:
        """Release shape-only caches between independent tests."""
        csa_tnd_plan.cache_clear()
        _device_lengths.cache_clear()

    def test_packed_keys_restore_gradients_and_document_local_ids(self):
        """Each document uses its own K prefix and leaves future/global holes untouched."""
        plan = csa_tnd_plan(((0, 2, 4, 6, 1), (2, 5, 8, 11, 0)), 2)
        bank = torch.arange(24.).reshape(1, 12, 2).requires_grad_()
        actual = plan.key(bank)
        torch.testing.assert_close(actual, bank.detach()[0, [4, 5, 8, 9, 10]])
        actual.sum().backward()
        expected = torch.zeros_like(bank)
        expected[:, [4, 5, 8, 9, 10]] = 1
        torch.testing.assert_close(bank.grad, expected)
        ids = torch.tensor([[[4, -1], [4, 5], [8, -1], [8, 9], [9, 10]]])
        local = plan.local_indices(ids)
        expected_ids = torch.tensor([[[0, -1]], [[0, 1]], [[0, -1]], [[0, 1]], [[1, 2]]], dtype=torch.int32)
        torch.testing.assert_close(local, expected_ids)
        values = torch.randn(5, 2, requires_grad=True)
        self.assertEqual(pack_ranges(values, ((0, 2), (2, 5))).data_ptr(), values.data_ptr())
        self.assertTrue(plan.covers_queries(5))

    def test_empty_prefix_groups_restore_query_order(self):
        """Raw-only queries survive, while Indexer/KL omit only their empty prefixes."""
        segments = ((0, 2, 0, 2, 0), (2, 3, 2, 2, 1))
        with_keys = csa_tnd_plan(segments, 2)
        without_keys = csa_tnd_plan(segments, 2, has_keys=False)
        self.assertEqual(with_keys.q_ranges, ((0, 2),))
        self.assertEqual(without_keys.q_ranges, ((2, 3),))
        self.assertFalse(with_keys.covers_queries(3))
        value = torch.arange(6.).reshape(1, 3, 2).requires_grad_()
        output = torch.zeros_like(value)
        with_keys.restore(with_keys.query(value) * 2, output)
        without_keys.restore(without_keys.query(value) * 3, output)
        output.sum().backward()
        torch.testing.assert_close(value.grad, torch.tensor([[[2., 2.], [2., 2.], [3., 3.]]]))
        self.assertIsNone(csa_tnd_plan(segments, 0))

    def test_lengths_cache_keeps_partition_and_training_tensor_identity(self):
        """Equal total sizes cannot alias different boundaries or save inference tensors."""
        first = csa_tnd_plan(((0, 2, 0, 3, 0), (2, 5, 3, 6, 1)), 2)
        second = csa_tnd_plan(((0, 3, 0, 4, 1), (3, 5, 4, 6, 0)), 2)
        device = torch.device("cpu")
        with torch.inference_mode():
            lengths = first.lengths(device)
        self.assertIs(lengths, first.lengths(device))
        self.assertTrue(all(not value.is_inference() for value in lengths))
        self.assertEqual(lengths[0].tolist(), [0, 2, 5])
        self.assertEqual(second.lengths(device)[0].tolist(), [0, 3, 5])
        self.assertEqual(second.lengths(device)[1].tolist(), [0, 4, 6])
