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

"""Native dsa_indexer forward and gradient precision contracts."""

from typing import Any

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.components.ops import DsaQueryLayout, deep_select_topk, dsa_indexer, dsa_indexer_packed, ops
from hyper_parallel.components.ops.impl.dsa.indexer import (
    DSA_INDEXER, DSA_PACKED_INDEXER, DSA_TOPK, _load_select, _load_select_indexer, _native_topk, register_dsa_indexer,
)
from hyper_parallel.components.ops.registry import OpRegistry
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import precision_cases


class TestDsaIndexerPrecision(unittest.TestCase):
    """Verify every variant against independent formulas in all training dtypes."""

    def test_native_forward_and_gradients(self) -> None:
        """Check outputs, all differentiable arguments, discrete metadata and input immutability."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in precision_cases("dsa_indexer", dtype):
                with self.subTest(dtype=dtype, variant=case.variant, case=case.name):
                    check_case(case)


class TestDeepSelect(unittest.TestCase):
    """CPU ABI emulation verifies alignment and dispatch, not native device kernels."""

    def setUp(self) -> None:
        """Install isolated backend fixtures and restore process state on cleanup."""
        self.addCleanup(ops.set_backends, ops.get_backends())
        self.calls = []

        def topk(x: Any, count: Any, **options: Any) -> Any:
            """Topk."""
            self.assertEqual(x.stride(0) * x.element_size() % 32, 0)
            self.calls.append(options)
            translate = {"output_idx": "output_indices", "output_idx_offset": "output_indices_offset",
                         "idx_oob_fill_value": "index_out_of_bounds_fill_value",
                         "value_oob_fill_value": "value_out_of_bounds_fill_value"}
            return _native_topk(x, count, **{translate.get(k, k): v for k, v in options.items()})

        dependency = patch("hyper_parallel.components.ops.impl.dsa.indexer.require_package",
                           return_value=SimpleNamespace(topk=topk, get_stride_requirement=lambda: (32, 32)))
        dependency.start()
        self.addCleanup(dependency.stop)
        registry = OpRegistry()
        register_dsa_indexer(registry)
        for spec, loader in ((DSA_TOPK, _load_select), (DSA_INDEXER, _load_select_indexer),
                             (DSA_PACKED_INDEXER, lambda: _load_select_indexer(packed=True))):
            registry.register_impl(spec, name="deep_select", devices=("cpu",), load=loader)
            registry.set_auto_order(spec, device="cpu", candidates=("native",))
        registry.seal()
        catalog = patch("hyper_parallel.components.ops.factory.builtin_registry", registry)
        catalog.start()
        self.addCleanup(catalog.stop)

    def test_all_indexer_variants(self) -> None:
        """Compare the supported indexer variants with their reference results."""
        for dtype in (torch.float32, torch.bfloat16):
            for case in precision_cases("dsa_indexer", dtype, backend="deep_select"):
                with self.subTest(dtype=dtype, variant=case.variant, name=case.name):
                    check_case(case, backend="deep_select")
        self.assertTrue(self.calls)

    def test_compressed_indexer_restores_global_compact_slots(self) -> None:
        """Pass the logical width to DeepSelect after expanding compact CP scores."""
        query = torch.ones(1, 1, 1, 2)
        key = torch.tensor([[[1., 0.], [2., 0.]]])
        weights = torch.ones(1, 1, 1)
        layout = DsaQueryLayout(
            causal_upper=torch.tensor([[2]]),
            output_layout=(((0, 1, 0, 5, 0),), 5),
            key_global_positions=lambda device: torch.tensor([1, 4], device=device),
        )
        expected = torch.tensor([[[1, 4, -1]]], dtype=torch.int32)
        for backend in ("native", "deep_select"):
            with self.subTest(backend=backend):
                ops.set_backends({"dsa_indexer": backend})
                result = dsa_indexer(query, key, weights, sparse_count=3, layout=layout)
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_packed_indexer_preserves_routed_segments(self) -> None:
        """Use the routed key prefix and return document-local IDs with padding."""
        query = torch.ones(1, 2, 1, 2)
        key = torch.tensor([[[[9., 0.]], [[1., 0.]], [[2., 0.]]]])
        weights = torch.ones(1, 2, 1)
        expected = torch.tensor([[[0, -1]], [[1, 0]]], dtype=torch.int32)
        for backend in ("native", "deep_select"):
            with self.subTest(backend=backend):
                ops.set_backends({"dsa_indexer": backend})
                indices, *flat = dsa_indexer_packed(
                    query, key, weights, None, None, 2, segments=((0, 2, 1, 3, 0),),
                )
                torch.testing.assert_close(indices, expected, rtol=0, atol=0)
                for value, tensor in zip(flat, (query, key, weights)):
                    torch.testing.assert_close(value, tensor.flatten(0, 1), rtol=0, atol=0)

    def test_output_buffer_and_unsupported_reserved_arguments(self) -> None:
        """Check caller-owned buffers and rejection of reserved arguments."""
        ops.set_backends({"dsa_indexer": "deep_select"})
        values = torch.randn(2, 17)
        out = torch.empty(2, 4, dtype=torch.int64)
        _, actual = deep_select_topk(values, 4, indices_type=torch.int64, output_indices=out, sorted=True)
        self.assertIs(actual, out)
        self.assertEqual(self.calls[-1]["output_idx"].data_ptr(), out.data_ptr())
        for options in ({"begin": torch.zeros(2, dtype=torch.int32)}, {"hint": torch.zeros(2)}):
            with self.assertRaisesRegex(NotImplementedError, "begin/hint"):
                deep_select_topk(values, 4, **options)
