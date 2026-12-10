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
"""Gate-1 CPU unit tests for LowPrecisionLinear TP/FSDP2 unwrap and DTensor dispatch."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.components.modules.linear import LowPrecisionLinear
from hyper_parallel.components.quantization.functional.hifloat8_linear_func import HiFloat8LinearStrategy
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache, init_device_mesh
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.core.shard._op_dispatch import LayoutCacheManager
from tests.ut.components.quantization.test_memory_contracts import IdentityQuantizer
from tests.ut.components.quantization.test_mxfp8_memory import IdentityMXOps


def _cpu_mxfp8_strategy() -> MXFP8LinearStrategy:
    """Build an MXFP8 strategy backed by deterministic CPU identity operators."""
    return MXFP8LinearStrategy(MXFP8Quantizer(npu_ops=IdentityMXOps()))


def _cpu_hif8_strategy() -> HiFloat8LinearStrategy:
    """Build a HiFloat8 strategy backed by deterministic CPU identity quantizers."""
    quantizer = IdentityQuantizer()
    return HiFloat8LinearStrategy(quantizer, quantizer, quantizer)


class TestLowPrecisionLinearTP(unittest.TestCase):
    """Verify DTensor parameter unwrapping, dynamic/persistent weights, shard guards and core DTensor dispatch."""

    def setUp(self) -> None:
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)

    def test_persistent_dtensor_unwrap_and_dynamic_weight_paths(self) -> None:
        """Reuse persistent DTensor(QuantizedTensor) without re-quantizing and quantize floating weights on the fly."""
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("tp",), rank_list=(0, 1), init_backend=False)
        strategy = _cpu_mxfp8_strategy()
        layer = LowPrecisionLinear(64, 64, bias=True, strategy=strategy)

        raw_weight = torch.randn(32, 64, dtype=torch.bfloat16)
        persistent_qweight = strategy.quantizer.quantize_parameter(raw_weight)
        persistent_qweight.requires_grad_(True)
        layer.weight = nn.Parameter(DTensor.from_local(persistent_qweight, mesh, (Shard(0),)), requires_grad=True)
        local_bias = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
        layer.bias = nn.Parameter(DTensor.from_local(local_bias, mesh, (Shard(0),)), requires_grad=True)

        inputs = torch.randn(2, 8, 64, dtype=torch.bfloat16, requires_grad=True)
        with patch.object(
            strategy.quantizer,
            "quantize",
            wraps=strategy.quantizer.quantize,
        ) as quantize_spy:
            output = layer(inputs)
            output.float().square().mean().backward()
        # Only input and grad_output are quantized dynamically; the persistent weight is reused directly.
        self.assertEqual(quantize_spy.call_count, 2)

        expected = (inputs.float() @ raw_weight.float().t() + local_bias.float()).to(torch.bfloat16)
        torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-2)
        self.assertEqual(tuple(layer.weight.grad.shape), (32, 64))
        self.assertEqual(tuple(layer.bias.grad.shape), (32,))

        # Non-FSDP floating weight path for both MXFP8 and HiFloat8 strategies.
        for dynamic_layer in (
            LowPrecisionLinear(64, 32, bias=False, strategy=_cpu_mxfp8_strategy()).to(torch.bfloat16),
            LowPrecisionLinear(17, 13, bias=False, strategy=_cpu_hif8_strategy()).to(torch.bfloat16),
        ):
            x = torch.randn(4, dynamic_layer.in_features, dtype=torch.bfloat16, requires_grad=True)
            y = dynamic_layer(x)
            y.float().sum().backward()
            self.assertIsNotNone(x.grad)
            self.assertIsNotNone(dynamic_layer.weight.grad)

    def test_runtime_local_shard_alignment_guard(self) -> None:
        """Reject post-sharding MX misalignment while permitting arbitrary HiFloat8 shard shapes."""
        mx_layer = LowPrecisionLinear(64, 64, bias=False, strategy=_cpu_mxfp8_strategy())
        mx_layer.weight = nn.Parameter(torch.randn(16, 64, dtype=torch.bfloat16))
        with self.assertRaisesRegex(ValueError, "local weight shape after sharding is not tile aligned"):
            mx_layer(torch.randn(4, 64, dtype=torch.bfloat16))

        hif8_layer = LowPrecisionLinear(17, 26, bias=False, strategy=_cpu_hif8_strategy())
        hif8_layer.weight = nn.Parameter(torch.randn(13, 17, dtype=torch.bfloat16))
        out = hif8_layer(torch.randn(4, 17, dtype=torch.bfloat16))
        self.assertEqual(tuple(out.shape), (4, 13))

    def test_dtensor_dispatch_reuses_core_linear_rule(self) -> None:
        """Verify Colwise/Rowwise DTensor dispatch parity with BF16 nn.Linear via LinearDistributedOp."""
        mesh_2d = init_device_mesh(
            "cpu", (2, 2), mesh_dim_names=("cp", "tp"), rank_list=(0, 1, 2, 3), init_backend=False,
        )
        col_layer = LowPrecisionLinear(64, 64, bias=True, strategy=_cpu_mxfp8_strategy())
        col_layer.weight = nn.Parameter(
            DTensor.from_local(torch.randn(32, 64, dtype=torch.bfloat16), mesh_2d, (Replicate(), Shard(0))),
        )
        col_layer.bias = nn.Parameter(
            DTensor.from_local(torch.randn(32, dtype=torch.bfloat16), mesh_2d, (Replicate(), Shard(0))),
        )
        x_dt = DTensor.from_local(torch.randn(2, 4, 64, dtype=torch.bfloat16), mesh_2d, (Shard(1), Replicate()))
        col_out = col_layer(x_dt)
        self.assertIsInstance(col_out, DTensor)
        self.assertEqual(tuple(col_out.placements), (Shard(1), Shard(2)))

        row_w = torch.randn(64, 32, dtype=torch.bfloat16)
        row_b = torch.randn(64, dtype=torch.bfloat16)
        row_layer = LowPrecisionLinear(64, 64, bias=True, strategy=_cpu_mxfp8_strategy())
        row_layer.weight = nn.Parameter(DTensor.from_local(row_w, mesh_2d, (Replicate(), Shard(1))))
        row_layer.bias = nn.Parameter(DTensor.from_local(row_b, mesh_2d, (Replicate(), Replicate())))

        bf16_row = nn.Linear(32, 64, bias=True)
        bf16_row.weight = nn.Parameter(DTensor.from_local(row_w.clone(), mesh_2d, (Replicate(), Shard(1))))
        bf16_row.bias = nn.Parameter(DTensor.from_local(row_b.clone(), mesh_2d, (Replicate(), Replicate())))

        row_out = row_layer(col_out)
        bf16_out = bf16_row(col_out)
        self.assertIsInstance(row_out, DTensor)
        self.assertEqual(tuple(row_out.placements), (Shard(1), Partial()))
        torch.testing.assert_close(row_out.to_local(), bf16_out.to_local(), rtol=1e-2, atol=1e-2)

        col_layer.bias = nn.Parameter(
            DTensor.from_local(torch.randn(64, dtype=torch.bfloat16), mesh_2d, (Replicate(), Replicate())),
        )
        with self.assertRaisesRegex(ValueError, "bias output dim sharding must match"):
            col_layer(x_dt)

        plain_layer = LowPrecisionLinear(64, 64, bias=True, strategy=_cpu_mxfp8_strategy()).to(torch.bfloat16)
        plain_out = plain_layer(x_dt)
        self.assertIsInstance(plain_out, DTensor)
        self.assertEqual(tuple(plain_out.placements), (Shard(1), Replicate()))

    def test_dtensor_rowwise_bias_cache_isolation_across_precisions(self) -> None:
        """Ensure alternating BF16, MXFP8, and HiFloat8 on identical Rowwise+bias layouts never share op_impl."""
        mesh_2d = init_device_mesh(
            "cpu", (2, 2), mesh_dim_names=("cp", "tp"), rank_list=(0, 1, 2, 3), init_backend=False,
        )
        x_row = DTensor.from_local(torch.randn(2, 4, 32, dtype=torch.bfloat16), mesh_2d, (Shard(1), Shard(2)))
        row_w = torch.randn(64, 32, dtype=torch.bfloat16)
        row_b = torch.randn(64, dtype=torch.bfloat16)

        mx_strategy = _cpu_mxfp8_strategy()
        hif8_strategy = _cpu_hif8_strategy()
        mx_row = LowPrecisionLinear(64, 64, bias=True, strategy=mx_strategy)
        hif8_row = LowPrecisionLinear(64, 64, bias=True, strategy=hif8_strategy)
        bf16_row = nn.Linear(32, 64, bias=True)
        for module in (mx_row, hif8_row, bf16_row):
            module.weight = nn.Parameter(DTensor.from_local(row_w.clone(), mesh_2d, (Replicate(), Shard(1))))
            module.bias = nn.Parameter(DTensor.from_local(row_b.clone(), mesh_2d, (Replicate(), Replicate())))

        cache_mgr = LayoutCacheManager.get_instance()
        self.addCleanup(cache_mgr.clear_cache)

        with (
            patch.object(mx_strategy, "matmul", wraps=mx_strategy.matmul) as mx_spy,
            patch.object(hif8_strategy, "matmul", wraps=hif8_strategy.matmul) as hif8_spy,
        ):
            # Order 1: cold cache starting with MXFP8 -> HiFloat8 -> BF16.
            cache_mgr.clear_cache()
            mx_out_1 = mx_row(x_row)
            self.assertEqual((mx_spy.call_count, hif8_spy.call_count), (1, 0))
            hif8_out_1 = hif8_row(x_row)
            self.assertEqual((mx_spy.call_count, hif8_spy.call_count), (1, 1))
            bf16_out_1 = bf16_row(x_row)
            self.assertEqual((mx_spy.call_count, hif8_spy.call_count), (1, 1))

            # Order 2: cold cache starting with BF16 (populates LayoutCacheManager["linear"]) -> MXFP8 -> HiFloat8.
            cache_mgr.clear_cache()
            bf16_out_2 = bf16_row(x_row)
            self.assertEqual((mx_spy.call_count, hif8_spy.call_count), (1, 1))
            mx_out_2 = mx_row(x_row)
            self.assertEqual((mx_spy.call_count, hif8_spy.call_count), (2, 1))
            hif8_out_2 = hif8_row(x_row)
            self.assertEqual((mx_spy.call_count, hif8_spy.call_count), (2, 2))

        for candidate in (mx_out_1, hif8_out_1, mx_out_2, hif8_out_2, bf16_out_2):
            self.assertEqual(tuple(candidate.placements), (Shard(1), Partial()))
            torch.testing.assert_close(candidate.to_local(), bf16_out_1.to_local(), rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
