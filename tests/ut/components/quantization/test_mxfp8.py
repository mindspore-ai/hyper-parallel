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
"""CPU checks for shared 32x32 MXFP8 weight payloads."""

import unittest
from itertools import product
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.modules import GroupedExperts, Linear
from hyper_parallel.components.quantization.config import LowPrecisionDtypeScheme
from hyper_parallel.components.quantization.ops.npu_mxfp8 import MXFP8NpuOps
from hyper_parallel.components.quantization.quantizers.base import WeightQuantizationContext
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.components.quantization.tensor import MXFP8Tensor
from hyper_parallel.core.fully_shard.extension import FSDPGatherContext
from hyper_parallel.trainer.config.replacement import ReplacementTarget
from hyper_parallel.trainer.config.resolver import resolve_config
from tests.common.grouped_experts_family import TinyMoE, family_config, replace_experts


class TestMXFP8BlockWeights(unittest.TestCase):
    """Use synthetic payloads to isolate buffer ownership from device rounding."""

    def setUp(self) -> None:
        self.runtime = Mock()
        self.runtime.npu.get_device_name.return_value = "Ascend950DT"
        self.ops = MXFP8NpuOps(self.runtime)
        self.quantizer = MXFP8Quantizer(npu_ops=self.ops, enable_2d_quantization=True)
        self.source = torch.ones(64, 96, dtype=torch.bfloat16)
        self.runtime.npu_dynamic_block_mx_quant.side_effect = self._block

    @staticmethod
    def _block(source, *, dst_type, scale_alg):
        _, row, _, col = MXFP8Tensor.physical_shapes(source.shape)
        return source.to(dst_type), torch.full(row, 119, dtype=torch.uint8), torch.full(col, 120, dtype=torch.uint8)

    def test_weight_only(self) -> None:
        """The weight setting must not affect activation or default 1D quantization."""
        weight = self.quantizer.quantize_parameter(self.source)
        self.runtime.npu_dynamic_block_mx_quant.assert_called_once_with(
            self.source, dst_type=torch.float8_e4m3fn, scale_alg=0)
        self.assertIs(weight.row_data, weight.col_data)
        self.runtime.npu_dynamic_mx_quant_with_dual_axis.return_value = (
            weight.row_data, weight.row_scale, weight.row_data.clone(), weight.col_scale)
        for value in (self.quantizer.quantize(self.source, rowwise=True, colwise=True),
                      MXFP8Quantizer(npu_ops=self.ops).quantize_parameter(self.source)):
            self.assertFalse(value.is_2d_scaled)
            self.assertIsNot(value.row_data, value.col_data)

    def test_transform_and_refresh(self) -> None:
        """Clones own one new allocation, and refreshing writes each payload once."""
        weight = self.quantizer.quantize_parameter(self.source)
        clone = weight.clone()
        self.assertNotEqual(clone.row_data.data_ptr(), weight.row_data.data_ptr())
        for view in (clone, weight.detach(), weight.t(), weight.directional_view(rowwise=True, colwise=True)):
            self.assertTrue(view.is_2d_scaled)
            self.assertIs(view.row_data, view.col_data)
        col = weight.directional_view(rowwise=False, colwise=True)
        self.assertIsNone(col.row_data)
        self.assertIs(col.col_data, weight.row_data)
        self.assertIsNone(col.clone().row_data)
        version = weight.row_data._version
        self.quantizer.quantize_and_update(weight, self.source * 2)
        self.assertEqual(weight.row_data._version, version + 1)
        self.assertIs(weight.row_data, weight.col_data)
        torch.testing.assert_close(weight.row_data.float(), self.source.float() * 2)

    def test_gather_directions(self) -> None:
        """Pack Q once and restore both aliases even after reshard and recompute."""
        shard = self.quantizer.quantize_parameter(self.source)
        full = None
        for phase, reshard, replay, row, col in (
            ("forward", True, False, True, False),
            ("backward", True, False, False, True),
            ("backward", True, True, True, True),
            ("forward", False, False, True, True),
        ):
            shard.fsdp_full_recompute = replay
            context = FSDPGatherContext((128, 96), (64, 96), phase, reshard, 2)
            packed, metadata = shard.fsdp_pre_all_gather(context)
            size = shard.numel() + row * shard.row_scale.numel() + col * shard.col_scale.numel()
            self.assertEqual(packed.numel(), size)
            full = shard.fsdp_post_all_gather(packed.repeat(2), metadata, out=full)
            self.assertTrue(full.is_2d_scaled)
            self.assertEqual((full.is_rowwise(), full.is_colwise()), (row, col))
            if row and col:
                self.assertIs(full.row_data, full.col_data)
            full.fsdp_free_unsharded()

    def test_empty_and_invalid(self) -> None:
        """Empty expert shards need no kernel, and unavailable kernels fail explicitly."""
        source = self.source.new_empty((0, 64, 96))
        context = FSDPGatherContext((1, 64, 96), (1, 64, 96), "forward", False, 2)
        empty = self.quantizer.quantize_parameter(source)
        self.assertTrue(empty.is_2d_scaled)
        self.assertIs(empty.row_data, empty.col_data)
        self.assertEqual(empty.fsdp_gather_names(context), ("row_data", "row_scale", "col_scale"))
        default = MXFP8Quantizer(npu_ops=self.ops).quantize_parameter(source)
        self.assertFalse(default.is_2d_scaled)
        self.assertIsNot(default.row_data, default.col_data)
        self.assertEqual(default.fsdp_gather_names(context), MXFP8Tensor.fsdp_payload_names)
        self.runtime.npu_dynamic_block_mx_quant.assert_not_called()
        for shape in ((64,), (64, 95), (2, 63, 96)):
            context = WeightQuantizationContext(shape=shape, padded_shard_shape=shape, world_size=1)
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.quantizer.validate_parameter_layout(context)
        del self.runtime.npu_dynamic_block_mx_quant
        with self.assertRaisesRegex(AttributeError, "npu_dynamic_block_mx_quant"):
            self.quantizer.quantize_parameter(self.source)
        self.assertFalse(LowPrecisionDtypeScheme().enable_2d_quantization)
        for enabled in (0, 1, 2, 2.0, "true", None):
            with self.assertRaises(ValueError):
                LowPrecisionDtypeScheme(enable_2d_quantization=enabled)
        with self.assertRaises(ValueError):
            LowPrecisionDtypeScheme(weight_format="mxfp4", enable_2d_quantization=True)

    def test_family_config(self) -> None:
        """Named schemes reach dense, grouped and fused MXFP8 quantizers."""
        with patch("hyper_parallel.components.quantization.ops.npu_mxfp8._get_npu_ops", return_value=self.ops):
            for fused, enabled in product((False, True), repeat=2):
                with self.subTest(fused=fused, enabled=enabled):
                    raw = family_config(low_precision_dtype_scheme="experts", fused=fused).to_dict()
                    raw["training"]["low_precision"] = {"dtype_schemes": {
                        "experts": {"enable_2d_quantization": enabled},
                        "dense": {"enable_2d_quantization": not enabled},
                    }}
                    raw["plan_overrides"].append({
                        "match": "proj",
                        "replace": {
                            "kind": "module",
                            "implementation": {
                                "_target_": "hyper_parallel.components.modules.Linear",
                                "low_precision_dtype_scheme": "dense",
                            },
                        },
                    })
                    model = TinyMoE()
                    model.proj = torch.nn.Linear(64, 96)
                    replace_experts(model, resolve_config(raw))
                    self.assertIs(model.proj.strategy.quantizer.enable_2d_quantization, not enabled)
                    self.assertIs(model.mlp.experts.quantizer.enable_2d_quantization, enabled)

    def test_reject_module_switch(self) -> None:
        """Only dtype schemes may enable 2D weight quantization."""
        for family in (Linear, GroupedExperts):
            with self.subTest(family=family):
                with self.assertRaisesRegex((TypeError, ValueError), "enable_2d_quantization"):
                    target = ReplacementTarget(
                        family, target_path=family.__name__, low_precision_dtype_scheme="block",
                        enable_2d_quantization=True,
                    )
                    target.bind_dtype_scheme(LowPrecisionDtypeScheme())
