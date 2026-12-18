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
"""Gate-1 CPU unit tests for LowPrecisionLinear TP/SP, FSDP2 unwrap and DTensor propagation."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.nn.functional as F
from torch import nn

from hyper_parallel.components.modules.linear import (
    Linear,
    LowPrecisionLinear,
    replace_hif8_linear,
    replace_mxfp8_linear,
)
from hyper_parallel.components.modules.linear.linear_family import replace_linear_with_policy
from hyper_parallel.components.optim.quantized_parameters import build_quantized_shard_placement
from hyper_parallel.components.quantization.config import LowPrecisionDtypeScheme
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache, init_device_mesh
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed.tensor_parallel.param_role import ParamRole
from hyper_parallel.models._transformers.model_builder import _apply_fsdp2_with_external
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.models.replacement import ModuleReplacementRequest
from tests.ut.components.quantization.test_mxfp8_memory import IdentityMXOps


def _cpu_mxfp8_strategy() -> MXFP8LinearStrategy:
    """Build an MXFP8 strategy backed by deterministic CPU identity operators."""
    return MXFP8LinearStrategy(MXFP8Quantizer(npu_ops=IdentityMXOps()))


class _ToyMLP(nn.Module):
    """Minimal Transformer MLP exercising Colwise + Rowwise Linear TP boundaries."""

    def __init__(self, hidden_size: int = 64, intermediate_size: int = 128, bias: bool = True) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Evaluate SwiGLU with separate Colwise and Rowwise projections."""
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class _ToyBlockModel(nn.Module):
    """Wrap one MLP under standard HF naming so replacement rules match."""

    def __init__(self, hidden_size: int = 64, intermediate_size: int = 128, bias: bool = True) -> None:
        super().__init__()
        self.mlp = _ToyMLP(hidden_size=hidden_size, intermediate_size=intermediate_size, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward hidden states through the MLP block."""
        return self.mlp(hidden_states)


class TestLowPrecisionLinearTP(unittest.TestCase):
    """Verify post-TP tile alignment, FSDP2 DTensor weight unwrapping, and DTensor placement propagation."""

    def setUp(self) -> None:
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    def test_post_tp_alignment_and_fallback_with_explicit_and_inferred_roles(self, hif8_probe, mxfp8_probe) -> None:
        """Check post-TP 32-block and FSDP 64-row alignment, role inference, and optional fallback."""
        del hif8_probe, mxfp8_probe
        scheme = LowPrecisionDtypeScheme(weight_format="mxfp8", act_format="mxfp8")

        aligned_col = replace_mxfp8_linear(
            module=nn.Linear(64, 64), module_fqn="proj", context={"tp_size": 2}, tp_shard_dim=0,
        )
        self.assertIsInstance(aligned_col, LowPrecisionLinear)

        for shard_dim in (0, 1):
            with self.assertRaisesRegex(ValueError, "multiples of 32"):
                replace_mxfp8_linear(
                    module=nn.Linear(64, 64), module_fqn="proj", context={"tp_size": 4}, tp_shard_dim=shard_dim,
                )

        unaligned_source = nn.Linear(64, 64)
        kept = replace_mxfp8_linear(
            module=unaligned_source, module_fqn="proj", context={"tp_size": 4}, fallback=True, tp_shard_dim=0,
        )
        self.assertIs(kept, unaligned_source)

        hif8_col = replace_hif8_linear(
            module=nn.Linear(17, 26), module_fqn="proj", context={"tp_size": 2}, tp_shard_dim=0,
        )
        self.assertIsInstance(hif8_col, LowPrecisionLinear)
        with self.assertRaisesRegex(ValueError, "not divisible by tp_size=2"):
            replace_hif8_linear(
                module=nn.Linear(17, 25), module_fqn="proj", context={"tp_size": 2}, tp_shard_dim=0,
            )

        spec = SimpleNamespace(sharding_rules=lambda: [(["engram"], ParamRole.REPLICATED)])
        ctx_tp2 = {"tp_size": 2, "model_spec": spec}
        for fqn, source in (
            ("model.layers.0.mlp.gate_proj", nn.Linear(640, 288)),
            ("model.layers.0.mlp.down_proj", nn.Linear(288, 640)),
            ("model.layers.1.mlp.shared_experts.down_proj", nn.Linear(288, 640)),
        ):
            with self.subTest(fqn=fqn):
                with self.assertRaisesRegex(ValueError, "multiples of 32"):
                    replace_linear_with_policy(module=source, module_fqn=fqn, context=ctx_tp2, scheme=scheme)
                self.assertIs(
                    replace_linear_with_policy(
                        module=source, module_fqn=fqn, context=ctx_tp2, scheme=scheme, fallback=True,
                    ),
                    source,
                )

        engram_linear = nn.Linear(288, 288, bias=False)
        converted_engram = replace_linear_with_policy(
            module=engram_linear, module_fqn="model.layers.0.engram.wkv", context=ctx_tp2, scheme=scheme,
        )
        self.assertIsInstance(converted_engram, LowPrecisionLinear)

        fsdp_ctx = {"tp_size": 2, "mesh": SimpleNamespace(dp_shard_size=2)}
        col_64 = nn.Linear(128, 64)
        with self.assertRaisesRegex(ValueError, "FSDP block_size=64"):
            replace_linear_with_policy(
                module=col_64, module_fqn="model.layers.0.mlp.gate_proj", context=fsdp_ctx, scheme=scheme,
            )
        self.assertIs(
            replace_linear_with_policy(
                module=col_64,
                module_fqn="model.layers.0.mlp.gate_proj",
                context=fsdp_ctx,
                scheme=scheme,
                fallback=True,
            ),
            col_64,
        )

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_module_family_request_forwards_fallback_on_tp_model(self, probe) -> None:
        """Family requests support fallback=True through prepare_model_components."""
        del probe
        model = _ToyBlockModel(hidden_size=64, intermediate_size=96)
        requests = (
            ModuleReplacementRequest(
                ("mlp.*_proj",),
                Linear,
                kwargs={"weight_format": "mxfp8", "act_format": "mxfp8", "fallback": True},
            ),
        )
        prepared, _ = prepare_model_components(
            model,
            {"tp_size": 2, "tp": True, "module_replacement_requests": requests},
        )
        self.assertIs(type(prepared.mlp.gate_proj), nn.Linear)
        self.assertIs(type(prepared.mlp.up_proj), nn.Linear)
        self.assertIs(type(prepared.mlp.down_proj), nn.Linear)

    def test_fsdp2_dtensor_persistent_quantized_weight_unwrapping_and_grad(self) -> None:
        """Unwrap DTensor(QuantizedTensor) installed by FSDP2+TP without re-quantizing weights in forward."""
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("tp",), rank_list=(0, 1), init_backend=False)
        strategy = _cpu_mxfp8_strategy()
        layer = LowPrecisionLinear(64, 64, bias=True, strategy=strategy)

        raw_weight = torch.randn(32, 64, dtype=torch.bfloat16)
        persistent_qweight = strategy.quantizer.quantize_parameter(raw_weight)
        persistent_qweight.requires_grad_(True)
        dt_weight = DTensor.from_local(persistent_qweight, mesh, (Shard(0),))
        layer.weight = nn.Parameter(dt_weight, requires_grad=True)

        local_bias = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
        layer.bias = nn.Parameter(DTensor.from_local(local_bias, mesh, (Shard(0),)), requires_grad=True)

        inputs = torch.randn(2, 8, 64, dtype=torch.bfloat16, requires_grad=True)
        with patch.object(
            strategy.quantizer,
            "quantize_parameter",
            side_effect=AssertionError("Persistent weight must not be re-quantized during forward"),
        ):
            output = layer(inputs)
            loss = output.float().square().mean()
            loss.backward()

        expected = (inputs.float() @ raw_weight.float().t() + local_bias.float()).to(torch.bfloat16)
        torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-2)
        self.assertIsNotNone(inputs.grad)
        self.assertIsNotNone(layer.weight.grad)
        self.assertEqual(tuple(layer.weight.grad.shape), (32, 64))
        self.assertIsNotNone(layer.bias.grad)
        self.assertEqual(tuple(layer.bias.grad.shape), (32,))

    def test_runtime_local_shard_alignment_guard(self) -> None:
        """Catch post-sharding MX misalignment at runtime even if sharded outside replacement rules."""
        strategy = _cpu_mxfp8_strategy()
        layer = LowPrecisionLinear(64, 64, bias=False, strategy=strategy)
        layer.weight = nn.Parameter(torch.randn(16, 64, dtype=torch.bfloat16))
        with self.assertRaisesRegex(ValueError, "local weight shape after sharding is not tile aligned"):
            layer(torch.randn(4, 64, dtype=torch.bfloat16))

    def test_dtensor_placement_propagation_and_bias_guards(self) -> None:
        """Validate Colwise/Rowwise DTensor placement inference and Partial-output bias protection."""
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

        row_layer = LowPrecisionLinear(64, 64, bias=False, strategy=_cpu_mxfp8_strategy())
        row_layer.weight = nn.Parameter(
            DTensor.from_local(torch.randn(64, 32, dtype=torch.bfloat16), mesh_2d, (Replicate(), Shard(1))),
        )
        row_out = row_layer(col_out)
        self.assertIsInstance(row_out, DTensor)
        self.assertEqual(tuple(row_out.placements), (Shard(1), Partial()))

        row_with_bias = LowPrecisionLinear(64, 64, bias=True, strategy=_cpu_mxfp8_strategy())
        row_with_bias.weight = nn.Parameter(
            DTensor.from_local(torch.randn(64, 32, dtype=torch.bfloat16), mesh_2d, (Replicate(), Shard(1))),
        )
        row_with_bias.bias = nn.Parameter(
            DTensor.from_local(torch.randn(64, dtype=torch.bfloat16), mesh_2d, (Replicate(), Replicate())),
        )
        with self.assertRaisesRegex(ValueError, "deferred bias addition"):
            row_with_bias(col_out)

        plain_layer = LowPrecisionLinear(64, 64, bias=True, strategy=_cpu_mxfp8_strategy()).to(torch.bfloat16)
        x_1d = DTensor.from_local(torch.randn(2, 4, 64, dtype=torch.bfloat16), mesh_2d, (Shard(1), Replicate()))
        plain_out = plain_layer(x_1d)
        self.assertIsInstance(plain_out, DTensor)
        self.assertEqual(tuple(plain_out.placements), (Shard(1), Replicate()))

    def test_model_builder_attaches_quantized_shard_placement_for_family_override(self) -> None:
        """Enable quantized FSDP shard placement even when low_precision.enabled=False."""
        model = nn.Sequential(LowPrecisionLinear(64, 64, strategy=_cpu_mxfp8_strategy()))
        setattr(model, "_hp_module_build_context", {"low_precision": SimpleNamespace(enabled=False)})
        fsdp2_manager = MagicMock(spec=FSDP2Manager)
        fsdp2_manager.parallelize.return_value = model

        _apply_fsdp2_with_external(model, fsdp2_manager, source_shard_info={"0.weight": "meta"}, external=None)
        fsdp2_manager.parallelize.assert_called_once()
        self.assertIs(
            fsdp2_manager.parallelize.call_args.kwargs.get("placement_factory"),
            build_quantized_shard_placement,
        )


if __name__ == "__main__":
    unittest.main()
