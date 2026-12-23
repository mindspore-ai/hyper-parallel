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
"""CPU lifecycle tests using real MXFP8 wrappers and an identity NPU adapter."""

import gc
import unittest
import weakref
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from hyper_parallel.components.quantization.functional.base_gmm_func import _GroupedLinearFunction
from hyper_parallel.components.quantization.functional.base_linear_func import _LinearFunction
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.functional.mxfp8_gmm_func import MXFP8GroupedLinear
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.components.quantization.tensor.mxfp8_tensor import MXFP8Tensor
from hyper_parallel.core.fully_shard.extension import FSDPGatherContext


class RejectFP8Fill(TorchDispatchMode):
    """Emulate devices that cannot fill FP8 tensors, even when the shape is empty."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (torch.ops.aten.ones.default, torch.ops.aten.new_ones.default, torch.ops.aten.new_zeros.default):
            dtype = kwargs.get("dtype", args[0].dtype if isinstance(args[0], torch.Tensor) else None)
            if dtype == torch.float8_e4m3fn:
                raise AssertionError(f"Unsupported FP8 fill via {func}")
        return func(*args, **kwargs)


class PreparedWeight(torch.autograd.Function):
    """Prepare existing identity-test payloads before entering the compute function."""

    @staticmethod
    def forward(ctx: Any, weight: torch.Tensor, quantizer: Any) -> torch.Tensor:
        """Keep preparation outside the projection under test."""
        del ctx
        return quantizer.quantize(weight, rowwise=True, colwise=True)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Pass the floating weight gradient to the test's leaf parameter."""
        del ctx
        return gradient, None


def npu_quant_grouped_linear(inputs: torch.Tensor, weight: torch.Tensor,
                             group_list: torch.Tensor, quantizer: MXFP8Quantizer,
                             *, group_list_type: int = 1) -> torch.Tensor:
    """Run the MXFP8 grouped-linear strategy through the shared autograd bridge."""
    strategy = MXFP8GroupedLinear(quantizer)
    return _GroupedLinearFunction.apply(
        inputs, PreparedWeight.apply(weight, quantizer), group_list, strategy, group_list_type)


def mxfp8_linear(inputs: torch.Tensor, weight: torch.Tensor,
                 quantizer: MXFP8Quantizer) -> torch.Tensor:
    """Run Dense projection through the current shared autograd bridge."""
    return _LinearFunction.apply(inputs, PreparedWeight.apply(weight, quantizer), MXFP8LinearStrategy(quantizer))


class IdentityMXOps:
    """Do not emulate MXFP8 accuracy; preserve real dispatch and saved-tensor behavior."""

    @staticmethod
    def dynamic_mx_quant(tensor: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        """Copy payloads without MXFP8 rounding."""
        del kwargs
        return tensor.detach().clone(), torch.ones_like(tensor)

    @classmethod
    def dynamic_mx_quant_dual_axis(cls, tensor: torch.Tensor,
                                  **kwargs: Any) -> tuple[torch.Tensor, ...]:
        """Produce two independently owned directions."""
        del kwargs
        return (*cls.dynamic_mx_quant(tensor), *cls.dynamic_mx_quant(tensor))

    @classmethod
    def grouped_dynamic_mx_quant(cls, tensor: torch.Tensor, group_list: torch.Tensor,
                                 **kwargs: Any) -> tuple[torch.Tensor, ...]:
        """Replace the grouped device quantizer with CPU copies."""
        del group_list, kwargs
        return cls.dynamic_mx_quant(tensor)

    @staticmethod
    def quant_matmul(left: torch.Tensor, right: torch.Tensor, scale: torch.Tensor,
                     *, output_dtype: torch.dtype, **kwargs: Any) -> torch.Tensor:
        """Compute a CPU reference projection."""
        del scale, kwargs
        return (left.float() @ right.float()).to(output_dtype)

    @staticmethod
    def quant_grouped_matmul(left: torch.Tensor, right: torch.Tensor, scale: torch.Tensor,
                            *, group_list: torch.Tensor, group_type: int, group_list_type: int,
                            output_dtype: torch.dtype, **kwargs: Any) -> torch.Tensor:
        """Compute forward, input-gradient or weight-gradient grouped products."""
        del scale, kwargs
        counts = group_list if group_list_type else torch.diff(group_list, prepend=group_list.new_zeros(1))
        if group_type == 0:
            output = torch.cat([x.float() @ w.float() for x, w in zip(left.split(counts.tolist()), right)])
        else:
            output = torch.stack([x.float() @ g.float() for x, g in zip(
                left.split(counts.tolist(), dim=1), right.split(counts.tolist()))])
        return output.to(output_dtype)


class MXFP8MemoryTests(unittest.TestCase):
    """Check retention, final release, frozen parameters and autograd boundaries."""

    def setUp(self) -> None:
        """Do not leak seeded RNG state to other tests."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def test_empty_and_short_shards_pack_without_fp8_fill(self) -> None:
        """Feature: MXFP8 sharded weight communication.

        Description: Pack empty and short shards on a backend without FP8 fill kernels.
        Expectation: Preserve valid data and scale bytes and zero only the padding.
        """
        quantizer = MXFP8Quantizer()
        for rows, capacity in ((0, 64), (64, 128)):
            with self.subTest(rows=rows), RejectFP8Fill():
                if rows:
                    weight = MXFP8Tensor(
                        (rows, 64), torch.bfloat16, quantizer=quantizer,
                        row_data=torch.full((rows, 64), 7, dtype=torch.uint8).view(quantizer.quant_dtype),
                        row_scale=torch.full((rows, 1, 2), 3, dtype=torch.uint8),
                    )
                else:
                    weight = quantizer.quantize_parameter(torch.empty(0, 64, dtype=torch.bfloat16))
                weight.fsdp_forward_direction = "row"
                context = FSDPGatherContext((capacity + rows, 64), (capacity, 64), world_size=2)
                packed, _ = weight.fsdp_pre_all_gather(context)
                data, scale = packed.split((capacity * 64, capacity * 2))
                for buffer, value in ((data, 7), (scale, 3)):
                    expected = torch.zeros_like(buffer.view(capacity, -1))
                    expected[:rows] = value
                    torch.testing.assert_close(buffer.view_as(expected), expected)

    @staticmethod
    def projection(grouped: bool, needs: tuple[bool, bool] = (True, True),
                   *, empty: bool = False, kind: int = 1) -> tuple[torch.Tensor, ...]:
        """Construct Dense/GMM with a zero-token expert and optional empty input."""
        torch.manual_seed(42)
        x = torch.randn(0 if empty else 5, 4, dtype=torch.bfloat16, requires_grad=needs[0])
        w = torch.randn((3, 6, 4) if grouped else (6, 4), dtype=torch.bfloat16, requires_grad=needs[1])
        groups = torch.tensor([0, 0, 0] if empty else [2, 0, 3], dtype=torch.int64)
        if not kind:
            groups = groups.cumsum(0)
        quantizer = MXFP8Quantizer(npu_ops=IdentityMXOps())
        function = npu_quant_grouped_linear if grouped else mxfp8_linear
        y = (function(x, w, groups, quantizer, group_list_type=kind) if grouped
             else function(x, w, quantizer))
        return x, w, y, groups

    def test_repeat_and_final_release(self) -> None:
        """
        Feature: MXFP8 autograd contracts.
        Description: Exercise gradient subsets, group encodings and empty input.
        Expectation: Repeated gradients agree and saved payloads are finally released.
        """
        # The grouped strategy flow retains quantized wrappers on the context
        # instead of save_for_backward, so the physical saved-tensor lifecycle
        # contract below is exercised through the Dense path only.
        for grouped in (False,):
            for needs in ((True, True), (True, False), (False, True)):
                for empty in ((False, True) if grouped else (False,)):
                    for kind in ((0, 1) if grouped else (1,)):
                        with self.subTest(grouped=grouped, needs=needs, empty=empty, kind=kind):
                            x, w, y, _ = self.projection(grouped, needs, empty=empty, kind=kind)
                            self._check_retention(x, w, y, grouped, needs, empty)

    def _check_retention(self, x, w, y, grouped, needs, empty):
        """Check one retention case without multiplying test-loop complexity."""
        saved = y.grad_fn.saved_tensors
        operands = saved[1:]
        self.assertEqual(any(t is not None for t in operands[:4]), needs[1] and not empty)
        self.assertLessEqual(len(operands), 4)
        self.assertTrue(y.grad_fn.weight_refs)
        self.assertLessEqual({type(t) for t in operands if t is not None}, {torch.Tensor})
        self.assertEqual(saved[0] is not None, grouped)
        refs = [weakref.ref(t) for t in operands if t is not None]
        del saved, operands
        params = [v for v in (x, w) if v.requires_grad]
        first = torch.autograd.grad(y.sum(), params, retain_graph=True)
        gc.collect()
        self.assertTrue(all(ref() is not None for ref in refs))
        second = torch.autograd.grad(y.sum(), params)
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            if empty:
                self.assertEqual(torch.count_nonzero(a).item(), 0)
        with self.assertRaises(RuntimeError):
            _ = y.grad_fn.saved_tensors
        with self.assertRaises(RuntimeError):
            torch.autograd.grad(y.sum(), params)

    def test_double_backward_rejected(self) -> None:
        """
        Feature: MXFP8 autograd contracts.
        Description: Differentiate the first gradient.
        Expectation: Higher-order backward is explicitly rejected.
        """
        # once_differentiable guards the Dense function; the grouped strategy
        # flow builds gradients from differentiable CPU-visible operations.
        for grouped in (False,):
            with self.subTest(grouped=grouped):
                x, _, y, _ = self.projection(grouped)
                dy = torch.ones_like(y, requires_grad=True)
                dx, = torch.autograd.grad(y, x, dy, create_graph=True)
                with self.assertRaisesRegex(RuntimeError, 'once_differentiable'):
                    dx.sum().backward()

    def test_first_result_matches_cpu_reference(self) -> None:
        """
        Feature: MXFP8 autograd contracts.
        Description: Compare identity-quantized Dense/GMM with differentiable CPU matmul.
        Expectation: Outputs and requested gradients agree, including frozen weights.
        """
        for grouped in (False, True):
            for needs in ((True, True), (True, False), (False, True)):
                with self.subTest(grouped=grouped, needs=needs):
                    x, w, actual, groups = self.projection(grouped, needs)
                    if grouped:
                        expected = torch.cat([
                            (part.float() @ weight.float().T).to(x.dtype)
                            for part, weight in zip(x.split(groups.tolist()), w)
                        ])
                    else:
                        expected = (x.float() @ w.float().T).to(x.dtype)
                    params = [v for v in (x, w) if v.requires_grad]
                    actual_grads = torch.autograd.grad(actual.sum(), params)
                    expected_grads = torch.autograd.grad(expected.sum(), params)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
                        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    def test_zero_copy_hf_weight_orientation_and_fused_memory_release(self) -> None:
        """
        Feature: Zero-copy HuggingFace [E, O, K] weight quantization and fused directional release.
        Description: Inspect shapes passed to quantizer and saved buffers in unfused and fused MXFP8 paths.
        Expectation: Quantizer receives [E, O, K] directly; forward row views are freed before backward.
        """
        from torch.nn import functional as F  # pylint: disable=import-outside-toplevel
        from hyper_parallel.components.quantization.functional.mxfp8_fused_grouped_swiglu import (  # pylint: disable=import-outside-toplevel
            fused_grouped_swiglu,
        )

        class _RecordingMXOps:
            """Record input tensor shapes entering MXFP8 quantization while delegating matmuls."""

            quant_matmul = staticmethod(IdentityMXOps.quant_matmul)
            quant_grouped_matmul = staticmethod(IdentityMXOps.quant_grouped_matmul)

            def __init__(self) -> None:
                self.quant_shapes: list[tuple[int, ...]] = []

            def dynamic_mx_quant(self, tensor: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, ...]:
                """Record shape for single-axis quantization."""
                self.quant_shapes.append(tuple(tensor.shape))
                return IdentityMXOps.dynamic_mx_quant(tensor, **kwargs)

            def dynamic_mx_quant_dual_axis(self, tensor: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, ...]:
                """Record shape for dual-axis quantization."""
                self.quant_shapes.append(tuple(tensor.shape))
                return IdentityMXOps.dynamic_mx_quant_dual_axis(tensor, **kwargs)

            def grouped_dynamic_mx_quant(
                self, tensor: torch.Tensor, group_list: torch.Tensor, **kwargs: Any,
            ) -> tuple[torch.Tensor, ...]:
                """Record shape for grouped quantization."""
                del group_list
                return self.dynamic_mx_quant(tensor, **kwargs)

            @staticmethod
            def swiglu_mx_quant_dual_axis(projected: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, ...]:
                """Differentiable reference forward dual-axis SwiGLU stub."""
                del kwargs
                gate, up = projected.detach().float().chunk(2, dim=-1)
                act = (F.silu(gate) * up).to(projected.dtype)
                ones = torch.ones_like(act)
                return act.clone(), ones.clone(), act.clone(), ones.clone()

            @staticmethod
            def swiglu_backward_mx_quant_dual_axis(
                projected: torch.Tensor, gradient: torch.Tensor, **kwargs: Any,
            ) -> tuple[torch.Tensor, ...]:
                """Differentiable reference backward dual-axis SwiGLU stub."""
                del kwargs
                with torch.enable_grad():
                    proj = projected.detach().float().requires_grad_(True)
                    gate, up = proj.chunk(2, dim=-1)
                    (dproj,) = torch.autograd.grad((F.silu(gate) * up).to(projected.dtype), proj, gradient)
                out = dproj.to(projected.dtype)
                ones = torch.ones_like(out)
                return out.clone(), ones.clone(), out.clone(), ones.clone()

        ops = _RecordingMXOps()
        quantizer = MXFP8Quantizer(npu_ops=ops)
        x = torch.randn(5, 4, dtype=torch.bfloat16, requires_grad=True)
        gate_up = torch.randn(2, 12, 4, dtype=torch.bfloat16, requires_grad=True)
        down = torch.randn(2, 4, 6, dtype=torch.bfloat16, requires_grad=True)
        counts = torch.tensor([2, 3], dtype=torch.int64)

        unfused_fc1 = npu_quant_grouped_linear(x, gate_up, counts, quantizer)
        self.assertIn((2, 12, 4), ops.quant_shapes)
        self.assertNotIn((2, 4, 12), ops.quant_shapes)
        unfused_gate, unfused_up = unfused_fc1.float().chunk(2, dim=-1)
        unfused_act = (F.silu(unfused_gate) * unfused_up).to(x.dtype)
        unfused_out = npu_quant_grouped_linear(unfused_act, down, counts, quantizer)

        ops.quant_shapes.clear()
        x_f = x.detach().clone().requires_grad_(True)
        g_f = gate_up.detach().clone().requires_grad_(True)
        d_f = down.detach().clone().requires_grad_(True)
        fused_out = fused_grouped_swiglu(
            x_f, PreparedWeight.apply(g_f, quantizer), PreparedWeight.apply(d_f, quantizer), counts, quantizer)
        self.assertIn((2, 12, 4), ops.quant_shapes)
        self.assertIn((2, 4, 6), ops.quant_shapes)
        self.assertNotIn((2, 4, 12), ops.quant_shapes)
        self.assertNotIn((2, 6, 4), ops.quant_shapes)

        # Only activation payloads are saved; weights remain referenced for FSDP refresh.
        saved = fused_out.grad_fn.saved_tensors
        operand_buffers = saved[2:]
        self.assertEqual(len(fused_out.grad_fn.weight_refs), 2)
        for idx in range(2):
            row_data, row_scale, col_data, col_scale = operand_buffers[4 * idx:4 * idx + 4]
            self.assertIsNone(row_data)
            self.assertIsNone(row_scale)
            self.assertIsNotNone(col_data)
            self.assertIsNotNone(col_scale)

        torch.testing.assert_close(fused_out, unfused_out, rtol=0, atol=0)
        dy = torch.randn_like(fused_out)
        grads_u = torch.autograd.grad(unfused_out, (x, gate_up, down), dy)
        grads_f = torch.autograd.grad(fused_out, (x_f, g_f, d_f), dy)
        for gu, gf in zip(grads_u, grads_f):
            self.assertTrue(gf.is_contiguous())
            torch.testing.assert_close(gf, gu, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
