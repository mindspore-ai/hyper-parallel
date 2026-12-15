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
"""Regression coverage for foundation-op ownership and migrated autograd bridges."""

import ast
import inspect
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyper_parallel.components.ops import ops
from hyper_parallel.components.ops.impl import (
    grouped_matmul, grouped_swiglu, mhc_post, moe_router, moe_token_permute, moe_token_unpermute,
    rms_norm, rope, sinkhorn, swiglu,
)
from tests.common.op_precision_suite import precision_cases


class TestFoundationAdapters(unittest.TestCase):
    """Keep functional above ops and retain the migrated kernel boundary contracts."""

    def setUp(self) -> None:
        """Restore process configuration and reject legacy functional imports in loaders."""
        previous = ops.get_backends()
        self.addCleanup(ops.set_backends, previous)
        ops.set_backends({})
        blocker = patch.dict(sys.modules, {
            f"hyper_parallel.components.functional.{name}": None
            for name in ("mhc_post", "sinkhorn", "rms_norm", "rotary_embedding", "grouped_matmul")
        })
        blocker.start()
        self.addCleanup(blocker.stop)

    def test_a_families_do_not_depend_on_functional(self) -> None:
        """Check eager and delayed imports across all A-owned families."""
        for module in (rms_norm, swiglu, rope, mhc_post, sinkhorn, grouped_matmul,
                       grouped_swiglu, moe_router, moe_token_permute, moe_token_unpermute):
            with self.subTest(module=module.__name__):
                tree = ast.parse(inspect.getsource(module))
                imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
                imports += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                            for alias in node.names]
                self.assertFalse([name for name in imports if name and "components.functional" in name])

    def test_npu_token_adapters_capture_data_dependent_routes(self) -> None:
        """Capture routed token counts once and replay outputs and VJPs for empty and nonempty batches."""
        def permute_kernel(states, indices):
            """Emulate the vendor permutation boundary using ordinary CPU tensor operations."""
            order = indices.flatten().argsort(stable=True)
            return states.repeat_interleave(indices.shape[1], dim=0)[order], order.argsort().int()

        def restore_kernel(states, positions, weights):
            """Emulate the vendor weighted reduction without specializing the token count."""
            routed = states[positions.long()].reshape(*weights.shape, states.shape[-1])
            return (routed * weights.unsqueeze(-1)).sum(dim=1)

        extension = SimpleNamespace(npu_moe_token_permute=permute_kernel, npu_moe_token_unpermute=restore_kernel)
        with patch.object(moe_token_permute, "require_package", return_value=extension), patch.object(
            moe_token_unpermute, "require_package", return_value=extension,
        ):
            permute = moe_token_permute._load_npu()  # pylint: disable=protected-access
            restore = moe_token_unpermute._load_npu()  # pylint: disable=protected-access

        def routed_forward(states, indices, weights, mask):
            """Produce an unbacked route count as EP dispatch does before token restoration."""
            rows = mask.nonzero().flatten()
            selected = states.index_select(0, rows)
            routes = indices.index_select(0, rows)
            scores = weights.index_select(0, rows)
            permuted, order, positions = permute(selected, routes)
            return restore(permuted, positions, scores), order, positions

        states = torch.arange(12, dtype=torch.float32).reshape(4, 3).div(16)
        indices = torch.tensor([[1, 0], [2, 1], [0, 2], [1, 2]])
        weights = torch.tensor([[0.25, 0.5], [0.75, 0.125], [0.5, 0.25], [0.125, 0.75]])
        mask = torch.tensor([True, False, True, False])
        captured = make_fx(routed_forward, tracing_mode="symbolic")(states, indices, weights, mask)
        for mask in (mask, torch.ones(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool)):
            with self.subTest(mask=mask.tolist()):
                actual_states = states.clone().requires_grad_()
                actual_weights = weights.clone().requires_grad_()
                reference_states = states.clone().requires_grad_()
                reference_weights = weights.clone().requires_grad_()
                actual, order, positions = captured(actual_states, indices, actual_weights, mask)
                expected = reference_states[mask] * reference_weights[mask].sum(dim=1, keepdim=True)
                expected_order = indices[mask].flatten().argsort(stable=True)
                torch.testing.assert_close(order, expected_order, atol=0, rtol=0)
                torch.testing.assert_close(positions, expected_order.argsort(), atol=0, rtol=0)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                upstream = torch.arange(actual.numel(), dtype=actual.dtype).reshape_as(actual).div(8)
                actual_gradients = torch.autograd.grad(actual, (actual_states, actual_weights), upstream)
                expected_gradients = torch.autograd.grad(expected, (reference_states, reference_weights), upstream)
                for actual_grad, expected_grad in zip(actual_gradients, expected_gradients):
                    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)

    def test_npu_token_adapters_empty_input_retains_gradients(self) -> None:
        """Concrete empty inputs retain state and route-weight gradients without invoking NPU kernels."""
        kernel = Mock(side_effect=AssertionError("NPU token kernels must not receive concrete empty inputs"))
        extension = SimpleNamespace(npu_moe_token_permute=kernel, npu_moe_token_unpermute=kernel)
        with patch.object(moe_token_permute, "require_package", return_value=extension), patch.object(
            moe_token_unpermute, "require_package", return_value=extension,
        ):
            permute = moe_token_permute._load_npu()  # pylint: disable=protected-access
            restore = moe_token_unpermute._load_npu()  # pylint: disable=protected-access
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                states = torch.empty(0, 4, dtype=dtype, requires_grad=True)
                weights = torch.empty(0, 2, dtype=torch.float32, requires_grad=True)
                permuted, order, positions = permute(states, torch.empty(0, 2, dtype=torch.int32))
                output = restore(permuted, positions, weights)
                torch.testing.assert_close(output, torch.empty_like(states), atol=0, rtol=0)
                for mapping in (order, positions):
                    torch.testing.assert_close(mapping, torch.empty(0, dtype=torch.int64), atol=0, rtol=0)
                    self.assertFalse(mapping.requires_grad)
                output.sum().backward()
                torch.testing.assert_close(states.grad, torch.zeros_like(states), atol=0, rtol=0)
                torch.testing.assert_close(weights.grad, torch.zeros_like(weights), atol=0, rtol=0)
        kernel.assert_not_called()

    def test_rms_norm_loads_kernel_without_functional(self) -> None:
        """The tuple-returning NPU kernel keeps epsilon and FP32-affine conversion."""
        kernel = Mock(side_effect=lambda x, weight, *, epsilon: (x * weight + epsilon, None))
        extension = SimpleNamespace(npu_rms_norm=kernel)
        x = torch.ones(2, 4, dtype=torch.bfloat16, requires_grad=True)
        weight = torch.full((4,), 2.0, dtype=torch.float32, requires_grad=True)
        with patch.object(rms_norm, "require_package", return_value=extension):
            operation = rms_norm._load_npu_fp32_affine()  # pylint: disable=protected-access
            output = operation(x, weight, 0.25)
        torch.testing.assert_close(output, torch.full_like(x, 2.25))
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 2))
        torch.testing.assert_close(weight.grad, torch.full_like(weight, 2))
        self.assertEqual(kernel.call_args.args[0].dtype, torch.float32)
        self.assertEqual(kernel.call_args.kwargs, {"epsilon": 0.25})

    def test_mhc_post_omni_backward_preserves_argument_order(self) -> None:
        """Reshaping residuals and reordering coefficients retain all four input VJPs."""
        x = torch.ones(1, 2, 3, dtype=torch.bfloat16, requires_grad=True)
        residual = torch.ones(1, 2, 6, dtype=torch.bfloat16, requires_grad=True)
        post = torch.ones(1, 2, 2, requires_grad=True)
        matrix = torch.ones(1, 2, 2, 2, requires_grad=True)
        custom = SimpleNamespace(
            npu_ai_infra_manifold_constrained_hyper_connection_post=Mock(
                side_effect=lambda streams, _matrix, _x, _post: streams.clone()),
            npu_ai_infra_mhc_post_grad=Mock(side_effect=lambda _grad, streams, mat, block, coeff: (
                torch.full_like(streams, 2), torch.full_like(mat, 3),
                torch.full_like(block, 4), torch.full_like(coeff, 5))),
        )
        with patch.object(mhc_post, "require_package"), patch.object(torch.ops, "custom", custom):
            operation = mhc_post._load_omni()  # pylint: disable=protected-access
            operation(x, residual, post, matrix, 2).sum().backward()
        for actual, value in ((x.grad, 4), (residual.grad, 2), (post.grad, 5), (matrix.grad, 3)):
            torch.testing.assert_close(actual, torch.full_like(actual, value))
        self.assertTrue(custom.npu_ai_infra_mhc_post_grad.call_args.args[0].is_contiguous())

    def test_sinkhorn_omni_backward_uses_saved_statistics(self) -> None:
        """The moved bridge forwards numerical settings and the two saved statistics."""
        x = torch.ones(2, 3, 3, requires_grad=True)
        norm, sums = torch.zeros_like(x), torch.ones_like(x)
        custom = SimpleNamespace(
            npu_sinkhorn=Mock(return_value=(x.detach().clone(), norm, sums)),
            npu_sinkhorn_grad=Mock(side_effect=lambda grad, _norm, _sums: grad * 2),
        )
        with patch.object(sinkhorn, "require_package"), patch.object(torch.ops, "custom", custom):
            operation = sinkhorn._load_omni()  # pylint: disable=protected-access
            operation(x, 7, 0.01).sum().backward()
        self.assertEqual(custom.npu_sinkhorn.call_args.kwargs, {"out_flag": 1, "eps": 0.01, "num_iters": 7})
        self.assertIs(custom.npu_sinkhorn_grad.call_args.args[1], norm)
        self.assertIs(custom.npu_sinkhorn_grad.call_args.args[2], sums)
        torch.testing.assert_close(x.grad, torch.full_like(x, 2))

    def test_npu_interleaved_layout_and_gradients_without_functional(self) -> None:
        """Preserve partial rotation and the NPU sequence/batch layout conversion."""
        def kernel(x, cos, sin, *, rotary_mode):
            self.assertEqual(rotary_mode, "interleave")
            even, odd = x[..., ::2], x[..., 1::2]
            return torch.stack((even * cos[..., ::2] - odd * sin[..., ::2],
                                odd * cos[..., 1::2] + even * sin[..., 1::2]), dim=-1).flatten(-2)

        extension = SimpleNamespace(npu_rotary_mul=kernel)
        for case in precision_cases("rope", torch.float32):
            if case.variant != "interleaved":
                continue
            with self.subTest(case=case.name), patch.object(rope, "require_package", return_value=extension):
                inputs = [arg.detach().clone().requires_grad_(arg.requires_grad) for arg in case.args]
                operation = rope._load_npu_interleaved()  # pylint: disable=protected-access
                expected = case.reference(*inputs, **case.kwargs)
                leaves = [arg for arg in inputs if arg.requires_grad]
                expected_grads = torch.autograd.grad(sum(value.sum() for value in expected), leaves)
                actual = operation(*inputs, **case.kwargs)
                actual_grads = torch.autograd.grad(sum(value.sum() for value in actual), leaves)
                for actual_value, expected_value in zip((*actual, *actual_grads), (*expected, *expected_grads)):
                    torch.testing.assert_close(actual_value, expected_value)
