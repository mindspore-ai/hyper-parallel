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
"""Native traceable collectives without changing eager dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_parallel.core.utils import communication


class TestDifferentiableCollectives(unittest.TestCase):
    """Preserve collective arguments and gradients through the native APIs."""

    def test_graph_all_reduce_uses_native_autograd(self):
        """Native all-reduce retains reduction names and tensor gradients."""
        for op, expected_op, scale in (("sum", "sum", 2), ("avg", "sum", 2), ("mean", "avg", 1)):
            with self.subTest(op=op):
                inputs = torch.randn(2, 3, requires_grad=True)
                collective = Mock(side_effect=lambda value, *_args, factor=scale: value * factor)
                with patch.multiple(
                    communication,
                    _is_tracing_or_compiling=Mock(return_value=True),
                    _LEGACY_ALL_REDUCE=False,
                    _functional_collectives=SimpleNamespace(all_reduce=collective),
                ):
                    actual = communication.differentiable_all_reduce(inputs, op, "tp")
                    actual.sum().backward()
                collective.assert_called_once_with(inputs, expected_op, "tp")
                torch.testing.assert_close(actual, inputs * scale)
                torch.testing.assert_close(inputs.grad, torch.full_like(inputs, scale))

    def test_legacy_graph_all_reduce_sum_backward(self) -> None:
        """A SUM without native autograd must also reduce non-contiguous upstream gradients."""
        inputs = torch.arange(6.).reshape(2, 3).requires_grad_()
        upstream = torch.arange(6.).reshape(3, 2).t()
        collective = Mock(side_effect=lambda value, *_: value.detach() * 2)
        with patch.multiple(
            communication,
            _is_tracing_or_compiling=Mock(return_value=True),
            _LEGACY_ALL_REDUCE=True,
            _functional_collectives=SimpleNamespace(all_reduce=collective),
        ):
            result = communication.differentiable_all_reduce(inputs, torch.distributed.ReduceOp.SUM, "tp")
            result.backward(upstream)
            self.assertEqual(collective.call_count, 2)
            self.assertTrue(collective.call_args.args[0].is_contiguous())
            self.assertEqual(collective.call_args.args[1:], ("sum", "tp"))
            torch.testing.assert_close(result, inputs * 2)
            torch.testing.assert_close(inputs.grad, upstream * 2)

            maximum = communication.differentiable_all_reduce(inputs, "max", "tp")
            collective.assert_called_with(inputs, "max", "tp")
            self.assertFalse(maximum.requires_grad)

    def test_legacy_graph_sum_without_grad_uses_native_collective(self) -> None:
        """Detached statistics and no-grad regions skip the explicit backward wrapper."""
        wrapper, backend = Mock(), Mock()
        with patch.multiple(
            communication,
            _is_tracing_or_compiling=Mock(return_value=True),
            _LEGACY_ALL_REDUCE=True,
            _LegacyAllReduceSum=wrapper,
            _functional_collectives=backend,
        ):
            counts = torch.ones(2)
            communication.differentiable_all_reduce(counts, "sum", "tp")
            with torch.no_grad():
                communication.differentiable_all_reduce(counts.requires_grad_(), "sum", "tp")
            wrapper.apply.assert_not_called()
            self.assertEqual(backend.all_reduce.call_count, 2)

    def test_graph_all_gather_keeps_nonzero_dim_and_autograd(self):
        """Negative axes normalize before native gathering without changing shard order."""
        for axis in (0, 2, -1, -2):
            with self.subTest(axis=axis):
                inputs = torch.arange(24.0).reshape(2, 3, 4).requires_grad_()
                collective = Mock(side_effect=lambda value, dim, _group: torch.cat((value, value + 100), dim=dim))
                backend = SimpleNamespace(all_gather_single=collective)
                with patch.object(communication, "_is_tracing_or_compiling", return_value=True), \
                        patch.object(communication, "_functional_collectives", backend):
                    actual = communication.differentiable_all_gather_concat(inputs, "tp", 2, axis)
                    upstream = torch.arange(actual.numel(), dtype=inputs.dtype).reshape(
                        tuple(reversed(actual.shape))
                    ).permute(2, 1, 0)
                    self.assertFalse(upstream.is_contiguous())
                    actual.backward(upstream)
                collective.assert_called_once_with(inputs, axis % inputs.ndim, "tp")
                torch.testing.assert_close(actual, torch.cat((inputs, inputs + 100), dim=axis), rtol=0, atol=0)
                left, right = upstream.chunk(2, dim=axis)
                torch.testing.assert_close(inputs.grad, left + right, rtol=0, atol=0)

        with patch.object(communication, "_is_tracing_or_compiling", return_value=True), \
                patch.object(communication, "_functional_collectives") as backend:
            for axis in (3, -4):
                with self.subTest(invalid_axis=axis), self.assertRaises(IndexError):
                    communication.differentiable_all_gather_concat(inputs, "tp", 2, axis)
        backend.all_gather_single.assert_not_called()

    def test_graph_reduce_scatter_keeps_average_and_autograd(self):
        """Average normalization follows the native SUM collective."""
        for op, scale in (("sum", 2), ("avg", 1)):
            with self.subTest(op=op):
                inputs = torch.arange(8.0).reshape(2, 4).requires_grad_()
                collective = Mock(side_effect=lambda value, _op, axis, _group: value.chunk(2, axis)[0] * 2)
                backend = SimpleNamespace(reduce_scatter_single=collective)
                with patch.object(communication, "_is_tracing_or_compiling", return_value=True), \
                        patch.object(communication, "_functional_collectives", backend):
                    actual = communication.differentiable_reduce_scatter(inputs, 2, 1, op, "tp")
                    actual.sum().backward()
                collective.assert_called_once_with(inputs, "sum", 1, "tp")
                torch.testing.assert_close(actual, inputs[:, :2] * scale)
                torch.testing.assert_close(
                    inputs.grad, torch.tensor([[1., 1., 0., 0.], [1., 1., 0., 0.]]) * scale
                )

    def test_eager_collectives_keep_legacy_dispatch(self):
        """Native functional collectives remain absent from the eager path."""
        inputs = torch.ones(2, 4)
        with patch.object(communication, "_is_tracing_or_compiling", return_value=False), \
                patch.object(communication, "_functional_collectives") as backend, \
                patch.object(communication.dist_func, "all_gather", return_value=(inputs, inputs)) as gather, \
                patch.object(communication.dist_func, "reduce_scatter", return_value=inputs[:, :2] * 2) as scatter, \
                patch.object(communication.dist_func, "all_reduce", return_value=inputs * 2) as reduce:
            actual_gather = communication.differentiable_all_gather_concat(inputs, "tp", 2, 1)
            actual_scatter = communication.differentiable_reduce_scatter(inputs, 2, 1, "avg", "tp")
            actual_reduce = communication.differentiable_all_reduce(inputs, "sum", "tp")
        gather.assert_called_once_with(inputs, group="tp")
        self.assertEqual(scatter.call_count, 1)
        reduce.assert_called_once_with(inputs, op=torch.distributed.ReduceOp.SUM, group="tp")
        self.assertEqual(backend.mock_calls, [])
        torch.testing.assert_close(actual_gather, torch.cat((inputs, inputs), dim=1))
        torch.testing.assert_close(actual_scatter, inputs[:, :2])
        torch.testing.assert_close(actual_reduce, inputs * 2)

    def test_legacy_gather_layout_and_grad_mode(self):
        """On older Torch, gather rank rows on axis zero and reconstruct the requested axis."""
        value = torch.arange(6.).reshape(2, 3).requires_grad_()

        def gather_rows(local, axis, group):
            del group
            return torch.cat((local, local + 10), dim=axis)

        training, inference = Mock(side_effect=gather_rows), Mock(side_effect=gather_rows)
        legacy = SimpleNamespace(all_gather_tensor_autograd=training, all_gather_tensor=inference)
        with patch.object(communication, "_functional_collectives", legacy), \
                patch.object(communication, "_is_tracing_or_compiling", return_value=True), \
                patch.object(communication.dist, "get_world_size", return_value=2):
            # Resolve the legacy API even when the installed Torch provides the new names.
            with patch.multiple(communication,
                                _functional_all_gather=communication._resolve_functional_collective("all_gather"),
                                _functional_all_gather_forward=communication._resolve_functional_collective(
                                    "all_gather", autograd=False)):
                for enabled, selected in ((True, training), (False, inference)):
                    with self.subTest(grad=enabled), torch.set_grad_enabled(enabled):
                        result = communication.differentiable_all_gather_concat(value, "tp", 2, 1)
                        selected.assert_called_once_with(value, 0, "tp")
                        torch.testing.assert_close(result, torch.cat((value, value + 10), dim=1))

    def test_legacy_collectives_materialize_contiguous_backward_inputs(self) -> None:
        """Both legacy adjoints receive contiguous gradients without changing their values."""
        layouts = {}

        def record_grad(name: str, output: torch.Tensor) -> torch.Tensor:
            output.register_hook(lambda grad: layouts.update({name: grad.is_contiguous()}))
            return output

        def gather(value: torch.Tensor, *_args) -> torch.Tensor:
            return record_grad("gather", torch.cat((value, value), dim=0))

        def scatter(value: torch.Tensor, *_args) -> torch.Tensor:
            return record_grad("scatter", value[:, :2].clone())

        inputs = torch.arange(16.0).reshape(1, 4, 4).requires_grad_()
        gather_grad = torch.arange(32.0).reshape(1, 8, 4).transpose(1, 2)
        scatter_grad = torch.arange(8.0).reshape(1, 4, 2).transpose(1, 2)
        with patch.multiple(
            communication,
            _is_tracing_or_compiling=Mock(return_value=True),
            _functional_collectives=SimpleNamespace(),
            _functional_all_gather=gather,
            _functional_reduce_scatter=scatter,
            _LEGACY_COLLECTIVES_NEED_CONTIGUOUS_GRAD=True,
        ), patch.object(communication.dist, "get_world_size", return_value=2):
            gathered = communication.differentiable_all_gather_concat(inputs, "tp", 2, -1)
            scattered = communication.differentiable_reduce_scatter(inputs, 2, 1, "sum", "tp")
            gradient, = torch.autograd.grad((gathered, scattered), inputs, (gather_grad, scatter_grad))

        self.assertEqual(layouts, {"gather": True, "scatter": True})
        expected = gather_grad[..., :4] + gather_grad[..., 4:]
        expected[:, :2] += scatter_grad
        torch.testing.assert_close(gradient, expected, rtol=0, atol=0)
