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
"""Layout and autograd coverage for consecutive pipelined mHC post calls."""

from contextlib import ExitStack
from copy import deepcopy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from examples.torch.module_family.config import MHCPreConfig, MHCPostConfig, MegaMhcConfig, PipelinedMhcConfig
from hyper_parallel.components.modules import MHCPre, MHCPost, MegaMhc, PipelinedMhc
from hyper_parallel.components.modules.mhc import pipelined_mhc_post
from hyper_parallel.components.modules.mhc.pipelined_mhc import ShiftedPipelinedMhcModule
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache, init_device_mesh
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed import ShardingPlanner, apply_sharding_plan
from hyper_parallel.components.ops import ops
from hyper_parallel.components.ops.impl import mhc_post as post_impl


def _post_formula(output: torch.Tensor, residual: torch.Tensor,
                  post: torch.Tensor, combine: torch.Tensor) -> torch.Tensor:
    """Model the native binding's local tensor result with an independent formula.

    Args:
        output: Sublayer output.
        residual: Residual streams.
        post: Output mixing coefficients.
        combine: Residual mixing coefficients.

    Returns:
        Local mixed streams, without a Python DTensor wrapper.
    """
    output, residual, post, combine = (
        value.to_local() if isinstance(value, DTensor) else value
        for value in (output, residual, post, combine)
    )
    return (post.unsqueeze(-1) * output.unsqueeze(-2)
            + torch.einsum("bsij,bsic->bsjc", combine, residual))


class TestPipelinedMhcPost(unittest.TestCase):
    """Keep local fused execution inside the decoder's DTensor boundaries."""

    def setUp(self) -> None:
        """Restore the process selection after all mocked layout cases finish."""
        self.addCleanup(ops.set_backends, ops.get_backends())

    def tearDown(self) -> None:
        """Remove backend-less meshes before other distributed tests run."""
        clear_device_mesh_cache()

    def test_consecutive_sequence_shards_keep_layout_and_gradients(self) -> None:
        """Feature: CP and TP/SP layouts across consecutive mHC post calls.

        Description: Compare eager and mocked CANN calls on DP/CP/TP local shards.
        Expectation: Both calls keep global geometry, local values, and all input gradients.
        """
        generator = torch.Generator().manual_seed(1560)  # pylint: disable=assignment-from-no-return
        # Keep this CPU boundary test independent of FP32 reduction-order
        # differences between full-sequence and sliced contractions.
        values = [torch.randn(shape, generator=generator, dtype=torch.float64) for shape in (
            (4, 16, 4), (4, 16, 4, 4), (4, 16, 4), (4, 16, 4, 4),
        )]
        for dp_size, cp_size, tp_size in ((1, 2, 1), (1, 1, 2), (2, 2, 2), (1, 1, 1)):
            world_size = dp_size * cp_size * tp_size
            for rank in range(world_size):
                for fused in (True, False):
                    with self.subTest(dp=dp_size, cp=cp_size, tp=tp_size, rank=rank, fused=fused):
                        ranks = tuple((index - rank) % world_size for index in range(world_size))
                        mesh = init_device_mesh(
                            "cpu", (dp_size, cp_size, tp_size), mesh_dim_names=("dp", "cp", "tp"),
                            rank_list=ranks, init_backend=False,
                        )
                        batch_length = values[0].shape[0] // dp_size
                        sequence_length = values[0].shape[1] // (cp_size * tp_size)
                        batch_start = (rank // (cp_size * tp_size)) * batch_length
                        sequence_start = (rank % (cp_size * tp_size)) * sequence_length
                        interval = (slice(batch_start, batch_start + batch_length),
                                    slice(sequence_start, sequence_start + sequence_length))
                        local = [value[interval].clone().requires_grad_() for value in values]
                        placements = (Shard(0), Shard(1), Shard(1))
                        inputs = [DTensor.from_local(value, mesh, placements) for value in local]
                        kernel = Mock(side_effect=lambda residual, combine, output, post:
                                      _post_formula(output, residual, post, combine))

                        def _post_backward(grad_output, residual, combine, output, post):
                            with torch.enable_grad():
                                r_arg = residual.detach().requires_grad_()
                                c_arg = combine.detach().requires_grad_()
                                o_arg = output.detach().requires_grad_()
                                p_arg = post.detach().requires_grad_()
                                out = _post_formula(o_arg, r_arg, p_arg, c_arg)
                                return torch.autograd.grad(out, (r_arg, c_arg, o_arg, p_arg), grad_output)

                        cann_ns = SimpleNamespace(
                            mhc_post=kernel,
                            mhc_post_backward=Mock(side_effect=_post_backward),
                        )

                        with ExitStack() as stack:
                            ops.set_backends({"mhc_post": "cann" if fused else "native"})
                            if fused:
                                stack.enter_context(patch.object(post_impl, "require_package"))
                                stack.enter_context(patch.object(
                                    torch.ops, "cann_ops_transformer", cann_ns, create=True,
                                ))
                                stack.enter_context(patch.object(
                                    torch.Tensor, "device", property(lambda _: torch.device("npu:0")),
                                ))
                            first = pipelined_mhc_post(*inputs)
                            second = pipelined_mhc_post(inputs[0], first, inputs[2], inputs[3])
                            second.to_local().square().sum().backward()

                        reference_inputs = [value.clone().requires_grad_() for value in values]
                        reference_first = _post_formula(*reference_inputs)
                        reference_second = _post_formula(
                            reference_inputs[0], reference_first, reference_inputs[2], reference_inputs[3],
                        )
                        for actual, expected in ((first, reference_first), (second, reference_second)):
                            self.assertIsInstance(actual, DTensor)
                            self.assertIs(actual.device_mesh, mesh)
                            self.assertEqual(actual.placements, placements)
                            self.assertEqual(actual.shape, expected.shape)
                            torch.testing.assert_close(actual.to_local(), expected[interval])
                        reference_second[interval].square().sum().backward()
                        for value, reference in zip(local, reference_inputs):
                            torch.testing.assert_close(value.grad, reference.grad[interval])
                        self.assertEqual(kernel.call_count, 2 if fused else 0)
                        for call in kernel.call_args_list:
                            for argument in call.args:
                                self.assertNotIsInstance(argument, DTensor)


class TestMHCLocalBoundaries(unittest.TestCase):
    """Exercise real DTensor ownership with CPU kernels and differentiable parameter views."""

    def setUp(self) -> None:
        """Use backend-less topology and restore process-global mesh and random state."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)
        torch.manual_seed(913)
        self.mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("cp", "tp"),
                                     rank_list=(0, 1, 2, 3), init_backend=False)
        self.placements = (Shard(1), Shard(1))

    def _prepare_validation(self, module: torch.nn.Module) -> None:
        """Install replicated parameters and the real validation boundary on a logical mesh."""
        plan = ShardingPlanner(derive=False).plan(
            module, self.mesh, cp_size=2, tp_size=2, sequence_parallel=True,
        )
        apply_sharding_plan(module, plan, self.mesh, validate_mode=True)
        self.assertIn("forward", module.__dict__)

    @staticmethod
    def _local(value: torch.Tensor) -> torch.Tensor:
        """Read a local value or gradient without altering autograd."""
        return value.to_local() if isinstance(value, DTensor) else value

    def _check_outputs_and_backward(self, actual: tuple, expected: tuple, *, distributed: bool = False) -> None:
        """Check every output, then apply the same nonconstant upstream gradients."""
        self.assertEqual(len(actual), len(expected))
        for value, target in zip(actual, expected):
            if distributed:
                self.assertIsInstance(value, DTensor)
                self.assertEqual(value.placements, self.placements)
                self.assertEqual(value.shape[:2], (target.shape[0], 4 * target.shape[1]))
            else:
                self.assertNotIsInstance(value, DTensor)
            torch.testing.assert_close(self._local(value), target)
        upstream = [torch.randn_like(value) for value in expected]
        sum((self._local(value) * grad).sum() for value, grad in zip(actual, upstream)).backward()
        sum((value * grad).sum() for value, grad in zip(expected, upstream)).backward()

    def _check_parameter_gradients(self, actual: torch.nn.Module, expected: torch.nn.Module) -> None:
        """Every owned parameter must receive the same local contribution as eager Torch."""
        for name, target in expected.named_parameters():
            value = actual.get_parameter(name)
            self.assertIsNotNone(value.grad, name)
            torch.testing.assert_close(self._local(value.grad), target.grad, msg=name)

    def test_pipelined_coefficients_support_local_and_dtensor_inputs(self) -> None:
        """Weighted normalization and all predictor parameters retain gradients in both entry modes."""
        for distributed_input in (False, True):
            with self.subTest(distributed_input=distributed_input):
                member = PipelinedMhc(config=PipelinedMhcConfig(4, 8, sinkhorn_iters=3))
                reference = deepcopy(member)
                self._prepare_validation(member)
                x = torch.randn(2, 3, 4, 8, requires_grad=True)
                rx = x.detach().clone().requires_grad_()
                argument = DTensor.from_local(x, self.mesh, self.placements) if distributed_input else x
                actual, expected = member(argument), reference(rx)
                self._check_outputs_and_backward(actual, expected)
                torch.testing.assert_close(x.grad, rx.grad)
                self._check_parameter_gradients(member, reference)

    def test_pre_passes_only_local_inputs_and_weights_to_kernel(self) -> None:
        """Opaque pre kernels see local geometry while gamma and predictor gradients remain connected."""
        for use_gamma in (False, True):
            with self.subTest(gamma=use_gamma):
                member = MHCPre(config=MHCPreConfig(4, 8, use_gamma=use_gamma))
                reference = deepcopy(member)
                self._prepare_validation(member)
                x = torch.randn(2, 3, 32, requires_grad=True)
                rx = x.detach().clone().requires_grad_()

                def _kernel(value, phi, alpha, beta, streams, *settings):
                    """Expose every native argument to the autograd boundary check."""
                    gamma = settings[-1]
                    for argument in (value, phi, alpha, beta, gamma):
                        self.assertNotIsInstance(argument, DTensor)
                    value = value if gamma is None else value * gamma
                    logits = value @ phi.T + beta
                    pre, post, mixing = logits.split((streams, streams, streams * streams), -1)
                    return pre * alpha[0], post * alpha[1], mixing.unflatten(-1, (streams, streams)) * alpha[2], value

                with patch("hyper_parallel.components.modules.mhc.mhc_pre.mhc_pre", side_effect=_kernel):
                    actual = member(DTensor.from_local(x, self.mesh, self.placements))
                    expected = reference(rx)
                self._check_outputs_and_backward(actual, expected)
                torch.testing.assert_close(x.grad, rx.grad)
                self._check_parameter_gradients(member, reference)

    def test_post_accepts_mixed_local_token_inputs(self) -> None:
        """Unannotated tensors represent local rows, including when they precede the DTensor input."""
        member = MHCPost(config=MHCPostConfig(4))
        reference_member = deepcopy(member)
        self._prepare_validation(member)
        inputs = [torch.randn(shape, requires_grad=True) for shape in
                  ((2, 3, 8), (2, 3, 32), (2, 3, 4), (2, 3, 4, 4))]
        reference = [value.detach().clone().requires_grad_() for value in inputs]
        args = [inputs[0], DTensor.from_local(inputs[1], self.mesh, self.placements), *inputs[2:]]
        self._check_outputs_and_backward((member(*args),), (reference_member(*reference),))
        for value, target in zip(inputs, reference):
            torch.testing.assert_close(value.grad, target.grad)

    def test_shifted_and_mega_preserve_every_gradient(self) -> None:
        """Both shifted interfaces preserve token ownership, predictor gradients and norm gradients."""
        config = SimpleNamespace(num_stream=4, hidden_size=8, sinkhorn_iters=20,
                                 hc_eps=1e-6, norm_eps=1e-6, use_gamma=False,
                                 optimized_modules={"pipelined_mhc": {"shifted": True}})
        for mega in (False, True):
            with self.subTest(mega=mega):
                member = MegaMhc(config=MegaMhcConfig(8)) if mega else PipelinedMhc(config=config)
                reference = deepcopy(member)
                self._prepare_validation(member)
                inputs = [torch.randn(shape, requires_grad=True) for shape in
                          ((2, 3, 8), (2, 3, 4, 8), (2, 3, 4), (2, 3, 4), (2, 3, 4, 4))]
                ref_inputs = [value.detach().clone().requires_grad_() for value in inputs]
                args = [DTensor.from_local(value, self.mesh, self.placements) for value in inputs]
                if mega:
                    actual, expected = member(*args), reference(*ref_inputs)
                else:
                    norm = torch.randn(8, requires_grad=True)
                    ref_norm = norm.detach().clone().requires_grad_()
                    actual = member.advance(*args, DTensor.from_local(norm, self.mesh, (Replicate(),) * 2))
                    expected = reference.advance(*ref_inputs, ref_norm)
                self._check_outputs_and_backward(actual, expected, distributed=not mega)
                for value, target in zip(inputs, ref_inputs):
                    torch.testing.assert_close(value.grad, target.grad)
                self._check_parameter_gradients(member, reference)
                if not mega:
                    torch.testing.assert_close(norm.grad, ref_norm.grad)

    def test_native_advance_uses_the_shared_local_boundary(self) -> None:
        """The native dispatch receives local tokens and full parameters and restores all five outputs."""
        config = SimpleNamespace(num_stream=4, hidden_size=8, sinkhorn_iters=20,
                                 hc_eps=1e-6, norm_eps=1e-6, use_gamma=False,
                                 optimized_modules={"pipelined_mhc": {"shifted": True, "megakernel": True}})
        member = PipelinedMhc(config=config)
        self._prepare_validation(member)
        inputs = [torch.randn(shape, requires_grad=True) for shape in
                  ((2, 3, 8), (2, 3, 4, 8), (2, 3, 4), (2, 3, 4), (2, 3, 4, 4))]
        args = [DTensor.from_local(value, self.mesh, self.placements) for value in inputs]
        norm = torch.ones(8, requires_grad=True)
        native_name = "hyper_multicore.modules.mega_mhc.function"
        native = ModuleType(native_name)
        compute = Mock(side_effect=lambda *values, **kwargs: values[:5])
        native.hyper_mega_mhc = compute
        with patch.dict(sys.modules, {native_name: native}), patch.object(
                torch.Tensor, "device", property(lambda _: SimpleNamespace(type="npu"))):
            outputs = member.advance(*args, DTensor.from_local(norm, self.mesh, (Replicate(),) * 2))
        self.assertEqual(len(compute.call_args.args), 9)
        for argument in compute.call_args.args:
            self.assertNotIsInstance(argument, DTensor)
        for value, target in zip(outputs, inputs):
            self.assertEqual(value.placements, self.placements)
            torch.testing.assert_close(value.to_local(), target)

    def test_fused_mega_uses_applier_boundary_and_keeps_parameter_gradients(self) -> None:
        """The applier hosts the original fused forward with all four differentiable weights."""
        native_name = "hyper_multicore.modules.mega_mhc.function"
        common_name = "hyper_multicore.modules.mega_mhc_common"
        native, common = ModuleType(native_name), ModuleType(common_name)
        common.validate_mega_mhc_hidden_size = Mock()

        def _kernel(*values, **kwargs):
            """Use every native input and weight in a differentiable CPU surrogate."""
            del kwargs
            output, residual, pre, post, mixing, phi, alpha, bias, norm = values
            updated = _post_formula(output, residual, post, mixing)
            updated = updated + 0.01 * (phi.sum() + alpha.sum() + bias.sum())
            return updated, pre, post, mixing, output * norm

        compute = Mock(side_effect=_kernel)
        native.hyper_mega_mhc = compute
        with patch.dict(sys.modules, {native_name: native, common_name: common}):
            config = SimpleNamespace(**vars(MegaMhcConfig(8)), optimized_modules={"mega_mhc": {"backend": "fused"}})
            member = MegaMhc(config=config)
            reference_weights = [value.detach().clone().requires_grad_() for value in member.parameters()]
            self._prepare_validation(member)
            inputs = [torch.randn(shape, requires_grad=True) for shape in
                      ((2, 3, 8), (2, 3, 4, 8), (2, 3, 4), (2, 3, 4), (2, 3, 4, 4))]
            ref_inputs = [value.detach().clone().requires_grad_() for value in inputs]
            actual = member(*(DTensor.from_local(value, self.mesh, self.placements) for value in inputs))
            expected = _kernel(*ref_inputs, *reference_weights)
        self._check_outputs_and_backward(actual, expected)
        self.assertEqual(len(compute.call_args.args), 9)
        for value in compute.call_args.args:
            self.assertNotIsInstance(value, DTensor)
        for value, target in zip(inputs, ref_inputs):
            torch.testing.assert_close(value.grad, target.grad)
        for value, target in zip(member.parameters(), reference_weights):
            torch.testing.assert_close(self._local(value.grad), target.grad)

    def test_shifted_rejects_mismatched_token_placements(self) -> None:
        """The advance entry checks token ownership because it bypasses Module.__call__."""
        config = SimpleNamespace(num_stream=4, hidden_size=8, sinkhorn_iters=20,
                                 hc_eps=1e-6, norm_eps=1e-6, use_gamma=False)
        member = ShiftedPipelinedMhcModule(config=config)
        values = [torch.randn(shape) for shape in
                  ((2, 3, 8), (2, 3, 4, 8), (2, 3, 4), (2, 3, 4), (2, 3, 4, 4))]
        args = [DTensor.from_local(value, self.mesh, self.placements) for value in values]
        args[2] = DTensor.from_local(values[2], self.mesh, (Shard(1), Replicate()))
        with self.assertRaisesRegex(ValueError, "matching token placements"):
            member.advance(*args, torch.ones(8))
