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
"""Pre-reduce delivery regression, including the former parameter-gate counterexample."""

import gc
import types
import unittest
import weakref
from typing import Any

import torch
from torch.utils.checkpoint import DefaultDeviceType

from hyper_parallel.core.activation_memory.api import checkpoint
from hyper_parallel.core.fully_shard.hook_function import PostBackwardFunction
from hyper_parallel.core.fully_shard.hsdp_param import HSDPParamV2
from hyper_parallel.core.fully_shard.hsdp_scheduler import HSDPSchedulerContext, HSDPSchedulerV2
from hyper_parallel.core.fully_shard.hsdp_state import HSDPStateV2
from tests.common.moonep.hook_owner import make_module_hook_owner
from tests.common.mark_utils import arg_mark


def make_delivery(fused: bool = False) -> tuple:
    """Use real FSDP accumulation while replacing only the collective submission."""
    weights = [torch.nn.Parameter(torch.full((1, 1, 1), value)) for value in (2.0, 3.0)]
    params = []
    for weight in weights:
        param = object.__new__(HSDPParamV2)
        param._unsharded_param = weight
        param.unsharded_accumulated_grad = None
        param.reduce_dtype = torch.float32
        params.append(param)
    state = object.__new__(HSDPStateV2)
    state.hsdp_params = params
    state.module_name = "delivery"
    state.comm_fusion_policy = types.SimpleNamespace(enable_comm_fusion=False)
    state.reshard_after_backward = False
    state._wait_prev_reduce_scatter = lambda: []
    state._wait_prev_reduce_scatter_without_all_reduce = lambda: None
    state.issue_prev_fused_all_reduce = lambda _groups: None
    reduced, events = [], []

    def consume() -> None:
        """Capture complete gradients at the real FSDP reduction boundary."""
        events.append("consume")
        reduced.append(
            tuple(
                (
                    p.unsharded_accumulated_grad if p.unsharded_accumulated_grad is not None else p.unsharded_param.grad
                ).clone()
                for p in params
            )
        )

    state.issue_reduce_scatter_for_current_module = consume
    scheduler = object.__new__(HSDPSchedulerV2)
    scheduler.hsdp_state, scheduler.cell = state, None
    scheduler._pre_reduce_hook = None
    scheduler.device = torch.device("cpu")
    scheduler.scheduler_ctx = HSDPSchedulerContext()
    state.scheduler_ctx = scheduler.scheduler_ctx
    scheduler._fsdp_group_post_pending = None
    scheduler.scheduler_state = None
    owner = types.SimpleNamespace(hsdp_scheduler=scheduler)
    # Views precede the FSDP input edge: parameter AccumulateGrad would arrive late.
    views = tuple(p.transpose(1, 2) for p in weights)
    executor = types.SimpleNamespace(owner=owner, read_weights=lambda: views, gradient_accumulation_fusion=fused)
    extension = make_module_hook_owner(executor, types.SimpleNamespace())

    def deliver(current_state: HSDPStateV2) -> None:
        """Complete extension delivery before the FSDP state consumes it."""
        events.append("pre_reduce")
        extension.fsdp_pre_reduce(current_state)

    scheduler.register_pre_reduce_hook(deliver)

    class Expert(torch.autograd.Function):
        """Keep weight graph dependencies but let the extension own all weight gradients."""

        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, gate: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
            """Keep real weight graph edges and retain the input for explicit dW."""
            ctx.save_for_backward(x)
            return x * gate * down

        @staticmethod
        def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None, None]:
            """Publish weight contributions before returning only the input gradient."""
            (x,) = ctx.saved_tensors
            home = (gradient * x * 3, gradient * x * 2)
            if fused:
                for target, value in zip(extension.accumulation_buffers(state), home):
                    target.add_(value)
                extension.publish_expert_gradients(None)
            else:
                extension.publish_expert_gradients(home)
            events.append("publish")
            return gradient * 6, None, None

    def body(x: torch.Tensor) -> torch.Tensor:
        """Create the input boundary after the deliberately prebuilt weight views."""
        (wrapped,) = PostBackwardFunction.apply(scheduler, x)
        return Expert.apply(wrapped, *views)

    return weights, params, state, scheduler, extension, reduced, events, body


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestPreReduceDelivery(unittest.TestCase):
    """Input readiness is safe because custom backward has already published all dW."""

    def setUp(self) -> None:
        """Keep checkpoint's default device local to this CPU regression."""
        self.previous_device = DefaultDeviceType.get_device_type()
        DefaultDeviceType.set_device_type("cpu")

    def tearDown(self) -> None:
        """Restore the device default for unrelated unit tests."""
        DefaultDeviceType.set_device_type(self.previous_device)

    def test_prebuilt_views_with_and_without_recompute(self):
        """The input edge may run first; no late parameter gradient is needed."""
        for recompute in (False, True):
            for fused in (False, True):
                with self.subTest(recompute=recompute, fused=fused):
                    weights, _, state, scheduler, extension, reduced, events, body = make_delivery(fused)
                    state.reduce_grads = True
                    x = torch.full((1, 1, 1), 4.0, requires_grad=True)
                    y = checkpoint(body, x, use_reentrant=False, early_stop=False) if recompute else body(x)
                    y.sum().backward()
                    self.assertEqual(events, ["publish", "pre_reduce", "consume"])
                    self.assertEqual(len(reduced), 1)
                    self.assertEqual([v.item() for v in reduced[0]], [12.0, 8.0])
                    self.assertEqual(x.grad.item(), 6.0)
                    self.assertFalse(extension._moonep_gradient_pending)
                    self.assertFalse(any(p._post_accumulate_grad_hooks for p in weights))
                    scheduler._backward_hook()
                    self.assertEqual(len(reduced), 1)

    def test_three_no_sync_then_one_reduce(self):
        """Four invocations keep every prior g contribution and reduce only once."""
        for recompute in (False, True):
            for fused in (False, True):
                with self.subTest(recompute=recompute, fused=fused):
                    _, params, state, scheduler, extension, reduced, _, body = make_delivery(fused)
                    for step in range(4):
                        state.reduce_grads = step == 3
                        scheduler.scheduler_state = None
                        x = torch.full((1, 1, 1), float(step + 4), requires_grad=True)
                        y = checkpoint(body, x, use_reentrant=False, early_stop=False) if recompute else body(x)
                        y.sum().backward()
                        self.assertFalse(extension._moonep_gradient_pending)
                        if step < 3:
                            self.assertFalse(reduced)
                            self.assertTrue(all(p.unsharded_param.grad is None for p in params))
                            self.assertTrue(all(p.unsharded_accumulated_grad.dtype == torch.float32 for p in params))
                    self.assertEqual(len(reduced), 1)
                    self.assertEqual([v.item() for v in reduced[0]], [66.0, 44.0])

    def test_root_fallback_without_input_gradient(self):
        """A trainable expert with a constant input publishes until the root fallback."""
        _, _, state, scheduler, extension, reduced, events, body = make_delivery()
        state.reduce_grads = True
        body(torch.full((1, 1, 1), 4.0)).sum().backward()
        self.assertEqual(events, ["publish"])
        self.assertEqual(len(extension._moonep_gradient_pending), 1)
        scheduler._backward_hook()
        self.assertEqual(events, ["publish", "pre_reduce", "consume"])
        self.assertEqual([v.item() for v in reduced[0]], [12.0, 8.0])

    def test_user_post_accumulate_hook_is_rejected(self):
        """The delivery boundary rejects hooks that returning None would bypass."""
        for after_publish in (False, True):
            weights, _, state, _, extension, _, _, _ = make_delivery()
            if after_publish:
                extension.publish_expert_gradients(tuple(torch.zeros_like(p) for p in weights))
            handle = weights[0].register_post_accumulate_grad_hook(lambda p: p.grad.mul_(2))
            with self.assertRaisesRegex(ValueError, "post-accumulate"):
                if after_publish:
                    extension.fsdp_pre_reduce(state)
                else:
                    extension.publish_expert_gradients(tuple(torch.zeros_like(p) for p in weights))
            handle.remove()

    def test_user_gradient_hook_is_rejected(self):
        """Tensor hooks must not silently disappear when weights return None."""
        weights, _, _, _, extension, _, _, _ = make_delivery()
        handle = weights[0].register_hook(lambda gradient: gradient * 2)
        with self.assertRaisesRegex(ValueError, "user gradient hooks"):
            extension.publish_expert_gradients(tuple(torch.zeros_like(p) for p in weights))
        self.assertFalse(extension._moonep_gradient_pending)
        handle.remove()

    def test_bf16_transposed_delivery_adds_existing_gradient(self):
        """Physical layouts and ordinary BF16 rounding match parameter accumulation."""
        _, params, state, _, extension, _, _, _ = make_delivery()
        weights = [torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16)) for shape in ((2, 4, 3), (2, 3, 2))]
        for parameter, weight in zip(params, weights):
            parameter._unsharded_param = weight
            weight.grad = torch.full_like(weight, 0.00390625)
        extension.execution_binding.read_weights = lambda: tuple(weight.transpose(1, 2) for weight in weights)
        home = tuple(torch.full_like(weight.transpose(1, 2), 1.0078125) for weight in weights)
        expected = tuple(weight.grad.clone().add_(value.transpose(1, 2)) for weight, value in zip(weights, home))
        extension.publish_expert_gradients(home)
        extension.fsdp_pre_reduce(state)
        for weight, reference in zip(weights, expected):
            torch.testing.assert_close(weight.grad, reference, rtol=0, atol=0)
            self.assertEqual(weight.grad.dtype, torch.bfloat16)
        self.assertFalse(extension._moonep_gradient_pending)

    def test_ordinary_delivery_skips_frozen_parameter(self):
        """A frozen weight never acquires a gradient from the delivery extension."""
        weights, _, state, _, extension, _, _, _ = make_delivery()
        weights[0].requires_grad_(False)
        extension.publish_expert_gradients(tuple(torch.ones_like(weight) for weight in weights))
        extension.fsdp_pre_reduce(state)
        self.assertIsNone(weights[0].grad)
        torch.testing.assert_close(weights[1].grad, torch.ones_like(weights[1]))

    def test_duplicate_publish_and_missing_accumulator_fail(self):
        """An undelivered contribution cannot be overwritten or mistaken for valid g."""
        weights, _, state, _, extension, _, _, _ = make_delivery(True)
        extension.publish_expert_gradients(None)
        with self.assertRaisesRegex(RuntimeError, "previous gradient delivery"):
            extension.publish_expert_gradients(tuple(torch.zeros_like(weight) for weight in weights))
        with self.assertRaisesRegex(RuntimeError, "actual accumulated gradient storage"):
            extension.fsdp_pre_reduce(state)
        self.assertEqual(len(extension._moonep_gradient_pending), 1)

    def test_zero_delivery_preserves_accumulated_microsteps(self):
        """Empty routing contributes zero without resetting previously accumulated g."""
        weights, params, state, scheduler, extension, _, _, body = make_delivery()
        state.reduce_grads = False
        body(torch.full((1, 1, 1), 4.0, requires_grad=True)).sum().backward()
        previous = tuple(parameter.unsharded_accumulated_grad.clone() for parameter in params)
        scheduler.scheduler_state = None
        extension.publish_expert_gradients(tuple(torch.zeros_like(weight) for weight in weights))
        scheduler._backward_hook()
        for parameter, reference in zip(params, previous):
            torch.testing.assert_close(parameter.unsharded_accumulated_grad, reference, rtol=0, atol=0)
        self.assertFalse(extension._moonep_gradient_pending)

    def test_generic_hook_does_not_install_parameter_hooks(self):
        """A generic FSDP extension neither enables MoonEP nor retains its scheduler in autograd."""
        parameter = torch.nn.Parameter(torch.ones(1))
        scheduler = object.__new__(HSDPSchedulerV2)
        scheduler.scheduler_ctx = HSDPSchedulerContext()
        scheduler._pre_reduce_hook = None
        scheduler.register_pre_reduce_hook(lambda _: None)
        self.assertIsNone(parameter._post_accumulate_grad_hooks)
        self.assertFalse(hasattr(scheduler, "_param_grad_gate"))
        reference = weakref.ref(scheduler)
        del scheduler
        gc.collect()
        self.assertIsNone(reference())
