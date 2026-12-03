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
"""CPU regressions for the MoonEP training path and its FSDP hooks."""
from __future__ import annotations

import inspect
import types
import unittest
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import astuple
from types import MethodType, SimpleNamespace
from typing import Any
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef
from torch.nn import functional
from torch.utils.checkpoint import DefaultDeviceType

import hyper_parallel.distributed.expert_parallel.moonep.runtime as service_module
import hyper_parallel.distributed.expert_parallel.moonep.dedup.dedup_transport as dedup_module
from hyper_multicore.routed_experts import PhaseArena
from hyper_parallel.components.modules.moe.grouped_experts.ep.moonep_grouped_experts import MoonEPGroupedExperts
from hyper_parallel.core.activation_memory.api import checkpoint
from hyper_parallel.core.fully_shard.hook_function import PostBackwardFunction
from hyper_parallel.core.fully_shard.hsdp_param import HSDPParamV2, ReduceScatterCommCtx
from hyper_parallel.core.fully_shard.hsdp_scheduler import HSDPSchedulerContext, HSDPSchedulerV2
from hyper_parallel.core.fully_shard.hsdp_state import HSDPStateV2
from hyper_parallel.core.fully_shard.hsdp_utils import ParamModuleInfo
from hyper_parallel.distributed.expert_parallel.moonep import external_execution as functions
from hyper_parallel.distributed.expert_parallel.moonep import expert_parameters
from hyper_parallel.distributed.expert_parallel.moonep.dedup.dedup_collective import (
    DedupCollectiveExecution, DedupExpertFunction,
)
from hyper_parallel.distributed.expert_parallel.moonep.dedup.dedup_plan import RouteFrameBuffers
from hyper_parallel.distributed.expert_parallel.moonep.moonep_collective import (
    MoonEPCollectiveExecution, DenseExpertFunction,
)
from hyper_multicore.modules.routed_experts.replica_domain import TransferDomain
from hyper_multicore.modules.routed_experts.replica_transfer import compile_replica_transfer
from hyper_multicore.modules.routed_experts.execution_stages import MegakernelStageOperations
from hyper_multicore.routed_experts import create_expert_backend
from hyper_parallel.distributed.expert_parallel.moonep.external_execution import compile_routed_rank_route
from hyper_parallel.distributed.expert_parallel.moonep.runtime import MoonEPExecutionService
from hyper_parallel.distributed.expert_parallel.moonep.lifecycle import ExecutionKey, MoonEPExecutionLifecycle
from hyper_parallel.distributed.expert_parallel.moonep.fsdp import (
    _GradientDelivery,
    publish_parameter_gradient_delivery,
)
from tests.common.mark_utils import arg_mark


def make_module_hook_owner(binding: Any, runtime: Any) -> MoonEPGroupedExperts:
    """Exercise the module's actual methods without constructing device resources."""
    owner = MoonEPGroupedExperts.__new__(MoonEPGroupedExperts)
    nn.Module.__init__(owner)
    owner.execution_binding = binding
    owner.execution_backend = "collective_managed"
    owner.fsdp_lifecycle_hooks_enabled = True
    owner._runtime_closed = False
    owner._moonep_gradient_pending = []
    owner._moonep_parameter_layout = None
    owner.ep_context = SimpleNamespace(execution_service=runtime)
    source = getattr(binding, "owner", None)
    owner.hsdp_scheduler = getattr(source, "hsdp_scheduler", None)
    owner._fsdp_forward_signature = inspect.signature(getattr(source, "forward", owner.forward))
    if not hasattr(runtime, "capture_fsdp_forward_inputs"):
        runtime.capture_fsdp_forward_inputs = MethodType(MoonEPExecutionService.capture_fsdp_forward_inputs, runtime)
    return owner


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
    scheduler.hsdp_state = state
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
    scheduler.cell = extension
    scheduler.modules = (extension,)
    for name, param, weight in zip(("gate_up_proj", "down_proj"), params, weights):
        setattr(extension, name, weight)
        param._module_info = ParamModuleInfo(extension, name)
    scheduler._discover_module_hooks()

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

    def test_deferred_root_consumes_delivery_without_input_hook(self):
        """A weights-only backward must merge remote dW before delayed native reduction."""
        _, params, state, scheduler, extension, reduced, events, _ = make_delivery()
        state.reduce_grads = True
        scheduler.scheduler_ctx.defer_grad_finalize = True
        for parameter in params:
            parameter.reduce_scatter_comm_ctx = ReduceScatterCommCtx()

        def merge(remote):
            events.append("merge")
            return tuple(tensor + 1 for tensor in remote)

        home = tuple(torch.full_like(parameter.unsharded_param, 2) for parameter in params)
        extension.publish_expert_gradients(home, home, complete_remote=merge)
        extension.ep_context.execution_service.statistics = {"gradient_waits": 0}
        scheduler._launch_remaining_backward_reductions()
        self.assertEqual(events, ["merge", "consume"])
        self.assertEqual(tuple(tensor.item() for tensor in reduced[0]), (3, 3))
        self.assertFalse(extension.has_pending_expert_gradients())

    def test_transposed_bf16_delivery_respects_freezing(self):
        """Merge home gradients into existing BF16 storage and skip frozen parameters."""
        for freeze_gate in (False, True):
            with self.subTest(freeze_gate=freeze_gate):
                _, params, state, _, extension, _, _, _ = make_delivery()
                weights = [
                    torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16))
                    for shape in ((2, 4, 3), (2, 3, 2))
                ]
                weights[0].requires_grad_(not freeze_gate)
                for parameter, weight in zip(params, weights):
                    parameter._unsharded_param = weight
                    if weight.requires_grad:
                        weight.grad = torch.full_like(weight, 0.00390625)
                extension.execution_binding.read_weights = lambda: tuple(weight.mT for weight in weights)
                home = tuple(torch.full_like(weight.mT, 1.0078125) for weight in weights)
                expected = tuple(
                    None if weight.grad is None else weight.grad.clone().add_(value.mT)
                    for weight, value in zip(weights, home)
                )

                extension.publish_expert_gradients(home)
                extension.fsdp_pre_reduce(state)

                for weight, reference in zip(weights, expected):
                    if reference is None:
                        self.assertIsNone(weight.grad)
                    else:
                        torch.testing.assert_close(weight.grad, reference, rtol=0, atol=0)
                self.assertFalse(extension._moonep_gradient_pending)


class _RecordedLifecycle(MoonEPExecutionLifecycle):
    """Record materializations without a transport or device event implementation."""

    def __init__(self, count: int) -> None:
        """Create isolated CPU expert owners.

        Args:
            count: Number of expert calls retained in forward order.
        """
        weight = torch.ones(1)
        executors = [
            SimpleNamespace(read_weights=lambda: (weight, weight), owner=SimpleNamespace(forward=lambda *args: None))
            for _ in range(count)
        ]
        super().__init__(executors)
        self.fsdp_layers.update(range(count))
        self.keys = [self.create_execution_key(executor) for executor in executors]
        self.executions.update({key: (executor, None) for key, executor in zip(self.keys, executors)})
        self.submissions = []

    def prepare_expert_weights(self, key: ExecutionKey, *, ready_events: tuple = ()) -> Any:
        """Record a producer submission and its device dependencies.

        Args:
            key: Invocation being materialized.
            ready_events: Producer fences attached to the submission.

        Returns:
            An opaque lease consumed by the same execution.
        """
        self.submissions.append((key, ready_events))
        self.weight_leases[key] = object()
        return self.weight_leases[key]

    def prepare_forward_execution(self, executor, key, hidden, ids, scores, *, expert_weights=None):
        """Observe standalone preparation without allocating device resources."""
        executor.prepare_forward(key, hidden, ids, scores, expert_weights=expert_weights)

    def retire_backward(self, key: ExecutionKey) -> None:
        """Model release and completion before an expert exit.

        Args:
            key: Current reverse-order invocation.
        """
        self.weight_leases.pop(key, None)
        self.complete_expert_execution(key)
        self.prepare_next_weights_after_backward(key, torch.device("cpu"))


class TestRestoredWeightOrder(unittest.TestCase):
    """Exercise early, late, absent and deep prefetch notifications."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_prefetch_joins_home_and_previous_expert_fences(self) -> None:
        """Join both dependencies whether restoration or the previous backward finishes first."""
        for early in (True, False):
            with self.subTest(early=early):
                runtime = _RecordedLifecycle(2)
                future, current = runtime.keys
                owner = nn.Module()
                owner.unshard = lambda: runtime.prepare_restored_weights(future)
                with patch.object(runtime, "_record_weight_dependency", side_effect=("ep_exit", "home")) as record:
                    if early:
                        runtime.record_fsdp_prefetch(future, owner, torch.device("cpu"))
                        runtime.record_fsdp_prefetch(future, owner, torch.device("cpu"))
                        record.assert_not_called()
                    runtime.retire_backward(current)
                    if not early:
                        self.assertEqual(runtime.submissions, [])
                    runtime.prepare_restored_weights(future)
                self.assertEqual(runtime.submissions, [(future, ("home", "ep_exit"))])
                self.assertEqual(runtime.fsdp_prefetch_candidates, {})


class TestOrderedCheckpoint(unittest.TestCase):
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_replay_uses_current_home_fence_and_preserves_reverse_completion(self):
        """Feature: Replay and true backward ordering.
        Description: Release an intermediate replay lease, then complete the true backwards.
        Expectation: Replay uses its current home fence and true backward retires keys in reverse order.
        """
        runtime = _RecordedLifecycle(2)
        first, last = runtime.keys
        with patch.object(
            runtime,
            '_record_weight_dependency',
            side_effect=['current_R_home', 'last_home', 'B_exit', 'current_B_home'],
        ):
            runtime.prepare_restored_weights(first)
            with patch(
                'hyper_parallel.distributed.expert_parallel.moonep.lifecycle.is_replay_demand',
                side_effect=lambda key: key == first,
            ):
                runtime.prepare_restored_weights(first)
            self.assertEqual(runtime.submissions, [(first, ('current_R_home',))])
            # Borrow Service's actual dedicated release guard; only the physical leaf is mocked.
            runtime.release_expert_weight_lease = lambda key: runtime.weight_leases.pop(key)
            MoonEPExecutionService.release_replay_lease(runtime, first)
            runtime.prepare_restored_weights(last)
            runtime.retire_backward(last)
            runtime.prepare_restored_weights(first)
            runtime.retire_backward(first)
        self.assertEqual(
            runtime.submissions,
            [(first, ('current_R_home',)), (last, ('last_home',)), (first, ('current_B_home', 'B_exit'))],
        )
        self.assertFalse(runtime.replay_released)
        self.assertFalse(runtime.trace)


class TestLocalTokenDedup(unittest.TestCase):
    """The bounded count table must preserve sorted unique and inverse semantics."""

    def test_full_dedup_keeps_stable_peers_members_and_score_coordinates(self):
        """A split expert and two sources with the same token numbers need independent groups."""
        import numpy as np
        from hyper_parallel.distributed.expert_parallel.moonep.dedup import dedup_plan as full

        choices = [np.array([1, 0, 1, 0, 0, 2]), np.array([0, 2, 1, 2])]
        expected_counts = torch.tensor([[3, 2, 1, 0], [1, 1, 2, 0]], dtype=torch.int64)
        allocation = torch.tensor([[2, 2], [2, 1], [1, 2], [0, 0]], dtype=torch.int64)
        placement = SimpleNamespace(counts=expected_counts, allocation=allocation)
        with patch.object(full, "plan_host_placement", return_value=placement) as allocate:
            plan0 = full.build_full_dedup(choices, 4, 2, 0, 2)
            plan1 = full.build_full_dedup(choices, 4, 2, 1, 2)
            torch.testing.assert_close(allocate.call_args.args[0], expected_counts)
        self.assertEqual(plan0.source.selection_counts, (5, 1))
        self.assertEqual(plan0.source.group_counts, (3, 1))
        self.assertEqual(plan1.target.selection_counts, (1, 4))
        self.assertEqual(plan1.target.group_counts, (1, 2))
        self.assertEqual(plan0.source.members.tolist(), [[1, 0], [3, 2], [5, -1], [4, -1]])
        self.assertEqual(plan1.target.tokens.tolist(), [2, 0, 1])
        for plan, ids in zip((plan0, plan1), choices):
            self.assertEqual(sorted(plan.source.choices.tolist()), list(range(ids.size)))
            converted = plan.collective(torch.empty((ids.size // 2, 4)), torch.empty((ids.size // 2, 2)), None)
            self.assertEqual(converted.forward_send, plan.source.group_counts)
            self.assertEqual(converted.backward_send, plan.source.selection_counts)
            self.assertEqual(converted.backward_recv, plan.target.selection_counts)
            self.assertEqual(converted.backward_tokens.tolist(), (plan.source.choices // 2).tolist())
            self.assertEqual(sum(converted.backward_source_split_rows) - sum(converted.source_split_rows),
                             sum(plan.source.selection_counts) - sum(plan.source.group_counts))
            self.assertEqual(sum(converted.backward_target_split_rows) - sum(converted.target_split_rows),
                             sum(plan.target.selection_counts) - sum(plan.target.group_counts))

        executor = SimpleNamespace(top_k=2, ranks=1, group=None, rank=0, experts=4,
                                   replica_capacity=0, max_route_tokens_per_rank=3)
        identity = SimpleNamespace(layer=1, invocation=2**32 + 7, version=17)
        empty = full.admit_full_dedup(executor, identity, torch.empty(0, 4),
                                      torch.empty((0, 2), dtype=torch.long), torch.empty(0, 2))
        self.assertEqual(empty.source.group_counts, (0,))
        with self.assertRaisesRegex(ValueError, "route admission rejected"):
            full.admit_full_dedup(executor, identity, torch.empty(1, 4),
                                   torch.tensor([[0, 2**32 + 1]]), torch.empty(1, 2))

    def test_tensor_geometry_matches_host_choice_and_group_layout(self):
        """Compare all maps from the gathered frame against the retained host oracle."""
        import numpy as np
        from hyper_parallel.distributed.expert_parallel.moonep.dedup import dedup_plan as full
        from hyper_parallel.distributed.expert_parallel.moonep.dedup.dedup_device_geometry import (
            compile_device_geometry,
        )

        generator = torch.Generator().manual_seed(967)
        for sizes in ((0, 0, 0, 0), (2, 7, 0, 4), (8, 5, 8, 7)):
            ranks, experts, top_k, capacity = 4, 8, 4, 8
            buffers = full.RouteFrameBuffers.allocate(capacity, top_k, ranks, torch.device("cpu"))
            policy = (full._MAGIC, 2, 0, 0, 0, 0, 0, 0, top_k, experts, capacity, 128, 0, 0, 0, 0)
            frames = buffers.gathered.zero_()
            route_ids = [torch.randint(experts, (count * top_k,), generator=generator) for count in sizes]
            for row, count, ids in zip(frames, sizes, route_ids):
                row[:len(policy)] = torch.tensor(policy)
                row[7] = count
                row[len(policy):len(policy) + ids.numel()] = ids
            for rank in range(ranks):
                executor = SimpleNamespace(ranks=ranks, experts=experts, top_k=top_k, rank=rank, replica_capacity=8)
                actual = compile_device_geometry(frames, policy, executor, buffers, full.PeerGroups, full.FullDedupPlan)
                oracle = full.build_full_dedup([row.numpy() for row in route_ids], experts, top_k, rank, 8)
                torch.testing.assert_close(actual.placement.allocation, oracle.placement.allocation)
                for name in ("source", "target"):
                    left, right = getattr(actual, name), getattr(oracle, name)
                    for field in ("selection_counts", "group_counts", "singleton_counts"):
                        self.assertEqual(getattr(left, field), getattr(right, field))
                    for field in ("choices", "rows", "tokens", "lookup", "members"):
                        np.testing.assert_array_equal(getattr(left, field).numpy(), getattr(right, field))
                np.testing.assert_array_equal(actual.target.member_slots.numpy(), oracle.target.member_slots)
                for name in ("home_rows", "expert_lengths", "token_groups", "entry_order"):
                    np.testing.assert_array_equal(getattr(actual, name).numpy(), getattr(oracle, name))

    def test_frame_allocation_failure_uses_the_fixed_startup_admission(self):
        """Local startup allocation errors still participate in group admission."""
        from hyper_parallel.distributed.expert_parallel.moonep import runtime as runtime

        executor = SimpleNamespace(token_dedup=True, max_route_tokens_per_rank=3, top_k=2, experts=4,
                                   replica_capacity=2, ranks=2, group=object())
        service = SimpleNamespace(executors=(executor,), backend=None, _route_buffers={},
                                  policy=SimpleNamespace(poisoned=False))
        records = []

        def gather(record, ranks, group, **_kwargs):
            records.append(record)
            self.assertEqual((ranks, group), (2, executor.group))
            return record.repeat(ranks, 1), None

        with patch.object(RouteFrameBuffers, "allocate", side_effect=MemoryError("frame allocation")), \
                patch.object(runtime, "gather_route_counts", side_effect=gather):
            with self.assertRaisesRegex(RuntimeError, "frame allocation"):
                runtime.MoonEPExecutionService._admit_routing_configuration(service, executor, torch.device("cpu"))
        self.assertTrue(service.policy.poisoned)
        self.assertFalse(service._route_buffers)
        self.assertEqual((len(records), records[0][-1].item()), (1, 1))

    def test_four_direction_gradients_match_fp64_expert_oracle(self) -> None:
        """Expert-major receive maps retain independent dProb and dW, including zero scores."""
        generator = torch.Generator().manual_seed(118)
        expert_ids = torch.tensor([[2, 0, 1], [1, 2, 0], [0, 1, 2]])
        order = expert_ids.flatten().argsort(stable=True)
        originals = (
            torch.randn(3, 4, generator=generator) * 0.2,
            torch.tensor([[0.0, 0.13, 0.87], [1.0e-7, 0.31, 0.6899999], [0.2, 0.3, 0.5]]),
            torch.randn(3, 4, 5, generator=generator) * 0.2,
            torch.randn(3, 5, 4, generator=generator) * 0.2,
        )
        from hyper_parallel.distributed.expert_parallel.moonep.dedup.dedup_plan import build_full_dedup

        full = build_full_dedup([expert_ids.flatten().numpy()], 3, 3, 0, 0)
        packing = full.collective(originals[0], originals[1], None)
        routed_experts = expert_ids.flatten().index_select(0, order)
        reference = tuple(value.double().requires_grad_() for value in originals)
        dy = torch.randn(3, 4, generator=generator)
        ref_hidden, ref_scores, ref_first, ref_second = reference
        ref_intermediate = torch.einsum("th,tkhi->tki", ref_hidden, ref_first[expert_ids]).tanh()
        ref_values = torch.einsum("tki,tkih->tkh", ref_intermediate, ref_second[expert_ids])
        expected = (ref_values * ref_scores[:, :, None]).sum(1)
        expected_gradients = torch.autograd.grad(expected, reference, dy.double())
        actual = tuple(value.clone().requires_grad_() for value in originals)
        hidden, scores, first, second = actual
        with patch.object(dedup_module, "ep_all_to_all", side_effect=lambda value, *_args: value.clone()):
            received, received_scores = packing.dispatch_with_scores(hidden, scores)
            intermediate = torch.bmm(received[:, None], first[routed_experts]).tanh()
            values = torch.bmm(intermediate, second[routed_experts]).squeeze(1)
            result = packing.return_vectors(values * received_scores[:, None], 3)
            gradients = torch.autograd.grad(result, actual, dy)
        torch.testing.assert_close(result.double(), expected, atol=1.0e-5, rtol=1.0e-5)
        for observed, oracle in zip(gradients, expected_gradients):
            torch.testing.assert_close(observed.double(), oracle, atol=1.0e-5, rtol=1.0e-5)
        self.assertNotEqual(gradients[1][0, 0].item(), 0.0)


class _Context:
    """Expose saved-tensor access so checkpoint failures occur at the actual unpack."""

    def __init__(self, events, service, key, tensor):
        self.events, self.runtime, self.key = events, service, key
        self.shapes = tensor.shape, tensor.shape
        self.input_shape = self.score_shape = tensor.shape
        self.score_dtype = tensor.dtype
        self.backend_saved_meta = object()
        self._saved = (tensor,) * 5
        self.unpack_error = self.save_error = None

    def save_for_backward(self, *tensors):
        self.events.append('save')
        if self.save_error is not None:
            raise self.save_error
        self._saved = tensors

    @property
    def saved_tensors(self):
        self.events.append('load')
        if self.unpack_error is not None:
            raise self.unpack_error
        return self._saved


def _phase_fixture(megakernel):
    events = []

    def action(name, result=None):
        def call(*_args, **_kwargs):
            events.append(name)
            return result

        return Mock(side_effect=call)

    tensor = torch.ones(2, 3)
    key = ExecutionKey(0, 1, 0)
    plan = SimpleNamespace(grouped=None, order=tensor)
    extension = SimpleNamespace(publish_expert_gradients=action('publish'), mapped_gradient_allocator=lambda: None)
    binding = SimpleNamespace(gradient_owner=extension, backward_ratio=0.0)
    prepared = SimpleNamespace(fused=False, gradient=SimpleNamespace(accumulated=False, outputs=(tensor, tensor)), group_metadata=None)
    saved = SimpleNamespace(x=tensor, preact=tensor, intermediate=tensor, boundaries=tensor)
    operations = SimpleNamespace(
        prepare_forward_operands=action('prepare_F', prepared),
        dispatch_forward_tokens=action('dispatch_X', object()),
        compute_forward_experts=action('compute_F', (tensor, saved)),
        return_forward_outputs_to_source=action('return_Y', tensor),
        combine_forward_outputs=action('combine_Y', (tensor, saved, tensor) if megakernel else tensor),
        prepare_backward_operands=action('prepare_B', prepared),
        dispatch_output_gradients=action('dispatch_dY', object()),
        submit_input_gradient_return=action('submit_dX', object()),
        submit_replica_weight_gradients=action('submit_G'),
        resolve_home_weight_gradient_delivery=action('resolve_G', (tensor, tensor)),
        combine_input_and_score_gradients=action('combine_dX', (tensor, tensor)),
        resources=SimpleNamespace(
            gradient_domain=SimpleNamespace(complete_gradients=action('merge_G', (tensor, tensor)), stream=object())
        ),
    )
    service = SimpleNamespace(
        policy=SimpleNamespace(begin_backward_execution=action('begin_backward'), poisoned=False),
        executions={key: (binding, plan)},
        stages=[operations],
        acquire_expert_weight_views=action('acquire', ('W1', 'W2')),
        release_expert_weight_lease=action('release'),
        complete_expert_execution=action('complete'),
        prepare_next_weights_after_backward=action('prefetch'),
        prepare_backward_weight_access=action('restore'),
    )

    def compute(plan, *_args):
        events.append('compute_B')
        dx_return = operations.submit_input_gradient_return(plan, object())
        if megakernel:
            operations.submit_replica_weight_gradients(object())
            return tensor, dx_return
        return dx_return, publish_parameter_gradient_delivery(binding, (tensor, tensor), 'remote')

    operations.compute_expert_gradients = Mock(side_effect=compute)
    operations.run_backward = MethodType(MoonEPCollectiveExecution.run_backward, operations)

    def backend_backward(_layer, routed_plan, _saved, _metadata, _shapes, dy, weights, _targets, _deferred):
        phase = operations.prepare_backward_operands(routed_plan, dy, weights)
        incoming = operations.dispatch_output_gradients(routed_plan, phase)
        ds, returned = operations.compute_expert_gradients(routed_plan, phase, incoming, weights)
        dx, ds = operations.combine_input_and_score_gradients(routed_plan, phase, ds, returned)
        domain = operations.resources.gradient_domain
        return dx, ds, phase.gradient.outputs, phase.gradient, domain.complete_gradients, domain.stream

    service.backend = SimpleNamespace(backward=backend_backward)
    ctx = _Context(events, service, key, tensor)
    function = functions.BackendExpertFunction if megakernel else DenseExpertFunction
    return events, service, operations, tensor, extension, ctx, function


class TestExpertAutogradFunctions(unittest.TestCase):
    """Concrete Functions preserve each backend's different ownership points."""

    def test_external_backend_real_autograd_context(self):
        """Store provider replay state on the real PyTorch autograd context."""
        key = ExecutionKey(0, 1, 0)
        hidden, scores, gate, down = (torch.ones(2, requires_grad=True) for _ in range(4))
        binding = SimpleNamespace(gradient_owner=None)
        backend = SimpleNamespace(
            forward=lambda _layer, _plan, x, s, *_: (x + s, (x, s), "saved"),
            backward=lambda _layer, _plan, saved, meta, _shapes, dy, *_: (
                dy, dy, tuple(value.new_ones(value.shape) for value in saved) if meta == "saved" else None,
                None, None, None,
            ),
        )
        runtime = SimpleNamespace(
            backend=backend, executions={key: (binding, None)}, policy=Mock(),
            acquire_expert_weight_views=Mock(return_value=None), release_expert_weight_lease=Mock(),
            prepare_backward_weight_access=Mock(), complete_expert_execution=Mock(),
            prepare_next_weights_after_backward=Mock(),
        )
        functions.BackendExpertFunction.apply(hidden, scores, gate, down, key, runtime).sum().backward()
        for value in (hidden, scores, gate, down):
            torch.testing.assert_close(value.grad, torch.ones_like(value))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_backward_release_delivery_and_prefetch_order(self):
        """Feature: Direct expert backward lifecycle.
        Description: Observe gradient publication, physical release, retirement and next prefetch.
        Expectation: Each backend preserves its required order and six-entry autograd return ABI.
        """
        for mega in (False, True):
            events, service, _, tensor, extension, ctx, function = _phase_fixture(mega)
            result = function.backward(ctx, tensor)
            expected = [
                'begin_backward',
                'load',
                'restore',
                'acquire',
            ]
            if mega:
                expected.append('prepare_B')
            expected += ['dispatch_dY', 'compute_B', 'submit_dX']
            expected += (
                ['submit_G', 'combine_dX', 'release', 'complete', 'publish', 'prefetch']
                if mega
                else ['publish', 'release', 'combine_dX', 'complete', 'prefetch']
            )
            self.assertEqual(events, expected)
            self.assertEqual(len(result), 6)
            self.assertEqual(result[2:4] if mega else result[1:3], (None, None))
            extension.publish_expert_gradients.assert_called_once()
            service.release_expert_weight_lease.assert_called_once_with(ctx.key)
            service.complete_expert_execution.assert_called_once_with(ctx.key)
            if mega:
                self.assertIsNone(ctx.backend_saved_meta)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_megakernel_checkpoint_unpack_failure_poisons_without_completion(self):
        """Feature: Megakernel checkpoint failures.
        Description: Fail while backward unpacks checkpoint activations.
        Expectation: The runtime is poisoned without releasing or falsely completing the execution.
        """
        _, service, _, tensor, _, ctx, function = _phase_fixture(True)
        service.fsdp_prefetch_candidates = {ctx.key: object()}
        ctx.unpack_error = ValueError('checkpoint replay')
        with self.assertRaisesRegex(ValueError, 'checkpoint replay'):
            function.backward(ctx, tensor)
        self.assertTrue(service.policy.poisoned)
        self.assertEqual(service.fsdp_prefetch_candidates, {})
        service.complete_expert_execution.assert_not_called()
        service.release_expert_weight_lease.assert_not_called()


class TestSavedActivationLifetime(unittest.TestCase):
    """Checkpoint unpacked tensors must transfer to their explicit stage owner."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_inlined_backward_does_not_keep_released_activation_aliases(self):
        """Feature: Saved activation ownership.
        Description: Unpack fresh tensors like checkpoint hooks, then retire stage-owned intermediates.
        Expectation: Preactivation and dedup source caches expire at their original final-reader boundary.
        """
        for dedup in (False, True):
            with self.subTest(dedup=dedup):
                events, service, operations, tensor, _, _, _ = _phase_fixture(False)

                class UnpackedContext(_Context):
                    @property
                    def saved_tensors(self):
                        values = tuple(torch.ones_like(tensor) for _ in range(6 if dedup else 5))
                        self.storage_refs = tuple(StorageWeakRef(value.untyped_storage()) for value in values)
                        return values

                    def maybe_clear_saved_tensors(self):
                        pass

                ctx = UnpackedContext(events, service, next(iter(service.executions)), tensor)
                ctx.transport_dtype, ctx.weighted = tensor.dtype, False

                def compute(plan, decoded, _incoming, _weights):
                    # These assignments are the actual stage's ownership-release contract.
                    decoded.preact = None
                    self.assertTrue(ctx.storage_refs[1].expired(), 'Function kept a second preactivation alias')
                    if dedup:
                        decoded.values = decoded.probabilities = None
                        self.assertTrue(ctx.storage_refs[4].expired(), 'Function kept dedup output cache alive')
                        self.assertTrue(ctx.storage_refs[5].expired(), 'Function kept dedup probabilities alive')
                    dx_return = operations.submit_input_gradient_return(plan, object())
                    executor, _ = service.executions[ctx.key]
                    home = publish_parameter_gradient_delivery(executor, (tensor, tensor), 'remote')
                    return dx_return, home

                operations.compute_expert_gradients = compute
                if dedup:
                    operations.run_backward = MethodType(DedupCollectiveExecution.run_backward, operations)
                function = DedupExpertFunction if dedup else DenseExpertFunction
                result = function.backward(ctx, tensor)
                self.assertEqual(len(result), 6)


class TestGradientOverlap(unittest.TestCase):
    """Check the real stage math against an independent per-expert autograd graph."""

    def _run(self, fused: bool, dedup: bool, empty_replica: bool, with_fsdp: bool = True) -> None:
        generator = torch.Generator().manual_seed(4096)
        counts = (5, 0) if empty_replica else (2, 3)
        x = torch.randn(5, 3, generator=generator, requires_grad=True)
        gate = torch.randn(2, 3, 4, generator=generator, requires_grad=True)
        down = torch.randn(2, 2, 3, generator=generator, requires_grad=True)
        dy = torch.randn(5, 3, generator=generator)
        outputs, preacts, activations = [], [], []
        begin = 0
        for index, count in enumerate(counts):
            preact = x[begin : begin + count] @ gate[index]
            left, right = preact.chunk(2, dim=-1)
            intermediate = functional.silu(left) * right
            outputs.append(intermediate @ down[index])
            preacts.append(preact.detach())
            activations.append(intermediate.detach())
            begin += count
        (torch.cat(outputs) * dy).sum().backward()
        expected = (x.grad.clone(), gate.grad.clone(), down.grad.clone())
        targets = (torch.zeros(1, 4, 3), torch.zeros(1, 3, 2))
        extension = SimpleNamespace(
            uses_accumulated_grad=lambda _state: fused,
            accumulation_buffers=lambda _state: targets,
            _layouts=lambda _state: ((object(), True), (object(), True)),
        )
        scheduler = SimpleNamespace(hsdp_state=object()) if with_fsdp else None
        executor = SimpleNamespace(
            owner=SimpleNamespace(hsdp_scheduler=scheduler),
            gradient_owner=extension if with_fsdp else None,
            ranks=2,
            gradient_group=object(),
            limit=0.0,
            activation="swiglu",
        )
        resources = SimpleNamespace(gradient_stream=lambda *_: None)
        events, captured = [], {}
        plan = SimpleNamespace(
            home_count=1,
            group_counts=counts,
            boundaries=torch.tensor(counts).cumsum(0),
            any_migration=True,
            sort_order=torch.arange(5),
            send_ids=torch.empty(0, dtype=torch.int64),
            token_transport=SimpleNamespace(pack_backward=lambda dx, _ds: dx.clone()) if dedup else None,
        )
        decoded = SimpleNamespace(
            x=x.detach(),
            preact=torch.cat(preacts),
            intermediate=torch.cat(activations),
            boundaries=plan.boundaries,
        )
        incoming = SimpleNamespace(take=(lambda: (dy.clone(), torch.zeros(5))) if dedup else dy.clone)
        stages = (DedupCollectiveExecution if dedup else MoonEPCollectiveExecution)(executor, resources, defaultdict(int))
        packet = object()
        accumulate = expert_parameters.accumulate_grouped_expert_weight_gradients

        def launch(gate_gradient, down_gradient, *_args):
            events.append("G")
            captured["remote"] = gate_gradient.clone(), down_gradient.clone()
            return packet

        def send_dx(_plan, payload):
            self.assertNotIn("G", events, f"expected the existing early dX return; actual={events}")
            events.append("dX_return")
            captured["dx"] = (payload if dedup else payload[0]).clone()

        def home_accumulate(*args, **kwargs):
            self.assertIn("G", events, f"expected G before independent home accumulation; actual={events}")
            events.append("home_dW")
            return accumulate(*args, **kwargs)

        def publish(home, remote):
            self.assertIs(remote, packet, f"expected original packet={packet}; actual={remote}")
            events.append("publish")
            captured["home"] = home

        extension.publish_expert_gradients = publish

        with patch.object(expert_parameters, "launch_replica_gradients", side_effect=launch), patch.object(
            expert_parameters, "accumulate_grouped_expert_weight_gradients", side_effect=home_accumulate
        ), patch.object(
            expert_parameters, "wait_home_gradients", return_value=(torch.empty(0, 3, 4), torch.empty(0, 2, 3))
        ), patch.object(stages, "submit_input_gradient_return", side_effect=send_dx):
            _, result = stages.compute_expert_gradients(plan, decoded, incoming, (gate.detach(), down.detach()))
        torch.testing.assert_close(captured["dx"], expected[0], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(captured["remote"][0], expected[1][1:], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(captured["remote"][1], expected[2][1:], rtol=1e-6, atol=1e-6)
        if with_fsdp:
            self.assertEqual(result, (None, None), f"FSDP delivery must bypass autograd, got {result}")
            result = captured["home"]
        if fused:
            self.assertLess(
                events.index("G"),
                events.index("home_dW"),
                f"expected G submission before home accumulation; actual={events}",
            )
            torch.testing.assert_close(targets[0], expected[1][:1].transpose(1, 2), rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(targets[1], expected[2][:1].transpose(1, 2), rtol=1e-6, atol=1e-6)
            self.assertIsNone(result, f"expected accumulated home gradients; got {result}")
        else:
            torch.testing.assert_close(result[0], expected[1][:1], rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(result[1], expected[2][:1], rtol=1e-6, atol=1e-6)

    def test_fused_dense_and_dedup_launch_before_home_accumulation(self):
        """Feature: NF gradient overlap.
        Description: Preserve early dX return and submit G before home FP32 gradients.
        Expectation: Both stages preserve autograd values and G precedes home work.
        """
        for dedup in (False, True):
            for empty in (False, True):
                with self.subTest(dedup=dedup, empty_replica=empty):
                    self._run(True, dedup, empty)


class TestMegakernelGradientOrdering(unittest.TestCase):
    """Order the full kernel before the existing early-readiness fence and G."""

    def test_stage_submits_token_return_before_g_dependency(self):
        """Feature: Megakernel token/gradient stream ordering.
        Description: Publish early dW and token readiness from a joint backward producer.
        Expectation: T is queued before G, so G's complete-kernel fence cannot delay T.
        """
        events = []
        prepared = SimpleNamespace(
            fused=False, output_gradient=torch.zeros(1), compute=object(), returned=object(), gradient=object()
        )

        def run(_work, publish, _dependency, *, submit_return):
            events.append("kernel_queued")
            publish("down", None)
            publish("gate", None)
            self.assertNotIn("G", events, f"G must follow early T submission; actual={events}")
            submit_return()

        pending = object()

        def token(payload):
            self.assertIs(payload, prepared.returned)
            events.append("T")
            return pending

        def gradient(payload):
            self.assertIs(payload, prepared.gradient)
            events.append("G")

        current = SimpleNamespace(wait_event=lambda _ready: events.append("weight_ready"))
        resources = SimpleNamespace(gradient_domain=SimpleNamespace(submit_gradient_payload=gradient))
        stages = MegakernelStageOperations(object(), resources, {})
        with patch("torch.npu", SimpleNamespace(current_stream=lambda _device: current), create=True), patch.object(
            stages, "_submit_input_gradient_return", side_effect=token
        ):
            scores, returned = stages.compute_expert_gradients(
                SimpleNamespace(compute=SimpleNamespace(run_backward=run)),
                prepared,
                (SimpleNamespace(ready=object()), "scores"),
                (None, None, object()),
            )
        self.assertEqual(scores, "scores")
        self.assertIs(returned, pending)
        self.assertEqual(events, ["weight_ready", "kernel_queued", "T", "G"], f"unexpected order: {events}")


class TestGradientDeliveryStream(TestCase):
    """A stream context preserves native ordering and joins before gradient use."""

    def test_shard_world_one_still_joins_delivery_before_consumption(self):
        parameter = object.__new__(HSDPParamV2)
        parameter.device = torch.device('cpu')
        output = torch.arange(7.)
        event = object()
        parameter.reduce_scatter_comm_ctx = ReduceScatterCommCtx(output, None, event)
        stream = Mock()
        with patch.object(torch, 'get_device_module', return_value=SimpleNamespace(current_stream=lambda _: stream)):
            self.assertIs(parameter.reduce_scatter_output(), output)
            self.assertIs(parameter.reduce_scatter_output(), output)
        stream.wait_event.assert_called_once_with(event)
        self.assertIsNone(parameter.reduce_scatter_comm_ctx.ready_event)
        torch.testing.assert_close(output, torch.arange(7.))

    def test_megakernel_merge_and_native_reduction_share_delivery_stream(self):
        compute, communication = object(), Mock()
        active = [compute]
        targets = (torch.zeros((1, 2, 3)), torch.zeros((1, 3, 2)))
        parameters = [SimpleNamespace(unsharded_param=torch.nn.Parameter(torch.empty_like(t)),
                                      unsharded_accumulated_grad_data=t,
                                      reduce_scatter_comm_ctx=ReduceScatterCommCtx()) for t in targets]
        state = SimpleNamespace(scheduler_ctx=SimpleNamespace(defer_grad_finalize=False), reduce_grads=True, comm_fusion_policy=SimpleNamespace(enable_comm_fusion=False))
        packet, produced = object(), object()

        def merge(value):
            self.assertIs(value, packet)
            self.assertIs(active[0], communication)
            for target in targets:
                target.add_(2)
            return targets

        runtime = SimpleNamespace(statistics={'gradient_waits': 0})
        owner = make_module_hook_owner(SimpleNamespace(), runtime)
        owner._moonep_gradient_pending = [_GradientDelivery(None, packet, produced, merge, communication)]
        event = Mock()

        @contextmanager
        def stream_context(stream):
            previous, active[0] = active[0], stream
            try:
                yield
            finally:
                active[0] = previous

        backend = SimpleNamespace(stream=stream_context, Event=lambda: event, current_stream=lambda _: active[0])
        with patch.object(owner, '_layouts', return_value=tuple((p, False) for p in parameters)), \
                patch.object(torch, 'get_device_module', return_value=backend):
            context = owner.fsdp_pre_reduce(state)
            self.assertIs(active[0], compute)
            with context:
                self.assertIs(active[0], communication)
                self.assertTrue(all(torch.equal(t, torch.full_like(t, 2)) for t in targets))
                self.assertTrue(all(p.reduce_scatter_comm_ctx.ready_event is None for p in parameters))
            self.assertIs(active[0], compute)
        communication.wait_event.assert_called_once_with(produced)
        event.record.assert_called_once_with(communication)
        self.assertTrue(all(p.reduce_scatter_comm_ctx.ready_event is event for p in parameters))
        self.assertFalse(owner.has_pending_expert_gradients())


class TestDirectGradientSend(unittest.TestCase):
    """Exercise three peer destinations independently of active expert ordering."""

    def setUp(self) -> None:
        """Prepare physical owner matrices and three peer-ordered send regions."""
        self.domain = TransferDomain.__new__(TransferDomain)
        self.domain.admitted, self.domain.parked = True, False
        self.domain.dtype, self.domain.device = torch.float32, torch.device("cpu")
        self.domain.rank, self.domain._ranks = 0, 4
        self.domain._pool = SimpleNamespace(home_count=2, shapes=((4, 8), (4, 4)), transposed=(True, False))
        self.outputs = (torch.full((2, 8, 4), 17.0), torch.full((2, 4, 4), 29.0))
        self.active = (6, 0, 4, 3)
        allocation = torch.zeros(8, 4, dtype=torch.int64)
        for expert in range(8):
            allocation[expert, expert // 2] = 2
        allocation[[3, 4, 6], 0] = 1
        allocation[0, 2] = 1
        self.transfer = compile_replica_transfer(allocation, (("gate", 32), ("down", 16)), reverse=True)
        self.local = self.transfer.local(0)
        self.staging = (torch.empty(sum(self.local.send_sizes)), torch.empty(sum(self.local.receive_sizes)))

    def _targets(self):
        targets, self.prepared_transfer, self.prepared_buffers = self.domain.prepare_accumulation_targets(
            self.active, 2, self.outputs, self.transfer, staging=self.staging
        )
        self.prepared_staging = self.prepared_transfer, self.prepared_buffers
        return targets

    def test_prepared_phase_reuses_metadata_but_checks_final_addresses(self):
        """Feature: Direct gradient phase preparation.
        Description: Reuse the exact transfer then pass an invalidated producer view.
        Expectation: No duplicate transfer parsing; final peer-address checks remain active.
        """
        targets = self._targets()
        prepared = self.prepared_transfer, self.prepared_buffers
        with patch.object(self.domain, "_prepare_transfer", side_effect=AssertionError("duplicate parse")):
            packet = self.domain.prepare_accumulated_payload(
                self.active,
                2,
                targets,
                self.transfer,
                object(),
                outputs=self.outputs,
                staging=self.staging,
                prepared_staging=prepared,
            )
        self.assertIs(packet.transfer, self.local)
        wrong = [list(role) for role in targets]
        wrong[0][0] = wrong[0][0].clone()
        with self.assertRaisesRegex(ValueError, "exact owner or peer-ordered send slice"):
            self.domain.prepare_accumulated_payload(
                self.active,
                2,
                wrong,
                self.transfer,
                object(),
                outputs=self.outputs,
                staging=self.staging,
                prepared_staging=prepared,
            )
        with self.assertRaisesRegex(ValueError, "this phase"):
            self.domain.prepare_accumulated_payload(
                self.active,
                2,
                targets,
                self.transfer,
                object(),
                outputs=self.outputs,
                staging=self.staging,
                prepared_staging=(None, self.staging),
            )


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestSparsePlan(unittest.TestCase):
    """Validate individual selection ownership, including empty ranks and tails."""

    def test_local_first_is_bijective_and_maximizes_local_rows(self):
        """An independent token oracle checks coverage, expert identity and inverse return."""
        generator = torch.Generator().manual_seed(9917)
        for ranks in (1, 2, 3, 16):
            for trial in range(3):
                experts = 2 * ranks
                counts = torch.randint(0, 5, (ranks, experts), generator=generator)
                allocation = torch.zeros(experts, ranks, dtype=torch.int64)
                source_rows = [[] for _ in range(ranks)]
                for expert in range(experts):
                    for source in range(ranks):
                        for ordinal in range(int(counts[source, expert])):
                            source_rows[source].append((source, expert, ordinal))
                            allocation[expert, int(torch.randint(ranks, (), generator=generator))] += 1
                original = [compile_routed_rank_route(counts, allocation, rank) for rank in range(ranks)]
                routes = [compile_routed_rank_route(counts, allocation, rank, local_first=True)
                          for rank in range(ranks)]
                targets = [[None] * route.received_rows for route in routes]
                returned = [[None] * len(rows) for rows in source_rows]
                seen = [set() for _ in range(ranks)]
                for rank, route in enumerate(routes):
                    route.validate()
                    self.assertEqual(route.active_experts, original[rank].active_experts)
                    self.assertEqual(route.boundaries, original[rank].boundaries)
                    self.assertEqual(route.source_rows, original[rank].source_rows)
                    for edge in route.outgoing:
                        for offset in range(edge.rows):
                            source_row, target_row = edge.source_row + offset, edge.target_row + offset
                            self.assertNotIn(source_row, seen[rank])
                            seen[rank].add(source_row)
                            self.assertIsNone(targets[edge.target][target_row])
                            token = source_rows[rank][source_row]
                            self.assertEqual(token[1], edge.expert)
                            targets[edge.target][target_row] = token
                for route in routes:
                    for edge in route.incoming:
                        for offset in range(edge.rows):
                            token = targets[route.rank][edge.target_row + offset]
                            self.assertIsNone(returned[edge.source][edge.source_row + offset])
                            returned[edge.source][edge.source_row + offset] = (
                                (token[0] * 100 + token[2]) * (edge.expert + 1)
                            )
                with self.subTest(ranks=ranks, trial=trial):
                    self.assertEqual(sorted(astuple(edge) for route in routes for edge in route.outgoing),
                                     sorted(astuple(edge) for route in routes for edge in route.incoming))
                    self.assertEqual([len(rows) for rows in seen], [len(rows) for rows in source_rows])
                    for rank, rows in enumerate(targets):
                        expected_experts = [expert for expert in range(experts)
                                            for _ in range(int(allocation[expert, rank]))]
                        self.assertEqual([row[1] for row in rows], expected_experts)
                        expected = [(src * 100 + ordinal) * (expert + 1)
                                    for src, expert, ordinal in source_rows[rank]]
                        self.assertEqual(returned[rank], expected)
                    local = sum(edge.rows for route in routes for edge in route.outgoing
                                if edge.source == edge.target)
                    self.assertEqual(local, int(torch.minimum(counts, allocation.t()).sum()))
                    original_local = sum(edge.rows for route in original for edge in route.outgoing
                                         if edge.source == edge.target)
                    self.assertGreaterEqual(local, original_local)


_BACKWARD = ("selections", "incoming", "down_gradient", "gate_gradient", "activation", "backward_activation")


_FORWARD = ("project", "forward_activation")


_RETIRED = (*_BACKWARD, *_FORWARD, "gradient_staging", "backward_project")


def make_routed_runtime():
    """Bind two CPU test holders without instantiating any device resource."""
    geometry = dict(ep_group=None, ep_size=2, num_experts=4, top_k=2, replica_capacity=None)
    experts = [service_module.ExpertBinding(nn.Module(), Mock(), geometry, {}) for _ in range(2)]
    runtime = service_module.MoonEPExecutionService(experts, backend_factory=create_expert_backend)
    resources = runtime.backend.resources
    resources.workspace = SimpleNamespace(metadata={}, spec=SimpleNamespace(block_rows=256))
    resources.weight_domain = Mock(parked=False)
    resources.gradient_domain = Mock()
    return experts, runtime, resources


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestLastSparseScratch(unittest.TestCase):
    """Keep real CPU storage while mocking communication and completion markers."""

    def setUp(self) -> None:
        """Create two registered experts without initializing native resources."""
        self.experts, self.runtime, self.resources = make_routed_runtime()
        self.resources.arena = PhaseArena("cpu")
        self.resources.forward_vector_workers = 8

    def _trace(self) -> tuple[ExecutionKey, ...]:
        keys = []
        for expert in self.experts:
            key = self.runtime.create_execution_key(expert)
            route = object()
            self.runtime.executions[key] = expert, SimpleNamespace(route=route)
            for phase in (False, True, "readiness"):
                self.resources.workspace.metadata[route, phase] = object()
            self.resources.workspace.metadata[route, "host_transport", 256] = object()
            keys.append(key)
        return tuple(keys)

    def _populate(self, *, elements: int = 3) -> dict[str, torch.Tensor]:
        token = self.resources.arena.begin()
        values = {}
        for name in (*_BACKWARD, *_FORWARD):
            dtype = torch.float32 if name.endswith("gradient") else torch.bfloat16
            values[name] = self.resources.arena.allocate(name, (elements,), dtype)
            values[name].fill_(7)
        self.resources.arena.end(token)
        return values

    def _complete(self, key: ExecutionKey) -> None:
        self.runtime.admit_backward(key)
        self.runtime.complete_expert_execution(key)

    def test_last_completion_retires_after_cleanup_without_finishing_backward(self) -> None:
        """The final true backward retires native scratch before the optimizer version changes."""
        keys = self._trace()
        values = self._populate()
        with self.assertRaisesRegex(RuntimeError, "未完成"):
            self.runtime.finish_step()
        self.runtime.begin_checkpoint_replay(keys[-1])
        self.assertEqual(self.runtime.trace, list(keys))
        original_release = self.resources.arena.release_regions

        def _release(names: tuple[str, ...]) -> int:
            for name in ("trace", "executions", "weight_leases"):
                self.assertFalse(getattr(self.runtime, name), name)
            self.assertFalse(self.resources.workspace.metadata)
            self.assertIsNone(self.resources.arena._active)
            return original_release(names)

        with patch.object(self.resources.arena, "release_regions", side_effect=_release) as release:
            self._complete(keys[-1])
            release.assert_not_called()
            self.assertEqual(set(self.resources.arena._regions), set((*_BACKWARD, *_FORWARD)))
            self._complete(keys[0])
            release.assert_called_once_with(_RETIRED)
        self.assertFalse(self.runtime._backward_window)
        self.assertEqual(self.runtime.version, 0)
        self.assertEqual(self.runtime.sequence, len(keys))
        self.assertFalse(self.resources.arena._regions)
        self.assertEqual(self.runtime.statistics["scratch_reserved_bytes"], 0)
        for value in values.values():
            torch.testing.assert_close(value, torch.full_like(value, 7))
        self.resources.weight_domain.retire_storage.assert_not_called()
        self.resources.weight_domain.drain.assert_not_called()
        self.resources.gradient_domain.drain.assert_not_called()
        self.runtime.finish_step()
        self.assertEqual(self.runtime.version, 1)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestMicrobatchRetirement(unittest.TestCase):
    """Keep actual CPU storage while mocking stream events and communication."""

    def setUp(self) -> None:
        """Create two registered executors without initializing native resources."""
        self.experts, self.runtime, self.resources = make_routed_runtime()

    def test_second_pair_retires_regions_without_advancing_optimizer_version(self) -> None:
        """A second original F drops prior B regions while queued views retain valid bytes."""
        arena = self.resources.arena = PhaseArena("cpu")
        regions = (
            ("selections", torch.bfloat16),
            ("incoming", torch.bfloat16),
            ("down_gradient", torch.float32),
            ("gate_gradient", torch.float32),
            ("activation", torch.bfloat16),
        )
        previous = []
        for pair in range(2):
            keys = []
            for expert in self.experts:
                key = self.runtime.create_execution_key(expert)
                if expert.layer == 0:
                    self.assertEqual(arena.reserved_bytes, 0)
                    self.assertEqual(self.runtime.version, 0)
                    for tensor in previous:
                        torch.testing.assert_close(tensor, torch.full_like(tensor, 7))
                self.runtime.executions[key] = expert, SimpleNamespace(route=object())
                keys.append(key)
            token = arena.begin()
            current = []
            for name, dtype in regions:
                tensor = arena.allocate(name, (3,), dtype)
                tensor.fill_(7)
                current.append(tensor)
            arena.end(token)
            self.assertEqual(arena.reserved_bytes, len(regions) * 2 * 1024 * 1024)
            if pair:
                for old, new in zip(previous, current):
                    self.assertNotEqual(old.data_ptr(), new.data_ptr())
            previous = current
            for key in reversed(keys):
                self.runtime.complete_expert_execution(key)
        self.runtime.finish_step()
        self.assertEqual(self.runtime.version, 1)
        arena.close()
