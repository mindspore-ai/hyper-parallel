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

from contextlib import nullcontext
import inspect
import types
import unittest
from types import MethodType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef
from torch.nn import functional
from torch.utils.checkpoint import DefaultDeviceType

from hyper_parallel.components.modules.moe.grouped_experts.ep import moonep_grouped_experts
from hyper_parallel.components.modules.moe.grouped_experts.ep.moonep_grouped_experts import MoonEPGroupedExperts
from hyper_parallel.core.activation_memory.api import checkpoint
from hyper_parallel.core.fully_shard.hook_function import PostBackwardFunction
from hyper_parallel.core.fully_shard.hsdp_param import HSDPParamV2, ReduceScatterCommCtx
from hyper_parallel.core.fully_shard.hsdp_scheduler import HSDPSchedulerContext, HSDPSchedulerV2
from hyper_parallel.core.fully_shard.hsdp_state import HSDPStateV2
from hyper_parallel.core.fully_shard.hsdp_utils import ParamModuleInfo
from hyper_parallel.distributed.expert_parallel.moonep import expert_parameters, gradient_exchange, runtime
from hyper_parallel.distributed.expert_parallel.moonep.moonep_collective import (
    MoonEPCollectiveExecution, DenseExpertFunction,
)
from hyper_parallel.distributed.expert_parallel.moonep.runtime import MoonEPExecutionService
from hyper_parallel.distributed.expert_parallel.moonep.lifecycle import ExecutionKey, MoonEPExecutionLifecycle
from tests.common.mark_utils import arg_mark


class TestMXFP8ReplicaPayload(unittest.TestCase):
    def test_axis_follows_backend_layout_and_consumption_phase(self):
        resources = object.__new__(expert_parameters.CollectiveExpertParameterResources)
        resources.stream = None
        resources.acquire_expert_weight_views = Mock(return_value=(torch.ones(1, 64, 128), torch.ones(1, 64, 128)))
        binding = SimpleNamespace(home_count=1, replica_capacity=0, experts=1)
        plan = SimpleNamespace(home_count=1, active_experts=1, any_migration=False, weight_recv=[0])

        def quantize(weight, *, rowwise, colwise):
            axis = "row" if rowwise else "col"
            self.assertNotEqual(rowwise, colwise)
            data = torch.empty(weight.shape, dtype=torch.float8_e4m3fn)
            shapes = expert_parameters.MXFP8Tensor.physical_shapes(weight.shape)
            scale = torch.ones(shapes[1 if rowwise else 3], dtype=torch.uint8)
            return expert_parameters.MXFP8Tensor(weight.shape, weight.dtype, quantizer=quantizer,
                                                 **{f"{axis}_data": data, f"{axis}_scale": scale})

        quantizer = SimpleNamespace(quantize=Mock(side_effect=quantize))
        with patch.object(expert_parameters, "MXFP8Quantizer", return_value=quantizer):
            for megamoe in (False, True):
                for backward in (False, True):
                    weights = resources.acquire_mxfp8_weights(binding, plan, None, megamoe, backward)
                    self.assertEqual(tuple(weights[0].shape), (1, 64, 128) if megamoe else (1, 128, 64))
                    for operand in weights:
                        self.assertEqual(operand.col_data is not None, megamoe != backward)
                        self.assertEqual(operand.row_data is not None, megamoe == backward)

    def test_selected_axis_round_trips_raw_bytes_and_respects_slot_order(self):
        engine = expert_parameters.CollectiveExpertParameterResources
        group = object()
        executor = SimpleNamespace(weight_group=group)
        plan = SimpleNamespace(home_count=2, any_migration=True, send_ids=torch.tensor([1, 0]),
                               weight_send=[0, 2], weight_recv=[0, 1])
        raw = tuple((torch.arange(2 * width, dtype=torch.uint8) + 5 * i).view(2, width)
                    for i, width in enumerate((6, 3, 4, 2)))
        payloads = tuple(data.view(torch.float8_e4m3fn) if i % 2 == 0 else data
                         for i, data in enumerate(raw))
        wire = torch.cat(tuple(data[plan.send_ids] for data in raw), dim=1)

        def exchange(target, sent, receive_splits, send_splits, *, group):
            self.assertIs(group, executor.weight_group)
            self.assertEqual((receive_splits, send_splits), ([0, 1], [0, 2]))
            torch.testing.assert_close(sent, wire)
            target.copy_(wire[1:])

        with patch.object(expert_parameters.dist, "all_to_all_single", side_effect=exchange) as a2a:
            result = engine.exchange_mxfp8_axis(executor, plan, payloads, 4)
            a2a.assert_called_once()
        for table, home in zip(result, raw):
            table = table.view(torch.uint8)
            torch.testing.assert_close(table[:2], home)
            torch.testing.assert_close(table[2], home[0])
            self.assertEqual(table[3].count_nonzero().item(), 0)

    def test_transposed_wire_keeps_rows_and_empty_participants(self):
        """Each matrix is contiguous in parameter order, but consumers see GMM views."""
        for count in (0, 1, 3):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(count=count, dtype=dtype):
                    values = tuple(torch.randn(count, *shape, dtype=dtype) for shape in ((3, 8), (4, 3)))
                    plan = SimpleNamespace(weight_send=[count], weight_recv=[count])

                    def exchange(output, source, incoming, outgoing, *, group, async_op):
                        self.assertEqual(incoming, outgoing)
                        self.assertTrue(async_op)
                        output.copy_(source.flip(0))
                        return Mock()

                    with patch.object(torch.distributed, "all_to_all_single", side_effect=exchange) as collective:
                        outgoing, received, work = expert_parameters.launch_replica_gradient_return(
                            values, plan, None, transpose_wire=True)
                        work.wait()
                        collective.assert_called_once()
                    expected = torch.cat([value.mT.flatten(1) for value in values], dim=1)
                    self.assertTrue(torch.equal(outgoing, expected))
                    actual = expert_parameters.unpack_replica_gradient_rows(received, values, transpose_wire=True)
                    for view, value in zip(actual, values):
                        self.assertTrue(torch.equal(view, value.flip(0)))
                        self.assertTrue(all(row.mT.is_contiguous() for row in view))
                        self.assertEqual(view.untyped_storage().data_ptr(), received.untyped_storage().data_ptr())

    def test_no_migration_skips_exchange(self):
        engine = expert_parameters.CollectiveExpertParameterResources
        plan = SimpleNamespace(home_count=1, any_migration=False, weight_recv=[0, 0])
        values = (torch.ones(1, 2, dtype=torch.uint8),) * 4
        with patch.object(expert_parameters.dist, "all_to_all_single") as a2a:
            self.assertEqual(engine.exchange_mxfp8_axis(None, plan, values, 1), values)
            a2a.assert_not_called()


def make_module_hook_owner(binding: Any, runtime: Any) -> MoonEPGroupedExperts:
    """Exercise the module's actual methods without constructing device resources."""
    owner = MoonEPGroupedExperts.__new__(MoonEPGroupedExperts)
    nn.Module.__init__(owner)
    owner.execution_binding = binding
    owner.execution_backend = "collective_managed"
    owner.fsdp_lifecycle_hooks_enabled = True
    owner._runtime_closed = False
    owner._moonep_gradient_pending = None
    owner._moonep_parameter_layout = None
    owner._expert_gradient_exchange = None
    owner._resolve_gradient_exchange = True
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
        param.sharded_param = weight
        param.shard_world_size = 1
        param.padded_sharded_param_size = weight.shape
        param.gradient_scaling_factor = None
        param.reduce_scatter_comm_ctx = ReduceScatterCommCtx()
        params.append(param)
    state = object.__new__(HSDPStateV2)
    state.hsdp_params = params
    state.module_name = "delivery"
    state.device = torch.device("cpu")
    state.comm_fusion_policy = types.SimpleNamespace(enable_comm_fusion=False)
    state.reshard_after_backward = False
    state._wait_prev_reduce_scatter = lambda: []
    state._wait_prev_reduce_scatter_without_all_reduce = lambda: None
    state.issue_prev_fused_all_reduce = lambda _groups: None
    reduced, events = [], []

    def consume() -> None:
        """Capture complete gradients at the real FSDP reduction boundary."""
        events.append("consume")
        state._reduce_module_gradients()
        gradients = []
        for parameter in params:
            value = parameter.unsharded_accumulated_grad_data
            if value is None:
                value = parameter.unsharded_grad_data
            gradients.append(value.clone())
            parameter.unsharded_accumulated_grad = None
            parameter.unsharded_param.grad = None
        reduced.append(tuple(gradients))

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
    executor = types.SimpleNamespace(
        owner=owner, read_weights=lambda: views, gradient_accumulation_fusion=fused,
        ranks=1, group=None, weight_group=None, rank=0, home_count=1, replica_capacity=1,
    )
    extension = make_module_hook_owner(executor, types.SimpleNamespace())
    executor.gradient_owner = extension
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
            replicas = tuple(value[:0] for value in home)
            plan = SimpleNamespace(any_migration=False)
            if fused:
                for target, value in zip(extension.accumulation_buffers(state), home):
                    target.add_(value)
                extension.publish_expert_gradients(None, replicas, plan)
            else:
                extension.publish_expert_gradients(home, replicas, plan)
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

    def test_home_rounding_overlaps_return_before_merge(self):
        """Keep BF16 rounding before ordered FP32 replica contributions."""
        for precision, transport in (("mxfp8", "peer"), ("bf16", "hccl")):
            with self.subTest(precision=precision):
                self._check_home_rounding(precision, transport)

    def _check_home_rounding(self, precision, transport):
        from hyper_parallel.distributed.expert_parallel.moonep.megamoe_execution import _ManagedWeights

        _, _, _, _, owner, _, _, _ = make_delivery()
        binding = owner.execution_binding
        binding.precision = precision
        binding.replica_planner = "moonep"
        binding.weight_transport = transport
        binding.defer_replica_gradients = True
        plan = SimpleNamespace(any_migration=True, active_experts=2)
        runtime = Mock(executions={0: (binding, plan)})
        runtime.require_weight_lease.return_value.home_dtype = torch.bfloat16
        home = tuple(torch.tensor([[[1.003, 2.017]]]) for _ in range(2))
        gradients = tuple(torch.cat((t, -t)) for t in home)
        _ManagedWeights(runtime, 0, 1).gradients(gradients, None)
        delivery = owner._moonep_gradient_pending
        for source, local, remote in zip(home, delivery.home, delivery.replicas):
            torch.testing.assert_close(local, source, rtol=0, atol=0)
            torch.testing.assert_close(remote, -source, rtol=0, atol=0)
        events = []
        work = SimpleNamespace(wait=lambda: events.append("wait"))

        def launch(*args):
            events.append("launch")
            return None, None, work

        def install(layouts, values):
            events.append("install")
            for actual, original in zip(values, home):
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(actual, original.bfloat16()))

        with patch.object(moonep_grouped_experts, "launch_replica_gradient_return", side_effect=launch), \
                patch.object(owner, "_install_home", side_effect=install), \
                patch.object(owner, "_merge_replica_gradients", side_effect=lambda *args: events.append("merge")):
            owner._consume_gradient_delivery((), owner._moonep_gradient_pending, ())
        self.assertEqual(events, ["launch", "install", "wait", "merge"])

    def test_wire_layout_depends_on_execution_not_local_guest_count(self):
        _, params, _, _, owner, _, _, _ = make_delivery()
        binding = owner.execution_binding
        binding.weight_transport = "peer"
        binding.precision = "mxfp8"
        binding.placement_policy = "bounded"
        for backend, shards, enabled in (("megamoe_managed", 1, True), ("megamoe_managed", 2, False),
                                         ("collective_managed", 1, False)):
            owner.execution_backend = backend
            for param in params:
                param.shard_world_size = shards
            for count in (0, 2):
                replicas = tuple(torch.empty(count, 1, 1) for _ in params)
                owner.publish_expert_gradients(None, replicas, SimpleNamespace(any_migration=True))
                self.assertEqual(owner._moonep_gradient_pending.transpose_wire, enabled)
                owner._moonep_gradient_pending = None

    def test_no_export_finishes_local_sum_before_return_fence(self):
        """A sender must still join the collective before publishing completion."""
        _, params, state, _, owner, _, _, _ = make_delivery()
        events = []
        binding = owner.execution_binding
        binding.placement_policy = "bounded"
        binding.runtime = Mock(gradient_merge_stream=None)
        backend = Mock()
        backend.stream.return_value = nullcontext()
        backend.Stream.return_value.record_event.side_effect = lambda: events.append("done")
        plan = SimpleNamespace(any_migration=True, send_slots=())
        work = Mock()
        work.wait.side_effect = lambda: events.append("wait")
        state.reduce_grads = False
        home = tuple(torch.ones(1, 1, 1) for _ in params)
        for param in params:
            param.unsharded_accumulated_grad = torch.full((1, 1, 1), 3.)
            param.to_accumulated_grad_if_needed = lambda: events.append("local")
        with (patch.object(torch, "get_device_module", return_value=backend),
              patch.object(torch.Tensor, "record_stream"),
              patch.object(torch.autograd.Variable, "_execution_engine"),
              patch.object(moonep_grouped_experts, "launch_replica_gradient_return",
                           return_value=(None, None, work)) as launch):
            owner.publish_expert_gradients(home, home, plan)
            owner._defer_return(state, tuple(params), owner._moonep_gradient_pending)
            launch.assert_called_once()
        self.assertEqual(events, ["local", "local", "wait", "done"])
        for param in params:
            self.assertEqual(param.unsharded_accumulated_grad.item(), 4.)

    def test_direct_scale_only_after_local_replicas(self):
        """A partner-only replica must not delay local scaling or use our scale."""
        exchange = object.__new__(gradient_exchange.AllToAllExpertGradientExchange)
        exchange.ranks = ((0, 1), (2, 3))
        exchange.peers = ((0, 0), (0, 1), (1, 0), (1, 1))
        exchange.ep = exchange.shard = 0
        exchange.group = "plane"
        exchange.reduction_order = range(4)
        plan = SimpleNamespace(home_count=1, weight_recv=[0, 0])
        for local in (False, True):
            for scale in (0.25, torch.tensor([0.25], dtype=torch.bfloat16), None):
                with self.subTest(local=local, scale=scale):
                    home = torch.tensor([[[4.], [8.]]])
                    part = gradient_exchange._Shard(home, home[:0], torch.Size((1, 1, 1)), 1, scale)
                    result = torch.empty(1)
                    rows = ((), (), (0,) if local else (), (0,))
                    factor = 1. if scale is None else 0.25

                    def submit(received, source, incoming, outgoing, **kwargs):
                        _, partner, ours, theirs = received.split(incoming)
                        partner.copy_(torch.tensor([8., 0.5]))
                        ours.fill_(2.)
                        theirs.fill_(6.)
                        return SimpleNamespace(wait=lambda: self.assertEqual(
                            result.item(), 4. if local else 4. * factor))

                    with patch.object(torch.distributed, "all_to_all_single", side_effect=submit) as direct:
                        exchange._run(result, (part,), plan, rows)
                        direct.assert_called_once()
                    self.assertEqual(result.item(), (6. if local else 4.) * factor + 7.)
                    self.assertEqual(home.flatten().tolist(), [4., 8.])

    def test_deferred_fp32_return_fences(self):
        """Exercise real row merging and EFS1 accumulation with mocked stream events."""
        _, params, state, _, owner, _, _, _ = make_delivery()
        for param in params:
            param.hsdp_placement = SimpleNamespace(dim=0)
            param.mesh_info = None
        state.reduce_op_type = torch.distributed.ReduceOp.SUM
        backend = Mock()
        backend.stream.return_value = nullcontext()
        current = backend.current_stream.return_value
        stream = backend.Stream.return_value
        owner.execution_binding.runtime = Mock(gradient_merge_stream=None)
        plan = SimpleNamespace(any_migration=True, send_ids=torch.tensor([0, 0]))
        replicas = (torch.ones(2, 1, 1), torch.ones(2, 1, 1))
        home = (torch.ones(1, 1, 1), torch.ones(1, 1, 1))
        rows = torch.tensor([[2., 3.], [4., 5.]])
        work = Mock()
        with (patch.object(torch, "get_device_module", return_value=backend),
              patch.object(torch.Tensor, "record_stream"),
              patch.object(torch.autograd.Variable, "_execution_engine") as engine,
              patch.object(moonep_grouped_experts, "launch_replica_gradient_return",
                           return_value=(None, rows, work))):
            for sync in (False, True):
                state.reduce_grads = sync
                owner.publish_expert_gradients(tuple(t.clone() for t in home), replicas, plan)
                result = owner._defer_return(state, tuple(params), owner._moonep_gradient_pending)
                event = stream.record_event.return_value
                if not sync:
                    self.assertEqual(result, ())
                    current.wait_event.assert_not_called()
                    engine.queue_callback.call_args.args[0]()
                    current.wait_event.assert_called_once_with(event)
                else:
                    self.assertEqual(result, tuple(params))
                    event.wait.assert_not_called()
                    for param, expected in zip(params, (14., 18.)):
                        self.assertEqual(param.reduce_scatter_output().item(), expected)
                    self.assertEqual(event.wait.call_count, 2)
        self.assertEqual(work.wait.call_count, 2)
        backend.Stream.assert_called_once()

    def test_bf16_hccl_deferred_return_requires_local_reduction(self):
        _, params, state, _, owner, _, _, _ = make_delivery(True)
        binding = owner.execution_binding
        binding.weight_transport = "hccl"
        binding.replica_planner = "moonep"
        binding.defer_replica_gradients = True
        owner.precision = "bf16"
        for param in params:
            param.shard_world_size = param.replicate_world_size = 1
        replica = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.float32)
        delivery = SimpleNamespace(ready=object(), home=None, replicas=(replica, replica),
                                   plan=SimpleNamespace(any_migration=True))
        state.scheduler_ctx.defer_grad_finalize = False
        for reduce_grads in (False, True):
            state.reduce_grads = reduce_grads
            self.assertTrue(owner._can_defer_return(state, tuple(params), delivery))
            params[0].shard_world_size = 2
            self.assertFalse(owner._can_defer_return(state, tuple(params), delivery))
            params[0].shard_world_size = 1
        binding.defer_replica_gradients = False
        self.assertFalse(owner._can_defer_return(state, tuple(params), delivery))
        binding.defer_replica_gradients = True
        binding.replica_planner = "host"
        self.assertFalse(owner._can_defer_return(state, tuple(params), delivery))

    def test_sharded_async_return_needs_local_fp32_accumulation(self):
        """A sharded final microbatch must use its direct exchange."""
        _, params, state, _, owner, _, _, _ = make_delivery(True)
        owner.execution_binding.weight_transport = "peer"
        owner.execution_binding.defer_replica_gradients = True
        owner.precision = "mxfp8"
        for param in params:
            param.shard_world_size = 2
            param.replicate_world_size = 1
            param.unsharded_accumulated_grad = torch.ones(2, dtype=torch.float32)
        replica = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.float32)
        delivery = SimpleNamespace(ready=object(), home=None, replicas=(replica, replica),
                                   plan=SimpleNamespace(any_migration=True))
        state.scheduler_ctx.defer_grad_finalize = False
        state.reduce_grads = False
        self.assertTrue(owner._can_defer_return(state, tuple(params), delivery))
        state.reduce_grads = True
        self.assertFalse(owner._can_defer_return(state, tuple(params), delivery))
        state.reduce_grads = False
        params[0].unsharded_accumulated_grad = None
        self.assertFalse(owner._can_defer_return(state, tuple(params), delivery))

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
                            self.assertTrue(all(p.unsharded_accumulated_grad is not None for p in params))
                    self.assertEqual(len(reduced), 1)
                    self.assertEqual([v.item() for v in reduced[0]], [66.0, 44.0])

    def test_deferred_root_consumes_delivery_without_input_hook(self):
        """A weights-only backward submits its prepared gradients from the root."""
        _, params, state, scheduler, extension, reduced, events, _ = make_delivery()
        state.reduce_grads = True
        scheduler.scheduler_ctx.defer_grad_finalize = True
        home = tuple(torch.full_like(parameter.unsharded_param, 2) for parameter in params)
        extension.publish_expert_gradients(home, tuple(value[:0] for value in home), SimpleNamespace(any_migration=False))
        scheduler._launch_remaining_backward_reductions()
        self.assertEqual(events, ["consume"])
        self.assertEqual(tuple(tensor.item() for tensor in reduced[0]), (2, 2))
        self.assertFalse(extension.has_pending_expert_gradients())

    def test_transposed_delivery_respects_freezing(self):
        """Keep FP32 replica precision while installing a transposed BF16 gradient."""
        _, params, state, _, extension, _, _, _ = make_delivery()
        state.reduce_grads = True
        weights = [torch.nn.Parameter(torch.zeros((1, 2, 3), dtype=torch.bfloat16)) for _ in params]
        weights[0].requires_grad_(False)
        for parameter, weight in zip(params, weights):
            parameter._unsharded_param = weight
            parameter.sharded_param = weight
            parameter.padded_sharded_param_size = weight.shape
        extension.execution_binding.read_weights = lambda: tuple(weight.mT for weight in weights)
        home = tuple(torch.full((1, 3, 2), -1.0, dtype=torch.bfloat16) for _ in weights)
        replicas = tuple(torch.full((1, 3, 2), 1.001, dtype=torch.float32) for _ in weights)
        plan = SimpleNamespace(any_migration=True, send_ids=torch.tensor([0]))
        received = expert_parameters.pack_expert_rows(*replicas, None)
        extension.publish_expert_gradients(home, replicas, plan)
        with patch.object(moonep_grouped_experts, "launch_replica_gradient_return",
                          return_value=(None, received, Mock())):
            self.assertEqual(extension.fsdp_reduce_gradients(state), ())
        self.assertIsNone(weights[0].grad)
        torch.testing.assert_close(weights[1].grad, (home[1].float() + replicas[1]).mT.to(torch.bfloat16), rtol=0, atol=0)
        self.assertFalse(extension.has_pending_expert_gradients())

    def test_default_exchange_delivers_final_shards_once(self):
        """Full-plane delivery merges both replica sources without a second EFS collective."""
        _, params, state, _, owner, _, _, _ = make_delivery()
        state.reduce_grads = True
        state.reduce_op_type = torch.distributed.ReduceOp.SUM
        weights = [nn.Parameter(torch.zeros(2, 4, 3)) for _ in params]
        binding = owner.execution_binding
        binding.ranks, binding.layer, binding.group = 2, 0, "ep"
        binding.gradient_accumulation_fusion = None
        binding.read_weights = lambda: tuple(weight.mT for weight in weights)
        for parameter, weight in zip(params, weights):
            parameter._unsharded_param = parameter.sharded_param = weight
            parameter.shard_world_size = 2
            parameter.hsdp_placement = SimpleNamespace(dim=1)
            parameter.mesh_info = SimpleNamespace(shard_process_group="efs")
            parameter.padded_sharded_param_size = torch.Size((2, 2, 3))
        service = owner.ep_context.execution_service
        service.forward_inputs = {0: Mock()}
        service.prepare_fsdp_home = Mock()
        service._gradient_exchanges = {}
        service.gradient_exchange_for = MethodType(MoonEPExecutionService.gradient_exchange_for, service)
        ranks = {"ep": [0, 1], "efs": [0, 2], "plane": [0, 1, 2, 3]}

        def gather(output, source, group):
            self.assertEqual(source.tolist(), ranks["efs" if group == "ep" else "ep"])
            output.copy_(torch.tensor([0, 2, 1, 3] if group == "ep" else [0, 1, 2, 3]))

        with (patch.object(torch.distributed, "get_process_group_ranks", side_effect=ranks.__getitem__),
              patch.object(torch.distributed, "get_rank", return_value=0),
              patch.object(torch.distributed, "get_backend", return_value="gloo"),
              patch.object(torch.distributed, "all_gather_into_tensor", side_effect=gather) as gathered,
              patch.object(gradient_exchange, "_plane_group", return_value="plane")):
            owner.fsdp_post_unshard(state)
            owner.fsdp_post_unshard(state)
            self.assertEqual(gathered.call_count, 2)
        self.assertTrue(owner.uses_accumulated_grad(state))
        routing = owner.expert_gradient_forward_routing
        self.assertEqual(routing.ranks, ((0, 2), (1, 3)))
        for target in owner.accumulation_buffers(state):
            target.fill_(1)
        state.reduce_grads = False
        replicas = tuple(weight[:0].mT for weight in weights)
        owner.publish_expert_gradients(None, replicas, SimpleNamespace(any_migration=False))
        with patch.object(torch.distributed, "all_to_all_single") as direct:
            self.assertEqual(owner.fsdp_reduce_gradients(state), ())
            direct.assert_not_called()
        state.reduce_grads = True
        rows = routing.receive_rows([0, 1], (1,), ((), (1,)))
        plan = SimpleNamespace(home_count=2, weight_recv=[0, 0], direct_gradient_receive_rows=rows)
        owner.publish_expert_gradients(None, replicas, plan)

        def exchange(output, source, incoming, outgoing, *, group, async_op):
            self.assertTrue(async_op)
            self.assertEqual(group, "plane")
            self.assertEqual(incoming, [0, 12, 26, 12])
            self.assertEqual(outgoing, [0, 0, 26, 0])
            local_guest, partner, remote_guest = output.split(incoming)[1:]
            local_guest.fill_(3)
            partner.copy_(source)
            remote_guest.fill_(5)
            return Mock()

        with (patch.object(torch.distributed, "all_to_all_single", side_effect=exchange) as direct,
              patch.object(torch.distributed, "reduce_scatter_tensor") as rs):
            self.assertEqual(owner.fsdp_reduce_gradients(state), tuple(params))
            direct.assert_called_once()
            rs.assert_not_called()
        for parameter in params:
            shard = parameter.reduce_scatter_comm_ctx.reduce_scatter_output.view(2, -1)
            torch.testing.assert_close(shard[0], torch.full((6,), 2.0))
            torch.testing.assert_close(shard[1], torch.full((6,), 10.0))

    def test_default_exchange_preserves_unsupported_layouts(self):
        """Ineligible units keep the EP plan and never try to form a plane."""
        for case in ("disabled", "no_replicas", "efs1", "frozen", "expert_axis", "uneven", "bf16"):
            with self.subTest(case=case):
                _, params, state, _, owner, _, _, _ = make_delivery(case != "disabled")
                owner.execution_binding.ranks = 2
                if case == "no_replicas":
                    owner.execution_binding.replica_capacity = 0
                for param in params:
                    param.shard_world_size = 1 if case == "efs1" else 2
                    param.hsdp_placement = SimpleNamespace(dim=0 if case == "expert_axis" else 1)
                    param.padded_sharded_param_size = torch.Size((1, 1, 1))
                    param._unsharded_param = nn.Parameter(torch.zeros(1, 1 if case == "uneven" else 2, 1))
                if case == "frozen":
                    params[1].sharded_param.requires_grad_(False)
                if case == "bf16":
                    params[1].reduce_dtype = torch.bfloat16
                service = Mock()
                owner._bind_default_gradient_exchange(state, service)
                service.gradient_exchange_for.assert_not_called()
                self.assertIsNone(owner.expert_gradient_forward_routing)

    def test_replica_return_overlaps_local_packing(self):
        """The hook packs FP32 gradients before waiting and merges into both EFS slices."""
        _, params, state, _, extension, _, _, _ = make_delivery(True)
        state.reduce_grads = True
        state.reduce_op_type = torch.distributed.ReduceOp.SUM
        weights = [torch.nn.Parameter(torch.zeros(2, 4, 3)) for _ in params]
        replicas = tuple(torch.arange(24, dtype=torch.bfloat16).view(2, 3, 4) + i for i in (1, 2))
        extension.execution_binding.read_weights = lambda: tuple(weight.mT for weight in weights)
        plan = SimpleNamespace(any_migration=True, weight_send=(2,), weight_recv=(2,), send_slots=(1, 1))
        expected = []
        for i, (parameter, weight, replica) in enumerate(zip(params, weights, replicas)):
            parameter._unsharded_param = weight
            parameter.sharded_param = weight
            parameter.shard_world_size = 2
            parameter.hsdp_placement = SimpleNamespace(dim=1)
            parameter.mesh_info = SimpleNamespace(shard_process_group=None)
            parameter.padded_sharded_param_size = torch.Size((2, 2, 3))
            parameter.unsharded_accumulated_grad = torch.full_like(weight, i + 0.25)
            merged = parameter.unsharded_accumulated_grad.clone()
            for contribution in replica.mT:
                merged[1].add_(contribution)
            expected.append(merged.chunk(2, dim=1))

        order = []
        pack = moonep_grouped_experts.pack_expert_gradients

        def a2av(output, source, *args, **kwargs):
            self.assertTrue(kwargs["async_op"])
            order.append("a2av")

            def finish():
                order.append("wait")
                output.copy_(source)

            return SimpleNamespace(wait=finish)

        def pack_traced(parameters):
            order.append("pack")
            return pack(parameters)

        def rs(output, source, **kwargs):
            self.assertTrue(kwargs["async_op"])
            order.append("rs")
            packed = torch.stack([torch.cat([value[rank].reshape(-1) for value in expected]) for rank in range(2)])
            torch.testing.assert_close(source, packed.flatten(), rtol=0, atol=0)
            output.copy_(packed[0])
            return Mock()

        extension.publish_expert_gradients(None, replicas, plan)
        with (patch.object(torch.distributed, "all_to_all_single", side_effect=a2av),
              patch.object(moonep_grouped_experts, "pack_expert_gradients", side_effect=pack_traced),
              patch.object(torch.distributed, "reduce_scatter_tensor", side_effect=rs)):
            self.assertEqual(extension.fsdp_reduce_gradients(state), tuple(params))
        self.assertEqual(order, ["a2av", "pack", "wait", "rs"])
        self.assertIs(params[0].reduce_scatter_comm_ctx.shared, params[1].reduce_scatter_comm_ctx.shared)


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

    def prepare_forward_execution(self, executor, key, hidden, ids, scores):
        """Observe standalone preparation without allocating device resources."""
        executor.prepare_forward(key, hidden, ids, scores)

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

    def test_default_backward_prefetch_prepares_successor_before_demand(self) -> None:
        """A target notification arms prefetch, and the current backward exit issues it once."""
        for enabled, deferred in ((True, False), (False, False), (True, True)):
            with self.subTest(enabled=enabled, deferred=deferred):
                service = _RecordedLifecycle(2)
                service.policy = runtime.ExpertExecutionPolicy(False)
                if not enabled:
                    service.fsdp_backward_prefetch_enabled = False
                future, current = service.keys
                state = SimpleNamespace(device=torch.device("cpu"),
                                        scheduler_ctx=SimpleNamespace(defer_grad_finalize=deferred))
                owner = nn.Module()
                owner.unshard = lambda: service.prepare_restored_weights(future)
                MoonEPExecutionService.notify_fsdp_prefetch(service, service.executors[0], owner, state, "backward")
                self.assertFalse(service.submissions)
                service.retire_backward(current)
                self.assertEqual(future in service.weight_leases, enabled and not deferred)
                service.prepare_restored_weights(future)
                self.assertEqual(service.submissions, [(future, ())])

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


class TestRoutingAdmission(unittest.TestCase):
    """A local preparation error still participates in collective admission."""

    def test_nf_admission_without_hyper_multicore(self):
        """The NF baseline can bind and admit MXFP8 without the optional backend."""
        binding = SimpleNamespace(owner=SimpleNamespace(), top_k=6, experts=16, home_count=2, replica_capacity=2,
                                  ranks=8, group=object(), precision="mxfp8", replica_planner="host",
                                  cache_backward_weights=True, placement_policy="balanced")
        with patch.dict("sys.modules", {"hyper_multicore": None, "hyper_multicore.experimental": None,
                                        runtime.__package__ + ".megamoe_execution": None}), \
                patch.object(runtime, "gather_route_counts", side_effect=lambda x, n, *a, **kw: (x.repeat(n, 1), None)), \
                patch.object(torch.distributed, "get_world_size", return_value=8), \
                patch.object(torch.distributed, "get_process_group_ranks", return_value=list(range(8))), \
                patch.object(torch.distributed, "new_group"):
            service = MoonEPExecutionService([binding])
            binding.owner.hsdp_scheduler = SimpleNamespace(hsdp_state=SimpleNamespace(hsdp_params=[]))
            service.register_fsdp_layer(0)
            service._admit_routing_configuration(binding, torch.device("cpu"))
        self.assertIsInstance(service.stages[0], MoonEPCollectiveExecution)
        self.assertIsNone(service.megamoe)
        self.assertIsNone(service.device_planner)

    def test_execution_preparation_failure_uses_startup_admission(self):
        """Report a failed local stage to peers before sending payloads."""
        executor = SimpleNamespace(top_k=2, experts=4, replica_capacity=2, ranks=2, group=object())
        service = SimpleNamespace(executors=(executor,), use_megamoe=False, resources=object(),
                                  policy=SimpleNamespace(poisoned=False))
        records = []

        def gather(record, ranks, group, **_kwargs):
            records.append(record)
            self.assertEqual((ranks, group), (2, executor.group))
            return record.repeat(ranks, 1), None

        with patch.object(runtime, "MoonEPCollectiveExecution", side_effect=MemoryError("stage allocation")), \
                patch.object(runtime, "gather_route_counts", side_effect=gather):
            with self.assertRaisesRegex(RuntimeError, "stage allocation"):
                runtime.MoonEPExecutionService._admit_routing_configuration(service, executor, torch.device("cpu"))
        self.assertTrue(service.policy.poisoned)
        self.assertEqual((len(records), records[0][-1].item()), (1, 1))


class _Context:
    """Expose saved-tensor access so checkpoint failures occur at the actual unpack."""

    def __init__(self, events, service, key, tensor):
        self.events, self.runtime, self.key = events, service, key
        self.shapes = tensor.shape, tensor.shape
        self.input_shape = tensor.shape
        self._saved = (tensor,) * 5

    def save_for_backward(self, *tensors):
        self.events.append('save')
        self._saved = tensors

    @property
    def saved_tensors(self):
        self.events.append('load')
        return self._saved


def _phase_fixture():
    events = []

    def action(name, result=None):
        def call(*_args, **_kwargs):
            events.append(name)
            return result

        return Mock(side_effect=call)

    tensor = torch.ones(2, 3)
    key = ExecutionKey(0, 1, 0)
    plan = object()
    extension = SimpleNamespace(publish_expert_gradients=action('publish'))
    binding = SimpleNamespace(gradient_owner=extension)
    saved = SimpleNamespace(x=tensor, preact=tensor, intermediate=tensor, boundaries=tensor)
    operations = SimpleNamespace(
        dispatch_forward_tokens=action('dispatch_X', object()),
        compute_forward_experts=action('compute_F', (tensor, saved)),
        return_forward_outputs_to_source=action('return_Y', tensor),
        dispatch_output_gradients=action('dispatch_dY', object()),
        submit_input_gradient_return=action('submit_dX', object()),
        combine_input_gradients=action('combine_dX', tensor),
    )
    service = SimpleNamespace(
        admit_backward=action('begin_backward'),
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
        binding.gradient_owner.publish_expert_gradients((tensor, tensor), (tensor[:0], tensor[:0]), None)
        return dx_return, (None, None)

    operations.compute_expert_gradients = Mock(side_effect=compute)
    operations.run_backward = MethodType(MoonEPCollectiveExecution.run_backward, operations)

    ctx = _Context(events, service, key, tensor)
    return events, service, operations, tensor, extension, ctx


class TestExpertAutogradFunctions(unittest.TestCase):
    """Check publication and lease retirement at the dense collective boundary."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_backward_release_delivery_and_prefetch_order(self):
        """Publish the gradient before retirement and the next prefetch."""
        events, service, _, tensor, extension, ctx = _phase_fixture()
        result = DenseExpertFunction.backward(ctx, tensor)
        self.assertEqual(events, [
            'begin_backward', 'load', 'restore', 'acquire', 'dispatch_dY', 'compute_B',
            'submit_dX', 'publish', 'release', 'combine_dX', 'complete', 'prefetch',
        ])
        self.assertEqual(len(result), 6)
        self.assertEqual(result[1:3], (None, None))
        extension.publish_expert_gradients.assert_called_once()
        service.release_expert_weight_lease.assert_called_once_with(ctx.key)
        service.complete_expert_execution.assert_called_once_with(ctx.key)


class TestSavedActivationLifetime(unittest.TestCase):
    """Checkpoint unpacked tensors must transfer to their explicit stage owner."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_inlined_backward_does_not_keep_released_activation_aliases(self):
        """Feature: Saved activation ownership.
        Description: Unpack fresh tensors like checkpoint hooks, then retire stage-owned intermediates.
        Expectation: Preactivation expires at its final-reader boundary.
        """
        events, service, operations, tensor, _, _ = _phase_fixture()

        class UnpackedContext(_Context):
            @property
            def saved_tensors(self):
                values = tuple(torch.ones_like(tensor) for _ in range(5))
                self.storage_refs = tuple(StorageWeakRef(value.untyped_storage()) for value in values)
                return values

            def maybe_clear_saved_tensors(self):
                pass

        ctx = UnpackedContext(events, service, next(iter(service.executions)), tensor)

        def compute(plan, decoded, _incoming, _weights):
            # These assignments are the actual stage's ownership-release contract.
            decoded.preact = None
            self.assertTrue(ctx.storage_refs[1].expired(), 'Function kept a second preactivation alias')
            dx_return = operations.submit_input_gradient_return(plan, object())
            executor, _ = service.executions[ctx.key]
            executor.gradient_owner.publish_expert_gradients((tensor, tensor), (tensor[:0], tensor[:0]), None)
            return dx_return, (None, None)

        operations.compute_expert_gradients = compute
        result = DenseExpertFunction.backward(ctx, tensor)
        self.assertEqual(len(result), 6)


class TestGradientOverlap(unittest.TestCase):
    """Check the real stage math against an independent per-expert autograd graph."""

    def _run(self, fused: bool, empty_replica: bool) -> None:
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
        scheduler = SimpleNamespace(hsdp_state=object())
        executor = SimpleNamespace(
            owner=SimpleNamespace(hsdp_scheduler=scheduler),
            gradient_owner=extension,
            ranks=2,
            limit=0.0,
            activation="swiglu",
        )
        resources = SimpleNamespace(token_return_stream=lambda *_: None)
        events, captured = [], {}
        plan = SimpleNamespace(
            home_count=1,
            group_counts=counts,
            boundaries=torch.tensor(counts).cumsum(0),
            any_migration=True,
            sort_order=torch.arange(5),
        )
        decoded = SimpleNamespace(
            x=x.detach(),
            preact=torch.cat(preacts),
            intermediate=torch.cat(activations),
            boundaries=plan.boundaries,
        )
        incoming = SimpleNamespace(take=dy.clone)
        stages = MoonEPCollectiveExecution(executor, resources)
        accumulate = expert_parameters.accumulate_grouped_expert_weight_gradients

        def send_dx(_plan, payload):
            events.append("dX_return")
            captured["dx"] = payload[0].clone()

        def home_accumulate(*args, **kwargs):
            events.append("home_dW")
            return accumulate(*args, **kwargs)

        def publish(home, replicas, execution_plan):
            self.assertIs(execution_plan, plan)
            events.append("publish")
            captured["home"] = home
            captured["remote"] = replicas

        extension.publish_expert_gradients = publish
        with patch.object(
            expert_parameters, "accumulate_grouped_expert_weight_gradients", side_effect=home_accumulate
        ), patch.object(stages, "submit_input_gradient_return", side_effect=send_dx):
            _, result = stages.compute_expert_gradients(plan, decoded, incoming, (gate.detach(), down.detach()))
        torch.testing.assert_close(captured["dx"], expected[0], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(captured["remote"][0], expected[1][1:], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(captured["remote"][1], expected[2][1:], rtol=1e-6, atol=1e-6)
        self.assertEqual(result, (None, None))
        result = captured["home"]
        self.assertEqual(events[0], "dX_return")
        self.assertEqual(events[-1], "publish")
        if fused:
            torch.testing.assert_close(targets[0], expected[1][:1].transpose(1, 2), rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(targets[1], expected[2][:1].transpose(1, 2), rtol=1e-6, atol=1e-6)
            self.assertIsNone(result, f"expected accumulated home gradients; got {result}")
        else:
            torch.testing.assert_close(result[0], expected[1][:1], rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(result[1], expected[2][:1], rtol=1e-6, atol=1e-6)

    def test_nf_publishes_local_and_replica_gradients_after_dx(self):
        """The managed stage publishes the right gradients without a gradient collective."""
        for fused in (False, True):
            for empty in (False, True):
                with self.subTest(fused=fused, empty_replica=empty):
                    self._run(fused, empty)
