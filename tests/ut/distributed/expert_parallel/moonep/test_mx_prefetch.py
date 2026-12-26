# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Replica axis prefetch must not change the BF16 path or resubmit a replayed axis."""
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_parallel.distributed.expert_parallel.moonep import expert_parameters as ep
from hyper_parallel.distributed.expert_parallel.moonep.lifecycle import ExecutionKey
from hyper_parallel.distributed.expert_parallel.moonep.runtime import MoonEPExecutionService


class TestReplicaPrefetch(unittest.TestCase):
    def test_weight_stream_is_independent_of_early_ep_group(self):
        """An early FSDP home prefetch may precede creation of the replica group."""
        for planner, precision, dedicated in (("moonep", "mxfp8", True),
                                               ("host", "mxfp8", False), ("moonep", "bf16", False)):
            with self.subTest(planner=planner, precision=precision):
                binding = SimpleNamespace(home_count=3, replica_capacity=1, weight_group=object(),
                                          replica_planner=planner, precision=precision)
                resources = ep.CollectiveExpertParameterResources([binding])
                data = SimpleNamespace(device=SimpleNamespace(type="npu"), shape=(3, 8, 16), dtype=torch.bfloat16)
                resources.allocate_weight_table_slot = Mock(return_value=SimpleNamespace(gate_up=data, down=data))
                with patch.object(ep, "communication_stream") as borrowed, patch.object(torch.npu, "Stream") as new:
                    resources.ensure_weight_table_slots(data, data)
                    binding.weight_group = object()
                    resources.ensure_weight_table_slots(data, data)
                    self.assertIs(resources.stream, (new if dedicated else borrowed).return_value)
                    self.assertEqual(new.call_count, int(dedicated))
                    self.assertEqual(borrowed.call_count, int(not dedicated))

    def test_restored_axes_use_one_layout_conversion_and_one_backward_buffer_pair(self):
        resources = object.__new__(ep.CollectiveExpertParameterResources)
        resources.stream = Mock()
        weights = (Mock(dtype=torch.bfloat16), Mock(dtype=torch.bfloat16))
        executor = SimpleNamespace(read_weights=lambda: weights, home_count=3, replica_capacity=2, experts=4)
        for replay in (True, False):
            with self.subTest(replay=replay), patch.object(torch.npu, "stream", return_value=nullcontext()):
                fields = tuple(torch.ones(4, n) for n in (5, 1, 7, 1))
                payload = tuple(t + 1 for t in fields) + fields if replay else fields
                resources._submit_mxfp8_axis = Mock(return_value=(payload, None, None, (torch.bfloat16,) * 2))
                resources.exchange_mxfp8_axis = Mock(side_effect=lambda _, plan, homes, slots: homes)
                lease = resources.quantize_restored_home(executor, ("ready",), replay=replay)
                resources.stream.wait_event.assert_called_with("ready")
                self.assertEqual(resources._submit_mxfp8_axis.call_args.args[3], "dual" if replay else "row")
                if replay:
                    resources.prefetch_mxfp8_axis(executor, None, lease, backward=False)
                    self.assertIsNone(lease.zeroed_grads)
                    self.assertIs(lease.mx_axes["col"][0][0], payload[0])
                for _ in range(2):
                    resources.prefetch_mxfp8_axis(executor, None, lease, backward=True)
                self.assertIs(lease.mx_axes["row"][0][0], fields[0])
                self.assertEqual(resources.exchange_mxfp8_axis.call_count, 1 + int(replay))
                self.assertEqual(resources.exchange_mxfp8_axis.call_args.args[3], 4)
                self.assertFalse(lease.restored_axes)
                for grad, field in zip(lease.zeroed_grads, fields[::2]):
                    torch.testing.assert_close(grad, torch.zeros_like(field, dtype=torch.float32))

    def test_lease_owns_two_axes_until_consumption(self):
        resources = object.__new__(ep.CollectiveExpertParameterResources)
        resources.stream = None
        roots = (torch.ones(2, 64, 128), torch.ones(2, 128, 64))
        slot = ep._WeightTableSlot(*roots)
        lease = ep._WeightLease(slot, *roots, ready=None)
        executor = SimpleNamespace(home_count=2, replica_capacity=2, experts=16)
        plan = SimpleNamespace(home_count=2, weight_recv=[0] * 8, any_migration=False)
        seen = []

        def quantize(weight, *, rowwise, colwise):
            seen.append((rowwise, colwise))
            axis = "row" if rowwise else "col"
            shape = ep.MXFP8Tensor.physical_shapes(weight.shape)[1 if rowwise else 3]
            data = torch.ones(weight.shape).to(torch.float8_e4m3fn)
            scale = torch.ones(shape, dtype=torch.uint8)
            return ep.MXFP8Tensor(weight.shape, weight.dtype, quantizer=quantizer,
                                  **{f"{axis}_data": data, f"{axis}_scale": scale})

        quantizer = SimpleNamespace(quantize=quantize)
        with patch.object(ep, "MXFP8Quantizer", return_value=quantizer):
            for backward in (False, True, True):
                resources.prefetch_mxfp8_axis(executor, plan, lease, backward=backward)
            self.assertFalse(lease.consumed)
            self.assertEqual(set(lease.mx_axes), {"col", "row"})
            for backward, axis in ((False, "col"), (True, "row")):
                weights = resources.acquire_mxfp8_weights(executor, plan, lease, True, backward)
                for weight in weights:
                    values = getattr(weight, axis + "_data").float()
                    self.assertTrue(torch.all(values[:2] == 1))
                    self.assertTrue(torch.all(values[2:] == 0))
                self.assertNotIn(axis, lease.mx_axes)
        self.assertTrue(lease.consumed)
        self.assertEqual(seen, [(False, True)] * 2 + [(True, False)] * 2)

    def test_k64_weight_fences_follow_axes_with_or_without_fsdp_lookahead(self):
        for prefetched in (False, True):
            with self.subTest(prefetched=prefetched):
                resources = object.__new__(ep.CollectiveExpertParameterResources)
                resources.layout = ep.MEGA_LAYOUT
                events = []
                resources.stream = Mock()
                resources.stream.record_event.side_effect = lambda: len(events)
                homes = (tuple(range(8)), None, Mock(), (torch.bfloat16,) * 2)
                resources._submit_mxfp8_axis = Mock(return_value=homes)
                home = torch.ones(2, 2, 2)
                lease = ep._WeightLease(ep._WeightTableSlot(home, home), home, home, ready=None)
                if prefetched:
                    lease.quantized_home = homes
                executor = SimpleNamespace(home_count=2, replica_capacity=2, cache_backward_weights=True,
                                           replica_planner="moonep", weight_transport="hccl")
                plan = SimpleNamespace(any_migration=True)

                def exchange(binding, placement, tensors, slots):
                    self.assertIs(binding, executor)
                    self.assertIs(placement, plan)
                    self.assertEqual(slots, 4)
                    events.append(tensors)
                    return tensors

                resources.exchange_mxfp8_axis = exchange
                with patch.object(torch.npu, "stream", return_value=nullcontext()):
                    for backward in (False, False, True):
                        resources.prefetch_mxfp8_axis(executor, plan, lease, backward=backward)
                self.assertEqual(events, [(0, 1, 2, 3), (4, 5, 6, 7)])
                self.assertEqual(resources._submit_mxfp8_axis.call_count, int(not prefetched))
                self.assertEqual(lease.mx_axes["col"][1], 1)
                self.assertEqual(lease.mx_axes["row"][1], 2)
                self.assertEqual(lease.slot.home_layout_read_done, 2)
                self.assertIsNone(lease.quantized_home)

    def test_dual_exchange_and_cached_backward_without_home_slot(self):
        resources = object.__new__(ep.CollectiveExpertParameterResources)
        resources.stream = None
        home = (torch.ones(2, 64, 128, dtype=torch.bfloat16), torch.ones(2, 128, 64, dtype=torch.bfloat16))
        lease = ep._WeightLease(ep._WeightTableSlot(*home), *home, ready=None)
        executor = SimpleNamespace(home_count=2, replica_capacity=1, experts=16, cache_backward_weights=True)
        plan = SimpleNamespace(home_count=2, weight_recv=[0] * 8, any_migration=False)
        quantizer = Mock()
        quantizer.quantize.side_effect = [
            SimpleNamespace(dtype=torch.bfloat16, row_data=i, row_scale=i+1, col_data=i+2, col_scale=i+3)
            for i in (0, 4)
        ]
        resources.exchange_mxfp8_axis = Mock(side_effect=lambda _e, _p, data, _s: data)
        with patch.object(ep, "MXFP8Quantizer", return_value=quantizer):
            resources.prefetch_mxfp8_axis(executor, plan, lease, backward=False)
            self.assertEqual(lease.mx_axes["col"][0], (2, 3, 6, 7))
            self.assertEqual(lease.mx_axes["row"][0], (0, 1, 4, 5))
            cached = resources.restore_mxfp8_axes(lease.mx_axes["row"], lease.mx_axes["col"])
            resources.prefetch_mxfp8_axis(executor, plan, cached, backward=True)
            resources.prefetch_mxfp8_axis(executor, plan, cached, backward=False)
            self.assertEqual(cached.home_dtype, torch.bfloat16)
            self.assertIsNone(cached.slot)
            cached.consumed = True
            resources.release_expert_weight_lease(cached)
        self.assertTrue(all(c.kwargs == dict(rowwise=True, colwise=True)
                            for c in quantizer.quantize.call_args_list))
        resources.exchange_mxfp8_axis.assert_called_once()

    def test_cached_nf_only_fences_the_first_dedicated_exchange(self):
        resources = SimpleNamespace(first_weight_exchange_complete=False)
        binding = SimpleNamespace(group=object(), weight_group=object(), placement_policy="balanced",
                                  runtime=SimpleNamespace(resources=resources))
        plan = SimpleNamespace(weight_send=[0, 1], weight_recv=[0, 0])
        payload = SimpleNamespace(device=torch.device("npu"))
        remote = object()
        with patch.object(torch.npu, "current_stream") as stream, patch.object(ep.dist, "all_to_all_single") as send:
            self.assertIsNone(ep._exchange_mxfp8_rows(binding, plan, payload, remote))
            self.assertEqual(stream.return_value.synchronize.call_count, 2)
            work = ep._exchange_mxfp8_rows(binding, plan, payload, remote)
            self.assertIs(work, send.return_value)
            self.assertTrue(send.call_args.kwargs["async_op"])
            self.assertEqual(stream.return_value.synchronize.call_count, 2)

    def test_dual_packing_preserves_wire_order(self):
        executor = SimpleNamespace(cache_backward_weights=True, weight_group=None)
        payloads = tuple(torch.arange(i * 2, dtype=torch.uint8).reshape(2, i) for i in range(1, 9))
        exchange = ep.CollectiveExpertParameterResources.exchange_mxfp8_axis
        for slots in ((), (1,), (1, 0)):
            plan = SimpleNamespace(home_count=2, weight_send=[len(slots)], weight_recv=[1],
                                   send_slots=slots, any_migration=True)

            def transfer(remote, packed, *args, **kwargs):
                self.assertEqual(packed.shape, (len(slots), 36))
                for index, row in enumerate(slots):
                    self.assertTrue(torch.equal(packed[index], torch.cat([value[row] for value in payloads])))
                remote.fill_(42)

            with patch.object(ep.dist, "all_to_all_single", side_effect=transfer):
                physical = exchange(executor, plan, payloads, 3)
            for source, result in zip(payloads, physical):
                self.assertTrue(torch.equal(result[:2], source))
                self.assertTrue((result[2] == 42).all())

    def test_successor_needs_a_live_unconsumed_lease(self):
        key = ExecutionKey(1, 2, 3)
        binding = SimpleNamespace(precision="mxfp8")
        lease = SimpleNamespace(consumed=False)
        service = SimpleNamespace(use_megamoe=True, trace=[key], policy=SimpleNamespace(closed=False, poisoned=False),
                                  executions={key: (binding, object())}, checkpointed=set(), weight_leases={},
                                  version=3, resources=Mock())
        submit = service.resources.prefetch_mxfp8_axis
        issue = MoonEPExecutionService.prefetch_mxfp8_after_return
        issue(service)
        service.weight_leases[key] = lease
        binding.precision = "bf16"
        issue(service)
        binding.precision = "mxfp8"
        service.version = 4
        issue(service)
        service.version = 3
        lease.consumed = True
        issue(service)
        submit.assert_not_called()
        lease.consumed = False
        issue(service)
        self.assertEqual([c.kwargs["backward"] for c in submit.call_args_list], [True])
        submit.reset_mock()
        service.checkpointed.add(key)
        issue(service)
        self.assertEqual([c.kwargs["backward"] for c in submit.call_args_list], [False, True])


class TestForwardRouteExchange(unittest.TestCase):
    """Forward submission must follow routing and precede the actual consumer."""

    def setUp(self):
        self.binding = SimpleNamespace(owner=SimpleNamespace(), home_count=2, replica_capacity=2,
                                       group=None, precision="mxfp8", experts=16, gradient_owner=None)
        self.service = MoonEPExecutionService([self.binding], use_megamoe=True)
        self.service.register_fsdp_layer(0)
        self.service.capture_fsdp_forward_inputs(self.binding, (None,) * 3)
        self.key = self.service.forward_inputs[0][0]
        self.plan = object()
        self.lease = object()
        self.order = []

        def route(binding, key, *_):
            self.order.append("route")
            self.service.executions[key] = binding, self.plan

        def stage(key):
            self.order.append("home")
            self.service.weight_leases[key] = self.lease

        self.service.prepare_forward_execution = Mock(side_effect=route)
        self.service.prepare_restored_weights = Mock(side_effect=stage)
        self.submit = Mock(side_effect=lambda *a, **kw: self.order.append("exchange"))
        self.service.resources.prefetch_mxfp8_axis = self.submit

    def test_forward_notification_is_not_weight_readiness(self):
        self.service.notify_fsdp_prefetch(self.binding, self.binding.owner, None, "forward")
        self.assertEqual(self.order, [])
        self.assertFalse(self.service.fsdp_prefetch_candidates)
        self.service.prepare_fsdp_home(self.binding, backward=False)
        self.service.prepare_fsdp_home(self.binding, backward=False)
        self.assertEqual(self.order, ["route", "home", "exchange"])
        self.submit.assert_called_once_with(self.binding, self.plan, self.lease, backward=False)

    def test_no_notification_required(self):
        self.service.prepare_fsdp_home(self.binding, backward=False)
        self.assertEqual(self.order, ["route", "home", "exchange"])

    def test_bf16_prepares_only_local_rows_before_original_route(self):
        """The FSDP callback must not guess a route or start a second copy on replay."""
        self.binding.precision = "bf16"
        self.binding.overlap_home_copy = True
        early = Mock(side_effect=lambda *_: self.order.append("copy"))
        self.service.resources.stage_home_for_routing = early
        self.service.prepare_fsdp_home(self.binding, backward=False)
        self.assertEqual(self.order, ["copy", "route", "home"])
        self.service.weight_leases.clear()
        self.service.prepare_fsdp_home(self.binding, backward=True)
        early.assert_called_once_with(self.binding, self.key)
        self.submit.assert_not_called()

    def test_local_copy_reuses_idle_slot_and_joins_existing_fences(self):
        """The prepared rows remain reserved until the matching plan is consumed."""
        resources = self.service.resources
        stream = resources.stream = Mock()
        self.binding.precision = "bf16"
        w1, w2 = Mock(), Mock()
        self.binding.read_weights = Mock(return_value=(w1, w2))
        slot = ep._WeightTableSlot(Mock(), Mock(), key=object())
        resources.slots = [slot]
        resources.ensure_weight_table_slots = Mock()
        resources.stage_home_for_routing(self.binding, self.key)
        self.binding.read_weights.assert_not_called()
        slot.key = None
        local = (Mock(), Mock(), Mock())
        resources._stage_home_weights = Mock(return_value=local)
        resources.exchange_replica_weights = Mock(return_value=(None, None, []))
        plan = SimpleNamespace(active_experts=2)
        fence = object()
        with patch.object(torch.npu, "stream", return_value=nullcontext()), \
                patch.object(torch.npu, "current_stream") as current, patch.object(torch.npu, "Event"):
            resources.stage_home_for_routing(self.binding, self.key)
            stream.wait_stream.assert_called_once_with(current.return_value)
            resources.exchange_replica_weights.assert_not_called()
            self.assertEqual(slot.key, self.key)
            with self.assertRaisesRegex(RuntimeError, "not been consumed"):
                resources.stage_home_for_routing(self.binding, self.key)
            slot.gate_up = slot.down = torch.empty((2, 1))
            lease = resources.prepare_expert_weights(self.binding, plan, self.key, ready_events=(fence,))
        resources._stage_home_weights.assert_called_once_with(slot, w1, w2, ())
        resources.exchange_replica_weights.assert_called_once_with(self.binding, plan, *local[:2])
        stream.wait_event.assert_any_call(fence)
        self.assertIs(lease.slot, slot)
        self.assertIsNone(resources._routing_home)
        w1.record_stream.assert_called_once_with(stream)
        w2.record_stream.assert_called_once_with(stream)

    def test_admission_failure_cannot_submit(self):
        self.service.prepare_forward_execution.side_effect = RuntimeError("invalid route")
        with self.assertRaisesRegex(RuntimeError, "invalid route"):
            self.service.prepare_fsdp_home(self.binding, backward=False)
        self.submit.assert_not_called()
        self.service.prepare_restored_weights.assert_not_called()

    def test_replay_and_other_backends_do_not_submit(self):
        for replay, mega, dtype in ((True, True, "mxfp8"), (False, False, "mxfp8"), (False, True, "bf16")):
            with self.subTest(replay=replay, mega=mega, dtype=dtype):
                self.service.weight_leases.clear()
                self.service.executions.clear()
                self.service.use_megamoe = mega
                self.binding.precision = dtype
                if replay:
                    self.service.executions[self.key] = self.binding, self.plan
                self.service.prepare_fsdp_home(self.binding, backward=replay)
                self.submit.assert_not_called()


class TestHomePrefetch(unittest.TestCase):
    def test_speculative_pack_does_not_commit_or_fence(self):
        from hyper_parallel.distributed.expert_parallel.moonep.peer_weights import PeerWeights

        peers = object.__new__(PeerWeights)
        peers.home, peers.rank, peers.bank, peers.width = 2, 0, 0, 4
        peers.table = torch.zeros(4, 4, dtype=torch.uint8)
        homes = [torch.ones(2, 4, dtype=torch.uint8)]
        with patch("torch.distributed.all_reduce") as fence:
            peers.stage(homes)
            staged = peers.stage([homes[0] + 1])
            self.assertEqual(peers.bank, 0)
            self.assertEqual(peers.publish(homes, staged=staged, route_fence=True), (0, [4]))
            self.assertTrue(torch.equal(peers.table[:2], homes[0] + 1))
            self.assertEqual(peers.bank, 1)
            with self.assertRaisesRegex(RuntimeError, "Stale"):
                peers.publish(homes, staged=staged, route_fence=True)
            fence.assert_not_called()

    def test_backward_lookahead_only_reads_ready_last_manifest(self):
        binding = SimpleNamespace(owner=SimpleNamespace(), replica_planner="moonep", weight_transport="peer", group=None,
                                  home_count=2, replica_capacity=2, experts=16, precision="mxfp8", gradient_owner=None)
        service = MoonEPExecutionService([binding], use_megamoe=True)
        state = Mock()
        state.scheduler_ctx.defer_grad_finalize = False
        key = ExecutionKey(0, 0, 0)
        service.trace.append(key)
        service.executions[key] = (binding, None)
        service.manifest = Mock()
        service.manifest.ready.query.side_effect = [False, True]
        with patch.object(service, "_prefetch_row") as submit, patch.object(service, "record_fsdp_prefetch"):
            service.notify_fsdp_prefetch(binding, None, state, "backward")
            submit.assert_not_called()
            service.notify_fsdp_prefetch(binding, None, state, "backward")
            submit.assert_called_once_with(key)

    def test_balanced_nf_quantizes_once_before_planning_and_reuses_on_replay(self):
        for lookahead in (False, True):
            with self.subTest(lookahead=lookahead):
                binding = SimpleNamespace(owner=SimpleNamespace(), home_count=2, replica_capacity=2, group=None,
                                          placement_policy="balanced", precision="mxfp8", cache_backward_weights=True)
                service = MoonEPExecutionService([binding])
                service.register_fsdp_layer(0)
                service.resources = Mock(stream=None)
                state = Mock()
                state.scheduler_ctx.root_bp_state = False
                service.notify_fsdp_prefetch(binding, None, state, "forward")
                service.resources.quantize_home.assert_not_called()
                service._routing_admitted = True
                if lookahead:
                    service.notify_fsdp_prefetch(binding, None, state, "forward")
                    service.resources.quantize_home.assert_called_once()
                key = ExecutionKey(0, 1, 0)
                stage = Mock()
                service.stages = (stage,)
                stage.build_token_plan.side_effect = lambda *args, **kw: service.forward_prefetch[0]
                for _ in range(2):
                    service._collective_forward_execution(binding, key, None, None, None)
                stage.build_token_plan.assert_called_once()
                service.resources.quantize_home.assert_called_once()
                service.resources.exchange_mxfp8_axis.assert_not_called()
                lease = service.prepare_expert_weights(key)
                self.assertIs(lease, service.resources.quantize_home.return_value)
                self.assertEqual(lease.slot.key, key)
                self.assertFalse(service.forward_prefetch)

    def test_prefetch_only_quantizes_local_weights_once(self):
        binding = SimpleNamespace(owner=SimpleNamespace(), home_count=2, replica_capacity=2, placement_policy="bounded",
                                  group=None, precision="mxfp8", experts=16, gradient_owner=None)
        service = MoonEPExecutionService([binding], use_megamoe=True)
        service.resources = Mock(weight_workspace_busy=False)
        state = Mock(device=torch.device("cpu"))
        state.scheduler_ctx.root_bp_state = False
        for _ in range(2):
            service.notify_fsdp_prefetch(binding, None, state, "forward")
        state.wait_for_unshard.assert_called_once()
        service.resources.quantize_home.assert_called_once()
        service.resources.exchange_mxfp8_axis.assert_not_called()
        service._drain_forward_prefetch()
        service.resources.release_expert_weight_lease.assert_called_once()
        self.assertFalse(service.forward_prefetch)


class TestManagedCapacity(unittest.TestCase):
    def test_precision_selects_execution_and_reservation(self):
        from hyper_parallel.distributed.expert_parallel.moonep import megamoe_execution as managed

        config = SimpleNamespace(hidden_size=4096, intermediate_size=2048, swiglu_limit=10.0)
        executor = SimpleNamespace(owner=SimpleNamespace(config=config), replica_capacity=2, experts=16,
                                   home_count=2, ranks=8, top_k=6, group=None, initial_token_capacity=None,
                                   initial_receive_capacity=None, device_route_token_bound=4096, precision="mxfp8")
        with patch.object(managed, "MegaMoeExperts") as engine:
            managed.MegaMoeExecution(executor)
            mx = engine.call_args.kwargs["tuning_options"]
            self.assertEqual((mx.route_mode, mx.device_route_token_bound), ("bounded_device", 4096))
            self.assertFalse(mx.fuse_route_metadata)
            self.assertEqual(mx.device_route_receive_factor, 1.0)
            self.assertEqual((mx.initial_token_capacity, mx.initial_receive_capacity), (4096, 24576))
            executor.placement_policy = "bounded"
            executor.device_route_receive_factor = 1.3
            executor.replica_planner = "moonep"
            managed.MegaMoeExecution(executor)
            mx = engine.call_args.kwargs["tuning_options"]
            self.assertTrue(mx.fuse_route_metadata)
            # FSDP owns replica exchange. The kernel sees physical experts only.
            self.assertIsNone(mx.expert_placement)
            self.assertEqual(engine.call_args.kwargs["num_experts"], 32)
            self.assertEqual(mx.device_route_receive_factor, 1.3)
            self.assertEqual(mx.initial_receive_capacity, 32000)
            executor.precision = "bf16"
            managed.MegaMoeExecution(executor)
            exact = engine.call_args.kwargs["tuning_options"]
            self.assertEqual((exact.route_mode, exact.device_route_token_bound), ("exact", None))
            self.assertFalse(exact.fuse_route_metadata)
            self.assertEqual((exact.initial_token_capacity, exact.initial_receive_capacity), (4096, 32000))
            executor.placement_policy = "balanced"
            executor.device_route_token_bound = None
            executor.initial_token_capacity = 2048
            executor.initial_receive_capacity = 12288
            managed.MegaMoeExecution(executor)
            bf16 = engine.call_args.kwargs["tuning_options"]
            self.assertEqual((bf16.route_mode, bf16.device_route_token_bound), ("exact", None))
            self.assertEqual((bf16.initial_token_capacity, bf16.initial_receive_capacity), (2048, 12288))


class TestPeerBackward(unittest.TestCase):
    def test_backward_buffers_transfer_only_once_to_consumer_stream(self):
        from hyper_parallel.distributed.expert_parallel.moonep.megamoe_execution import _ManagedWeights

        service = Mock()
        pair = (Mock(), Mock())
        lease = SimpleNamespace(zeroed_grads=pair)
        service.require_weight_lease.return_value = lease
        key = ExecutionKey(3, 1, 0)
        owner = _ManagedWeights(service, key, 3)
        owner.device = "npu:0"
        with patch.object(torch.npu, "current_stream", return_value="consumer"):
            self.assertIs(owner.take_zeroed_grads(), pair)
            self.assertIsNone(owner.take_zeroed_grads())
        for tensor in pair:
            tensor.record_stream.assert_called_once_with("consumer")

    def test_no_cache_restores_manifest_before_rebuilding_weights(self):
        from hyper_parallel.distributed.expert_parallel.moonep.megamoe_execution import MegaMoeExecution
        from hyper_parallel.distributed.expert_parallel.moonep.routing.bounded import replica_plan

        service = object.__new__(MoonEPExecutionService)
        service.version = 2
        key = ExecutionKey(0, 1, 2)
        binding = SimpleNamespace(rank=0, layer=0, home_count=2, owner=None, cache_backward_weights=False)
        ids = torch.zeros(1, 1, dtype=torch.int32)
        plan = MegaMoeExecution.bind_physical_ids(replica_plan((), 0, ids.device, 2, 2), ids)
        service.executions = {key: (binding, plan)}
        service.peer_slots = {key: torch.tensor([[3], [1]], dtype=torch.int32)}
        service.manifest_group = None
        service.weight_leases, service.forward_prefetch = {}, {}
        service.pending_rows, service.backward_weights, service.replay_weights = {}, {}, {}
        service.resources = Mock()
        service._submit_manifest()
        control = service.manifest
        with patch.object(control, "wait", wraps=control.wait) as join:
            for _ in range(2):
                service.prepare_expert_weights(key)
                restored = service.resources.prepare_expert_weights.call_args.args[1]
                self.assertEqual(restored.send_slots, (1,))
                self.assertEqual(restored.weight_recv, [0, 1])
                service.release_expert_weight_lease(key)
            join.assert_called_once()
        self.assertEqual(service.resources.prepare_expert_weights.call_count, 2)
        self.assertFalse(service.pending_rows or service.backward_weights or service.replay_weights)

    def test_forward_without_cache_quantizes_only_column(self):
        resources = object.__new__(ep.CollectiveExpertParameterResources)
        resources.layout = ep.MEGA_LAYOUT
        resources.prepare_expert_weights = Mock(return_value=Mock())
        resources._submit_mxfp8_axis = Mock(return_value=((), None, None, ()))
        resources.quantize_home(SimpleNamespace(cache_backward_weights=False), ExecutionKey(0, 1, 1))
        self.assertEqual(resources._submit_mxfp8_axis.call_args.args[3], "col")

    def test_current_and_one_successor_share_a_single_manifest(self):
        from hyper_parallel.distributed.expert_parallel.moonep.megamoe_execution import MegaMoeExecution
        from hyper_parallel.distributed.expert_parallel.moonep.routing.bounded import replica_plan
        service = object.__new__(MoonEPExecutionService)
        service.manifest_group = None
        service.policy = SimpleNamespace(closed=False, poisoned=False)
        service.version = 3
        service.trace = [ExecutionKey(i, i+1, 3) for i in range(3)]
        service.pending_rows, service.backward_weights, service.peer_slots, service.executions = {}, {}, {}, {}
        service.resources = Mock()
        service.resources.exchange_mxfp8_axis.side_effect = lambda _, plan, local, slots: local
        for key in service.trace:
            executor = SimpleNamespace(rank=0, layer=key.layer, home_count=2, replica_capacity=2, owner=None)
            ids = torch.zeros(1, 6, dtype=torch.int32)
            plan = MegaMoeExecution.bind_physical_ids(replica_plan((), 0, ids.device), ids)
            service.executions[key] = executor, plan
            service.pending_rows[key] = ((key.layer,), None, (torch.bfloat16,)*2)
            pairs = torch.full((8, 2), -1, dtype=torch.int32)
            pairs[0, 0], pairs[2, 0], pairs[4, 0] = 3, 1, 1
            service.peer_slots[key] = pairs
        service._submit_manifest()
        control = service.manifest
        with patch.object(torch.npu, "stream", return_value=nullcontext()), patch.object(
                control, "wait", wraps=control.wait) as join:
            service.admit_backward(service.trace[-1])
            service.admit_backward(service.trace[-1])
            join.assert_called_once()
            self.assertEqual(service.resources.exchange_mxfp8_axis.call_count, 2)
            self.assertEqual(list(service.pending_rows), service.trace[:1])
            self.assertEqual(list(service.backward_weights), service.trace[:0:-1])
            for _, plan in service.executions.values():
                self.assertEqual(plan.weight_send, [0, 0, 1, 0, 1, 0, 0, 0])
                self.assertEqual(plan.send_slots, (1, 1))
                self.assertEqual(plan.weight_recv, [0, 1, 0, 0, 0, 0, 0, 0])

    def test_mixed_fields_keep_wire_order_and_local_padding(self):
        from hyper_parallel.distributed.expert_parallel.moonep.peer_weights import PeerWeights
        from hyper_parallel.distributed.expert_parallel.moonep.routing.bounded import manifest_plan

        peer = object.__new__(PeerWeights)
        peer.home, peer.rank, peer.width = 2, 1, 12
        peer.table = torch.full((12, 16), 255, dtype=torch.uint8)
        peer.edges = ((True, True, False), (False, True, True), (False, True, True))
        payload = torch.arange(6 * 12, dtype=torch.uint8).view(6, 12)
        homes = (payload[2:4, :8].contiguous().view(torch.int16), payload[2:4, 8:].contiguous())
        plan = manifest_plan([[-1]*3, [0, 5, -1], [-1]*3], 1, 2)
        for offset in (0, 2):
            peer.table[4 + offset, :12] = payload[2]
            peer.table[9 + offset, :12] = payload[5]

            def exchange(executor, wire, packed, received):
                self.assertEqual(wire.weight_recv, [1, 0, 0])
                self.assertEqual(packed.numel(), 0)
                return SimpleNamespace(wait=lambda: received.copy_(payload[:1]))

            with patch.object(ep, "_exchange_mxfp8_rows", side_effect=exchange):
                a, b = peer.read_mixed(SimpleNamespace(replica_capacity=3), homes, plan, (offset, [8, 4]))
            self.assertTrue(torch.equal(torch.cat((a.view(torch.uint8), b), 1), payload[[2, 3, 0, 5, 2]]))

    def test_block_gather_writes_final_contiguous_fields(self):
        from hyper_parallel.distributed.expert_parallel.moonep.peer_weights import PeerWeights

        for ranks, home, guests in ((4, 4, [14, 3, -1, -1]), (8, 2, [13, -1]), (3, 2, [5, 1])):
            peer = object.__new__(PeerWeights)
            peer.device = torch.device("cpu")
            peer.home, peer.rank, peer.bank = home, 1, 0
            widths = (4096 * 6, 4096, 4096 * 3, 4096)
            peer.width, peer.pitch = sum(widths), 16 * 4096
            peer.table = torch.full((2 * ranks * home, peer.pitch), 255, dtype=torch.uint8)
            for step in range(3):
                fields = [torch.randint(0, 255, (ranks * home, width), dtype=torch.uint8) for width in widths]
                fields[0] = fields[0].view(torch.float8_e4m3fn).reshape(ranks * home, 6, 4096)
                fields[1] = fields[1].view(torch.int16)
                fields[2] = fields[2].reshape(ranks * home, 3, 4096)
                for rank in range(ranks):
                    peer.rank, peer.bank = rank, step % 2
                    local = [x[rank * home:(rank + 1) * home] for x in fields]
                    publication = peer.publish(local, route_fence=True)
                peer.rank = 1
                local = [x[home:2 * home] for x in fields]
                ids = list(range(home, 2 * home)) + [x if x >= 0 else home for x in guests]
                with patch.object(peer, "_assemble", side_effect=AssertionError("unexpected guest scratch")):
                    actual = peer.read(local, torch.tensor(guests, dtype=torch.int32), publication)
                for a, x in zip(actual, fields):
                    self.assertTrue(a.is_contiguous())
                    self.assertEqual(a.dtype, x.dtype)
                    self.assertTrue(torch.equal(a.view(torch.uint8), x.view(torch.uint8)[ids]))
                self.assertEqual(len({x.untyped_storage().data_ptr() for x in actual}), 1)

    def test_column_publications_alternate_and_skip_remote_empty_slots(self):
        from hyper_parallel.distributed.expert_parallel.moonep.peer_weights import PeerWeights
        peers = object.__new__(PeerWeights)
        peers.home = 2
        peers.bank, peers.pitch, peers.width = 0, 16, 10
        peers.signal, peers.group = torch.zeros(1), object()
        peers.table = torch.full((32, 16), 255, dtype=torch.uint8)
        for i in range(3):
            for rank in range(8):
                peers.rank = rank
                peers.bank = i % 2
                ids = torch.tensor([2*rank, 2*rank+1], dtype=torch.uint8)
                home = tuple((ids + i*50 + j*20)[:, None].expand(2, width).contiguous()
                             for j, width in enumerate((4, 1, 4, 1)))
                with patch("torch.distributed.all_reduce") as fence:
                    publication = peers.publish(home)
                    fence.assert_called_once_with(peers.signal, group=peers.group)
                self.assertEqual(publication[0], 2*(i % 2))
                self.assertEqual(peers.bank, (i+1) % 2)
            for guest, expected in [([1, 6], [14, 15, 1, 6]), ([0, -1], [14, 15, 0, 14])]:
                values = peers.read(home, torch.tensor(guest, dtype=torch.int32), publication)
                for j, value in enumerate(values):
                    ref = torch.tensor(expected, dtype=torch.uint8) + i*50 + j*20
                    self.assertTrue(torch.equal(value, ref[:, None].expand_as(value)))

    def test_failed_manifest_cannot_publish_splits(self):
        service = object.__new__(MoonEPExecutionService)
        service.manifest_group = None
        key = ExecutionKey(0, 1, 0)
        service.executions = {key: (SimpleNamespace(rank=0, home_count=2, owner=None), None)}
        for invalid in (-2, 0, 16):
            with self.subTest(invalid=invalid):
                slots = torch.full((8, 2), -1, dtype=torch.int32)
                slots[0, 0] = invalid
                service.peer_slots = {key: slots}
                service.manifest = None
                with self.assertRaisesRegex(RuntimeError, "manifest"):
                    service._resolve_manifest()
                self.assertIsNone(service.executions[key][1])

    def test_tiled_read_preserves_bytes_across_fields_banks_and_padding(self):
        from hyper_parallel.distributed.expert_parallel.moonep.peer_weights import PeerWeights
        owner = object.__new__(PeerWeights)
        owner.device, owner.rank, owner.home = torch.device("cpu"), 1, 3
        owner.BLOCK_BYTES, owner.width, owner.pitch = 8, 29, 32
        owner.table = torch.arange(3*6*32).byte().reshape(18, 32)
        homes = tuple(torch.full((3, width), i, dtype=torch.uint8)
                      for i, width in enumerate([7, 3, 18, 1]))
        indices = torch.tensor([1, 8, -1], dtype=torch.int32)
        for offset in (0, 3):
            actual = owner.read(homes, indices, (offset, [7, 3, 18, 1]))
            rows = torch.cat(actual, 1)
            self.assertTrue(torch.equal(rows[:3], torch.cat(homes, 1)))
            self.assertTrue(torch.equal(rows[3:], owner.table[torch.tensor([1, 14, 6])+offset, :29]))

    def test_manifest_uses_independent_partner_and_actual_plane_order(self):
        from hyper_parallel.distributed.expert_parallel.moonep.gradient_exchange import AllToAllExpertGradientExchange
        from hyper_parallel.distributed.expert_parallel.moonep.routing.bounded import manifest_plan
        plane = object.__new__(AllToAllExpertGradientExchange)
        plane.peers = ((1, 1), (0, 0), (2, 0), (2, 1), (0, 1), (1, 0))
        plane.shard = 1
        local = [[4, -1], [0, 2], [1, -1]]
        partner = [[6, -1], [2, -1], [0, 1]]
        plan = manifest_plan(local, 0, 3, plane, partner)
        self.assertEqual(plan.direct_gradient_receive_rows, ((0, 2), (), (0, 1), (1,), (), (2,)))
        with self.assertRaisesRegex(RuntimeError, "manifest"):
            manifest_plan(local, 0, 3, plane, [partner[0], [1, 0], partner[2]])


class TestRouterOverlap(unittest.TestCase):
    def test_final_indices_precede_auxiliary_work(self):
        from hyper_parallel.components.modules.moe.router import GateModule
        order = []
        gate = SimpleNamespace(fix_router=False, training=False,
                               _moonep_on_selected=lambda x: order.append(("route", x)),
                               _apply_router_training=lambda *a, **kw: order.append(("aux", a[3])))
        ids = torch.tensor([[1, 0]])
        _, actual = GateModule._finish_routing(gate, None, None, None, ids, None, None, None, None)
        self.assertEqual([k for k, _ in order], ["route", "aux"])
        self.assertIs(actual, order[0][1])
        self.assertIs(actual, order[1][1])

    def test_replay_mixed_and_missing_home_do_not_publish(self):
        service = object.__new__(MoonEPExecutionService)
        service.peer_weights = Mock(mixed=False)
        service.policy = SimpleNamespace(closed=False, poisoned=False)
        service.forward_prefetch = {}
        service.trace = []
        binding = SimpleNamespace(layer=3)
        ids = torch.tensor([[1, 0]])
        service.on_selected(binding, ids)
        service.forward_prefetch[3] = object()
        service.trace.append(binding)
        service.on_selected(binding, ids)
        service.trace.clear()
        service.peer_weights.mixed = True
        service.on_selected(binding, ids)
        service.peer_weights.publish.assert_not_called()

    def test_prefetched_read_is_consumed_once(self):
        from hyper_parallel.distributed.expert_parallel.moonep import runtime

        service = object.__new__(MoonEPExecutionService)
        service.peer_weights = Mock(mixed=False)
        service.peer_initialized = True
        service.policy = SimpleNamespace(closed=False, poisoned=False)
        lease = SimpleNamespace(quantized_home=((1, 2, 3, 4), None, None, None), slot=SimpleNamespace())
        service.forward_prefetch = {0: lease}
        service.empty_replica = object()
        service.megamoe = Mock()
        service.peer_slots = {}
        service.early_read = service.staged_publication = None
        service.trace = []
        service.executors = [0, 1]
        service.resources = Mock()
        service.device_planner = object()
        service.home_ids = service.priority = None
        binding = SimpleNamespace(layer=0, rank=0, top_k=2, cache_backward_weights=False)
        ids = torch.tensor([[1, 0]])
        slots = torch.tensor([[-1], [-1]])
        route = (slots, None, torch.tensor(True), None)
        consumer = Mock()
        with patch.object(torch.npu, "current_stream", return_value=consumer), patch.object(
                torch.npu, "stream", return_value=nullcontext()), patch.object(
                torch.Tensor, "record_stream"), patch.object(runtime, "device_k64", return_value=route) as vote, patch.object(
                runtime, "device_ids", return_value=ids.clone()) as render:
            service.on_selected(binding, ids)
            consumer.wait_event.assert_not_called()
            service.peer_weights.read.assert_called_once()
            service._bind_peer(binding, 0, ids.view(-1, 2))
            self.assertIsNone(service.early_read)
            consumer.wait_event.assert_called_once_with(lease.slot.home_layout_read_done)
            service.peer_weights.publish.assert_called_once()
            service.peer_weights.read.assert_called_once()
            vote.assert_called_once()
            render.assert_called_once()
            self.assertTrue(torch.equal(service.peer_slots[0], slots))


class TestReadinessScheduling(unittest.TestCase):
    def test_worker_error_poisoned_before_consumer(self):
        from concurrent.futures import Future

        service = object.__new__(MoonEPExecutionService)
        service.policy = SimpleNamespace(poisoned=False)
        service.peer_initialized = True
        service.resources = Mock()
        service.forward_prefetch = {0: SimpleNamespace(quantized_home=((), None, None, None))}
        failed = Future()
        failed.set_exception(RuntimeError("failed route"))
        ids = torch.tensor([[0]])
        service.early_read = (0, ids, ids._version, failed)
        with self.assertRaisesRegex(RuntimeError, "failed route"):
            service._bind_peer(SimpleNamespace(layer=0), 0, ids)
        self.assertTrue(service.policy.poisoned)
        self.assertIsNone(service.early_read)

    def test_replay_priority_needs_checkpoint_and_live_lease(self):
        key = ExecutionKey(1, 2, 3)
        lease = SimpleNamespace(consumed=False)
        service = SimpleNamespace(trace=[key], policy=SimpleNamespace(closed=False, poisoned=False),
                                  executions={key: (object(), object())}, checkpointed=set(),
                                  weight_leases={key: lease}, version=3, resources=Mock())
        issue = MoonEPExecutionService.prefetch_replay_before_return
        issue(service)
        service.checkpointed.add(key)
        issue(service)
        lease.consumed = True
        issue(service)
        service.resources.prefetch_mxfp8_axis.assert_called_once_with(*service.executions[key], lease, backward=False)
