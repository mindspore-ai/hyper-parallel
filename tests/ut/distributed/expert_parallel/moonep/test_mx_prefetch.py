# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Replica axis prefetch must not change the BF16 path or resubmit a replayed axis."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_parallel.distributed.expert_parallel.moonep import expert_parameters as ep
from hyper_parallel.distributed.expert_parallel.moonep.lifecycle import ExecutionKey
from hyper_parallel.distributed.expert_parallel.moonep.runtime import MoonEPExecutionService


class TestReplicaPrefetch(unittest.TestCase):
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
            self.assertEqual((mx.initial_token_capacity, mx.initial_receive_capacity), (4096, 24576))
            executor.precision = "bf16"
            executor.device_route_token_bound = None
            executor.initial_token_capacity = 2048
            executor.initial_receive_capacity = 12288
            managed.MegaMoeExecution(executor)
            bf16 = engine.call_args.kwargs["tuning_options"]
            self.assertEqual((bf16.route_mode, bf16.device_route_token_bound), ("exact", None))
            self.assertEqual((bf16.initial_token_capacity, bf16.initial_receive_capacity), (2048, 12288))
