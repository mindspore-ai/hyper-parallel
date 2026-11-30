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
"""Delivery stream ownership and the no-reduce-scatter fence counterexample."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from hyper_parallel.core.fully_shard.hsdp_param import HSDPParamV2, ReduceScatterCommCtx
from hyper_parallel.core.fully_shard.hsdp_scheduler import HSDPSchedulerV2
from hyper_parallel.distributed.expert_parallel.moonep.gradient_delivery import _GradientDelivery
from tests.common.moonep.hook_owner import make_module_hook_owner


class TestGradientDeliveryStream(TestCase):
    """A stream context preserves native ordering and joins before gradient use."""

    def test_native_post_backward_runs_inside_optional_context(self):
        events = []

        @contextmanager
        def context():
            events.append('enter')
            try:
                yield
            finally:
                events.append('exit')

        scheduler = object.__new__(HSDPSchedulerV2)
        scheduler.hsdp_state = SimpleNamespace(module_name='unit', hsdp_params=[],
                                             post_backward=lambda: events.append('native'))
        scheduler.scheduler_ctx = SimpleNamespace(defer_grad_finalize=False)
        scheduler._module_pre_reduce_hook = None
        scheduler._pre_reduce_hook = lambda state: context()
        scheduler._fsdp_group_post_pending = None
        scheduler._hsdp_backward_hook(None, None, None)
        self.assertEqual(events, ['enter', 'native', 'exit'])
        scheduler.hsdp_state.post_backward = Mock(side_effect=ValueError('native failure'))
        with self.assertRaisesRegex(ValueError, 'native failure'):
            scheduler._hsdp_backward_hook(None, None, None)
        self.assertEqual(events[-2:], ['enter', 'exit'])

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

        domain = SimpleNamespace(stream=communication, complete_gradients=merge)
        runtime = SimpleNamespace(resources=SimpleNamespace(gradient_domain=domain), statistics={'gradient_waits': 0})
        owner = make_module_hook_owner(SimpleNamespace(), runtime)
        owner.execution_backend = 'megakernel_managed'
        owner._moonep_gradient_pending = [_GradientDelivery(None, packet, produced)]
        event = Mock()

        @contextmanager
        def stream_context(stream):
            previous, active[0] = active[0], stream
            try:
                yield
            finally:
                active[0] = previous

        backend = SimpleNamespace(stream=stream_context, Event=lambda: event)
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
