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
"""Observe actual Function stage order, saved tensors and failure boundaries."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from hyper_parallel.distributed.expert_parallel.moonep import expert_autograd_functions as functions
from hyper_parallel.distributed.expert_parallel.moonep.execution_lifecycle import ExecutionKey


from tests.common.mark_utils import arg_mark

class _Context:
    """Expose saved-tensor access so checkpoint failures occur at the actual unpack."""

    def __init__(self, events, service, key, tensor):
        self.events, self.runtime, self.key = events, service, key
        self.shapes = tensor.shape, tensor.shape
        self.input_shape = self.score_shape = tensor.shape
        self.score_dtype = tensor.dtype
        self.tokens, self.group_metadata = tensor.shape[0], object()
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
    extension = SimpleNamespace(publish_expert_gradients=action('publish'))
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
        resolve_home_weight_gradient_delivery=action('resolve_G', (tensor, tensor) if megakernel else (None, None)),
        combine_input_and_score_gradients=action('combine_dX', (tensor, tensor)),
        select_weight_gradient_delivery=action('select_G', (tensor, tensor)),
    )
    service = SimpleNamespace(
        controlled_backward=megakernel,
        policy=SimpleNamespace(begin_backward_execution=action('begin_backward'), poisoned=False),
        executions={key: (binding, plan)},
        stages=[operations if megakernel else (operations, operations, operations)],
        acquire_expert_weight_views=action('acquire', ('W1', 'W2')),
        release_expert_weight_lease=action('release'),
        complete_expert_execution=action('complete'),
        prepare_next_weights_after_backward=action('prefetch'),
        prepare_backward_weight_access=action('restore'),
    )

    def compute(*_args, **kwargs):
        events.append('compute_B')
        kwargs['submit_input_gradients_to_source'](object())
        if megakernel:
            kwargs['submit_replica_gradient_payload'](object())
        else:
            kwargs['publish_home_gradient_delivery']((tensor, tensor), 'remote')
        return object()

    operations.compute_expert_gradients = Mock(side_effect=compute)
    ctx = _Context(events, service, key, tensor)
    function = functions.MegakernelExpertFunction if megakernel else functions.DenseExpertFunction
    return events, service, operations, tensor, extension, ctx, function


def _forward(function, ctx, service, tensor):
    if function is functions.MegakernelExpertFunction:
        return function.forward(ctx, tensor, tensor, tensor, tensor, ctx.key, service)
    return function.forward(ctx, tensor, tensor, tensor, ctx.key, service, tensor)


class TestExpertAutogradFunctions(unittest.TestCase):
    """Concrete Functions preserve each backend's different ownership points."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_dense_and_megakernel_forward_milestones(self):
        """Feature: Direct expert Functions.
        Description: Execute dense NF and Megakernel forwards with observable stage leaves.
        Expectation: Each preserves its original acquire, save and release order.
        """
        for mega in (False, True):
            with self.subTest(megakernel=mega):
                events, service, _, tensor, _, ctx, function = _phase_fixture(mega)
                with patch.object(functions, 'is_replaying', return_value=False):
                    torch.testing.assert_close(_forward(function, ctx, service, tensor), tensor)
                expected = (
                    ['acquire', 'prepare_F', 'dispatch_X', 'compute_F', 'return_Y', 'combine_Y', 'save', 'release']
                    if mega
                    else ['prepare_F', 'dispatch_X', 'acquire', 'compute_F', 'save', 'release', 'return_Y', 'combine_Y']
                )
                self.assertEqual(events, expected)
                self.assertEqual(len(ctx._saved), 5)
                service.complete_expert_execution.assert_not_called()
                service.prepare_next_weights_after_backward.assert_not_called()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_replay_saves_without_function_local_lease_release(self):
        """Feature: Checkpoint replay lease ownership.
        Description: Run each forward Function during replay.
        Expectation: Activations are saved while the replay controller retains lease ownership.
        """
        for mega in (False, True):
            events, service, _, tensor, _, ctx, function = _phase_fixture(mega)
            with patch.object(functions, 'is_replaying', return_value=True):
                _forward(function, ctx, service, tensor)
            self.assertEqual(events.count('save'), 1)
            service.release_expert_weight_lease.assert_not_called()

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
                'prepare_B',
                'dispatch_dY',
                'compute_B',
                'submit_dX',
            ]
            expected += (
                ['submit_G', 'combine_dX', 'release', 'complete', 'select_G', 'publish', 'prefetch']
                if mega
                else ['publish', 'resolve_G', 'release', 'combine_dX', 'complete', 'prefetch']
            )
            self.assertEqual(events, expected)
            self.assertEqual(len(result), 6)
            self.assertEqual(result[2:4] if mega else result[1:3], (None, None))
            extension.publish_expert_gradients.assert_called_once()
            service.release_expert_weight_lease.assert_called_once_with(ctx.key)
            service.complete_expert_execution.assert_called_once_with(ctx.key)
            if mega:
                self.assertIsNone(ctx.group_metadata)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_accumulated_megakernel_delivery_has_no_home_autograd_pair(self):
        """Feature: Accumulated Megakernel gradients.
        Description: Complete backward using module-owned accumulation buffers.
        Expectation: Publication and the autograd return omit duplicate home gradient tensors.
        """
        _, service, operations, tensor, extension, ctx, function = _phase_fixture(True)
        operations.prepare_backward_operands.side_effect = None
        operations.prepare_backward_operands.return_value = SimpleNamespace(gradient=SimpleNamespace(accumulated=True, outputs=(tensor, tensor)))
        operations.select_weight_gradient_delivery.side_effect = None
        operations.select_weight_gradient_delivery.return_value = None
        result = function.backward(ctx, tensor)
        extension.publish_expert_gradients.assert_called_once_with(None, operations.prepare_backward_operands.return_value.gradient)
        self.assertEqual(result[2:4], (None, None))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_megakernel_admission_failure_precedes_poison_scope(self):
        """Feature: Megakernel failure boundaries.
        Description: Reject backward admission before saved activations are unpacked.
        Expectation: The error propagates without poisoning the runtime or loading activations.
        """
        events, service, _, tensor, _, ctx, function = _phase_fixture(True)
        service.policy.begin_backward_execution.side_effect = ValueError('admission')
        with self.assertRaisesRegex(ValueError, 'admission'):
            function.backward(ctx, tensor)
        self.assertFalse(service.policy.poisoned)
        self.assertNotIn('load', events)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_megakernel_checkpoint_unpack_failure_poisons_without_completion(self):
        """Feature: Megakernel checkpoint failures.
        Description: Fail while backward unpacks checkpoint activations.
        Expectation: The runtime is poisoned without releasing or falsely completing the execution.
        """
        _, service, _, tensor, _, ctx, function = _phase_fixture(True)
        ctx.unpack_error = ValueError('checkpoint replay')
        with self.assertRaisesRegex(ValueError, 'checkpoint replay'):
            function.backward(ctx, tensor)
        self.assertTrue(service.policy.poisoned)
        service.complete_expert_execution.assert_not_called()
        service.release_expert_weight_lease.assert_not_called()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_forward_lookup_failure_is_outside_megakernel_poison_scope(self):
        """Feature: Megakernel forward admission.
        Description: Request a forward execution absent from the plan ledger.
        Expectation: Lookup fails before acquiring weights or entering the poison scope.
        """
        _, service, _, tensor, _, ctx, function = _phase_fixture(True)
        service.executions.clear()
        with self.assertRaises(KeyError):
            _forward(function, ctx, service, tensor)
        self.assertFalse(service.policy.poisoned)
        service.acquire_expert_weight_views.assert_not_called()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_forward_failure_has_no_finally_release(self):
        """Feature: Expert forward failure ownership.
        Description: Inject failures at dispatch, compute, save and output return.
        Expectation: No unconditional finally-release changes the backend's original ownership boundary.
        """
        for mega in (False, True):
            for phase in ('dispatch', 'compute', 'save', 'return'):
                with self.subTest(megakernel=mega, phase=phase):
                    _, service, operations, tensor, _, ctx, function = _phase_fixture(mega)
                    failure = ValueError('injected phase failure')
                    if phase == 'save':
                        ctx.save_error = failure
                    else:
                        method = {
                            'dispatch': 'dispatch_forward_tokens',
                            'compute': 'compute_forward_experts',
                            'return': 'return_forward_outputs_to_source',
                        }[phase]
                        getattr(operations, method).side_effect = failure
                    with patch.object(functions, 'is_replaying', return_value=False):
                        with self.assertRaisesRegex(ValueError, 'injected phase'):
                            _forward(function, ctx, service, tensor)
                    self.assertEqual(service.policy.poisoned, mega)
                    self.assertEqual(
                        service.release_expert_weight_lease.call_count, int(not mega and phase == 'return')
                    )
                    service.complete_expert_execution.assert_not_called()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_standalone_delivery_retains_real_gradient_pair(self):
        """Feature: Standalone expert gradients.
        Description: Publish gradients without a module-owned FSDP completion provider.
        Expectation: The actual home gradient pair remains the autograd delivery value.
        """
        home = torch.ones(2), torch.zeros(2)
        self.assertIs(functions.publish_parameter_gradient_delivery(SimpleNamespace(gradient_owner=None), home), home)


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
                        values = tuple(torch.ones_like(tensor) for _ in range(7 if dedup else 5))
                        self.storage_refs = tuple(StorageWeakRef(value.untyped_storage()) for value in values)
                        return values

                    def maybe_clear_saved_tensors(self):
                        pass

                ctx = UnpackedContext(events, service, next(iter(service.executions)), tensor)
                ctx.transport_dtype, ctx.weighted = tensor.dtype, False
                def prepare(_plan, decoded, _gradient, _weights):
                    return decoded
                operations.prepare_backward_operands = prepare
                def compute(_plan, decoded, _incoming, _weights, **kwargs):
                    # These assignments are the actual stage's ownership-release contract.
                    decoded.preact = None
                    self.assertTrue(ctx.storage_refs[1].expired(), 'Function kept a second preactivation alias')
                    if dedup:
                        decoded.values = decoded.probabilities = None
                        self.assertTrue(ctx.storage_refs[4].expired(), 'Function kept dedup output cache alive')
                        self.assertTrue(ctx.storage_refs[5].expired(), 'Function kept dedup probabilities alive')
                    kwargs['submit_input_gradients_to_source'](object())
                    kwargs['publish_home_gradient_delivery']((tensor, tensor), 'remote')
                    return object()
                operations.compute_expert_gradients = compute
                function = functions.DedupExpertFunction if dedup else functions.DenseExpertFunction
                result = function.backward(ctx, tensor)
                self.assertEqual(len(result), 6)
