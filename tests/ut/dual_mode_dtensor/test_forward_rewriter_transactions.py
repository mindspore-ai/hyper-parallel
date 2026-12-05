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
"""Atomic forward installation must not register hidden model state."""

import unittest

import torch
from torch import nn

from hyper_parallel.distributed._builder.forward_rewriter import (
    _ForwardRewriteRequest, _MISSING, _commit_forward_rewrite, _prepare_inner_rewrite, _restore_attr,
)


class _RejectAttribute(nn.Linear):
    """Fail midway through an otherwise valid companion-state installation."""

    def __setattr__(self, name, value):
        if name == 'fail_install':
            raise ValueError('deliberate installation failure')
        super().__setattr__(name, value)


class TestForwardRewriteTransactions(unittest.TestCase):
    """Cover registration preflight and rollback for primary and secondary targets."""

    def test_registered_values_and_slots_are_rejected_before_writes(self) -> None:
        """Regression case.

        Feature: Preflight.
        Description: Try implicit registration.
        Expectation: No model-tree mutation.
        """
        for primary in (True, False):
            for kind in ('module', 'parameter', 'buffer', 'existing_slot', 'module_forward', 'registered_forward'):
                with self.subTest(primary=primary, kind=kind):
                    target = nn.Linear(2, 2)
                    executor = nn.Module()
                    executor.owner = target
                    value = {'module': executor, 'parameter': nn.Parameter(torch.ones(1)),
                             'buffer': nn.Buffer(torch.ones(1)), 'existing_slot': None,
                             'module_forward': True, 'registered_forward': True}[kind]
                    if kind == 'registered_forward':
                        target.forward = nn.Linear(2, 2)
                    original_keys = set(target.state_dict())
                    name = 'weight' if kind == 'existing_slot' else 'executor'
                    forward = executor if kind == 'module_forward' else target.forward
                    request = _ForwardRewriteRequest(target, forward, {'flag': True, name: value})
                    weight = target.weight
                    with self.assertRaises((ValueError, TypeError)):
                        if primary:
                            _prepare_inner_rewrite(target, lambda request=request: request, 'test')
                        else:
                            _commit_forward_rewrite(request)
                    self.assertIs(target.weight, weight)
                    self.assertFalse(hasattr(target, 'flag'))
                    self.assertNotIn('executor', target._modules)
                    self.assertEqual(set(target.state_dict()), original_keys)

    def test_failed_primary_restores_already_committed_secondary(self) -> None:
        """Regression case.

        Feature: Atomicity.
        Description: Fail after a secondary commits.
        Expectation: Restore both targets.
        """
        primary, secondary = _RejectAttribute(2, 2), nn.Linear(2, 2)
        primary.marker = 'original'
        requests = [
            _ForwardRewriteRequest(secondary, lambda value: value, {'flag': True}),
            _ForwardRewriteRequest(primary, lambda value: value,
                                   {'marker': 'changed', 'temporary': True, 'fail_install': True}),
        ]
        with self.assertRaisesRegex(ValueError, 'deliberate'):
            _prepare_inner_rewrite(primary, lambda: requests, 'test')
        self.assertEqual(primary.marker, 'original')
        self.assertFalse(hasattr(primary, 'temporary'))
        self.assertFalse(hasattr(secondary, 'flag'))
        self.assertNotIn('forward', vars(primary))
        self.assertNotIn('forward', vars(secondary))

    def test_direct_commit_rolls_back_and_restore_removes_registrations(self) -> None:
        """Regression case.

        Feature: Restore.
        Description: Exercise failed direct commits and registered state.
        Expectation: Clean tree.
        """
        target = _RejectAttribute(2, 2)
        request = _ForwardRewriteRequest(target, lambda value: value,
                                        {'temporary': True, 'fail_install': True})
        with self.assertRaisesRegex(ValueError, 'deliberate'):
            _commit_forward_rewrite(request)
        self.assertFalse(hasattr(target, 'temporary'))
        for value in (nn.Identity(), nn.Parameter(torch.ones(1)), nn.Buffer(torch.ones(1))):
            target.accidental = value
            _restore_attr(target, 'accidental', _MISSING)
            self.assertFalse(hasattr(target, 'accidental'))
            self.assertEqual(set(target.state_dict()), {'weight', 'bias'})
