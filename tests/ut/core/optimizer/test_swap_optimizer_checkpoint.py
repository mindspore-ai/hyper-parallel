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
"""Checkpoint schema and DCP resume tests for swap optimizers."""

import tempfile
import unittest

import torch
import torch.distributed.checkpoint as dcp

from hyper_parallel.core.optimizer import SwapOptimizerConfig, swap_optimizer
from hyper_parallel.core.optimizer.adamw import AdamW as NewAdamW
from hyper_parallel.core.optimizer.muon import Muon


class TestSwapOptimizerCheckpoint(unittest.TestCase):
    """Validate complete exports without eager optimizer-state initialization."""

    def test_fresh_state_dict_completes_each_family_without_live_state(self):
        """DCP targets include every state, regardless of swap selection or size."""
        for optimizer_cls in (torch.optim.Adam, torch.optim.AdamW, NewAdamW, Muon):
            for packed in (False, True):
                with self.subTest(optimizer=optimizer_cls, packed=packed):
                    self._check_fresh_export(optimizer_cls, packed)

    def _check_fresh_export(self, optimizer_cls, packed):
        """Check each group schema without changing lazy live state."""
        params = [
            torch.nn.Parameter(torch.ones(4, 4)),
            torch.nn.Parameter(torch.ones(2, 2, dtype=torch.float64)),
        ]
        groups = [{"params": [param]} for param in params]
        state_keys = ("momentum_buffer",) if optimizer_cls is Muon else ("exp_avg",)
        if optimizer_cls is not Muon:
            groups[1]["amsgrad"] = True
        optimizer = optimizer_cls(groups, lr=0.01)
        wrapped = swap_optimizer(optimizer, SwapOptimizerConfig(
            packed_swap=packed, min_numel=8, state_keys=state_keys,
        ))
        group_steps = [group.get("step") for group in optimizer.param_groups]

        saved = wrapped.state_dict()

        self.assertFalse(optimizer.state)
        self.assertFalse(tuple(wrapped.adapter.all_slots()))
        self.assertEqual([group.get("step") for group in optimizer.param_groups], group_steps)
        for param, group in zip(params, saved["param_groups"]):
            if optimizer_cls in (NewAdamW, Muon):
                self.assertEqual(group["step"], 0)
            state = saved["state"][group["params"][0]]
            keys = {"momentum_buffer"} if optimizer_cls is Muon else {"exp_avg", "exp_avg_sq"}
            if group.get("amsgrad", False):
                keys.add("max_exp_avg_sq")
            if optimizer_cls in (torch.optim.Adam, torch.optim.AdamW):
                keys.add("step")
            self.assertEqual(set(state), keys)
            for key, value in state.items():
                self.assertEqual(value.device.type, "cpu")
                self.assertEqual(value.shape, torch.Size([]) if key == "step" else param.shape)
                self.assertEqual(value.dtype, torch.float32 if key == "step" else param.dtype)
                self.assertEqual(torch.count_nonzero(value).item(), 0)
        saved["state"][0][state_keys[0]].fill_(7)
        self.assertEqual(torch.count_nonzero(wrapped.state_dict()["state"][0][state_keys[0]]).item(), 0)

    def test_export_preserves_existing_states_and_fills_only_unused_parameters(self):
        """Completing an export leaves initialized moments and live lazy state intact."""
        params = [torch.nn.Parameter(torch.ones(8)), torch.nn.Parameter(torch.ones(4))]
        optimizer = torch.optim.AdamW(params, lr=0.01)
        values = torch.arange(1, 9, dtype=torch.float32)
        original = {"step": torch.tensor(1.0), "exp_avg": values, "exp_avg_sq": values.square()}
        optimizer.state[params[0]] = original
        wrapped = swap_optimizer(optimizer, SwapOptimizerConfig(state_keys=("exp_avg",)))
        slots = tuple(wrapped.adapter.all_slots())

        saved = wrapped.state_dict()

        self.assertEqual(set(optimizer.state), {params[0]})
        self.assertEqual(tuple(wrapped.adapter.all_slots()), slots)
        for key, value in original.items():
            torch.testing.assert_close(saved["state"][0][key], value, rtol=0, atol=0)
            self.assertEqual(torch.count_nonzero(saved["state"][1][key]).item(), 0)

    def test_dcp_load_into_fresh_optimizer_preserves_next_update(self):
        """A real DCP roundtrip restores moments and counters before the next step."""
        for optimizer_cls in (torch.optim.AdamW, NewAdamW, Muon):
            for packed in (False, True):
                for steps in (0, 2):
                    with self.subTest(optimizer=optimizer_cls, packed=packed, steps=steps):
                        self._check_dcp_resume(optimizer_cls, packed, steps)

    def _check_dcp_resume(self, optimizer_cls, packed, steps):
        """Compare restored state and the next update against an uninterrupted run."""
        params = [torch.nn.Parameter(torch.ones(4, 4)), torch.nn.Parameter(torch.ones(2, 2))]
        options = {} if optimizer_cls is Muon else {"amsgrad": True}
        state_keys = None if optimizer_cls is Muon else ("exp_avg",)
        config = SwapOptimizerConfig(packed_swap=packed, min_numel=8, state_keys=state_keys)
        wrapped = swap_optimizer(optimizer_cls(params, lr=0.03, **options), config)
        for step in range(steps):
            params[0].grad = torch.full_like(params[0], 0.25 + step)
            wrapped.step()
            wrapped.zero_grad()
        expected = wrapped.state_dict()
        self.assertNotIn(params[1], wrapped.state)
        restored_params = [torch.nn.Parameter(param.detach().clone()) for param in params]
        restored = swap_optimizer(optimizer_cls(restored_params, lr=0.03, **options), config)

        with tempfile.TemporaryDirectory() as checkpoint_dir:
            dcp.save({"optimizer": wrapped}, checkpoint_id=checkpoint_dir, no_dist=True)
            dcp.load({"optimizer": restored}, checkpoint_id=checkpoint_dir, no_dist=True)

        actual = restored.state_dict()
        self.assertEqual(actual["param_groups"], expected["param_groups"])
        for param_id, state in expected["state"].items():
            self.assertEqual(set(actual["state"][param_id]), set(state))
            for key, value in state.items():
                torch.testing.assert_close(actual["state"][param_id][key], value, rtol=0, atol=0)
        for param, restored_param in zip(params, restored_params):
            param.grad = torch.full_like(param, 0.75)
            restored_param.grad = param.grad.clone()
        wrapped.step()
        restored.step()
        for param, restored_param in zip(params, restored_params):
            torch.testing.assert_close(param, restored_param, rtol=0, atol=0)
