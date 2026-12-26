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
"""Recovery cleanup preserves parameters and clears each shard scheduler once."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_parallel.high_availability.model_recovery import ModelRecoveryAdapter
from hyper_parallel.core.fully_shard.utils import CPUOffloadPolicy


class TestModelRecoveryAdapter(unittest.TestCase):
    """Exercise shard cleanup without distributed setup or accelerator hardware."""

    def test_repeated_cleanup_deduplicates_schedulers_and_preserves_parameters(self):
        """Clear each shared scheduler once while preserving parameter identities."""
        module = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        first = SimpleNamespace(
            hsdp_state=SimpleNamespace(offload_policy=None, hsdp_params=[], reshard_after_backward=True),
            abort_iter_state=Mock(),
        )
        second = SimpleNamespace(
            hsdp_state=SimpleNamespace(offload_policy=None, hsdp_params=[], reshard_after_backward=True),
            abort_iter_state=Mock(),
        )
        module.hsdp_scheduler = module[0].hsdp_scheduler = first
        module[1].hsdp_scheduler = second
        parameters = list(module.parameters())
        adapter = ModelRecoveryAdapter(module)
        for _ in range(2):
            adapter.abort_iteration()
            for expected, actual in zip(parameters, module.parameters()):
                self.assertIs(actual, expected)
        self.assertEqual(first.abort_iter_state.call_count, 2)
        self.assertEqual(second.abort_iter_state.call_count, 2)

    def test_retained_full_parameters_use_scheduler_cleanup(self) -> None:
        """Recovery delegates interrupted accumulation to the fully_shard scheduler."""
        module = torch.nn.Linear(4, 4)
        scheduler = SimpleNamespace(
            hsdp_state=SimpleNamespace(offload_policy=None, hsdp_params=[module.weight], reshard_after_backward=False),
            abort_iter_state=Mock(),
        )
        module.hsdp_scheduler = scheduler
        ModelRecoveryAdapter(module).abort_iteration()
        scheduler.abort_iter_state.assert_called_once_with()

    def test_activation_reset_is_separate_from_stopped_device_cleanup(self) -> None:
        """Feature: Reset activation swap only after device restart.

        Description: Bind a model with a registered swap group and run both cleanup phases.
        Expectation: Abort does not query swap events; the post-restart phase resets the model's swap modules.
        """
        module = torch.nn.Linear(4, 4)
        module._swap_group_name = "attention"
        adapter = ModelRecoveryAdapter(module)
        with patch("hyper_parallel.high_availability.model_recovery.SwapManager") as manager:
            adapter.abort_iteration()
            manager.assert_not_called()
            adapter.reset_after_device_restart(Mock())
        manager.return_value.reset_after_device_restart.assert_called_once_with([module])

    def test_model_without_activation_swap_does_not_initialize_swap_manager(self) -> None:
        """Feature: Ordinary recovery does not initialize activation-swap resources.

        Description: Run the post-restart phase on an unwrapped model.
        Expectation: No swap manager or device synchronization is introduced.
        """
        adapter = ModelRecoveryAdapter(torch.nn.Linear(4, 4, dtype=torch.float16))
        with patch("hyper_parallel.high_availability.model_recovery.SwapManager") as manager:
            adapter.reset_after_device_restart(Mock())
        manager.assert_not_called()

    def test_native_cpu_offload_fences_recovery_without_replacing_host_parameters(self) -> None:
        """Feature: Native HSDP CPU offload participates in recovery cleanup.

        Description: Bind a CPU-offloaded scheduler, abort, and fence after device restart.
        Expectation: Parameter storage stays on CPU, the fence runs once, and swap resources are not initialized.
        """
        module = torch.nn.Linear(4, 4)
        module.hsdp_scheduler = SimpleNamespace(
            hsdp_state=SimpleNamespace(
                offload_policy=CPUOffloadPolicy(pin_memory=False),
                hsdp_params=[],
                reshard_after_backward=True,
            ),
            abort_iter_state=Mock(),
        )
        parameter = module.weight
        storage = parameter.data_ptr()
        adapter = ModelRecoveryAdapter(module)
        fence = Mock()
        with patch("hyper_parallel.high_availability.model_recovery.SwapManager") as manager:
            adapter.abort_iteration()
            fence.assert_not_called()
            adapter.reset_after_device_restart(fence)
        module.hsdp_scheduler.abort_iter_state.assert_called_once_with()
        fence.assert_called_once_with()
        manager.assert_not_called()
        self.assertIs(module.weight, parameter)
        self.assertEqual(module.weight.data_ptr(), storage)
        self.assertEqual(module.weight.device.type, "cpu")

    def test_cpu_offload_reuses_activation_swap_fence(self) -> None:
        """Feature: Offload and activation swap share one post-restart device fence.

        Description: Bind both features and let the swap reset fence the device.
        Expectation: The adapter does not issue a second device synchronization.
        """
        module = torch.nn.Linear(4, 4)
        module._swap_group_name = "attention"
        module.hsdp_scheduler = SimpleNamespace(
            hsdp_state=SimpleNamespace(
                offload_policy=CPUOffloadPolicy(),
                hsdp_params=[],
                reshard_after_backward=True,
            ),
            abort_iter_state=Mock(),
        )
        adapter = ModelRecoveryAdapter(module)
        fence = Mock()
        with patch("hyper_parallel.high_availability.model_recovery.SwapManager") as manager:
            manager.return_value.reset_after_device_restart.side_effect = lambda modules: fence()
            adapter.reset_after_device_restart(fence)
        fence.assert_called_once_with()
