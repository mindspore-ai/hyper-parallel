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
"""Trainer integration for native CPU affinity repair."""

import os
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hyper_parallel.core.host_affinity import parse_cpus
from hyper_parallel.trainer import base
from hyper_parallel.trainer.callbacks.cpu_affinity_callback import CpuAffinityCallback


class TrainerAffinityTest(unittest.TestCase):
    """Validate the trainer lifecycle without accelerator hardware."""

    def test_cpu_lists(self):
        self.assertEqual(parse_cpus("1-3,8"), {1, 2, 3, 8})
        for value in ("3-1", "-1", "1,,2"):
            with self.assertRaises(ValueError):
                parse_cpus(value)

    @patch.dict(os.environ, HP_AFFINITY_CONF="cpu,unknown")
    @patch.object(base, "initialize_distributed")
    @patch.object(base, "setup_logging")
    def test_invalid_affinity_before_distributed_setup(self, _setup_logging, initialize):
        with self.assertRaisesRegex(ValueError, "unknown"):
            base.BaseTrainer._setup(SimpleNamespace(config=SimpleNamespace(training=Mock())))
        initialize.assert_not_called()

    def test_trainer_registration(self):
        """Feature: Host affinity.
        Description: Configure native and memory-only Trainer runs.
        Expectation: Register CPU callbacks only for CPU policies.
        """
        trainer = SimpleNamespace(
            mesh=SimpleNamespace(dp_cp_mesh=None, sequence_parallel=False),
            model=object(),
            config=SimpleNamespace(
                checkpoint=SimpleNamespace(save_ckpt=True, save_hf_weights=False, restore_from=None),
                stress_detect=SimpleNamespace(op_stress_detect=SimpleNamespace(detection_interval=0)),
            ),
        )
        with ExitStack() as stack:
            for name in ("MoEMonitorCallback", "EnvironMeterCallback", "LoggingCallback", "EvaluateCallback",
                         "GarbageCollectionCallback", "ProfilerCallback", "CheckpointerCallback"):
                stack.enter_context(patch.object(base, name))
            stack.enter_context(patch.object(base, "get_device_type", return_value="npu"))
            stack.enter_context(patch.dict(os.environ, {"HP_CPU_AFFINITY": "auto"}, clear=True))
            base.BaseTrainer._init_callbacks(trainer)
            self.assertFalse(any(isinstance(cb, CpuAffinityCallback) for cb in trainer._callbacks))
            os.environ.update(HP_AFFINITY_CONF="cpu,memory", CPU_AFFINITY_CONF="1")
            base.BaseTrainer._init_callbacks(trainer)
            self.assertIsInstance(trainer._callbacks[-1], CpuAffinityCallback)
            self.assertIs(trainer.cpu_affinity_callback, trainer._callbacks[-1])
            with patch("hyper_parallel.trainer.callbacks.cpu_affinity_callback.NativeCpuAffinityRepair") as repair:
                trainer.cpu_affinity_callback.on_train_begin(None)
                repair.assert_called_once_with(os.getpid(), active_only=False, numa=True, l3=False)
                os.environ["HP_AFFINITY_CONF"] = "cpu:exclusive,memory"
                base.BaseTrainer._init_callbacks(trainer)
                trainer.cpu_affinity_callback.on_train_begin(None)
                repair.assert_called_with(os.getpid(), active_only=False, numa=True, l3=False)
            os.environ["CPU_AFFINITY_CONF"] = "2"
            with self.assertLogs("hyper_parallel.trainer.callbacks.cpu_affinity_callback", level="WARNING"):
                trainer.cpu_affinity_callback.on_train_begin(None)
            self.assertIsNone(trainer.cpu_affinity_callback._placement)
            os.environ["HP_AFFINITY_CONF"] = "memory"
            base.BaseTrainer._init_callbacks(trainer)
            self.assertFalse(any(isinstance(cb, CpuAffinityCallback) for cb in trainer._callbacks))

    @patch.dict(os.environ, CPU_AFFINITY_CONF="1")
    @patch("hyper_parallel.trainer.callbacks.cpu_affinity_callback.NativeCpuAffinityRepair")
    def test_callback_restart(self, manager):
        callback = CpuAffinityCallback(SimpleNamespace(mesh=None))
        callback.on_train_begin(None)
        callback.on_step_end(None, loss=1.0)
        manager.return_value.step.assert_called_once_with()
        callback.on_train_begin(None)
        callback.on_train_end(None)
        callback.close()
        self.assertEqual(manager.return_value.close.call_count, 2)

    def test_reject_removed_callback_modes(self):
        for mode in ("auto", "a5"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "Unsupported CPU repair mode"):
                CpuAffinityCallback(SimpleNamespace(mesh=None), mode=mode)
