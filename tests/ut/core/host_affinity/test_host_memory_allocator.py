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
"""Host allocation policy and device routing tests without accelerator hardware."""

import os
import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch

import torch

from hyper_parallel.core.activation_memory import _backend
from hyper_parallel.core.host_affinity import host_memory_affinity as affinity
from hyper_parallel.core.host_affinity import host_memory_allocator as allocator
from hyper_parallel.core.optimizer.swap_optimizer_base import PipelineSwapRuntime


class TestHostMemoryAllocator(unittest.TestCase):
    """Check that placement, page locking and first writes remain independent."""

    def test_affinity_and_locking_are_independent(self):
        """Feature: Host allocation.
        Description: Exercise all four combinations for flat buffers and mirrors.
        Expectation: Only memory selects the affinity scope and pin_memory reaches Torch unchanged.
        """
        source = torch.ones(2, 3)
        for policy in ("", "memory"):
            for pinned in (False, True):
                with self.subTest(policy=policy, pinned=pinned), patch.dict(
                    os.environ, HP_AFFINITY_CONF=policy
                ), patch.object(affinity, "_allocation_cpus", return_value={1}) as target, patch.object(
                    affinity, "_on_local_cpus"
                ) as scope, patch.object(torch, "empty") as flat, patch.object(torch, "empty_like") as mirror:
                    _backend.alloc_tensor_buffer(6, torch.float32, device="cpu", pin_memory=pinned)
                    _backend.empty_like(source, dtype=torch.float16, pin_memory=pinned)
                    flat.assert_called_once_with(6, dtype=torch.float32, device="cpu", pin_memory=pinned)
                    mirror.assert_called_once_with(source, dtype=torch.float16, device="cpu", pin_memory=pinned)
                    self.assertEqual(target.call_count, 2 if policy else 0)
                    self.assertEqual(scope.return_value.__enter__.call_count, 2 if policy else 0)

    def test_device_routing(self):
        """Feature: Activation buffers.
        Description: Allocate on the source device and override it in both directions.
        Expectation: Only a CPU destination enters the host allocator.
        """
        source = torch.empty((2, 3), device="meta").t()
        with patch.object(allocator, "host_memory_affinity_scope") as scope:
            self.assertTrue(_backend.empty_like(source).is_meta)
            self.assertTrue(_backend.alloc_tensor_buffer(6, torch.float16, device="meta").is_meta)
            self.assertTrue(_backend.empty_like(torch.ones(2), device="meta").is_meta)
            with torch.device("meta"):
                self.assertTrue(_backend.alloc_tensor_buffer(6, torch.float32, device=None).is_meta)
            scope.assert_not_called()
            result = _backend.empty_like(source, device=torch.device("cpu"))
            scope.assert_called_once()
        self.assertEqual(result.device.type, "cpu")
        self.assertEqual(result.stride(), source.stride())
        self.assertFalse(result.is_pinned())

    def test_optimizer_fallback_and_first_write(self):
        """Feature: Optimizer CPU mirrors.
        Description: Force a pinned allocation failure and inspect the mirror at affinity restoration.
        Expectation: Both attempts and the first copy or zero run within one scope.
        """
        source = torch.arange(4, dtype=torch.float32)
        runtime = PipelineSwapRuntime(None)
        for create, expected in ((runtime.make_cpu_tensor, source), (runtime.make_zero_cpu_tensor_like, source * 0)):
            result = torch.full_like(source, -1)
            events = []

            @contextmanager
            def placement():
                events.append("enter")
                yield
                self.assertTrue(torch.equal(result, expected))
                events.append("exit")

            def allocate(_source, **kwargs):
                events.append(kwargs["pin_memory"])
                if kwargs["pin_memory"]:
                    raise RuntimeError("pinning unavailable")
                return result

            with patch.object(allocator, "host_memory_affinity_scope", placement), patch.object(
                torch, "empty_like", side_effect=allocate
            ):
                self.assertIs(create(source), result)
                self.assertEqual(events, ["enter", True, False, "exit"])

    def test_strict_allocation_and_initialization_errors(self):
        """Feature: Allocation failures.
        Description: Fail a required pinned allocation or the subsequent initialization.
        Expectation: Neither error triggers an unpinned retry.
        """
        source = torch.ones(1)
        with patch.object(torch, "empty_like", side_effect=RuntimeError("pinning failed")) as request:
            with self.assertRaisesRegex(RuntimeError, "pinning failed"):
                allocator.allocate_host_memory_like(source, pin_memory=True)
            request.assert_called_once()
        with patch.object(torch, "empty_like", return_value=source) as request:
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                allocator.allocate_host_memory_like(
                    source, pin_memory=True, allow_unpinned_fallback=True,
                    initialize=Mock(side_effect=RuntimeError("copy failed")),
                )
            request.assert_called_once()
