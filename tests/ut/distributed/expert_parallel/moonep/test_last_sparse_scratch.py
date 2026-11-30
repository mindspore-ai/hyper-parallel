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
"""CPU lifetime checks for retiring scratch before the remaining dense backward."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import hyper_parallel.distributed.expert_parallel.moonep.context_execution_service as service_module
import hyper_parallel.distributed.expert_parallel.moonep.expert_binding as execution
import hyper_parallel.distributed.expert_parallel.moonep.expert_binding as adapters
from hyper_multicore.routed_experts import PhaseArena
from tests.common.mark_utils import arg_mark

_BACKWARD = ("selections", "incoming", "down_gradient", "gate_gradient", "activation", "backward_activation")
_FORWARD = ("project", "forward_activation")
_RETIRED = (*_BACKWARD, *_FORWARD, "gradient_staging", "backward_project")


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestLastSparseScratch(unittest.TestCase):
    """Keep real CPU storage while mocking communication and completion markers."""

    def setUp(self) -> None:
        """Create two registered experts without initializing native resources."""
        self.experts = [SimpleNamespace(owner=torch.nn.Module(), ranks=1) for _ in range(2)]
        self.runtime = service_module.MoonEPExecutionService(self.experts, execution_backend="megakernel_managed")
        self.runtime.resources.workspace = SimpleNamespace(
            metadata={}, control_group=object(), spec=SimpleNamespace(block_rows=256)
        )
        self.runtime.resources.weight_domain = Mock(parked=False)
        self.runtime.resources.gradient_domain = Mock()
        self.runtime.resources.arena = PhaseArena("cpu")
        self.runtime.resources.forward_vector_workers = 8

    def _trace(self) -> tuple[adapters.ExecutionKey, ...]:
        keys = []
        for expert in self.experts:
            key = self.runtime.create_execution_key(expert)
            route = object()
            self.runtime.executions[key] = expert, SimpleNamespace(route=route)
            for phase in (False, True, "readiness"):
                self.runtime.resources.workspace.metadata[route, phase] = object()
            self.runtime.resources.workspace.metadata[route, "host_transport", 256] = object()
            keys.append(key)
        return tuple(keys)

    def _admit(self, keys: tuple[adapters.ExecutionKey, ...]) -> None:
        self.runtime.policy.backward_token = tuple(reversed(keys))
        self.runtime.policy.backward_position = 0
        self.runtime.policy.backward_active = True

    def _populate(self, *, elements: int = 3) -> dict[str, torch.Tensor]:
        token = self.runtime.resources.arena.begin()
        values = {}
        for name in (*_BACKWARD, *_FORWARD):
            dtype = torch.float32 if name.endswith("gradient") else torch.bfloat16
            values[name] = self.runtime.resources.arena.allocate(name, (elements,), dtype)
            values[name].fill_(7)
        self.runtime.resources.arena.end(token)
        return values

    def _complete(self, key: adapters.ExecutionKey) -> None:
        self.runtime.policy.backward_layers.add(key.layer)
        self.runtime.complete_expert_execution(key)

    def test_last_completion_retires_after_cleanup_without_finishing_backward(self) -> None:
        """The last sparse node releases scratch while the global token stays active."""
        keys = self._trace()
        values = self._populate()
        self._admit(keys)
        token = self.runtime.policy.backward_token
        original_release = self.runtime.resources.arena.release_regions

        def _release(names: tuple[str, ...]) -> int:
            for name in ("trace", "executions", "weight_leases", "backward_layers"):
                self.assertFalse(
                    getattr(
                        (
                            self.runtime.policy
                            if name in ('backward_active', 'backward_layers', 'poisoned', 'backward_token')
                            else self.runtime
                        ),
                        name,
                    ),
                    name,
                )
            self.assertFalse(self.runtime.resources.workspace.metadata)
            self.assertIsNone(self.runtime.resources.arena._active)
            return original_release(names)

        with patch.object(self.runtime.resources.arena, "release_regions", side_effect=_release) as release:
            self._complete(keys[-1])
            release.assert_not_called()
            self.assertEqual(set(self.runtime.resources.arena._regions), set((*_BACKWARD, *_FORWARD)))
            self._complete(keys[0])
            release.assert_called_once_with(_RETIRED)
        self.assertTrue(self.runtime.policy.backward_active)
        self.assertIs(self.runtime.policy.backward_token, token)
        self.assertEqual(self.runtime.policy.backward_position, len(keys))
        self.assertEqual(self.runtime.version, 0)
        self.assertEqual(self.runtime.sequence, len(keys))
        self.assertFalse(self.runtime.resources.arena._regions)
        self.assertEqual(self.runtime.statistics["scratch_reserved_bytes"], 0)
        for value in values.values():
            torch.testing.assert_close(value, torch.full_like(value, 7))
        self.runtime.resources.weight_domain.retire_storage.assert_not_called()
        self.runtime.resources.weight_domain.drain.assert_not_called()
        self.runtime.resources.gradient_domain.drain.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "live or failed"):
            self.runtime.finish_step()

    def test_residual_ownership_prevents_retirement(self) -> None:
        """A remaining lease, execution, layer, or borrowed gradient view keeps scratch."""
        for name in ("trace", "executions", "weight_leases", "backward_layers"):
            with self.subTest(field=name):
                keys = self._trace()
                self._admit(keys)
                self._complete(keys[-1])
                container = getattr(
                    (
                        self.runtime.policy
                        if name in ('backward_active', 'backward_layers', 'poisoned', 'backward_token')
                        else self.runtime
                    ),
                    name,
                )
                if name == "trace":
                    self.runtime.trace.insert(0, object())
                elif name == "backward_layers":
                    self.runtime.policy.backward_layers.add(-1)
                else:
                    remaining = dict(container)
                    remaining[object()] = object()
                    setattr(
                        (
                            self.runtime.policy
                            if name in ('backward_active', 'backward_layers', 'poisoned', 'backward_token')
                            else self.runtime
                        ),
                        name,
                        remaining,
                    )
                with patch.object(self.runtime.resources.arena, "release_regions") as release:
                    self._complete(keys[0])
                    release.assert_not_called()
                getattr(
                    (
                        self.runtime.policy
                        if name in ('backward_active', 'backward_layers', 'poisoned', 'backward_token')
                        else self.runtime
                    ),
                    name,
                ).clear()
                self.runtime.policy.backward_active = False
                self.runtime.policy.backward_token = None
                self.runtime.policy.backward_position = 0
