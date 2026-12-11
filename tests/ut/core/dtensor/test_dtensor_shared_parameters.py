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
"""CPU regressions for shared parameters during automatic module replication."""
import unittest
from unittest.mock import Mock, patch

import torch

from hyper_parallel.core.dtensor import dtensor as _hp_dtensor_mod
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.core.dtensor.dtensor import DTensorBase, distribute_module
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard


class TestDistributeModuleSharedParameters(unittest.TestCase):
    """Preserve parameter identity without initializing distributed communication."""

    @patch.dict(_hp_dtensor_mod._LAYOUT_CACHE, clear=True)
    def test_shared_parameters_replicated_once(self):
        """
        Feature: Shared parameter replication.
        Description: Replicate root aliases and tied sibling Linear weights, with or without a no-op partition callback.
        Expectation: One conversion per original parameter, preserved aliases, gradients and update visibility.
        """
        mesh = DeviceMesh("cpu", [0], _init_backend=False)
        for use_callback in (False, True):
            for requires_grad in (False, True):
                with self.subTest(use_callback=use_callback, requires_grad=requires_grad):
                    root = torch.nn.Module()
                    shared = torch.nn.Parameter(torch.tensor([[1.0, 2.0]]), requires_grad=requires_grad)
                    root.first = shared
                    root.second = shared
                    root.left = torch.nn.Linear(2, 1, bias=False)
                    root.right = torch.nn.Linear(2, 1, bias=False)
                    root.left.weight = shared
                    root.right.weight = shared
                    root.independent = torch.nn.Parameter(shared.detach().clone(), requires_grad=requires_grad)
                    root.register_parameter("missing", None)
                    expected_keys = set(root.state_dict())
                    callback = Mock() if use_callback else None
                    with patch.object(_hp_dtensor_mod, "distribute_tensor",
                                      wraps=_hp_dtensor_mod.distribute_tensor) as convert:
                        distribute_module(root, mesh, partition_fn=callback)
                    self.assertEqual(convert.call_count, 2)
                    self.assertIs(root.first, root.second)
                    self.assertIs(root.first, root.left.weight)
                    self.assertIs(root.first, root.right.weight)
                    self.assertIsNot(root.first, root.independent)
                    self.assertIsInstance(root.first, DTensorBase)
                    self.assertEqual(root.first.requires_grad, requires_grad)
                    self.assertEqual(len(list(root.parameters())), 2)
                    self.assertEqual(set(root.state_dict()), expected_keys)
                    self.assertIsNone(root.missing)
                    if use_callback:
                        self.assertEqual([call.args[0] for call in callback.call_args_list], ["", "left", "right"])
                    if requires_grad:
                        loss = root.left.weight.to_local().sum() + 2 * root.right.weight.to_local().sum()
                        loss.backward()
                        torch.testing.assert_close(root.first.grad, torch.full((1, 2), 3.0))
                        self.assertIsNone(root.independent.grad)
                    with torch.no_grad():
                        root.first.to_local().fill_(7)
                    torch.testing.assert_close(root.right.weight.to_local(), torch.full((1, 2), 7.0))
                    torch.testing.assert_close(root.independent.to_local(), torch.tensor([[1.0, 2.0]]))

    @patch.dict(_hp_dtensor_mod._LAYOUT_CACHE, clear=True)
    def test_parameter_memo_is_scoped_to_each_call(self):
        """
        Feature: Independent module distribution calls.
        Description: Distribute separate roots initially referencing the same original parameter.
        Expectation: No converted Parameter object is reused across calls.
        """
        mesh = DeviceMesh("cpu", [0], _init_backend=False)
        first, second = torch.nn.Module(), torch.nn.Module()
        shared = torch.nn.Parameter(torch.ones(2))
        first.weight = second.weight = shared
        distribute_module(first, mesh)
        distribute_module(second, mesh)
        self.assertIsNot(first.weight, second.weight)

    @patch.dict(_hp_dtensor_mod._LAYOUT_CACHE, clear=True)
    def test_partition_callback_replacements_are_not_overridden(self):
        """
        Feature: Explicit partition callback ownership.
        Description: Replace tied parameters with different distributed layouts in a custom callback.
        Expectation: Replication preserves the callback's distinct objects and layouts without merging them.
        """
        mesh = DeviceMesh("cpu", [0], _init_backend=False)
        root = torch.nn.Module()
        root.left = torch.nn.Linear(2, 2, bias=False)
        root.right = torch.nn.Linear(2, 2, bias=False)
        root.right.weight = root.left.weight
        replacements = {}

        def partition(name: str, module: torch.nn.Module, device_mesh: DeviceMesh) -> None:
            """Keep explicitly requested layouts under callback control."""
            if name in ("left", "right"):
                placement = Shard(0) if name == "left" else Replicate()
                tensor = _hp_dtensor_mod.distribute_tensor(module.weight.data, device_mesh, [placement])
                module.weight = torch.nn.Parameter(tensor)
                replacements[name] = module.weight

        distribute_module(root, mesh, partition_fn=partition)
        self.assertIs(root.left.weight, replacements["left"])
        self.assertIs(root.right.weight, replacements["right"])
        self.assertIsNot(root.left.weight, root.right.weight)
        self.assertEqual(tuple(root.left.weight.placements), (Shard(0),))
        self.assertEqual(tuple(root.right.weight.placements), (Replicate(),))
