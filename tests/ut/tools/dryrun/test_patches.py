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
"""Tests for dry-run patch registry, trainer patches, and model patch hooks."""
# pylint: disable=protected-access

import importlib
import unittest
from unittest.mock import patch

import numpy as np
import torch.distributed as dist
from torch._subclasses.fake_tensor import FakeTensorMode

from hyper_parallel.core.dtensor import _utils
from hyper_parallel.core.dtensor import device_mesh as dm_mod

from hyper_parallel.tools.dryrun.patches import registry as patch_registry
from hyper_parallel.tools.dryrun.patches.trainer.distributed import install_distributed_patches
from hyper_parallel.tools.dryrun.patches.trainer.model_builder import (
    install_model_build_patches,
    model_build_context,
)
from hyper_parallel.tools.dryrun.simulation import (
    is_device_runtime_simulated,
    simulate_device_runtime,
)


class TestDryRunPatchRegistry(unittest.TestCase):
    """Verify trainer-pipeline and model patch separation and registration."""

    def setUp(self):
        self._saved_installed = patch_registry._STATE.installed
        self._saved_patches = dict(patch_registry._STATE.model_patches)
        self._saved_applied = set(patch_registry._STATE.installed_model_patches)

    def tearDown(self):
        patch_registry._STATE.installed = self._saved_installed
        patch_registry._STATE.model_patches.clear()
        patch_registry._STATE.model_patches.update(self._saved_patches)
        patch_registry._STATE.installed_model_patches.clear()
        patch_registry._STATE.installed_model_patches.update(self._saved_applied)

    def test_rejects_non_callable_installer(self):
        """A model patch must be a zero-argument callable."""
        with self.assertRaisesRegex(TypeError, "callable"):
            patch_registry.register_model_patch("bad.patch", object())

    def test_patch_registered_before_install_runs_once_on_install(self):
        """install_registered_model_patches applies registered patches exactly once."""
        patch_registry._STATE.installed = False
        calls = []
        patch_registry.register_model_patch("test.before", lambda: calls.append(1))
        self.assertEqual(calls, [])
        patch_registry.install_registered_model_patches()
        self.assertEqual(calls, [1])
        patch_registry.install_registered_model_patches()
        self.assertEqual(calls, [1])

    def test_patch_registered_after_install_applies_immediately(self):
        """A model plugin imported after patch install still applies immediately."""
        patch_registry._STATE.installed = True
        calls = []
        patch_registry.register_model_patch("test.after", lambda: calls.append(1))
        self.assertEqual(calls, [1])
        patch_registry.register_model_patch("test.after", lambda: calls.append(2))
        self.assertEqual(calls, [1])

    def test_deepseek_example_registers_csa2_and_engram_patches(self):
        """Model-specific CSA2 and Engram patches register from the DeepSeek example."""
        for module_name in (
            "hyper_parallel.tools.dryrun.patches.registry",
            "hyper_parallel.tools.dryrun.patches.trainer.model_builder",
            "hyper_parallel.tools.dryrun.patches.trainer.distributed",
            "hyper_parallel.tools.dryrun.patches.trainer.optimizer",
        ):
            source = importlib.import_module(module_name).__file__
            with open(source, encoding="utf-8") as handle:
                self.assertNotIn("compressed_sparse_attention2", handle.read())
        try:
            importlib.import_module("hyper_parallel.tools.dryrun.examples.deepseek_v41")
        except ModuleNotFoundError as error:
            self.skipTest(f"Optional dependency unavailable for DeepSeek example: {error}")
        self.assertIn("deepseek_v41.csa2", patch_registry._STATE.model_patches)
        self.assertIn("deepseek_v41.engram", patch_registry._STATE.model_patches)

    def test_simulated_object_collectives_bypass_fake_tensor_numpy(self):
        """Simulated runs fill all_gather_object without FakeTensor .numpy() errors."""
        install_distributed_patches()
        previous = is_device_runtime_simulated()
        simulate_device_runtime(True, accelerator="npu")
        try:
            reports = [(), ()]
            payload = (("op", "variant", "backend"),)
            with FakeTensorMode():
                dist.all_gather_object(reports, payload)
                dist.broadcast_object_list(reports, src=0)
            self.assertEqual(reports, [payload, payload])
        finally:
            simulate_device_runtime(previous, accelerator="npu" if previous else None)

    def test_deferred_model_init_context_enters_when_deferred(self):
        """model_build_context enables deferred init_context without storage."""
        try:
            from hyper_parallel.models._transformers import auto_model, model_builder  # pylint: disable=import-outside-toplevel
        except ModuleNotFoundError as error:
            self.skipTest(f"Optional dependency unavailable for AutoModel test: {error}")

        install_model_build_patches()
        sentinel = object()
        with model_build_context():
            self.assertIs(model_builder._materialize_and_load_model(sentinel), sentinel)
            with auto_model._model_init_context(True):
                pass
        with auto_model._model_init_context(False):
            pass

    def test_device_mesh_unflatten_preserves_host_rank_map_under_fake_tensor_mode(self):
        """DeviceMesh._unflatten under FakeTensorMode keeps real host rank metadata (#1894)."""
        with (
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(dist, "get_rank", return_value=0),
            patch.object(dist, "get_world_size", return_value=8),
            patch.object(_utils, "init_process_group", return_value=None),
            patch.object(
                _utils,
                "split_group",
                side_effect=lambda split_ranks, **kw: tuple(map(tuple, split_ranks)),
            ),
        ):
            root = dm_mod.DeviceMesh(
                "cpu", np.arange(8).reshape(2, 2, 2), mesh_dim_names=("dp", "cp", "tp")
            )
            cp_mesh = root["cp"]
            with FakeTensorMode(allow_non_fake_inputs=True):
                unflattened = cp_mesh._unflatten("cp", (1, 2, 1), ("ring", "kv", "ulysses"))
                self.assertEqual(unflattened.mesh_dim_names, ("ring", "kv", "ulysses"))
                self.assertEqual(unflattened.mesh_shape, (1, 2, 1))
                for axis_name, expected_size in (("ring", 1), ("kv", 2), ("ulysses", 1)):
                    sub = unflattened[axis_name]
                    self.assertEqual(sub.size(), expected_size)


if __name__ == "__main__":
    unittest.main()
