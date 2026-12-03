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
"""Unit tests for trainer distributed-runtime lifecycle helpers."""

import builtins
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hyper_parallel.core.pipeline_parallel._p2p import _P2P_MULTI_STREAM_GROUPS
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.models.build_options import FSDP2Config, FSDP2MixedPrecisionConfig
from hyper_parallel.trainer.config.parallelism import AcceleratorConfig
from hyper_parallel.trainer.runtime import distributed as runtime
from hyper_parallel.trainer.runtime.distributed import destroy_process_group
from tests.common.mark_utils import arg_mark


class TestDestroyProcessGroup(unittest.TestCase):
    """Verify process-group teardown clears caches from their current owners."""

    def setUp(self) -> None:
        """Restore the existing P2P cache after each lifecycle check."""
        cache_patch = patch.dict(_P2P_MULTI_STREAM_GROUPS, clear=True)
        cache_patch.start()
        self.addCleanup(cache_patch.stop)

    @patch("hyper_parallel.trainer.runtime.distributed.dist.is_initialized", return_value=False)
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_clears_pipeline_p2p_group_cache(self, mock_is_initialized) -> None:
        """Feature: Loaded P2P cache cleanup.
        Description: Clear a populated cache without an active process group.
        Expectation: The existing cache is emptied.
        """
        del mock_is_initialized
        _P2P_MULTI_STREAM_GROUPS[("send", 0, 1)] = object()

        destroy_process_group()

        self.assertEqual(_P2P_MULTI_STREAM_GROUPS, {})

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_unused_pipeline_is_not_imported(self) -> None:
        """Feature: Optional pipeline dependencies during cleanup.
        Description: Remove the loaded P2P module and reject pipeline imports.
        Expectation: Teardown succeeds without importing an unused pipeline.
        """
        module_name = "hyper_parallel.core.pipeline_parallel._p2p"
        original_import = builtins.__import__

        def _reject_pipeline_import(name, *args, **kwargs):
            if name.startswith("hyper_parallel.core.pipeline_parallel"):
                raise ImportError("unused pipeline dependencies are unavailable")
            return original_import(name, *args, **kwargs)

        with patch.dict(sys.modules), \
                patch.object(runtime.dist, "is_initialized", return_value=True), \
                patch.object(runtime.dist, "destroy_process_group") as destroy, \
                patch.object(builtins, "__import__", side_effect=_reject_pipeline_import):
            sys.modules.pop(module_name, None)

            destroy_process_group()

            destroy.assert_called_once_with()
            self.assertNotIn(module_name, sys.modules)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_destroy_error_preserves_exception_and_clears_loaded_cache(self) -> None:
        """Feature: Cleanup after a process-group destruction error.
        Description: Make destruction fail while a loaded P2P cache is populated.
        Expectation: The same exception propagates and the cache is emptied.
        """
        _P2P_MULTI_STREAM_GROUPS[("send", 0, 1)] = object()
        failure = RuntimeError("process-group destruction failed")
        with patch.object(runtime.dist, "is_initialized", return_value=True), \
                patch.object(runtime.dist, "destroy_process_group", side_effect=failure):
            with self.assertRaises(RuntimeError) as caught:
                destroy_process_group()

        self.assertIs(caught.exception, failure)
        self.assertEqual(_P2P_MULTI_STREAM_GROUPS, {})

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_repeated_cleanup_is_safe(self) -> None:
        """Feature: Repeatable distributed cleanup.
        Description: Clean up first with and then without an initialized group.
        Expectation: Destruction occurs once and the P2P cache remains empty.
        """
        _P2P_MULTI_STREAM_GROUPS[("send", 0, 1)] = object()
        with patch.object(runtime.dist, "is_initialized", side_effect=[True, False]), \
                patch.object(runtime.dist, "destroy_process_group") as destroy:
            destroy_process_group()
            destroy_process_group()

        destroy.assert_called_once_with()
        self.assertEqual(_P2P_MULTI_STREAM_GROUPS, {})


class TestFSDPSetup(unittest.TestCase):
    """Verify FSDP configuration reaches the model builder at every DP size."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_strategy_depends_on_initialization_instead_of_parallel_size(self) -> None:
        """Feature: Size-independent Trainer FSDP setup.
        Description: Configure default, global and custom-only precision in single-rank, DP and TP domains.
        Expectation: Initialized runtimes retain the configured strategy; uninitialized runtimes do not enable it.
        """
        for precision in (
            {},
            {"param_dtype": "bfloat16", "reduce_dtype": "float32"},
            {"custom_params": {"*.weight": {"param_dtype": "float32"}}},
        ):
            for world_size, tp_size, shard_size, initialized in (
                (1, 1, 1, False), (1, 1, 1, True), (2, 2, 1, True), (2, 1, 1, True), (2, 1, 2, True),
            ):
                with self.subTest(precision=precision, topology=(world_size, tp_size, shard_size, initialized)):
                    config = SimpleNamespace(
                        accelerator=AcceleratorConfig(tp_size=tp_size),
                        fsdp_config=FSDP2Config(
                            dp_shard_size=shard_size, mix_precision=FSDP2MixedPrecisionConfig(**precision)
                        ),
                        optimizer=SimpleNamespace(fp32_main_params=True),
                    )
                    with patch.object(runtime.dist, "is_initialized", return_value=initialized), \
                            patch.object(runtime.dist, "get_world_size", return_value=world_size), \
                            patch.object(MeshContext, "build_meshs"):
                        setup = runtime.create_distributed_setup_from_config(config)

                    self.assertIs(setup.strategy_config, config.fsdp_config if initialized else None)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_non_positive_parallel_degree_keeps_compatibility_clamp(self) -> None:
        """Feature: Parallel-degree compatibility.
        Description: Create the setup with a non-positive tensor-parallel degree.
        Expectation: The topology retains its historical minimum degree of one.
        """
        config = SimpleNamespace(
            accelerator=AcceleratorConfig(tp_size=0),
            fsdp_config=FSDP2Config(),
            optimizer=SimpleNamespace(fp32_main_params=False),
        )

        setup = runtime.create_distributed_setup_from_config(config)

        self.assertEqual(setup.mesh_context.tp_size, 1)


if __name__ == "__main__":
    unittest.main()
