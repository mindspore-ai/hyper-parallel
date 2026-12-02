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
"""Model-only restoration excludes only declared external parameters."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.checkpoint.model_restore import restore_model_weights


class TestModelRestore(unittest.TestCase):
    """Use real state-dict validation while replacing storage I/O."""

    def test_external_weights_restore_without_relaxing_dense_key_checks(self) -> None:
        """Feature: model-only external state restore.
        Description: Load a dense parameter while an external sidecar owns the embedding.
        Expectation: The sidecar is applied and unexpected dense keys still fail.
        """
        for unexpected in (False, True):
            with self.subTest(unexpected=unexpected):
                model = torch.nn.Module()
                model.dense = torch.nn.Linear(2, 2, bias=False)
                model.external = torch.nn.Embedding(3, 2)
                external = Mock(parameters={"external.weight": model.external.weight})
                loaded = {"dense.weight": torch.full_like(model.dense.weight, 4.0)}
                if unexpected:
                    loaded["unknown"] = torch.zeros(1)
                checkpointer = Mock()
                checkpointer.find_latest_checkpoint.return_value = "/unused/global_step_7"
                checkpointer.load.return_value = {"model": loaded}
                config = SimpleNamespace(
                    checkpoint=SimpleNamespace(restore_from="LATEST", checkpoint_dir="/unused",
                                               save_extra_state_per_rank=False),
                    model_init_dtype="float32",
                )
                module = "hyper_parallel.components.checkpoint.model_restore"
                with patch(module + ".build_checkpointer", return_value=checkpointer):
                    with patch(module + ".get_model_external_state", return_value=external):
                        if unexpected:
                            with self.assertRaisesRegex(RuntimeError, "exact external exclusions"):
                                restore_model_weights(model, config, SimpleNamespace())
                            external.after_checkpoint_load.assert_not_called()
                        else:
                            outcome = restore_model_weights(model, config, SimpleNamespace())
                            self.assertTrue(outcome.external_applied)
                            torch.testing.assert_close(model.dense.weight, loaded["dense.weight"])
                            external.after_checkpoint_load.assert_called_once()
                            external.after_weights_only_load.assert_called_once()
