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
"""Lightweight contracts for the GigaWorld-Policy HyperParallel adapter."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
import yaml

from hyper_parallel.models.giga_world_policy.adapter.fsdp import (
    fsdp_execution_order,
    fsdp_excluded_subtrees,
    fsdp_wrap_modules,
)
from hyper_parallel.models.giga_world_policy.adapter.initialization import (
    _copy_sliced,
    _source_files,
)
from hyper_parallel.models.giga_world_policy.adapter.loss import GigaWorldPolicyLoss
from hyper_parallel.models.giga_world_policy.adapter.provider import GigaWorldPolicyModelProvider
from hyper_parallel.models.giga_world_policy.configuration_giga_world_policy import GigaWorldPolicyConfig
from hyper_parallel.models.registry import get_model_adapter


class TestGigaWorldPolicyAdapter(unittest.TestCase):
    """Cover registration, configuration, loss, FSDP boundaries and init helpers."""

    def test_registration_resolves_all_identities(self) -> None:
        for identity in ("giga_world_policy", "GigaWorldPolicyForActionTraining"):
            spec = get_model_adapter(identity)
            self.assertIsNotNone(spec)
            self.assertEqual(spec.architecture, "GigaWorldPolicyForActionTraining")
            self.assertEqual(spec.model_type, "giga_world_policy")
            self.assertTrue(callable(spec.dit))

    def test_config_from_training_yaml_and_overrides(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.yaml"
            path.write_text(
                yaml.safe_dump(
                    {
                        "model": {
                            "transformer": {"num_layers": 2, "num_attention_heads": 4},
                            "vae_pretrained": "/tmp/vae",
                            "compute_dtype": "bfloat16",
                        }
                    }
                ),
                encoding="utf-8",
            )
            config = GigaWorldPolicyConfig.from_training_config(
                str(path), transformer={"action_ffn_dim": 256}, action_repeats=2
            )
        self.assertEqual(config.transformer["num_layers"], 2)
        self.assertEqual(config.transformer["action_ffn_dim"], 256)
        self.assertEqual(config.action_repeats, 2)
        self.assertEqual(config.model_type, "giga_world_policy")
        with self.assertRaisesRegex(ValueError, "Unsupported compute_dtype"):
            GigaWorldPolicyConfig(transformer={"num_layers": 1}, compute_dtype="fp8")
        with self.assertRaisesRegex(ValueError, "transformer config"):
            GigaWorldPolicyConfig()

    def test_loss_extracts_one_scalar(self) -> None:
        loss = torch.tensor(3.0, requires_grad=True)
        self.assertIs(GigaWorldPolicyLoss()({"loss": loss, "visual_loss": loss.detach()}), loss)
        self.assertIs(GigaWorldPolicyLoss()(SimpleNamespace(loss=loss)), loss)
        with self.assertRaisesRegex(ValueError, "scalar tensor"):
            GigaWorldPolicyLoss()({"loss": torch.ones(2)})
        with self.assertRaisesRegex(ValueError, "scalar tensor"):
            GigaWorldPolicyLoss()({})

    def test_fsdp_units_and_execution_order(self) -> None:
        transformer = SimpleNamespace(
            blocks=[object(), object()],
            patch_embedding=object(),
            condition_embedder=object(),
            action_condition_embedder=object(),
            state_encoder=object(),
            action_encoder=object(),
            action_decoder=object(),
        )
        model = SimpleNamespace(transformer=transformer)
        units = fsdp_wrap_modules(model)
        self.assertEqual(len(units), 8)
        self.assertIn("transformer.blocks.1", units)
        self.assertIn("transformer.action_decoder", units)
        self.assertEqual(fsdp_excluded_subtrees(model), ("transformer",))
        selected = {"transformer.action_decoder", "transformer.blocks.0", "transformer.extra"}
        order = fsdp_execution_order(model, selected)
        self.assertEqual(
            order,
            ("transformer.blocks.0", "transformer.action_decoder", "transformer.extra"),
        )

    def test_provider_rejects_unsupported_parallel_axes_and_peft(self) -> None:
        GigaWorldPolicyModelProvider.prepare(
            SimpleNamespace(mesh_context=SimpleNamespace(tp_size=1, cp_size=1, pp_size=1, ep_size=1))
        )
        with self.assertRaisesRegex(ValueError, "DP/FSDP"):
            GigaWorldPolicyModelProvider.prepare(
                SimpleNamespace(mesh_context=SimpleNamespace(tp_size=1, cp_size=2, pp_size=1, ep_size=1))
            )
        with self.assertRaisesRegex(ValueError, "full-parameter"):
            GigaWorldPolicyModelProvider.prepare(SimpleNamespace(), peft_config={})
        outputs = GigaWorldPolicyModelProvider.prepare_training_inputs({"x": 1}, global_step=7)
        self.assertEqual(outputs, {"x": 1, "global_step": 7})

    def test_weight_source_and_slicing_helpers(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                _source_files(root / "missing")
            empty = root / "empty"
            empty.mkdir()
            with self.assertRaises(FileNotFoundError):
                _source_files(empty)
        target = torch.zeros(2, 3)
        self.assertTrue(_copy_sliced(target, torch.arange(12, dtype=torch.float32).reshape(4, 3)))
        torch.testing.assert_close(target, torch.arange(6, dtype=torch.float32).reshape(2, 3))
        self.assertFalse(_copy_sliced(torch.zeros(2, 3), torch.zeros(1, 3), allow_skip=True))


if __name__ == "__main__":
    unittest.main()
