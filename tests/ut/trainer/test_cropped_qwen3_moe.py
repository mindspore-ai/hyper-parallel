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
"""Test the cropped Qwen3-MoE factory's Trainer argument contract."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from examples.training_demo import cropped_qwen3_moe
from hyper_parallel.trainer.config.target import Target


class TestCroppedQwen3Moe(TestCase):
    """Exercise the Trainer's target without model assets or accelerators."""

    def test_forward_swap_inputs(self):
        """Feature: Activation checkpoint input swapping for cropped Qwen3-MoE.
        Description: Invoke the factory with and without the Trainer's swap flag.
        Expectation: Model construction receives the enabled flag or the default False.
        """
        target = Target(
            cropped_qwen3_moe.build_cropped_qwen3_moe,
            target_path=f"{cropped_qwen3_moe.__name__}.build_cropped_qwen3_moe",
            config_path="unused-model-path",
        )
        for kwargs, expected in (({"swap_inputs": True}, True), ({}, False)):
            with self.subTest(kwargs=kwargs):
                config = SimpleNamespace(model_type="qwen3_moe")
                with patch.object(cropped_qwen3_moe.AutoConfig, "from_pretrained", return_value=config), \
                        patch.object(cropped_qwen3_moe.HyperAutoModelForCausalLM, "from_config") as build:
                    model = target.build(activation_checkpoint="full", **kwargs)
                self.assertIs(model, build.return_value)
                self.assertIs(build.call_args.kwargs["swap_inputs"], expected)
