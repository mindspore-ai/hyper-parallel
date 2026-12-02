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
"""Native LoRA uses the existing Hyper model interface without an extra facade."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from hyper_parallel.components.peft import LoraConfig
from hyper_parallel.components.peft.state_dict import export_lora_adapter
from hyper_parallel.models import HyperAutoModelForCausalLM


class TestLoraModelBuild(unittest.TestCase):
    """Real config and checkpoint builds through the established Hyper entry."""

    def test_existing_entry_discovery_remains_lazy(self):
        """Configuration discovery keeps model construction and optional packages unloaded."""
        program = ("import sys; import hyper_parallel.models as models; "
                   "assert 'HyperAutoModelForCausalLM' in dir(models); "
                   "assert 'hyper_parallel.models._transformers.auto_model' not in sys.modules; "
                   "assert 'peft' not in sys.modules")
        subprocess.run([sys.executable, "-c", program], check=True)

    def test_real_config_constructor_accepts_native_adapter_config(self):
        """The existing Hyper model entry injects LoRA before the ordinary training loop."""
        config = Qwen3MoeConfig.from_dict({
            "vocab_size": 64, "hidden_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
            "intermediate_size": 32, "moe_intermediate_size": 16,
            "num_experts": 4, "num_experts_per_tok": 2, "use_cache": False,
        })
        options = LoraConfig(target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], r=2)
        with patch("hyper_parallel.models._transformers.auto_model._current_device",
                   return_value=torch.device("cpu")) as resolve_device:
            model = HyperAutoModelForCausalLM.from_config(
                config, peft_config=options, torch_dtype=torch.float32, attn_implementation="eager",
            )
        resolve_device.assert_called()
        tokens = torch.tensor([[3, 4, 5, 6]])
        model(input_ids=tokens, labels=tokens).loss.backward()
        self.assertTrue(model.training)
        self.assertTrue(all(parameter.device.type == "cpu" for parameter in model.parameters()))
        self.assertEqual({name for name, parameter in model.named_parameters() if parameter.requires_grad},
                         set(model._hp_lora_state.adapter_parameter_fqns))
        self.assertTrue(all(model.get_parameter(name).grad is not None
                            for name in model._hp_lora_state.adapter_parameter_fqns))

    def test_pretrained_native_lora_keeps_exact_base_weights(self):
        """The existing Hyper entry loads exact base tensors and initializes only A/B."""
        config = Qwen3MoeConfig.from_dict({
            "vocab_size": 64, "hidden_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
            "intermediate_size": 32, "moe_intermediate_size": 16,
            "num_experts": 4, "num_experts_per_tok": 2, "use_cache": False,
            "_attn_implementation": "eager",
        })
        base = Qwen3MoeForCausalLM(config)
        with tempfile.TemporaryDirectory() as directory, \
                patch("hyper_parallel.models._transformers.auto_model._current_device",
                      return_value=torch.device("cpu")) as resolve_device:
            base.save_pretrained(directory)
            model = HyperAutoModelForCausalLM.from_pretrained(
                directory, peft_config=LoraConfig(target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], r=2),
                torch_dtype=torch.float32, attn_implementation="eager", local_files_only=True,
            )
        resolve_device.assert_called()
        self.assertTrue(model.training)
        projection = model.model.layers[0].self_attn.q_proj
        torch.testing.assert_close(projection.weight, base.model.layers[0].self_attn.q_proj.weight, rtol=0, atol=0)
        tokens = torch.tensor([[3, 4, 5, 6]])
        model.eval()
        base.eval()
        torch.testing.assert_close(model(input_ids=tokens).logits, base(input_ids=tokens).logits, rtol=0, atol=0)

    def test_existing_pretrained_entry_restores_standard_adapter_directory(self):
        """Read config and weights through the unchanged Hyper model construction entry."""
        config = Qwen3MoeConfig.from_dict({
            "vocab_size": 64, "hidden_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
            "intermediate_size": 32, "moe_intermediate_size": 16,
            "num_experts": 4, "num_experts_per_tok": 2, "use_cache": False,
            "_attn_implementation": "eager",
        })
        with tempfile.TemporaryDirectory() as directory, \
                patch("hyper_parallel.models._transformers.auto_model._current_device",
                      return_value=torch.device("cpu")):
            base_path, adapter_path = str(Path(directory, "base")), str(Path(directory, "adapter"))
            Qwen3MoeForCausalLM(config).save_pretrained(base_path)
            source = HyperAutoModelForCausalLM.from_pretrained(
                base_path, peft_config={"target_modules": ["q_proj", "v_proj"], "r": 2, "lora_alpha": 6},
                torch_dtype=torch.float32, attn_implementation="eager", local_files_only=True)
            with torch.no_grad():
                for name in source._hp_lora_state.adapter_parameter_fqns:
                    if ".lora_B." in name:
                        source.get_parameter(name).fill_(0.125)
            export_lora_adapter(source, adapter_path)
            target = HyperAutoModelForCausalLM.from_pretrained(
                base_path, peft_config={"adapter_path": adapter_path}, torch_dtype=torch.float32,
                attn_implementation="eager", local_files_only=True)
            source.eval()
            target.eval()
            tokens = torch.tensor([[3, 4, 5, 6]])
            torch.testing.assert_close(target(input_ids=tokens).logits, source(input_ids=tokens).logits, rtol=0, atol=0)
            self.assertEqual({path.name for path in Path(adapter_path).iterdir()},
                             {"adapter_config.json", "adapter_model.safetensors"})
