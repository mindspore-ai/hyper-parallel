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
"""Public HF-shaped constructors preserve Hyper's native adapter ownership."""

import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from transformers import AutoModelForCausalLM as HFAutoModelForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from hyper_parallel.models import AutoModelForCausalLM, HyperAutoModelForCausalLM
from hyper_parallel.components.peft import LoraConfig
from hyper_parallel.models._transformers.auto_model import _current_device


class TestHFCompatibility(unittest.TestCase):
    """Constructor contracts independent of external adapter libraries and hardware."""

    def test_public_entry_uses_hyper_build(self):
        """The HF-shaped entry must execute Hyper construction rather than re-export HF."""
        self.assertTrue(issubclass(AutoModelForCausalLM, HyperAutoModelForCausalLM))
        self.assertIsNot(AutoModelForCausalLM, HFAutoModelForCausalLM)

    def test_public_entry_reuses_existing_device_selection(self):
        """The model facade must respect Hyper's current-process device resolver."""
        observed = []

        def build(*_args, **_kwargs):
            observed.append(_current_device())
            return nn.Linear(2, 2)

        with patch.object(HyperAutoModelForCausalLM, "from_pretrained", side_effect=build), \
                patch("hyper_parallel.models._transformers.auto_model.get_device_type", return_value="cuda"), \
                patch("hyper_parallel.models._transformers.auto_model.get_device_id", return_value=2):
            AutoModelForCausalLM.from_pretrained("base")
        self.assertEqual(observed, [torch.device("cuda", 2)])

    def test_pretrained_preserves_eval_mode_and_normalizes_dtype(self):
        """The facade forwards dtype and leaves placement to the existing builder."""
        observed = []
        model = nn.Linear(2, 2)

        def build(*_args, **kwargs):
            observed.append(kwargs)
            return model

        with patch.object(HyperAutoModelForCausalLM, "from_pretrained", side_effect=build):
            result = AutoModelForCausalLM.from_pretrained("base", dtype=torch.bfloat16)
        self.assertIs(result, model)
        self.assertFalse(model.training)
        self.assertEqual(observed, [{"torch_dtype": torch.bfloat16}])

    def test_config_keeps_training_mode(self):
        """HF config-only construction creates a train-mode model."""
        model = nn.Linear(2, 2)
        with patch.object(HyperAutoModelForCausalLM, "from_config", return_value=model) as build:
            self.assertIs(AutoModelForCausalLM.from_config(object(), dtype=torch.float32), model)
        self.assertTrue(model.training)
        self.assertEqual(build.call_args.kwargs, {"torch_dtype": torch.float32})

    def test_device_map_cannot_override_hyper_placement(self):
        """Reject explicit overrides and accept the ordinary unset HF default."""
        for mapping in ("auto", "cpu", {"": "cpu"}):
            with self.subTest(mapping=mapping), self.assertRaisesRegex(NotImplementedError, "device_map"):
                AutoModelForCausalLM.from_pretrained("base", device_map=mapping)
        with patch.object(HyperAutoModelForCausalLM, "from_pretrained", return_value=nn.Linear(2, 2)) as build:
            AutoModelForCausalLM.from_pretrained("base", device_map=None)
        self.assertNotIn("device_map", build.call_args.kwargs)

    def test_parallel_setup_is_forwarded_to_existing_builder(self):
        """The facade passes caller-owned topology through without interpreting it."""
        setup = object()
        with patch.object(HyperAutoModelForCausalLM, "from_config", return_value=nn.Linear(2, 2)) as build:
            AutoModelForCausalLM.from_config(object(), distributed_setup=setup)
        self.assertIs(build.call_args.kwargs["distributed_setup"], setup)

    def test_config_import_remains_lazy(self):
        """Discovering the new public name must not load model construction or PEFT."""
        program = ("import sys; import hyper_parallel.models as models; "
                   "assert 'AutoModelForCausalLM' in dir(models); "
                   "assert 'hyper_parallel.models._transformers.hf_compat' not in sys.modules; "
                   "assert 'peft' not in sys.modules")
        subprocess.run([sys.executable, "-c", program], check=True)

    def test_real_config_constructor_accepts_native_adapter_config(self):
        """The public model entry injects native LoRA before the ordinary training loop."""
        config = Qwen3MoeConfig.from_dict({
            "vocab_size": 64, "hidden_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
            "intermediate_size": 32, "moe_intermediate_size": 16,
            "num_experts": 4, "num_experts_per_tok": 2, "use_cache": False,
        })
        options = LoraConfig(target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], r=2)
        with patch("hyper_parallel.models._transformers.auto_model._current_device",
                   return_value=torch.device("cpu")) as resolve_device:
            model = AutoModelForCausalLM.from_config(config, peft_config=options, dtype=torch.float32,
                                                   attn_implementation="eager")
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
        """A real safetensors base loads strictly through the public model entry."""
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
            model = AutoModelForCausalLM.from_pretrained(
                directory, peft_config=LoraConfig(target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], r=2),
                dtype=torch.float32, attn_implementation="eager", local_files_only=True,
            )
        resolve_device.assert_called()
        self.assertFalse(model.training)
        projection = model.model.layers[0].self_attn.q_proj
        torch.testing.assert_close(projection.weight, base.model.layers[0].self_attn.q_proj.weight, rtol=0, atol=0)
        tokens = torch.tensor([[3, 4, 5, 6]])
        model.eval()
        base.eval()
        torch.testing.assert_close(model(input_ids=tokens).logits, base(input_ids=tokens).logits, rtol=0, atol=0)
