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
"""Pretrained generation metadata survives config-first model construction."""

from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch
from transformers import GenerationConfig, Qwen3Config, Qwen3ForCausalLM

from hyper_parallel.models._transformers import HyperAutoModelForCausalLM
from hyper_parallel.models._transformers.checkpoint_loader import load_pretrained_weights
from hyper_parallel.models._transformers.config_resolver import get_hf_generation_config


_MODEL_MODULE = "hyper_parallel.models._transformers.auto_model"
_CONFIG_MODULE = "hyper_parallel.models._transformers.config_resolver"


class TestPretrainedGenerationConfig(unittest.TestCase):
    """Load tiny real causal models from local files without network or accelerators."""

    def setUp(self) -> None:
        """Create model weights whose architectural EOS differs from generation metadata."""
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.config = Qwen3Config.from_dict({
            "vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 8, "max_position_embeddings": 32, "tie_word_embeddings": False,
            "eos_token_id": 2, "pad_token_id": 0,
        })
        self.source = Qwen3ForCausalLM(self.config)
        self.config.save_pretrained(self.directory)
        save_file(self.source.state_dict(), str(self.directory / "model.safetensors"))
        self.defaults = GenerationConfig(
            eos_token_id=[2, 3], pad_token_id=3, do_sample=True,
            temperature=0.6, top_k=20, top_p=0.95,
        )

    def _load_model(self, **kwargs: object) -> Qwen3ForCausalLM:
        """Run the public deferred loading path on CPU with only local assets."""
        with patch(_MODEL_MODULE + "._current_device", return_value=torch.device("cpu")):
            return HyperAutoModelForCausalLM.from_pretrained(
                str(self.directory), force_hf=True, local_files_only=True,
                torch_dtype="float32", attn_implementation="eager", **kwargs,
            )

    def test_generation_file_overrides_architectural_defaults_after_weight_loading(self) -> None:
        """Preserve multiple EOS IDs and the model owner's sampling defaults."""
        self.defaults.save_pretrained(self.directory)

        model = self._load_model()

        self.assertEqual(model.generation_config.eos_token_id, [2, 3])
        self.assertEqual(model.generation_config.pad_token_id, 3)
        self.assertTrue(model.generation_config.do_sample)
        self.assertEqual(model.generation_config.temperature, 0.6)
        self.assertEqual(model.generation_config.top_k, 20)
        self.assertEqual(model.generation_config.top_p, 0.95)
        for name, expected in self.source.state_dict().items():
            torch.testing.assert_close(model.state_dict()[name], expected, rtol=0, atol=0)

    def test_absent_generation_file_preserves_constructor_defaults(self) -> None:
        """A repository without the optional file remains loadable."""
        model = self._load_model()

        self.assertEqual(model.generation_config.eos_token_id, 2)
        self.assertEqual(model.generation_config.pad_token_id, 0)
        self.assertEqual(model.generation_config.do_sample, self.source.generation_config.do_sample)

    def test_malformed_generation_file_is_not_treated_as_absent(self) -> None:
        """Surface JSON errors before returning a model with unintended defaults."""
        (self.directory / "generation_config.json").write_text("{invalid", encoding="utf-8")

        with self.assertRaisesRegex(OSError, "valid JSON"):
            self._load_model()

    def test_explicit_generation_config_is_copied_and_survives_weight_reload(self) -> None:
        """An explicit override bypasses the file and is not overwritten by checkpoint loading."""
        (self.directory / "generation_config.json").write_text("{invalid", encoding="utf-8")
        override = GenerationConfig(eos_token_id=[4, 5], pad_token_id=0, do_sample=False, max_new_tokens=7)

        model = self._load_model(generation_config=override)
        load_pretrained_weights(model, self.directory)

        self.assertIsNot(model.generation_config, override)
        self.assertEqual(model.generation_config.eos_token_id, [4, 5])
        self.assertEqual(model.generation_config.max_new_tokens, 7)
        self.assertFalse(model.generation_config.do_sample)
        override.eos_token_id.append(6)
        self.assertEqual(model.generation_config.eos_token_id, [4, 5])

    def test_from_config_does_not_resolve_generation_files(self) -> None:
        """Random initialization keeps its constructor configuration without repository I/O."""
        self.defaults.save_pretrained(self.directory)
        self.config.name_or_path = str(self.directory)
        with patch(_MODEL_MODULE + "._current_device", return_value=torch.device("cpu")), \
                patch(_MODEL_MODULE + ".get_hf_generation_config",
                      side_effect=AssertionError("unexpected generation metadata I/O")):
            model = HyperAutoModelForCausalLM.from_config(
                self.config, torch_dtype="float32", attn_implementation="eager",
            )

        self.assertEqual(model.generation_config.eos_token_id, 2)

    def test_subfolder_and_download_settings_are_preserved(self) -> None:
        """Resolve the requested repository location, then parse exactly the resolved local file."""
        nested = self.directory / "nested"
        self.defaults.save_pretrained(nested)
        local = get_hf_generation_config(str(self.directory), subfolder="nested", local_files_only=True)
        self.assertEqual(local.eos_token_id, [2, 3])
        settings = {
            "cache_dir": "/test/cache", "revision": "revision-name", "token": "test-token",
            "local_files_only": True, "subfolder": "nested", "force_download": False,
        }
        with patch(_CONFIG_MODULE + ".cached_file", return_value=str(nested / "generation_config.json")) as cached:
            resolved = get_hf_generation_config("test/model", torch_dtype="float32", **settings)
        cached.assert_called_once_with(
            "test/model", "generation_config.json", _raise_exceptions_for_missing_entries=False, **settings,
        )
        self.assertEqual(resolved.eos_token_id, [2, 3])

    def test_access_errors_and_invalid_explicit_configuration_surface(self) -> None:
        """Do not replace access failures or invalid overrides with constructor defaults."""
        with patch(_CONFIG_MODULE + ".cached_file", side_effect=OSError("access denied")):
            with self.assertRaisesRegex(OSError, "access denied"):
                get_hf_generation_config("test/model")
        with self.assertRaisesRegex(ValueError, "transformers.GenerationConfig"):
            get_hf_generation_config(str(self.directory), generation_config={"max_new_tokens": 7})
