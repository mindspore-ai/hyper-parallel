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
"""Exercise the Qwen4-MoE VLM recipe on a small, local checkpoint."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
import transformers
from safetensors.torch import save_file
from torch.fx.experimental.proxy_tensor import make_fx

from hyper_parallel import init_empty_weights
from hyper_parallel.data.omni import build_online_omni_mapping_dataset
from hyper_parallel.trainer.config.parser import parse_training_args

if find_spec("transformers.models.qwen4_moe"):
    from hyper_parallel.models.qwen4_moe_exp import modeling_qwen4_moe
    from examples.training_demo.qwen4_moe_exp.train import _tiny_config
else:
    _tiny_config = modeling_qwen4_moe = None


_RECIPE = Path(__file__).resolve().parents[4] / "hyper_parallel/models/qwen4_moe_exp/recipes/train_vl.yaml"


@unittest.skipUnless(find_spec("transformers.models.qwen4_moe"), "requires Transformers with Qwen4-MoE")
class TestVLMTraining(unittest.TestCase):
    """Exercise the VLM recipe with local CPU fixtures."""

    def test_attention_mask_replay(self) -> None:
        """
        Feature: Validate unpadded inputs during graph execution.
        Description: Trace once with an all-ones mask and replay with different token values and padding.
        Expectation: Valid batches match eager loss and gradients. A padded batch fails on replay.
        """
        validate = modeling_qwen4_moe._validate_attention_mask  # pylint: disable=protected-access

        def masked_loss(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            validate(mask)
            return hidden.square().mean()

        mask = torch.ones(2, 4, dtype=torch.long)
        graph = make_fx(masked_loss, tracing_mode="fake")(torch.ones(2, 4, requires_grad=True), mask)
        for offset in range(3):
            hidden = (torch.arange(8, dtype=torch.float32).reshape(2, 4) + offset).requires_grad_()
            eager = masked_loss(hidden, mask)
            replay = graph(hidden, mask)
            torch.testing.assert_close(replay, eager)
            torch.testing.assert_close(torch.autograd.grad(replay, hidden), torch.autograd.grad(eager, hidden))

        validate(None)
        with self.assertRaises(ValueError):
            validate(mask.flatten())
        padded = mask.clone()
        padded[1, -1] = 0
        for run in (masked_loss, graph):
            with self.assertRaisesRegex(RuntimeError, "unpadded"):
                run(torch.ones(2, 4), padded)

    def test_meta_rotary_embedding(self) -> None:
        """
        Feature: Model construction for offline code generation.
        Description: Build the local decoder with both parameters and buffers on meta.
        Expectation: Rotary frequencies stay on the token embedding device.
        """
        config = _tiny_config()
        with init_empty_weights(include_buffers=True):
            decoder = modeling_qwen4_moe.build_model(config).model
        frequency = decoder.rotary_emb.inv_freq
        self.assertTrue(frequency.is_meta, f"Expected meta frequencies, got {frequency.device}")

    def test_mixed_precision_ple(self) -> None:
        """
        Feature: Mixed precision PLE projection.
        Description: Feed FP32 table rows and residual streams to a BF16 PLE block.
        Expectation: Projected values match a resident BF16 table, including the convolution output.
        """
        text = _tiny_config()
        ple = modeling_qwen4_moe.build_model(text).model.layers[0].ple.bfloat16()
        ids = torch.arange(16).view(1, -1)
        hidden = torch.randn(1, 16, text.hidden_size * text.hc_count)
        expected = ple(hidden, ids)
        ple.ple_embedding.ngram_embedding.float()
        actual = ple(hidden, ids)
        self.assertEqual(actual.dtype, torch.bfloat16, f"Expected BF16 output, got {actual.dtype}")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @staticmethod
    def _save_checkpoint(path: str) -> dict[str, torch.Tensor]:
        """Write a composite checkpoint with the published PLE shard layout."""
        config = transformers.AutoConfig.for_model(
            "qwen4_moe",
            text_config={
                **_tiny_config().to_dict(), "use_cache": True,
                "split_ngram_parts": 128, "make_ngram_vocab_size_divisible_by": 512,
            },
            vision_config={
                "depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4,
                "out_hidden_size": 32, "patch_size": 4, "spatial_merge_size": 1,
                "temporal_patch_size": 2, "num_position_embeddings": 16,
            },
            image_token_id=120, video_token_id=121, vision_start_token_id=122, vision_end_token_id=123,
            architectures=["Qwen4MoeForConditionalGeneration"],
        )
        expected = modeling_qwen4_moe.build_model(config).state_dict()
        state = expected.copy()
        key = next(name for name in state if name.endswith("ngram_embedding.weight"))
        table = state.pop(key)
        for index, shard in enumerate(table.chunk(config.text_config.split_ngram_parts)):
            state[key.replace(".weight", f".shard_{index}.weight")] = shard
        config.save_pretrained(path)
        save_file(state, f"{path}/model.safetensors", metadata={"format": "pt"})
        return expected

    def test_vlm_recipe(self) -> None:
        """
        Feature: Load a composite checkpoint through the training YAML.
        Description: Trace the local model factory and compare every restored tensor with the checkpoint.
        Expectation: AutoModel invokes the factory once, disables caching and freezes only the n-gram table.
        """
        with TemporaryDirectory() as path:
            expected = self._save_checkpoint(path)
            config = parse_training_args([str(_RECIPE), f"--model.pretrained_model_name_or_path={path}"])
            with patch.object(modeling_qwen4_moe, "build_model", wraps=modeling_qwen4_moe.build_model) as factory:
                model = config.model.build(
                    peft_config=config.peft, activation_checkpoint=config.activation_checkpoint,
                    compile_config=config.compile, model_init_dtype=config.model_init_dtype,
                )
            factory.assert_called_once_with(model.config)
        self.assertIsInstance(model, modeling_qwen4_moe.Qwen4MoeForConditionalGeneration,
                              f"Unexpected model type: {type(model)}")
        self.assertFalse(model.config.text_config.use_cache, f"Unexpected cache: {model.config.text_config.use_cache}")
        torch.testing.assert_close(model.state_dict(), expected, rtol=0, atol=0)
        frozen = [name for name, param in model.named_parameters() if not param.requires_grad]
        expected_names = ["model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight"]
        self.assertEqual(frozen, expected_names, f"Expected {expected_names}, got {frozen}")

    def test_omni_supervision(self) -> None:
        """
        Feature: Online SFT through the recipe's Omni transform.
        Description: Supply processor outputs for a prompt and a complete conversation.
        Expectation: Only the assistant reply contributes to loss for text and image-text examples.
        """
        dataset = parse_training_args([str(_RECIPE)]).dataset
        self.assertIs(dataset.target.callable, build_online_omni_mapping_dataset,
                      f"Unexpected dataset target: {dataset.target.callable}")
        processor = Mock()
        transform = dataset.data_transform.build(
            processor=processor, training_mode=dataset.training_mode, max_seq_len=dataset.data_config["max_seq_len"],
        )
        for image in (False, True):
            with self.subTest(image=image):
                content = [{"type": "text", "text": "Describe the scene."}]
                if image:
                    content.insert(0, {"type": "image", "image": "scene.png"})
                messages = [{"role": "user", "content": content}, {"role": "assistant", "content": "Sunny."}]
                processor.apply_chat_template.side_effect = [
                    {
                        "input_ids": torch.tensor([[1, 2, 3, 4]]),
                        "mm_token_type_ids": torch.tensor([[0, int(image), 0, 0]]),
                    },
                    {"input_ids": torch.tensor([[1, 2]])},
                ]
                sample = transform.encode_sample({"messages": messages})
                torch.testing.assert_close(sample["labels"], torch.tensor([-100, -100, 3, 4]))

    def test_conversation_gradients(self) -> None:
        """
        Feature: Text and image-text SFT on the same VLM.
        Description: Mask the prompt and supervise only the assistant tokens for both modalities.
        Expectation: Text skips vision, while image-text backpropagates through both towers.
        """
        with TemporaryDirectory() as path:
            self._save_checkpoint(path)
            config = parse_training_args([str(_RECIPE), f"--model.pretrained_model_name_or_path={path}"])
            model = config.model.build(model_init_dtype=config.model_init_dtype)

        vision = model.model.visual.patch_embed.proj.weight
        language = model.model.language_model.embed_tokens.weight
        ids = torch.arange(8).view(1, -1)
        labels = ids.clone()
        labels[:, :-2] = -100
        model(input_ids=ids, labels=labels).loss.backward()
        self.assertIsNone(vision.grad, f"Text produced a vision gradient: {vision.grad}")
        self.assertIsNotNone(language.grad, f"Text embedding gradient is {language.grad}")
        model.zero_grad(set_to_none=True)

        ids = torch.tensor([[1, 122, 120, 120, 120, 120, 123, 2, 3]])
        labels = ids.clone()
        labels[:, :-2] = -100
        output = model(
            input_ids=ids, labels=labels, pixel_values=torch.randn(4, 96),
            image_grid_thw=torch.tensor([[1, 2, 2]]), mm_token_type_ids=(ids == 120).long(),
        )
        output.loss.backward()
        for name, param in (("vision", vision), ("language", language)):
            self.assertIsNotNone(param.grad, f"Missing {name} gradient: {param.grad}")
            norm = param.grad.norm()
            self.assertTrue(torch.isfinite(norm) and norm > 0, f"Expected finite positive {name} norm, got {norm}")
