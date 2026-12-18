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
"""Unit tests for the offline single-checkpoint LLM + HF SigLIP2 + Projector merger."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch

from hyper_parallel.components.modules.vision import (
    PerceptionProjectorConfig,
    Siglip2VisionConfig,
    Siglip2VisionTransformer,
)
from hyper_parallel.tools.checkpoint.merge_siglip2_vlm_ckpt import (
    MergeCheckpointOptions,
    iter_safetensors_dir,
    merge_siglip2_vlm_checkpoint,
    write_safetensors_file,
)


def _create_synthetic_siglip2_ckpt(
    ckpt_dir: Path,
    *,
    patch_size: int = 8,
    pos_grid: int = 4,
    with_prefix: bool = True,
) -> dict[str, torch.Tensor]:
    """Write a synthetic HF SigLIP2 safetensors checkpoint including extra head/text keys."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = Siglip2VisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=patch_size,
        position_embedding_size=pos_grid,
        projector=PerceptionProjectorConfig(output_hidden_size=24),
    )
    torch.manual_seed(7)
    tower = Siglip2VisionTransformer(cfg)
    prefix = "vision_model." if with_prefix else ""
    tensors: dict[str, torch.Tensor] = {
        f"{prefix}{name}": param.detach().clone()
        for name, param in tower.named_parameters()
    }
    # Add non-tower HF SigLIP2 keys that must be dropped cleanly.
    tensors[f"{prefix}head.probe"] = torch.randn(1, 1, 16)
    tensors["text_model.embeddings.weight"] = torch.randn(10, 16)
    tensors["logit_scale"] = torch.tensor(1.0)
    tensors["logit_bias"] = torch.tensor(-10.0)

    write_safetensors_file(tensors, ckpt_dir / "model.safetensors")
    (ckpt_dir / "config.json").write_text(
        json.dumps({
            "model_type": "siglip2",
            "vision_config": {
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_channels": 3,
                "patch_size": patch_size,
                "image_size": patch_size * pos_grid,
                "layer_norm_eps": 1e-6,
                "hidden_act": "gelu_pytorch_tanh",
            },
        }),
        encoding="utf-8",
    )
    return {name: param.detach().clone() for name, param in tower.named_parameters()}


def _create_synthetic_llm_ckpt(ckpt_dir: Path, *, target_arch: str) -> dict[str, torch.Tensor]:
    """Write a synthetic LLM checkpoint for either place_holder (12B) or glm5_next."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(11)
    if target_arch == "place_holder":
        tensors = {
            "model.embed_tokens.weight": torch.randn(64, 24),
            "model.layers.0.weight": torch.randn(24, 24),
            "lm_head.weight": torch.randn(64, 24),
        }
        config = {
            "architectures": ["PlaceHolderForCausalLM"],
            "model_type": "place_holder",
            "hidden_size": 24,
            "vocab_size": 64,
            "num_hidden_layers": 1,
            "tie_word_embeddings": False,
        }
    else:
        tensors = {
            "model.language_model.embed_tokens.weight": torch.randn(64, 24),
            "model.language_model.layers.0.weight": torch.randn(24, 24),
            "model.visual.old_patch.weight": torch.randn(8, 3, 4, 4),
            "lm_head.weight": torch.randn(64, 24),
        }
        config = {
            "architectures": ["Glm5NextForConditionalGeneration"],
            "model_type": "glm5_next",
            "image_token_id": 154854,
            "text_config": {
                "hidden_size": 24,
                "vocab_size": 64,
                "num_hidden_layers": 1,
            },
            "vision_config": {"model_type": "glm5_next_vision"},
        }
    write_safetensors_file(tensors, ckpt_dir / "model.safetensors")
    (ckpt_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (ckpt_dir / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>"}), encoding="utf-8")
    return tensors


class TestMergeSiglip2VlmCkpt(unittest.TestCase):
    """Verify streaming single-checkpoint merging, policies, sharding, and audit manifest."""

    def test_merge_place_holder_strict_and_multi_shard(self):
        """Merge 12B LLM + SigLIP2 under strict policy and verify multi-shard index & values."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            llm_dir = root / "llm"
            vis_dir = root / "vision"
            out_dir = root / "merged"

            llm_tensors = _create_synthetic_llm_ckpt(llm_dir, target_arch="place_holder")
            vis_tensors = _create_synthetic_siglip2_ckpt(vis_dir, patch_size=8, pos_grid=4, with_prefix=True)

            manifest = merge_siglip2_vlm_checkpoint(MergeCheckpointOptions(
                target_arch="place_holder",
                llm_ckpt=llm_dir,
                vision_ckpt=vis_dir,
                output_dir=out_dir,
                patch_size=8,
                position_embedding_size=4,
                spatial_merge_size=2,
                projector_hidden_size=40,
                use_image_newline=True,
                pos_embed_policy="strict",
                patch_embed_policy="strict",
                image_token_id=63,
                dtype="float32",
                max_shard_size="8KB",  # force multiple shards to test index.json
                seed=123,
            ))

            self.assertTrue((out_dir / "model.safetensors.index.json").exists())
            self.assertTrue((out_dir / "tokenizer_config.json").exists())
            self.assertTrue((out_dir / "merge_manifest.json").exists())
            self.assertEqual(manifest["counts"]["llm_copied"], 3)
            self.assertEqual(manifest["counts"]["vision_dropped"], 4)
            self.assertEqual(manifest["counts"]["projector_written"], 6)

            loaded = dict(iter_safetensors_dir(out_dir))
            self.assertTrue(torch.equal(loaded["model.language_model.embed_tokens.weight"],
                                        llm_tensors["model.embed_tokens.weight"]))
            self.assertTrue(torch.equal(loaded["lm_head.weight"], llm_tensors["lm_head.weight"]))
            for sub_key, expected in vis_tensors.items():
                self.assertTrue(torch.equal(loaded[f"model.visual.vision_tower.{sub_key}"], expected))
            self.assertEqual(tuple(loaded["model.visual.projector.conv1.weight"].shape), (40, 16, 2, 2))
            self.assertEqual(tuple(loaded["model.visual.projector.conv2.weight"].shape), (24, 40, 1, 1))
            self.assertEqual(tuple(loaded["model.visual.projector.image_newline"].shape), (24,))

            merged_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(merged_cfg["architectures"], ["PlaceHolderForConditionalGeneration"])
            self.assertEqual(merged_cfg["vision_config"]["vision_arch"], "siglip2")
            self.assertEqual(merged_cfg["vision_config"]["projector"]["mlp_hidden_size"], 40)

    def test_merge_glm5_next_drops_old_visual_and_supports_policies(self):
        """GLM-5.3-Next merge drops native model.visual.* and honors strict/interpolate/random policies."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            llm_dir = root / "glm"
            vis_dir = root / "vision"
            _create_synthetic_llm_ckpt(llm_dir, target_arch="glm5_next")
            _create_synthetic_siglip2_ckpt(vis_dir, patch_size=8, pos_grid=4, with_prefix=False)

            # Strict policy rejects mismatched position_embedding_size (4 -> 8).
            with self.assertRaises(ValueError):
                merge_siglip2_vlm_checkpoint(MergeCheckpointOptions(
                    target_arch="glm5_next",
                    llm_ckpt=llm_dir,
                    vision_ckpt=vis_dir,
                    output_dir=root / "fail_strict",
                    patch_size=8,
                    position_embedding_size=8,
                    projector_hidden_size=32,
                    pos_embed_policy="strict",
                ))

            # Interpolate policy resizes 4x4 -> 8x8 cleanly and drops old GLM visual keys.
            out_interp = root / "glm_interp"
            manifest = merge_siglip2_vlm_checkpoint(MergeCheckpointOptions(
                target_arch="glm5_next",
                llm_ckpt=llm_dir,
                vision_ckpt=vis_dir,
                output_dir=out_interp,
                patch_size=8,
                position_embedding_size=8,
                projector_hidden_size=32,
                pos_embed_policy="interpolate",
                dtype="bfloat16",
            ))
            self.assertEqual(manifest["llm_dropped_keys"], ["model.visual.old_patch.weight"])
            self.assertEqual(manifest["counts"]["vision_interpolated"], 1)
            loaded = dict(iter_safetensors_dir(out_interp))
            self.assertNotIn("model.visual.old_patch.weight", loaded)
            self.assertEqual(
                tuple(loaded["model.visual.vision_tower.embeddings.position_embedding.weight"].shape),
                (64, 16),
            )
            self.assertEqual(loaded["model.visual.projector.conv1.weight"].dtype, torch.bfloat16)

            # Random patch_embed_policy allows changing patch_size from 8 to 16.
            out_patch = root / "glm_patch16"
            manifest_p = merge_siglip2_vlm_checkpoint(MergeCheckpointOptions(
                target_arch="glm5_next",
                llm_ckpt=llm_dir,
                vision_ckpt=vis_dir,
                output_dir=out_patch,
                patch_size=16,
                position_embedding_size=6,
                projector_hidden_size=32,
                pos_embed_policy="random",
                patch_embed_policy="random",
            ))
            self.assertEqual(manifest_p["counts"]["vision_randomized"], 2)
            loaded_p = dict(iter_safetensors_dir(out_patch))
            self.assertEqual(
                tuple(loaded_p["model.visual.vision_tower.embeddings.patch_embedding.weight"].shape),
                (16, 3, 16, 16),
            )


if __name__ == "__main__":
    unittest.main()
