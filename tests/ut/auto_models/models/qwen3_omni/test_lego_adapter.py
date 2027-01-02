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
"""Compare a real tiny Thinker with and without scheduled vision and audio."""

import unittest
from fnmatch import fnmatch
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.distributed.encoder_parallel import EncoderParallelConfig, build_encoder_parallel_runtime
from hyper_parallel.distributed.encoder_parallel.integrated_vision import has_vision_plan
from hyper_parallel.lego.lego_config import LegoConfig
from hyper_parallel.lego.lego_runtime import LegoRuntime
from hyper_parallel.models._transformers import HyperAutoModelForMultimodalLM
from hyper_parallel.models.qwen3_omni.qwen3_omni_modeling import Qwen3OmniMoeAudioEncoder
from hyper_parallel.models.registry import resolve_model_adapter
from hyper_parallel.trainer.config.resolver import resolve_config
from tests.ut.auto_models.models.qwen3_omni.test_qwen3_omni_full_network import _tiny_omni_config


def _build_thinker(freeze_config=None):
    config = _tiny_omni_config()
    config.architectures = ["Qwen3OmniMoeForConditionalGeneration"]
    thinker = config.thinker_config
    thinker.image_token_id = 120
    thinker.video_token_id = 121
    thinker.audio_token_id = 122
    vision = thinker.vision_config
    vision.deepstack_visual_indexes = [0]
    vision.patch_size = 2
    vision.temporal_patch_size = 2
    vision.intermediate_size = 32
    return HyperAutoModelForMultimodalLM.from_config(
        config, torch_dtype=torch.float32, attn_implementation="eager", freeze_config=freeze_config
    ).cpu().eval()


class TestOmniLego(unittest.TestCase):
    """Use the same weights and inputs across both execution paths."""

    def test_recipe(self) -> None:
        """
        Feature: Qwen3-Omni LEGO configuration
        Description: Resolve the default recipe, opt into grouped execution and enable compilation.
        Expectation: The default stays monolithic and the staged recipe requires eager execution.
        """
        root = Path(__file__).resolve().parents[5]
        path = root / "hyper_parallel/models/qwen3_omni/recipe/qwen3_omni_single.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertIsNone(resolve_config(raw).lego)
        raw["training"]["global_batch_size"] = 32
        sizes = {"vision": 2, "audio": 4}
        raw["lego"] = {"schedule": "grouped_encoder", "group_size": sizes}
        raw["model"]["freeze_config"] = ["thinker.visual", "thinker.audio_tower"]
        config = resolve_config(raw)
        self.assertEqual(config.lego, LegoConfig("grouped_encoder", sizes))
        self.assertEqual(config.model.freeze_config, raw["model"]["freeze_config"])
        raw["accelerator"]["encoder_parallel"] = {
            "vision": {"enabled": True, "encoder_cp_size": 2},
            "audio": {"enabled": True, "encoder_cp_size": 1},
        }
        parallel = resolve_config(raw).accelerator.encoder_parallel
        self.assertTrue(parallel.enabled)
        self.assertEqual(parallel.encoder_cp_size, 2)
        self.assertEqual(parallel.audio.encoder_cp_size, 1)
        raw["compile"]["enabled"] = True
        with self.assertRaisesRegex(ValueError, "eager mode"):
            resolve_config(raw)

    def test_audio_isolation(self) -> None:
        """
        Feature: Packed audio isolation
        Description: Vary a neighboring clip and differentiate only the first clip's output.
        Expectation: The first clip agrees with standalone encoding and has no gradient into its neighbor.
        """
        for backend in ("eager", "sdpa"):
            torch.manual_seed(10)
            config = _tiny_omni_config().thinker_config.audio_config
            config._attn_implementation = backend
            tower = Qwen3OmniMoeAudioEncoder(config).cpu().eval()
            # Fresh zero biases can hide contamination from padded convolution outputs.
            with torch.no_grad():
                for conv in (tower.conv2d1, tower.conv2d2):
                    conv.bias.fill_(0.1)
                    conv.weight.normal_(0, 0.12)
            for frames in (8, 9, 12, 101):
                with self.subTest(backend=backend, frames=frames):
                    first = torch.randn(config.num_mel_bins, frames, requires_grad=True)
                    second = torch.randn(config.num_mel_bins, 16, requires_grad=True)
                    lengths = torch.tensor([frames, 16])
                    single = tower(first, feature_lens=lengths[:1]).last_hidden_state
                    packed = tower(torch.cat((first, second), dim=1), feature_lens=lengths).last_hidden_state
                    prefix = packed[:len(single)]
                    grad_first, grad_second = torch.autograd.grad(prefix.square().sum(), (first, second))
                    self.assertGreater(grad_first.abs().sum().item(), 0)
                    self.assertEqual(grad_second.count_nonzero().item(), 0)
                    torch.testing.assert_close(prefix, single, atol=1e-7, rtol=1e-5)
                    changed = tower(torch.cat((first, second * 10), dim=1), feature_lens=lengths)
                    torch.testing.assert_close(changed.last_hidden_state[:len(single)], prefix, atol=0, rtol=0)

    def test_grouped_media(self) -> None:
        """
        Feature: Qwen3-Omni grouped vision and audio
        Description: Compare mixed image, video, packed audio and padded audio against a tiny Thinker.
        Expectation: Trainable gradients and updates match the baseline, frozen weights remain unchanged.
        """
        torch.manual_seed(8)
        batches = []
        for frames in (8, 16, 8, 16):
            batch = {
                "input_ids": torch.tensor([[1, 120] + [122] * (frames // 8) + [121, 2]]),
                "pixel_values": torch.randn(4, 24),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
                "pixel_values_videos": torch.randn(4, 24),
                "video_grid_thw": torch.tensor([[1, 2, 2]]),
                "input_features": torch.randn(frames, 8),
                "audio_feature_lengths": torch.tensor([frames]),
                "use_cache": False,
            }
            if frames == 16:
                batch["input_features"] = torch.nn.functional.pad(batch["input_features"].t()[None], (0, 2))
                batch["feature_attention_mask"] = torch.tensor([[1] * frames + [0, 0]])
                del batch["audio_feature_lengths"]
            batches.append(batch)
        text = ["thinker.model", "thinker.lm_head"]
        vision = ["thinker.visual"]
        audio = ["thinker.audio_tower"]
        backbones = ["thinker.visual.patch_embed", "thinker.visual.pos_embed", "thinker.visual.blocks",
                     "thinker.audio_tower.conv*", "thinker.audio_tower.layers", "thinker.audio_tower.ln_post"]
        for frozen in ([], vision, audio, text, vision + audio, text + vision, text + audio,
                       backbones, text + backbones, ["thinker.visual.merger*", "thinker.audio_tower.proj*"]):
            with self.subTest(frozen=frozen):
                self._compare_training_step(batches, frozen)

    def _compare_training_step(self, batches, frozen):
        model = _build_thinker(frozen).train()
        initial = {name: p.detach().clone() for name, p in model.named_parameters()}
        for pattern in frozen:
            modules = [module for name, module in model.named_modules() if fnmatch(name, pattern)]
            self.assertTrue(modules, pattern)
            for module in modules:
                self.assertFalse(any(p.requires_grad for p in module.parameters()), pattern)

        def run(schedule=None):
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    parameter.copy_(initial[name])

            def forward(inputs):
                logits = model(**inputs).logits
                logits.square().mean().backward()
                return logits.detach()

            if schedule is None:
                outputs = [forward(batch) for batch in batches]
            else:
                runtime = LegoRuntime.from_model(model, LegoConfig(schedule, {"vision": 2, "audio": 4}))

                def decode(index, features):
                    return forward(runtime.adapter.build_decoder_inputs(batches[index], features))

                outputs = runtime.run_window(batches, decode)
            gradients = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
            torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.01).step()
            updated = {name: p.detach().clone() for name, p in model.named_parameters()}
            for name, parameter in model.named_parameters():
                if not parameter.requires_grad:
                    self.assertIsNone(parameter.grad, name)
                    self.assertTrue(torch.equal(updated[name], initial[name]), name)
            for branch in (model.thinker.visual, model.thinker.audio_tower, model.thinker.model):
                if any(p.requires_grad for p in branch.parameters()):
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in branch.parameters()))
            return outputs, gradients, updated

        expected = run()
        for schedule in ("grouped_encoder", "interleaved_1f1b"):
            with self.subTest(schedule=schedule):
                actual = run(schedule)
                torch.testing.assert_close(actual[0], expected[0], atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(actual[1:], expected[1:], atol=1e-6, rtol=1e-4)

    def test_single_rank_vision_plan(self) -> None:
        """
        Feature: Integrated visual projection
        Description: Run native transport planning with one rank and malformed mixed layouts.
        Expectation: Local projections match, padded dummy edges are finite and invalid groups fail early.
        """
        model = _build_thinker()
        mesh = init_device_mesh("cpu", (1, 1, 1), mesh_dim_names=("dp", "cp", "tp"),
                                rank_list=(0,), init_backend=False)
        context = SimpleNamespace(device_mesh=mesh, cp_size=1, tp_size=1, cp_rank=0, tp_rank=0,
                                  pp_size=1, sequence_parallel=False, loss_parallel=False)
        encoder = build_encoder_parallel_runtime(
            config=EncoderParallelConfig(enabled=True), mesh_context=context, model=model,
            model_adapter_spec=resolve_model_adapter(model), execution_options={},
        )
        batch = {
            "input_ids": torch.tensor([[1, 120, 2]]), "pixel_values": torch.randn(4, 24),
            "image_grid_thw": torch.tensor([[1, 2, 2]]), "use_cache": False,
        }
        plan = encoder.finalize_plan(*encoder.preflight_batch(batch))
        planned = dict(batch, encoder_parallel_plan=plan)
        root_calls = []
        with torch.no_grad(), model.register_forward_pre_hook(lambda *_: root_calls.append(True)):
            actual = model(**planned).logits
            self.assertEqual(len(root_calls), 1)
            torch.testing.assert_close(actual, model(**batch).logits, atol=2e-6, rtol=2e-5)
        rows = torch.full((1, 32), 65000., dtype=torch.float16, requires_grad=True)
        _, anchor = plan.route_projected(rows)
        self.assertEqual(anchor.item(), 0)
        anchor.backward()
        self.assertEqual(rows.grad.count_nonzero(), 0)
        for group in ([batch, planned], [planned, batch]):
            with self.assertRaisesRegex(ValueError, "same transport"):
                has_vision_plan(group)
        with self.assertRaisesRegex(ValueError, "require an encoder_parallel_plan"):
            has_vision_plan([{"encoder_parallel_inputs": object()}])
        with self.assertRaisesRegex(ValueError, "dtype"):
            encoder.preflight_batch(dict(batch, pixel_values_videos=torch.randn(4, 24).half()))
