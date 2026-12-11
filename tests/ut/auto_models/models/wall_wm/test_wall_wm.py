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
"""Compact WALL-WM adapter, initialization, LoRA and checkpoint regressions."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from safetensors.torch import load_file
from torch.utils.checkpoint import DefaultDeviceType
from transformers.initialization import no_init_weights

from hyper_parallel import init_empty_weights
from hyper_parallel.components.ops import ops
from hyper_parallel.models._transformers.model_builder import _move_model_to_device
from hyper_parallel.models.wall_wm.adapter.checkpoint import save_upstream_lora
from hyper_parallel.models.wall_wm.adapter.fsdp import fsdp_wrap_modules
from hyper_parallel.models.wall_wm.adapter.loss import WallWMLoss
from hyper_parallel.models.wall_wm.adapter.provider import WallWMModelProvider
from hyper_parallel.models.wall_wm.configuration_wall_wm import WallWMConfig
from hyper_parallel.models.wall_wm.modeling.wan_text_encoder import WanTextEncoder
from hyper_parallel.models.wall_wm.modeling.wan_video import _at_resize_2d
from hyper_parallel.models.wall_wm.modeling_wall_wm import WallWMForActionTraining
from hyper_parallel.models.wall_wm.ops import rmsnorm, rope
from hyper_parallel.models.wall_wm.pipeline.prompter import WanPrompter
from tests.common.op_precision import PrecisionCase, check_case


def _rms_reference(states, weight, eps=1e-6):
    values = states.float()
    return (weight * (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps))).to(states.dtype)


class TestWallWM(unittest.TestCase):
    """Keep a small set of real model boundaries without datasets or accelerators."""

    def setUp(self) -> None:
        """Isolate RNG, backend selection, CPU checkpointing and temporary assets."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(ops.set_backends, ops.get_backends())
        self.addCleanup(DefaultDeviceType.set_device_type, DefaultDeviceType.get_device_type())
        torch.manual_seed(42)
        torch.set_num_threads(2)
        DefaultDeviceType.set_device_type("cpu")
        ops.set_backends({"rms_norm": "native", "rope": "native"})
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.cache = self.directory / "text.pt"
        torch.save({"test": torch.randn(1, 4, 128)}, self.cache)

    def _config(self, **overrides) -> WallWMConfig:
        options = {
            "random_init": True, "text_feature_cache_path": str(self.cache),
            "trainable_models": ["dit", "action_transformer"],
            "enable_action": True, "action_dim": 20, "action_transformer_dim": 64,
            "separate_flow_matching": True, "action_batch_size": 1,
            "view_as_tokens": True, "multi_views": True, "num_views": 3, "state_attn": True,
            "zero_init_action_output": True, "zero_init_cross_attn_o": True,
            "init_action_from_dit": True, "init_cross_attn_q_from_dit": True,
            "action_video_block_mapping": ",".join(map(str, range(30))),
            "random_init_config": {
                "dit": {"dim": 96, "num_heads": 3, "ffn_dim": 256, "freq_dim": 32, "text_dim": 128},
                "vae": {"dim": 8, "dec_dim": 8},
            },
        }
        options.update(overrides)
        return WallWMConfig(compute_dtype="float32", model_kwargs=options)

    @staticmethod
    def _inputs() -> dict:
        return {
            "input_latents": torch.randn(3, 48, 2, 4, 4), "noise": torch.randn(3, 48, 2, 4, 4),
            "context": torch.randn(3, 4, 128), "num_views": 3, "view_ids": torch.tensor([[0, 1, 2]]),
            "actions": torch.randn(1, 5, 20), "agent_pos": torch.randn(1, 1, 20),
            "fuse_vae_embedding_in_latents": True, "use_gradient_checkpointing": True,
        }

    def test_trainer_adapter_contracts(self) -> None:
        """Retain config serialization, scalar loss and supported FSDP boundaries."""
        original = self._config(lora_rank=16)
        restored = WallWMConfig.from_dict(original.to_dict())
        self.assertEqual(restored.native_model_config().lora_rank, 16)
        total = torch.tensor(3.0, requires_grad=True)
        self.assertIs(WallWMLoss()({"total_loss": total, "action_loss": total.detach()}), total)
        with self.assertRaisesRegex(ValueError, "scalar"):
            WallWMLoss()({"total_loss": torch.ones(2)})
        with self.assertRaisesRegex(ValueError, "DP/FSDP"):
            WallWMModelProvider.prepare(SimpleNamespace(mesh_context=SimpleNamespace(cp_size=2)))
        with self.assertRaisesRegex(ValueError, "original PEFT"):
            WallWMModelProvider.prepare(SimpleNamespace(), peft_config={})
        pipe = SimpleNamespace(dit=SimpleNamespace(blocks=[object(), object()]), action_transformer=object())
        units = fsdp_wrap_modules(SimpleNamespace(pipe=pipe))
        self.assertIn("pipe.dit.blocks.1", units)
        self.assertIn("pipe.action_transformer", units)
        self.assertNotIn("pipe.vae", units)

    def test_prompt_padding_and_cache_order(self) -> None:
        """Keep UMT5 padding zero and cached conditioning in batch order."""
        prompter = WanPrompter(skip_text_encoder=True)
        ids, mask = torch.tensor([[1, 2, 0], [3, 0, 0]]), torch.tensor([[1, 1, 0], [1, 0, 0]])
        prompter.skip_text_encoder = False
        prompter.tokenizer = Mock(return_value=(ids, mask))
        prompter.fetch_models(Mock(return_value=torch.ones(2, 3, 2)))
        expected = torch.tensor([[[1., 1.], [1., 1.], [0., 0.]], [[1., 1.], [0., 0.], [0., 0.]]])
        torch.testing.assert_close(prompter.encode_prompt(["first", "second"], device="cpu"), expected, rtol=0, atol=0)
        prompter.skip_text_encoder = True
        prompter.text_feature_cache = {"first": torch.ones(1, 2, 3), "second": torch.zeros(1, 2, 3)}
        expected = torch.stack((torch.zeros(2, 3), torch.ones(2, 3)))
        torch.testing.assert_close(prompter.encode_prompt(["second", "first"], device="cpu"), expected, rtol=0, atol=0)
        with self.assertRaisesRegex(RuntimeError, "cache miss"):
            prompter.encode_prompt("missing", device="cpu")

    def test_meta_initialization_and_backward(self) -> None:
        """Restore all 30 coupled blocks and VAE buffers before the first backward."""
        with no_init_weights(), init_empty_weights():
            model = WallWMForActionTraining(self._config())
            model.pipe.text_encoder = WanTextEncoder(
                vocab=32, dim=32, dim_attn=32, dim_ffn=64, num_heads=4, num_layers=2,
            ).requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "Materialize"):
            model.initialize_weights()
        self.assertTrue(all(parameter.is_meta for parameter in model.parameters()))
        mean = model.pipe.vae._mean_buf.clone()
        model = _move_model_to_device(model, True, torch.device("cpu"))
        model.initialize_weights()
        conditioning = model.pipe.text_encoder(torch.tensor([[1, 2, 3]]), torch.ones(1, 3))
        self.assertTrue(torch.isfinite(conditioning).all().item())
        self.assertEqual(len(model.pipe.dit.blocks), 30)
        self.assertEqual(len(model.pipe.action_transformer.blocks), 30)
        torch.testing.assert_close(model.pipe.vae._mean_buf, mean, rtol=0, atol=0)
        self.assertIs(model.pipe.vae.scale[0], model.pipe.vae._mean_buf)
        for source, target in zip(model.pipe.dit.blocks, model.pipe.action_transformer.blocks):
            torch.testing.assert_close(target.self_attn.q.weight,
                                       _at_resize_2d(source.self_attn.q.weight, 64, 64), rtol=0, atol=0)
            torch.testing.assert_close(target.cross_attn.q.weight, target.self_attn.q.weight, rtol=0, atol=0)
            torch.testing.assert_close(source.view_attn.q.weight, source.self_attn.q.weight, rtol=0, atol=0)
            self.assertEqual(torch.count_nonzero(target.cross_attn.o.weight).item(), 0)
            self.assertEqual(torch.count_nonzero(source.view_projector.weight).item(), 0)
        self.assertEqual(torch.count_nonzero(model.pipe.action_transformer.action_decoder[-1].weight).item(), 0)
        state = deepcopy(model.state_dict())
        model.initialize_weights()
        torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)
        output = model(inputs=self._inputs())
        output.total_loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(torch.isfinite(output.total_loss).item())
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertTrue(any(torch.count_nonzero(g).item() > 0 for g in gradients))

    def test_lora_gradient_and_upstream_export(self) -> None:
        """Propagate action loss through frozen weights and retain native adapter keys."""
        config = self._config(trainable_models=[], lora_base_model="dit", lora_rank=16,
                              lora_target_modules="q,k,v,o,ffn.0,ffn.2", detach_video_features=False,
                              ignore_video_loss=True, zero_init_action_output=False, zero_init_cross_attn_o=False)
        with no_init_weights(), init_empty_weights():
            model = WallWMForActionTraining(config)
        model = _move_model_to_device(model, True, torch.device("cpu"))
        model.initialize_weights()
        parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.assertTrue(parameters)
        self.assertTrue(any(".lora_B." in name for name in parameters))
        self.assertTrue(all(torch.count_nonzero(p).item() == 0 for n, p in parameters.items() if ".lora_B." in n))
        model(inputs=self._inputs()).total_loss.backward()
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad).item() > 0 for p in parameters.values()))
        self.assertTrue(all("pipe.dit." in name for name in parameters))
        self.assertTrue(all(p.grad is None for p in model.pipe.action_transformer.parameters()))
        path = self.directory / "lora.safetensors"
        save_upstream_lora(model.state_dict(), str(path))
        expected = {n.removeprefix("pipe.dit."): p for n, p in model.state_dict().items() if ".lora_" in n}
        torch.testing.assert_close(load_file(path), expected, rtol=0, atol=0)

    def test_recomputation_preserves_both_loss_phases(self) -> None:
        """Compare partial/off checkpointing with full checkpointing through AdamW updates."""
        for stride in (2, 0):
            with self.subTest(stride=stride):
                baseline = WallWMForActionTraining(self._config(
                    detach_video_features=True, vga_post_training=True, video_train_anchors=[45],
                    video_train_window=10, local_alignment_pe=True))
                candidate = deepcopy(baseline)
                models = (baseline, candidate)
                optimizers = [torch.optim.AdamW((p for p in m.parameters() if p.requires_grad), lr=7e-5,
                              betas=(0.95, 0.999), eps=1e-8, weight_decay=0.01) for m in models]
                inputs = self._inputs()
                for step in range(2):
                    losses, gradients, counts = [], [], []
                    for model, optimizer, selected in zip(models, optimizers, (1, stride)):
                        torch.manual_seed(42 + step)
                        values = deepcopy(inputs)
                        values.update(use_gradient_checkpointing=selected != 0,
                                      gradient_checkpointing_stride=max(1, selected))
                        with patch(
                            "torch.utils.checkpoint.checkpoint", wraps=torch.utils.checkpoint.checkpoint,
                        ) as calls:
                            output = model(inputs=values, global_step=step)
                            output.loss.backward()
                        counts.append(calls.call_count)
                        losses.append(output.loss.detach())
                        gradients.append({n: p.grad.clone() if p.grad is not None else None
                                          for n, p in model.named_parameters() if p.requires_grad})
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    self.assertEqual(counts, [30, 15 if stride else 0])
                    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
                    torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)
                    torch.testing.assert_close(baseline.state_dict(), candidate.state_dict(), rtol=0, atol=0)

    def test_native_operator_boundaries(self) -> None:
        """Protect FP32-affine gradients and both compact RoPE layouts with an exact tail."""
        for dtype in (torch.float32, torch.bfloat16):
            states = torch.randn(2, 3, 128, dtype=dtype, requires_grad=True)
            weight = torch.randn(128, requires_grad=True)
            check_case(PrecisionCase("rms_norm", "fp32_affine", "wall_affine", rmsnorm, _rms_reference,
                                     (states, weight), precision_dtype=dtype))
        states = torch.arange(8, dtype=torch.float64).reshape(1, 1, 1, 8)
        states[..., 4:] += 0.123456789
        for interleave, prefix in ((False, [-2., -3., 0., 1.]), (True, [-1., 0., -3., 2.])):
            expected = torch.cat((torch.tensor(prefix, dtype=states.dtype).reshape(1, 1, 1, 4), states[..., 4:]), -1)
            actual = rope(states, states, torch.zeros(1, 1, 2), torch.ones(1, 1, 2), interleave)
            torch.testing.assert_close(actual, (expected, expected), rtol=0, atol=0)
