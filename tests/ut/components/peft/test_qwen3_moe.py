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
"""Hyper Qwen3-MoE LoRA agrees with an independent low-rank reference over aligned updates."""

import unittest
from unittest.mock import patch

import torch
import torch.optim.optimizer as torch_optimizer

from hyper_parallel.trainer.config.parallelism import ActivationCheckpointConfig
from tests.common.lora_validation import build_pair, token_batch


class TestQwen3MoeLora(unittest.TestCase):
    """Use learned routing, identical tensors and deterministic causal batches."""

    def setUp(self) -> None:
        """Require CPU optimizer updates to avoid accelerator device probes."""
        hardware_probe = patch.object(
            torch_optimizer, "_get_foreach_kernels_supported_devices",
            side_effect=AssertionError("CPU optimizer tests must not probe accelerator devices"),
        )
        hardware_probe.start()
        self.addCleanup(hardware_probe.stop)

    def test_ten_step_loss_gradients_and_updates_align(self):
        """The real Hyper constructor preserves an independent low-rank reference training semantics."""
        self._assert_training_alignment()

    def test_frozen_base_with_full_recomputation_aligns(self):
        """Non-reentrant Hyper recomputation retains gradients through frozen inputs."""
        self._assert_training_alignment(ActivationCheckpointConfig(mode="full"))

    def _assert_training_alignment(self, activation_checkpoint=None):
        """Compare ten optimizer updates, including actual changes to adapter B."""
        candidate, reference = build_pair(activation_checkpoint=activation_checkpoint)
        optimizers = [torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                       lr=1e-3, betas=(0.9, 0.95), foreach=False)
                      for model in (candidate, reference)]
        initial_b = candidate.model.layers[0].self_attn.q_proj.lora_B.default.weight.detach().clone()
        for step in range(10):
            tokens = token_batch(step)
            losses = []
            norms = []
            for model, optimizer in zip((candidate, reference), optimizers):
                optimizer.zero_grad()
                loss = model(input_ids=tokens, labels=tokens, use_cache=False).loss
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                losses.append(loss.detach())
                norms.append(norm)
            torch.testing.assert_close(losses[0], losses[1], rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(norms[0], norms[1], rtol=1e-6, atol=1e-7)
            for name, parameter in candidate.named_parameters():
                torch.testing.assert_close(parameter, reference.get_parameter(name),
                                           rtol=1e-6, atol=1e-7)
        self.assertFalse(torch.equal(initial_b, candidate.model.layers[0].self_attn.q_proj.lora_B.default.weight))
