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
"""Native masking parity for Qwen's context-parallel VLM bridge."""

from copy import deepcopy
from itertools import product
from unittest import TestCase

import torch
from torch.nn import functional
from transformers import (
    Qwen3_5Config, Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration,
)

from hyper_parallel.distributed.context_parallel.wrappers import _prepare_cp_sdpa_kwargs
from hyper_parallel.models.qwen3_5_moe.adapter.vlm import _cp_attention_masks, install_qwen_vlm_cp_forward
from hyper_parallel.models.qwen3_5_moe.adapter.vlm_chunk_loss import _chunk_loss_forward
from hyper_parallel.models.qwen3_5_moe.vlm_cp import QwenVLMCPInputs


def _model(hybrid: bool = False, moe: bool = False) -> torch.nn.Module:
    """Build a small native model without downloading weights."""
    config_type = Qwen3_5MoeConfig if moe else Qwen3_5Config
    model_type = Qwen3_5MoeForConditionalGeneration if moe else Qwen3_5ForConditionalGeneration
    config = config_type.from_dict({
        "image_token_id": 15, "video_token_id": 16,
        "text_config": {
            "vocab_size": 32, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
            "layer_types": ["full_attention"], "num_attention_heads": 2, "num_key_value_heads": 2,
            "head_dim": 8, "num_experts": 4, "num_experts_per_tok": 2,
            "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16,
            "rope_parameters": {"rope_type": "default", "mrope_section": [2, 1, 1],
                                "partial_rotary_factor": 1.0},
        },
        "vision_config": {
            "depth": 1, "hidden_size": 16, "out_hidden_size": 16, "intermediate_size": 32,
            "num_heads": 2, "in_channels": 3, "patch_size": 2, "temporal_patch_size": 2,
            "spatial_merge_size": 2, "num_position_embeddings": 16,
        },
    })
    if hybrid:
        config.text_config.num_hidden_layers = 2
        config.text_config.layer_types = ["linear_attention", "full_attention"]
        config.text_config.linear_key_head_dim = 8
        config.text_config.linear_value_head_dim = 8
        config.text_config.linear_num_key_heads = 2
        config.text_config.linear_num_value_heads = 2
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        model = model_type(config).train()
    model.set_attn_implementation("sdpa")
    return model


def _geometry(mask: torch.Tensor, start: int, stop: int) -> QwenVLMCPInputs:
    """Describe a CP interval with independently shifted loss targets."""
    ids = torch.arange(1, mask.shape[1] + 1).unsqueeze(0)
    targets = functional.pad(ids.masked_fill(~mask.bool(), -100), (0, 1), value=-100)[:, 1:]
    return QwenVLMCPInputs(start, stop, ids, mask, None, targets[:, start:stop], 2)


class TestQwenVLMMasks(TestCase):
    """Keep padding and causal semantics independent of the CP partition."""

    def test_global_causal_and_local_recurrent_masks(self) -> None:
        """A later rank can attend earlier valid keys but never padding or future keys."""
        model = _model()
        mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]])
        expected = torch.ones(8, 8, dtype=torch.bool).tril() & mask.bool()
        for start in (0, 4):
            with self.subTest(start=start):
                geometry = _geometry(mask, start, start + 4)
                actual = _cp_attention_masks(model, geometry, torch.empty(1, 4, 16))
                torch.testing.assert_close(actual["full_attention"][0, 0], expected)
                torch.testing.assert_close(actual["linear_attention"], mask[:, start:start + 4])

    def test_unpadded_batch_retains_native_fast_path(self) -> None:
        """An all-valid global sequence does not allocate a quadratic attention mask."""
        geometry = _geometry(torch.ones(1, 8, dtype=torch.long), 4, 8)
        actual = _cp_attention_masks(_model(), geometry, torch.empty(1, 4, 16))
        self.assertIsNone(actual["full_attention"])
        self.assertIsNone(actual["linear_attention"])

    def test_query_partition_preserves_outputs_and_gradients(self) -> None:
        """KV all-gather mask slicing preserves the native global SDPA objective."""
        mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]])
        geometry = _geometry(mask, 0, 4)
        masks = _cp_attention_masks(_model(), geometry, torch.empty(1, 4, 16))
        generator = torch.Generator().manual_seed(7)
        original = [torch.randn(1, 2, 8, 4, generator=generator, requires_grad=True) for _ in range(3)]
        partitioned = [tensor.detach().clone().requires_grad_() for tensor in original]
        expected = functional.scaled_dot_product_attention(*original, attn_mask=masks["full_attention"])
        outputs = []
        for start in (0, 4):
            kwargs = _prepare_cp_sdpa_kwargs(
                {"attn_mask": masks["full_attention"], "is_causal": False},
                q_len=4, kv_len=8, query_offset=start, device=torch.device("cpu"))
            outputs.append(functional.scaled_dot_product_attention(
                partitioned[0][:, :, start:start + 4], *partitioned[1:], **kwargs))
        actual = torch.cat(outputs, dim=2)
        torch.testing.assert_close(actual, expected)
        expected.square().sum().backward()
        actual.square().sum().backward()
        for actual_tensor, expected_tensor in zip(partitioned, original):
            torch.testing.assert_close(actual_tensor.grad, expected_tensor.grad)

    def test_bridge_matches_native_padded_image_forward_and_backward(self) -> None:
        """Exercise the actual bridge on a full interval to isolate its mask semantics."""
        for chunked, hybrid, moe in product((False, True), repeat=3):
            with self.subTest(chunked=chunked, hybrid=hybrid, moe=moe):
                native = _model(hybrid, moe)
                bridged = deepcopy(native)
                install_qwen_vlm_cp_forward(bridged)
                ids = torch.tensor([[1, 15, 2, 3, 4, 0, 0, 0]])
                mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]])
                labels = ids.masked_fill((ids == 15) | ~mask.bool(), -100)
                targets = functional.pad(labels, (0, 1), value=-100)[:, 1:]
                inputs = {"input_ids": ids, "attention_mask": mask, "labels": labels,
                          "mm_token_type_ids": ids.eq(15).long(),
                          "pixel_values": torch.linspace(-1, 1, 4 * 24).reshape(4, 24),
                          "image_grid_thw": torch.tensor([[1, 2, 2]]), "use_cache": False}
                geometry = QwenVLMCPInputs(0, 8, ids, mask, inputs["mm_token_type_ids"], targets, 2)
                if chunked:
                    inputs.update(chunk_loss_targets=targets, chunk_loss_mask=targets.ne(-100),
                                  chunk_loss_chunk_size=2, chunk_loss_ignore_index=-100)
                    expected = _chunk_loss_forward(native, **inputs)
                    actual = bridged(**inputs, vlm_cp_inputs=geometry)
                    expected_loss, actual_loss = expected.loss_sum, actual.loss_sum
                else:
                    expected = native(**inputs)
                    actual = bridged(**inputs, vlm_cp_inputs=geometry)
                    torch.testing.assert_close(actual.logits, expected.logits)
                    expected_loss, actual_loss = expected.loss, actual.loss
                torch.testing.assert_close(actual_loss, expected_loss)
                expected_loss.backward()
                actual_loss.backward()
                for (name, actual_param), (_, expected_param) in zip(
                        bridged.named_parameters(), native.named_parameters()):
                    torch.testing.assert_close(actual_param.grad, expected_param.grad, msg=name)
