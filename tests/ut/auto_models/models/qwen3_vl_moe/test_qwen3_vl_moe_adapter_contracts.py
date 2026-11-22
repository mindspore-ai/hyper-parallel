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
"""Public attention masks and declarative Qwen3-VL-MoE family boundaries."""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from transformers import (
    Qwen3VLMoeConfig, Qwen3VLMoeForConditionalGeneration, Qwen3VLMoeTextConfig, Qwen3VLMoeVisionConfig
)

from hyper_parallel.components.functional.npu_fusion_attention import npu_fusion_attention_forward
from hyper_parallel.distributed import ShardingPlanner
from hyper_parallel.distributed.mesh import LogicalDeviceMesh
from hyper_parallel.models.module_build import build_module_context, prepare_model_components
from hyper_parallel.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeForConditionalGeneration as TrainingModel
from hyper_parallel.models.qwen3_vl_moe.qwen3_vl_moe_spec import MODEL_SPEC
from tests.common.grouped_experts_family import mock_grouped_expert_kernels


def test_text_cp_keeps_global_2d_padding_mask() -> None:
    """Retain global padding metadata and restore variable-length kernel output."""
    query = torch.arange(32, dtype=torch.float32).reshape(2, 1, 4, 4)
    key = torch.empty(2, 1, 4, 4)
    padding_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])

    module = SimpleNamespace(training=True, attention_dropout=0.0, scaling=0.5)
    kernel = Mock(side_effect=lambda *args, **kwargs: (args[0],))
    with patch.dict("sys.modules", {"torch_npu": SimpleNamespace(npu_fusion_attention=kernel)}):
        output, _ = npu_fusion_attention_forward(module, query, key, query, padding_mask)
    expected = query.transpose(1, 2) * padding_mask[:, :, None, None]
    torch.testing.assert_close(output, expected)
    assert kernel.call_args.args[4] == "TND", f"Expected TND: {kernel.call_args}"
    assert kernel.call_args.kwargs["actual_seq_qlen"] == (3, 5), f"Expected Q ends (3, 5): {kernel.call_args}"
    assert kernel.call_args.kwargs["actual_seq_kvlen"] == (3, 5), f"Expected KV ends (3, 5): {kernel.call_args}"
    assert kernel.call_args.kwargs["sparse_mode"] == 3, f"Expected causal mode 3: {kernel.call_args}"
    with patch.dict("sys.modules", {"torch_npu": SimpleNamespace(npu_fusion_attention=kernel)}):
        direct, _ = npu_fusion_attention_forward(
            module, query, key, query, padding_mask, dropout=0.1, scaling=0.25,
        )
    torch.testing.assert_close(direct, expected)
    assert kernel.call_args.kwargs["keep_prob"] == 0.9, f"Expected keep_prob=0.9: {kernel.call_args}"
    assert kernel.call_args.kwargs["scale"] == 0.25, f"Expected scale=0.25: {kernel.call_args}"
    for mask in (
        torch.tensor([[False, True, True, True]]),
        torch.tensor([[True, False, True, False]]),
        torch.zeros(1, 4, dtype=torch.bool),
    ):
        kernel.reset_mock()
        with patch.dict("sys.modules", {"torch_npu": SimpleNamespace(npu_fusion_attention=kernel)}):
            output, _ = npu_fusion_attention_forward(module, query, key, query, mask)
        torch.testing.assert_close(output, query.transpose(1, 2) * mask[:, :, None, None])
        if mask.any():
            assert kernel.call_args.args[4] == "TND", f"Expected unpadding for {mask}"
        else:
            kernel.assert_not_called()


def test_text_cp_window_uses_compressed_band_mask() -> None:
    """Unpad contiguous padding and pass the causal window to the NPU band mode."""
    query = torch.arange(32, dtype=torch.float32).reshape(2, 1, 4, 4)
    module = SimpleNamespace(training=True, attention_dropout=0.0, scaling=0.5)
    kernel = Mock(side_effect=lambda *args, **kwargs: (args[0],))
    for mask in (
        torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]]),
        torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]]),
        torch.tensor([[0, 0, 0, 0], [1, 1, 0, 0]]),
        torch.zeros(2, 4, dtype=torch.long),
        torch.ones(2, 4, dtype=torch.long),
        None,
    ):
        for options in ({"sliding_window": 2}, {"pre_tokens": 1}):
            kernel.reset_mock()
            with patch.dict("sys.modules", {"torch_npu": SimpleNamespace(npu_fusion_attention=kernel)}):
                output, _ = npu_fusion_attention_forward(module, query, query, query, mask, **options)
            expected = query.transpose(1, 2)
            if mask is not None:
                expected = expected * mask[:, :, None, None]
            torch.testing.assert_close(output, expected)
            if mask is not None and not mask.any():
                kernel.assert_not_called()
                continue
            assert kernel.call_args.kwargs["sparse_mode"] == 4, f"Expected band mode: {kernel.call_args}"
            assert kernel.call_args.kwargs["pre_tockens"] == 1, f"Expected one preceding token: {kernel.call_args}"
            assert kernel.call_args.kwargs["next_tockens"] == 0, f"Expected no future tokens: {kernel.call_args}"
            actual_mask = kernel.call_args.kwargs["atten_mask"]
            assert actual_mask.shape == (2048, 2048), f"Expected compressed mask: {actual_mask.shape}"
            if mask is not None and not mask.all():
                assert kernel.call_args.args[4] == "TND", f"Expected TND: {kernel.call_args}"
                ends = tuple(mask.sum(dim=-1)[mask.any(dim=-1)].cumsum(0).tolist())
                assert kernel.call_args.kwargs["actual_seq_qlen"] == ends, f"Expected sequence ends {ends}"


class TestQwen3VLMoeSpec(unittest.TestCase):
    """Exercise actual media placeholders, vision deepstack and routed text experts together."""

    text_config_class = Qwen3VLMoeTextConfig
    vision_config_class = Qwen3VLMoeVisionConfig
    config_class = Qwen3VLMoeConfig
    vlm_model_class = Qwen3VLMoeForConditionalGeneration
    vlm_spec = MODEL_SPEC
    extra_text_fields = {"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 16}

    @mock_grouped_expert_kernels()
    def test_complete_vlm_vision_replacement_and_fusion(self) -> None:
        """Feature: Complete VLM default replacement.
        Description: Execute actual media encoding, placeholder fusion, MRoPE and the hybrid decoder.
        Expectation: Outputs and all vision/language gradients match HF without any feature bridge.
        """
        text = self.text_config_class(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            vocab_size=64,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000,
                "partial_rotary_factor": 1.0,
                "mrope_section": [3, 3, 2],
            },
            **self.extra_text_fields,
        )
        vision = self.vision_config_class(
            depth=2,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            out_hidden_size=32,
            num_position_embeddings=16,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            deepstack_visual_indexes=[0, 1],
        )
        config = self.config_class(
            text_config=text,
            vision_config=vision,
            image_token_id=32,
            vision_start_token_id=33,
            vision_end_token_id=34,
            video_token_id=35,
        )
        config._attn_implementation = "eager"
        source = self.vlm_model_class(config).eval()
        target = TrainingModel(copy.deepcopy(config)).eval()
        target.load_state_dict(source.state_dict())
        target, _ = prepare_model_components(target, build_module_context(model_spec=self.vlm_spec, config=config))
        self.assertIsNotNone(ShardingPlanner().plan(target, LogicalDeviceMesh(("dp",), (1,))))
        ids = torch.tensor([[1, 33, 32, 32, 32, 32, 34, 2, 3]])
        pixels = torch.randn(16, 24)
        grid = torch.tensor([[1, 4, 4]])
        types = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0, 0]])
        inputs = {
            "input_ids": ids,
            "pixel_values": pixels,
            "image_grid_thw": grid,
            "mm_token_type_ids": types,
            "use_cache": False,
        }
        expected, actual = source(**inputs).logits, target(**inputs).logits
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        expected.square().mean().backward()
        actual.square().mean().backward()
        reference = dict(source.named_parameters())
        for name, parameter in target.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            torch.testing.assert_close(parameter.grad, reference[name].grad, rtol=1e-4, atol=1e-6)

        source.zero_grad(set_to_none=True)
        target.zero_grad(set_to_none=True)
        targets = torch.tensor([[33, 32, -100, -100, -100, 34, 2, 3, -100]])
        oracle = source(**inputs, output_router_logits=True)
        expected_loss = torch.nn.functional.cross_entropy(oracle.logits.float().flatten(0, 1), targets.flatten())
        expected_loss = expected_loss + text.router_aux_loss_coef * oracle.aux_loss
        chunked = target(**inputs, chunk_loss_targets=targets, chunk_loss_chunk_size=3, output_router_logits=True)
        actual_loss = chunked.loss_sum / chunked.valid_token_count + chunked.aux_loss_coef * chunked.aux_loss
        torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-6)
        expected_loss.backward()
        actual_loss.backward()
        for name, parameter in target.named_parameters():
            torch.testing.assert_close(parameter.grad, reference[name].grad, rtol=1e-4, atol=1e-6)
