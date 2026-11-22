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
"""Unit tests for the Kimi-K2.6 model-integrated Chunk Loss adapter."""
# pylint: disable=not-callable

import os
import types
import unittest

os.environ.setdefault("HYPER_PARALLEL_PLATFORM", "torch")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import copy

import torch  # pylint: disable=wrong-import-position
import torch.nn.functional as F
from transformers import DeepseekV3Config
from transformers.models.kimi_k25.configuration_kimi_k25 import Kimi_K25Config, Kimi_K25VisionConfig
from transformers.models.kimi_k25.modeling_kimi_k25 import Kimi_K25ForConditionalGeneration

from hyper_parallel.components.losses import ChunkedCausalLMLoss  # pylint: disable=wrong-import-position
from hyper_parallel.data.constants import IGNORE_INDEX  # pylint: disable=wrong-import-position
from hyper_parallel.distributed import ShardingPlanner
from hyper_parallel.distributed.mesh import LogicalDeviceMesh
from hyper_parallel.models.kimi_k26.kimi_k26_spec import MODEL_SPEC
from hyper_parallel.models.kimi_k26.modeling_kimi_k26 import Kimi_K25ForConditionalGeneration as ChunkedModel
from hyper_parallel.models.module_build import build_module_context, prepare_model_components
from tests.common.grouped_experts_family import mock_grouped_expert_kernels

VOCAB_SIZE = 64
SEQ_LEN = 12


def _tiny_model(*, native=True):
    """Return a tiny, randomly initialized Kimi-K2.6 model on CPU."""
    from transformers.models.kimi_k25 import (  # pylint: disable=import-outside-toplevel
        Kimi_K25Config, Kimi_K25ForConditionalGeneration
    )

    text_config = {
        "model_type": "deepseek_v3",
        "vocab_size": VOCAB_SIZE,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "moe_intermediate_size": 32,
        "n_group": 1,
        "topk_group": 1,
        "topk_method": "greedy",
        "first_k_dense_replace": 1,
        "q_lora_rank": 8,
        "kv_lora_rank": 8,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4,
        "v_head_dim": 8,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
    }
    vision_config = {
        "num_hidden_layers": 1,
        "hidden_size": 32,
        "intermediate_size": 32,
        "num_attention_heads": 4,
        "patch_size": 14,
        "merge_kernel_size": (2, 2),
        "pos_emb_height": 8,
        "pos_emb_width": 8,
        "pos_emb_time": 1,
    }
    config = Kimi_K25Config(  # pylint: disable=unexpected-keyword-arg
        text_config=text_config,
        vision_config=vision_config,
        projection_hidden_size=32,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    if native:
        # Resolve the optional multimodal stack only when this test path is selected.
        from hyper_parallel.models.kimi_k26.modeling_kimi_k26 import \
            Kimi_K25ForConditionalGeneration as NativeModel  # pylint: disable=import-outside-toplevel
        return NativeModel(config)
    return Kimi_K25ForConditionalGeneration(config)


def _single_rank_setup():
    """Return a minimal single-rank distributed setup for loss binding."""
    mesh_context = types.SimpleNamespace(tp_size=1, pp_size=1, loss_parallel=False)
    return types.SimpleNamespace(mesh_context=mesh_context)


class TestKimiK26ChunkLoss(unittest.TestCase):
    """The Chunk Loss adapter must reproduce the full-logits objective."""

    def _inputs(self):
        generator = torch.Generator().manual_seed(11)
        input_ids = torch.randint(0, VOCAB_SIZE, (1, SEQ_LEN), generator=generator)
        labels = input_ids.clone()
        labels[0, 3] = IGNORE_INDEX
        labels[0, SEQ_LEN - 1] = IGNORE_INDEX
        return input_ids, labels

    def test_chunked_loss_matches_full_logits_loss_and_gradients(self) -> None:
        """Chunk Loss must match the eager full-logits loss and weight gradients."""
        input_ids, labels = self._inputs()

        reference = _tiny_model(native=False)
        reference_out = reference(input_ids=input_ids, labels=labels)
        reference_loss = reference_out.loss
        reference_loss.backward()
        reference_head_grad = reference.lm_head.weight.grad.detach().clone()
        expected_gradients = {name: None if value.grad is None else value.grad.detach().clone()
                              for name, value in reference.named_parameters()}

        model = _tiny_model()
        model.load_state_dict(reference.state_dict())
        loss_fn = ChunkedCausalLMLoss(chunk_size=5, ignore_index=IGNORE_INDEX)
        loss_fn.bind_model(model, _single_rank_setup())

        model_inputs = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": torch.ones_like(input_ids),
        }
        # This test supplies explicit pre-shifted targets to exercise their precedence.
        # Production Omni batches provide raw labels and select labels_are_shifted=False.
        shift_labels = torch.full_like(labels, IGNORE_INDEX)
        shift_labels[:, :-1] = labels[:, 1:]
        loss_inputs = {
            "labels": labels,
            "shift_labels": shift_labels,
            "loss_mask": shift_labels.ne(IGNORE_INDEX),
        }
        prepared = loss_fn.prepare_model_inputs(model_inputs, loss_inputs)

        self.assertNotIn("labels", prepared)
        self.assertIn("chunk_loss_targets", prepared)
        model_output = model(**prepared, use_cache=False)
        self.assertIsNone(model_output.logits)

        loss = loss_fn(model_output=model_output, labels=labels)
        loss.backward()

        torch.testing.assert_close(loss, reference_loss, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            model.lm_head.weight.grad,
            reference_head_grad,
            rtol=1e-3,
            atol=1e-6,
        )
        for name, value in model.named_parameters():
            expected = expected_gradients[name]
            if expected is None:
                self.assertIsNone(value.grad, name)
            else:
                torch.testing.assert_close(value.grad, expected, rtol=1e-3, atol=1e-6, msg=name)

    def test_family_loss_shifts_raw_vlm_labels(self) -> None:
        """Raw multimodal labels become the pre-shifted targets the core expects."""
        input_ids, labels = self._inputs()
        model = _tiny_model()
        loss_fn = ChunkedCausalLMLoss(chunk_size=4, ignore_index=IGNORE_INDEX, labels_are_shifted=False)
        loss_fn.bind_model(model, _single_rank_setup())

        prepared = loss_fn.prepare_model_inputs(
            {"input_ids": input_ids, "labels": labels},
            {"labels": labels, "loss_mask": labels.ne(IGNORE_INDEX)},
        )

        targets = prepared["chunk_loss_targets"]
        self.assertEqual(tuple(targets.shape), (1, SEQ_LEN))
        torch.testing.assert_close(targets[0, :-1], labels[0, 1:])
        self.assertEqual(int(targets[0, -1].item()), IGNORE_INDEX)

        mask = prepared["chunk_loss_mask"]
        self.assertEqual(mask.dtype, torch.bool)
        torch.testing.assert_close(mask[0, :-1], labels[0, 1:].ne(IGNORE_INDEX))
        self.assertFalse(bool(mask[0, -1].item()))

    def test_family_loss_keeps_pre_shifted_targets(self) -> None:
        """A batch that already carries shift_labels is passed through unchanged."""
        input_ids, labels = self._inputs()
        model = _tiny_model()
        loss_fn = ChunkedCausalLMLoss(chunk_size=4, ignore_index=IGNORE_INDEX, labels_are_shifted=False)
        loss_fn.bind_model(model, _single_rank_setup())
        shift_labels = torch.full_like(labels, IGNORE_INDEX)
        shift_labels[:, :-1] = labels[:, 1:]

        prepared = loss_fn.prepare_model_inputs(
            {"input_ids": input_ids, "labels": labels},
            {"labels": labels, "shift_labels": shift_labels,
             "loss_mask": shift_labels.ne(IGNORE_INDEX)},
        )
        torch.testing.assert_close(prepared["chunk_loss_targets"], shift_labels)

    def test_family_loss_rejects_batches_without_targets(self) -> None:
        """Neither shift_labels nor raw labels is a hard error."""
        model = _tiny_model()
        loss_fn = ChunkedCausalLMLoss(chunk_size=4, ignore_index=IGNORE_INDEX, labels_are_shifted=False)
        loss_fn.bind_model(model, _single_rank_setup())
        with self.assertRaises(ValueError):
            loss_fn.prepare_model_inputs({}, {})


class TestKimiK26Spec(unittest.TestCase):
    """Keep native media placeholder fusion and independent text/vision matrix boundaries."""

    @mock_grouped_expert_kernels()
    def test_complete_image_source_parity(self) -> None:
        """Feature: Native K2.6 full media composition.
        Description: Replace complete encoders/projector and a dense-to-MoE MLA decoder with actual image patches.
        Expectation: Source state identities, fused logits and all vision/language gradients agree.
        """
        torch.set_num_threads(2)
        text = DeepseekV3Config(
            hidden_size=32,
            intermediate_size=48,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            first_k_dense_replace=1,
            n_routed_experts=4,
            n_shared_experts=1,
            n_group=1,
            topk_group=1,
            num_experts_per_tok=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            q_lora_rank=8,
            kv_lora_rank=8,
            qk_nope_head_dim=8,
            qk_rope_head_dim=8,
            v_head_dim=8,
            vocab_size=64,
        )
        vision = Kimi_K25VisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            patch_size=2,
            pos_emb_height=4,
            pos_emb_width=4,
            pos_emb_time=4,
            merge_kernel_size=[2, 2],
        )
        config = Kimi_K25Config(
            text_config=text,
            vision_config=vision,
            projection_hidden_size=16,
            image_token_id=32,
            video_token_id=35,
            vision_start_token_id=33,
            vision_end_token_id=34,
            tie_word_embeddings=False,
        )
        config._attn_implementation = "eager"
        initial_rng = torch.get_rng_state().clone()
        source = Kimi_K25ForConditionalGeneration(config).eval()
        source_rng = torch.get_rng_state().clone()
        torch.set_rng_state(initial_rng)
        native = ChunkedModel(copy.deepcopy(config)).eval()
        torch.testing.assert_close(torch.get_rng_state(), source_rng, rtol=0, atol=0)
        self.assertEqual(set(native.state_dict()), set(source.state_dict()))
        for name, value in source.state_dict().items():
            torch.testing.assert_close(native.state_dict()[name], value, rtol=0, atol=0)
        adopted = copy.deepcopy(source)
        parameters = dict(adopted.named_parameters())
        target, _ = prepare_model_components(adopted, build_module_context(model_spec=MODEL_SPEC, config=config))
        self.assertIsNotNone(ShardingPlanner().plan(target, LogicalDeviceMesh(("dp",), (1,))))
        for name, parameter in parameters.items():
            self.assertIs(parameter, target.get_parameter(name))
        ids = torch.tensor([[1, 33, 32, 32, 32, 32, 34, 2, 3]])
        inputs = {
            "input_ids": ids,
            "pixel_values": torch.randn(16, 3, 2, 2),
            "image_grid_thw": torch.tensor([[1, 4, 4]]),
            "use_cache": False,
        }
        expected, actual = source(**inputs).logits, target(**inputs).logits
        torch.testing.assert_close(native(**inputs).logits, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        expected.square().mean().backward()
        actual.square().mean().backward()
        reference = dict(source.named_parameters())
        for name, parameter in target.named_parameters():
            torch.testing.assert_close(parameter.grad, reference[name].grad, rtol=1e-4, atol=1e-6)

        source.zero_grad(set_to_none=True)
        chunked = ChunkedModel(config).eval()
        chunked.load_state_dict(source.state_dict())
        chunked, _ = prepare_model_components(chunked, build_module_context(model_spec=MODEL_SPEC, config=config))
        targets = torch.tensor([[2, -100, -100, -100, -100, -100, 2, 3, -100]])
        result = chunked(**inputs, chunk_loss_targets=targets, chunk_loss_chunk_size=2)
        expected_loss = F.cross_entropy(source(**inputs).logits.flatten(0, 1), targets.flatten(), reduction="sum")
        torch.testing.assert_close(result.loss_sum, expected_loss, rtol=1e-6, atol=1e-6)
        self.assertIsNone(result.logits)
        self.assertEqual(result.valid_token_count.item(), 3)
        expected_loss.backward()
        result.loss_sum.backward()
        reference = dict(source.named_parameters())
        for name, parameter in chunked.named_parameters():
            torch.testing.assert_close(parameter.grad, reference[name].grad, rtol=2e-4, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
