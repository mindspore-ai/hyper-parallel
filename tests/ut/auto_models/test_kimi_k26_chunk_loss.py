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

import torch  # pylint: disable=wrong-import-position

from hyper_parallel.components.functional.torch_attention import (  # pylint: disable=wrong-import-position
    torch_attention,
)
from hyper_parallel.components.losses import ChunkedCausalLMLoss  # pylint: disable=wrong-import-position
from hyper_parallel.data.constants import IGNORE_INDEX  # pylint: disable=wrong-import-position
from hyper_parallel.models.kimi_k26.adapter.loss import (  # pylint: disable=wrong-import-position
    KimiChunkedCausalLMLoss,
)
from hyper_parallel.models.kimi_k26.adapter.chunk_loss import (  # pylint: disable=wrong-import-position
    bind_chunk_loss,
)

from hyper_parallel.models.kimi_k26.modeling_kimi_k26 import (  # pylint: disable=wrong-import-position
    KimiK25ForConditionalGeneration,
)
from hyper_parallel.models.kimi_k26.adapter.registration import (  # pylint: disable=wrong-import-position
    KIMI_K26_ADAPTER_SPEC,
)
from hyper_parallel.models.module_build import (  # pylint: disable=wrong-import-position
    build_module_context, prepare_model_components,
)

VOCAB_SIZE = 64
SEQ_LEN = 12


def _cpu_attention(module, query, key, value, attention_mask=None, **options):
    """Supply the explicit dense reference for this CPU loss test.

    Args:
        module: Attention owner providing the causal default.
        query: Query heads in BNSD layout.
        key: Key heads in BNSD layout.
        value: Value heads in BNSD layout.
        attention_mask: Optional visibility or additive mask.
        **options: Attention scale, dropout and window settings.
    """
    output = torch_attention(
        query, key, value, attention_mask,
        is_causal=options.get("is_causal", module.is_causal), scaling=options["scaling"],
        dropout=options["dropout"], sliding_window=options.get("sliding_window"),
    )
    return output, None


def _tiny_model():
    """Return a tiny, randomly initialized Kimi-K2.6 model on CPU."""
    from transformers.models.kimi_k25 import (  # pylint: disable=import-outside-toplevel
        Kimi_K25Config,
        Kimi_K25ForConditionalGeneration,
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

        reference = _tiny_model()
        reference_out = reference(input_ids=input_ids, labels=labels)
        reference_loss = reference_out.loss
        reference_loss.backward()
        reference_head_grad = reference.lm_head.weight.grad.detach().clone()

        model = KimiK25ForConditionalGeneration.from_config(reference.config)
        model.load_state_dict(reference.state_dict())
        model, _ = prepare_model_components(
            model, build_module_context(model_spec=KIMI_K26_ADAPTER_SPEC, config=model.config),
        )
        self.assertNotIn("forward", vars(model.model.language_model))
        for layer in model.model.language_model.layers:
            layer.self_attn.attention_interface = _cpu_attention
        loss_fn = ChunkedCausalLMLoss(chunk_size=5, ignore_index=IGNORE_INDEX)
        loss_fn.bind_model(model, _single_rank_setup())

        model_inputs = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": torch.ones_like(input_ids),
        }
        # OmniParallelBatch publishes pre-shifted targets (labels_are_shifted
        # defaults to True), aligned with every local hidden position.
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

    def test_family_loss_shifts_raw_vlm_labels(self) -> None:
        """Raw multimodal labels become the pre-shifted targets the core expects."""
        input_ids, labels = self._inputs()
        model = _tiny_model()
        loss_fn = KimiChunkedCausalLMLoss(chunk_size=4, ignore_index=IGNORE_INDEX)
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
        loss_fn = KimiChunkedCausalLMLoss(chunk_size=4, ignore_index=IGNORE_INDEX)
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
        loss_fn = KimiChunkedCausalLMLoss(chunk_size=4, ignore_index=IGNORE_INDEX)
        loss_fn.bind_model(model, _single_rank_setup())
        with self.assertRaises(ValueError):
            loss_fn.prepare_model_inputs({}, {})

    def test_bind_rejects_foreign_model_family(self) -> None:
        """Binding must refuse a model whose family has no Chunk Loss adapter."""
        model = _tiny_model()
        model.config.model_type = "not_kimi_k26"
        with self.assertRaises(TypeError):
            bind_chunk_loss(model)


if __name__ == "__main__":
    unittest.main()
