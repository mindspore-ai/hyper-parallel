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
"""Checkpoint fidelity of the native Qwen3.5 text and multimodal models.

The checkpoint on disk keeps the upstream Transformers key names and tensor
layout, so every assertion here starts from a checkpoint written by the
reference ``transformers`` implementation and loads it back through
``HyperAutoModelForCausalLM``. The head geometry is kept at the upstream
values (16/4 query heads x 256, 16 key / 32 value GDN heads x 128) and only
depth, width and vocabulary are shrunk, because the regroupings under test
depend on the head ratio rather than on the parameter count.
"""
# pylint: disable=wrong-import-position

import os
import tempfile
import unittest
from inspect import unwrap
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from transformers.models.qwen3_5.configuration_qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
)

from hyper_parallel.components.checkpoint import InterleaveGateQKV, InterleaveQKV
from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import (
    GroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import resolve_packed_sequence
from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models._transformers.model_builder import _to_empty_preserving_nonpersistent_buffers
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from hyper_parallel.models.module_build import construct_family_model, prepare_model_components
from hyper_parallel.models.qwen3_5.components.vision_parallel import build_qwen_vlm
from hyper_parallel.models.qwen3_5.modeling_qwen3_5 import (
    Qwen35ForCausalLM,
    Qwen35ForConditionalGeneration,
    Qwen35TextModel,
    load_model,
    qwen3_5_linear_attention_decoder_wrapper,
    qwen3_5_packed_model_wrapper,
)
from hyper_parallel.models.registry import get_model_adapter

TEXT_HIDDEN = 512
VOCAB_SIZE = 2048
LAYER_TYPES = ("linear_attention", "linear_attention", "linear_attention", "full_attention")

# Geometry of the released ``Qwen/Qwen3.5-0.8B`` config.json (fetched 2026-12-14).
OFFICIAL_HIDDEN = 1024
OFFICIAL_NUM_HEADS = 8
OFFICIAL_NUM_KV_HEADS = 2
OFFICIAL_HEAD_DIM = 256
OFFICIAL_GDN_KEY_HEADS = 16
OFFICIAL_GDN_VALUE_HEADS = 16
OFFICIAL_GDN_HEAD_DIM = 128
OFFICIAL_CONV_KERNEL = 4
OFFICIAL_VISUAL_HIDDEN = 768
OFFICIAL_PATCH_SIZE = 16
OFFICIAL_TEMPORAL_PATCH = 2
OFFICIAL_GQA_LAYERS = (3, 7, 11, 15, 19, 23)
OFFICIAL_NATIVE_TENSORS = 462


def eager_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """CPU attention oracle; the surrounding projections and norms stay production code."""
    del module, dropout, kwargs
    groups = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            weights = weights.masked_fill(~attention_mask, torch.finfo(weights.dtype).min)
        else:
            weights = weights + attention_mask
    weights = torch.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
    return torch.matmul(weights, value).transpose(1, 2).contiguous(), weights


def build_text_config(**overrides) -> Qwen3_5TextConfig:
    """Return a shrunk config that keeps every upstream head dimension."""
    values = {
        "vocab_size": VOCAB_SIZE,
        "hidden_size": TEXT_HIDDEN,
        "intermediate_size": 1536,
        "num_hidden_layers": len(LAYER_TYPES),
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "max_position_embeddings": 128,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "layer_types": list(LAYER_TYPES),
    }
    values.update(overrides)
    config = Qwen3_5TextConfig.from_dict(values)
    config._attn_implementation = "eager"
    return config


def build_vlm_config() -> Qwen3_5Config:
    """Wrap the text config with a shrunken visual tower of the same output width."""
    text_config = build_text_config()
    text_config.rope_parameters["mrope_section"] = [16, 8, 8]
    vision_config = Qwen3_5VisionConfig.from_dict({
        "depth": 2,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 4,
        "in_channels": 3,
        "patch_size": 4,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "out_hidden_size": TEXT_HIDDEN,
        "num_position_embeddings": 64,
    })
    # Keep the multimodal markers inside the shrunken vocabulary so the
    # reference embedding lookup stays in range.
    config = Qwen3_5Config.from_dict({
        "text_config": text_config.to_dict(),
        "vision_config": vision_config.to_dict(),
        "image_token_id": 100,
        "video_token_id": 101,
        "vision_start_token_id": 98,
        "vision_end_token_id": 99,
    })
    config._attn_implementation = "eager"
    return config


def build_official_config() -> Qwen3_5Config:
    """Reproduce the released ``Qwen/Qwen3.5-0.8B`` config exactly.

    Values are copied from ``config.json`` at
    ``huggingface.co/Qwen/Qwen3.5-0.8B/raw/main/config.json``: every release in
    the family ships as ``Qwen3_5ForConditionalGeneration``, so the multimodal
    wrapper is the real entry point.
    """
    text_config = Qwen3_5TextConfig.from_dict({
        "vocab_size": 248320,
        "hidden_size": OFFICIAL_HIDDEN,
        "intermediate_size": 3584,
        "num_hidden_layers": 24,
        "num_attention_heads": OFFICIAL_NUM_HEADS,
        "num_key_value_heads": OFFICIAL_NUM_KV_HEADS,
        "head_dim": OFFICIAL_HEAD_DIM,
        "attn_output_gate": True,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "full_attention_interval": 4,
        "linear_num_key_heads": OFFICIAL_GDN_KEY_HEADS,
        "linear_num_value_heads": OFFICIAL_GDN_VALUE_HEADS,
        "linear_key_head_dim": OFFICIAL_GDN_HEAD_DIM,
        "linear_value_head_dim": OFFICIAL_GDN_HEAD_DIM,
        "linear_conv_kernel_dim": OFFICIAL_CONV_KERNEL,
        "mlp_only_layers": [],
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 262144,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "layer_types": [
            "linear_attention" if index % 4 != 3 else "full_attention" for index in range(24)
        ],
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    })
    vision_config = Qwen3_5VisionConfig.from_dict({
        "depth": 12,
        "hidden_size": OFFICIAL_VISUAL_HIDDEN,
        "intermediate_size": 3072,
        "num_heads": 12,
        "in_channels": 3,
        "out_hidden_size": OFFICIAL_HIDDEN,
        "patch_size": OFFICIAL_PATCH_SIZE,
        "spatial_merge_size": 2,
        "temporal_patch_size": OFFICIAL_TEMPORAL_PATCH,
        "num_position_embeddings": 2304,
        "deepstack_visual_indexes": [],
        "hidden_act": "gelu_pytorch_tanh",
    })
    config = Qwen3_5Config.from_dict({
        "text_config": text_config.to_dict(),
        "vision_config": vision_config.to_dict(),
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "tie_word_embeddings": True,
    })
    config._attn_implementation = "eager"
    return config


def expected_state(config: Qwen3_5TextConfig, reference: dict, prefix: str = "model.") -> dict:
    """Map the upstream checkpoint tensors onto the native parameter names.

    The fused gated attention stores direct-scale Q/K norms upstream as
    zero-centred weights, so those two families need a unit offset.
    """
    key_heads = config.linear_num_key_heads
    value_groups = config.linear_num_value_heads // key_heads
    linear = InterleaveQKV(
        key_heads, 1, config.linear_key_head_dim, value_groups * config.linear_value_head_dim,
        source_is_fused=True,
    )
    gated = InterleaveGateQKV(
        config.num_key_value_heads,
        config.num_attention_heads // config.num_key_value_heads,
        config.head_dim,
        config.head_dim,
    )
    converted = {}
    for name, tensor in reference.items():
        if name.endswith(("linear_attn.in_proj_qkv.weight", "linear_attn.conv1d.weight")):
            converted[name] = linear.convert({name: tensor}, [name], [name])[name]
        elif name.endswith(("self_attn.q_norm.weight", "self_attn.k_norm.weight")):
            converted[name] = tensor + 1.0
        elif any(name.endswith(f"self_attn.{part}.weight") for part in ("q_proj", "k_proj", "v_proj")):
            continue
        else:
            converted[name] = tensor
    for index, kind in enumerate(config.layer_types):
        if kind != "full_attention":
            continue
        layer_prefix = f"{prefix}layers.{index}.self_attn."
        sources = [f"{layer_prefix}{part}.weight" for part in ("q_proj", "k_proj", "v_proj")]
        target = f"{layer_prefix}linear_qkv.weight"
        converted[target] = gated.convert(
            {source: reference[source] for source in sources}, sources, [target]
        )[target]
    return converted


# Installing FLA must not route the HF CPU reference through a Triton kernel.
@patch.object(hf, "torch_chunk_gated_delta_rule", unwrap(hf.torch_chunk_gated_delta_rule))
class TestQwen35CheckpointFidelity(unittest.TestCase):
    """Pin the upstream-compatible checkpoint contract of the native models."""

    def setUp(self) -> None:
        """Keep the loader on the same CPU as the reference model and inputs."""
        device = patch("hyper_parallel.models._transformers.auto_model._current_device",
                       return_value=torch.device("cpu"))
        device.start()
        self.addCleanup(device.stop)

    def test_meta_rotary_buffers_match_initialized_model(self) -> None:
        """Full meta loading must restore exact non-persistent RoPE frequencies."""
        cases = (
            (Qwen35ForCausalLM, build_text_config, False),
            (Qwen35ForConditionalGeneration, build_vlm_config, False),
            (Qwen3_5ForCausalLM, build_text_config, True),
            (Qwen3_5ForConditionalGeneration, build_vlm_config, True),
        )
        for model_cls, config_factory, use_hf in cases:
            with self.subTest(model=model_cls.__name__):
                reference = model_cls(config_factory())
                with torch.device("meta"):
                    model = model_cls(config_factory())
                if use_hf:
                    get_model_adapter(model.config.model_type).materialization(model)
                expected = {k: v for k, v in reference.named_buffers() if k.endswith("inv_freq")}
                self.assertTrue(expected)
                device = torch.device("cpu")
                _to_empty_preserving_nonpersistent_buffers(model, device)
                actual = dict(model.named_buffers())
                for name in expected:
                    actual[name].fill_(float("nan"))
                rebuild_materialized_state(model, MaterializationContext(reason="pretrained", device=device))
                actual = dict(model.named_buffers())
                for name, value in expected.items():
                    torch.testing.assert_close(actual[name], value, rtol=0, atol=0)

    def test_text_checkpoint_roundtrip(self):
        """Feature: Native Qwen3.5 text checkpoint loading.

        Description: Save a reference checkpoint and reload it through the shared loader.
        Expectation: Every parameter matches exactly and the logits agree with the reference.
        """
        torch.manual_seed(0)
        config = build_text_config()
        reference = Qwen3_5ForCausalLM(config).eval()

        with tempfile.TemporaryDirectory() as workdir:
            reference.save_pretrained(workdir, safe_serialization=True)
            self.assertTrue(
                Path(workdir, "model.safetensors").is_file(),
                f"expected a single safetensors shard in {sorted(os.listdir(workdir))}",
            )
            native = HyperAutoModelForCausalLM.from_pretrained(
                workdir, force_hf=False, model_factory=Qwen35ForCausalLM,
            ).eval()

            expected = expected_state(config, reference.state_dict())
            actual = native.state_dict()
            self.assertEqual(
                sorted(actual), sorted(expected),
                f"parameter names diverge, only expected={sorted(set(expected) - set(actual))[:5]}, "
                f"only native={sorted(set(actual) - set(expected))[:5]}",
            )
            for name, tensor in expected.items():
                self.assertTrue(
                    torch.equal(tensor, actual[name]),
                    f"parameter {name} differs after conversion, "
                    f"max abs diff={(tensor - actual[name]).abs().max().item()}",
                )

            # The upstream layout must stay untouched on disk: the fused GDN
            # projection keeps its name while the attention projections stay split.
            with safe_open(Path(workdir, "model.safetensors"), framework="pt") as handle:
                disk_keys = set(handle.keys())
            self.assertIn(
                "model.layers.0.linear_attn.in_proj_qkv.weight", disk_keys,
                f"GDN checkpoint lost its upstream fused key: {sorted(disk_keys)[:5]}",
            )
            self.assertIn(
                "model.layers.3.self_attn.q_proj.weight", disk_keys,
                f"attention checkpoint lost its upstream split key: {sorted(disk_keys)[:5]}",
            )
            self.assertNotIn(
                "model.layers.3.self_attn.linear_qkv.weight", disk_keys,
                f"the checkpoint must not store native fused attention weights: {sorted(disk_keys)[-5:]}",
            )

            by_loader = load_model(workdir, force_hf=False).eval()
            self.assertIsInstance(
                by_loader, Qwen35ForCausalLM,
                f"model loader returned {type(by_loader).__name__}, expected Qwen35ForCausalLM",
            )
            reference_fallback = load_model(workdir, force_hf=True).eval()
            self.assertIsInstance(
                reference_fallback, Qwen3_5ForCausalLM,
                f"force_hf returned {type(reference_fallback).__name__}, expected Qwen3_5ForCausalLM",
            )

        for module in native.modules():
            if isinstance(module, GroupedQueryAttentionModule):
                module.attention_interface = eager_attention
        torch.manual_seed(7)
        input_ids = torch.randint(0, VOCAB_SIZE - 8, (2, 24))
        with torch.no_grad():
            expected_logits = reference(input_ids=input_ids).logits
            actual_logits = native(input_ids=input_ids).logits
        torch.testing.assert_close(
            actual_logits, expected_logits, atol=1e-4, rtol=1e-4,
            msg=lambda message: f"text logits diverge from the reference: {message}",
        )

    def test_conversions_are_scoped_to_the_model_being_loaded(self):
        """A second layer layout does not replace the first model's conversions."""
        config = build_text_config(num_hidden_layers=2, layer_types=["linear_attention", "full_attention"])
        reference = Qwen3_5ForCausalLM(config)

        def interleaved_factory(model_config, *, context):
            first = Qwen35ForCausalLM(model_config, context=context)
            other = build_text_config(num_hidden_layers=2, layer_types=["full_attention", "linear_attention"])
            Qwen35ForCausalLM(other, context=context)
            return first

        with tempfile.TemporaryDirectory() as checkpoint:
            reference.save_pretrained(checkpoint)
            native = HyperAutoModelForCausalLM.from_pretrained(checkpoint, model_factory=interleaved_factory)
        torch.testing.assert_close(native.state_dict(), expected_state(config, reference.state_dict()), rtol=0, atol=0)

    def test_two_dimensional_positions_isolate_packed_text_attention(self):
        """Training position IDs mask preceding packed documents."""
        config = build_text_config(num_hidden_layers=1, layer_types=["full_attention"])
        model = Qwen35ForCausalLM(config).eval()
        model.model.layers[0].self_attn.attention_interface = eager_attention
        input_ids = torch.tensor([[1, 2, 3, 4], [7, 8, 3, 4]])
        position_ids = torch.tensor([[0, 1, 0, 1]]).expand(2, -1)
        with torch.no_grad():
            logits = model(input_ids=input_ids, position_ids=position_ids).logits
        torch.testing.assert_close(logits[0, 2:], logits[1, 2:], rtol=0, atol=0)

    def test_native_packed_hybrid_decoder_isolates_documents(self) -> None:
        """Changing the first document must not affect outputs or gradients of the second."""
        config = build_text_config(num_hidden_layers=2, layer_types=["linear_attention", "full_attention"])
        model = Qwen35TextModel(config).eval()
        for target, wrapper in ((model, qwen3_5_packed_model_wrapper),
                                (model.layers[0], qwen3_5_linear_attention_decoder_wrapper)):
            self.assertEqual(wrapper(target, None, None, None, None).forward, target.forward)
        info = resolve_packed_sequence({"cu_seq_lens": [0, 3, 8]}, 8)
        positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4]])
        hidden = torch.randn(1, 8, config.hidden_size, requires_grad=True)
        output = model(inputs_embeds=hidden, position_ids=positions, packed_sequence_info=info).last_hidden_state
        gradient, = torch.autograd.grad(output[:, 3:].sum(), hidden)
        torch.testing.assert_close(gradient[:, :3], torch.zeros_like(gradient[:, :3]), atol=0, rtol=0)
        self.assertGreater(gradient[:, 3:].abs().sum().item(), 0)
        with torch.no_grad():
            changed = hidden.detach().clone()
            changed[:, :3].neg_()
            other = model(inputs_embeds=changed, position_ids=positions, packed_sequence_info=info)
        torch.testing.assert_close(output[:, 3:], other.last_hidden_state[:, 3:], atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "aliases disagree"):
            model(inputs_embeds=hidden, packed_sequence_info=info, cu_seq_lens_q=(0, 4, 8))
        with self.assertRaisesRegex(ValueError, "explicit attention mask"):
            model(inputs_embeds=hidden, attention_mask=torch.ones_like(positions), packed_sequence_info=info)

    def test_decoder_rejects_invalid_layout_before_building_layers(self) -> None:
        """Validate layer count without a mesh and reject invalid Dense parallel degrees."""
        config = build_text_config()
        for context, message in (
            ({"ep_size": 2}, "no experts"),
            ({"tp_size": 0}, "positive integer"),
            ({"tp_size": 5}, "divisible by TP"),
        ):
            with self.subTest(context=context), self.assertRaisesRegex(ValueError, message):
                Qwen35TextModel(config, context=context)
        config.layer_types = config.layer_types[:-1]
        with self.assertRaisesRegex(ValueError, "one layer type"):
            Qwen35TextModel(config)

    def test_context_selects_cp_attention_during_construction(self):
        """A configured Ulysses layout is validated against the live logical topology."""
        config = build_text_config(num_hidden_layers=1, layer_types=["full_attention"], ulysses_cp_size=2)
        context = MappingProxyType({"cp_size": 2})
        with torch.device("meta"):
            model = construct_family_model(Qwen35ForCausalLM, config, context=context)
            model, _ = prepare_model_components(model, context)
        self.assertEqual(type(model.model.layers[0].self_attn).__name__, "CPGatedGroupedQueryAttentionModule")

    def test_multimodal_checkpoint_roundtrip(self):
        """Feature: Native Qwen3.5 multimodal checkpoint loading.

        Description: Save a reference VLM checkpoint and reload it through the shared loader.
        Expectation: Every parameter matches exactly and image-conditioned logits agree.
        """
        torch.manual_seed(0)
        config = build_vlm_config()
        reference = Qwen3_5ForConditionalGeneration(config).eval()

        with tempfile.TemporaryDirectory() as workdir:
            reference.save_pretrained(workdir, safe_serialization=True)
            native = build_qwen_vlm(workdir).eval()

        expected = expected_state(config.text_config, reference.state_dict(), prefix="model.language_model.")
        actual = native.state_dict()
        self.assertEqual(
            sorted(actual), sorted(expected),
            f"parameter names diverge, only expected={sorted(set(expected) - set(actual))[:5]}, "
            f"only native={sorted(set(actual) - set(expected))[:5]}",
        )
        for name, tensor in expected.items():
            self.assertTrue(
                torch.equal(tensor, actual[name]),
                f"parameter {name} differs after conversion, "
                f"max abs diff={(tensor - actual[name]).abs().max().item()}",
            )

        for module in native.modules():
            if isinstance(module, GroupedQueryAttentionModule):
                module.attention_interface = eager_attention

        torch.manual_seed(7)
        input_ids = torch.randint(0, VOCAB_SIZE - 128, (1, 12))
        with torch.no_grad():
            expected_logits = reference(input_ids=input_ids).logits
            actual_logits = native(input_ids=input_ids).logits
        torch.testing.assert_close(
            actual_logits, expected_logits, atol=1e-4, rtol=1e-4,
            msg=lambda message: f"text-only logits diverge from the reference: {message}",
        )

        grid = torch.tensor([[1, 4, 4]])
        merged = int(grid.prod()) // (config.vision_config.spatial_merge_size ** 2)
        pixel_values = torch.randn(int(grid.prod()), 3 * 2 * 4 * 4)
        mm_ids = torch.randint(0, VOCAB_SIZE - 128, (1, 12))
        mm_ids[0, 2:2 + merged] = config.image_token_id
        mm_types = torch.zeros_like(mm_ids)
        mm_types[0, 2:2 + merged] = 1
        with torch.no_grad():
            expected_vl = reference(
                input_ids=mm_ids, pixel_values=pixel_values, image_grid_thw=grid, mm_token_type_ids=mm_types,
            ).logits
            actual_vl = native(
                input_ids=mm_ids, pixel_values=pixel_values, image_grid_thw=grid, mm_token_type_ids=mm_types,
            ).logits
        torch.testing.assert_close(
            actual_vl, expected_vl, atol=1e-4, rtol=1e-4,
            msg=lambda message: f"image-conditioned logits diverge from the reference: {message}",
        )

    def test_tied_embedding_checkpoint_without_head(self):
        """Feature: published checkpoints tie the head to the embedding.

        Description: The released small Qwen3.5 config uses ``tie_word_embeddings``
        and an equal GDN key/value head count, so its checkpoint stores no
        ``lm_head.weight``.
        Expectation: The native model resolves the head from the embedding storage.
        """
        torch.manual_seed(0)
        config = build_text_config(tie_word_embeddings=True, linear_num_value_heads=16)
        reference = Qwen3_5ForCausalLM(config).eval()

        with tempfile.TemporaryDirectory() as workdir:
            reference.save_pretrained(workdir, safe_serialization=True)
            with safe_open(Path(workdir, "model.safetensors"), framework="pt") as handle:
                disk_keys = set(handle.keys())
            self.assertNotIn(
                "lm_head.weight", disk_keys,
                f"a tied checkpoint must not store the head separately: "
                f"{[key for key in sorted(disk_keys) if 'lm_head' in key]}",
            )
            native = HyperAutoModelForCausalLM.from_pretrained(
                workdir, force_hf=False, model_factory=Qwen35ForCausalLM,
            ).eval()

        self.assertTrue(
            torch.equal(native.lm_head.weight, native.model.embed_tokens.weight),
            f"the tied head was not resolved from the embedding, max abs diff="
            f"{(native.lm_head.weight - native.model.embed_tokens.weight).abs().max().item()}",
        )
        expected = expected_state(config, reference.state_dict())
        actual = native.state_dict()
        self.assertFalse(
            set(actual) - set(expected),
            f"native names outside the checkpoint: {sorted(set(actual) - set(expected))[:5]}",
        )
        for name in sorted(set(expected) & set(actual)):
            if name == "lm_head.weight":
                continue
            self.assertTrue(
                torch.equal(expected[name], actual[name]),
                f"parameter {name} differs after conversion, "
                f"max abs diff={(expected[name] - actual[name]).abs().max().item()}",
            )

        for module in native.modules():
            if isinstance(module, GroupedQueryAttentionModule):
                module.attention_interface = eager_attention

        torch.manual_seed(7)
        input_ids = torch.randint(0, VOCAB_SIZE - 8, (2, 12))
        with torch.no_grad():
            expected_logits = reference(input_ids=input_ids).logits
            actual_logits = native(input_ids=input_ids).logits
        torch.testing.assert_close(
            actual_logits, expected_logits, atol=1e-4, rtol=1e-4,
            msg=lambda message: f"tied-embedding logits diverge from the reference: {message}",
        )

    def test_unexpected_mtp_keys_do_not_block_loading(self):
        """Feature: released checkpoints carry multi-token-prediction weights.

        Description: The official checkpoint declares ``mtp_num_hidden_layers``
        and stores ``mtp.*`` tensors the native loading path does not model.
        Expectation: Those keys are reported as unexpected and dropped instead of
        failing the load.
        """
        torch.manual_seed(0)
        config = build_text_config(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=16, linear_value_head_dim=16,
            layer_types=["linear_attention", "full_attention"],
        )
        reference = Qwen3_5ForCausalLM(config).eval()

        with tempfile.TemporaryDirectory() as workdir:
            shard = Path(workdir, "model.safetensors")
            reference.save_pretrained(workdir, safe_serialization=True)
            tensors = load_file(str(shard))
            tensors["mtp.fc.weight"] = torch.zeros(config.hidden_size, 2 * config.hidden_size)
            tensors["mtp.layers.0.mlp.gate_proj.weight"] = torch.zeros(
                config.intermediate_size, config.hidden_size)
            save_file(tensors, str(shard))
            native = HyperAutoModelForCausalLM.from_pretrained(
                workdir, force_hf=False, model_factory=Qwen35ForCausalLM,
            ).eval()

        expected = expected_state(config, reference.state_dict())
        actual = native.state_dict()
        self.assertEqual(
            sorted(actual), sorted(expected),
            f"loading a checkpoint with mtp keys changed the native parameter set: "
            f"only native={sorted(set(actual) - set(expected))[:5]}",
        )
        self.assertFalse(
            [name for name in actual if name.startswith("mtp.")],
            f"unexpected mtp parameters were materialized: "
            f"{[name for name in sorted(actual) if name.startswith('mtp.')]}",
        )
        for module in native.modules():
            if isinstance(module, GroupedQueryAttentionModule):
                module.attention_interface = eager_attention
        torch.manual_seed(7)
        input_ids = torch.randint(0, config.vocab_size - 4, (2, 8))
        with torch.no_grad():
            expected_logits = reference(input_ids=input_ids).logits
            actual_logits = native(input_ids=input_ids).logits
        torch.testing.assert_close(
            actual_logits, expected_logits, atol=1e-4, rtol=1e-4,
            msg=lambda message: f"logits diverge despite dropped mtp keys: {message}",
        )

    def test_official_0_8b_config_builds_matching_parameter_surface(self):
        """Feature: the published config maps onto the native parameter names.

        Description: Build the native VLM from the exact geometry of the released
        ``Qwen/Qwen3.5-0.8B`` config (24 layers, 8/2 heads at 256, GDN 16/16 at
        128, gated attention, ``partial_rotary_factor=0.25``, tied embeddings) on
        the meta device, so no weight bytes are needed.
        Expectation: Every checkpoint tensor except the ``mtp.*`` block has a
        native counterpart with the published shape, and the six full-attention
        layers are the only places where upstream's three projections collapse
        into one fused matrix.
        """
        config = build_official_config()
        with torch.device("meta"):
            native = Qwen35ForConditionalGeneration._from_config(config)

        names = set(native.state_dict())
        self.assertFalse(
            [name for name in names if name.startswith("mtp.")],
            f"the native model must not materialize the prediction head: "
            f"{sorted(name for name in names if name.startswith('mtp.'))[:5]}",
        )

        # Upstream stores the gated projection split three ways; the native
        # attention fuses them. Pin both halves of that contract: nothing may
        # keep the split form, and the fused matrices may sit only on the six
        # full-attention layers.
        gqa_layers = sorted(
            int(name.split(".")[3]) for name in names if name.endswith("self_attn.linear_qkv.weight")
        )
        self.assertEqual(
            gqa_layers, list(OFFICIAL_GQA_LAYERS),
            f"fused attention must sit exactly on every fourth layer, got {gqa_layers}",
        )
        self.assertFalse(
            [name for name in names if ".self_attn.q_proj." in name or ".self_attn.k_proj." in name
             or ".self_attn.v_proj." in name],
            "the native attention kept the split q/k/v projections instead of fusing them",
        )
        gdn_layers = sorted(
            int(name.split(".")[3]) for name in names if name.endswith("linear_attn.in_proj_qkv.weight")
        )
        self.assertEqual(
            len(gdn_layers), 18,
            f"expected 18 linear-attention layers and 6 full-attention ones, got {gdn_layers}",
        )
        self.assertEqual(
            len(names), OFFICIAL_NATIVE_TENSORS,
            f"the released config must yield {OFFICIAL_NATIVE_TENSORS} native tensors, got {len(names)}",
        )

        shapes = {name: tuple(tensor.shape) for name, tensor in native.state_dict().items()}
        gqa_rows = 2 * OFFICIAL_NUM_HEADS * OFFICIAL_HEAD_DIM + 2 * OFFICIAL_NUM_KV_HEADS * OFFICIAL_HEAD_DIM
        for index in OFFICIAL_GQA_LAYERS:
            prefix = f"model.language_model.layers.{index}.self_attn"
            self.assertEqual(
                shapes[f"{prefix}.linear_qkv.weight"], (gqa_rows, OFFICIAL_HIDDEN),
                f"layer {index} fused gated QKV must be "
                f"{2 * OFFICIAL_NUM_HEADS * OFFICIAL_HEAD_DIM} (q+gate) + "
                f"{2 * OFFICIAL_NUM_KV_HEADS * OFFICIAL_HEAD_DIM} (k+v) rows, "
                f"got {shapes[f'{prefix}.linear_qkv.weight']}",
            )
            self.assertNotIn(
                f"{prefix}.q_proj.weight", names,
                f"layer {index} kept the split projection after fusion",
            )

        qkv_rows = OFFICIAL_GDN_KEY_HEADS * OFFICIAL_GDN_HEAD_DIM + 2 * OFFICIAL_GDN_VALUE_HEADS * OFFICIAL_GDN_HEAD_DIM
        layer = "model.language_model.layers.0.linear_attn"
        self.assertEqual(
            shapes[f"{layer}.in_proj_qkv.weight"], (qkv_rows, OFFICIAL_HIDDEN),
            f"GDN q/k/v projection must stay a single fused matrix, got "
            f"{shapes[f'{layer}.in_proj_qkv.weight']}",
        )
        self.assertEqual(
            shapes[f"{layer}.conv1d.weight"],
            (qkv_rows, 1, OFFICIAL_CONV_KERNEL),
            f"depthwise short convolution must cover every q/k/v channel, got "
            f"{shapes[f'{layer}.conv1d.weight']}",
        )
        self.assertEqual(
            shapes[f"{layer}.in_proj_z.weight"], (OFFICIAL_GDN_VALUE_HEADS * OFFICIAL_GDN_HEAD_DIM, OFFICIAL_HIDDEN),
            f"GDN output gate shape drifted: {shapes[f'{layer}.in_proj_z.weight']}",
        )
        self.assertEqual(
            shapes["model.visual.patch_embed.proj.weight"],
            (OFFICIAL_VISUAL_HIDDEN, 3, OFFICIAL_TEMPORAL_PATCH, OFFICIAL_PATCH_SIZE, OFFICIAL_PATCH_SIZE),
            f"visual patch embedding shape drifted: {shapes['model.visual.patch_embed.proj.weight']}",
        )

        rotary = native.model.language_model.rotary_emb
        self.assertEqual(
            tuple(rotary.mrope_section), (11, 11, 10),
            f"the partial-rotary sections were not read: {tuple(rotary.mrope_section)}, "
            f"rotary dim={int(OFFICIAL_HEAD_DIM * 0.25)}",
        )

        self.assertTrue(
            native.lm_head.weight is native.model.language_model.embed_tokens.weight,
            f"tied embeddings were not resolved: head={id(native.lm_head.weight)} "
            f"embed={id(native.model.language_model.embed_tokens.weight)}",
        )
