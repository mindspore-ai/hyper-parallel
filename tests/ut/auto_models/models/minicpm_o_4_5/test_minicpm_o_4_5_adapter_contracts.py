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
"""CPU contracts for the MiniCPM-o 4.5 family adapter and local model."""

import pytest
import torch
from torch import nn

from hyper_parallel.models import get_model_adapter
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.materialization import restore_fp32_rebuildable_buffers
from tests.common.mark_utils import arg_mark


def _tiny_config():
    """Build a tiny MiniCPM-o config with real Qwen3/SigLIP/Whisper layers."""
    from hyper_parallel.models.minicpm_o_4_5.modeling.configuration_minicpmo import (  # pylint: disable=C0415
        MiniCPMOConfig,
    )
    return MiniCPMOConfig(
        hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, vocab_size=256, max_position_embeddings=512,
        rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=False, init_tts=False,
        drop_vision_last_layer=False, query_num=8,
        vision_config={
            "hidden_size": 32, "image_size": 56, "intermediate_size": 64,
            "num_attention_heads": 4, "num_hidden_layers": 1, "patch_size": 14, "num_channels": 3,
        },
        audio_config={
            "d_model": 32, "encoder_layers": 1, "encoder_attention_heads": 4,
            "encoder_ffn_dim": 128, "num_mel_bins": 80, "max_source_positions": 64,
            "max_target_positions": 64, "vocab_size": 256,
        },
    )


def _text_only_batch(batch_size: int = 2, seq_len: int = 6, vocab_size: int = 256):
    """Build flat ``forward(**kwargs)`` inputs for a text-only batch."""
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    labels = input_ids.clone()
    labels[:, :2] = -100
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "position_ids": torch.arange(seq_len).repeat(batch_size, 1),
        "labels": labels,
        "pixel_values": [[] for _ in range(batch_size)],
        "tgt_sizes": [torch.empty((0, 2), dtype=torch.long) for _ in range(batch_size)],
        "image_bound": [torch.empty((0, 2), dtype=torch.long) for _ in range(batch_size)],
        "audio_bounds": [torch.empty((0, 2), dtype=torch.long) for _ in range(batch_size)],
        "audio_feature_lens": [torch.empty((0,), dtype=torch.long) for _ in range(batch_size)],
    }


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_model_adapter_resolves_for_every_identity_spelling() -> None:
    """The registry maps model_type, architecture, and normalized forms to one spec."""
    for identity in ("minicpmo", "MiniCPMO"):
        spec = get_model_adapter(identity)
        assert isinstance(spec, ModelAdapterSpec), f"no adapter for {identity}"
        assert spec.architecture == "MiniCPMO"
        assert spec.model_type == "minicpmo"


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_model_adapter_declares_its_providers() -> None:
    """Materialization, FSDP, and isolated modality subtrees are family-declared."""
    spec = get_model_adapter("minicpmo")
    assert spec.materialization is not None
    assert spec.materialization(nn.Module()) is None
    assert spec.fsdp_wrap_modules is not None
    assert spec.fsdp_wrap_modules(nn.Module()) == ()
    assert spec.encoder_parallel is not None
    encoder_spec = spec.encoder_parallel()
    for subtree in ("vpm", "resampler", "apm", "audio_projection_layer"):
        assert subtree in encoder_spec.isolated_subtrees


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_derived_buffers_are_registered_and_rebuilt() -> None:
    """Rotary inv_freq and resampler pos_embed keep float32 recipes."""
    from hyper_parallel.models.minicpm_o_4_5.modeling.modeling_minicpmo import (  # pylint: disable=C0415
        MiniCPMO,
    )
    spec = get_model_adapter("minicpmo")
    model = MiniCPMO(_tiny_config())
    spec.materialization(model)

    rotary = model.llm.model.rotary_emb
    assert "inv_freq" in rotary.__dict__["_hp_rebuildable_buffer_specs"]
    assert "original_inv_freq" in rotary.__dict__["_hp_rebuildable_buffer_specs"]
    assert "pos_embed" in model.resampler.__dict__["_hp_rebuildable_buffer_specs"]
    assert model.apm.embed_positions.weight.requires_grad

    source = rotary.__dict__["_hp_rebuildable_buffer_specs"]["inv_freq"].source
    assert source.dtype == torch.float32
    expected = 1.0 / (1000000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32))
    assert torch.allclose(source, expected)

    model.to(torch.bfloat16)
    restored = restore_fp32_rebuildable_buffers(model)
    assert "inv_freq" in restored
    assert rotary.inv_freq.dtype == torch.float32
    assert model.resampler.pos_embed.dtype == torch.float32


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_flat_batch_forward_backward() -> None:
    """The vendored MiniCPMO forward accepts HyperParallel's flat Omni batch."""
    from hyper_parallel.models.minicpm_o_4_5.modeling.modeling_minicpmo import (  # pylint: disable=C0415
        MiniCPMO,
    )
    torch.manual_seed(0)
    model = MiniCPMO(_tiny_config())
    model.train()
    batch = _text_only_batch()
    outputs = model(**batch, use_cache=False)
    assert tuple(outputs.logits.shape) == (2, 6, 256)
    assert torch.isfinite(outputs.logits).all()
    outputs.loss.backward()
    assert model.llm.model.layers[0].self_attn.q_proj.weight.grad is not None
    assert model.llm.lm_head.weight.grad is not None
    # Text-only training keeps the modality towers in the graph with zero grads.
    assert model.vpm.embeddings.patch_embedding.weight.grad is not None
    assert model.apm.conv1.weight.grad is not None


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_full_builder_uses_local_model_and_materialization() -> None:
    """``HyperAutoModelForMultimodalLM.from_config`` builds the registered MiniCPMO."""
    pytest.importorskip("transformers")
    from hyper_parallel.models._transformers import (  # pylint: disable=C0415
        HyperAutoModelForMultimodalLM,
    )
    from hyper_parallel.models.minicpm_o_4_5.modeling.modeling_minicpmo import (  # pylint: disable=C0415
        MiniCPMO,
    )
    config = _tiny_config()
    assert config.architectures == ["MiniCPMO"]
    model = HyperAutoModelForMultimodalLM.from_config(
        config, torch_dtype=torch.float32, attn_implementation="eager",
    )
    assert isinstance(model, MiniCPMO)
    rotary = model.llm.model.rotary_emb
    assert rotary.inv_freq.dtype == torch.float32
    assert "pos_embed" in model.resampler.__dict__["_hp_rebuildable_buffer_specs"]
    outputs = model(**_text_only_batch(), use_cache=False)
    assert torch.isfinite(outputs.loss)
    outputs.loss.backward()
    assert model.llm.lm_head.weight.grad is not None
