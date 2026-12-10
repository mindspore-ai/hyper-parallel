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
"""Full-network test for the Qwen3-Omni thinker on the stock MoE path.

Builds a tiny real ``Qwen3OmniMoeForConditionalGeneration`` through
``HyperAutoModelForMultimodalLM.from_config`` and checks the default
stock eager path end to end: forward produces finite logits, a text-only
batch reaches gradients on every decoder parameter (per-expert weights
included, routed sparsely) and leaves the audio / vision towers untouched.
"""

import pytest
import torch

from tests.common.mark_utils import arg_mark

_NUM_LAYERS = 2
_NUM_EXPERTS = 4
_TOP_K = 2
_HIDDEN = 32
_INTERMEDIATE = 16
_VOCAB = 128


def _tiny_omni_config():
    """Build a tiny real Qwen3OmniMoeConfig (shrunken towers, 2 decoder layers)."""
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (  # pylint: disable=import-outside-toplevel
        Qwen3OmniMoeConfig,
    )

    config = Qwen3OmniMoeConfig()
    config.enable_audio_output = False
    text = config.thinker_config.text_config
    text.num_hidden_layers = _NUM_LAYERS
    text.hidden_size = _HIDDEN
    text.num_attention_heads = 4
    text.num_key_value_heads = 2
    text.intermediate_size = 32
    text.moe_intermediate_size = _INTERMEDIATE
    text.num_experts = _NUM_EXPERTS
    text.num_experts_per_tok = _TOP_K
    text.vocab_size = _VOCAB
    # Stock rotary init crashes without mrope sections (multimodal RoPE).
    # ``rope_scaling`` is a deprecated alias whose setter overwrites the whole
    # ``rope_parameters`` dict; add the mrope section to the canonical field so
    # the default ``rope_type``/``rope_theta`` survive.
    text.rope_parameters["mrope_section"] = [16, 8, 8]
    vision = config.thinker_config.vision_config
    vision.depth = 2
    vision.hidden_size = 16
    vision.num_heads = 2
    vision.out_hidden_size = _HIDDEN
    audio = config.thinker_config.audio_config
    audio.num_mel_bins = 8
    audio.encoder_layers = 2
    audio.d_model = 16
    audio.encoder_ffn_dim = 32
    audio.encoder_attention_heads = 2
    audio.downsample_hidden_size = 8
    audio.output_dim = _HIDDEN
    return config


def _build_model(**kwargs):
    """Build the tiny thinker through the shared AutoModels entry, on CPU."""
    from hyper_parallel.models._transformers import (  # pylint: disable=import-outside-toplevel
        HyperAutoModelForMultimodalLM,
    )

    torch.manual_seed(0)
    model = HyperAutoModelForMultimodalLM.from_config(
        _tiny_omni_config(),
        torch_dtype=torch.float32,
        attn_implementation="eager",
        **kwargs,
    )
    if next(model.parameters()).device.type != "cpu":
        model = model.to("cpu")
    return model


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_default_path_full_network_forward_backward() -> None:
    """The stock eager path builds, forwards and backprops end to end."""
    #lizard forgives
    pytest.importorskip("transformers")

    model = _build_model()
    input_ids = torch.randint(0, _VOCAB, (2, 5))
    output = model.thinker(input_ids=input_ids)
    assert tuple(output.logits.shape) == (2, 5, _VOCAB)
    assert torch.isfinite(output.logits).all()

    output.logits.float().sum().backward()
    grads = {name: parameter.grad for name, parameter in model.named_parameters()}
    assert any(grad is not None for grad in grads.values())
    assert all(
        torch.isfinite(grad).all() for grad in grads.values() if grad is not None
    )
    # A text-only batch must touch every non-expert decoder parameter and the
    # router gate; per-expert weights are touched sparsely by routing.
    for name, grad in grads.items():
        if name.startswith(("thinker.model.", "thinker.lm_head.")):
            if ".mlp.experts." in name:
                continue
            assert grad is not None, f"decoder parameter without gradient: {name}"
    gate_grads = [grad for name, grad in grads.items() if ".mlp.gate.weight" in name]
    assert len(gate_grads) == _NUM_LAYERS
    assert all(grad is not None for grad in gate_grads)
    expert_grads = [
        grad for name, grad in grads.items()
        if ".mlp.experts." in name and grad is not None
    ]
    assert expert_grads, "sparse routing must reach per-expert weights"
    assert any(grad.abs().sum() > 0 for grad in expert_grads)
    # The towers are outside the text-only graph.
    for name, grad in grads.items():
        if name.startswith(("thinker.audio_tower.", "thinker.visual.")):
            assert grad is None, f"tower parameter unexpectedly touched: {name}"
