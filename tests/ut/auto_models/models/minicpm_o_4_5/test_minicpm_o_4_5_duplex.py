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
"""CPU contracts for MiniCPM-o 4.5 full-duplex audio training."""

import numpy as np
import torch

from hyper_parallel.data.constants import OMNI_INTERNAL_FIELDS
from hyper_parallel.models.minicpm_o_4_5.data.duplex_collate_fn import build_minicpm_o_duplex_collate_fn
from hyper_parallel.models.minicpm_o_4_5.data.duplex_transform import (
    LISTEN_TOKEN_ID,
    SPEAK_TOKEN_ID,
    TURN_EOS_TOKEN_ID,
    build_minicpm_o_duplex_transform,
)
from tests.common.mark_utils import arg_mark

_SPECIALS = (
    ("<|im_start|>", 1), ("<|im_end|>", 2), ("<think>", 3), ("</think>", 4),
    ("<|listen|>", 5), ("<|speak|>", 6),
)


class _DuplexFakeTokenizer:
    """Character tokenizer that recognizes MiniCPM special tokens as atoms."""

    unk_token_id = 0

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        output = []
        index = 0
        while index < len(text):
            for token, token_id in _SPECIALS:
                if text.startswith(token, index):
                    output.append(token_id)
                    index += len(token)
                    break
            else:
                output.append(10 + (ord(text[index]) % 240))
                index += 1
        return output


class _DuplexFakeProcessor:
    """Minimal processor producing 100 mel frames per second of audio."""

    pool_step = 5

    def __init__(self):
        self.tokenizer = _DuplexFakeTokenizer()

    def audio_feature_extract(self, audios, sampling_rate=16000, **kwargs):
        del sampling_rate, kwargs
        waveform = audios[0] if isinstance(audios, list) else audios
        samples = waveform.shape[-1]
        mel_len = max(1, int(samples) // 160)
        features = torch.zeros(1, 80, mel_len, dtype=torch.float32)
        return features, [torch.tensor([mel_len], dtype=torch.long)], [["placeholder"]]


def _synthetic_row(num_frames: int = 13):
    audio = np.zeros((2, 16000), dtype=np.float32)
    audio[0, 100:200] = 0.1
    return {
        "session_id": "synthetic",
        "language": "zh",
        "audio": audio,
        "sample_rate_hz": 16000,
        "duration_samples": 16000,
        "model_frame_samples": 1280,
        "timing_status": "training_aligned",
        "sampling_weight": 1.0,
        "training_clock_frames": num_frames,
        "turns": [
            {
                "user_text": "hi",
                "user_start_sample": 0,
                "user_end_sample": 3200,
                "assistant_text": "hello world",
                "reply_decision_frame": 2,
                "assistant_start_sample": 3200,
                "assistant_end_sample": 12800,
                "supervised": True,
            },
        ],
        "yield_labels": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
    }


def _tiny_duplex_config():
    from hyper_parallel.models.minicpm_o_4_5.modeling.configuration_minicpmo import (  # pylint: disable=C0415
        MiniCPMOConfig,
    )
    return MiniCPMOConfig(
        hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, vocab_size=300, max_position_embeddings=512,
        rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=False, init_tts=False,
        drop_vision_last_layer=False, query_num=8,
        duplex_yield_loss_weight=1.0, duplex_yield_pos_weight=1.0,
        duplex_listen_token_id=291, duplex_speak_token_id=292,
        duplex_chunk_size=16, duplex_bptt=2,
        vision_config={
            "hidden_size": 32, "image_size": 56, "intermediate_size": 64,
            "num_attention_heads": 4, "num_hidden_layers": 1, "patch_size": 14, "num_channels": 3,
        },
        audio_config={
            "d_model": 32, "encoder_layers": 1, "encoder_attention_heads": 4,
            "encoder_ffn_dim": 128, "num_mel_bins": 80, "max_source_positions": 128,
            "max_target_positions": 128, "vocab_size": 300,
        },
    )


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_duplex_transform_and_collator_build_timeline_fields() -> None:
    """The transform re-encodes text, aligns steps, and resamples yield labels."""
    transform = build_minicpm_o_duplex_transform(
        processor=_DuplexFakeProcessor(), max_seq_len=64,
    )
    sample = transform.encode_sample(_synthetic_row())
    assert sample["audio_features"].shape == (1, 80, 100)
    assert sample["audio_feature_lens"].tolist() == [100]
    assert sample["duplex_prompt_ids"].numel() > 0
    assert sample["duplex_output_ids"].numel() == sample["duplex_output_labels"].numel()
    assert sample["duplex_output_steps"].numel() == sample["duplex_output_ids"].numel()
    assert int(sample["duplex_output_steps"].max()) < 10
    assert int((sample["duplex_output_labels"] != -100).sum()) == sample["duplex_output_ids"].numel()
    output_ids = sample["duplex_output_ids"]
    output_steps = sample["duplex_output_steps"]
    output_weights = sample["duplex_frame_weights"]
    assert int((output_ids == LISTEN_TOKEN_ID).sum()) == 8
    assert int((output_ids == SPEAK_TOKEN_ID).sum()) == 1
    assert int((output_ids == TURN_EOS_TOKEN_ID).sum()) == 1
    speak_index = int((output_steps == 1).nonzero()[0, 0])
    assert int(output_ids[speak_index]) == SPEAK_TOKEN_ID
    assert float(output_weights[speak_index]) == 0.5
    eos_index = int((output_steps == 8).nonzero()[0, 0])
    assert int(output_ids[eos_index]) == TURN_EOS_TOKEN_ID
    assert float(output_weights[eos_index]) == 0.5
    assert abs(float(output_weights[0]) - 0.2) < 1e-6
    assert sample["duplex_yield_labels"].shape == (10,)
    assert sample["duplex_yield_mask"].shape == (10,)
    assert sample["duplex_yield_labels"][3] == 1.0
    assert sample["duplex_yield_mask"][9].item() is False

    collator = build_minicpm_o_duplex_collate_fn(max_seq_len=128)
    batch = collator([sample, transform.encode_sample(_synthetic_row())])
    assert batch["input_ids"].shape == (2, 128)
    assert batch["labels"].shape == (2, 128)
    assert batch["duplex_prompt_ids"].shape[0] == 2
    assert batch["duplex_output_lengths"].shape == (2,)
    assert batch["audio_features"].shape == (2, 80, 100)
    assert len(batch["audio_feature_lens"]) == 2
    assert batch["duplex_yield_labels"].shape[0] == 2
    assert batch["duplex_yield_mask"].dtype == torch.bool
    # The frame supervision family: frame_tokens counted from frame_labels must
    # equal the flat supervised-label count the CE actually trains on.
    frame_labels = batch["frame_labels"]
    assert frame_labels.shape[0] == 2
    assert frame_labels.dtype == torch.long
    for b in range(batch["duplex_output_labels"].shape[0]):
        o_len = int(batch["duplex_output_lengths"][b].item())
        flat_supervised = (batch["duplex_output_labels"][b, :o_len] != -100).sum()
        assert int((frame_labels[b] != -100).sum()) == int(flat_supervised)


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_duplex_forward_backward_reaches_text_audio_and_yield_controls() -> None:
    """The time-aligned duplex loss trains LLM, audio encoder, and listen/speak logits."""
    from hyper_parallel.models.minicpm_o_4_5.modeling.modeling_minicpmo import (  # pylint: disable=C0415
        MiniCPMO,
    )
    torch.manual_seed(0)
    config = _tiny_duplex_config()
    model = MiniCPMO(config)
    model.train()
    transform = build_minicpm_o_duplex_transform(
        processor=_DuplexFakeProcessor(), max_seq_len=64,
        listen_token_id=291, speak_token_id=292, turn_eos_token_id=293,
    )
    collator = build_minicpm_o_duplex_collate_fn(max_seq_len=128)
    batch = collator([transform.encode_sample(_synthetic_row())])
    inputs = {name: value for name, value in batch.items() if name not in OMNI_INTERNAL_FIELDS}
    outputs = model(**inputs, use_cache=False)
    # The duplex loss is a named family dict; unwrap the frame family tensor.
    loss = outputs.loss["frame_loss"]
    assert torch.isfinite(loss)
    loss.backward()
    assert model.apm.conv1.weight.grad is not None
    assert model.llm.model.layers[0].self_attn.q_proj.weight.grad is not None
    assert model.llm.lm_head.weight.grad is not None
    assert model.llm.lm_head.weight.grad[291].abs().sum() > 0
    assert model.llm.lm_head.weight.grad[292].abs().sum() > 0
    assert model.llm.lm_head.weight.grad[293].abs().sum() > 0


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_streaming_chunks_match_full_forward_without_truncation() -> None:
    """Chunked KV-cache forward equals the single-pass forward when BPTT is not truncated."""
    from hyper_parallel.models.minicpm_o_4_5.modeling.modeling_minicpmo import (  # pylint: disable=C0415
        MiniCPMO,
    )
    torch.manual_seed(0)
    model = MiniCPMO(_tiny_duplex_config())
    model.eval()
    transform = build_minicpm_o_duplex_transform(
        processor=_DuplexFakeProcessor(), max_seq_len=64,
        listen_token_id=291, speak_token_id=292, turn_eos_token_id=293,
    )
    batch = build_minicpm_o_duplex_collate_fn(max_seq_len=128)([
        transform.encode_sample(_synthetic_row()),
    ])
    inputs = {name: value for name, value in batch.items() if name not in OMNI_INTERNAL_FIELDS}
    model.config.duplex_streaming = False
    with torch.no_grad():
        full_loss = model(**inputs, use_cache=False).loss["frame_loss"]
    model.config.duplex_streaming = True
    model.config.duplex_chunk_size = 16
    model.config.duplex_bptt = 1000
    with torch.no_grad():
        stream_loss = model(**inputs, use_cache=False).loss["frame_loss"]
    assert torch.allclose(full_loss, stream_loss, atol=1e-4, rtol=1e-4)


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_duplex_stream_rank_alignment_padding_is_loss_and_gradient_invariant() -> None:
    """Zero-weight dummy chunks appended for rank alignment leave loss and gradients unchanged."""
    from hyper_parallel.models.minicpm_o_4_5.modeling import modeling_minicpmo  # pylint: disable=C0415
    from hyper_parallel.models.minicpm_o_4_5.modeling.modeling_minicpmo import (  # pylint: disable=C0415
        MiniCPMO,
    )

    torch.manual_seed(0)
    model = MiniCPMO(_tiny_duplex_config())
    model.train()
    transform = build_minicpm_o_duplex_transform(
        processor=_DuplexFakeProcessor(), max_seq_len=64,
        listen_token_id=291, speak_token_id=292, turn_eos_token_id=293,
    )
    collator = build_minicpm_o_duplex_collate_fn(max_seq_len=128)
    batch = collator([transform.encode_sample(_synthetic_row())])
    inputs = {name: value for name, value in batch.items() if name not in OMNI_INTERNAL_FIELDS}
    baseline = model(**inputs, use_cache=False)
    baseline_loss = baseline.loss["frame_loss"]
    baseline_loss.backward()
    baseline_grads = {
        name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None
    }
    model.zero_grad()
    original_align = modeling_minicpmo._align_num_chunks
    modeling_minicpmo._align_num_chunks = lambda num_chunks, device: num_chunks + 2
    try:
        aligned = model(**inputs, use_cache=False)
    finally:
        modeling_minicpmo._align_num_chunks = original_align
    aligned_loss = aligned.loss["frame_loss"]
    assert torch.allclose(baseline_loss, aligned_loss, atol=1e-6, rtol=1e-6)
    aligned_loss.backward()
    checked = 0
    for name, param in model.named_parameters():
        if name in baseline_grads:
            assert param.grad is not None
            assert torch.allclose(baseline_grads[name], param.grad, atol=1e-6, rtol=1e-6)
            checked += 1
    assert checked == len(baseline_grads)


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_recompute_safe_cache_replays_and_promotes_without_double_append() -> None:
    """A second update for the same layer replays the stored entry instead of appending."""
    from hyper_parallel.models.minicpm_o_4_5.modeling.modeling_minicpmo import (  # pylint: disable=C0415
        _RecomputeSafeCache,
    )

    keys = torch.randn(1, 2, 4, 8)
    values = torch.randn(1, 2, 4, 8)
    cache = _RecomputeSafeCache()
    first = cache.update(keys, values, 0)
    assert torch.equal(first[0], keys)
    assert torch.equal(first[1], values)
    replay = cache.update(torch.randn_like(keys), torch.randn_like(values), 0)
    assert torch.equal(replay[0], keys)
    assert torch.equal(replay[1], values)
    promoted = cache.promote()
    base = promoted._layer_states(0)
    assert base is not None
    assert torch.equal(base[0], keys)
    grown = promoted.update(torch.randn_like(keys), torch.randn_like(values), 0)
    assert grown[0].shape[-2] == 8
    assert torch.equal(grown[0][:, :, :4, :], keys)


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_interleaved_window_backward_matches_single_graph_loss_and_grads() -> None:
    """Per-window interleaved backward reproduces the single-graph loss and Trainer-amplified gradients."""
    from hyper_parallel.models.minicpm_o_4_5.modeling.modeling_minicpmo import (  # pylint: disable=C0415
        MiniCPMO,
    )
    torch.manual_seed(0)
    config = _tiny_duplex_config()
    # Small chunks/bptt force several windows per sample so the per-window
    # backward, detached-leaf handoff and two-stage encoder backward all run.
    config.duplex_chunk_size = 4
    config.duplex_bptt = 2
    model = MiniCPMO(config)
    model.train()
    transform = build_minicpm_o_duplex_transform(
        processor=_DuplexFakeProcessor(), max_seq_len=64,
        listen_token_id=291, speak_token_id=292, turn_eos_token_id=293,
    )
    collator = build_minicpm_o_duplex_collate_fn(max_seq_len=128)
    batch = collator([transform.encode_sample(_synthetic_row()),
                      transform.encode_sample(_synthetic_row())])
    inputs = {name: value for name, value in batch.items() if name not in OMNI_INTERNAL_FIELDS}

    baseline = model(**inputs, use_cache=False)
    baseline_loss = baseline.loss["frame_loss"]
    baseline_metrics = {key: value.clone() for key, value in baseline.extra_metrics.items()}
    baseline_loss.backward()
    baseline_grads = {
        name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None
    }
    model.zero_grad()

    model.config.duplex_interleaved_backward = True
    interleaved = model(**inputs, use_cache=False)
    interleaved_loss = interleaved.loss["frame_loss"]
    assert torch.isfinite(interleaved_loss)
    assert torch.allclose(baseline_loss, interleaved_loss, atol=1e-5, rtol=1e-5)
    for key, value in baseline_metrics.items():
        assert torch.allclose(value, interleaved.extra_metrics[key], atol=1e-5, rtol=1e-5)
    # The Trainer's single backward on the anchored loss must be a safe no-op.
    interleaved_loss.backward()
    frame_tokens = int((batch["frame_labels"] != -100).sum().item())
    checked = 0
    for name, param in model.named_parameters():
        if name in baseline_grads:
            assert param.grad is not None
            assert torch.allclose(
                baseline_grads[name] * frame_tokens, param.grad,
                atol=1e-5 * frame_tokens, rtol=1e-5,
            )
            checked += 1
    assert checked == len(baseline_grads)


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_interleaved_backward_rank_alignment_padding_is_invariant() -> None:
    """Zero-weight dummy chunks appended for rank alignment leave the interleaved loss unchanged."""
    from hyper_parallel.models.minicpm_o_4_5.modeling import modeling_minicpmo  # pylint: disable=C0415
    from hyper_parallel.models.minicpm_o_4_5.modeling.modeling_minicpmo import (  # pylint: disable=C0415
        MiniCPMO,
    )

    torch.manual_seed(0)
    config = _tiny_duplex_config()
    config.duplex_chunk_size = 4
    config.duplex_bptt = 2
    config.duplex_interleaved_backward = True
    model = MiniCPMO(config)
    model.train()
    transform = build_minicpm_o_duplex_transform(
        processor=_DuplexFakeProcessor(), max_seq_len=64,
        listen_token_id=291, speak_token_id=292, turn_eos_token_id=293,
    )
    collator = build_minicpm_o_duplex_collate_fn(max_seq_len=128)
    batch = collator([transform.encode_sample(_synthetic_row())])
    inputs = {name: value for name, value in batch.items() if name not in OMNI_INTERNAL_FIELDS}
    baseline = model(**inputs, use_cache=False)
    baseline_loss = baseline.loss["frame_loss"]
    baseline_loss.backward()
    baseline_grads = {
        name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None
    }
    model.zero_grad()
    original_align = modeling_minicpmo._align_num_chunks
    modeling_minicpmo._align_num_chunks = lambda num_chunks, device: num_chunks + 2
    try:
        aligned = model(**inputs, use_cache=False)
    finally:
        modeling_minicpmo._align_num_chunks = original_align
    aligned_loss = aligned.loss["frame_loss"]
    assert torch.allclose(baseline_loss, aligned_loss, atol=1e-6, rtol=1e-6)
    aligned_loss.backward()
    checked = 0
    for name, param in model.named_parameters():
        if name in baseline_grads:
            assert param.grad is not None
            assert torch.allclose(baseline_grads[name], param.grad, atol=1e-6, rtol=1e-6)
            checked += 1
    assert checked == len(baseline_grads)


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_interleaved_dispatch_toggles_post_backward_reshard_and_restores() -> None:
    """The dispatch holds only the root unit's post-backward reshard off and restores it after."""
    from hyper_parallel.models.minicpm_o_4_5.modeling.modeling_minicpmo import (  # pylint: disable=C0415
        MiniCPMO,
    )
    torch.manual_seed(0)
    config = _tiny_duplex_config()
    config.duplex_chunk_size = 4
    config.duplex_bptt = 2
    config.duplex_interleaved_backward = True
    model = MiniCPMO(config)
    model.train()

    class _RecordingState:
        """State stub that records reshard_after_backward flips."""

        def __init__(self):
            object.__setattr__(self, "log", [])
            object.__setattr__(self, "reshard_after_backward", True)

        def __setattr__(self, name, value):
            object.__setattr__(self, name, value)
            if name == "reshard_after_backward":
                self.log.append(value)

    class _FakeScheduler:
        """Scheduler stub identified (or not) as the root unit."""

        def __init__(self, is_root):
            self._is_root = is_root
            self.hsdp_state = _RecordingState()

    class _SentinelUnit(torch.nn.Module):
        """Carries a fake scheduler; never invoked by the duplex paths."""

        def forward(self, *args, **kwargs):  # pylint: disable=unused-argument
            return None

    root_sentinel = _SentinelUnit()
    root_sentinel.hsdp_scheduler = _FakeScheduler(True)
    layer_sentinel = _SentinelUnit()
    layer_sentinel.hsdp_scheduler = _FakeScheduler(False)
    model.add_module("hsdp_root_sentinel", root_sentinel)
    model.add_module("hsdp_layer_sentinel", layer_sentinel)

    transform = build_minicpm_o_duplex_transform(
        processor=_DuplexFakeProcessor(), max_seq_len=64,
        listen_token_id=291, speak_token_id=292, turn_eos_token_id=293,
    )
    collator = build_minicpm_o_duplex_collate_fn(max_seq_len=128)
    batch = collator([transform.encode_sample(_synthetic_row())])
    inputs = {name: value for name, value in batch.items() if name not in OMNI_INTERNAL_FIELDS}
    outputs = model(**inputs, use_cache=False)
    loss = outputs.loss["frame_loss"]
    assert torch.isfinite(loss)
    # The root unit's flag is held off for the in-forward window backwards and
    # restored once the interleaved forward returns; non-root units are never
    # touched, so their streaming free-after-backward lifecycle is preserved.
    root_state = root_sentinel.hsdp_scheduler.hsdp_state
    layer_state = layer_sentinel.hsdp_scheduler.hsdp_state
    assert root_state.log == [False, True]
    assert root_state.reshard_after_backward is True
    assert layer_state.log == []
    assert layer_state.reshard_after_backward is True


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_sdpa_gqa_attention_matches_eager_attention_on_duplex_stream() -> None:
    """The registered fused-GQA sdpa kernel reproduces eager attention numerically."""
    from hyper_parallel.models.minicpm_o_4_5.modeling.modeling_minicpmo import (  # pylint: disable=C0415
        MiniCPMO,
        sdpa_gqa_attention_forward,
    )
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # pylint: disable=C0415

    assert ALL_ATTENTION_FUNCTIONS.get("sdpa_gqa") is sdpa_gqa_attention_forward
    torch.manual_seed(0)
    gqa_config = _tiny_duplex_config()
    gqa_config._attn_implementation = "sdpa_gqa"  # pylint: disable=protected-access
    gqa_model = MiniCPMO(gqa_config)
    gqa_model.eval()
    torch.manual_seed(0)
    eager_config = _tiny_duplex_config()
    eager_config._attn_implementation = "eager"  # pylint: disable=protected-access
    eager_model = MiniCPMO(eager_config)
    eager_model.eval()

    transform = build_minicpm_o_duplex_transform(
        processor=_DuplexFakeProcessor(), max_seq_len=64,
        listen_token_id=291, speak_token_id=292, turn_eos_token_id=293,
    )
    batch = build_minicpm_o_duplex_collate_fn(max_seq_len=128)([
        transform.encode_sample(_synthetic_row()),
    ])
    inputs = {name: value for name, value in batch.items() if name not in OMNI_INTERNAL_FIELDS}
    for model, streaming in ((eager_model, False), (eager_model, True), (gqa_model, True)):
        model.config.duplex_streaming = streaming
        model.config.duplex_chunk_size = 16
        model.config.duplex_bptt = 1000
    with torch.no_grad():
        full_eager = eager_model(**inputs, use_cache=False).loss["frame_loss"]
        stream_eager = eager_model(**inputs, use_cache=False).loss["frame_loss"]
        stream_gqa = gqa_model(**inputs, use_cache=False).loss["frame_loss"]
    assert torch.allclose(stream_eager, full_eager, atol=1e-4, rtol=1e-4)
    assert torch.allclose(stream_gqa, full_eager, atol=1e-4, rtol=1e-4)
