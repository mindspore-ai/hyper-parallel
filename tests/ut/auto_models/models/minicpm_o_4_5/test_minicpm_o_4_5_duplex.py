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
from hyper_parallel.models.minicpm_o_4_5.data.duplex_transform import build_minicpm_o_duplex_transform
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
    )
    collator = build_minicpm_o_duplex_collate_fn(max_seq_len=128)
    batch = collator([transform.encode_sample(_synthetic_row())])
    inputs = {name: value for name, value in batch.items() if name not in OMNI_INTERNAL_FIELDS}
    outputs = model(**inputs, use_cache=False)
    assert torch.isfinite(outputs.loss)
    outputs.loss.backward()
    assert model.apm.conv1.weight.grad is not None
    assert model.llm.model.layers[0].self_attn.q_proj.weight.grad is not None
    assert model.llm.lm_head.weight.grad is not None
    assert model.llm.lm_head.weight.grad[291].abs().sum() > 0
    assert model.llm.lm_head.weight.grad[292].abs().sum() > 0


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
    )
    batch = build_minicpm_o_duplex_collate_fn(max_seq_len=128)([
        transform.encode_sample(_synthetic_row()),
    ])
    inputs = {name: value for name, value in batch.items() if name not in OMNI_INTERNAL_FIELDS}
    model.config.duplex_streaming = False
    with torch.no_grad():
        full_loss = model(**inputs, use_cache=False).loss
    model.config.duplex_streaming = True
    model.config.duplex_chunk_size = 16
    model.config.duplex_bptt = 1000
    with torch.no_grad():
        stream_loss = model(**inputs, use_cache=False).loss
    assert torch.allclose(full_loss, stream_loss, atol=1e-4, rtol=1e-4)
