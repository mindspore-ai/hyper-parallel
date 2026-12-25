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
"""Rebuild EmiliaDuplex_qa stream data with the MiniCPM-o tokenizer.

The source parquet shards store ``timeline_slots`` token ids from the
Qwen3.5-style 248k vocabulary (listen=248044, speak=248045, end=248046),
which are out of range for MiniCPM-o's 151748-token embedding table. The raw
``assistant_text``, ``audio`` bytes, turn frame timing and per-frame
``yield_labels`` are stored in the same rows, so the stream records can be
regenerated for MiniCPM-o:

* prompt slots are replaced with the MiniCPM-o native ``prepare()`` duplex
  prefix ``<|im_start|>system\\nStreaming Omni Conversation.<|im_end|>`` (the
  raw prompt text is not stored in the parquet, only its source-vocab ids);
* Qwen3.5 wrappers ``[248045, 74455, 198, 248068, 248069]`` are dropped and
  ``assistant_text`` is re-tokenized with MiniCPM-o;
* listen/speak/end decision tokens are mapped to MiniCPM-o
  ``<|listen|>`` / ``<|speak|>`` / ``<|turn_eos|>``;
* optional ``--augment-mid-turn-speak`` (v2 packing): mid-turn text frames
  carry ``[<|speak|>, text]`` so every frame re-affirms the speak decision
  instead of text displacing it (reply frames already do);
* frame timing and per-frame ``yield_labels`` are preserved. The four turns
  interrupted mid-speech are truncated to their original spoken frame count.

Output records match the schema consumed by
``EmiliaDuplexStreamTransform`` and ``prepare_emilia_duplex_stream_data.py``.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import soundfile as sf

try:
    import pyarrow.parquet as pq
except ImportError as exc:  # pragma: no cover - dependency error path
    raise SystemExit(
        "prepare_emilia_duplex_stream_minicpmo_data requires pyarrow; install a "
        "version compatible with the training environment's NumPy"
    ) from exc

from hyper_parallel.models.minicpm_o_4_5.modeling.tokenization_minicpmo_fast import MiniCPMOTokenizerFast


SAMPLE_RATE = 16000
IGNORE_INDEX = -100
SOURCE_LISTEN_TOKEN_ID = 248044
SOURCE_SPEAK_TOKEN_ID = 248045
SOURCE_END_TOKEN_ID = 248046
DEFAULT_MAX_FRAMES = 2000
DEFAULT_PREFIX_TEXT = "<|im_start|>system\nStreaming Omni Conversation.<|im_end|>"
LISTEN_WEIGHT = 0.2
SPEAK_WEIGHT = 0.5
FIRST_TEXT_WEIGHT = 1.0
TEXT_WEIGHT = 0.5
END_WEIGHT = 0.5


def _iter_parquet_rows(paths: Sequence[Path], columns: Sequence[str]) -> Iterator[dict[str, Any]]:
    """Yield one parquet row at a time."""
    for path in paths:
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=1, columns=list(columns)):
            yield batch.to_pylist()[0]


def _decode_audio(row: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Decode FLAC bytes into ``[samples, channels]`` float32."""
    audio = row.get("audio") or {}
    payload = audio.get("bytes")
    if payload is None:
        path = audio.get("path")
        if not path:
            raise ValueError("audio row has neither bytes nor path")
        waveform, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        return waveform, int(sample_rate)
    waveform, sample_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
    return waveform, int(sample_rate)


def _select_channel(waveform: np.ndarray, channel: int) -> np.ndarray:
    """Return the user microphone channel."""
    if waveform.ndim == 1:
        return np.ascontiguousarray(waveform, dtype=np.float32)
    if channel < 0 or channel >= waveform.shape[1]:
        raise ValueError(f"user channel {channel} out of range for {waveform.shape[1]} channels")
    return np.ascontiguousarray(waveform[:, channel], dtype=np.float32)


def _sanitize(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in value)


def _frame_groups(slots: Sequence[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """Group non-prompt slots by frame, preserving the original order."""
    grouped: dict[int, list[dict[str, Any]]] = {}
    for slot in slots:
        if slot.get("kind") == "prompt":
            continue
        frame = int(slot.get("frame", -1))
        if frame < 0:
            continue
        grouped.setdefault(frame, []).append(slot)
    return grouped


def _frame_is_text(slots: Sequence[dict[str, Any]] | None) -> bool:
    if not slots or len(slots) != 1:
        return False
    slot = slots[0]
    return slot.get("kind") == "frame" and int(slot.get("token_id", -1)) not in (
        SOURCE_LISTEN_TOKEN_ID,
        SOURCE_SPEAK_TOKEN_ID,
        SOURCE_END_TOKEN_ID,
    )


def _special_ids(tokenizer: Any) -> dict[str, int]:
    ids = {
        "listen": int(tokenizer.convert_tokens_to_ids("<|listen|>")),
        "speak": int(tokenizer.convert_tokens_to_ids("<|speak|>")),
        "turn_eos": int(tokenizer.convert_tokens_to_ids("<|turn_eos|>")),
    }
    for name, token_id in ids.items():
        if token_id is None or token_id == tokenizer.unk_token_id:
            raise ValueError(f"tokenizer is missing the special token for {name}")
    return ids


def _reply_slots_are_valid(slots: Sequence[dict[str, Any]] | None) -> bool:
    if not slots:
        return False
    if slots[0].get("kind") != "frame" or int(slots[0].get("token_id", -1)) != SOURCE_SPEAK_TOKEN_ID:
        return False
    out_slots = [slot for slot in slots[1:] if slot.get("kind") == "out"]
    return bool(out_slots) and len(out_slots) == len(slots) - 1


def _build_record(
        row: dict[str, Any],
        *,
        tokenizer: Any,
        special_ids: dict[str, int],
        prefix_ids: list[int],
        audio_relative_path: str,
        max_frames: int,
        stats: dict[str, int],
        augment_mid_turn_speak: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Build one MiniCPM-o duplex stream session record."""
    slots = row.get("timeline_slots") or []
    if not slots:
        return None, "empty_timeline"
    num_frames = int(row.get("training_clock_frames") or 0)
    grouped = _frame_groups(slots)
    if num_frames <= 0:
        num_frames = max(grouped) + 1 if grouped else 0
    if num_frames > max_frames:
        return None, "too_many_frames"
    if set(grouped) != set(range(num_frames)):
        return None, "incomplete_frames"

    yield_labels = [float(value) for value in (row.get("yield_labels") or [])]
    frames: list[dict[str, Any]] = []
    listen_id = special_ids["listen"]
    for frame in range(num_frames):
        frames.append({
            "tokens": [listen_id],
            "labels": [listen_id],
            "weights": [LISTEN_WEIGHT],
            "yield_label": yield_labels[frame] if frame < len(yield_labels) else 0.0,
        })

    turns = row.get("turns") or []
    reply_frames = [int(turn.get("reply_decision_frame", -1)) for turn in turns]
    if any(reply_frame < 0 or reply_frame >= num_frames for reply_frame in reply_frames):
        return None, "bad_reply_frame"

    total_turns = 0
    for turn_index, turn in enumerate(turns):
        reply_frame = reply_frames[turn_index]
        if not _reply_slots_are_valid(grouped.get(reply_frame)):
            return None, "bad_reply_slots"
        next_reply = reply_frames[turn_index + 1] if turn_index + 1 < len(reply_frames) else num_frames
        available = next_reply - reply_frame
        if available <= 0:
            return None, "overlapping_reply"

        # Count the original one-token-per-frame response span.
        orig_text_count = 1
        cursor = reply_frame + 1
        while cursor < next_reply and _frame_is_text(grouped.get(cursor)):
            orig_text_count += 1
            cursor += 1
        completed = cursor < num_frames and any(
            int(slot.get("token_id", -1)) == SOURCE_END_TOKEN_ID for slot in (grouped.get(cursor) or [])
        )

        assistant_text = turn.get("assistant_text") or ""
        text_ids = tokenizer.encode(assistant_text, add_special_tokens=False)
        text_ids = [int(token_id) for token_id in text_ids]

        if completed:
            max_text_tokens = available - 1
            if len(text_ids) > max_text_tokens:
                stats["clipped_turns"] += 1
                text_ids = text_ids[:max_text_tokens]
        else:
            if len(text_ids) > orig_text_count:
                stats["interrupted_mid_speech_turns"] += 1
                text_ids = text_ids[:orig_text_count]
            elif len(text_ids) < orig_text_count:
                stats["short_interrupted_turns"] += 1

        # The reply frame emits the speak decision plus the first text token.
        reply_tokens = [special_ids["speak"]]
        reply_labels = [special_ids["speak"]]
        reply_weights = [SPEAK_WEIGHT]
        if text_ids:
            reply_tokens.append(text_ids[0])
            reply_labels.append(text_ids[0])
            reply_weights.append(FIRST_TEXT_WEIGHT)
        frames[reply_frame] = {
            "tokens": reply_tokens,
            "labels": reply_labels,
            "weights": reply_weights,
            "yield_label": frames[reply_frame]["yield_label"],
        }

        # Remaining text tokens stay one per frame. The v2 packing adds the
        # speak decision back onto every mid-turn text frame, so decisions
        # are re-affirmed per frame instead of being displaced by text (the
        # reply frame already carries [<|speak|>, first_text]).
        for offset, token_id in enumerate(text_ids[1:], start=1):
            frame_index = reply_frame + offset
            if augment_mid_turn_speak:
                frames[frame_index] = {
                    "tokens": [special_ids["speak"], token_id],
                    "labels": [special_ids["speak"], token_id],
                    "weights": [SPEAK_WEIGHT, TEXT_WEIGHT],
                    "yield_label": frames[frame_index]["yield_label"],
                }
                stats["mid_turn_speak_frames"] += 1
            else:
                frames[frame_index] = {
                    "tokens": [token_id],
                    "labels": [token_id],
                    "weights": [TEXT_WEIGHT],
                    "yield_label": frames[frame_index]["yield_label"],
                }

        if completed:
            end_frame = reply_frame + len(text_ids)
            frames[end_frame] = {
                "tokens": [special_ids["turn_eos"]],
                "labels": [special_ids["turn_eos"]],
                "weights": [END_WEIGHT],
                "yield_label": frames[end_frame]["yield_label"],
            }
        total_turns += 1

    if not any(label != IGNORE_INDEX for frame in frames for label in frame["labels"]):
        return None, "no_supervision"

    stats["turns"] += total_turns
    return {
        "session_id": row.get("session_id"),
        "parent_session_id": row.get("parent_session_id"),
        "original_session_id": row.get("original_session_id"),
        "language": row.get("language"),
        "source_family": row.get("source_family"),
        "audio_path": audio_relative_path,
        "prefix_input_ids": list(prefix_ids),
        "frames": frames,
        "num_frames": len(frames),
    }, "ok"


def _validate_record(record: dict[str, Any], vocab_size: int) -> None:
    for field, values in (("prefix_input_ids", record["prefix_input_ids"]),):
        bad = sorted({int(v) for v in values if int(v) < 0 or int(v) >= vocab_size})
        if bad:
            raise ValueError(f"{record['session_id']} has out-of-vocab {field}: {bad[:8]}")
    for frame_index, frame in enumerate(record["frames"]):
        for token_id, label in zip(frame["tokens"], frame["labels"]):
            if token_id < 0 or token_id >= vocab_size:
                raise ValueError(
                    f"{record['session_id']} frame {frame_index} has out-of-vocab token {token_id}"
                )
            if label != IGNORE_INDEX and (label < 0 or label >= vocab_size):
                raise ValueError(
                    f"{record['session_id']} frame {frame_index} has out-of-vocab label {label}"
                )


def prepare_emilia_duplex_stream_minicpmo_data(
        source: Path,
        output_json: Path,
        tokenizer_model_path: Path,
        *,
        prefix_text: str = DEFAULT_PREFIX_TEXT,
        max_sessions: int | None = None,
        user_channel: int = 0,
        max_frames: int = DEFAULT_MAX_FRAMES,
        augment_mid_turn_speak: bool = False,
        reuse_audio: bool = False,
        overwrite: bool = False,
) -> dict[str, int]:
    """Write MiniCPM-o-tokenized duplex stream ``data.json``.

    Args:
        source: Directory containing EmiliaDuplex_qa ``**/*.parquet`` shards.
        output_json: Destination JSON path. Audio files are written under
            ``output_json.parent/audio`` unless ``reuse_audio`` finds them.
        tokenizer_model_path: MiniCPM-o checkpoint directory with tokenizer.
        prefix_text: MiniCPM-o duplex prefix used for every session because the
            source prompt text is not stored in the parquet.
        max_sessions: Optional cap on written sessions.
        user_channel: Stereo channel carrying the user microphone.
        max_frames: Skip sessions with more than this many 80 ms frames.
        augment_mid_turn_speak: v2 packing -- mid-turn text frames carry
            ``[<|speak|>, text]`` so the speak decision is re-affirmed every
            frame instead of being displaced by text.
        reuse_audio: Reuse existing ``audio/<session_id>.wav`` files.
        overwrite: Replace an existing ``output_json`` instead of failing.

    Returns:
        Conversion counters.
    """
    shards = sorted(source.rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shards under {source}")
    if output_json.exists() and not overwrite:
        raise FileExistsError(f"{output_json} already exists; pass --overwrite to replace it")
    output_json.parent.mkdir(parents=True, exist_ok=True)
    audio_dir = output_json.parent / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = MiniCPMOTokenizerFast.from_pretrained(str(tokenizer_model_path), local_files_only=True)
    vocab_size = len(tokenizer)
    special_ids = _special_ids(tokenizer)
    prefix_ids = [int(token_id) for token_id in tokenizer.encode(prefix_text, add_special_tokens=False)]

    columns = (
        "session_id",
        "parent_session_id",
        "original_session_id",
        "source_family",
        "language",
        "audio",
        "timeline_slots",
        "turns",
        "yield_labels",
        "training_clock_frames",
        "timing_status",
        "alignment_issue",
    )
    records: list[dict[str, Any]] = []
    skips: dict[str, int] = {}
    stats: dict[str, int] = {
        "turns": 0,
        "clipped_turns": 0,
        "interrupted_mid_speech_turns": 0,
        "short_interrupted_turns": 0,
        "mid_turn_speak_frames": 0,
        "audio_written": 0,
        "audio_reused": 0,
    }
    sessions_read = 0

    for row in _iter_parquet_rows(shards, columns):
        if max_sessions is not None and len(records) >= max_sessions:
            break
        sessions_read += 1
        if row.get("alignment_issue") is not None or row.get("timing_status") != "training_aligned":
            skips["not_aligned"] = skips.get("not_aligned", 0) + 1
            continue

        session_id = _sanitize(str(row.get("session_id") or f"session_{sessions_read:08d}"))
        audio_relative_path = f"audio/{session_id}.wav"
        audio_path = output_json.parent / audio_relative_path
        if reuse_audio and audio_path.exists():
            stats["audio_reused"] += 1
        else:
            try:
                waveform, sample_rate = _decode_audio(row)
                user_waveform = _select_channel(waveform, user_channel)
            except Exception as error:  # noqa: BLE001 - dataset skip path
                print(f"[skip] {row.get('session_id')}: {error}", file=sys.stderr)
                continue
            if sample_rate != SAMPLE_RATE:
                skips["bad_sample_rate"] = skips.get("bad_sample_rate", 0) + 1
                continue
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(audio_path), np.clip(user_waveform, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
            stats["audio_written"] += 1

        record, reason = _build_record(
            row,
            tokenizer=tokenizer,
            special_ids=special_ids,
            prefix_ids=prefix_ids,
            audio_relative_path=audio_relative_path,
            max_frames=max_frames,
            stats=stats,
            augment_mid_turn_speak=augment_mid_turn_speak,
        )
        if record is None:
            skips[reason] = skips.get(reason, 0) + 1
            continue
        _validate_record(record, vocab_size)
        records.append(record)

    if not records:
        raise RuntimeError("no duplex stream records produced; check filters/schema")

    with output_json.open("w", encoding="utf-8") as json_file:
        json.dump(records, json_file, ensure_ascii=False, indent=1)

    result = {
        "sessions_read": sessions_read,
        "records": len(records),
        "skipped": sum(skips.values()),
        **{f"skipped_{key}": value for key, value in sorted(skips.items())},
        **stats,
        "vocab_size": vocab_size,
        "listen_token_id": special_ids["listen"],
        "speak_token_id": special_ids["speak"],
        "turn_eos_token_id": special_ids["turn_eos"],
        "prefix_tokens": len(prefix_ids),
    }
    return result


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("/disk0/z30015122/dataset/EmiliaDuplex_qa/data/qa"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/disk0/z30015122/dataset/data_duplex_stream/data_minicpmo.json"),
    )
    parser.add_argument(
        "--tokenizer-model-path",
        type=Path,
        default=Path("/disk2/z30015122/MiniCPM-o-4_5/models/OpenBMB/MiniCPM-o-4_5"),
    )
    parser.add_argument("--prefix-text", default=DEFAULT_PREFIX_TEXT)
    parser.add_argument("--max-sessions", type=int, default=None)
    parser.add_argument("--user-channel", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument(
        "--augment-mid-turn-speak",
        action="store_true",
        help="v2 packing: mid-turn text frames carry [<|speak|>, text] so the "
        "speak decision is never displaced by text",
    )
    parser.add_argument("--reuse-audio", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    stats = prepare_emilia_duplex_stream_minicpmo_data(
        source=args.source,
        output_json=args.output_json,
        tokenizer_model_path=args.tokenizer_model_path,
        prefix_text=args.prefix_text,
        max_sessions=args.max_sessions,
        user_channel=args.user_channel,
        max_frames=args.max_frames,
        augment_mid_turn_speak=args.augment_mid_turn_speak,
        reuse_audio=args.reuse_audio,
        overwrite=args.overwrite,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print(f"dataset written to {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

