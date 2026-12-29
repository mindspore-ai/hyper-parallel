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
"""
Usage (single NPU card, bf16, ~2.5 min/session, zjcpy311 env):

    ASCEND_RT_VISIBLE_DEVICES=0 python eval_duplex_decisions.py \
        --model-path /disk0/output/minicpm_duplex/checkpoints_v2fixB_ckpt/global_step_100/hf_ckpt \
        --tag hp_ckpt100 --start 800 --end 830 \
        --out /disk0/output/minicpm_duplex/eval_heldout_hp_ckpt100.json

    ASCEND_RT_VISIBLE_DEVICES=1 python eval_duplex_decisions.py \
        --model-path /disk2/MiniCPM-o-4_5/models/OpenBMB/MiniCPM-o_4_5 \
        --tag hp_base --start 800 --end 830 \
        --out /disk0/output/minicpm_duplex/eval_heldout_hp_base.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

SUBMIT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SUBMIT_ROOT)

import hyper_parallel  # noqa: E402
from hyper_parallel.data.constants import ONLINE_SOURCE_PATH_KEY  # noqa: E402
from hyper_parallel.models.minicpm_o_4_5.data.duplex_collate_fn import (  # noqa: E402
    build_minicpm_o_duplex_collate_fn,
)
from hyper_parallel.models.minicpm_o_4_5.data.duplex_json_transform import (  # noqa: E402
    build_minicpm_o_duplex_json_transform,
)
from hyper_parallel.models.minicpm_o_4_5.modeling.configuration_minicpmo import (  # noqa: E402
    MiniCPMOConfig,
)
from hyper_parallel.models.minicpm_o_4_5.modeling.modeling_minicpmo import MiniCPMO  # noqa: E402

try:
    from transformers.cache_utils import DynamicCache  # noqa: E402
except ImportError:  # transformers 5.x also exposes cache classes at the top level
    from transformers import DynamicCache  # noqa: E402

LISTEN_ID = 151705
SPEAK_ID = 151706
IGNORE_INDEX = -100
CHUNK_TOKENS = 1024
BASE_MODEL_DIR = "/disk2/MiniCPM-o-4_5/models/OpenBMB/MiniCPM-o-4_5"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--data", default="/disk0/dataset/data_duplex_stream/data_minicpmo_v2.json")
    parser.add_argument("--start", type=int, default=800)
    parser.add_argument("--end", type=int, default=830)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def load_model(model_path: str):
    """Load the vendored MiniCPMO bf16 on NPU:0 plus the training processor.

    The hf export writes the trained config and weights but not the vendored
    ``modeling_minicpmo.py`` (the remote-code save skips it), so the model
    CLASS is imported from this tree and only weights/config come from
    ``model_path``. ``init_tts``/``init_vision`` are forced off to mirror the
    training recipe (the original base config enables every tower); the
    processor is training-invariant and always comes from the base directory.
    """
    from transformers import AutoProcessor

    if not hyper_parallel.__file__.startswith(SUBMIT_ROOT):
        raise SystemExit(f"hyper_parallel resolves outside this tree: {hyper_parallel.__file__}")
    config = MiniCPMOConfig.from_pretrained(model_path, local_files_only=True)
    config.init_tts = False
    config.init_vision = False
    config.init_audio = True
    config.audio_chunk_length = float(getattr(config, "audio_chunk_length", 1.0))
    model = MiniCPMO.from_pretrained(
        model_path,
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="sdpa_gqa",
        local_files_only=True,
    )
    model.eval()
    model.to("npu:0")
    processor = AutoProcessor.from_pretrained(BASE_MODEL_DIR, trust_remote_code=True, local_files_only=True)
    return model, processor


def to_device(obj, device):
    """Mirror the Trainer's recursive batch-device transfer (``base.py _to_device``)."""
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {key: to_device(value, device) for key, value in obj.items()}
    if isinstance(obj, list):
        return [to_device(value, device) for value in obj]
    if isinstance(obj, tuple):
        return tuple(to_device(value, device) for value in obj)
    return obj


def build_token_positions(sample, step_list, prompt_len, output_len):
    """Mirror ``_build_duplex_sample_sequences``'s placement walk in plain Python.

    Returns ``seq_pos``: the sequence position of each flat output token.
    The walk also implies each audio token's position; that list is validated
    against the sample's own ``audio_positions`` so the mirror is provably
    the build loop (and ``seq_pos`` with it).
    """
    total_audio = int(sample["audio_positions"].numel())
    seq_pos = [0] * output_len
    audio_pos = []
    cursor = prompt_len
    ptr = 0
    for step in range(total_audio):
        audio_pos.append(cursor)
        cursor += 1
        while ptr < output_len and step_list[ptr] <= step:
            seq_pos[ptr] = cursor
            cursor += 1
            ptr += 1
    while ptr < output_len:
        seq_pos[ptr] = cursor
        cursor += 1
        ptr += 1
    if audio_pos != sample["audio_positions"].tolist():
        raise ValueError("audio position mirror diverged from the build loop")
    total_len = int(sample["embeds"].shape[0])
    if cursor != total_len or ptr != output_len:
        raise ValueError(f"position walk ended at {cursor}/{ptr}, expected {total_len}/{output_len}")
    return seq_pos


@torch.no_grad()
def forward_session(model, sample, frame_rows_wanted, device):
    """One no-grad chunked forward over the interleaved sequence.

    Replicates the training chunk loop's LLM call verbatim (``llm.model`` with
    ``inputs_embeds``, a ones attention mask over ``[0, end)``, absolute
    ``position_ids``, persistent cache); chunk size only affects speed, not
    logits. Readouts are vectorized per chunk -- per-position ``.item()`` would
    sync the NPU once per token. Returns:

    * ``frame_rows``: frame id -> (listen logit, speak logit) at the row that
      predicts the frame's first token;
    * ``ce_logprobs``: target position -> (label, full-vocab logprob).
    """
    embeds = sample["embeds"]
    labels_list = sample["labels"].tolist()
    total_tokens = int(embeds.shape[0])
    # Two-column lm_head slice for listen/speak raw logits (the same weight
    # slice trick as ``_duplex_yield_logits``, kept per-column).
    control_weight = model.llm.lm_head.weight[[LISTEN_ID, SPEAK_ID], :]
    cache = DynamicCache()
    frame_rows = {}
    ce_logprobs = {}
    for start in range(0, total_tokens, CHUNK_TOKENS):
        end = min(start + CHUNK_TOKENS, total_tokens)
        outputs = model.llm.model(
            input_ids=None,
            inputs_embeds=embeds[start:end].unsqueeze(0),
            attention_mask=torch.ones((1, end), dtype=torch.long, device=device),
            position_ids=torch.arange(start, end, dtype=torch.long, device=device).unsqueeze(0),
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        hidden = outputs.last_hidden_state[0]

        # Frame decision rows that live in this chunk.
        local_frames = [(row - start, fid) for row, fid in frame_rows_wanted if start <= row < end]
        if local_frames:
            row_idx = torch.tensor([row for row, _ in local_frames], device=device)
            decision_logits = torch.nn.functional.linear(hidden[row_idx].float(), control_weight.float())
            listen_vals = decision_logits[:, 0].cpu().tolist()
            speak_vals = decision_logits[:, 1].cpu().tolist()
            for (_, fid), lv, sv in zip(local_frames, listen_vals, speak_vals):
                frame_rows[fid] = (lv, sv)

        # CE readout: the row at pos predicts labels[pos + 1].
        rows: list[int] = []
        targets: list[int] = []
        labels: list[int] = []
        for pos in range(start, end):
            target_pos = pos + 1
            if target_pos >= total_tokens:
                break
            label = labels_list[target_pos]
            if label != IGNORE_INDEX:
                rows.append(pos - start)
                targets.append(target_pos)
                labels.append(label)
        if rows:
            row_idx = torch.tensor(rows, device=device)
            label_idx = torch.tensor(labels, device=device)
            sel = model.llm.lm_head(hidden[row_idx]).float()
            logprobs = torch.log_softmax(sel, dim=-1)
            vals = logprobs.gather(1, label_idx.unsqueeze(1)).squeeze(1).cpu().tolist()
            for target_pos, label, val in zip(targets, labels, vals):
                ce_logprobs[target_pos] = (label, val)
        del outputs, hidden
    return frame_rows, ce_logprobs


def auc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """AUC of a score separating positives from negatives (rank statistic)."""
    if not pos_scores or not neg_scores:
        return float("nan")
    wins = ties = 0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1
            elif p == n:
                ties += 1
    return (wins + 0.5 * ties) / (len(pos_scores) * len(neg_scores))


def eval_session(model, transform, collator, record, data_path):
    """Run one held-out session through the submit training path and score it."""
    record = dict(record)
    record[ONLINE_SOURCE_PATH_KEY] = data_path
    encoded = transform.encode_sample(record)
    batch = collator([encoded])
    device = model.llm.model.embed_tokens.weight.device
    batch = to_device(batch, device)
    samples = model._build_duplex_sample_sequences(batch, device)
    sample = samples[0]
    prompt_len = int(batch["duplex_prompt_lengths"][0].item())
    output_len = int(batch["duplex_output_lengths"][0].item())
    step_list = batch["duplex_output_steps"][0, :output_len].tolist()
    seq_pos = build_token_positions(sample, step_list, prompt_len, output_len)

    frames = record["frames"]
    offsets = []
    cursor = 0
    for frame in frames:
        offsets.append(cursor)
        cursor += len(frame["tokens"])
    frame_rows_wanted = [
        (seq_pos[offsets[fid]] - 1, fid)
        for fid, frame in enumerate(frames)
        if frame["tokens"][0] in (LISTEN_ID, SPEAK_ID)
    ]
    frame_rows, ce_logprobs = forward_session(model, sample, frame_rows_wanted, device)

    yields = [float(frame.get("yield_label", 0.0)) for frame in frames]
    session = {
        "session_id": record.get("session_id"),
        "num_frames": len(frames),
        "decision_correct": 0,
        "decision_total": 0,
        "speak_correct": 0,
        "speak_total": 0,
        "listen_correct": 0,
        "listen_total": 0,
        "listen_false_speak": 0,
        "yield1_listen_margin": [],
        "speak_frame_margin": [],
        "other_listen_margin": [],
        "text_logprob_sum": 0.0,
        "text_token_count": 0,
    }
    for frame_id, (listen_l, speak_l) in frame_rows.items():
        gt = frames[frame_id]["tokens"][0]
        session["decision_total"] += 1
        predicted = SPEAK_ID if speak_l > listen_l else LISTEN_ID
        if predicted == gt:
            session["decision_correct"] += 1
        margin = speak_l - listen_l
        if gt == SPEAK_ID:
            session["speak_total"] += 1
            session["speak_correct"] += int(predicted == SPEAK_ID)
            session["speak_frame_margin"].append(margin)
        else:
            session["listen_total"] += 1
            session["listen_correct"] += int(predicted == LISTEN_ID)
            session["listen_false_speak"] += int(predicted == SPEAK_ID)
            if yields[frame_id] == 1.0:
                session["yield1_listen_margin"].append(margin)
            else:
                session["other_listen_margin"].append(margin)

    for _pos, (label, logprob) in ce_logprobs.items():
        if label in (LISTEN_ID, SPEAK_ID, IGNORE_INDEX):
            continue
        session["text_logprob_sum"] += logprob
        session["text_token_count"] += 1
    return session


def main():
    args = parse_args()
    torch.manual_seed(42)
    with open(args.data) as f:
        records = json.load(f)
    selected = records[args.start:args.end]

    print(f"[eval:{args.tag}] model={args.model_path}")
    print(f"[eval:{args.tag}] sessions {args.start}..{args.end - 1} ({len(selected)} sessions)")
    model, processor = load_model(args.model_path)
    transform = build_minicpm_o_duplex_json_transform(
        processor=processor, max_seq_len=2048, training_mode="sft",
    )
    collator = build_minicpm_o_duplex_collate_fn(max_seq_len=2048)

    results = []
    for index, record in enumerate(selected):
        t0 = time.time()
        try:
            session = eval_session(model, transform, collator, record, os.path.abspath(args.data))
        except Exception as error:  # noqa: BLE001
            print(f"[eval:{args.tag}] session {args.start + index} failed: {type(error).__name__}: {error}")
            continue
        session["index"] = args.start + index
        session["wall_seconds"] = time.time() - t0
        results.append(session)
        print(
            f"[eval:{args.tag}] {args.start + index}: frames={session['num_frames']} "
            f"acc={session['decision_correct']}/{session['decision_total']} "
            f"speak_rec={session['speak_correct']}/{session['speak_total']} "
            f"listen_ok={session['listen_correct']}/{session['listen_total']} "
            f"text_lp={session['text_logprob_sum'] / max(session['text_token_count'], 1):.3f} "
            f"({session['wall_seconds']:.1f}s)"
        )

    agg = {
        "tag": args.tag,
        "model_path": args.model_path,
        "n_sessions": len(results),
        "decision_accuracy": sum(r["decision_correct"] for r in results)
        / max(sum(r["decision_total"] for r in results), 1),
        "speak_frame_recall": sum(r["speak_correct"] for r in results)
        / max(sum(r["speak_total"] for r in results), 1),
        "listen_frame_accuracy": sum(r["listen_correct"] for r in results)
        / max(sum(r["listen_total"] for r in results), 1),
        "interrupt_rate": sum(r["listen_false_speak"] for r in results)
        / max(sum(r["listen_total"] for r in results), 1),
        "text_mean_logprob": sum(r["text_logprob_sum"] for r in results)
        / max(sum(r["text_token_count"] for r in results), 1),
    }
    pos = [m for r in results for m in r["speak_frame_margin"]]
    neg = [m for r in results for m in r["yield1_listen_margin"]]
    agg["yield_auc"] = auc(pos, neg)
    agg["speak_margin_mean"] = float(np.mean(pos)) if pos else float("nan")
    agg["yield1_margin_mean"] = float(np.mean(neg)) if neg else float("nan")

    print(f"\n[eval:{args.tag}] === SUMMARY ===")
    for key, value in agg.items():
        print(f"[eval:{args.tag}] {key}: {value}")

    with open(args.out, "w") as f:
        json.dump({"aggregate": agg, "sessions": results}, f, indent=2, ensure_ascii=False)
    print(f"[eval:{args.tag}] wrote {args.out}")


if __name__ == "__main__":
    main()
