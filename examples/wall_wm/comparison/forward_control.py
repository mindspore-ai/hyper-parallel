#!/usr/bin/env python3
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
"""Isolate internal-format and AMP precision paths in a full-size dense forward.

This supplementary probe uses one otherwise idle NPU, no optimizer, and the
rank-0/step-1 inputs and weights from the four-rank 100-step diagnostic.
"""
import argparse
import gc
import json
from pathlib import Path

import torch
import torch_npu
from wall_wm.config.loader import load_config
from wall_wm.trainer.adapters.vga_model_adapter import VGAAdapter

from worker import Replay, load_common, no_weight_initialization, strict_determinism


def main() -> None:
    """Keep each control change explicit; do not alter either main training recipe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    cfg = load_config(str(args.assets / "reference.yaml"))
    cfg.model.init_action_from_dit = False
    cfg.model.init_cross_attn_q_from_dit = False
    with no_weight_initialization():
        model = VGAAdapter(cfg=cfg).create_model(None, None, cfg.model)
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.float()
    load_common(model, args, 0)
    model.to(torch.device("npu", 0)).train()
    replay = Replay(args, 0)
    reference = json.loads((args.assets / "reference/metrics-rank0.jsonl").read_text().splitlines()[0])
    hyper = json.loads((args.assets / "hyper/metrics-rank0.jsonl").read_text().splitlines()[0])
    results = []
    cases = (("original_amp_internal_on", True, True),
             ("original_amp_internal_off", False, True),
             ("original_amp_internal_on_repeat", True, True),
             ("dense_bf16_internal_off", False, False))
    for name, internal_format, amp in cases:
        torch.npu.config.allow_internal_format = internal_format
        if not amp:
            # A separate precision control: imitate FSDP's BF16 forward parameters.
            # No update is performed; FP32 common masters on disk stay unchanged.
            for parameter in model.parameters():
                if parameter.requires_grad:
                    parameter.data = parameter.data.to(torch.bfloat16)
        strict_determinism()
        inputs = replay.inputs(0, torch.device("npu", 0))
        assert replay.pending["input_sha256"] == reference["input_sha256"] == hyper["input_sha256"]
        with torch.autocast("npu", dtype=torch.bfloat16, enabled=amp):
            output = model(inputs=inputs, batch_idx=0)
        loss = float(output["total_loss"].detach().cpu())
        format_option = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT").decode()
        assert format_option == ("enable" if internal_format else "disable")
        row = {"case": name, "internal_format": internal_format, "internal_format_option": format_option,
               "amp": amp, "trainable_dtype": str(next(p for p in model.parameters() if p.requires_grad).dtype),
               "loss": loss, "reference_loss": reference["loss_local"], "hyper_loss": hyper["loss_local"],
               "abs_diff_reference": abs(loss - reference["loss_local"]),
               "abs_diff_hyper": abs(loss - hyper["loss_local"]),
               "input_sha256": replay.pending["input_sha256"], "rng_seed": replay.pending["rng_seed"],
               "deterministic": torch.are_deterministic_algorithms_enabled(),
               "warn_only": torch.is_deterministic_algorithms_warn_only_enabled()}
        results.append(row)
        (args.output / "forward-controls.json").write_text(json.dumps(results, indent=2))
        print("FORWARD_CONTROL", json.dumps(row), flush=True)
        del output, inputs
        gc.collect()
        torch.npu.empty_cache()


if __name__ == "__main__":
    main()
