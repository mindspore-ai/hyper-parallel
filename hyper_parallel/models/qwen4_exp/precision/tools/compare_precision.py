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
"""Check complete, paired Qwen4 Exp loss trajectories and export every comparison."""

import argparse
import csv
import json
import math
from pathlib import Path

PAIRS = (("hf", "hp"), ("hp", "fsdp"), ("fsdp", "hybrid"))


def _read(directory, case, steps, coco):
    rows = [json.loads(line) for line in (directory / f"{case}.jsonl").read_text().splitlines()]
    if [row["step"] for row in rows] != list(range(1, steps + 1)):
        raise ValueError(f"{case} requires steps 1 through {steps} exactly once in order")
    if len({row["initial_sha256"] for row in rows}) != 1 or len({row["batch_sha256"] for row in rows}) != steps:
        raise ValueError(f"{case} requires one checkpoint and {steps} distinct global batches")
    if not all(math.isfinite(row[key]) for row in rows for key in ("loss", "norm", "lr")):
        raise ValueError(f"{case} nonfinite value")
    if coco:
        _check_coco(case, rows)
    return rows


def _check_coco(case, rows):
    for row in rows:
        if row["lr"] != 1e-5 or row["tokens"] <= 0:
            raise ValueError(f"{case} invalid schedule or supervision at step {row['step']}")
        if not math.isfinite(row["head_update"]) or row["head_update"] <= 0:
            raise ValueError(f"{case} invalid head update at step {row['step']}")


def _compare(reference, candidate):
    paired = []
    for left, right in zip(reference, candidate, strict=True):
        for key in ("step", "initial_sha256", "batch_sha256", "lr"):
            if left[key] != right[key]:
                raise ValueError(f"Step {left['step']} mismatched {key}")
        if left.get("tokens") != right.get("tokens"):
            raise ValueError(f"Step {left['step']} mismatched target counts")
        absolute = abs(right["loss"] - left["loss"])
        denominator = abs(left["loss"])
        relative = absolute / denominator if denominator else (math.inf if absolute else 0.0)
        paired.append({"step": left["step"], "abs": absolute, "rel": relative,
                       "norm_abs": abs(right["norm"] - left["norm"])})
    result = {}
    for key in ("abs", "rel", "norm_abs"):
        worst = max(paired, key=lambda row: row[key])
        result[key] = {"max": worst[key], "step": worst["step"]}
        if key != "norm_abs":
            failures = [row["step"] for row in paired if row[key] >= 0.01]
            result[key].update(violations=len(failures), first=failures[0] if failures else None)
    result["pass"] = result["abs"]["max"] < 0.01 or result["rel"]["max"] < 0.01
    return result, paired


def main() -> None:
    """Require full-window absolute or full-window relative agreement for each pair."""
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--coco", action="store_true", help="Verify constant LR, supervision and output head updates")
    parser.add_argument("--vision", action="store_true", help="Compare the matched eight-rank vision runs")
    args = parser.parse_args()
    directory = args.directory
    pairs = (("vision_base", "vision_parallel"),) if args.vision else PAIRS
    cases = dict.fromkeys(name for pair in pairs for name in pair)
    curves = {name: _read(directory, name, args.steps, args.coco) for name in cases}
    rows = [{"step": item["step"], "initial_sha256": item["initial_sha256"], "batch_sha256": item["batch_sha256"],
             "lr": item["lr"]} for item in curves[pairs[0][0]]]
    for case, curve in curves.items():
        for row, point in zip(rows, curve, strict=True):
            row[f"{case}_loss"] = point["loss"]
            row[f"{case}_norm"] = point["norm"]
            if args.coco:
                row["tokens"] = point["tokens"]
                row[f"{case}_head_update"] = point["head_update"]
    results = {}
    for left, right in pairs:
        name = f"{left}_vs_{right}"
        results[name], paired = _compare(curves[left], curves[right])
        for row, point in zip(rows, paired, strict=True):
            row.update({f"{name}_{key}": point[key] for key in ("abs", "rel", "norm_abs")})
    with (directory / "steps.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = json.dumps(results, indent=2)
    print(summary)
    (directory / "results.json").write_text(summary + "\n")
    if not all(result["pass"] for result in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
