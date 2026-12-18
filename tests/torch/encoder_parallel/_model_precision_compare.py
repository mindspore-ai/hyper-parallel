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
"""Judge the thirty-step full-model GLM-5.3 Encoder-CP precision runs.

Reads ``runs/{E1,E2,E2b}/metrics.jsonl`` and applies the acceptance table:

* step 0 loss: ``abs < 0.005`` or ``rel < 0.5%``
* every step loss: ``abs < 0.01`` or ``rel < 1%``
* every step pre-clip global norm: relative delta inside ``+-5%``
* ``E2`` versus ``E2b``: bit-exact loss and global norm

``E1`` runs the same decoder-CP topology with ``encoder_cp_size=1``, so the
vision tower is replicated across the CP pair instead of split. The two roles
therefore differ only in how the image work is placed.

Writes ``comparison/<name>.json`` per pair and ``summary.md`` whose first line is
``PASS``, ``FAIL`` or ``BLOCKED``. Exit code is 0 only for ``PASS``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

_FIRST_ABS = 0.005
_FIRST_REL = 0.005
_ABS = 0.01
_REL = 0.01
_NORM_REL = 0.05
_REQUIRED = (
    "step",
    "loss",
    "pre_clip_global_norm",
    "input_hash",
    "finite",
    "images",
    "vision_params",
    "vision_zero_grad_params",
)
_ROLES = ("E1", "E2", "E2b")
_PAIRS = (
    ("E1", "E2", "encoder_cp 2 vs 1, decoder CP fixed at 2", False),
    ("E2", "E2b", "E2 deterministic repeat", True),
)


def _load(path: Path) -> list[dict[str, Any]]:
    """Read one ``metrics.jsonl`` run."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _missing(rows: Sequence[Mapping[str, Any]], expected_steps: int) -> list[str]:
    """Report incomplete rows, non-finite steps and image steps without vision gradients."""
    problems = []
    if len(rows) != expected_steps or any(row.get("step") != step for step, row in enumerate(rows)):
        problems.append(f"expected exactly {expected_steps} ordered steps numbered 0 through {expected_steps - 1}")
    for index, row in enumerate(rows):
        absent = [name for name in _REQUIRED if name not in row]
        if absent:
            problems.append(f"row {index} lacks {absent}")
            continue
        if not row["finite"]:
            problems.append(f"row {index} step {row['step']} is not finite")
        total, dead = int(row["vision_params"]), int(row["vision_zero_grad_params"])
        if total < 1:
            problems.append(f"row {index} step {row['step']} reports no vision parameters at all")
            continue
        # The vision tower must be fully differentiated on an image step: if any of
        # its parameters misses a gradient, the routed features never reached the
        # loss through that path. A text-only step must leave the whole tower idle,
        # which proves the fallback really skips vision instead of silently reusing
        # the previous step's inputs.
        if row["images"] and dead:
            problems.append(f"row {index} step {row['step']} carries {row['images']} image(s) but "
                            f"{dead}/{total} vision parameters received no gradient")
        if not row["images"] and dead != total:
            problems.append(f"row {index} step {row['step']} is text-only but only {dead}/{total} "
                            f"vision parameters stayed idle")
    return problems


def _compare(reference: Sequence[Mapping[str, Any]],
             candidate: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per-step absolute and relative deltas of loss and pre-clip global norm."""
    if len(reference) != len(candidate):
        raise SystemExit(f"step count mismatch; reference={len(reference)}; candidate={len(candidate)}")
    rows = []
    for left, right in zip(reference, candidate):
        if left["step"] != right["step"]:
            raise SystemExit(f"step order mismatch; reference={left['step']}; candidate={right['step']}")
        ref_loss, cand_loss = float(left["loss"]), float(right["loss"])
        ref_norm, cand_norm = float(left["pre_clip_global_norm"]), float(right["pre_clip_global_norm"])
        abs_loss = abs(cand_loss - ref_loss)
        abs_norm = abs(cand_norm - ref_norm)
        rows.append({
            "step": int(left["step"]),
            "images": int(left["images"]),
            "ref_loss": ref_loss,
            "cand_loss": cand_loss,
            "abs_loss": abs_loss,
            "rel_loss": abs_loss / abs(ref_loss) if ref_loss else float("inf"),
            "ref_global_norm": ref_norm,
            "cand_global_norm": cand_norm,
            "abs_norm": abs_norm,
            "rel_norm": abs_norm / abs(ref_norm) if ref_norm else float("inf"),
            "signed_rel_norm": (cand_norm - ref_norm) / abs(ref_norm) if ref_norm else float("inf"),
            "loss_equal": ref_loss == cand_loss,
            "norm_equal": ref_norm == cand_norm,
            "input_hash_equal": left["input_hash"] == right["input_hash"],
        })
    return rows


def _verdict(rows: Sequence[Mapping[str, Any]], *, zero_error: bool) -> dict[str, Any]:
    """Apply the acceptance table to one comparison."""
    maxima = {
        "max_abs_loss": max(row["abs_loss"] for row in rows),
        "max_rel_loss": max(row["rel_loss"] for row in rows),
        "max_abs_norm": max(row["abs_norm"] for row in rows),
        "max_rel_norm": max(row["rel_norm"] for row in rows),
    }
    if zero_error:
        failing = [
            row["step"] for row in rows
            if not (row["loss_equal"] and row["norm_equal"] and row["input_hash_equal"])
        ]
        return {
            "rule": "bit-exact loss and pre-clip global norm on identical inputs",
            "pass": not failing,
            "first_failing_step": failing[0] if failing else None,
            "failing_steps": failing[:20],
            **maxima,
        }
    first = rows[0]
    failing = [row["step"] for row in rows if not row["input_hash_equal"]]
    if not (first["abs_loss"] < _FIRST_ABS or first["rel_loss"] < _FIRST_REL):
        failing.append(first["step"])
    failing.extend(row["step"] for row in rows if not (row["abs_loss"] < _ABS or row["rel_loss"] < _REL))
    failing.extend(row["step"] for row in rows if not row["rel_norm"] <= _NORM_REL)
    failing = sorted(set(failing))
    return {
        "rule": "loss abs<0.005 OR rel<0.5% at step 0; abs<0.01 OR rel<1% every step; norm rel within +-5%",
        "pass": not failing,
        "first_failing_step": failing[0] if failing else None,
        "failing_steps": failing[:20],
        **maxima,
    }


def _summary(verdicts: Mapping[str, Mapping[str, Any]], blocked: Sequence[str],
             runs: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """Render the markdown verdict with a PASS/FAIL/BLOCKED first line."""
    if blocked:
        status = "BLOCKED"
    elif any(not entry["pass"] for entry in verdicts.values()):
        status = "FAIL"
    else:
        status = "PASS"
    lines = [status, "", f"# GLM-5.3 full-model Encoder-CP precision: {status}", ""]
    if blocked:
        lines.append("## Blocked")
        lines.extend(f"- {item}" for item in blocked)
        lines.append("")
    lines.append("| comparison | verdict | first failing step | max abs loss | max rel loss | max rel norm |")
    lines.append("|---|---|---|---|---|---|")
    for name, entry in verdicts.items():
        lines.append(
            f"| {name} | {'PASS' if entry['pass'] else 'FAIL'} | {entry['first_failing_step']} | "
            f"{entry['max_abs_loss']:.3e} | {entry['max_rel_loss']:.3e} | {entry['max_rel_norm']:.3e} |"
        )
    lines.append("")
    if runs:
        lines.append("## Step trajectory (loss / pre-clip global norm)")
        lines.append("")
        header = " | ".join(f"{role} loss | {role} norm" for role in runs)
        lines.append(f"| step | images | {header} |")
        lines.append("|---|---|" + "---|---|" * len(runs))
        for index in range(min(len(rows) for rows in runs.values())):
            cells = " | ".join(
                f"{float(rows[index]['loss']):.8f} | {float(rows[index]['pre_clip_global_norm']):.8f}"
                for rows in runs.values()
            )
            lines.append(f"| {index} | {runs[next(iter(runs))][index]['images']} | {cells} |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    """Compare every available pair and write the verdict."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="directory holding the run directories")
    parser.add_argument("--steps", type=int, default=30, help="judge this exact step count (default 30)")
    args = parser.parse_args()
    run_root = args.root or Path(os.environ.get("PRECISION_DIR", "/data/runs/model_precision"))
    comparison_dir = run_root / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    runs: dict[str, list[dict[str, Any]]] = {}
    blocked: list[str] = []
    for role in _ROLES:
        path = run_root / "runs" / role / "metrics.jsonl"
        if not path.is_file():
            blocked.append(f"missing run: {path}")
            continue
        rows = _load(path)
        problems = _missing(rows, args.steps)
        if problems:
            blocked.extend(f"{role}: {problem}" for problem in problems[:5])
            continue
        runs[role] = rows

    verdicts: dict[str, dict[str, Any]] = {}
    for reference_role, candidate_role, label, zero_error in _PAIRS:
        if reference_role not in runs or candidate_role not in runs:
            continue
        rows = _compare(runs[reference_role], runs[candidate_role])
        entry = _verdict(rows, zero_error=zero_error)
        name = f"{reference_role}_vs_{candidate_role}"
        verdicts[name] = entry
        (comparison_dir / f"{name}.json").write_text(json.dumps({
            "reference": reference_role,
            "candidate": candidate_role,
            "label": label,
            "zero_error": zero_error,
            **entry,
            "input_hash_mismatches": [row["step"] for row in rows if not row["input_hash_equal"]][:20],
            "rows": rows,
        }, indent=2) + "\n", encoding="utf-8")

    summary = _summary(verdicts, blocked, runs)
    (run_root / "summary.md").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0 if summary.splitlines()[0] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
