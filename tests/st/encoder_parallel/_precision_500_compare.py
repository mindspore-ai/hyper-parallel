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
"""Judge the five GLM-5.3 vision precision runs and draw the four check curves.

Reads ``runs/<role>/metrics.jsonl``, compares the four pairs the matrix asks
about, writes ``comparison/*.json``, ``comparison/precision_curves.{png,svg}``
and ``summary.md`` whose first line is ``PASS``, ``FAIL`` or ``BLOCKED``.

The four plotted checks are loss absolute, loss relative, global-norm absolute
and global-norm relative; each panel carries two series so one figure covers
both the single-card-versus-transformers and the multi-card-versus-single-card
alignment.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

_FIRST_ABS = 0.005
_FIRST_REL = 0.005
_ABS = 0.01
_REL = 0.01
_NORM_REL = 0.05
_REQUIRED = ("step", "loss", "pre_clip_global_norm", "lr", "input_hash", "finite")
_ROLES = ("R1", "R1b", "R2", "C1", "C1b")
_PAIRS = (
    ("R1", "R2", "single card vs transformers", False),
    ("R2", "C1", "multi card vs single card", False),
    ("R1", "R1b", "R1 deterministic repeat", True),
    ("C1", "C1b", "C1 deterministic repeat", True),
)


def _load(path: Path) -> list[dict[str, Any]]:
    """Read one ``metrics.jsonl`` run."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _missing(rows: Sequence[Mapping[str, Any]], expected_steps: int = 500) -> list[str]:
    """Report incomplete rows and non-finite steps."""
    problems = []
    if len(rows) != expected_steps or any(row.get("step") != step for step, row in enumerate(rows)):
        problems.append(f"expected exactly {expected_steps} ordered steps numbered 0 through {expected_steps - 1}")
    for index, row in enumerate(rows):
        absent = [name for name in _REQUIRED if name not in row]
        if absent:
            problems.append(f"row {index} lacks {absent}")
        elif not row["finite"]:
            problems.append(f"row {index} step {row['step']} is not finite")
        elif row.get("zero_grad_params"):
            problems.append(f"row {index} step {row['step']} has {row['zero_grad_params']} zero-gradient parameters")
    return problems


def _compare(reference: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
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
            "lr_equal": left["lr"] == right["lr"],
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
            if not (row["loss_equal"] and row["norm_equal"] and row["input_hash_equal"] and row["lr_equal"])
        ]
        return {
            "rule": "bit-exact loss and pre-clip global norm",
            "pass": not failing,
            "first_failing_step": failing[0] if failing else None,
            "failing_steps": failing[:20],
            **maxima,
        }
    first = rows[0]
    failing = [row["step"] for row in rows if not (row["input_hash_equal"] and row["lr_equal"])]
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


def _plot_value(value: float, log: bool) -> float:
    """Keep log panels finite when a delta is exactly zero."""
    return max(abs(value), 1e-12) if log else value


def _panel(axis: Any, series: Sequence[Mapping[str, Any]], key: str, title: str, *,
           unit: str, scale: float = 1.0, log: bool = False,
           thresholds: Sequence[tuple[float, str]] = (), band: Optional[float] = None) -> None:
    """Draw one check with every comparison series on it."""
    for entry in series:
        rows = entry["rows"]
        axis.plot([row["step"] for row in rows],
                  [_plot_value(float(row[key]) * scale, log) for row in rows],
                  linewidth=1.2, label=entry["label"])
    if log:
        axis.set_yscale("log")
    for value, label in thresholds:
        axis.axhline(_plot_value(value * scale, log), linestyle="--", linewidth=0.9, color="crimson", label=label)
    if band is not None:
        axis.axhspan(-band * scale, band * scale, color="tab:green", alpha=0.08, label=f"+-{band * scale:g} bound")
    axis.set_title(title)
    axis.set_xlabel("optimizer step")
    axis.set_ylabel(unit)
    axis.grid(True, which="both", alpha=0.2)
    axis.legend(fontsize=7)


def _plot(series: Sequence[Mapping[str, Any]], output: Path) -> Optional[str]:
    """Render the four acceptance checks into one figure.

    Returns:
        ``None`` when the figure was written, or a reason string when the
        runner has no matplotlib. The per-step numbers live in the comparison
        JSONs either way, so a missing plotting stack never fails the run.
    """
    try:
        import matplotlib  # pylint: disable=C0415
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt  # pylint: disable=C0415
    except ImportError:  # pragma: no cover - dependency guard
        return "matplotlib is unavailable on the runner; draw the curves from comparison/*.json"
    figure, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), dpi=200)
    _panel(axes[0][0], series, "abs_loss", "Loss |candidate - reference| (absolute)",
           unit="absolute loss delta", log=True,
           thresholds=((_FIRST_ABS, "0.005 at step 0"), (_ABS, "0.01 every step")))
    _panel(axes[0][1], series, "rel_loss", "Loss relative delta",
           unit="relative loss delta (%)", scale=100.0, log=True,
           thresholds=((_FIRST_REL, "0.5% at step 0"), (_REL, "1% every step")))
    _panel(axes[1][0], series, "abs_norm", "Pre-clip global norm |delta| (absolute)",
           unit="absolute norm delta", log=True)
    _panel(axes[1][1], series, "signed_rel_norm", "Pre-clip global norm relative delta (judged)",
           unit="relative norm delta (%)", scale=100.0, band=_NORM_REL)
    axes[1][1].set_title("Pre-clip global norm relative delta (+-5% is the judged bound)")
    figure.suptitle(f"GLM-5.3 vision module, {len(series[0]['rows'])}-step precision", fontsize=13)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"))
    figure.savefig(output.with_suffix(".svg"))
    plt.close(figure)
    return None


def _summary(verdicts: Mapping[str, Mapping[str, Any]], blocked: Sequence[str],
             plot_path: Optional[Path], runs: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
             notes: Sequence[str] = ()) -> str:
    """Render the markdown verdict with a PASS/FAIL/BLOCKED first line."""
    if blocked:
        status = "BLOCKED"
    elif any(not entry["pass"] for entry in verdicts.values()):
        status = "FAIL"
    else:
        status = "PASS"
    lines = [status, "", f"# GLM-5.3 vision precision summary: {status}", ""]
    if blocked:
        lines.append("## Blocked")
        lines.extend(f"- {item}" for item in blocked)
        lines.append("")
    if notes:
        lines.append("## Notes")
        lines.extend(f"- {item}" for item in notes)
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
        lines.append("## Final-step gradient groups (pre-clip norm)")
        lines.append("")
        lines.append("| run | tower | connector | head |")
        lines.append("|---|---|---|---|")
        for role, rows in runs.items():
            last = rows[-1]
            lines.append(
                f"| {role} | {last.get('grad_norm_tower', float('nan')):.4e} | "
                f"{last.get('grad_norm_connector', float('nan')):.4e} | "
                f"{last.get('grad_norm_head', float('nan')):.4e} |"
            )
        lines.append("")
    if plot_path is not None:
        lines.append(f"Curves: `{plot_path.name}` and `{plot_path.with_suffix('.svg').name}` "
                     "(loss absolute, loss relative, norm absolute, norm relative)")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    """Compare every available pair, plot the four checks, write the summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="directory containing the five run directories")
    parser.add_argument("--allow-partial", action="store_true",
                        help="write the pairs that are complete and skip the verdict while a run is missing; "
                             "used by the two-card stage that runs before the parallel roles finish")
    window = parser.add_mutually_exclusive_group()
    window.add_argument("--steps", type=int, choices=(*range(30, 51), 500), metavar="30..50 or 500",
                        default=40, help="judge this exact step count (default 40)")
    window.add_argument("--trial-steps", type=int, choices=range(30, 51), metavar="30..50",
                        help="judge the trial run with this exact step count")
    args = parser.parse_args()
    expected_steps = args.trial_steps or args.steps
    run_root = args.root
    if run_root is None:
        run_root = Path(os.environ.get("HYPER_PARALLEL_PRECISION_DIR", "/data/runs/precision_500"))
        if expected_steps != 500:
            run_root /= "trial"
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
        problems = _missing(rows, expected_steps)
        if problems:
            blocked.extend(f"{role}: {problem}" for problem in problems[:5])
            continue
        runs[role] = rows

    verdicts: dict[str, dict[str, Any]] = {}
    plotted: list[dict[str, Any]] = []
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
        if not zero_error:
            plotted.append({"label": label, "rows": rows})

    if args.allow_partial and len(runs) < len(_ROLES):
        missing = [role for role in _ROLES if role not in runs]
        done = ", ".join(sorted(verdicts)) or "none"
        print(f"PARTIAL: compared {done}; missing runs {', '.join(missing)}; "
              "summary and curves are deferred to the final stage")
        return 0

    notes: list[str] = []
    plot_path = comparison_dir / "precision_curves.png"
    drawn = False
    if len(plotted) != 2:
        blocked.append("both judged comparisons need R1, R2 and C1; curves were not drawn")
    else:
        reason = _plot(plotted, plot_path)
        if reason:
            notes.append(reason)
        else:
            drawn = True
    summary = _summary(verdicts, blocked, plot_path if drawn else None, runs, notes)
    (run_root / "summary.md").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0 if summary.splitlines()[0] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
