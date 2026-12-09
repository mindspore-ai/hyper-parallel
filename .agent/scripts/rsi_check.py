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
"""List the RSI receipts an experiment run is missing.

A run used the assets only if their receipts exist (`.agent/rules/perf-rsi.md`, section 0).
The agent runs this before reporting a round; an evaluator runs the same file to score
treatment fidelity. It reads files only and never changes the run.

Exit status: 0 when nothing is missing, 3 when receipts are missing, 1 on unreadable input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

PHASES = ("precheck", "benchmark", "profile", "validate", "cleanup")
TRIAL_FILES = ("context.json", "result.json", "measurement.json")
ALWAYS_FILES = ("context.json", "result.json")
ALWAYS_PHASES = ("precheck", "cleanup")
NUMERIC = re.compile(r"\bnan\b|non-?finite|\binf\b|overflow|numerical precheck failed", re.IGNORECASE)
# MoE routing or token dispatch, not kernel launch ("device dispatch").
ROUTING = re.compile(r"\brout(?:er|ers|ing|e|ed)\b|\bgating\b|(?:token|expert|moe)[ _-]?dispatch|all-?to-?all|"
                     r"token[ _-]?drop|capacity[ _-]?factor|expert[ _-]?bias|load[ _-]?balanc", re.IGNORECASE)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric_failure(result: dict) -> bool:
    """Return whether a trial failed for a numerical reason that needs localization.

    Args:
        result: Completed trial record.
    """
    if result.get("decision") != "crash":
        return False
    if (result.get("numerical_precheck") or {}).get("status") == "failed":
        return True
    return bool(NUMERIC.search(" ".join(str(result.get(key, "")) for key in ("reason", "stage_reason"))))


def _profiled(directory: Path, result: dict) -> bool:
    measurement = directory / "measurement.json"
    if measurement.is_file():
        relative = _read(measurement).get("profile_state")
        if relative and (directory / relative).is_file():
            return True
    return (result.get("followups") or {}).get("profile_keep", {}).get("status") == "captured"


def _routing_change(plan: dict) -> bool:
    text = " ".join(str(plan.get(key, "")) for key in ("actions", "mechanism", "observation"))
    return plan.get("kind") == "candidate" and bool(ROUTING.search(text))


def check_trial(directory: Path, expected_sha256: str | None) -> list[str]:
    """Return the receipts one mfu-riser trial lacks.

    Args:
        directory: Trial directory.
        expected_sha256: Result digest recorded by the controller, if any.
    """
    if not (directory / "result.json").is_file():
        return ["result.json"] + [name for name in ("context.json",) if not (directory / name).is_file()]
    crashed = _read(directory / "result.json").get("decision") == "crash"
    # A crash may stop before measuring; only the stages that always run must leave logs.
    files = ALWAYS_FILES if crashed else TRIAL_FILES
    phases = ALWAYS_PHASES if crashed else PHASES
    missing = [name for name in files if not (directory / name).is_file()]
    missing += [f"{phase}.log" for phase in phases if not (directory / f"{phase}.log").is_file()]
    if expected_sha256 is not None and _sha256(directory / "result.json") != expected_sha256:
        missing.append("result.json matching the controller digest")
    result = _read(directory / "result.json")
    followups = result.get("followups") or {}
    decision = result.get("decision")
    if numeric_failure(result):
        diagnosis = followups.get("diagnose_numeric") or {}
        if diagnosis.get("status") != "localized":
            missing.append("precision diagnosis naming the first divergent module "
                           f"(followups.diagnose_numeric: {diagnosis.get('status', 'absent')})")
    if decision == "keep" and not _profiled(directory, result):
        missing.append("profile of the kept result (measurement profile_state or followups.profile_keep)")
    if decision in ("crash", "discard") and "registry_lookup" not in followups:
        missing.append("registry lookup for the failure (followups.registry_lookup)")
    plan = result.get("plan") or {}
    if plan.get("kind") == "candidate" and not plan.get("knowledge"):
        missing.append("knowledge sources in the plan")
    if _routing_change(plan) and not any("routing" in str(path) for path in plan.get("evidence", [])):
        missing.append("routing-validator receipt in the plan evidence for a routing or dispatch change")
    return missing


def _learning(run: Path, experiments: int, final: bool) -> list[str]:
    path = run / "rsi/report.json"
    if not path.is_file():
        return ["rsi/report.json (run the learn step)"]
    report = _read(path)
    covered = max(report.get("queued_experiments") or 0, report.get("reviewed_experiments") or 0)
    missing = []
    if covered < experiments:
        missing.append(f"learn step after the latest experiment ({covered} of {experiments} covered)")
    if final:
        if not report.get("complete"):
            missing.append(f"completed consolidation at finalize (state {report.get('state')})")
        missing += [name for name in ("REPORT.md", "RSI_REPORT.html") if not (run / name).is_file()]
    return missing


def check_riser(run: Path, final: bool) -> dict:
    """Check an mfu-riser run directory.

    Args:
        run: Run directory holding controller.json.
        final: Also require the finalize outputs.
    """
    missing = [name for name in ("config.json", "history.jsonl") if not (run / name).is_file()]
    state = _read(run / "controller.json")
    if state.get("pending"):
        missing.append(f"recovery of interrupted trial {state['pending']}")
    attempts = state.get("attempts", [])
    if (run / "history.jsonl").is_file():
        logged = [json.loads(line)["id"] for line in (run / "history.jsonl").read_text().splitlines() if line]
        if logged != attempts:
            missing.append("history.jsonl entry for every attempt")
    trials = {trial: check_trial(run / "trials" / trial, state.get("result_hashes", {}).get(trial))
              for trial in attempts}
    missing += _learning(run, len(attempts), final)
    return {"kind": "mfu-riser", "run_missing": missing, "trials": {k: v for k, v in trials.items() if v},
            "trials_checked": len(trials)}


def check_autoresearch(run: Path, final: bool) -> dict:
    """Check an autoresearch run directory.

    Args:
        run: Run directory holding run.json and results.tsv.
        final: Also require the consolidation report.
    """
    missing = [name for name in ("run.json", "results.tsv") if not (run / name).is_file()]
    config = _read(run / "run.json") if (run / "run.json").is_file() else {}
    if not config.get("gate_cmd"):
        missing.append("gate_cmd (numerical comparison)")
    if not config.get("bench_must_match"):
        missing.append("bench_must_match (activation marker)")
    rows = []
    if (run / "candidates.jsonl").is_file():
        rows = [json.loads(line) for line in (run / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
                if line]
    trials = {}
    for index, row in enumerate(rows):
        lacking = [] if row.get("changes") else ["--changes scope"]
        if row.get("status") == "crash" and not row.get("revisit_on"):
            lacking.append("--revisit-on scope for a blocked candidate")
        if lacking:
            trials[f"candidate-{index}:{str(row.get('commit', ''))[:12]}"] = lacking
    experiments = 0
    if (run / "results.tsv").is_file():
        experiments = sum(1 for line in (run / "results.tsv").read_text(encoding="utf-8").splitlines()[1:] if line)
    missing += _learning(run, experiments, final)
    return {"kind": "autoresearch", "run_missing": missing, "trials": trials, "trials_checked": len(rows)}


def check(run: Path, final: bool = False) -> dict:
    """Dispatch by run layout and summarize the missing receipts.

    Args:
        run: Experiment run directory.
        final: Require phase-end outputs as well.
    """
    if (run / "controller.json").is_file():
        report = check_riser(run, final)
    elif (run / "run.json").is_file() or (run / "results.tsv").is_file():
        report = check_autoresearch(run, final)
    else:
        return {"schema": "hp-rsi-check/v1", "run": str(run), "kind": None, "complete": False,
                "run_missing": ["controller.json (mfu-riser) or run.json (autoresearch): no RSI run here"],
                "trials": {}, "trials_checked": 0}
    report["complete"] = not report["run_missing"] and not report["trials"]
    return {"schema": "hp-rsi-check/v1", "run": str(run), **report}


def main(argv: list[str] | None = None) -> int:
    """Print the receipt check for one or more run directories."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--final", action="store_true", help="also require finalize outputs")
    args = parser.parse_args(argv)
    try:
        reports = [check(path.resolve(), args.final) for path in args.run_dirs]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(reports[0] if len(reports) == 1 else reports, ensure_ascii=False, indent=2))
    return 0 if all(report["complete"] for report in reports) else 3


if __name__ == "__main__":
    sys.exit(main())
