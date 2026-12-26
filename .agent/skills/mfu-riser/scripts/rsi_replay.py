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
"""Replay a critical path, rank proposals, compare runs or restore an archived branch."""

from __future__ import annotations

import argparse
import json
import math
from statistics import median
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

from evolution import check_branch, feedback, verified_trials
from mfu_riser import best_result, load_run, stop_reason
from riser_contract import digest_json, hash_file, positive, read_json, require


def makespan(events: list[dict], speedups: dict) -> float:
    """Replay a topologically ordered trace with explicit stream and dependency edges.

    Args:
        events: Each event has id, seconds and a list of predecessor IDs.
        speedups: Duration divisors keyed by event ID. Unchanged events default to one.

    Returns:
        Modeled span in seconds under fixed dependencies and independent resources.
    """
    finish = {}
    require(isinstance(events, list) and events and isinstance(speedups, dict), "Invalid replay inputs")
    for event in events:
        key = event["id"]
        require(isinstance(key, str) and key and key not in finish, "Invalid or repeated event ID")
        deps = event["after"]
        require(isinstance(deps, list) and all(parent in finish for parent in deps),
                "Supply predecessor events first, including stream serialization")
        start = max((finish[parent] for parent in deps), default=0)
        finish[key] = start + positive(event["seconds"], "seconds") / positive(speedups.get(key, 1), "speedup")
        require(math.isfinite(finish[key]), "Invalid replay duration")
    require(speedups.keys() <= finish.keys(), "Unknown replay event")
    return positive(max(finish.values()), "makespan")


def rank_proposals(batch: dict, reference: dict, config: dict) -> list[dict]:
    """Rank advisory alternatives from one trace. No replay can become a training receipt."""
    require(batch["parent"] == reference["id"] and batch["source_digest"] == reference["source_digest"],
            "Stale replay input")
    events = batch["events"]
    span = makespan(events, {})
    metrics = reference["metrics"]
    seconds = metrics["mean_step_seconds"]
    target = config["target_mfu_percent"]
    deficit = max(0, seconds * (1 - metrics["mfu_percent"] / target))
    rows = []
    names = set()
    for proposal in batch["proposals"]:
        name = proposal["name"]
        require(isinstance(name, str) and name and name not in names, "Duplicate or empty proposal")
        names.add(name)
        cost = positive(proposal["device_seconds"], "estimated device seconds")
        saving = seconds * (1 - makespan(events, proposal["speedups"]) / span)
        credit = min(saving, deficit) if deficit else saving
        rows.append({"name": name, "projected_seconds_saved": saving, "device_seconds": cost,
                     "score": credit / cost, "parent": reference["id"]})
    return sorted(rows, key=lambda row: (-row["score"], row["name"]))


def compare(roots: list[Path]) -> list[dict]:
    """Compare fixed-workload runs, explicitly retaining unsuccessful attempts and costs."""
    require(len(roots) >= 2 and len({p.resolve() for p in roots}) == len(roots), "Supply distinct comparison runs")
    identity = None
    rows = []
    for root in roots:
        config, state = load_run(root)
        require("evolution" in config and not state.get("parent_series") and not state["pending"],
                "Compare independent, non-pending evolution runs only")
        require(config.get("performance_policy", {}).get("validation_level", "acceptance") == "acceptance",
                "Screening is not a benchmark")
        trials = list(verified_trials(root, state))
        require(state["baseline"] is not None, "Missing valid baseline")
        baseline = next(r for r in trials if r["id"] == state["baseline"])
        key = {field: config.get(field) for field in ("workload", "target_mfu_percent", "noise_fraction",
                                                      "max_seconds", "max_trials", "performance_policy",
                                                      "min_measurement_steps", "command_timeout_seconds")}
        key.update(source=baseline["source_digest"], validators=state["validators"],
                   budget={k: v for k, v in config["evolution"].items() if k != "archive_size"})
        if identity is None:
            identity = key
        require(identity == key, "Mismatched workload, source, validators, target, noise or budget")
        best = best_result(root, state)
        cost = math.fsum(item["charged_device_seconds"] for item in trials)
        passed = state["target_confirmed"]
        reason = stop_reason(config, state)
        rows.append({"run": str(root), "target_confirmed": passed, "attempts": len(trials),
                     "status": reason or "in_progress",
                     "keep_count": sum(item["decision"] == "keep" for item in trials),
                     "deferred": sum(item["decision"] == "defer" for item in trials),
                     "device_seconds": cost, "device_seconds_to_target": cost if passed else None,
                     "best_mfu_percent": best["metrics"]["mfu_percent"],
                     "failed_trials": sum(item["decision"] == "crash" for item in trials),
                     "lesson_usage": feedback(root, state)})
    return rows


def review_methods(pairs: list[dict]) -> dict:
    """Compare two planner policies on distinct matched tasks, without changing any acceptance rule.

    Args:
        pairs: List of task IDs and absolute reference/challenger run paths.
    Returns:
        Coverage, paired charge ratios, and a recommendation for the next independent evaluation.
    """
    require(isinstance(pairs, list) and pairs, "Provide at least one pair")
    tasks, runs = set(), set()
    ratios, details = [], []
    wins = losses = 0
    for pair in pairs:
        name = pair["task"]
        require(isinstance(name, str) and name.strip() and name not in tasks, "Choose distinct task IDs")
        tasks.add(name)
        roots = [Path(pair[key]) for key in ("reference", "challenger")]
        require(all(p.is_absolute() and p.resolve() not in runs for p in roots), "Use distinct absolute run paths")
        runs.update(p.resolve() for p in roots)
        reference, challenger = compare(roots)
        require(all(row["status"] in ("target_confirmed", "device_budget_exhausted", "time_budget_exhausted",
                                      "trial_budget_exhausted") for row in (reference, challenger)),
                "Finish both experiments before reviewing methods")
        passed = (reference["target_confirmed"], challenger["target_confirmed"])
        wins += int(passed == (False, True))
        losses += int(passed == (True, False))
        ratio = None
        if all(passed):
            ratio = challenger["device_seconds"] / positive(reference["device_seconds"], "reference charge")
            ratios.append(ratio)
        details.append({"task": name, "reference": reference, "challenger": challenger, "cost_ratio": ratio})
    # Only suggest another independent test. Do not mutate the running policy or its gates.
    verdict = "insufficient_evidence"
    if losses:
        verdict = "investigate_regressions"
    elif len(ratios) >= 3:
        verdict = "test_on_holdout" if median(ratios) < 1 else "retain_reference"
    return {"recommendation": verdict, "challenger_only_pass": wins, "reference_only_pass": losses,
            "both_pass": len(ratios), "neither_pass": len(tasks) - wins - losses - len(ratios),
            "median_paired_cost_ratio": median(ratios) if ratios else None, "tasks": details}


def restore_branch(root: Path, trial: str, destination: Path) -> dict:
    """Copy a validated archive snapshot to a new directory without modifying the live workspace.

    Args:
        root: Original run directory.
        trial: Branch ID returned in the archive.
        destination: New directory in an existing parent.
    """
    _, state = load_run(root)
    entry = next((row for row in state["archive"] if row["id"] == trial), None)
    require(entry is not None, "Unknown or expired exploration parent")
    link = {"explore_from": trial, "explore_digest": entry["source_digest"]}
    check_branch(root, state, {"kind": "candidate", **link})
    directory = root / "trials" / trial
    manifest = read_json(directory / "context.json")["source_manifest"]
    require(digest_json(manifest) == entry["source_digest"], "Archived manifest changed")
    require(not destination.exists() and not destination.is_symlink(), "Destination already exists")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "snapshot"
        staged.mkdir()
        with tarfile.open(directory / "source.tar.gz", "r:gz") as archive:
            seen = set()
            for member in archive:
                path = Path(member.name)
                require(member.isfile() and not path.is_absolute() and ".." not in path.parts
                        and member.name in manifest and member.name not in seen, "Unexpected archive entry")
                target = staged / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                require(hash_file(target) == manifest[member.name], "Archived source changed")
                if member.mode & 0o111:
                    target.chmod(0o700)
                seen.add(member.name)
            require(seen == set(manifest), "Incomplete archive")
        require(not destination.exists() and not destination.is_symlink(), "Destination already exists")
        staged.rename(destination)
    return {**link, "workspace": str(destination.resolve()), "parent": state["best"]}


def main() -> int:
    """Inspect local evidence or stage a new workspace without executing training commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    rank = commands.add_parser("rank")
    rank.add_argument("root", type=Path)
    rank.add_argument("batch", type=Path)
    commands.add_parser("compare").add_argument("runs", type=Path, nargs="+")
    commands.add_parser("review").add_argument("pairs", type=Path)
    restore = commands.add_parser("restore")
    restore.add_argument("root", type=Path)
    restore.add_argument("trial")
    restore.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "rank":
            config, state = load_run(args.root)
            reference = best_result(args.root, state)
            require(reference is not None, "Measure a baseline first")
            output = {"advisory_only": True, "ranking": rank_proposals(read_json(args.batch), reference, config)}
        elif args.command == "review":
            output = review_methods(read_json(args.pairs))
        elif args.command == "restore":
            output = restore_branch(args.root, args.trial, args.destination)
        else:
            output = {"runs": compare(args.runs)}
        print(json.dumps(output, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
