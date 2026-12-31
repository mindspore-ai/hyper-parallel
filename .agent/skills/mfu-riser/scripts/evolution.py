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
"""Optional branch search, confirmation policy and shared device-time ledger."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import time
from typing import Iterator

from riser_contract import hash_file, positive, read_json, require


def validate_policy(config: dict) -> None:
    """Validate the opt-in policy before creating a run or launching processes."""
    policy = config["evolution"]
    fields = {"archive_size", "confirmations", "max_device_seconds", "trial_device_seconds"}
    require(isinstance(policy, dict) and set(policy) == fields, f"Expected evolution fields: {sorted(fields)}")
    for key in ("archive_size", "confirmations"):
        require(type(policy[key]) is int and policy[key] >= 1, f"Invalid evolution.{key}")
    cap = positive(policy["trial_device_seconds"], "trial_device_seconds")
    require(cap <= positive(policy["max_device_seconds"], "max_device_seconds"), "Trial exceeds campaign budget")
    require(config["max_trials"] >= policy["confirmations"], "Reserve enough trials for confirmation")


def initialize_budget(root: Path, config: dict, parent: dict | None) -> str:
    """Share the original ledger across linked series, including sibling branches."""
    if parent is not None:
        path = Path(parent["budget_path"])
        require(path.is_file(), "Missing parent budget")
    else:
        path = root.resolve() / "device_budget.json"
        with path.open("x") as handle:
            json.dump({"limit": config["evolution"]["max_device_seconds"], "trials": {}}, handle)
    return str(path)


@contextmanager
def _ledger(state: dict, policy: dict, write: bool = False) -> Iterator[dict]:
    path = Path(state["budget_path"])
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        ledger = read_json(path)
        require(ledger["limit"] == policy["max_device_seconds"], "Campaign budget changed")
        yield ledger
        if write:
            temporary = path.with_suffix(".tmp")
            with temporary.open("w") as handle:
                json.dump(ledger, handle, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(path)


def _available(ledger: dict) -> float:
    return ledger["limit"] - sum(item["charge"] for item in ledger["trials"].values())


def budget_status(state: dict, policy: dict) -> dict:
    """Return charged time and reservations separately, across all linked series."""
    with _ledger(state, policy) as ledger:
        reserved = sum(v["charge"] for v in ledger["trials"].values() if v["pending"])
        available = _available(ledger)
        return {"remaining": available, "reserved": reserved, "spent": ledger["limit"] - available - reserved}


def reserve(state: dict, context: dict) -> float:
    """Reserve before launch and return the monotonic cutoff for the trial stages."""
    policy = context["config"]["evolution"]
    cap = policy["trial_device_seconds"]
    token = context["trial_token"]
    with _ledger(state, policy, write=True) as ledger:
        require(token not in ledger["trials"], "Duplicate trial reservation")
        require(_available(ledger) >= cap, "Insufficient unreserved device seconds")
        ledger["trials"][token] = {"pending": True, "charge": cap, "started": time.time()}
    return time.monotonic() + cap / context["config"]["workload"]["world_size"]


def settle(state: dict, context: dict, result: dict, *, recovered: bool = False) -> None:
    """Bill failures and cleanup too. Recovery settles an interrupted reservation once."""
    config = context["config"]
    with _ledger(state, config["evolution"], write=True) as ledger:
        entry = ledger["trials"].get(context["trial_token"])
        if entry is None:
            result["charged_device_seconds"] = 0.0  # Admission failed before any launch.
            return
        if entry["pending"]:
            elapsed = max(time.time() - entry["started"], sum(result["stage_seconds"].values()))
            measured = (result.get("metrics") or {}).get("allocated_device_seconds", 0)
            charge = max(elapsed * config["workload"]["world_size"], measured)
            if recovered:
                charge = max(charge, entry["charge"])
            entry.update(pending=False, charge=charge)
        result["charged_device_seconds"] = entry["charge"]


def _frontier(rows: list[dict]) -> list[dict]:
    measured = sorted((row for row in rows if row.get("peak_bytes") is not None),
                      key=lambda row: (row["peak_bytes"], -row["mfu"]))
    front = []
    for row in measured:
        if not front or row["mfu"] > front[-1]["mfu"]:
            front.append(row)
    return front


def _summary(result: dict) -> dict:
    metrics = result["metrics"]
    return {"id": result["id"], "source_digest": result["source_digest"], "mfu": metrics["mfu_percent"],
            "peak_bytes": metrics.get("peak_bytes"), "scope": result["plan"].get("operator_scope", "baseline")}


def update_archive(state: dict, result: dict, capacity: int) -> None:
    """Preserve verified trade-offs and diverse exploration parents independently of best."""
    if result["decision"] not in ("baseline", "keep", "discard"):
        return
    item = _summary(result)
    previous = state.get("archive", [])
    if "leader" in state:
        previous = previous + [state["leader"]]
        if state["best"] != item["id"] and item["source_digest"] == state["leader"]["source_digest"]:
            return
    pool = [row for row in previous if row["source_digest"] != item["source_digest"]]
    if state["best"] == item["id"]:
        state["leader"] = item
    pool.append(item)
    pool.sort(key=lambda row: -row["mfu"])
    selected = []
    seen = set()
    front = _frontier(pool)
    for row in front + pool:
        if row["id"] == state["best"] or row in selected or row["id"] in state.get("rejected_targets", []):
            continue
        if row["scope"] not in seen or row in front:
            selected.append(row)
            seen.add(row["scope"])
    state["archive"] = selected[:capacity]


def check_branch(root: Path, state: dict, plan: dict) -> None:
    """An exploration parent supplies code only. Numerical and performance gates still use best."""
    if "explore_from" not in plan:
        return
    parent = plan["explore_from"]
    require(plan["kind"] == "candidate" and parent in {r["id"] for r in state.get("archive", [])},
            "Unknown or expired exploration parent")
    path = root / "trials" / parent / "result.json"
    require(hash_file(path) == state["result_hashes"][parent], "Archived result changed")
    record = read_json(path)
    require(record["decision"] in ("keep", "discard", "baseline") and record["metrics"],
            "Invalid branch evidence")
    require(plan.get("explore_digest") == record["source_digest"], "Exploration source mismatch")


def _verified_record(root: Path, state: dict, trial: str) -> dict:
    path = root / "trials" / trial / "result.json"
    require(hash_file(path) == state["result_hashes"][trial], "Trial changed after validation")
    return read_json(path)


def record_confirmation(root: Path, state: dict, result: dict, policy: dict) -> None:
    """Require a fixed sequence of successful independent repeats, with early failure."""
    if result["plan"]["kind"] != "confirm":
        result["target_met"] = False
        return
    parent = result["plan"]["parent"]
    counts = state.setdefault("confirmation_counts", {})
    counts[parent] = counts.get(parent, 0) + 1
    if result["decision"] != "confirmed" or not result["target_met"]:
        rejected = _verified_record(root, state, parent)
        state.setdefault("rejected_targets", []).append(parent)
        state.setdefault("rejected_sources", []).append(rejected["source_digest"])
        result["target_met"] = False
        # A transient positive outlier must not raise the bar for all later trials.
        previous = rejected["plan"].get("parent")
        if previous is not None:
            state["leader"] = _summary(_verified_record(root, state, previous))
            state["best"] = previous
            state["archive"] = [row for row in state["archive"] if row["id"] != previous]
            result["restored_reference"] = previous
    else:
        result["target_met"] = counts[parent] == policy["confirmations"]
    result["confirmation_index"] = counts[parent]
    result["confirmation_required"] = policy["confirmations"]


def verified_trials(root: Path, state: dict) -> Iterator[dict]:
    """Read only completed, digest-checked trials for replay or learning."""
    for trial in state["attempts"]:
        yield _verified_record(root, state, trial)


def feedback(root: Path, state: dict) -> dict:
    """Summarize observed associations for each lesson revision, including failed attempts."""
    usage = {}
    for result in verified_trials(root, state):
        if result["plan"]["kind"] != "candidate":
            continue
        for lesson in result.get("lesson_versions", []):
            row = usage.setdefault(lesson, {"attempts": 0, "kept": 0, "crashed": 0, "device_seconds": 0.0})
            row["attempts"] += 1
            row["kept"] += int(result["decision"] == "keep")
            row["crashed"] += int(result["decision"] == "crash")
            row["device_seconds"] += result["charged_device_seconds"]
    return usage


def lesson_versions(path: Path, ids: list[str]) -> list[str]:
    """Pin advisory lesson revisions before an experiment begins."""
    require(isinstance(ids, list) and all(isinstance(key, str) for key in ids), "Invalid lesson_ids")
    require(len(ids) == len(set(ids)), "Duplicate lesson IDs")
    registry = read_json(path)["lessons"]
    require(set(ids) <= registry.keys(), "Unknown lesson ID")
    return [f"{key}@{registry[key]['revision']}" for key in ids]


def screen_rejection(directory: Path, context: dict, best: dict | None) -> str | None:
    """Allow a negative-only screening receipt. Acceptance and promotion still need all gates."""
    plan, config = context["plan"], context["config"]
    if (plan["kind"] != "candidate" or not best or "evolution" not in config or
            config.get("performance_policy", {}).get("validation_level") != "screening"):
        return None
    path = directory / "screen.json"
    if not path.exists():
        return None
    receipt = read_json(path)
    require(isinstance(receipt, dict) and receipt.get("trial_token") == context["trial_token"] and
            receipt.get("source_digest") == context["source_digest"], "Screen binding mismatch")
    if receipt.get("engaged") is False:
        return "requested path inactive"
    if "upper_mfu_percent" in receipt and plan.get("allow_early_stop") is True:
        bound = positive(receipt["upper_mfu_percent"], "upper_mfu_percent")
        if bound <= best["metrics"]["mfu_percent"] * (1 + config["noise_fraction"]):
            return "screen upper bound inside noise or worse"
    return None
