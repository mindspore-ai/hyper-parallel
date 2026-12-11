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
"""Follow-up work the controller runs after a trial closes, before its result is frozen.

Three disciplines no longer depend on the agent remembering them:

- a numerical failure runs ``followup_commands.diagnose_numeric``, which must name the first
  divergent module in ``diagnosis/precision.json``;
- a kept result without a profile runs ``followup_commands.profile_keep``, which must write a
  ``collect_state.py`` state in ``followup-profile/state.json``;
- every trial records the registry lessons and skill pages matching its failure or proposal.

A follow-up never changes the trial's decision. Its status, receipt digest and wall time are
recorded under ``result["followups"]``; ``.agent/scripts/rsi_check.py`` reads them.
"""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import re
import time

NUMERIC = re.compile(r"\bnan\b|non-?finite|\binf\b|overflow|numerical precheck failed", re.IGNORECASE)
DIAGNOSIS = Path("diagnosis/precision.json")
DIAGNOSIS_REQUEST = Path("diagnosis/request.json")
PROFILE = Path("followup-profile/state.json")
STATE_SCHEMA = "mfu-riser-state/v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def numeric_failure(result: dict) -> bool:
    """Return whether a crash was numerical and needs a first-divergence diagnosis.

    Args:
        result: Trial record after its artifacts are closed.
    """
    if result.get("decision") != "crash":
        return False
    if (result.get("numerical_precheck") or {}).get("status") == "failed":
        return True
    return bool(NUMERIC.search(" ".join(str(result.get(key, "")) for key in ("reason", "stage_reason"))))


def needs_profile(directory: Path, result: dict) -> bool:
    """Return whether a kept result lacks the profile the next proposal must be planned from.

    Args:
        directory: Trial directory.
        result: Trial record after its artifacts are closed.
    """
    if result.get("decision") != "keep":
        return False
    path = directory / "measurement.json"
    relative = json.loads(path.read_text()).get("profile_state") if path.is_file() else None
    return not (relative and (directory / relative).is_file())


def _diagnosis_receipt(directory: Path, token: str) -> dict:
    path = directory / DIAGNOSIS
    if not path.is_file():
        return {"status": "no_receipt", "receipt": str(DIAGNOSIS)}
    value = json.loads(path.read_text())
    first = value.get("first_divergent") or {}
    if value.get("trial_token") != token or not isinstance(first.get("name"), str) or not first["name"]:
        return {"status": "invalid_receipt", "receipt": str(DIAGNOSIS),
                "reason": "needs this trial's token and first_divergent.name"}
    return {"status": "localized", "receipt": str(DIAGNOSIS), "sha256": _sha256(path),
            "first_divergent": first}


def _profile_receipt(directory: Path, token: str) -> dict:
    path = directory / PROFILE
    if not path.is_file():
        return {"status": "no_receipt", "receipt": str(PROFILE)}
    value = json.loads(path.read_text())
    binding = value.get("measurement_binding") or {}
    if value.get("schema") != STATE_SCHEMA or binding.get("trial_token") != token:
        return {"status": "invalid_receipt", "receipt": str(PROFILE),
                "reason": f"needs schema {STATE_SCHEMA} bound to this trial's token"}
    return {"status": "captured", "receipt": str(PROFILE), "sha256": _sha256(path), "valid": value.get("valid")}


def _query(result: dict) -> str:
    plan = result.get("plan") or {}
    parts = [result.get("reason", ""), result.get("stage_reason", "")]
    parts += [str(plan.get(key, "")) for key in ("observation", "mechanism", "actions")]
    return " ".join(part for part in parts if part)


def registry_lookup(result: dict, lookup: Callable[[str], dict] | None) -> dict:
    """Record the lessons and pages matching a trial's failure or proposal.

    Args:
        result: Trial record.
        lookup: Function returning ``rsi_learning.lookup`` output for a query, or None when the
            assets are not beside this controller.
    """
    query = _query(result).strip()
    if lookup is None:
        return {"status": "registry_unavailable", "query": query}
    if not query:
        return {"status": "empty_query", "query": query}
    try:
        found = lookup(query)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"status": "failed", "query": query, "reason": f"{type(exc).__name__}: {exc}"}
    return {"status": "matched" if found["matches"] else "no_match", "query": query,
            "registry_sha256": found["registry_sha256"],
            "lessons": [{key: row[key] for key in ("id", "score", "title", "owner", "files")}
                        for row in found["matches"]],
            "pages": [row["path"] for row in found["pages"]]}


def run_followups(directory: Path, context: dict, result: dict, run: Callable[[list[str], str, float], None],
                  seconds_left: float, lookup: Callable[[str], dict] | None) -> None:
    """Run the follow-ups this trial calls for and record them in ``result["followups"]``.

    Args:
        directory: Trial directory.
        context: Frozen trial context with the run configuration.
        result: Closed trial record; updated in place, decision unchanged.
        run: Executes argv as a named stage with a timeout, raising on failure.
        seconds_left: Remaining run budget in seconds.
        lookup: Registry lookup function, or None.
    """
    config = context["config"]
    commands = config.get("followup_commands") or {}
    timeout = min(config.get("followup_timeout_seconds", config["command_timeout_seconds"]), seconds_left)
    followups = {"registry_lookup": registry_lookup(result, lookup)}
    wanted = []
    if numeric_failure(result):
        wanted.append(("diagnose_numeric", _diagnosis_receipt))
        _write(directory / DIAGNOSIS_REQUEST, {
            "trial_token": context["trial_token"], "reason": result.get("reason"),
            "numerical_precheck": result.get("numerical_precheck"),
            "reference_trial": context.get("reference_trial"), "receipt": str(DIAGNOSIS),
            "contract": "Write first_divergent {name, step, rank, kind} with this trial_token."})
    if needs_profile(directory, result):
        wanted.append(("profile_keep", _profile_receipt))
    for name, receipt in wanted:
        if name not in commands:
            followups[name] = {"status": "not_configured", "command": f"followup_commands.{name}"}
            continue
        if timeout <= 0:
            followups[name] = {"status": "skipped", "reason": "Run time budget exhausted"}
            continue
        started = time.monotonic()
        try:
            run(commands[name], name, timeout)
            record = receipt(directory, context["trial_token"])
        except Exception as exc:  # pylint: disable=broad-except; a follow-up must not lose the trial
            record = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "log": f"{name}.log"}
        record["seconds"] = time.monotonic() - started
        followups[name] = record
    result["followups"] = followups
