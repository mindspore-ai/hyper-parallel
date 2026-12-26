# Copyright 2026 HyperInsight contributors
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
"""Public field provenance and bounded review queue; no paths or raw communicator IDs."""

import json
from training_log import SUMMARY_KEYS


def _record_rank_evidence(run, configuration, record):
    """Record rank evidence."""
    for rank, data in configuration.get("per_rank", {}).items():
        for label in ("stage", "层数", "重计算", "显存"):
            source = {
                "stage": "parallel_group",
                "层数": "trace_layer_ids",
                "重计算": "trace_recompute_fn",
                "显存": "run_log_peak_bytes",
            }[label]
            direct = any(
                item.get("rank") == int(rank) and item["type"] == source
                for item in configuration["sources"]
            )
            outside = label == "显存" or not direct or (label == "stage" and not run["roles"])
            record(
                f"rank.{rank}.{label}",
                data[label],
                [source if direct else "training_log"] if data[label] is not None else [],
                [f"overview.configuration.per_rank.{rank}.{label}"],
                outside,
            )


def _record_timeline_evidence(pages, out, record):
    """Record timeline evidence."""
    if "parallel" in pages:
        purposes = out / "parallel/communication_purposes.json"
        if purposes.exists():
            counts = json.loads(purposes.read_text(encoding="utf-8"))
            missing = counts.get("用途未确认", 0)
            record(
                "communication.unconfirmed",
                missing,
                ["direct_stack", "domain"],
                ["parallel/communication_purposes.json"],
                status="unknown" if missing else "confirmed",
            )
        candidates = out / "parallel/phase_candidates.json"
        if candidates.exists():
            count = len(json.loads(candidates.read_text(encoding="utf-8")))
            record(
                "phase.candidates",
                count,
                ["operator_sequence"],
                ["parallel/phase_candidates.json"],
                status="candidate" if count else "confirmed",
            )
        validation = json.loads((out / "parallel/validation.json").read_text(encoding="utf-8"))
        differences = [row["rank"] for row in validation.get("free_checks", []) if not row["passed"]]
        record(
            "free.differences",
            differences,
            ["trace", "csv"],
            ["parallel/validation.json#free_checks"],
            status="conflict" if differences else "confirmed",
        )


def _record_training_evidence(run, configuration, record, fields, external):
    """Record training evidence."""
    for key, value in external.items():
        sources = run.get("inputs", {}).get(key, {}).get("sources")
        if not sources:
            sources = [
                "training_log"
                if key
                in {"log_ranks", "log_steps", "capture_max_s", "reference_steps", "reference_median_max_s"}
                else "verified_model_source"
            ]
        record(key, value, sources, ["run_evidence.external." + key], True)
    for label, value in configuration.get("summary", {}).items():
        name = SUMMARY_KEYS.get(label, label)
        sources = {
            item["type"]
            for item in configuration.get("sources", [])
            if item.get("key") in (label, name, "distributed_args." + name)
        }
        outside = not bool(sources & {"profiler_metadata", "trace_micro_pairs"})
        if "derived" in sources and "trace_micro_pairs" not in sources:
            outside = any(
                fields[key]["requires_external_data"] for key in ("MBS", "DP", "GBS") if key in fields
            )
        record(label, value, sources, ["training_configuration.summary." + label], outside)


def publish(run, out, pages, write_json):
    """Write evidence and unresolved fields for later review."""
    fields = {}
    profile, external = run["profile"], run["external"]
    configuration = {}
    if "overview" in pages:
        configuration = json.loads((out / "overview/configuration.json").read_text(encoding="utf-8"))
    elif "parallel" in pages:
        configuration = json.loads((out / "parallel/report.json").read_text(encoding="utf-8"))[
            "training_configuration"
        ]
    conflicts = set(run.get("conflicts", [])) | set(
        configuration.get("configuration_conflicts", configuration.get("conflicts", []))
    )

    def record(key, value, sources, evidence, outside=False, status=None):
        if key in conflicts:
            value, status = None, "conflict"
        fields[key] = {
            "value": value,
            "status": status or ("unknown" if value is None else "confirmed"),
            "source_type": sorted(set(sources)),
            "evidence": evidence,
            "requires_external_data": outside,
            "requires_agent": False,
        }

    selection = run["framework"]
    record(
        "framework",
        selection["selected"],
        [selection["basis"]],
        selection["signals"],
        status={"manual": "selected", "fallback": "unknown"}.get(selection["basis"]),
    )
    for key, value in profile.items():
        record(key, value, ["profiling"], ["distributed_args / trace / communication"])
    _record_training_evidence(run, configuration, record, fields, external)
    for key, item in run.get("inputs", {}).items():
        if key not in fields or fields[key]["status"] == "unknown":
            record(key, item["value"], item["sources"], ["run_evidence.inputs." + key], True, "candidate")
        elif fields[key]["value"] != item["value"]:
            fields[key]["disagreement"] = item["value"]
            fields[key]["status"] = "conflict"
    for key in conflicts - set(fields):
        record(key, None, [], ["external disagreement"], True)
    for key in ("training_step", "profiler_step", "MBN", "MBS", "GBS", "packed_length"):
        if key not in fields:
            record(key, None, [], [], key in ("MBS", "GBS", "packed_length"))
    _record_rank_evidence(run, configuration, record)
    _record_timeline_evidence(pages, out, record)
    queue = [
        {"field": key, **value}
        for key, value in fields.items()
        if value["status"] in ("conflict", "unknown", "candidate")
    ]
    write_json(out / "evidence.json", {"schema_version": 1, "fields": fields})
    write_json(out / "review_queue.json", {"schema_version": 1, "items": queue})
    return fields
