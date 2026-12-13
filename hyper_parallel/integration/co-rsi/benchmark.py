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

"""Prepare the Train, Val and Test tasks and grade their evidence."""

import hashlib
import json
import re
from pathlib import Path

from corsi.contracts.benchmark import (
    BenchmarkContext, BenchmarkPreparationContext, ExecutionResult, PreparedBenchmark, Task, TaskScore,
    metric, prepared_benchmark,
)
from corsi.substrate.configuration import fields, integer, number
from corsi.substrate.json_io import load_json_strict
from corsi.substrate.storage._archive_storage import read_regular

EVIDENCE_PATH = Path("runtime/hf_mfu/measurements")
EXECUTION_ID = re.compile(r"evaluation:[0-9a-f]{64}")


def require(condition: bool, message: str) -> None:
    """Reject invalid inputs or evidence."""
    if not condition:
        raise ValueError(message)


class PerformanceBenchmark:
    """Freeze the adapter and publish evidence-backed MFU metrics."""

    no_model = True

    @staticmethod
    def resolve_config(config: dict, *, base_dir: Path) -> dict:
        """Validate the benchmark configuration fields."""
        required = ("task_file", "adapter_file", "plan", "evidence_root", "run_dir", "timeout")
        return fields(config, {}, required)

    @staticmethod
    def prepare(config: dict, context: BenchmarkPreparationContext) -> PreparedBenchmark:
        """Register the splits and archive the benchmark inputs."""
        task_file = Path(config["task_file"])
        task = load_json_strict(read_regular(task_file.parent, task_file.name))
        adapter = Path(config["adapter_file"])
        adapter_bytes = read_regular(adapter.parent, adapter.name)
        inputs = dict(alignment=False, task=task, plan=config["plan"],
                      evidence_root=config["evidence_root"], run_dir=config["run_dir"])
        identity = hashlib.sha256(adapter_bytes + json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        tasks = [Task(split, identity, split, dict(inputs, split=split), seed=42)
                 for split in ("train", "val", "test")]
        public = [context.write_json("public/benchmark.json", config),
                  context.write_bytes("public/adapter.py", adapter_bytes)]
        metrics = {"mfu_percent": metric("Causal MFU", "Useful training FLOPs / dense peak",
                                         failure_score=0, unit="percent", format="number")}
        return prepared_benchmark(tasks=tasks, public_artifacts=public, private_artifacts=[],
                                  grader_id="hf-mfu-evidence-v5", runtime_id=identity,
                                  metrics=metrics, execution={}, grading={})

    @classmethod
    def create(cls, prepared: PreparedBenchmark, context: BenchmarkContext) -> "PerformanceBenchmark":
        """Create a stateless grader."""
        return cls()

    @staticmethod
    def grade(task: Task, result: ExecutionResult, *, timeout: float) -> TaskScore:
        """Check trial identity and register the score and artifact digests."""
        response = load_json_strict(result["payload"])
        require(isinstance(response, dict) and response.keys() == {"execution_id"},
                "Expected an adapter response containing only execution_id")
        execution_id = response["execution_id"]
        require(isinstance(execution_id, str) and EXECUTION_ID.fullmatch(execution_id),
                "Expected a Co-RSI evaluation execution_id")
        root = Path(task.public_input["evidence_root"])
        directory = root / execution_id
        raw = read_regular(directory, "evidence.json")
        evidence = load_json_strict(raw)
        require((evidence["split"], evidence.get("execution_id"), evidence["snapshot_id"])
                == (task.split, execution_id, result["snapshot_id"]), "Trial identity mismatch")
        files = {item["path"]: item["sha256"] for item in evidence["artifacts"]}
        files["evidence.json"] = hashlib.sha256(raw).hexdigest()
        prefix = directory.relative_to(task.public_input["run_dir"])
        artifacts = [dict(path=f"{prefix}/{name}", sha256=digest) for name, digest in files.items()]
        score, feedback = _score(task, directory, prefix, evidence, files)
        return dict(scores={"mfu_percent": score}, public_feedback=feedback, artifacts=artifacts)


def _profile_score(directory: Path, evidence: dict, files: dict) -> tuple[float, dict]:
    profiles, summary = evidence["profile_artifacts"], evidence["profile_summary"]
    require(profiles and summary and set(profiles) <= files.keys(), "Missing profile evidence")
    return 0.0, {"profiles": [dict(directory=str(directory), summary=summary, profile_artifacts=profiles)]}


def _score(task: Task, directory: Path, prefix: Path, evidence: dict, files: dict) -> tuple[float, dict]:
    if task.split == "train":
        return _profile_score(directory, evidence, files)
    report = f"precision/{task.split}.json"
    data = read_regular(directory, report)
    require(hashlib.sha256(data).hexdigest() == files[report], f"Report digest changed: {report}")
    status = load_json_strict(data)["status"]
    precision = dict(status=status, report=f"{prefix}/{report}")
    require(status == "PASS", f"Precision failed: {report}")

    plan = task.public_input["plan"]
    final_steps = integer(plan["policy"]["final_steps"], "final steps", 10)
    window = [2, 3] if task.split == "val" else list(range(1, final_steps + 1))
    times = evidence["step_seconds"]
    require(evidence["timed_steps"] == window and len(times) == len(window)
            and not evidence["profiler_during_timing"], "Invalid timing window")
    seconds = sum(number(value, "step time") for value in times) / len(window)
    devices = integer(evidence["world_size"], "world size", 1)
    peak = number(plan["hardware"]["peak_tflops_per_device"], "device peak") * devices * 1e12
    flops = number(evidence["independent_work"]["global_model_flops"], "useful FLOPs")
    mfu = number(100 * flops / (peak * seconds), "MFU")
    target = task.public_input["task"]["target_mfu_percent"]
    require(task.split != "test" or target is None or mfu >= target, f"Final MFU {mfu} is below target {target}")
    return mfu, dict(mfu_percent=mfu, step_seconds=seconds, precision=precision)
