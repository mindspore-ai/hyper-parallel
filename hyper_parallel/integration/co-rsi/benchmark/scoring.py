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

"""Validate measurements and compute the public MFU feedback."""

import json
import math
import re

from corsi.contracts.benchmark import Task
from corsi.substrate.configuration import integer, number, text

from util import checked_type, json_object, require

from .evidence import TrialEvidence
from .settings import TOLERANCES

_SHA256 = re.compile(r"[0-9a-f]{64}")
_DIMENSIONS = ("gbs", "mbs", "seq")


def score_evidence(task: Task, settings: dict, receipt: dict, evidence: TrialEvidence) -> tuple[float, dict, str | None]:
    """根据执行配置汇总资源，再生成采样结果或计时评分。"""
    execution = task.public_input["execution"]
    profile = execution["profile"]
    data = evidence.record
    steps = _measurement_steps(execution, data)
    feedback, slowest_steps = _summarize_ranks(task, data, settings, steps)
    measurements = feedback["measurements"]
    measurements.update(
        execution_name=execution["name"], elapsed_seconds=receipt["elapsed_seconds"],
        adapter_sha256=receipt["adapter_sha256"],
    )
    if profile:
        measurements["profiled_step_count"] = len(steps)
        feedback["profiles"] = [_profile_record(data, evidence.files, evidence.directory)]
        return 0.0, feedback, None

    precision = json_object(evidence.documents["precision.json"], "precision.json")
    timing, rejection = _score_timing(task, settings, data, precision, slowest_steps)
    measurements.update(timing)
    return timing["observed_mfu_percent"], feedback, rejection


def _summarize_ranks(task, data, settings, steps):
    """逐 rank 检查执行证据，汇总资源峰值和每步最慢耗时。"""
    workload_request = task.public_input["task"]
    profile = task.public_input["execution"]["profile"]
    workload = checked_type(data.get("workload"), dict, "workload evidence")
    for name in _DIMENSIONS:
        require(type(workload.get(name)) is int and workload[name] == workload_request[name],
                f"Workload differs from task: {name}")
    world_size = settings["world_size"]
    require(type(data.get("world_size")) is int and data["world_size"] == world_size,
            "Measured world size differs from the request")
    ranks = data.get("ranks")
    require(data.get("engaged") is True and isinstance(ranks, list) and len(ranks) == world_size,
            "Missing rank participation records")
    allocator = settings["allocator_conf"]
    device, host = {}, {}
    step_keys = [str(step) for step in steps]
    required_steps = set(step_keys)
    slowest_steps = {} if profile else dict.fromkeys(step_keys, 0.0)
    for rank in ranks:
        index = integer(checked_type(rank, dict, "rank evidence").get("rank"), "rank", 0)
        key = str(index)
        require(index < world_size and key not in device and rank.get("completed") is True,
                f"Invalid, duplicate or incomplete rank: {index}")
        hashes = rank.get("microbatch_hashes")
        require(
            isinstance(hashes, dict) and hashes and required_steps <= hashes.keys(),
            f"Missing step input hashes for rank {index}",
        )
        for step, values in hashes.items():
            require(isinstance(values, list) and values and
                    all(isinstance(value, str) and _SHA256.fullmatch(value) for value in values),
                    f"Invalid input hashes for rank {index}, step {step}")
        memory = rank.get("memory")
        require(isinstance(memory, dict) and memory.get("allocator_conf") == allocator,
                f"Missing memory evidence or wrong allocator for rank {index}")
        allocated = integer(memory.get("peak_allocated_bytes"), f"rank {index} peak allocated", 1)
        reserved = integer(memory.get("peak_reserved_bytes"), f"rank {index} peak reserved", allocated)
        device[key] = dict(peak_allocated_bytes=allocated, peak_reserved_bytes=reserved)
        if rank.get("peak_host_rss_bytes") is not None:
            host[key] = integer(rank["peak_host_rss_bytes"], f"rank {index} peak host RSS", 1)
        if not profile:
            timings = checked_type(rank.get("step_seconds"), dict, f"rank {index} step timings")
            for step in slowest_steps:
                seconds = number(timings.get(step), f"rank {index} step {step}")
                slowest_steps[step] = max(slowest_steps[step], seconds)
    measurements = {name: workload[name] for name in _DIMENSIONS}
    measurements.update(
        world_size=world_size,
        allocator_conf=allocator,
        peak_rank_host_rss_bytes=max(host.values()) if len(host) == world_size else None,
    )
    for kind in ("allocated", "reserved"):
        measurements[f"peak_device_{kind}_bytes"] = max(rank[f"peak_{kind}_bytes"] for rank in device.values())
    feedback = dict(measurements=measurements, device_memory_by_rank=device, host_rss_by_rank=host)
    return feedback, slowest_steps


def _measurement_steps(execution: dict, data: dict) -> list[int]:
    """Check the measured steps against the requested profile or timing window."""
    profile = execution["profile"]
    steps = checked_type(data.get("profiled_steps" if profile else "timed_steps"), list, "measurement steps")
    require(all(type(step) is int for step in steps), "Invalid measurement step index")
    if profile:
        require(len(steps) >= execution["profiled_steps"] and min(steps, default=0) > 0
                and len(set(steps)) == len(steps), "Missing profiled steps")
    else:
        require(steps == execution["timed_steps"] and data.get("profiler_during_timing") is False,
                "Invalid timing window")
    return steps


def _profile_record(data, files, directory):
    summary, profiles = data.get("profile_summary"), data.get("profile_artifacts")
    require(isinstance(summary, (str, dict)) and summary
            and len(json.dumps(summary, ensure_ascii=False).encode()) <= 64 * 1024, "Invalid profile summary")
    require(isinstance(profiles, list) and profiles
            and all(isinstance(name, str) and name in files for name in profiles), "Missing profile evidence")
    return dict(directory=str(directory), summary=summary, profile_artifacts=profiles)


def _score_timing(task, settings, data, precision, slowest_steps):
    times = checked_type(data.get("step_seconds"), list, "step timings")
    require(len(times) == len(slowest_steps), "Invalid timing window")
    times = [number(value, "step time") for value in times]
    # 全局步耗时取最慢 rank，MFU 分母使用参加训练的所有设备。
    for (step, slowest), seconds in zip(slowest_steps.items(), times):
        require(math.isclose(seconds, slowest, rel_tol=1e-9), f"Invalid slowest-rank timing: step {step}")
    work = checked_type(data.get("independent_work"), dict, "independent work evidence")
    require(work.get("convention") == "causal_useful_training" and work.get("derived_from_reported_mfu") is False,
            "Useful FLOPs must be independently derived")
    text(work.get("derivation"), "independent_work.derivation")
    tokens = number(work.get("global_model_tokens"), "independent_work.global_model_tokens")
    flops = number(work.get("global_model_flops"), "useful FLOPs")
    mean = sum(times) / len(times)
    peak = settings["hardware"]["peak_tflops_per_device"] * settings["world_size"] * 1e12
    score = number(100 * flops / (peak * mean), "MFU")
    rejection = _precision_failure(precision, task, settings["policy"])
    # 精度状态独立于最终 MFU 门槛，低于门槛时仍保留实际精度结果。
    timing = dict(
        step_seconds=mean, tokens_per_second=tokens / mean,
        min_step_seconds=min(times), max_step_seconds=max(times), timed_step_count=len(times),
        precision_status="FAIL" if rejection else "PASS", observed_mfu_percent=score,
    )
    target = task.public_input["task"]["target_mfu_percent"]
    if not rejection and task.split == "test" and target is not None and score < target:
        rejection = f"Final MFU {score} is below target {target}"
    return timing, rejection


def _precision_failure(report, task, policy):
    require(report.get("status") in ("PASS", "FAIL"), f"Incomplete precision report: {task.split}")
    expected_steps = task.public_input["execution"]["checked_steps"]
    require(report.get("checked_steps") == expected_steps, "Incomplete precision step coverage")
    tolerances = checked_type(report.get("tolerances"), dict, "precision tolerances")
    for name in TOLERANCES:
        require(tolerances.get(name) == policy[name], f"Precision tolerance differs: {name}")
    checks = checked_type(report.get("checks"), dict, "precision checks")
    for name in ("loss", "grad_norm", "initial_state", "learning_rate", "input_hashes"):
        require(type(checks.get(name)) is bool, f"Missing precision check result: {name}")
        if not checks[name]:
            return f"Precision check did not pass: {name}"
    return f"Precision failed: {task.split}" if report["status"] == "FAIL" else None
