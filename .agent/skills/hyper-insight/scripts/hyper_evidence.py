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
"""Cross-rank evidence for explicit meshes and annotated training runs."""

from importlib import import_module
from collections import Counter, defaultdict
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
import statistics

from framework_inputs import detect, source_values, xy_records


def _is_integer(value):
    """Exclude booleans from integer configuration values."""
    return isinstance(value, int) and not isinstance(value, bool)


def _read_common_dimensions(args, profile):
    """Read common dimensions."""
    for field in (
        "world_size",
        "pp_size",
        "tp_size",
        "cp_size",
        "dp_size",
        "ep_size",
        "dp_shard_size",
        "edp_shard_size",
        "sequence_parallel",
        "loss_parallel",
        "training_step",
    ):
        values = [item.get(field) for item in args.values()]
        if (
            values
            and type(values[0]) in (int, bool)
            and all(type(value) is type(values[0]) and value == values[0] for value in values)
        ):
            profile[field] = values[0]


def _collect_verified_axes(args, axes, orders, world, invalid, degrees, result):
    """Collect verified axes."""
    for rank, item in args.items():
        for axis, members in item["groups"].items():
            if axis not in {
                "pp",
                "dp",
                "tp",
                "cp",
                "ep",
                "dp_cp",
                "fsdp_shard",
                "edp_shard",
                "fsdp_replicate",
                "edp_replicate",
            }:
                continue
            degree = {"fsdp_shard": "dp_shard_size"}.get(axis, axis + "_size")
            if isinstance(members, list):
                degrees[axis].add(len(members))
            if (
                not isinstance(members, list)
                or rank not in members
                or any(not _is_integer(peer) or not 0 <= peer < world for peer in members)
                or len(set(members)) != len(members)
                or len(members) != item.get(degree, len(members))
                or any(args.get(peer, {}).get("groups", {}).get(axis) != members for peer in members)
            ):
                result["warnings"].append(f"Rank {rank} 的 {axis} 成员或顺序未获全组确认。")
                invalid.add(axis)
                continue
            key = tuple(sorted(members))
            axes[key].add(axis)
            orders[key, axis] = members
            if axis == "pp":
                result["stages"][str(rank)] = members.index(rank)


def _resolve_shared_domain(domains, labels, defaults, identity, participants, key, world):
    """Resolve shared domain."""
    domain = domains.get(labels)
    if "cp" in labels and set(labels) - {"cp"} and set(labels) <= {"cp", "fsdp_shard", "edp_shard"}:
        domain = "CP-Shard"
    if "dp" in labels and set(labels) - {"dp"} and set(labels) <= {"dp", "fsdp_replicate", "edp_replicate"}:
        domain = "DP-Replica"
    if defaults[identity] == participants and len(key) == world:
        domain = "GLOBAL"
    return domain


def _assign_observed_groups(
    observed, axes, invalid, domains, defaults, world, sizes, recorded, operations, orders, result, active
):
    """Assign observed groups."""
    for identity, participants in observed.items():
        key = tuple(sorted(participants))
        labels = tuple(sorted(axes.get(key, set())))
        if invalid.intersection(labels):
            continue
        domain = _resolve_shared_domain(domains, labels, defaults, identity, participants, key, world)
        if not domain or sizes[identity] != {str(len(key))}:
            continue
        if recorded[identity]:
            if len(recorded[identity]) != 1 or set(next(iter(recorded[identity]))) != participants:
                continue
        elif domain != "PP" or set(operations[identity]) not in (
            {"hcom_send", "hcom_receive"},
            {"hccl_send", "hccl_receive"},
        ):
            continue
        members = orders[key, "pp"] if domain == "PP" else list(key)
        result["roles"][identity] = {
            "domain": domain,
            "members": members,
            "axes": list(labels),
            "reason": "distributed_args.groups + 全组实采成员与 rank_size："
            + (", ".join(labels) or "default_group"),
            "events": sum(operations[identity].values()),
            "operations": dict(operations[identity]),
        }
        active.add(key)


def _collect_worker_results(lines, rank, times, profile):
    """Collect worker results."""
    for line in lines:
        if not line.startswith("RESULT "):
            continue
        record = json.loads(line[7:])
        step, seconds = record["step"], float(record["seconds"])
        if (
            str(record["rank"]) != rank
            or rank in times[step]
            or not _is_integer(step)
            or not math.isfinite(seconds)
            or seconds <= 0
            or (record["action"] == "RECORD_AND_SAVE") != (step == profile["training_step"])
        ):
            raise ValueError("训练日志与采集步或 Rank 不一致。")
        times[step][rank] = (seconds, record["action"])


def _read_worker_logs(root, profile, result, times, seen):
    """Read worker logs."""
    for path in root.glob("*/*/*/stdout.log"):
        if not path.resolve().is_relative_to(root.resolve()):
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        mesh_records = [line.split() for line in lines if line.startswith("mesh ready ")]
        if len(mesh_records) != 1 or len(mesh_records[0]) != 4:
            continue
        rank, stage = mesh_records[0][-2:]
        if (
            rank in seen
            or str(result["stages"].get(rank)) != stage
            or rank != path.parent.name
            or f"DONE {rank}" not in lines
        ):
            raise ValueError("训练日志重复、未完成或与采集 Stage 不符。")
        seen.add(rank)
        _collect_worker_results(lines, rank, times, profile)


def _update_profile(rows, result):
    """Update profile."""
    metadata = [row["metadata"].get("distributed_args") or {} for row in rows]
    for field in ("world_size", "training_step"):
        values = [item.get(field) for item in metadata]
        if values and all(_is_integer(value) and value == values[0] for value in values):
            result["profile"][field] = values[0]


def _count_micro_pairs(phases, step, raw, counts):
    """Count micro pairs."""
    subset = [phase for phase in phases if phase["step"] == step["step"]]
    first = 0 if any(phase.get("explicit_micro") == 0 for phase in subset) else 1
    expected = list(range(first, first + len(subset) // 2))
    serial = step["step"] in raw.get("noninterleaved_steps", []) and all(
        phase.get("explicit_micro") is None for phase in subset
    )
    if (
        serial
        and expected
        and all(sum(phase["kind"] == kind for phase in subset) == len(expected) for kind in ("f", "b"))
    ):
        counts.add(len(expected))
    elif (
        not expected
        or any(phase.get("explicit_micro") is None for phase in subset)
        or any(
            sorted(phase["explicit_micro"] for phase in subset if phase["kind"] == kind) != expected
            for kind in ("f", "b")
        )
    ):
        counts.add(None)
    else:
        counts.add(len(expected))


def _replay_counts(scopes, replays):
    """Replay counts."""
    replayed = Counter(
        int(layer["name"].split(".")[-1])
        for layer in scopes
        if any(
            replay["tid"] == layer["tid"]
            and replay["pid"] == layer["pid"]
            and (
                Decimal(replay["begin"])
                <= Decimal(layer["begin"])
                < Decimal(layer["end"])
                <= Decimal(replay["end"])
                or Decimal(layer["begin"])
                <= Decimal(replay["begin"])
                < Decimal(replay["end"])
                <= Decimal(layer["end"])
            )
            for replay in replays
        )
    )
    return replayed


def _collect_layers(marks, result, row, phases):
    """Collect layers."""
    scopes = [
        mark
        for mark in marks
        if re.search(r"(?:^|\.)layer\.\d+$", mark["name"]) and ".teacher." not in mark["name"]
    ]
    layers = {int(mark["name"].split(".")[-1]) for mark in scopes}
    if layers:
        result.setdefault("layers", {})[str(row["rank"])] = sorted(layers)
        replays = [
            mark
            for mark in marks
            if mark["name"].endswith(": recompute_fn") or re.search(r"\.R\.micro\.\d+$", mark["name"])
        ]
        replayed = _replay_counts(scopes, replays)
        backward_count = sum(phase["kind"] == "b" for phase in phases)
        if backward_count and replayed and all(value == backward_count for value in replayed.values()):
            result.setdefault("replayed_layers", {})[str(row["rank"])] = sorted(replayed)


def _describe_training(external, notes):
    """Describe training."""
    if external:
        source_fields = {
            "processes_per_node": "启动脚本每节点进程数",
            "schedule": "训练调度器",
            "model_variant": "模型版本",
            "checkpoint_use_reentrant": "模型 checkpoint.use_reentrant",
            "exchange_group": "模型交换组",
            "packed_length": "序列长度",
            "MBS": "微批大小 MBS",
            "GBS": "全局批量 GBS（DP×MBN×MBS）",
        }
        fields = [f"{label}={external[key]}" for key, label in source_fields.items() if key in external]
        if fields:
            notes.append("依赖启动脚本或源码（已核对 source.sha256）：" + "，".join(fields))
        if "capture_max_s" in external:
            notes.append(
                f"依赖训练日志：{external['log_ranks']} 卡共 {external['log_steps']} 步，"
                f"采集步最慢卡 {external['capture_max_s']:.4f} s。"
            )
        if "reference_steps" in external:
            notes.append(
                f"参考步 {external['reference_steps']} 的每步最慢卡耗时中位数 "
                f"{external['reference_median_max_s']:.4f} s。排除采集步和紧随的一步，不能据此隔离采集开销。"
            )
    else:
        notes.append(
            "未使用补充源码或训练日志。仅靠微批次数无法确认每微批样本数、全局批量、checkpoint 参数或未采集步的稳态耗时。"
        )


def current():
    path = os.environ.get("HYPERINSIGHT_RUN_EVIDENCE")
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else {}


def mesh(rows):
    """Resolve pipeline groups from explicit rank metadata."""
    args = {row["rank"]: row["metadata"].get("distributed_args", {}) for row in rows}
    if not any(isinstance(item.get("groups"), dict) for item in args.values()):
        return {}
    result: dict = {"roles": {}, "stages": {}, "warnings": [], "external": {}, "profile": {}}
    profile = result["profile"]
    _read_common_dimensions(args, profile)
    world = profile.get("world_size")
    if (
        not _is_integer(world)
        or world <= 0
        or any(
            item.get("rank") != rank or not isinstance(item.get("groups"), dict)
            for rank, item in args.items()
        )
    ):
        result["warnings"].append("distributed_args 的 rank、world_size 或 groups 不一致，未使用网格推导。")
        return result
    axes = defaultdict(set)
    invalid = set()
    degrees = defaultdict(set)
    orders = {}
    _collect_verified_axes(args, axes, orders, world, invalid, degrees, result)
    invalid.update(axis for axis, sizes in degrees.items() if len(sizes) != 1)
    if "pp" in invalid:
        result["stages"].clear()
    observed = defaultdict(set)
    recorded = defaultdict(set)
    operations: dict[str, Counter[str]] = defaultdict(Counter)
    sizes = defaultdict(set)
    defaults = defaultdict(set)
    for row in rows:
        for identity, detail in row["metadata"].get("parallel_group_info", {}).items():
            recorded[identity].add(tuple(detail.get("global_ranks", [])))
            if detail.get("group_name") == "default_group":
                defaults[identity].add(row["rank"])
        for event in row.get("events", []):
            identity = event["group_id"]
            observed[identity].add(row["rank"])
            sizes[identity].add(str(event.get("args", {}).get("rank_size")))
            operations[identity][event["name"].split("__")[0].lower()] += 1
    domains = {
        ("pp",): "PP",
        ("tp",): "TP",
        ("cp",): "CP",
        ("dp",): "DP",
        ("ep",): "EP",
        ("dp_cp",): "DP-With-CP",
        ("ep", "tp"): "TP-EP",
        ("cp", "edp_shard", "fsdp_shard"): "CP-Shard",
        ("dp", "edp_replicate", "fsdp_replicate"): "DP-Replica",
    }
    active = set()
    _assign_observed_groups(
        observed,
        axes,
        invalid,
        domains,
        defaults,
        world,
        sizes,
        recorded,
        operations,
        orders,
        result,
        active,
    )
    profile.update(
        planned_sets=len(axes),
        inactive_sets=[list(key) for key in sorted(set(axes) - active)],
        active_groups=len(observed),
        verified_groups=len(result["roles"]),
    )
    return result


def observations(rows, result):
    """Collect rank observations for framework inference."""
    counts: set[int | None] = set()
    steps: set[tuple[str, int] | None] = set()
    for row in rows:
        raw = row["enrichment"]
        marks = raw["training_marks"]
        phases = raw["phases"]
        for step in row["steps"]:
            begin = Decimal(step["absolute_start_us"])
            end = begin + Decimal(step["duration_us"])
            _count_micro_pairs(phases, step, raw, counts)
            names = [
                mark["name"]
                for mark in marks
                if re.search(r"(?:^|\.)step\.\d+$", mark["name"]) and begin <= Decimal(mark["begin"]) < end
            ]
            steps.add((step["step"], int(names[0].split(".")[-1])) if len(names) == 1 else None)
        _collect_layers(marks, result, row, phases)
    if len(counts) == 1 and None not in counts and all(row["steps"] for row in rows):
        result["profile"]["MBN"] = counts.pop()
    if len(steps) == 1 and None not in steps and all(row["steps"] for row in rows):
        pair = steps.pop()
        if pair is None:
            return
        raw_step, actual = pair
        if result["profile"].get("training_step", actual) == actual:
            result["profile"].update(profiler_step=raw_step, training_step=actual)
        else:
            result["warnings"].append("训练步标记和元数据冲突，不关联日志。")


def read_logs(root, result):
    """Read the training logs associated with the capture."""
    profile = result["profile"]
    if "profiler_step" not in profile or not result["stages"]:
        result["warnings"].append("缺少逐卡 Stage 或原始步映射，日志未参与推断。")
        return
    times: dict[int, dict[str, tuple[float, str]]] = defaultdict(dict)
    seen = set()
    _read_worker_logs(root, profile, result, times, seen)
    if (
        not seen
        or len(seen) != profile["world_size"]
        or seen != set(result["stages"])
        or profile["training_step"] not in times
        or any(set(values) != seen for values in times.values())
    ):
        result["warnings"].append("未找到覆盖全部采集卡和采集步的完整 RESULT 日志，未采用训练计时。")
        return
    maxima = {step: max(duration for duration, action in values.values()) for step, values in times.items()}
    normal = sorted(
        step
        for step, values in times.items()
        if step > profile["training_step"] + 1 and all(action == "NONE" for _, action in values.values())
    )
    result["external"].update(
        log_ranks=len(seen), log_steps=len(times), capture_max_s=maxima[profile["training_step"]]
    )
    if normal:
        result["external"].update(
            reference_steps=normal,
            reference_median_max_s=statistics.median(maxima[step] for step in normal),
        )


def prepare(probe, out, paths, log_dir, framework="auto"):
    """Resolve framework evidence before feature analysis."""

    read_rank = import_module("parallel_domain_split").read_rank

    rows = []
    for source in probe["ranks"]:
        if not all(
            source.get(key) and Path(source[key]).is_file() for key in ("metadata", "trace", "info")
        ):
            return {}
        rank = source["rank"]
        row, _ = read_rank(
            rank,
            {key: Path(source[key]) for key in ("trace", "metadata", "info")},
            out / f"parallel/cache/rank_{rank}.json",
        )
        rows.append(row)
    selection = detect(rows, framework)
    result = mesh(rows) or {"roles": {}, "stages": {}, "warnings": [], "external": {}, "profile": {}}
    result["framework"] = selection
    _update_profile(rows, result)
    observations(rows, result)
    if log_dir and selection["selected"] == "hyper-parallel":
        read_logs(log_dir, result)
    if log_dir and selection["selected"] == "xy-train":
        xy_records(log_dir, result)
    if paths:
        source_values(paths, Path(probe["profiling"]).parent / "source.sha256", result)
    return result


def describe(evidence, out, pages):
    """Summarize framework evidence for rendered pages."""
    profile, external = evidence["profile"], evidence["external"]
    title = {"hyper-parallel": "HyperParallel", "xy-train": "XY-Train", "generic": "通用解析"}[
        evidence["framework"]["selected"]
    ]
    notes = [
        title,
        f"仅 Profiling：元数据与 trace 标记。原始 Step {profile.get('profiler_step', '未知')}，"
        f"训练第 {profile.get('training_step', '未知')} 步，微批数 {profile.get('MBN', '未知')}。",
    ]
    if evidence.get("log_groups"):
        notes.append(
            "依赖训练日志：逐卡核验 TP、CP、EP、DP、PP 成员及顺序，显存为截至采集步的分配器累计峰值。相同成员可能属于不同通信器。"
        )
    labels = {
        "dp_shard_size": "稠密分片",
        "edp_shard_size": "专家分片",
        "sequence_parallel": "序列并行",
        "loss_parallel": "损失并行",
        "planned_sets": "计划成员集合",
        "verified_groups": "已核验活动组",
        "inactive_sets": "本步未活动的成员集合",
    }
    if any(key in profile for key in labels):
        notes.append(
            "元数据与实采组核对："
            + "，".join(f"{label}={profile[key]}" for key, label in labels.items() if key in profile)
        )
    totals: Counter[str] = Counter()
    for role in evidence["roles"].values():
        totals[role["domain"]] += role["events"]
    if totals:
        notes.append(
            "全采集通信事件（每条只计一次）："
            + "，".join(f"{name} {count:,}" for name, count in sorted(totals.items()))
        )
    if totals:
        notes.append(
            "TP-EP、CP-Shard、DP-Replica 表示同成员的共享组，具体轴以核验清单为准。成员不能证明逐事件用途。分类时长含重叠，不替代 Step 原始总通信。"
        )
    _describe_training(external, notes)
    if "parallel" in pages:
        purposes = out / "parallel/communication_purposes.json"
        if purposes.exists():
            notes.append(
                "通信事件用途（不重复计时）："
                + "，".join(
                    f"{key} {value:,}"
                    for key, value in json.loads(purposes.read_text(encoding="utf-8")).items()
                )
            )
        validation = json.loads((out / "parallel/validation.json").read_text(encoding="utf-8"))
        differences = [
            f"Rank {row['rank']} Step {row['step']}：{float(row['difference_us']):.3f} μs"
            for row in validation.get("free_checks", [])
            if not row["passed"] and row.get("difference_us")
        ]
        if differences:
            notes.append("Free 与原始 CSV 仍有差值（不回填）：" + "，".join(differences))
    notes.append(
        "未采集的显存峰值不能由模型配置恢复。优化器 CPU 标记不等于设备耗时；不凭时间顺序补画跨卡因果。采用模型源码判定的交换组只说明集合通信类型，不能区分单条路由的分发或合并。"
    )
    return notes + evidence["warnings"]
