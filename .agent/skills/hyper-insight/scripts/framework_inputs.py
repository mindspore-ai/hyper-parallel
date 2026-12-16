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
"""Static training inputs and framework selection. Never execute supplied code."""

import ast
from collections import defaultdict
import hashlib
import importlib
import json
from pathlib import Path
import re
import shlex
import statistics

from demo_adapter import packed_demo, xy_exchange
from training_log import SUMMARY_KEYS


FIELDS = {value: key for key, value in SUMMARY_KEYS.items()}
FIELDS.update({f"{axis}_size": axis.upper() for axis in ("tp", "dp", "cp", "pp", "ep")})
FIELDS.update(
    tensor_parallel_size="TP",
    pipeline_parallel_size="PP",
    expert_parallel_size="EP",
    num_microbatches="MBN",
    seq_length="packed_length",
    seq_len="packed_length",
    nproc_per_node="processes_per_node",
    local_worker_num="processes_per_node",
    worker_num="profiling_ranks",
)


def _is_integer(value):
    """Exclude booleans from integer configuration values."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_reentrant_option(item):
    """Is reentrant option."""
    return (
        item.arg == "use_reentrant"
        and isinstance(item.value, ast.Constant)
        and (isinstance(item.value.value, bool))
    )


def _config_scalars(parsed, config_source):
    """Config scalars."""
    pending = [parsed]
    visited = set()
    while pending:
        section = pending.pop()
        if not isinstance(section, dict) or id(section) in visited:
            continue
        visited.add(id(section))
        for field, scalar in section.items():
            label = FIELDS.get(str(field).replace("-", "_"))
            if label and _is_integer(scalar):
                yield label, scalar, config_source
            elif isinstance(scalar, dict):
                pending.append(scalar)


def _read_config(directory, value, warnings, hashes):
    """Read config."""
    target = (directory / value).resolve()
    if (
        "$" in value
        or "`" in value
        or not target.is_relative_to(directory)
        or not target.is_file()
        or target.suffix.lower() not in (".json", ".yml", ".yaml")
        or target.stat().st_size > 2**20
    ):
        warnings.append("启动脚本引用的配置动态、越界、不可用或过大，未读取。")
        return
    raw = target.read_bytes()
    config_source = "launch_config"
    if hashes and target.name in hashes:
        if hashlib.sha256(raw).hexdigest() != hashes[target.name]:
            raise ValueError("启动脚本引用的配置与本次哈希不符。")
        config_source = "verified_launch_config"
    try:
        content = raw.decode("utf-8")
        if target.suffix.lower() == ".json":
            parsed = json.loads(content)
        else:
            yaml = importlib.import_module("yaml")
            parsed = yaml.safe_load(content)
    except (ImportError, ValueError, RecursionError) as error:
        warnings.append("无法静态解析启动配置：" + type(error).__name__)
        return
    except Exception as error:
        if type(error).__module__.startswith("yaml."):
            warnings.append("启动脚本引用的 YAML 格式错误，未采用。")
            return
        raise
    yield from _config_scalars(parsed, config_source)


def _inspect_training_ast(tree, values, result, matched):
    """Inspect training ast."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and _is_integer(node.value.value)
        ):
            for variable in node.targets:
                if isinstance(variable, ast.Name) and variable.id.lower() in FIELDS:
                    values[FIELDS[variable.id.lower()]].append((node.value.value, "source_constant", False))
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func).rsplit(".", 1)[-1]
        if name in ("Schedule1F1B", "ScheduleGPipe", "ScheduleInterleaved1F1B"):
            count = next(
                (
                    item.value
                    for item in node.keywords
                    if item.arg in ("n_microbatches", "num_microbatches")
                ),
                node.args[1] if len(node.args) > 1 else None,
            )
            if isinstance(count, ast.Constant) and count.value == result["profile"].get("MBN"):
                values["schedule"].append((name, "source_ast", matched))
        if name == "checkpoint":
            for item in node.keywords:
                if _is_reentrant_option(item):
                    values["checkpoint_use_reentrant"].append((item.value.value, "source_ast", matched))


def _merge_candidates(values, result):
    """Merge candidates."""
    for key, records in values.items():
        unique = {record[0] for record in records}
        if len(unique) != 1:
            result["warnings"].append(f"{key} 外部证据冲突，未采用。")
            result.setdefault("conflicts", []).append(key)
            continue
        value = unique.pop()
        if _is_integer(value) and value <= 0:
            continue
        verified = any(record[2] for record in records)
        result.setdefault("inputs", {})[key] = {
            "value": value,
            "sources": sorted({record[1] for record in records}),
            "verified": verified,
        }
        if verified:
            result["external"][key] = value


def _worker_records(path, declared):
    """Worker records."""
    records = []
    for line in path.read_text(errors="replace").splitlines():
        world_match = re.fullmatch(r"\s+world_size\s+\.{2,}\s+(\d+)\s*", line)
        if world_match:
            declared.add(int(world_match[1]))
        if line.startswith("DEMO "):
            try:
                record = json.loads(line[5:])
            except ValueError:
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


def _verify_worker_mesh(records, meshes, path, captured, profile):
    """Verify worker mesh."""
    actions = [record for record in records if record.get("action") == "RECORD_AND_SAVE"]
    mesh = meshes[0]
    rank = mesh["rank"]
    if (
        len(meshes) != 1
        or path.name != f"worker_{rank}.log"
        or len(actions) != 1
        or actions[0].get("iteration") != captured
        or str(actions[0].get("profiler_step")) != str(profile["profiler_step"])
    ):
        raise ValueError("XY 训练日志与采集步、Rank 或 PP 顺序冲突")
    for axis in ("pp", "tp", "cp", "ep", "dp"):
        members = mesh["groups"].get(axis, [])
        if (
            rank not in members
            or len(set(members)) != len(members)
            or members.index(rank) != mesh.get(axis)
        ):
            raise ValueError("XY 训练日志内组成员与坐标冲突：" + axis)
    return rank, mesh


def _collect_step_metrics(records, times, peaks, rank, captured):
    """Collect step metrics."""
    for record in records:
        if "step" not in record or "milliseconds" not in record:
            continue
        step = record["step"]
        duration = float(record["milliseconds"]) / 1000
        if rank in times[step] or not 0 < duration < float("inf"):
            raise ValueError("训练计时重复或非法")
        times[step][rank] = duration
        if step == captured and _is_integer(record.get("peak_bytes")) and record["peak_bytes"] > 0:
            peaks[str(rank)] = record["peak_bytes"]


def _collect_xy_workers(root, declared, groups, stages, times, peaks, captured, profile):
    """Collect xy workers."""
    for path in root.glob("worker_*.log"):
        if not path.resolve().is_relative_to(root.resolve()):
            continue
        records = _worker_records(path, declared)
        meshes = [record for record in records if "groups" in record and "rank" in record]
        if not meshes:
            continue
        rank, mesh = _verify_worker_mesh(records, meshes, path, captured, profile)
        groups[rank] = mesh["groups"]
        stages[str(rank)] = mesh["pp"]
        _collect_step_metrics(records, times, peaks, rank, captured)


def _verify_axis_members(groups):
    """Verify axis members."""
    for axis in ("pp", "tp", "cp", "ep", "dp"):
        if len({len(group[axis]) for group in groups.values()}) != 1 or any(
            groups.get(peer, {}).get(axis) != group[axis]
            for group in groups.values()
            for peer in group[axis]
        ):
            raise ValueError("XY 训练日志跨卡组成员或顺序冲突：" + axis)


def detect(rows, requested):
    signals = {name for row in rows for name in row["enrichment"].get("frameworks", [])}
    candidates = set()
    if "hyper-parallel" in signals:
        candidates.add("hyper-parallel")
    if {"xy-runtime", "megatron"} <= signals:
        candidates.add("xy-train")
    if len(candidates) > 1 or (requested != "auto" and candidates and requested not in candidates):
        raise ValueError("框架选择与实采调用链冲突，或混入了多种框架的采集。")
    return {
        "requested": requested,
        "selected": next(iter(candidates), "generic" if requested == "auto" else requested),
        "signals": sorted(signals),
        "basis": "trace" if candidates else "fallback" if requested == "auto" else "manual",
    }


def arguments(text: str, directory, warnings, hashes=None):
    """Extract literal launch arguments without executing the script."""
    variables: dict[str, str] = {}

    def literal_variable(match: re.Match[str]) -> str:
        return variables.get(match[1] or match[2], match[0])

    for line in text.replace("\\\n", " ").splitlines():
        try:
            tokens = shlex.split(line, comments=True)
        except ValueError:
            continue
        if tokens[:1] == ["export"]:
            tokens = tokens[1:]
        if len(tokens) == 1 and re.fullmatch(r"\w+=[\w./-]+", tokens[0]):
            name, value = tokens[0].split("=", 1)
            variables[name] = value
        if not tokens or Path(tokens[0]).name not in ("msrun", "torchrun", "python", "python3", "mpirun"):
            continue
        for index, token in enumerate(tokens):
            if not token.startswith("--"):
                continue
            key, sep, value = token[2:].partition("=")
            if not sep:
                value = next(iter(tokens[index + 1 : index + 2]), "")
            key = key.replace("-", "_")
            value = re.sub(r"\$\{(\w+)\}|\$(\w+)", literal_variable, value)
            if key in FIELDS and value.isdecimal():
                yield FIELDS[key], int(value), "launch_argument"
            if key not in (
                "config",
                "config_file",
                "config_path",
                "yaml_cfg",
                "yaml_config",
                "config_yaml",
                "config_json",
                "train_config",
            ):
                continue
            yield from _read_config(directory, value, warnings, hashes)


def source_values(paths, manifest, result):
    """Collect training options and their source fingerprints."""
    hashes = {}
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            match = re.fullmatch(r"([a-fA-F0-9]{64})\s+\*?([^/\\]+)", line)
            if match:
                hashes[match[2]] = match[1].lower()
    values: dict[str, list] = defaultdict(list)
    trees = {}
    for path in paths:
        if path.suffix not in (".sh", ".py") or path.stat().st_size > 4 * 2**20:
            raise ValueError("仅接受显式指定、大小不超过 4 MiB 的 .sh 或 .py 文件")
        data = path.read_bytes()
        matched = hashlib.sha256(data).hexdigest() == hashes.get(path.name)
        if manifest.is_file() and not matched:
            raise ValueError(f"{path.name} 与本次 source.sha256 不符，拒绝使用。")
        if not matched:
            result["warnings"].append("缺少 source.sha256，启动参数及源码仅作候选，不用于覆盖实采。")
        text = data.decode("utf-8")
        if path.suffix == ".sh":
            for key, value, source in arguments(text, path.resolve().parent, result["warnings"], hashes):
                values[key].append((value, source, matched and source != "launch_config"))
            continue
        tree = ast.parse(text)
        if matched:
            trees[path.name] = tree
        _inspect_training_ast(tree, values, result, matched)
    _merge_candidates(values, result)
    if result["framework"]["selected"] == "hyper-parallel":
        packed_demo(trees, result)
    if result["framework"]["selected"] == "xy-train":
        xy_exchange(trees, result)


def xy_records(root, result):
    """Read matching runtime records for this capture."""
    profile = result["profile"]
    captured = profile.get("training_step")
    if not captured or "profiler_step" not in profile:
        return
    times: dict[int, dict[int, float]] = defaultdict(dict)
    peaks = {}
    stages = {}
    groups = {}
    declared = set()
    _collect_xy_workers(root, declared, groups, stages, times, peaks, captured, profile)
    if not times:
        return
    declared.update(
        value for value in (profile.get("world_size"), result["external"].get("profiling_ranks")) if value
    )
    if len(declared) != 1:
        result["warnings"].append("XY 缺少唯一的 world_size，未采用跨卡日志。")
        return
    world = declared.pop()
    expected = set(range(world))
    if captured not in times or any(set(per_rank) != expected for per_rank in times.values()):
        result["warnings"].append("XY 日志缺卡，未采用跨卡计时和显存。")
        return
    _verify_axis_members(groups)
    result["log_groups"] = {str(rank): members for rank, members in groups.items()}
    result["log_stages"] = stages
    result["peak_bytes"] = peaks
    external = result["external"]
    external.update(
        log_ranks=len(expected), log_steps=len(times), capture_max_s=max(times[captured].values())
    )
    normal = sorted(step for step in times if step > captured + 1)
    if normal:
        external.update(
            reference_steps=normal,
            reference_median_max_s=statistics.median(max(times[step].values()) for step in normal),
        )
