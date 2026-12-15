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

"""定义适配器输入、输出和评测证据的校验协议。"""

import json
import math
import re
import types
from dataclasses import InitVar, MISSING, dataclass, field, fields, is_dataclass
from typing import ClassVar, TypeVar, get_args, get_origin

from corsi.contracts.models import validate_relative_path

from config import MAX_PROFILE_SUMMARY_BYTES, PRECISION_RTOL
from util import require

_SHA256 = re.compile(r"[0-9a-f]{64}")

Record = TypeVar("Record")


@dataclass(frozen=True)
class AdapterTask:
    """OptimizationTask.inputs 的 JSON 表示，路径保留为字符串。"""

    model_dir: str = field(metadata={"description": "本地模型目录"})
    source_root: str = field(metadata={"description": "原始源码目录"})
    constraints: str = field(metadata={"description": "用户约束正文"})
    output: str = field(metadata={"description": "本次实验输出目录"})
    gbs: int = field(metadata={"description": "全局 batch size，正整数"})
    mbs: int = field(metadata={"description": "微批大小，正整数且整除 gbs"})
    seq: int = field(metadata={"description": "序列长度，正整数"})
    time_budget_minutes: float | None = field(metadata={"description": "总时间预算，正数分钟或 null"})
    target_mfu_percent: float | None = field(metadata={"description": "目标 MFU 百分比或 null"})


@dataclass(frozen=True)
class AdapterHardware:
    """设备峰值及其来源，沿用准备阶段的硬件报告。"""

    device: str = field(metadata={"description": "非空设备型号"})
    peak_tflops_per_device: float = field(metadata={"description": "每设备 dense TFLOPS，有限正数"})
    unit: str = field(metadata={"description": "必须为 dense_tflops_per_die"})
    source: str = field(metadata={"description": "非空硬件峰值来源"})
    source_quote: str = field(metadata={"description": "来源中的原始峰值说明"})


@dataclass(frozen=True)
class AdapterEvaluation:
    """准备阶段冻结的硬件和分配器配置。"""

    hardware: AdapterHardware = field(metadata={"description": "硬件峰值及其来源"})
    allocator_conf: str = field(metadata={"description": "实际使用的分配器配置，允许空字符串"})
    world_size: int = field(metadata={"description": "实际参与训练的设备数量，正整数"})


@dataclass(frozen=True)
class AdapterExecution:
    """按本配置执行，不能仅由 split 判断短测、长测或 profile。"""

    name: str = field(metadata={"description": "capture_profile、measure_candidate 或 verify_performance"})
    steps: int = field(metadata={"description": "本次训练总步数，使用请求值"})
    profile: bool = field(metadata={"description": "是否采集 profile"})
    checked_steps: list[int] = field(metadata={"description": "精度检查步号，使用请求值"})
    timed_steps: list[int] = field(metadata={"description": "计时步号，使用请求值；同步设备且禁用 profiler"})
    profiled_steps: int | None = field(default=None, metadata={"description": "profile 模式要求采集的步数"})


@dataclass(frozen=True)
class AdapterPublicInput:
    """Benchmark 下发的公开输入；完整验收可使用 val 身份和长测配置。"""

    task: AdapterTask = field(metadata={"description": "模型、训练负载及用户约束"})
    evaluation: AdapterEvaluation = field(metadata={"description": "硬件与分配器配置"})
    hf_reference: str = field(metadata={"description": "原生 HF 参考文件路径，非 profile 运行必须用它检查精度"})
    evidence_root: str = field(metadata={"description": "证据根目录；本次产物写入其 execution_hash 子目录"})
    split: str = field(metadata={"description": "train、val 或 test；仅关联搜索角色，执行方式由 execution 决定"})
    execution: AdapterExecution = field(metadata={"description": "本次实际执行配置"})
    precision_rtol: float = field(metadata={"description": f"精度相对容差，当前为 {PRECISION_RTOL}"})
    verification: bool = field(default=False, metadata={"description": "完整长测验收为 true，其余默认 false"})


@dataclass(frozen=True)
class AdapterInput:
    """完整保存 adapter 从标准输入收到的请求。"""

    filename: ClassVar[str] = "input.json"
    snapshot_id: str = field(metadata={"description": "原始请求的快照标识"})
    task_id: str = field(metadata={"description": "原始请求的任务标识"})
    content_id: str = field(metadata={"description": "原始请求的任务内容标识"})
    repetition: int = field(metadata={"description": "原始请求的重复编号"})
    seed: int | None = field(metadata={"description": "原始请求的随机种子，允许 null"})
    public_input: AdapterPublicInput = field(metadata={"description": "完整保留原始公开输入，不得修改"})
    execution_input: dict | None = field(metadata={
        "description": "完整保留原始执行输入，允许 null，不得修改",
    })

    def __post_init__(self) -> None:
        """将请求中的嵌套字典解析为对应的协议对象。"""
        _normalize_record(self)


@dataclass(frozen=True)
class Workload:
    """与请求 public_input.task 一致的训练负载。"""

    gbs: int = field(metadata={"description": "全局 batch size，与请求一致"})
    mbs: int = field(metadata={"description": "微批大小，与请求一致"})
    seq: int = field(metadata={"description": "序列长度，与请求一致"})


@dataclass(frozen=True)
class DeviceMemory:
    """第一步前重置峰值，最后一步同步设备后读取。"""

    peak_allocated_bytes: int = field(metadata={"description": "实际已分配显存峰值，正整数字节数"})
    peak_reserved_bytes: int = field(metadata={"description": "实际保留显存峰值，不小于已分配峰值"})
    allocator_conf: str = field(metadata={"description": "实际分配器配置，与 evaluation.allocator_conf 一致"})

    def __post_init__(self) -> None:
        """确保已分配显存为正，且没有超过预留显存。"""
        require(self.peak_allocated_bytes > 0, "Invalid peak allocated memory")
        require(self.peak_reserved_bytes >= self.peak_allocated_bytes, "Invalid peak reserved memory")


@dataclass(frozen=True)
class RankOutput:
    """每个实际参与训练的 rank 的测量结果。"""

    rank: int = field(metadata={"description": "唯一编号，范围为 0 到 world_size - 1"})
    completed: bool = field(metadata={"description": "实际完成执行后为 true"})
    microbatch_hashes: dict[str, list[str]] = field(metadata={
        "description": "步号字符串到非空微批 SHA256 列表；哈希为 64 位小写十六进制，覆盖全部采样或计时步",
    })
    memory: DeviceMemory = field(metadata={"description": "第一步前重置峰值，最后一步同步设备后读取实际设备内存峰值"})
    peak_host_rss_bytes: int = field(metadata={
        "description": "必测的 worker 主机 RSS 峰值，正整数字节数；Linux ru_maxrss 乘 1024；所有 rank 都必须提供",
    })
    step_seconds: dict[str, float] | None = field(default=None, metadata={
        "description": "非 profile 必需：计时步号字符串到正数秒数，覆盖 execution.timed_steps",
    })

    def __post_init__(self) -> None:
        """核对进程执行状态、微批输入摘要和主机内存峰值。"""
        require(self.rank >= 0 and self.completed, f"Incomplete rank: {self.rank}")
        require(bool(self.microbatch_hashes), f"Missing input hashes for rank {self.rank}")
        for step, values in self.microbatch_hashes.items():
            require(values and all(_SHA256.fullmatch(value) for value in values),
                    f"Invalid input hashes for rank {self.rank}, step {step}")
        require(self.peak_host_rss_bytes > 0, f"Invalid host RSS for rank {self.rank}")


@dataclass(frozen=True)
class Artifact:
    """输出目录内原始文件的摘要。"""

    path: str = field(metadata={"description": "唯一非空相对路径，不允许目录穿越，不得登记 output.json 自身"})
    sha256: str = field(metadata={"description": "实际文件字节的 SHA256，64 位小写十六进制"})

    def __post_init__(self) -> None:
        """检查产物的相对路径和 SHA256 摘要格式。"""
        validate_relative_path(self.path)
        require(bool(_SHA256.fullmatch(self.sha256)), f"Invalid artifact digest: {self.path}")


@dataclass(frozen=True)
class PrecisionTolerances:
    """精度检查使用的相对容差。"""

    loss_rtol: float = field(metadata={"description": f"与请求 precision_rtol 一致，当前为 {PRECISION_RTOL}"})
    grad_norm_rtol: float = field(metadata={"description": f"与请求 precision_rtol 一致，当前为 {PRECISION_RTOL}"})

    def __post_init__(self) -> None:
        """确保损失和梯度范数使用实验规定的相对容差。"""
        require(self.loss_rtol == PRECISION_RTOL and self.grad_norm_rtol == PRECISION_RTOL,
                "Precision tolerance differs from config")


@dataclass(frozen=True)
class PrecisionChecks:
    """各项与原生 HF 参考的实际对齐结果。"""

    loss: bool = field(metadata={"description": "loss 是否通过"})
    grad_norm: bool = field(metadata={"description": "梯度范数是否通过"})
    initial_state: bool = field(metadata={"description": "初始状态是否一致"})
    learning_rate: bool = field(metadata={"description": "学习率是否一致"})
    input_hashes: bool = field(metadata={"description": "输入哈希是否一致"})


@dataclass(frozen=True)
class PrecisionReport:
    """嵌入 output.json 的精度报告，非 profile 运行必需。"""

    status: str = field(metadata={"description": "PASS 或 FAIL，全部检查通过才能报告 PASS"})
    checked_steps: list[int] = field(metadata={"description": "与 execution.checked_steps 完全一致"})
    tolerances: PrecisionTolerances = field(metadata={"description": "实际精度相对容差"})
    checks: PrecisionChecks = field(metadata={"description": "实际检查结果，禁止用预设值代替检查"})

    def __post_init__(self) -> None:
        """检查精度结论是否为协议允许的状态。"""
        require(self.status in ("PASS", "FAIL"), "Invalid precision status")


@dataclass(frozen=True)
class IndependentWork:
    """一个全局训练步的独立工作量推导。"""

    convention: str = field(metadata={"description": "必须为 causal_useful_training"})
    global_model_flops: float = field(metadata={"description": "每个全局训练步的有效训练 FLOPs，正数"})
    global_model_tokens: float = field(metadata={"description": "每个全局训练步的模型 token 数，正数"})
    derivation: str = field(metadata={"description": "非空工作量推导说明"})
    derived_from_reported_mfu: bool = field(metadata={"description": "必须为 false，禁止从目标或上报 MFU 反推"})

    def __post_init__(self) -> None:
        """确保有效训练量独立推导，且全局词元数和计算量均为正。"""
        require(self.convention == "causal_useful_training" and self.derived_from_reported_mfu is False,
                "Useful FLOPs must be independently derived")
        require(bool(self.derivation.strip()), "Missing work derivation")
        require(self.global_model_tokens > 0 and self.global_model_flops > 0, "Invalid useful work")


@dataclass(frozen=True)
class AdapterOutput:
    """由 adapter 汇总本次实际训练结果生成。

    request 和 expected_execution_id 仅为校验上下文，不属于 output.json 字段。
    """

    filename: ClassVar[str] = "output.json"
    split: str = field(metadata={"description": "与请求 public_input.split 一致"})
    execution_id: str = field(metadata={"description": "完整 CORSI_EXECUTION_ID，保留 evaluation: 前缀"})
    snapshot_id: str = field(metadata={"description": "与请求 snapshot_id 一致"})
    workload: Workload = field(metadata={"description": "实际训练负载"})
    world_size: int = field(metadata={"description": "与 evaluation.world_size 一致"})
    engaged: bool = field(metadata={"description": "所有 rank 实际参与训练后为 true"})
    ranks: list[RankOutput] = field(metadata={"description": "长度为 world_size，覆盖每个 rank，无重复"})
    artifacts: list[Artifact] = field(metadata={
        "description": "登记 input.json、run.log 和采集时 profile/ 下的文件；不登记 output.json 自身",
    })
    verification: bool = field(default=False, metadata={"description": "与请求一致，未指定时为 false"})
    precision: PrecisionReport | None = field(default=None, metadata={
        "description": "非 profile 必需；与 hf_reference 对齐；profile 允许省略或为 null，不另写精度文件",
    })
    timed_steps: list[int] | None = field(default=None, metadata={
        "description": "非 profile 必需：与 execution.timed_steps 完全一致",
    })
    profiler_during_timing: bool | None = field(default=None, metadata={
        "description": "非 profile 必需且为 false，计时窗口内禁用 profiler",
    })
    step_seconds: list[float] | None = field(default=None, metadata={
        "description": "非 profile 必需：按 timed_steps 排序的正数秒数，每步取所有 rank 的最慢耗时",
    })
    independent_work: IndependentWork | None = field(default=None, metadata={
        "description": "非 profile 必需：独立推导工作量，评分器用它和平均步时、设备峰值计算 MFU",
    })
    profiled_steps: list[int] | None = field(default=None, metadata={
        "description": "profile 必需：唯一正整数步号，数量至少为 execution.profiled_steps",
    })
    profile_artifacts: list[str] | None = field(default=None, metadata={
        "description": "profile 必需：非空文件相对路径列表，路径以 profile/ 开头，每个文件均登记在 artifacts 中",
    })
    profile_summary: str | dict | None = field(default=None, metadata={
        "description": f"profile 必需：非空字符串或对象，JSON UTF-8 编码不超过 {MAX_PROFILE_SUMMARY_BYTES} 字节",
    })

    request: InitVar[AdapterInput] = field(kw_only=True)
    expected_execution_id: InitVar[str] = field(kw_only=True)

    def __post_init__(self, request: AdapterInput, expected_execution_id: str) -> None:
        """核对 split、execution_id、snapshot_id、verification 与本次请求一致。
        负载、设备数和各 rank 分配器必须匹配请求，输入哈希覆盖全部测量步。
        Profile 步号唯一且为正数，数量满足请求，摘要大小合规，采集文件均登记到 artifacts。
        非 Profile 的计时窗口与请求一致，禁用 profiler，每步耗时为最慢 rank 的实际正数耗时。
        精度报告覆盖全部请求检查步，容差与请求一致，并提供独立推导的有效训练 FLOPs。
        """
        _normalize_record(self)
        self._validate_ranks()
        profile_files = self._validate_artifacts()
        self._validate_request(request, expected_execution_id)

        inputs = request.public_input
        if inputs.execution.profile:
            self._validate_profile(inputs.execution, profile_files)
        else:
            self._validate_timing(inputs, profile_files)

    def _validate_ranks(self) -> None:
        """确保每个参与训练的设备恰好提交一份结果。"""
        require(self.world_size > 0 and self.engaged and len(self.ranks) == self.world_size,
                "Missing rank participation records")
        require({rank.rank for rank in self.ranks} == set(range(self.world_size)),
                "Invalid or duplicate rank")

    def _validate_artifacts(self) -> set[str]:
        """校验必需文件和清单路径，返回登记的 Profile 文件集合。"""
        names = [artifact.path for artifact in self.artifacts]
        require(len(names) == len(set(names)) and self.filename not in names, "Invalid artifact manifest")
        required = {AdapterInput.filename, "run.log"}
        require(required <= set(names), "Missing input.json or run.log in manifest")
        profile_files = set(names) - required
        require(all(name.startswith("profile/") for name in profile_files), "Unexpected benchmark artifact")
        return profile_files

    def _validate_request(self, request: AdapterInput, expected_execution_id: str) -> None:
        """核对执行身份、负载、分配器和采样步的输入哈希。"""
        inputs = request.public_input
        require((self.split, self.execution_id, self.snapshot_id, self.verification)
                == (inputs.split, expected_execution_id, request.snapshot_id, inputs.verification),
                "Trial identity mismatch")
        require(all(getattr(self.workload, name) == getattr(inputs.task, name)
                    for name in ("gbs", "mbs", "seq")), "Workload differs from request")
        require(self.world_size == inputs.evaluation.world_size, "Measured world size differs from request")
        execution = inputs.execution
        steps = self.profiled_steps if execution.profile else self.timed_steps
        require(steps is not None, "Missing measurement steps")
        for rank in self.ranks:
            require(rank.memory.allocator_conf == inputs.evaluation.allocator_conf, "Wrong allocator configuration")
            require({str(step) for step in steps} <= rank.microbatch_hashes.keys(),
                    f"Missing input hashes for rank {rank.rank}")

    def _validate_profile(self, execution: AdapterExecution, profile_files: set[str]) -> None:
        """确认采集步数充足，摘要大小和采集文件符合要求。"""
        steps = self.profiled_steps
        require(execution.profiled_steps is not None
                and len(steps) >= execution.profiled_steps and min(steps, default=0) > 0
                and len(steps) == len(set(steps)), "Missing profiled steps")
        require(self.profile_summary and
                len(json.dumps(self.profile_summary, ensure_ascii=False).encode()) <= MAX_PROFILE_SUMMARY_BYTES,
                "Invalid profile summary")
        require(self.profile_artifacts and set(self.profile_artifacts) <= profile_files,
                "Expected registered files under profile/")

    def _validate_timing(self, inputs: AdapterPublicInput, profile_files: set[str]) -> None:
        """核对计时窗口和精度检查范围，保留精度失败报告供评分器归档。"""
        execution = inputs.execution
        steps = self.timed_steps
        require(not profile_files and not self.profile_artifacts, "Unexpected profile files in timed execution")
        require(steps and steps == execution.timed_steps and self.profiler_during_timing is False,
                "Invalid timing window")
        require(self.precision is not None and self.precision.checked_steps == execution.checked_steps,
                "Incomplete precision step coverage")
        require(self.precision.tolerances.loss_rtol == inputs.precision_rtol
                and self.precision.tolerances.grad_norm_rtol == inputs.precision_rtol,
                "Precision tolerance differs from request")
        require(self.independent_work is not None, "Missing independent work")
        require(self.step_seconds is not None and len(self.step_seconds) == len(steps), "Invalid timing window")
        # 全局步时必须等于同一步最慢设备的耗时，避免按设备平均而高估吞吐。
        for step, seconds in zip(steps, self.step_seconds):
            require(seconds > 0, f"Invalid step time: {step}")
            rank_times = []
            for rank in self.ranks:
                require(rank.step_seconds is not None and rank.step_seconds.get(str(step), 0) > 0,
                        f"Missing step {step} timing for rank {rank.rank}")
                rank_times.append(rank.step_seconds[str(step)])
            require(math.isclose(seconds, max(rank_times), rel_tol=1e-9),
                    f"Invalid slowest-rank timing: step {step}")


def _normalize_record(record: object) -> None:
    """按字段类型构造嵌套记录，并写回冻结的数据对象。"""
    for item in fields(record):
        value = _parse_value(item.type, getattr(record, item.name), f"{type(record).__name__}.{item.name}")
        object.__setattr__(record, item.name, value)


def _parse_record(record_type: type[Record], value: object, path: str = "record") -> Record:
    """检查字段集合并构造嵌套对象，拒绝未声明的字段。"""
    if not isinstance(value, dict):
        raise ValueError(f"Expected object at {path}")
    declarations = {item.name: item for item in fields(record_type)}
    if value.keys() - declarations.keys():
        raise ValueError(f"Unknown fields at {path}: {sorted(value.keys() - declarations.keys())}")
    parsed = {}
    for name, item in declarations.items():
        if name in value:
            parsed[name] = _parse_value(item.type, value[name], f"{path}.{name}")
        elif item.default is MISSING and item.default_factory is MISSING:
            raise ValueError(f"Missing field: {path}.{name}")
    return record_type(**parsed)


def _parse_value(expected, value, path):
    """递归检查联合类型、容器与基础类型，不隐式转换输入值。"""
    origin, arguments = get_origin(expected), get_args(expected)
    if origin is types.UnionType:
        for option in arguments:
            try:
                return _parse_value(option, value, path)
            except ValueError:
                continue
        raise ValueError(f"Invalid value at {path}: expected {expected}")
    if is_dataclass(expected):
        if type(value) is expected:
            _normalize_record(value)
            return value
        return _parse_record(expected, value, path)
    if origin is list and isinstance(value, list):
        return [_parse_value(arguments[0], item, f"{path}[{index}]") for index, item in enumerate(value)]
    if origin is dict and isinstance(value, dict):
        return {_parse_value(arguments[0], key, path): _parse_value(arguments[1], item, f"{path}.{key}")
                for key, item in value.items()}
    if expected is float and type(value) in (int, float) and math.isfinite(value):
        return value
    if origin is None and type(value) is expected:
        return value
    raise ValueError(f"Invalid type at {path}: expected {expected}")
