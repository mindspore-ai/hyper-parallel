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

"""根据精度准备结果配置 Co-RSI 性能搜索。"""

import json
import os
import sys

from corsi.kernel.recipe import normalize_recipe
from library.common.orchestrators import BUILTINS

from config import (
    AUDIT_RESERVE_FRACTION, AUDIT_RESERVE_SECONDS, GRADING_TIMEOUT_SECONDS,
    CORSI_MAX_TIMEOUT_SECONDS, MAX_PRODUCT_BYTES,
)


def performance_recipe(task, evaluation, remaining):
    """把精度准备结果、搜索算子和时间预算组装为一次实验的配置。"""
    output = task.output
    stage_timeout, grading_timeout, search_time = resolve_time_budget(remaining)
    adapter_python = os.environ.get("HF_MFU_ADAPTER_PYTHON") or "python3"
    target = dict(
        source=str(output / "source"),
        include=["**"],
        exclude=["**/.git", "**/.git/**", "**/__pycache__/**", "**/*.pyc"],
        adapter=dict(module="benchmark", name="PerformanceTarget", config=dict(command=[adapter_python, "adapter.py"])),
    )
    scope = dict(
        editable=["adapter.py", "train_candidate.py", "model_candidate.py", "recipe.json",
                  "hyper_parallel/**", "recipes/**"],
        readonly=["adapter_contract.py", "context/**", ".agent/**"],
        no_access=[],
    )
    orchestrator = dict(
        use="hf_mfu_performance",
        config=dict(target_mfu_percent=task.target_mfu_percent),
        operators=_search_operators(task, remaining, stage_timeout),
    )
    benchmark = dict(
        task=task.inputs,
        evaluation=evaluation,
        hf_reference=str(output / "baseline_hf" / "reference.json"),
        evidence_root=str(output / "benchmark"),
    )
    evaluation_config = dict(
        benchmark=dict(module="benchmark", name="PerformanceBenchmark", config=benchmark),
        primary_metric="mfu_percent",
        execution_timeout=stage_timeout,
        grading_timeout=grading_timeout,
        total_timeout=remaining,
        recovery=dict(max_retries=0),
    )
    recipe = dict(
        schema_version=1,
        name="hf-mfu-performance",
        target=target,
        scope=scope,
        orchestrator=orchestrator,
        experience=dict(operator={"use": "facts_only"}),
        loop=dict(max_retries=0, stage_timeout=stage_timeout, total_timeout=search_time),
        evaluation=evaluation_config,
    )
    BUILTINS.setdefault("hf_mfu_performance", "orchestrator")
    return normalize_recipe(recipe, base_dir=output, components=False)


def resolve_time_budget(remaining: float | None) -> tuple[float, float, float | None]:
    """分别计算单次执行、评分和搜索的时限，单位为秒。"""
    if remaining is None:
        # 只有框架要求有限超时的字段使用平台上限，搜索总时长仍然不限。
        return CORSI_MAX_TIMEOUT_SECONDS, CORSI_MAX_TIMEOUT_SECONDS, None

    # 最终 Test 与搜索共用实验预算，短实验按比例预留审计时间。
    audit_reserve = min(AUDIT_RESERVE_SECONDS, remaining * AUDIT_RESERVE_FRACTION)
    return remaining, GRADING_TIMEOUT_SECONDS, remaining - audit_reserve


def _search_operators(task, remaining, stage_timeout):
    """为诊断和优化提供同一份任务上下文，分别配置执行入口。"""
    objective = json.dumps(task.context, ensure_ascii=False, indent=2)
    chat = task.output / "chat"
    agent = dict(
        backend="command",
        command=sys.executable,
        env=["CODEX_HOME", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "PYTHONPATH"],
        args=["-m", "agent", str(chat / "{session_id}"), "performance_optimize", "{prompt_file}", task.constraints],
    )
    diagnosis = dict(objective=objective, archive_root=str(chat), user_prompt=task.constraints, timeout=remaining)
    optimization = dict(agent=agent, max_product_bytes=MAX_PRODUCT_BYTES, timeout=stage_timeout, objective=objective)
    rollout = dict(sample_size=1, exploration_fraction=0, success_threshold=1)
    module = "orchestrator.operators"
    return dict(
        select={"use": "latest_accepted"},
        filter={"use": "resource_guard"},
        rollout=dict(module=module, name="ProfileRollout", config=rollout),
        diagnose=dict(module=module, name="PerformanceDiagnoser", config=diagnosis),
        optimize=dict(module=module, name="PerformanceOptimizer", config=optimization),
        gate=dict(module=module, name="PerformanceGate", config={}),
    )
