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

"""Configure the Co-RSI run after precision preparation."""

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
    output = task.output
    task_context = json.dumps({k: v for k, v in task.inputs.items() if k != "constraints"}, ensure_ascii=False, indent=2)
    if remaining is None:
        # 仅框架强制限时的字段使用平台上限，任务总时限和诊断 Agent 保留 None。
        stage_timeout = grading_timeout = CORSI_MAX_TIMEOUT_SECONDS
        search_time = None
    else:
        stage_timeout = remaining
        grading_timeout = GRADING_TIMEOUT_SECONDS
        # 搜索结束后为最终 Test 预留时间。
        search_time = remaining - min(AUDIT_RESERVE_SECONDS, remaining * AUDIT_RESERVE_FRACTION)

    def agent(role):
        return dict(module="orchestrator.operators", name="PerformanceOptimizer", config=dict(
            agent=dict(backend="command", command=sys.executable,
                       env=["CODEX_HOME", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "PYTHONPATH"],
                       args=["-m", "agent", str(output / "chat" / "{session_id}"),
                             role, "{prompt_file}", task.inputs["constraints"]]),
            max_product_bytes=MAX_PRODUCT_BYTES, timeout=stage_timeout,
            objective=task_context,
        ))

    operators = dict(
        select={"use": "greedy_best"}, filter={"use": "resource_guard"},
        rollout=dict(module="orchestrator.operators", name="ProfileRollout",
                     config=dict(sample_size=1, exploration_fraction=0, success_threshold=1)),
        diagnose=dict(module="orchestrator.operators", name="PerformanceDiagnoser",
                      config=dict(objective=task_context,
                                  archive_root=str(output / "chat"),
                                  user_prompt=task.inputs["constraints"], timeout=remaining)),
        optimize=agent("performance_optimize"),
        gate=dict(module="orchestrator.operators", name="PerformanceGate", config=dict(strict=True)),
    )
    benchmark = dict(task=task.inputs, evaluation=evaluation,
                     hf_reference=str(output / "baseline_hf" / "reference.json"),
                     evidence_root=str(output / "benchmark"))
    recipe = dict(
        schema_version=1, name="hf-mfu-performance",
        target=dict(source=str(output / "source"), include=["**"],
                    exclude=["**/.git", "**/.git/**", "**/__pycache__/**", "**/*.pyc"],
                    adapter=dict(module="benchmark", name="PerformanceTarget",
                                 config=dict(command=[os.environ.get("HF_MFU_ADAPTER_PYTHON") or "python3", "adapter.py"]))),
        scope=dict(editable=["adapter.py", "train_candidate.py", "model_candidate.py", "recipe.json",
                             "hyper_parallel/**", "recipes/**"],
                   readonly=["adapter_contract.py", "context/**", ".agent/**"], no_access=[]),
        orchestrator=dict(use="hf_mfu_performance", config=dict(target_mfu_percent=task.target_mfu_percent),
                          operators=operators),
        experience=dict(operator={"use": "facts_only"}),
        loop=dict(max_retries=0, stage_timeout=stage_timeout, total_timeout=search_time),
        evaluation=dict(benchmark=dict(module="benchmark", name="PerformanceBenchmark", config=benchmark),
                        primary_metric="mfu_percent", execution_timeout=stage_timeout,
                        grading_timeout=grading_timeout,
                        total_timeout=remaining, recovery=dict(max_retries=0)),
    )
    BUILTINS.setdefault("hf_mfu_performance", "orchestrator")
    return normalize_recipe(recipe, base_dir=output, components=False)
