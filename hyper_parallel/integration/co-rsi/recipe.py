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

from task import DEFAULT_TIMEOUT
from util import render_prompt


def performance_recipe(task, evaluation, remaining):
    output = task.output
    task_context = json.dumps(task.inputs, ensure_ascii=False, indent=2)
    timeout = DEFAULT_TIMEOUT if remaining is None else remaining
    search_time = remaining
    if remaining is not None:
        # 搜索正常结束后都要执行最终 Test。
        search_time -= min(300, remaining / 10)

    def agent(role, operator):
        return dict(use=operator, config=dict(
            agent=dict(backend="command", command=sys.executable,
                       env=["CODEX_HOME", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "PYTHONPATH"],
                       args=["-m", "agent", str(output / "chat" / "{session_id}"), role, "{prompt_file}"]),
            max_product_bytes=268435456, timeout=timeout,
            objective=render_prompt(f"{role}.md", task=task_context),
        ))

    operators = dict(
        select={"use": "greedy_best"}, filter={"use": "resource_guard"},
        rollout=dict(module="orchestrator.runtime", name="ProfileRollout",
                     config=dict(sample_size=1, exploration_fraction=0, success_threshold=1)),
        diagnose=agent("performance_diagnose", "artifact_agent_diagnoser"),
        optimize=agent("performance_optimize", "artifact_agent"),
        gate=dict(module="orchestrator.runtime", name="PerformanceGate", config=dict(strict=True)),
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
        scope=dict(editable=["adapter.py", "hyper_parallel/**", "recipes/**"],
                   readonly=["context/**", ".agent/**"], no_access=[]),
        orchestrator=dict(use="hf_mfu_performance", config=dict(target_mfu_percent=task.target_mfu_percent),
                          operators=operators),
        experience=dict(operator={"use": "facts_only"}),
        loop=dict(max_retries=0, stage_timeout=timeout, total_timeout=search_time),
        evaluation=dict(benchmark=dict(module="benchmark", name="PerformanceBenchmark", config=benchmark),
                        primary_metric="mfu_percent", execution_timeout=timeout, grading_timeout=60,
                        total_timeout=timeout, recovery=dict(max_retries=0)),
    )
    BUILTINS.setdefault("hf_mfu_performance", "orchestrator")
    return normalize_recipe(recipe, base_dir=output, components=False)
