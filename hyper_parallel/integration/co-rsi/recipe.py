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

"""Build the Co-RSI recipe and its benchmark inputs."""

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from benchmark.settings import BenchmarkConfig, execution_profiles
from task import DEFAULT_TIMEOUT, OptimizationTask
from util import render_prompt

if TYPE_CHECKING:
    from corsi.kernel.recipe import ResolvedRecipe


@dataclass(frozen=True)
class PerformanceRecipe:
    """Build the Co-RSI recipe for a validated precision delivery."""

    task: OptimizationTask
    inputs: dict
    evaluation: dict
    run_dir: Path
    remaining: float | None

    def to_dict(self) -> dict:
        timeout = DEFAULT_TIMEOUT if self.remaining is None else self.remaining
        # A task without an MFU target still needs a final Test after search.
        search_time = self.remaining
        if self.remaining is not None and self.task.target_mfu_percent is None:
            search_time -= min(300, self.remaining / 10)
        config = BenchmarkConfig(
            task=self.inputs,
            hf_reference=str(self.task.output / "baseline_hf" / "reference.json"),
            evaluation=self.evaluation,
            executions=execution_profiles(self.evaluation),
            evidence_root=str(self.run_dir.parent / "benchmark"),
        )
        return {
            "schema_version": 1,
            "name": "hf-mfu-performance",
            "target": {
                "source": str(self.task.output / "source"),
                "include": ["**"],
                "exclude": ["**/.git", "**/.git/**", "**/__pycache__/**", "**/*.pyc"],
                "adapter": {
                    "module": "benchmark.runner",
                    "name": "PerformanceTarget",
                    "config": {
                        "command": [os.environ.get("HF_MFU_ADAPTER_PYTHON") or "python3"],
                    },
                },
            },
            "scope": {
                "editable": ["adapter.py", "hyper_parallel/**", "recipes/**", "reports/**"],
                "readonly": ["context/**", ".agent/**"],
                "no_access": [],
            },
            "orchestrator": {
                "use": "hf_mfu_performance",
                "config": {"target_mfu_percent": self.task.target_mfu_percent},
                "operators": {
                    "select": {"use": "greedy_best"},
                    "rollout": {
                        "module": "orchestrator.rollout",
                        "name": "ProfileRollout",
                        "config": {"sample_size": 1, "exploration_fraction": 0, "success_threshold": 1},
                    },
                    "diagnose": self._agent_operator(
                        "performance_diagnose", "artifact_agent_diagnoser", "performance_diagnose.md", timeout,
                    ),
                    "optimize": self._agent_operator(
                        "performance_optimize", "artifact_agent", "performance_optimize.md", timeout,
                    ),
                    "filter": {"use": "resource_guard"},
                    "gate": {
                        "module": "orchestrator.gate",
                        "name": "PerformanceGate",
                        "config": {"noise_fraction": 0.02},
                    },
                },
            },
            "experience": {"operator": {"use": "facts_only"}},
            "loop": {"max_retries": 0, "stage_timeout": timeout, "total_timeout": search_time},
            "evaluation": {
                "benchmark": {"module": "benchmark", "name": "PerformanceBenchmark", "config": config},
                "primary_metric": "mfu_percent",
                "execution_timeout": timeout,
                "grading_timeout": 60,
                "total_timeout": timeout,
                "recovery": {"max_retries": 0},
            },
        }

    def _agent_operator(self, role: str, operator: str, template: str, timeout: float) -> dict:
        return {
            "use": operator,
            "config": {
                "agent": {
                    "backend": "command",
                    "env": ["CODEX_HOME", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "PYTHONPATH"],
                    "command": sys.executable,
                    "args": ["-m", "agent", str(self.task.output / "chat"),
                             "{session_id}", role, "{prompt_file}"],
                },
                "max_product_bytes": 268435456,
                "timeout": timeout,
                "objective": render_prompt(template, task=self.task.prompt_context(self.inputs)),
            },
        }

    def resolve(self) -> "ResolvedRecipe":
        from corsi.kernel.recipe import normalize_recipe
        from library.common.orchestrators import BUILTINS

        BUILTINS.setdefault("hf_mfu_performance", "orchestrator")
        return normalize_recipe(self.to_dict(), base_dir=self.task.output, components=False)
