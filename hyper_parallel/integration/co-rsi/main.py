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

"""先准备精度交付，再运行 Co-RSI 性能搜索。"""

import os
import shutil
import time
from pathlib import Path
from string import Template

import yaml

from corsi.kernel.recipe import ResolvedRecipe, normalize_recipe
from corsi.run.run_format import create_run
from corsi.substrate.storage.snapshot_store import FileRules, SnapshotStore
from library.common.orchestrators import BUILTINS

from alignment import PRODUCTS, prepare_alignment
from benchmark import EVIDENCE_PATH
from task import DEFAULT_TIMEOUT, OptimizationTask
from workflow import passed

ROOT = Path(__file__).resolve().parent
TEMPLATES = ROOT / "templates"
STOP_REASONS = {"mfu_target_screened", "deadline", "attempt_limit"}


def _render(name, **values):
    return Template((TEMPLATES / name).read_text(encoding="utf-8")).substitute(values)


def _performance_recipe(task: OptimizationTask, directory: Path, source: Path, plan: dict,
                        started: float, *, retry: bool = False) -> ResolvedRecipe:
    adapter = source / PRODUCTS / "adapter.py"
    remaining = task.remaining(started)
    timeout = DEFAULT_TIMEOUT if remaining is None else remaining
    recipe = yaml.safe_load((TEMPLATES / "recipe.yaml").read_text(encoding="utf-8"))
    recipe["target"].update(source=str(source))
    python = os.environ.get("HF_MFU_ADAPTER_PYTHON") or "python3"
    recipe["target"]["adapter"]["config"] = {"command": [python, f"{PRODUCTS}/adapter.py"]}
    # 给正式 Test 留出预算，运行时的全局截止仍包含精度准备与所有重试。
    search_time = remaining - min(300, remaining / 10) if remaining is not None else None
    recipe["loop"].update(stage_timeout=timeout, total_timeout=search_time)
    evaluation = recipe["evaluation"]
    evaluation.update(execution_timeout=timeout, total_timeout=timeout)
    evaluation["benchmark"]["config"] = dict(
        task_file=task.input_paths["task_file"], adapter_file=str(adapter), plan=plan,
        timeout=timeout, evidence_root=str(directory / EVIDENCE_PATH), run_dir=str(directory),
    )
    flow = recipe["orchestrator"]
    # Val 达到目标后先做 Test，若未通过则继续使用同一个任务预算。
    flow["config"] = {"target_mfu_percent": task.target_mfu_percent, "retry": retry}
    prompts = dict(task.input_paths, plan_file=str(adapter.with_name("plan.json")))
    for role in ("diagnose", "optimize"):
        config = flow["operators"][role]["config"]
        config.update(timeout=timeout, objective=_render(f"{role}.md", **prompts))
        config["agent"] = dict(config["agent"], command=str(ROOT / "codex_cli.py"),
                               args=[str(directory / "prompts"), "{session_id}", role])

    BUILTINS.setdefault("hf_mfu_performance", "workflow")
    return normalize_recipe(recipe, base_dir=task.output, components=False)


def main(argv: list[str] | None = None) -> int:
    """精度证据通过后才分配剩余预算给性能搜索。"""
    task = OptimizationTask.parse(argv)
    started = time.monotonic()
    task.archive()
    if task.time_budget_minutes is None:
        print("未指定时间预算，单阶段超时默认为 7 天。", flush=True)

    prompt = _render("align.md", **task.input_paths, evidence_contract=ROOT / "README.md",
                     plan_template=TEMPLATES / "plan.json")
    source, plan = prepare_alignment(task, prompt, started)

    return _search(task, source, plan, started)


def _search(task: OptimizationTask, source: Path, plan: dict, started: float) -> int:
    root = task.output / "performance"
    deadline = None if task.time_budget_minutes is None else started + task.time_budget_minutes * 60

    def expired() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    retry = 0
    while not expired():
        name = f"retry-{retry:03d}" if retry else "run"
        directory = root / name
        recipe = _performance_recipe(task, directory, source, plan, started, retry=bool(retry))
        with create_run(recipe, run_dir=directory, cancelled=expired) as run:
            result = run.run()
            selected = result.get("selected_version")
            if not selected or result["reason"] not in STOP_REASONS:
                return 1
            if passed(run.audit(selected)):
                return 0
        if expired():
            break
        # Test 只能评估已结束的 Run，继续搜索时用选中快照建立下一次 Run。
        retry += 1
        source = root / "sources" / f"retry-{retry:03d}"
        store = SnapshotStore(directory, FileRules(lambda _: True, "Test retry"), create=False)
        with store.materialize(store.load(selected)) as snapshot:
            shutil.copytree(snapshot, source)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
