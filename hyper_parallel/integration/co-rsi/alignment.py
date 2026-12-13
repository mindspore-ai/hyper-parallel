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

"""直接调用 Codex 完成 S0–S3，并校验交付文件。"""

import os
import shutil
import signal
import subprocess
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from corsi.adapters.workers.agentic.cli import completion
from corsi.substrate.configuration import integer, number
from corsi.substrate.json_io import load_json_strict
from corsi.substrate.storage._archive_storage import open_regular, read_regular

from task import DEFAULT_TIMEOUT, OptimizationTask

PRODUCTS = "hf_mfu_artifacts"


def prepare_alignment(task: OptimizationTask, prompt: str, started: float) -> tuple[Path, dict]:
    """在独立副本中执行一次精度准备，返回通过校验的源码。"""
    directory = task.output / "prec"
    workspace = directory / "source"
    # 新任务的精度结果必须由本次调用生成，不能沿用源码里的旧交付。
    excluded = shutil.ignore_patterns(".git", "__pycache__", "*.pyc", PRODUCTS)
    shutil.copytree(task.source_root, workspace, symlinks=True, ignore=excluded)
    remaining = task.remaining(started)
    timeout = DEFAULT_TIMEOUT if remaining is None else remaining
    try:
        _run_codex(workspace, prompt, timeout)
        plan = _validate_delivery(workspace)
    finally:
        # 阶段交付归档在 prec 根目录，性能快照保留适配器所需的相对路径。
        for name in ("adapter.py", "plan.json", "stages.json", "BLOCKED.md"):
            path = workspace / PRODUCTS / name
            if path.is_file() and not path.is_symlink():
                shutil.copy2(path, directory / name)
    return workspace, plan


def _run_codex(workspace: Path, prompt: str, timeout: float) -> None:
    # 复用同一 Codex 入口保存实际提示词，避免两阶段的归档格式不一致。
    wrapper = Path(__file__).with_name("codex_cli.py")
    directory = workspace.parent
    command = [
        str(wrapper), str(directory / "prompts"), str(uuid4()), "prepare",
        "exec", "--json", "--sandbox", "workspace-write", "--skip-git-repo-check",
        "--config", 'approval_policy="never"', "-",
    ]
    chat = directory / "chat.jsonl"
    with chat.open("wb") as log, (directory / "stderr.log").open("wb") as errors, subprocess.Popen(
        command, cwd=workspace, stdin=subprocess.PIPE, stdout=log, stderr=errors, start_new_session=True,
    ) as agent:
        try:
            agent.communicate(prompt.encode("utf-8"), timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            # 停止 wrapper 和同组的 Codex、训练子进程。
            with suppress(ProcessLookupError):
                os.killpg(agent.pid, signal.SIGKILL)
            agent.wait()
            raise
    with chat.open(encoding="utf-8", errors="replace") as log:
        if not completion("codex", agent.returncode, log):
            raise ValueError(f"Codex precision preparation failed: {chat}")

def _validate_delivery(workspace: Path) -> dict:
    products = workspace / PRODUCTS
    if (products / "BLOCKED.md").exists():
        raise ValueError(f"Precision preparation blocked: {products / 'BLOCKED.md'}")

    with open_regular(workspace, f"{PRODUCTS}/adapter.py") as adapter:
        if not adapter.read(1):
            raise ValueError("Empty precision deliverable: adapter.py")
    plan = load_json_strict(read_regular(workspace, f"{PRODUCTS}/plan.json"))
    hardware, policy = plan.get("hardware", {}), plan.get("policy", {})
    if hardware.get("unit") != "dense_tflops_per_die":
        raise ValueError("Invalid peak unit")
    number(hardware.get("peak_tflops_per_device"), "hardware.peak_tflops_per_device")
    integer(policy.get("final_steps"), "policy.final_steps", 10)
    integer(policy.get("profile_steps"), "policy.profile_steps", 2)
    for name in ("loss_rtol", "grad_norm_rtol"):
        number(policy.get(name), f"policy.{name}", inclusive=True)
    if policy.get("forbid_eager") is not True:
        raise ValueError("policy.forbid_eager must be true")

    stages = load_json_strict(read_regular(workspace, f"{PRODUCTS}/stages.json"))
    primary_reports = set()
    for stage in ("S0", "S1", "S2", "S3"):
        entry = stages.get(stage, {})
        artifacts = entry.get("artifacts")
        if entry.get("status") != "PASS" or not isinstance(artifacts, list) or not artifacts:
            raise ValueError(f"{stage} evidence is missing or failed")
        primary = artifacts[0]
        if not isinstance(primary, str) or primary in primary_reports:
            raise ValueError(f"{stage} must name a distinct primary report")
        primary_reports.add(primary)
        for path in artifacts:
            with open_regular(workspace, path) as evidence:
                if not evidence.read(1):
                    raise ValueError(f"{stage} contains empty evidence: {path}")
    return plan
