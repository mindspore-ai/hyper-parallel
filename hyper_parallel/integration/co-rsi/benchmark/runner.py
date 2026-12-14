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

"""Execute snapshot tasks and preserve their process evidence."""

import hashlib
import json
import os
import time
from pathlib import Path
from uuid import uuid4

from corsi.adapters.targets.command import LocalCommandTarget
from corsi.contracts.benchmark import AdapterError, Task
from corsi.substrate.json_io import write_json_atomic
from corsi.substrate.storage._archive_storage import read_regular



class PerformanceTarget(LocalCommandTarget):
    """Execute a snapshot-local entry point and archive its process receipt."""

    def run_candidate(self, candidate, snapshot_id, task, *, timeout):
        workspace = Path(candidate)
        path = workspace / "adapter.py"
        try:
            digest = hashlib.sha256(read_regular(workspace, path.name)).hexdigest()
        except (OSError, ValueError) as error:
            raise AdapterError(str(error), retryable=False, facts={"snapshot_id": snapshot_id}) from error
        target = LocalCommandTarget(self.directory, {"command": [*self.config["command"], str(path)]})
        started = time.monotonic()
        result = target.run_candidate(candidate, snapshot_id, task, timeout=timeout)
        elapsed = time.monotonic() - started

        # 进程日志单独归档，评分需要的数据由执行端直接写入结构化收据。
        execution_id = os.environ.get("CORSI_EXECUTION_ID")
        receipt = dict(adapter_sha256=digest, execution_id=execution_id, elapsed_seconds=elapsed)
        relative = f"target-outputs/{uuid4().hex}-receipt.json"
        receipt_path = self.directory / relative
        write_json_atomic(receipt_path, receipt)
        reference = dict(path=relative, sha256=hashlib.sha256(receipt_path.read_bytes()).hexdigest())
        result["artifacts"].append(reference)
        result["result_artifacts"] = {"adapter-receipt": reference}

        failure = reported_failure(result["output"], execution_id)
        if result["status"] != "completed" or failure is not None:
            raise AdapterError(failure or "Adapter exited unsuccessfully without a structured error",
                               retryable=False, facts={
                                   **receipt, "snapshot_id": snapshot_id, "split": task.split,
                                   "artifacts": result["artifacts"],
                               })
        return result


def reported_failure(payload: str, execution_id: str | None) -> str | None:
    """从 adapter 的标准输出协议读取本次执行的失败原因。"""
    try:
        response = json.loads(payload)
    except ValueError:
        return None
    if execution_id is None or not isinstance(response, dict) or response.get("execution_id") != execution_id:
        return None
    error = response.get("error")
    if isinstance(error, str) and error.strip():
        return error.strip()[:800]
    return None
