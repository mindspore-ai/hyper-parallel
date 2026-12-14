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

"""Read and verify the adapter evidence for one execution."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from corsi.contracts.benchmark import ExecutionResult, Task
from corsi.substrate.storage._archive_storage import artifact_digest, read_regular

from util import checked_type, json_object, require

_EXECUTION_ID = re.compile(r"evaluation:(?P<execution_hash>[0-9a-f]{64})")


@dataclass(frozen=True)
class TrialEvidence:
    """已核对请求和文件摘要的一次执行证据。"""

    directory: Path
    documents: dict[str, bytes]
    record: dict
    files: set[str]


def read_evidence(task: Task, result: ExecutionResult) -> TrialEvidence:
    """核对归档请求与执行标识，并验证产物清单中的摘要。"""
    execution_id = result["payload"]["execution_id"]
    match = _EXECUTION_ID.fullmatch(execution_id) if isinstance(execution_id, str) else None
    if match is None:
        raise ValueError("Invalid managed execution ID")
    inputs = task.public_input
    directory = Path(inputs["evidence_root"]) / match["execution_hash"]
    execution = inputs["execution"]
    names = ["evidence.json", "request.json"]
    if not execution["profile"]:
        names.append("precision.json")
    documents = {name: read_regular(directory, name) for name in names}
    data = json_object(documents["evidence.json"], "evidence.json")
    require((data.get("split"), data.get("execution_id"), data.get("snapshot_id"))
            == (task.split, execution_id, result["snapshot_id"]), "Trial identity mismatch")
    require(data.get("verification", False) == inputs.get("verification", False), "Verification mode mismatch")
    files = _verify_artifacts(directory, documents, data.get("artifacts"))
    request = json_object(documents["request.json"], "request.json")
    require(request.get("snapshot_id") == result["snapshot_id"], "Archived request differs: snapshot_id")
    for name in ("task_id", "content_id", "repetition", "seed", "public_input", "execution_input"):
        require(name in request and request[name] == getattr(task, name), f"Archived request differs: {name}")
    return TrialEvidence(directory, documents, data, files)


def _verify_artifacts(directory: Path, documents: dict[str, bytes], artifacts: object) -> set[str]:
    files = set()
    for artifact in checked_type(artifacts, list, "evidence.artifacts"):
        name = checked_type(artifact, dict, "evidence artifact").get("path")
        require(isinstance(name, str) and name and name not in files, "Invalid or duplicate artifact path")
        raw = documents.get(name)
        actual = hashlib.sha256(raw).hexdigest() if raw is not None else artifact_digest(directory, name)
        require(actual == artifact.get("sha256"), f"Artifact digest changed: {name}")
        files.add(name)
    require((documents.keys() - {"evidence.json"}) <= files, "Missing request or precision report in manifest")
    return files
