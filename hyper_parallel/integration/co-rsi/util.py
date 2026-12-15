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

"""提供协议数据校验、JSON 解析和评测结果判断。"""

import json
import os
import tempfile
from pathlib import Path

from corsi.substrate.json_io import load_json_strict


def require(condition: bool, message: str) -> None:
    """条件不成立时报告具体的输入或证据错误。"""
    if not condition:
        raise ValueError(message)


def checked_type(value, expected: type, label: str):
    """校验协议字段的类型，并返回原始值。"""
    require(isinstance(value, expected), f"Invalid {label}")
    return value


def json_object(data: bytes, name: str = "output") -> dict:
    """解析严格 JSON，要求顶层为对象。"""
    return checked_type(load_json_strict(data), dict, f"JSON object in {name}")


def write_readable_json(path: Path, value: object) -> None:
    """以 UTF-8、两空格缩进和末尾换行原子保存 JSON，失败时保留旧文件。"""
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def passed(report: dict) -> bool:
    """仅当评测完整且全部计划任务有效时返回真。"""
    return bool(report.get("complete")) and report["valid"] == report["planned"]


def evaluation_failure(report: dict) -> str:
    """优先使用子任务的失败原因，缺失时回退到整次评测的说明。"""
    item = next(iter(report.get("items") or ()), {})
    reason = item.get("reason") or report.get("warning") or report.get("reason")
    return str(reason or "Evaluation failed")
