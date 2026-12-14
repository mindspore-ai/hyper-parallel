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

"""Delivery records and file changes saved in agent session archives."""

from typing import Literal, NotRequired, TypedDict


OPTIMIZATION_REPORT = "reports/optimization.json"


class OptimizationReport(TypedDict):
    change: str
    mechanism: str


class AgentFileChange(TypedDict):
    path: str
    operation: Literal["add", "delete", "modify"]
    artifact: NotRequired[str]


class AgentDelivery(TypedDict):
    session_id: str
    role: str
    exit_code: int
    files: list[AgentFileChange]
    required_outputs: list[str]
    validation_errors: list[str]
    optimization: NotRequired[OptimizationReport]
