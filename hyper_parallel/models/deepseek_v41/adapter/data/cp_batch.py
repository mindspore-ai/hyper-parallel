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
"""Compatibility exports for the shared packed-attention CPU batch runtime."""

from hyper_parallel.data.batching.cp_batch import (
    CPPlannedDataLoader,
    CPPlannedGetBatch,
    PreparedCPBatch,
    build_cp_planned_text_batch,
)

__all__ = [
    "CPPlannedDataLoader",
    "CPPlannedGetBatch",
    "PreparedCPBatch",
    "build_cp_planned_text_batch",
]
