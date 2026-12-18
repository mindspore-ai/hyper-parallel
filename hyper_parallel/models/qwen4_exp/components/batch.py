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
"""Global media inputs for the Qwen4 Exp decoder's internal context split."""

from __future__ import annotations

from typing import Any

from hyper_parallel.data.batching.get_batch import OmniParallelBatch
from hyper_parallel.data.parallel import CPBatchSharder


class Qwen4ExpParallelBatch(OmniParallelBatch):
    """Defer CP slicing until the decoder has fused media and calculated global positions."""

    def __init__(self, **kwargs: Any) -> None:
        """Keep token fields and unshifted labels aligned on every CP rank."""
        super().__init__(**kwargs)
        self.cp_sharder = CPBatchSharder(self.parallel_context, token_fields=frozenset())
