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
"""Visual Encoder-DP and Encoder-CP planning and runtime APIs."""

from hyper_parallel.distributed.encoder_parallel.config import EncoderParallelConfig
from hyper_parallel.distributed.encoder_parallel.contracts import DPEncoderBalanceAdapterSpec
from hyper_parallel.distributed.encoder_parallel.dp_balance import (
    DPEncoderBalancePlan,
    DPEncoderBalanceRuntime,
    DPImageRecord,
    assign_dp_balance_buckets,
)
from hyper_parallel.distributed.encoder_parallel.runtime import build_encoder_parallel_runtime

__all__ = [
    "DPEncoderBalanceAdapterSpec",
    "DPEncoderBalancePlan",
    "DPEncoderBalanceRuntime",
    "DPImageRecord",
    "EncoderParallelConfig",
    "assign_dp_balance_buckets",
    "build_encoder_parallel_runtime",
]
