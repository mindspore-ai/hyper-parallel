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

"""Fixed evaluation and execution settings shared by the integration."""

from threading import TIMEOUT_MAX

# 精度覆盖所有训练步，性能计时跳过预热步。
SHORT_VAL_STEPS = 2
LONG_VAL_STEPS = 10
PERFORMANCE_WARMUP_STEPS = 1
PRECISION_RTOL = 0.01
PROFILE_STEPS = 2
PROFILE_WARMUP_STEPS = 2
EVALUATION_SEED = 42

# 晋级与最终审计预算。
GATE_MIN_RELATIVE_IMPROVEMENT = 0.02
AUDIT_RESERVE_SECONDS = 300
AUDIT_RESERVE_FRACTION = 0.1
GRADING_TIMEOUT_SECONDS = 60
# Co-RSI 要求单次调用超时为有限正数，仅在生成框架配置时使用。
CORSI_MAX_TIMEOUT_SECONDS = TIMEOUT_MAX

# Agent 与证据交付的大小限制。
MAX_PRODUCT_BYTES = 256 * 1024 * 1024
MAX_PROFILE_SUMMARY_BYTES = 64 * 1024
