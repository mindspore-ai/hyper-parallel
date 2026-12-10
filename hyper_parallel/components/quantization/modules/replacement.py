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
"""Legacy policy-based replacement factory for Dense Linear modules."""

from collections.abc import Mapping
from typing import Any

from torch import nn

from hyper_parallel.components.modules.linear import LowPrecisionLinear
from hyper_parallel.components.modules.linear.linear_family import replace_linear_with_policy
from hyper_parallel.models.replacement import module_replacement


@module_replacement
def replace_linear(
    *,
    module: nn.Module,
    module_fqn: str,
    context: Mapping[str, Any],
) -> LowPrecisionLinear:
    """Replace one exact Dense Linear using its resolved low-precision policy."""

    return replace_linear_with_policy(
        module=module,
        module_fqn=module_fqn,
        context=context,
        scheme=context.get("low_precision"),
    )


replace_linear.uses_quantization = True

__all__ = ["replace_linear"]
