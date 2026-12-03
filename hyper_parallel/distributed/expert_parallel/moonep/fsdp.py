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
"""One expert backward contribution retained until pre-reduce."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class _GradientDelivery:
    """Own one backward's home contribution, remote exchange and producer fence."""

    home: tuple[torch.Tensor, torch.Tensor] | None
    remote: Any
    ready: Any


def publish_parameter_gradient_delivery(
    executor: Any,
    home: tuple[torch.Tensor, torch.Tensor] | None,
    remote: Any = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Deliver the home gradient pair through FSDP or directly to autograd.

    Args:
        executor: Binding borrowing the original parameter owner.
        home: Local home gradient contribution, or None for already accumulated gradients.
        remote: In-flight replica gradient packet, if any.

    Returns:
        The standalone autograd pair, or two None values when FSDP owns delivery.
    """
    extension = getattr(executor, "gradient_owner", None)
    if extension is not None:
        extension.publish_expert_gradients(home, remote)
        return None, None
    return home
