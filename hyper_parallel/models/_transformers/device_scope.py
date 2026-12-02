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
"""Scoped construction placement without changing other model builds."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterator

import torch


_CONSTRUCTION_DEVICE: ContextVar[torch.device | None] = ContextVar("hyper_model_device", default=None)


def get_construction_device() -> torch.device | None:
    """Return this constructor's placement override, or None for Hyper defaults."""
    return _CONSTRUCTION_DEVICE.get()


@contextmanager
def construction_device(device: torch.device) -> Iterator[None]:
    """Scope a model build's placement and restore it on success or failure.

    Args:
        device: Device for this build, independent of global accelerator selection.

    Yields:
        An active constructor-local placement scope.
    """
    token = _CONSTRUCTION_DEVICE.set(device)
    try:
        yield
    finally:
        _CONSTRUCTION_DEVICE.reset(token)
