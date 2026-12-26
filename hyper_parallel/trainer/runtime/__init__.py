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
"""Lazy runtime exports keep component monitoring independent of Trainer setup."""

from importlib import import_module
from typing import Any

# pylint: disable=undefined-all-variable
__all__ = [
    "all_gather",
    "all_reduce",
    "count_loss_token",
    "mean_global_loss",
]

_EXPORT_MODULES = {
    "all_gather": "distributed",
    "all_reduce": "distributed",
    "count_loss_token": "loss_aggregation",
    "mean_global_loss": "metrics",
}


def __getattr__(name: str) -> Any:  # pylint: disable=invalid-name  # Python module protocol.
    """Load a public helper only when explicitly requested."""
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_EXPORT_MODULES[name]}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:  # pylint: disable=invalid-name  # Python module protocol.
    """Include lazy helpers in interactive discovery."""
    return sorted(set(globals()) | set(__all__))
