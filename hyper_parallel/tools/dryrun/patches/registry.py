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
"""Process-local patch registry separating trainer and model patches."""

from collections.abc import Callable


class _PatchState:
    """Mutable process-wide state for dry-run patch installation."""

    def __init__(self) -> None:
        self.installed = False
        self.model_patches: dict[str, Callable[[], None]] = {}
        self.installed_model_patches: set[str] = set()


_STATE = _PatchState()


def register_model_patch(name: str, installer: Callable[[], None]) -> None:
    """Register a model-specific patch for dry-run execution.

    Model-specific modules register their patches at import time so the generic
    dry-run package never imports concrete model implementations.

    Args:
        name: Unique patch identifier, e.g. ``"deepseek_v41.csa2"``.
        installer: Zero-argument callable applying the patch idempotently.
    """
    if not callable(installer):
        raise TypeError("model patch installer must be callable")
    _STATE.model_patches[name] = installer
    # Apply immediately if dry-run patches were already installed earlier in
    # this process (import order is controlled by the model plugin).
    if _STATE.installed and name not in _STATE.installed_model_patches:
        installer()
        _STATE.installed_model_patches.add(name)


def install_registered_model_patches() -> None:
    """Apply all registered model-specific patches once."""
    for name, installer in _STATE.model_patches.items():
        if name not in _STATE.installed_model_patches:
            installer()
            _STATE.installed_model_patches.add(name)


def mark_patches_installed() -> bool:
    """Mark dry-run patches installed and return whether this is the first call."""
    if _STATE.installed:
        return False
    _STATE.installed = True
    return True


def is_patches_installed() -> bool:
    """Return whether process-local dry-run patches have been installed."""
    return _STATE.installed


__all__ = [
    "install_registered_model_patches",
    "is_patches_installed",
    "mark_patches_installed",
    "register_model_patch",
]
