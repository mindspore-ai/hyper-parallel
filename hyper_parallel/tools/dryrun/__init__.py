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
"""Public entry points for model-independent logical memory dry-run.

Keep this package lazy-loaded: ``core/`` modules import
``hyper_parallel.tools.dryrun.simulation`` at import time, so eager imports of
runner/runtime modules here would introduce circular imports.
"""

from importlib import import_module
from typing import Any

__all__ = [
    "DryRunBatchMocker",
    "DryRunConfig",
    "DryRunOpRegistry",
    "DryRunRuntime",
    "HyperModelsDryRunRunner",
    "LogicalMemoryTracker",
    "format_memory_summary",
    "get_dryrun_op_registry",
    "install_dryrun_patches",
    "install_moe_replay",
    "install_trainer_patches",
    "register_builtin_fake_ops",
    "register_fake_op",
    "register_model_patch",
    "run_dry_run",
    "write_memory_snapshot",
]

_EXPORTS = {
    "DryRunBatchMocker": ("data_adapter", "DryRunBatchMocker"),
    "DryRunConfig": ("config", "DryRunConfig"),
    "DryRunOpRegistry": ("ops.registry", "DryRunOpRegistry"),
    "DryRunRuntime": ("runtime", "DryRunRuntime"),
    "HyperModelsDryRunRunner": ("runner", "HyperModelsDryRunRunner"),
    "LogicalMemoryTracker": ("memory_tracker", "LogicalMemoryTracker"),
    "format_memory_summary": ("memory_tracker", "format_memory_summary"),
    "get_dryrun_op_registry": ("ops.registry", "get_dryrun_op_registry"),
    "install_dryrun_patches": ("patches", "install_dryrun_patches"),
    "install_moe_replay": ("patches.models.moe", "install_moe_replay"),
    "install_trainer_patches": ("patches.trainer", "install_trainer_patches"),
    "register_builtin_fake_ops": ("ops.fake_kernels", "register_builtin_fake_ops"),
    "register_fake_op": ("ops.registry", "register_fake_op"),
    "register_model_patch": ("patches.registry", "register_model_patch"),
    "run_dry_run": ("entry", "run_dry_run"),
    "write_memory_snapshot": ("memory_tracker", "write_memory_snapshot"),
}


def __getattr__(name: str) -> Any:
    """Load a public dry-run symbol without importing heavy submodules eagerly."""
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    value = getattr(import_module(f"{__name__}.{module_name}"), attribute)
    globals()[name] = value
    return value
