# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Select the optional HyperParallel A3 routing extension."""

import importlib
import importlib.util
import os
import sysconfig
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import torch


@lru_cache(maxsize=1)
def _load_extension() -> ModuleType | None:
    name = f"{__package__}._moonep_plan"
    payload = os.environ.get("HYPER_PARALLEL_NATIVE_OUTPUT_ROOT")
    if payload:
        component = Path(payload) / "distributed" / "expert_parallel" / "moonep" / "routing"
        path = component / f"_moonep_plan{sysconfig.get_config_var('EXT_SUFFIX')}"
        if path.is_file():
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load MoonEP routing extension from {path}")
            extension = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(extension)
            return extension
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        return None


@lru_cache(maxsize=None)
def native_plan_for(device: torch.device, ranks: int, experts: int, capacity: int) -> tuple[ModuleType, int] | None:
    """Return the A3 extension when the device and routing tables are supported."""
    if device.type != "npu":
        return None
    index = device.index if device.index is not None else torch.npu.current_device()
    if not any(soc in torch.npu.get_device_name(index).lower() for soc in ("910_93", "910c")):
        return None
    extension = _load_extension()
    if extension is None:
        return None
    with torch.npu.device(index):
        ub_bytes = extension.a3_ub_bytes(index)
    if ub_bytes > 0 and extension.moonep_supported(ranks, experts, capacity, ub_bytes):
        return extension, ub_bytes
    return None
