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
"""hyper-offload: Asynchronous activation offloading for PyTorch.

Reduces Device memory usage by streaming intermediate activations to
pinned CPU memory during training, with an automatic prefetch
schedule to hide transfer latency.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

# Ensure ``torch.accelerator`` is available (monkey-patch for PyTorch < 2.6).
# This must be imported before any module that references ``torch.accelerator``.
from . import _patch_accelerator

from .api.config import OffloadConfig
from .api.opaque import skip_offload
from .api.session import OffloadSession

if TYPE_CHECKING:
    from .compilation import HyperOffloadPass, OffloadBackend

__all__ = [
    "HyperOffloadPass",
    "OffloadBackend",
    "OffloadConfig",
    "OffloadSession",
    "skip_offload",
]


def __getattr__(name: str) -> Any:  # pylint: disable=invalid-name  # Python module protocol.
    """Load compilation support only when its public API is requested."""
    if name in {"HyperOffloadPass", "OffloadBackend"}:
        module = import_module(f"{__name__}.compilation")
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
