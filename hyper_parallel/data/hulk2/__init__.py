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
"""Adapter for offline packed-LMDB text sources.

The reader stays external: point ``dataset.data_config.loader_target`` at its
``module.ClassName`` and make the module importable (installed, or on ``PYTHONPATH``).
"""

from hyper_parallel.data.hulk2.build_dataset import (
    DEFAULT_LOADER_TARGET,
    Hulk2PackedCollator,
    build_hulk2_packed_dataset,
    collate_hulk2_packed,
)
from hyper_parallel.data.hulk2.hulk2_dataset import IGNORE_INDEX, Hulk2PackedDataset

__all__ = [
    "DEFAULT_LOADER_TARGET",
    "Hulk2PackedCollator",
    "Hulk2PackedDataset",
    "IGNORE_INDEX",
    "build_hulk2_packed_dataset",
    "collate_hulk2_packed",
]
