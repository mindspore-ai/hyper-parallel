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
"""Read static storage metadata for the shared residency IR adapter."""

from __future__ import annotations

import torch
from torch import fx
from torch.utils._pytree import tree_leaves


def node_storages(node: fx.Node) -> dict[int, int]:
    """Read storage sizes from tensor metadata without running graph operators."""
    storages = {}
    for value in tree_leaves(node.meta.get("val")):
        if isinstance(value, torch.Tensor):
            size = value.untyped_storage().nbytes()
            if not isinstance(size, int):
                raise ValueError("HyperOffload requires static sizes; use torch.compile(dynamic=False)")
            storages[value.untyped_storage()._cdata] = size  # pylint: disable=protected-access
    return storages
