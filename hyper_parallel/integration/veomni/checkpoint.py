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
"""Translate local Hyper optimizer rectangles into VeOmni's Torch DCP plans."""

from dataclasses import replace
from typing import Any

import torch
from torch.distributed.checkpoint._nested_dict import flatten_state_dict
from torch.distributed.checkpoint.default_planner import create_default_local_load_plan
from torch.distributed.checkpoint.metadata import ChunkStorageMetadata, MetadataIndex, TensorStorageMetadata
from torch.distributed.checkpoint.planner import LoadPlan, SavePlan, WriteItemType
from torch.distributed.checkpoint.planner_helpers import create_read_items_for_chunk_list

from hyper_parallel.core.distributed_checkpoint.metadata import CHUNK_INFO, FlatChunkInfo

_LAYOUTS = "_hp_local_optimizer_layouts"


def optimizer_save_state(state: dict) -> dict:
    """Carry geometry separately because asynchronous CPU staging drops tensor attributes."""
    tensors, _ = flatten_state_dict({"optimizer": state})
    layouts = {}
    for key, tensor in tensors.items():
        info = getattr(tensor, CHUNK_INFO, None)
        if isinstance(info, FlatChunkInfo):
            layouts[key] = info
    return {**state, _LAYOUTS: layouts}


def _chunks(info: FlatChunkInfo) -> list[ChunkStorageMetadata]:
    """Convert local optimizer intervals to DCP chunks in global tensor coordinates."""
    return [ChunkStorageMetadata(torch.Size(c.offsets), torch.Size(c.sizes)) for c in info.chunks]


def build_planner_bindings(checkpoint: Any) -> list:
    """Keep VeOmni's normal model, metadata, storage and distributed plan handling."""
    # The planner classes are VeOmni's only extension points for its DCP slots.
    # pylint: disable=protected-access
    native_save = checkpoint._ExtraParallelSavePlanner
    native_load = checkpoint._ModelStrictLoadPlanner

    class SavePlanner(native_save):
        """Save one local tensor as one or more global rectangles."""

        def set_up_planner(
            self, state_dict: dict, storage_meta: Any = None, is_coordinator: bool = False
        ) -> None:
            """Remove the transient per-rank layouts before flattening the checkpoint."""
            optimizer = state_dict.get("optimizer", {})
            self.layouts = {}
            if _LAYOUTS in optimizer:
                optimizer = dict(optimizer)
                self.layouts = optimizer.pop(_LAYOUTS)
                state_dict = {**state_dict, "optimizer": optimizer}
            super().set_up_planner(state_dict, storage_meta=storage_meta, is_coordinator=is_coordinator)

        def create_local_plan(self) -> SavePlan:
            """Convert ordinary local write requests to globally indexed shards."""
            plan = super().create_local_plan()
            if not self.layouts:
                return plan
            items = []
            for item in plan.items:
                key = item.index.fqn
                info = self.layouts.get(key)
                if info is None:
                    items.append(item)
                    continue
                for chunk in _chunks(info):
                    data = replace(item.tensor_data, chunk=chunk, size=torch.Size(info.global_shape))
                    index = MetadataIndex(key, chunk.offsets)
                    items.append(replace(item, index=index, type=WriteItemType.SHARD, tensor_data=data))
            return replace(plan, items=items)

        def lookup_object(self, index: MetadataIndex) -> Any:
            """Resolve a write by global offset even if DCP reordered its chunks."""
            info = self.layouts.get(index.fqn)
            if info is None:
                return super().lookup_object(index)
            return info.view(self.state_dict[index.fqn], tuple(index.offset))

    class LoadPlanner(native_load):
        """Read the rectangles owned by the current optimizer, independently of writer rank."""

        def _create_read_plan(self) -> LoadPlan:
            """Plan strict reads for sharded optimizer state and delegate other loads to VeOmni."""
            if "optimizer._hp_replica_state.version" not in self.state_dict:
                return super()._create_read_plan()
            # Native sparse loads permit missing tensors. Hyper provides explicit
            # initialization flags and storage even for never-stepped parameters.
            plain = {}
            reads = []
            for key, value in self.state_dict.items():
                info = getattr(value, CHUNK_INFO, None)
                if not isinstance(info, FlatChunkInfo):
                    plain[key] = value
                    continue
                saved = self.metadata.state_dict_metadata.get(key)
                if not isinstance(saved, TensorStorageMetadata):
                    raise ValueError(f"Missing sharded optimizer tensor {key}")
                if saved.size != info.global_shape or saved.properties.dtype != value.dtype:
                    raise ValueError(f"Sharded optimizer shape or dtype differs for {key}")
                reads.extend(create_read_items_for_chunk_list(key, saved, _chunks(info)))
            plan = create_default_local_load_plan(plain, self.metadata, strict=True)
            return replace(plan, items=plan.items + reads)

        def lookup_tensor(self, index: MetadataIndex) -> torch.Tensor:
            """Expose local storage for a destination rectangle before DCP narrows it."""
            tensor = self.state_dict[index.fqn]
            info = getattr(tensor, CHUNK_INFO, None)
            if isinstance(info, FlatChunkInfo):
                return info.view(tensor, tuple(index.offset))
            return super().lookup_tensor(index)

    return [(native_save, SavePlanner), (native_load, LoadPlanner)]
