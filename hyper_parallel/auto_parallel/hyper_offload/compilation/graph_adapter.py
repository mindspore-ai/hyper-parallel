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
"""Adapt static FX metadata to the residency IR used by eager planning."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import fx

from hyper_parallel.auto_parallel.hyper_offload.compilation.liveness import node_storages
from hyper_parallel.auto_parallel.hyper_offload.ir.trace import (
    AccessKind, ActivationTrace, StorageAccess, TraceOp,
)


@dataclass
class SavedActivation:
    """A representable forward-to-backward storage interval."""

    value: fx.Node
    placeholder: fx.Node
    last_forward: int
    first_backward: int


@dataclass
class _GraphMetadata:
    """Storage identities and ownership sets collected from both graphs."""

    values: dict
    groups: dict
    placeholders: dict
    external: set
    protected: set


@dataclass
class GraphPlanningInput:
    """Static graph planning input and bindings; construction executes no operators."""

    trace: ActivationTrace
    nodes: list[fx.Node]
    backward_start: int
    saved: dict[int, SavedActivation]
    saved_bytes: int
    host_limit_bytes: int

    @classmethod
    def build(
        cls, forward: fx.GraphModule, backward: fx.GraphModule, count: int,
        device_limit: int, host_limit: int, min_bytes: int = 0,
    ) -> GraphPlanningInput:
        """Use metadata storage identities and graph order, without profiling."""
        forward_nodes = list(forward.graph.nodes)
        backward_nodes = list(backward.graph.nodes)
        nodes = forward_nodes + backward_nodes
        outputs = list(forward_nodes[-1].args[0])
        metadata = cls._collect_metadata(forward_nodes, backward_nodes, outputs, count)
        trace = cls._build_trace(nodes, forward_nodes, outputs, count, metadata, device_limit)
        first_backward_op = next(
            index for index, node in enumerate(nodes[len(forward_nodes):], start=len(forward_nodes))
            if node.op not in ("placeholder", "get_attr")
        )
        bindings = cls._bind_saved_activations(
            trace, metadata.groups, metadata.placeholders, metadata.protected, len(forward_nodes), min_bytes,
        )
        cls._canonicalize_saved_accesses(trace, bindings, metadata.protected, metadata.external)
        trace.backward_start_op = first_backward_op
        return cls(trace, nodes, len(forward_nodes), bindings, cls._saved_bytes(metadata.groups), host_limit)

    @staticmethod
    def _collect_metadata(forward_nodes, backward_nodes, outputs, count):
        """Collect storage identities and identify externally owned storages."""
        nodes = forward_nodes + backward_nodes
        metadata = {node: node_storages(node) for node in nodes}
        placeholders = {node.name: node for node in backward_nodes if node.op == "placeholder"}
        groups, remap = {}, {}
        for node in outputs[count:]:
            if not isinstance(node, fx.Node) or not isinstance(node.meta.get("val"), torch.Tensor):
                continue
            key = next(iter(metadata[node]))
            groups.setdefault(key, []).append(node)
            saved = placeholders.get(node.name)
            if saved is not None:
                for backward_key in metadata[saved]:
                    remap[backward_key] = key
        metadata = {
            node: {remap.get(key, key): size for key, size in values.items()}
            for node, values in metadata.items()
        }
        external = set()
        for node in forward_nodes:
            if node.op in ("placeholder", "get_attr"):
                external.update(metadata[node])
        protected = set(external)
        for node in outputs[:count]:
            if isinstance(node, fx.Node):
                protected.update(metadata[node])
        return _GraphMetadata(metadata, groups, placeholders, external, protected)

    @staticmethod
    def _saved_bytes(groups):
        """Count saved storage bytes before applying eligibility restrictions."""
        return sum(node_storages(entries[0])[key] for key, entries in groups.items())

    @staticmethod
    def _build_trace(nodes, forward_nodes, outputs, count, metadata, device_limit):
        """Translate FX node reads and writes into shared planner accesses."""
        trace = ActivationTrace(memory_limit_bytes=device_limit)
        for index, node in enumerate(nodes):
            GraphPlanningInput._trace_node(
                trace, index, node, node is forward_nodes[-1], outputs, count, metadata,
            )
        return trace

    @staticmethod
    def _trace_node(trace, index, node, is_forward_output, outputs, count, metadata):
        """Record one node's input and output storage accesses."""
        op = TraceOp(getattr(node.target, "__name__", str(node.target)))
        trace.ops.append(op)
        if node.op in ("placeholder", "get_attr"):
            return
        sources = node.all_input_nodes
        if is_forward_output:
            # Returning a saved activation is ownership transfer, not a
            # device read. Otherwise every gap would start at graph exit.
            sources = [entry for entry in outputs[:count] if isinstance(entry, fx.Node)]
        for key in {key for source in sources for key in metadata.values[source]} - metadata.external:
            op.accesses.append(StorageAccess(index, key, AccessKind.READ))
        for key, size in metadata.values[node].items():
            if key not in metadata.external:
                trace.storage_sizes[key] = size
                # Match eager's conservative snapshot barriers for alias
                # outputs as well as fresh allocations.
                op.accesses.append(StorageAccess(index, key, AccessKind.WRITE))
        for source in sources:
            for key, size in metadata.values[source].items():
                if key not in metadata.external:
                    trace.storage_sizes[key] = size

    @staticmethod
    def _bind_saved_activations(trace, groups, placeholders, protected, forward_count, min_bytes):
        """Select saved tensors with a single representable FX lifetime."""
        bindings = {}
        for key, entries in groups.items():
            binding = GraphPlanningInput._saved_activation(
                trace, key, entries, placeholders, protected, forward_count, min_bytes,
            )
            if binding is not None:
                bindings[key] = binding
                trace.preferred_eviction_gaps.append((key, binding.last_forward, binding.first_backward))
        return bindings

    @staticmethod
    def _saved_activation(trace, key, entries, placeholders, protected, forward_count, min_bytes):
        """Return a binding when one output has a simple cross-graph lifetime."""
        unique_entries = list(dict.fromkeys(entries))
        if key in protected or len(unique_entries) != 1:
            return None
        value = unique_entries[0]
        tensor = value.meta["val"]
        saved = placeholders.get(value.name)
        if (saved is None or not saved.users or not tensor.is_contiguous()
                or tensor.storage_offset() != 0 or trace.storage_sizes.get(key, 0) < min_bytes):
            return None
        accesses = GraphPlanningInput._storage_access_positions(trace, key)
        left = max((index for index in accesses if index < forward_count), default=None)
        right = min((index for index in accesses if index >= forward_count), default=None)
        if left is None or right is None:
            return None
        return SavedActivation(value, saved, left, right)

    @staticmethod
    def _storage_access_positions(trace, key):
        """Collect operation positions that access one saved storage."""
        positions = []
        for index, op in enumerate(trace.ops):
            for access in op.accesses:
                if access.storage_id == key:
                    positions.append(index)
        return positions

    @staticmethod
    def _canonicalize_saved_accesses(trace, bindings, protected, external):
        """Limit eligible storage to the interval that FX can lower."""
        # The common planner may consider every trace gap. FX can only lower
        # storages saved by AOTAutograd, across the forward/backward boundary.
        # Keep all other storages resident, and represent each eligible saved
        # storage with one canonical interval for the shared planner.
        trace.retained_sids = (set(trace.storage_sizes) - set(bindings)) | (protected - external)
        for key, binding in bindings.items():
            for op in trace.ops:
                op.accesses = [access for access in op.accesses if access.storage_id != key]
            trace.ops[binding.last_forward].accesses.append(
                StorageAccess(binding.last_forward, key, AccessKind.WRITE)
            )
            trace.ops[binding.first_backward].accesses.append(
                StorageAccess(binding.first_backward, key, AccessKind.READ)
            )
            # Keep the source write and first backward read as the only
            # planner-visible accesses for this FX-managed saved storage.
