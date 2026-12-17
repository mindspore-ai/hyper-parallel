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
"""Stable autograd-node lanes independent of worker scheduling order."""

from __future__ import annotations

from hashlib import blake2b
from threading import RLock, local
from typing import Any

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import _disable_current_modes
from torch.utils._pytree import tree_iter

from hyper_parallel.auto_parallel.hyper_offload.execution.tensor import ShadowTensor


class GraphLanes(TorchFunctionMode):
    """Bind backward work to graph edges before the native engine starts.

    Edge paths distinguish equal operators on separate branches without using
    thread IDs or process-global autograd sequence numbers. Node prehooks also
    bind nodes created by checkpoint recomputation before their execution.
    """

    def __init__(self) -> None:
        """Allocate per-pass graph identities and worker-local nesting state."""
        super().__init__()
        self._lock = RLock()
        self._local = local()
        self._nodes = {}
        self._hooks = []
        self._backwards = 0
        self._dynamic = {}
        self._started = set()
        self._opaque_nodes = set()
        self._opaque_roots = []

    def lane(self) -> tuple:
        """Return the stable graph lane executing on the calling worker."""
        node = torch._C._current_autograd_node()  # pylint: disable=protected-access
        if node is None:
            return ("forward",)
        with self._lock:
            entry = self._nodes.get(node)
            if entry is None:
                parents = getattr(self._local, "nodes", ())
                if not parents:
                    raise RuntimeError(f"autograd graph entry was not observed before execution: {node.name()}")
                parent = self._nodes[parents[-1]]
                ordinal = self._dynamic.get(parent, 0)
                self._dynamic[parent] = ordinal + 1
                self._register(node, parent + ("recomputed", ordinal))
                entry = self._nodes[node]
            return entry

    def opaque(self) -> bool:
        """Identify only nodes inside an opaque backward region, across workers."""
        node = torch._C._current_autograd_node()  # pylint: disable=protected-access
        return node is not None and node in self._opaque_nodes

    def _bind_opaque_regions(self) -> None:
        for root in self._opaque_roots:
            stack = [node for node, _ in root.next_functions if node is not None]
            while stack:
                node = stack.pop()
                if getattr(node, "opaque_region_start", False) or node in self._opaque_nodes:
                    continue
                self._opaque_nodes.add(node)
                stack.extend(child for child, _ in node.next_functions if child is not None)

    def _enter_node(self, node: Any) -> None:
        """Track the executing node and bind newly recomputed children."""
        stack = getattr(self._local, "nodes", None)
        if stack is None:
            stack = self._local.nodes = []
        stack.append(node)
        with self._lock:
            self._started.add(node)
            lane = self._nodes[node]
            # Checkpoint creates its recomputed graph inside an already-running
            # node. Bind those edges as a subtree of this node, not by thread.
            for edge, (child, _) in enumerate(node.next_functions):
                if child is not None and child not in self._started:
                    self._register(child, self._edge(lane, edge))

    def _exit_node(self, node: Any) -> None:
        stack = getattr(self._local, "nodes", ())
        if stack and stack[-1] is node:
            stack.pop()

    @staticmethod
    def _edge(lane: tuple, edge: int) -> tuple:
        # Fixed-size structural paths keep deep transformer graphs linear in
        # host memory instead of copying a full root-to-node path per node.
        return ("node", blake2b(repr((lane, edge)).encode(), digest_size=16).digest())

    def _register(self, node: Any, lane: tuple) -> None:
        """Assign graph lanes and install hooks for each previously unseen node."""
        stack = [(node, lane)]
        while stack:
            current, key = stack.pop()
            if current in self._nodes:
                continue
            self._nodes[current] = key
            if getattr(current, "opaque_region_end", False):
                self._opaque_roots.append(current)
            self._hooks.append(current.register_prehook(
                lambda _gradients, current=current: self._enter_node(current)
            ))
            self._hooks.append(current.register_hook(
                lambda _inputs, _outputs, current=current: self._exit_node(current)
            ))
            for index in reversed(range(len(current.next_functions))):
                child, _ = current.next_functions[index]
                if child is not None:
                    stack.append((child, self._edge(key, index)))

    @_disable_current_modes()
    def prepare_backward(self, tensors: Any) -> None:
        """Register a complete graph before any backward worker is launched."""
        with self._lock:
            current = torch._C._current_autograd_node()  # pylint: disable=protected-access
            if current is None:
                prefix = ("backward", self._backwards)
                self._backwards += 1
            else:
                parent = self._nodes[current]
                ordinal = self._dynamic.get(parent, 0)
                self._dynamic[parent] = ordinal + 1
                prefix = parent + ("nested", ordinal)
            for index, value in enumerate(tree_iter(tensors)):
                node = value.grad_fn if isinstance(value, torch.Tensor) else getattr(value, "node", None)
                if node is not None:
                    root_key = ("backward-storage", value.storage_id) if isinstance(value, ShadowTensor) else prefix
                    self._register(node, root_key + (index,))
            self._bind_opaque_regions()

    # TorchFunctionMode requires this protocol method to intercept backward entry.
    def __torch_function__(self, func, types, args=(), kwargs=None):
        """Observe engine entry without changing native threading settings."""
        del types  # TorchFunctionMode supplies the participating tensor types.
        if func in (torch.Tensor.backward, torch.autograd.backward, torch.autograd.grad):
            options = kwargs or {}
            tensors = args[0] if args else options.get("tensors", options.get("outputs"))
            self.prepare_backward(tensors)
        return func(*args, **(kwargs or {}))

    def close(self) -> None:
        """Remove graph hooks and references once all engine workers finish."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._nodes.clear()
        self._started.clear()
        self._dynamic.clear()
        self._opaque_nodes.clear()
        self._opaque_roots.clear()
