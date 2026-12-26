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
"""Install gradient consumers after FSDP scheduling and before FX execution."""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

import torch
from torch import Tensor, fx

from .replica_gradients import ReplicaGradients


def accumulate_gradient(parameter: Tensor, gradient: Tensor, use_main: bool) -> None:
    """Round each contribution before adding it to optimizer-owned storage."""
    attribute = "main_grad" if use_main else "grad"
    dtype = gradient.dtype if use_main else parameter.dtype
    target = getattr(parameter, attribute, None)
    if target is None:
        target = torch.empty_like(parameter, dtype=dtype)
        target.copy_(gradient)
        setattr(parameter, attribute, target)
    else:
        target.add_(gradient.to(dtype))


def _last_writes(graph: fx.Graph) -> dict[fx.Node, fx.Node]:
    """Find the last possible mutation of each alias group before scheduling."""
    # The passes package imports this module while constructing the pipeline.
    from .passes.activation_checkpoint import _aliased_input_nodes
    from .passes.graph_metadata import tensor_storages, written_nodes

    writes = [(node, target) for node in graph.nodes for target in written_nodes(node)]
    if not writes:
        return {}

    # Real-mode make_fx can give each view distinct fake storage. Supplement
    # storage identities with schema edges, including sibling and tuple views.
    aliases = defaultdict(set)
    owners = {}
    for node in graph.nodes:
        parents = _aliased_input_nodes(node)
        opaque = node.op in ("call_function", "call_method", "call_module") and not hasattr(node.target, "_schema")
        # The unsafe view schema omits its storage alias.
        if opaque or node.target == torch.ops.aten._unsafe_view.default:
            parents = node.all_input_nodes
        for storage in tensor_storages(node):
            owner = owners.setdefault(storage, node)
            if owner is not node:
                aliases[node].add(owner)
                aliases[owner].add(node)
        for parent in parents:
            aliases[node].add(parent)
            aliases[parent].add(node)

    last = {}
    for writer, target in reversed(writes):
        stack = [target]
        while stack:
            current = stack.pop()
            if current not in last:
                last[current] = writer
                stack.extend(aliases.get(current, ()))
    return last


def mark_full_gradients(module: fx.GraphModule, delay: bool = True) -> None:
    """Anchor gradient reads after alias writes and before FSDP preparation."""
    last = _last_writes(module.graph)
    graph = module.graph
    output = next(node for node in graph.nodes if node.op == "output")
    values = list(output.args[0])
    for index in range(len(values) - 1 - len(module.loss_dict_keys)):
        grad = values[index + 1]
        ready = max(grad, last.get(grad, grad))
        if not delay and ready is grad:
            continue
        # A saved parameter (or forward view) can itself be the gradient.
        # Its read belongs to backward so resharding rematerializes only the
        # input, never a second alias bypassing the window accumulator.
        with graph.inserting_after(max(ready, values[0])):
            edge = graph.call_function(torch.ops.aten.alias.default, (grad,))
        edge.meta.update(grad.meta)
        edge.meta["autograd_backward"] = True
        if delay:
            edge.meta["full_gradient_index"] = index
        values[index + 1] = edge
    output.args = (values,)


def _variant(module: fx.GraphModule, gradients: list, reuse: bool) -> fx.GraphModule:
    """Copy only FX instructions, sharing constants and the already partitioned model."""
    graph = fx.Graph()
    nodes = {}
    result = graph.graph_copy(module.graph, nodes)
    graph.output(result)
    discarded = {nodes[grad] for grad in gradients}
    for node in graph.nodes:
        if gradients and node.target in ("write_gradient", "finish_replicas"):
            discarded.add(node)
            discarded.update(node.all_input_nodes)
        if reuse and node.target == "save_gather":
            state, key, wait = node.args
            with graph.inserting_before(wait):
                cached = graph.call_method("load_gather", (state, key))
            wait.replace_all_uses_with(cached)
            discarded.update((node, wait, wait.args[0]))

    # Remove only the bypassed chains. Global DCE can drop unrelated side
    # effects such as activation offloads and parameter storage frees.
    for node in reversed(list(graph.nodes)):
        if node in discarded and not node.users and node.op == "call_function":
            discarded.update(node.all_input_nodes)
            graph.erase_node(node)
        elif node in discarded and node.target in ("write_gradient", "finish_replicas", "save_gather"):
            graph.erase_node(node)
    graph.lint()
    return fx.GraphModule(module, graph)


class GradientWindow:
    """Runtime input to the joint graph, shared by the microbatches of one update."""

    def __init__(self, module: fx.GraphModule, names: list[str], unused: set[str],
                 delay: bool, retain: bool, use_main: bool) -> None:
        """Bind state indices and install consumers in final communication order."""
        self.delay = delay
        self.use_main = use_main
        self.last = True
        self.sync_replicas = True
        self.replicas: Optional[ReplicaGradients] = None
        self.full: dict[int, Tensor] = {}
        self.gathers: dict[str, Tensor] = {}
        self.names = names
        self.parameters = {}
        graph = module.graph
        output = next(node for node in graph.nodes if node.op == "output")
        loss, *values = output.args[0]
        if len(values) != len(self.names) + len(module.loss_dict_keys):
            raise ValueError("Gradient count does not match traced trainable parameters")
        first_op = next(node for node in graph.nodes if node.op != "placeholder")
        with graph.inserting_before(first_op):
            state = graph.placeholder("gradient_window")
        # Unsunk gathers may be interleaved with state placeholders. Keep
        # the original positional ABI and append the runtime input last.
        for node in list(graph.nodes):
            if node.op == "placeholder" and node is not state and state < node:
                state.prepend(node)
            index = node.meta.get("full_gradient_index")
            if index is not None and names[index] not in unused:
                node.op = "call_method"
                node.target = "accumulate_full"
                node.args = (state, index, node.args[0])
            if retain and node.meta.get("comm_type") == "fsdp_all_gather":
                wait, = node.users
                with graph.inserting_after(wait):
                    graph.call_method("save_gather", (state, node.name, wait))
        for index, name in enumerate(self.names):
            if name in unused:
                continue
            grad = values[index]
            with graph.inserting_after(max(grad, state)):
                graph.call_method("write_gradient", (state, index, grad))
        with graph.inserting_before(output):
            graph.call_method("finish_replicas", (state,))
        output.args = ([loss, *values[len(self.names):]],)
        graph.lint()
        module.recompile()
        self.variants = {(False, False): module}
        for defer, reuse in ((True, False), (False, True), (True, True)):
            if (not defer or delay) and (not reuse or retain):
                self.variants[defer, reuse] = _variant(
                    module, values[:len(self.names)] if defer else [], reuse
                )

    def reset(self) -> None:
        """Release all window-local tensors, including an abandoned partial step."""
        self.full.clear()
        self.gathers.clear()

    def run(self, parameters: dict, inputs: list) -> list:
        """Execute a scheduled variant with the validated live parameter mapping."""
        self.parameters = parameters
        graph = self.variants[self.delay and not self.last, bool(self.gathers)]
        try:
            return graph(*inputs, self)
        finally:
            self.parameters = {}
            if self.last:
                self.reset()

    def save_gather(self, key: str, value: Tensor) -> None:
        """Retain only completed gathers and only across unfinished microbatches."""
        if not self.last:
            self.gathers[key] = value

    def load_gather(self, key: str) -> Tensor:
        """Release the cache reference at the last use in this window."""
        return self.gathers.pop(key) if self.last else self.gathers[key]

    def accumulate_full(self, index: int, gradient: Tensor) -> Tensor:
        """Sum local gradients in reduction dtype before scale, pad and communication."""
        if index in self.full:
            gradient = self.full[index].add_(gradient)
            if self.last:
                del self.full[index]
        elif not self.last:
            self.full[index] = gradient.clone()
        return gradient

    def write_gradient(self, index: int, gradient: Tensor) -> None:
        """Consume a waited shard at its producer, preserving replica bucket order."""
        if self.replicas is None or not self.replicas.stage(index, gradient, self.sync_replicas):
            accumulate_gradient(self.parameters[self.names[index]], gradient, self.use_main)

    def finish_replicas(self) -> None:
        """Run the existing replica FX reductions only when their inputs are ready."""
        if self.replicas is not None and self.sync_replicas:
            for index, gradient in self.replicas.reduce():
                accumulate_gradient(self.parameters[self.names[index]], gradient, self.use_main)
