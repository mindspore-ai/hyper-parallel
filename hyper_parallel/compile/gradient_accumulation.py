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
"""Step-local joint graphs for FSDP parameter reuse and delayed gradient reduction."""

from __future__ import annotations

import operator
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import fx
from torch.ops import _c10d_functional as c10d

from .passes.aclgraph_pass import ACLGraphPass
from .passes.aclgraph_runtime import teardown_aclgraph
from .passes.graph_metadata import propagate_fake_values

if TYPE_CHECKING:
    from .pass_config import PassConfig
    from .tracer.graph_tracer import JointGraph


# These are registered ATen operator names used by the FX trace.
_TO_COPY = getattr(torch.ops.aten, "_to_copy").default
_UNSAFE_VIEW = getattr(torch.ops.aten, "_unsafe_view").default


def _reduction_input(node: fx.Node, tail: set[fx.Node]) -> fx.Node:
    """Walk the tagged FSDP tail, including source reductions, scaling and padding."""
    while (
        node.meta.get("fsdp_grad_reduction_wait")
        or node.meta.get("fsdp_grad_reduction_prepare")
        or node.meta.get("comm_type") in {
            "fsdp_reduce_scatter", "source_all_reduce", "fsdp_all_reduce", "dp_all_reduce"
        }
    ):
        if not isinstance(node.args[0], fx.Node):
            raise ValueError(f"Unsupported FSDP gradient boundary at {node.name}")
        tail.add(node)
        node = node.args[0]
    return node


def _owns_backward_output(grad: fx.Node) -> bool:
    """Check that a tuple extraction is the sole owner of a backward result."""
    # Only these backward kernels produce independent, dense results.
    # A second extraction of the same result would expose an alias.
    source, index = grad.args
    if not isinstance(source, fx.Node) or source.op != "call_function":
        return False
    if source.target == torch.ops.aten.matmul_backward.default and index == 1:
        return all(user is grad or (user.target == operator.getitem and user.args[1] == 0)
                   for user in source.users)
    schema = getattr(source.target, "_schema", None)
    return (schema is not None and schema.name == "npu::npu_grouped_matmul"
            and source.kwargs.get("group_type") == 2 and index == 0 and len(source.users) == 1)


def _owns_gradient_storage(grad: fx.Node, tail: set[fx.Node]) -> bool:
    """Prove exclusive ownership through full, non-overlapping views of fresh results."""
    if not all(user in tail for user in grad.users):
        return False
    aten = torch.ops.aten
    while isinstance(grad, fx.Node) and grad.op == "call_function" and len(grad.users) == 1:
        if grad.target in (aten.view.default, _UNSAFE_VIEW, aten.t.default,
                           aten.transpose.int, aten.permute.default, aten.detach.default):
            grad = grad.args[0]
            continue
        if grad.target == operator.getitem:
            return _owns_backward_output(grad)
        # A single consumer alone does not rule out input, workspace or expanded aliases.
        return grad.target in (
            _TO_COPY, aten.clone.default, aten.cat.default, aten.stack.default,
            aten.embedding_dense_backward.default, aten.sum.dim_IntList, aten.mm.default,
            aten.bmm.default, aten.add.Tensor, aten.mul.Tensor,
        )
    return False


def _linear_backward(grad: fx.Node) -> fx.Node | None:
    """Recognize a private WGrad result from y = x @ W.T, with dX still live."""
    if grad.target != torch.ops.aten.t.default:
        return None
    item = grad.args[0]
    if item.target != operator.getitem or item.args[1] != 1 or len(item.users) != 1:
        return None
    backward = item.args[0]
    if backward.target != torch.ops.aten.matmul_backward.default or list(backward.args[3]) != [True, True]:
        return None
    if any(user is not item and (user.target != operator.getitem or user.args[1] != 0)
           for user in backward.users):
        return None
    return backward


def _compatible_product(grad: fx.Node, lhs: fx.Node, rhs: fx.Node) -> bool:
    tensors = [node.meta.get("val") for node in (grad, lhs, rhs)]
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        return False
    dw, dy, x = tensors
    return (
        dw.ndim == 2 and dy.ndim >= 2 and dy.ndim == x.ndim
        and dw.dtype == dy.dtype == x.dtype and dw.dtype in (torch.float32, torch.bfloat16)
    )


def _fuse_weight_gradient(graph: fx.Graph, sink: fx.Node) -> bool:
    """Fold a single-use matrix weight gradient into an in-place addmm."""
    buffer, grad = sink.args
    if len(grad.users) != 1:
        return False
    backward = _linear_backward(grad)
    if backward is not None:
        lhs, rhs = backward.args[:2]
    elif grad.target == torch.ops.aten.mm.default:
        lhs, rhs = grad.args
    else:
        return False
    if not _compatible_product(grad, lhs, rhs):
        return False
    if backward is not None:
        # Keep dX and compute dW = dy.T @ x directly into the accumulator.
        item = grad.args[0]
        backward.args = (*backward.args[:3], [True, False])
        with graph.inserting_before(sink):
            if lhs.meta["val"].ndim > 2:
                # Linear accepts arbitrary leading batch dimensions. Flatten
                # all token axes, leaving the final feature dimensions intact.
                flatten = torch.ops.aten.flatten.using_ints
                lhs = graph.call_function(flatten, (lhs, 0, -2))
                rhs = graph.call_function(flatten, (rhs, 0, -2))
            lhs = graph.call_function(torch.ops.aten.t.default, (lhs,))
    sink.target = torch.ops.aten.addmm_.default
    sink.args = (buffer, lhs, rhs)
    graph.erase_node(grad)
    if backward is not None:
        graph.erase_node(item)
    return True


class GradientSchedule:
    """Derive first, repeat and last microbatch graphs from a single FSDP trace."""

    def __init__(self, joint: JointGraph, config: PassConfig, model: torch.nn.Module | None = None) -> None:
        """Identify gather, gradient and reduction boundaries for each microbatch graph."""
        self.module = joint.graph_module
        self.config = config
        self.model = model
        self.examples = joint.example_inputs
        options = config.gradient_accumulation or {}
        self.dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}.get(options.get("accumulation_dtype"))
        self.fuse = options.get("fuse_wgrad_accumulation", False)
        if self.fuse:
            # Parallel passes insert new WGrad operands without tensor metadata.
            propagate_fake_values(self.module, self.examples, self.model)
        self.graphs: dict[str, fx.GraphModule] = {}
        self._state: dict[int, torch.Tensor] = {}
        self._next = (0, 0)
        output = self.module.graph.find_nodes(op="output")[0]
        self.outputs = output.args[0]
        self.count = len(joint.param_names)
        self.tail: set[fx.Node] = set()
        if len(self.outputs) != 1 + self.count + len(getattr(self.module, "loss_dict_keys", ())):
            raise ValueError("Unexpected FSDP joint graph outputs")
        self.raw = tuple(_reduction_input(node, self.tail) for node in self.outputs[1:1 + self.count])
        self.unique = tuple(dict.fromkeys(self.raw))
        self._raw_nodes = set(self.unique)
        self._owned = {node for node in self.unique if _owns_gradient_storage(node, self.tail)}
        self.gathers = {
            node: node.args[0] for node in self.module.graph.nodes
            if node.target == c10d.wait_tensor and node.args[0].meta.get("comm_type") == "fsdp_all_gather"
        }
        self._validate_boundaries(output)
        # Leave gathers inside each graph when only gradient synchronization is deferred.
        if config.fsdp_reshard_after_backward:
            self.gathers.clear()

    def _validate_boundaries(self, output: fx.Node) -> None:
        if not self.gathers or not self.tail or any(n.meta.get("fsdp_bucket_members") for n in self.module.graph.nodes):
            raise ValueError("Deferred reduction needs explicit, unbucketed FSDP gathers and reductions")
        if any(user not in self.tail and user is not output for node in self.tail for user in node.users):
            raise ValueError("An FSDP reduction has non-gradient consumers")

    def reset(self) -> None:
        """Release all step-owned gradient and parameter references."""
        self._state.clear()
        self._next = (0, 0)

    def close(self) -> None:
        """Discard step state and cached variants."""
        self.reset()
        for module in self.graphs.values():
            teardown_aclgraph(module)
        self.graphs.clear()

    def _inputs(self, graph: fx.Graph, first: bool, last: bool) -> tuple[dict, dict, set]:
        """Replace gathers with step-owned inputs after the first microbatch."""
        env: dict[fx.Node, fx.Node] = {}
        for node in self.module.graph.nodes:
            if node.op == "placeholder":
                env[node] = graph.node_copy(node, env.__getitem__)
        skip = set() if last else self.tail.copy()
        buffers = {}
        if not first:
            skip.update(self.gathers)
            skip.update(self.gathers.values())
            # Positional inputs would keep the entire model and all accumulators
            # alive in the Python caller. Transfer ownership on the last pass so
            # FX can release each tensor immediately after its final consumer.
            state = graph.placeholder("step_state")
            for index, source in enumerate((*self.gathers, *self.unique)):
                value = graph.call_method("pop" if last else "__getitem__", (state, index))
                value.meta["aclgraph_eager"] = True
                if index < len(self.gathers):
                    env[source] = value
                else:
                    buffers[source] = value
        return env, buffers, skip

    def _accumulate(
        self, graph: fx.Graph, grad: fx.Node, buffer: fx.Node | None, promote: bool, owned: bool
    ) -> fx.Node:
        """Adopt or copy the first local gradient and add later gradients in place."""
        dtype = None if promote else self.dtype
        if buffer is None and owned:
            # Adopt the first gradient. A real dtype change still needs a conversion.
            if dtype is None:
                return grad
            return graph.call_function(torch.ops.aten.to.dtype, (grad, dtype))

        # Grouped WGrads are transpose views. Add in the producer layout to avoid
        # materializing a full temporary on each write to a strided destination.
        transpose = owned and self.dtype is None and grad.target == torch.ops.aten.transpose.int
        if buffer is None:
            kwargs = {"memory_format": torch.contiguous_format}
            if dtype is not None:
                kwargs["dtype"] = dtype
            result = graph.call_function(_TO_COPY, (grad,), kwargs)
        else:
            if promote:
                buffer = graph.call_function(_TO_COPY, (buffer,), {"dtype": self.dtype})
            if transpose:
                buffer = graph.call_function(grad.target, (buffer, *grad.args[1:]), grad.kwargs)
            value = grad.args[0] if transpose else grad
            result = graph.call_function(torch.ops.aten.add_.Tensor, (buffer, value))
        result.meta["aclgraph_eager"] = True
        result.meta["autograd_backward"] = True
        if transpose:
            return graph.call_function(grad.target, (result, *grad.args[1:]), grad.kwargs)
        return result

    def _reduce_promoted_pairs(self, env: dict, accumulated: dict) -> None:
        """Reduce each promoted pair immediately to bound the lifetime of FP32 gradients."""
        for grad, final in zip(self.raw, self.outputs[1:1 + self.count]):
            chain = []
            while final in self.tail:
                chain.append(env[final])
                final = final.args[0]
            anchor = accumulated[grad]
            for operation in reversed(chain):
                if anchor.next is not operation:
                    anchor.append(operation)
                anchor = operation

    def _build(self, phase: str) -> fx.GraphModule:
        """Specialize the joint graph for one phase of the optimizer step."""
        first, last = phase.startswith("first"), phase.startswith("last")
        promote = phase.endswith("_pair")
        graph = fx.Graph()
        env, buffers, skip = self._inputs(graph, first, last)
        accumulated = {}

        def reduction_input(arg: fx.Node) -> fx.Node:
            # Other backward consumers still need this microbatch's gradient.
            return accumulated.get(arg, env[arg])

        for node in self.module.graph.nodes:
            if node.op == "output":
                continue
            # A reused gather can itself be a gradient. Skip its computation,
            # but still accumulate the value supplied by the step state.
            if node not in skip and node.op != "placeholder":
                lookup = reduction_input if node in self.tail else env.__getitem__
                env[node] = graph.node_copy(node, lookup)
            if node in self._raw_nodes:
                accumulated[node] = self._accumulate(graph, env[node], buffers.get(node), promote, node in self._owned)

        if last and promote:
            self._reduce_promoted_pairs(env, accumulated)
        graph.output(self._outputs(env, accumulated, first, last))
        if self.fuse and not first:
            self._fuse_weights(graph, accumulated)
        graph.lint()
        return fx.GraphModule(self.module, graph)

    def _outputs(self, env: dict, accumulated: dict, first: bool, last: bool) -> tuple:
        """Expose step state on the first graph and reduced gradients on the last."""
        metrics = [env[node] for node in self.outputs[1 + self.count:]]
        values = [env[self.outputs[0]]]
        if last:
            values.extend(accumulated[node] if node in accumulated else env[node]
                          for node in self.outputs[1:1 + self.count])
        values.extend(metrics)
        if first:
            values.extend(env[wait] for wait in self.gathers)
            values.extend(accumulated[node] for node in self.unique)
        return tuple(values)

    def _fuse_weights(self, graph: fx.Graph, accumulated: dict) -> None:
        for sink in accumulated.values():
            if sink.target != torch.ops.aten.add_.Tensor:
                continue
            value = sink.args[1].meta.get("val")
            if self.dtype is None or (isinstance(value, torch.Tensor) and self.dtype == value.dtype):
                _fuse_weight_gradient(graph, sink)

    def _prepare(self, module: fx.GraphModule) -> fx.GraphModule:
        """Capture after specialization. Live step-owned tensors have new storage every step."""
        config = self.config
        if config.aclgraph_mode == "off":
            return module
        # Each variant retains its own pool. Share the capture budget across
        # the whole schedule instead of reserving it once per microbatch type.
        if config.aclgraph_max_capture_regions:
            used = sum(gm.meta.get("aclgraph_partition_stats", {}).get("capture_regions", 0)
                       for gm in self.graphs.values())
            remaining = config.aclgraph_max_capture_regions - used
            if remaining <= 0:
                return module
            config = replace(config, aclgraph_max_capture_regions=remaining)
        for name in ("state_fqns", "state_is_param", "num_state_inputs"):
            setattr(module, name, getattr(self.module, name))
        examples = self.examples
        if self._state:
            mode = next(value.fake_mode for value in examples if hasattr(value, "fake_mode"))
            extra = {i: mode.from_tensor(value, static_shapes=True) for i, value in self._state.items()}
            examples = (*examples, extra)
        return ACLGraphPass().run(module, config, example_inputs=examples, model=self.model)

    def run(self, inputs: list, index: int, count: int) -> tuple[tuple, bool]:
        """Run a microbatch and publish only the final gradients.

        Args:
            inputs: Model state and user inputs in joint-graph order.
            index: Microbatch position.
            count: Number of microbatches in this optimizer step.
        """
        if index == 0:
            self.reset()
        elif (index, count) != self._next:
            self.reset()
            raise ValueError("Out-of-order microbatch in FSDP gradient accumulation")
        if count == 1:
            if "single" not in self.graphs:
                self.graphs["single"] = self._prepare(self.module)
            return self.graphs["single"](*inputs), True
        last = index == count - 1
        phase = "first" if index == 0 else ("last" if last else "repeat")
        if count == 2 and self.dtype == torch.float32:
            phase += "_pair"
        try:
            if phase not in self.graphs:
                self.graphs[phase] = self._prepare(self._build(phase))
            if index:
                inputs = [*inputs, self._state]
            outputs = self.graphs[phase](*inputs)
            if index == 0:
                split = len(self.outputs) - self.count
                self._state = dict(enumerate(outputs[split:]))
                outputs = outputs[:split]
            self._next = (index + 1, count)
            if last:
                self.reset()
            return outputs, last
        except Exception:
            self.reset()
            raise
