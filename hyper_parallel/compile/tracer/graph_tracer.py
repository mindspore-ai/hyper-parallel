# Portions copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the BSD-3-Clause license; see
# Third_Party_Open_Source_Software_Notice.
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
# Tracer reaches into torch internals (torch._dynamo, torch.nn.utils.stateless,
# torch.utils._pytree) for joint-graph capture; these have no public API.
# pylint: disable=E1136,E1129,W0212
"""
Graph Tracer - Model Graph Tracer (make_fx + autograd.grad)

Traces a model into a joint Forward + Backward FX graph, following
the design of torchtitan's ``experiments/graph_trainer/minimal_fx_tracer``:

1. Module parameters/buffers are extracted from the live model into flat
   tensors and threaded through the graph as **static inputs** (leading
   placeholders) instead of ``get_attr`` nodes, via
   ``torch.nn.utils.stateless._reparametrize_module``. The graph therefore
   contains no parameter ``get_attr`` nodes, and passes can split the graph by
   reshaping the static-input placeholders.

2. The forward pass runs ``torch.autograd.grad(loss, params)`` *inside* the
   traced function body. For that to be traceable the engine backward must be
   patched (``torch.compiler._patch_engine_backward()``) and backward must run
   on the calling thread (``torch.autograd.set_multithreading_enabled(False)``),
   otherwise the C++ autograd engine dispatches backward to a worker thread
   with a fresh ``contextvars.Context`` and the tracing context is lost.

3. The whole trace runs under ``FakeTensorMode(allow_non_fake_inputs=True)``
   plus a non-strict tracing context, ``preserve_node_meta()`` and
   ``_skip_nested_compile()``, mirroring the torchtitan tracer.

The joint graph is executed with ``torch.no_grad()`` at runtime: it already
contains the explicit backward ops, and a redundant autograd graph on top
would keep every forward intermediate alive via ``grad_fn`` references.
"""

from __future__ import annotations

__all__ = [
    "JointGraph",
    "trace_model_graph",
    "run_traced_graph",
    "extract_module_state",
]

import contextlib
import copy
import inspect
import re
import warnings
from collections.abc import Callable, Generator
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List

import torch
from torch import nn
from torch._decomp import get_decompositions
from torch._guards import tracing, TracingContext
from torch._subclasses import FakeTensor, FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.passes.runtime_assert import insert_deferred_runtime_asserts
from torch.fx.traceback import preserve_node_meta
from torch.nn.utils import stateless

from hyper_parallel.models.external_state import get_model_external_state

from ..mixed_precision import GraphMixedPrecision
from .dynamic_shapes import InputGuards, build_symbolic_inputs, has_dynamic_marks, marked_input_context

if TYPE_CHECKING:
    from hyper_parallel.compile.graph_shard_init import GraphInitShard

# Older torch's make_fx predates record_stack_traces / record_module_stack
# and rejects unknown kwargs; forward only the kwargs this torch supports.
# The joint graph still captures without record_stack_traces -- the fwd->bw
# metadata copy skips a missing stack_trace instead of failing.
try:
    _MAKE_FX_PARAMS = inspect.signature(make_fx).parameters
except (ValueError, TypeError):
    _MAKE_FX_PARAMS = {}
_MAKE_FX_KWARGS: Dict[str, Any] = {
    kw: val
    for kw, val in (("record_stack_traces", True), ("record_module_stack", True))
    if kw in _MAKE_FX_PARAMS
}


def _install_module_stack_compat() -> None:
    """Keep ``nn_module_stack`` on torch builds whose preserve path drops it.

    torch 2.6/2.7 ``TracerBase.create_node`` copies ``current_meta`` onto every
    node while ``preserve_node_meta()`` is active. That stale copy already has
    an ``nn_module_stack`` key, so ``_ModuleStackTracer.create_node`` skips
    filling in the real stack (``if "nn_module_stack" not in node.meta``) and
    every node loses its module attribution. Without it the module-FQN graph
    passes (activation checkpoint/swap, pipeline) become no-ops. Newer torch
    keeps ``current_meta`` in sync, so forcing the live tracer stack there is
    harmless; installing only below 2.9 avoids the extra work.
    """
    match = re.match(r"(\d+)\.(\d+)", getattr(torch, "__version__", ""))
    if match is None or (int(match.group(1)), int(match.group(2))) >= (2, 9):
        return
    try:
        from torch.fx.experimental.proxy_tensor import (  # pylint: disable=C0415
            _ModuleStackTracer,
        )
    except ImportError:
        return
    if getattr(_ModuleStackTracer, "_hp_module_stack_compat", False):
        return
    original_create_node = _ModuleStackTracer.create_node

    def create_node(self, *args, **kwargs):
        node = original_create_node(self, *args, **kwargs)
        stack = getattr(self, "module_stack", None)
        if stack and node.op not in ("placeholder", "output"):
            node.meta["nn_module_stack"] = {
                key: (
                    fqn,
                    mod_cls.__module__ + "." + mod_cls.__qualname__
                    if isinstance(mod_cls, type)
                    else mod_cls,
                )
                for key, (fqn, mod_cls) in stack.items()
            }
        return node

    _ModuleStackTracer.create_node = create_node
    _ModuleStackTracer._hp_module_stack_compat = True


_install_module_stack_compat()

# Tensors and make_fx-safe primitives are allowed as graph leaves.
# Everything else (callables, custom objects) must be captured in the
# train_fn closure or registered as pytree constants.
_ALLOWED_LEAF_TYPES = (torch.Tensor, int, float, bool, str, type(None))


@contextmanager
def _skip_nested_compile() -> Generator[None, None, None]:
    """Tell dynamo to inline ``torch.compile``'d functions during make_fx tracing.

    make_fx cannot trace through torch.compile'd functions (e.g. compiled
    attention kernels). Setting ``error_on_nested_fx_trace`` to False makes
    dynamo silently inline the wrapped function instead of raising.
    """
    prev = torch._dynamo.config.error_on_nested_fx_trace
    torch._dynamo.config.error_on_nested_fx_trace = False
    try:
        yield
    finally:
        torch._dynamo.config.error_on_nested_fx_trace = prev


@contextmanager
def _patch_engine_backward() -> Generator[None, None, None]:
    """No-op fallback for torch versions without the patched autograd engine.

    ``torch.compiler._patch_engine_backward`` makes ``torch.autograd.grad``
    inside a make_fx-traced function emit backward ops as FX nodes instead of
    running a real autograd backward. Present in torchtitan's patched torch;
    absent in stock torch, where joint-graph capture of ``autograd.grad`` is
    not supported at all.
    """
    patcher = getattr(torch.compiler, "_patch_engine_backward", None)
    if patcher is None:
        warnings.warn(
            "torch.compiler._patch_engine_backward not available. "
            "Joint-graph capture of autograd.grad may not work correctly. "
            "Consider using torchtitan's patched torch or a newer torch version.",
            RuntimeWarning,
            stacklevel=2,
        )
        yield
    else:
        with patcher():
            yield


@contextmanager
def _non_strict_tracing_context() -> Generator[None, None, None]:
    """Mark this make_fx pass as the non-strict tracing flow.

    Required by ``_patch_engine_backward``; no-op fallback on stock torch.
    """
    ctx = getattr(torch.compiler, "_non_strict_tracing_context", None)
    if ctx is None:
        yield
    else:
        with ctx():
            yield


@dataclass
class JointGraph:
    """
    Joint forward-backward computation graph

    Features:
    - No parallel information
    - Parameters, activations, gradients are all complete tensors
    - Forward + Loss + Backward complete joint graph
    - Parameters/buffers are static graph inputs (leading placeholders),
      not ``get_attr`` nodes
    """

    graph_module: torch.fx.GraphModule
    # Storage-free descriptors of the tracing-time user inputs (shape/dtype
    # for tensors) via ``_input_meta``. Real sample tensors are deliberately
    # not kept: they would pin their storage for the whole training run. The
    # FakeTensor counterparts live in ``example_inputs``.
    inputs: List[Any]
    outputs: List[Any]
    param_names: List[str]
    param_shapes: Dict[str, tuple]
    num_layers: int
    # Trace-time parameter/buffer values (flat, in graph placeholder order)
    # and their FQNs. ``state_fqns`` is the authoritative order for feeding
    # runtime parameter state into the graph.
    state_fqns: List[str]
    example_inputs: tuple
    input_guards: InputGuards | None = None
    unused_params: set[str] = field(default_factory=set)
    accumulation_graph: torch.fx.GraphModule | None = None
    cast_shards: set[str] = field(default_factory=set)
    external_trainability: dict[str, bool] = field(default_factory=dict)


def extract_module_state(mod: nn.Module) -> Dict[str, torch.Tensor]:
    """Return a merged dict of the module's named parameters and buffers.

    Tied tensors (e.g. an ``lm_head.weight`` sharing storage with
    ``embed_tokens.weight``) are DEDUPLICATED to a single entry: the graph
    threads each unique tensor as one static input, so emitting one entry per
    alias would double the placeholder count, duplicate every FSDP collective,
    and make ``torch.autograd.grad`` return (and the compiler add) the same
    gradient once per alias. The missing aliases are re-materialized only for
    tracing, via ``_reparametrize_train_state``'s ``tie_weights=True``.
    """
    external = get_model_external_state(mod)
    ignored = set(external.parameters.values()) if external is not None else set()
    return {
        **{name: param for name, param in mod.named_parameters() if param not in ignored},
        **dict(mod.named_buffers(remove_duplicate=True)),
    }


@contextlib.contextmanager
def _reparametrize_train_state(
    module: nn.Module,
    model_state: Dict[str, torch.Tensor],
):
    """Rebind ``module``'s parameters/buffers to explicit trace-time tensors.

    Inside the traced function this swaps in the fake/static tensors so every
    parameter access in the model goes through the graph's static inputs.

    ``tie_weights=True`` re-adds, for the duration of the trace, the alias
    keys that ``extract_module_state`` deduplicated — mapping each alias to
    the SAME static tensor. Both tied uses then reference one ``fx.Node``, so
    the traced graph keeps a single placeholder (and a single gradient) for
    the shared tensor instead of a baked-in ``get_attr`` constant.
    """
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            stateless._reparametrize_module(module, model_state, tie_weights=True)
        )
        yield


def _iter_node_args(node: torch.fx.Node):
    """Yield every ``fx.Node`` among ``node.args`` (unwrapping nested lists)."""
    for a in node.args:
        if isinstance(a, torch.fx.Node):
            yield a
        elif isinstance(a, (tuple, list)):
            for x in a:
                if isinstance(x, torch.fx.Node):
                    yield x


def _loss_producers(outputs) -> set:
    """Collect the forward losses and their transitive producers once."""
    ancestors = {node for node in outputs if isinstance(node, torch.fx.Node)}
    dq = deque(ancestors)
    while dq:
        cur = dq.popleft()
        for a in _iter_node_args(cur):
            if a.op == "placeholder" or a in ancestors:
                continue
            ancestors.add(a)
            dq.append(a)
    return ancestors


def _has_module_stack(node: torch.fx.Node) -> bool:
    """True if the node carries any ``nn_module_stack`` entry.

    make_fx leaves stack-less nodes (e.g. autograd engine output) with an
    *empty* ``OrderedDict`` rather than ``None``, so a truthiness check is
    the robust test.
    """
    return bool(node.meta.get("nn_module_stack"))


def _initial_backward_seeds(
    grad_seeds: list[Any], fwd_loss_nodes: set[torch.fx.Node]
) -> list[torch.fx.Node]:
    """Select stack-less gradient outputs that seed the backward dataflow."""
    seeds: list[torch.fx.Node] = []
    for seed in grad_seeds:
        if (
            isinstance(seed, torch.fx.Node)
            and not _has_module_stack(seed)
            and seed.op != "placeholder"
            and seed not in fwd_loss_nodes
        ):
            seeds.append(seed)
    return seeds


def _annotate_autograd_backward(fx_g: torch.fx.GraphModule, num_named_losses: int = 0) -> None:
    """Tag backward nodes with ``meta['autograd_backward'] = True``.

    Stock torch's make_fx (without the torchtitan ``_patch_engine_backward``
    hook) never attaches the autograd engine's ``autograd_backward`` tag, so
    passes that split the joint graph into fwd/bwd halves get nothing to key
    on. This reconstructs the tag structurally.

    The joint output is ``[loss, *grads, *named_losses]``. Named losses
    can aggregate activations across modules outside any module stack.
    Treating these reductions as backward consumers causes activation
    checkpointing to rematerialize all those modules at once.
    """
    out_node = next((n for n in fx_g.graph.nodes if n.op == "output"), None)
    if out_node is None:
        return
    output = out_node.args[0]
    if not isinstance(output, (tuple, list)) or not output:
        return
    grad_end = len(output) - num_named_losses
    grad_seeds = torch.utils._pytree.tree_leaves(output[1:grad_end])
    fwd_loss_nodes = _loss_producers([output[0], *output[grad_end:]])

    # BFS backward over dataflow from the gradient outputs, marking every
    # stack-less, non-loss-source node as backward. Stack-bearing nodes are
    # forward (module boundaries); loss-source nodes are forward (the loss is
    # the backward's *source*, not part of it).
    seeds = _initial_backward_seeds(grad_seeds, fwd_loss_nodes)
    # External optimizer writes have no gradient output slot.
    seeds.extend(node for node in fx_g.graph.nodes if node.meta.get("external_backward"))
    bwd_nodes = set(seeds)
    dq = deque(seeds)
    while dq:
        n = dq.popleft()
        for a in _iter_node_args(n):
            if a.op == "placeholder" or a in bwd_nodes:
                continue
            if a in fwd_loss_nodes:
                continue  # forward loss source; do not expand
            if _has_module_stack(a):
                continue  # forward module boundary; do not expand
            bwd_nodes.add(a)
            dq.append(a)

    for node in bwd_nodes:
        node.meta["autograd_backward"] = True


def _copy_fwd_metadata_to_bw_nodes(fx_g: torch.fx.GraphModule) -> None:
    """Copy forward metadata to backward nodes across all nested FX subgraphs.

    Uses a two-pass approach over all submodule graphs (including HOP
    subgraphs). Pass 1 collects forward nodes by ``seq_nr``; pass 2 copies
    ``custom``/``nn_module_stack``/``stack_trace`` from the matching forward
    node to each backward node. Backward nodes are identified by the autograd
    engine's ``autograd_backward`` tag on ``node.meta``.
    """
    seq_nr_to_fwd_node: Dict[int, torch.fx.Node] = {}
    for node in _iter_seq_nr_nodes(fx_g, backward=False):
        seq_nr_to_fwd_node.setdefault(node.meta["seq_nr"], node)

    for node in _iter_seq_nr_nodes(fx_g, backward=True):
        fwd_node = seq_nr_to_fwd_node.get(node.meta["seq_nr"])
        if fwd_node is None or fwd_node is node:
            continue
        _copy_fwd_meta(fwd_node, node)


def _propagate_module_stack_to_bw_nodes(fx_g: torch.fx.GraphModule) -> None:
    """Fill missing backward ``nn_module_stack`` from dataflow inputs.

    On torch builds without the patched autograd engine (no per-node
    ``seq_nr``), ``_copy_fwd_metadata_to_bw_nodes`` cannot map a backward node
    to its forward producer, so backward nodes keep an empty module stack and
    every module-FQN pass that inspects the backward half (swap prefetch
    boundaries, pipeline stage attribution) silently finds nothing. A backward
    op still consumes the saved forward activations of its own layer, so
    inherit the stack from the first input that already carries one. Nodes are
    visited in graph order, so backward chains propagate transitively.
    """
    for node in fx_g.graph.nodes:
        if node.op != "call_function" or not node.meta.get("autograd_backward"):
            continue
        if node.meta.get("nn_module_stack"):
            continue
        for arg in _iter_node_args(node):
            stack = arg.meta.get("nn_module_stack")
            if stack:
                node.meta["nn_module_stack"] = copy.copy(stack)
                break


def _iter_seq_nr_nodes(fx_g: torch.fx.GraphModule, backward: bool):
    """Yield ``seq_nr``-bearing call/get_attr nodes across all subgraphs.

    ``backward=False`` yields forward nodes, ``backward=True`` backward ones
    (tagged by the autograd engine's ``autograd_backward`` meta).
    """
    for submod in fx_g.modules():
        if not isinstance(submod, torch.fx.GraphModule):
            continue
        for node in submod.graph.nodes:
            if (
                node.op not in ("call_function", "get_attr")
                or "seq_nr" not in node.meta
                or node.meta.get("autograd_backward", False) != backward
            ):
                continue
            yield node


def _copy_fwd_meta(fwd_node: torch.fx.Node, node: torch.fx.Node) -> None:
    """Copy ``custom``/``nn_module_stack``/``stack_trace`` from fwd to bwd."""
    custom = fwd_node.meta.get("custom")
    if custom:
        node.meta.setdefault("custom", {}).update(copy.deepcopy(custom))
    nn_module_stack = fwd_node.meta.get("nn_module_stack")
    if nn_module_stack is not None:
        node.meta["nn_module_stack"] = nn_module_stack.copy()
    stack_trace = fwd_node.meta.get("stack_trace")
    if stack_trace is not None:
        node.meta["stack_trace"] = stack_trace


def _fakeify_input(fake_mode: FakeTensorMode, x: Any) -> Any:
    """Convert a real tensor input into its fake counterpart."""
    if not isinstance(x, torch.Tensor):
        return x
    return fake_mode.from_tensor(x, static_shapes=True)


def _input_meta(x: Any) -> Any:
    """Return a storage-free descriptor of a traced user input.

    Tensors become shape/dtype metadata; primitives pass through; pytree
    containers (list/tuple/dict) are converted recursively. Used for
    ``JointGraph.inputs`` so the joint graph never pins the real sample
    tensors' storage for the lifetime of training.
    """
    if isinstance(x, torch.Tensor):
        return {"shape": tuple(x.shape), "dtype": str(x.dtype)}
    if isinstance(x, tuple):
        return tuple(_input_meta(v) for v in x)
    if isinstance(x, list):
        return [_input_meta(v) for v in x]
    if isinstance(x, dict):
        return {k: _input_meta(v) for k, v in x.items()}
    return x


def _reject_state_aliases(state: dict[str, torch.Tensor], inputs: list[Any], external=None) -> None:
    """Protect all state from input mutations, including owners excluded from FX inputs."""
    if external is not None:
        state = {**state, **external.parameters}
    tensors = [value for value in inputs if isinstance(value, torch.Tensor)]
    identities = {id(value) for value in tensors}
    storages = {value.untyped_storage() for value in tensors if value.layout == torch.strided}
    for name, value in state.items():
        if id(value) in identities or (value.layout == torch.strided and value.untyped_storage() in storages):
            raise ValueError(f"Graph input aliases model parameter or buffer {name!r}. Pass an independent copy.")


def _validate_trace_leaves(leaves: list[Any]) -> None:
    """Reject state or input objects that cannot become explicit FX inputs."""
    for leaf in leaves:
        if isinstance(leaf, nn.Module):
            raise ValueError(
                "trace_model_graph requires explicit tensor state, not "
                "nn.Module instances. Capture nn.Modules in train_fn's closure."
            )
        if not isinstance(leaf, _ALLOWED_LEAF_TYPES):
            raise ValueError(
                "trace_model_graph requires all pytree leaves in "
                f"state/args to be tensors or primitives (int/float/bool/str), "
                f"got {type(leaf).__name__}."
            )


def _make_fwd_bwd_fn(
    model: nn.Module,
    train_fn: Callable,
    state_fqns: list[str],
    state_is_param: list[bool],
    state_spec: Any,
    user_inputs_spec: Any,
    mixed_precision: GraphMixedPrecision | None = None,
) -> tuple[Callable, list[str], set[str]]:
    """Build the joint callable and its named-loss output metadata."""
    num_state_inputs = len(state_fqns)
    # ``_fwd_bwd_fn`` communicates the traced ``loss_dict`` key order to the
    # enclosing scope through this box (plain closure writes cannot escape
    # the nested ``def``); the keys are attached to the GraphModule below.
    loss_dict_keys_box: list[str] = []
    unused_params: set[str] = set()

    def _fwd_bwd_fn(*plain_args):
        state_wrapped = plain_args[:num_state_inputs]
        user_wrapped = plain_args[num_state_inputs:]
        state_t = torch.utils._pytree.tree_unflatten(list(state_wrapped), state_spec)
        user_args = torch.utils._pytree.tree_unflatten(
            list(user_wrapped), user_inputs_spec
        )
        model_state = state_t["model"]
        if mixed_precision is not None:
            model_state = mixed_precision.cast_state(model_state)

        with (
            _reparametrize_train_state(model, model_state),
            _patch_engine_backward(),
        ):
            out = train_fn(model, **user_args)

            # ``train_fn`` may return either a bare loss tensor or the
            # ``(loss, loss_dict)`` pair produced by the trainer's
            # ``postforward``. The named loss_dict values are emitted as
            # graph outputs AFTER the gradients so passes that assume
            # ``output[0] == loss`` and ``output[1:] == grads`` keep working
            # once they trim the trailing loss_dict outputs.
            if (
                isinstance(out, tuple)
                and len(out) == 2
                and isinstance(out[1], dict)
            ):
                loss, loss_dict = out
                loss_dict_keys = list(loss_dict.keys())
                loss_dict_keys_box.extend(loss_dict_keys)
                loss_dict_values = [loss_dict[key] for key in loss_dict_keys]
            else:
                loss, loss_dict_keys, loss_dict_values = out, [], []

            # Differentiate compute weights. An autograd cast back to the storage
            # dtype here would round the gradient before the reduction cast.
            params = {fqn: model_state[fqn] for fqn, is_param in zip(state_fqns, state_is_param)
                      if is_param and model_state[fqn].requires_grad}
            external = get_model_external_state(model)
            leaves = tuple(p for p in external.parameters.values() if p.requires_grad) if external else ()
            grads = torch.autograd.grad(loss, (*params.values(), *leaves), allow_unused=True)
            if any(grad is not None for grad in grads[len(params):]):
                raise RuntimeError("External parameters cannot produce dense graph gradients")
            grads = grads[:len(params)]

        # Replace None grads with zeros so the output arity is stable.
        processed_grads = []
        for (name, param), grad in zip(params.items(), grads):
            if grad is None:
                unused_params.add(name)
                grad = torch.zeros_like(param)
            if mixed_precision is not None:
                grad = mixed_precision.cast_gradient(name, grad)
            processed_grads.append(grad)

        return [loss] + processed_grads + loss_dict_values

    return _fwd_bwd_fn, loss_dict_keys_box, unused_params


def _annotate_fsdp_compute_dtypes(
    graph_module: torch.fx.GraphModule,
    model_state: dict[str, torch.Tensor],
    mixed_precision: GraphMixedPrecision,
    num_inputs: int,
) -> None:
    """Record the compute dtype on state placeholders for the FSDP pass."""
    placeholders = graph_module.graph.find_nodes(op="placeholder")
    if len(placeholders) != num_inputs:
        raise ValueError(f"Expected {num_inputs} graph input placeholders, got {len(placeholders)}")
    for (name, value), node in zip(model_state.items(), placeholders):
        dtype, _ = mixed_precision.parameter_dtypes.get(name, (None, None))
        if dtype is not None and value.is_floating_point():
            node.meta["fsdp_compute_dtype"] = dtype


def _restore_logical_fake_parameters(
    fake_mode: FakeTensorMode,
    fake_args: tuple[Any, ...],
    model_state: dict[str, torch.Tensor],
    shards: dict[str, GraphInitShard],
) -> tuple[Any, ...]:
    """Give FX the pre-FSDP parameter shapes without allocating real tensors."""
    if not shards:
        return fake_args

    logical_args = list(fake_args)
    for index, (name, parameter) in enumerate(model_state.items()):
        shard = shards.get(name)
        if shard is None:
            continue
        value = torch.empty_strided(
            shard.shape, shard.stride, device="meta",
            dtype=parameter.dtype, requires_grad=parameter.requires_grad,
        )
        logical_args[index] = FakeTensor(fake_mode, value, parameter.device)
    return tuple(logical_args)


def logical_parameter_shapes(model: nn.Module) -> dict[str, tuple[int, ...]]:
    """Return source shapes for parameters already materialized as FSDP shards."""
    shards = getattr(model, "_graph_init_shards", {})
    return {
        name: shards[name].shape if name in shards else tuple(parameter.shape)
        for name, parameter in model.named_parameters()
    }


def _annotate_external_backward(traced_graph: torch.fx.GraphModule, external: Any) -> None:
    """Mark external gradient writes before classifying the joint graph's backward nodes."""
    if external and external.parameters:
        for node in traced_graph.graph.nodes:
            if node.target is external.joint_backward_op:
                node.meta["external_backward"] = True


def _trainable_parameter_names(model: nn.Module, model_state: dict[str, torch.Tensor]) -> list[str]:
    """List trainable FX inputs in the model's parameter order for capture and replay."""
    return [name for name, param in model.named_parameters() if param.requires_grad and name in model_state]


def _external_trainability(external: Any) -> dict[str, bool]:
    """Snapshot the gradient flags of parameters kept outside the FX inputs."""
    return {name: param.requires_grad for name, param in external.parameters.items()} if external else {}


def _external_graph_context(external: Any) -> contextlib.AbstractContextManager:
    """Bind the same external parameters during joint graph capture and replay."""
    return external.joint_graph_context() if external and external.parameters else contextlib.nullcontext()


def trace_model_graph(  # pylint: disable=too-many-locals
    model: torch.nn.Module,
    train_fn: Callable,
    inputs: Dict[str, Any],
    *,
    dynamic: bool = False,
    mixed_precision: GraphMixedPrecision | None = None,
) -> JointGraph:
    """
    Trace model to generate complete forward + backward graph

    Args:
        model: Model (no parallel wrapping)
        train_fn: Training function signature:
            ``train_fn(model, **inputs) -> loss``
        inputs: Model inputs, forwarded to ``train_fn`` as keyword arguments
        dynamic: Enable symbolic tracing. Only dimensions marked with
            torch._dynamo.mark_dynamic vary. Marks also enable symbolic tracing
            when dynamic is False. Parameters and buffers remain static.
        mixed_precision: Resolved FSDP policy for capture without eager HSDP hooks.

    Returns:
        JointGraph: Joint forward-backward computation graph

    Note:
        Static tracing remains the default. Dynamic traces retain shape guards;
        incompatible shapes or shape-dependent branches raise before execution.
    """
    # Extract module state (parameters/buffers) into flat tensors threaded
    # through the graph as static inputs (leading placeholders).
    model_state = extract_module_state(model)
    state_fqns = list(model_state.keys())
    # Which leading state inputs are parameters (vs buffers). FSDP shards
    # parameters only: buffers -- e.g. the non-persistent RoPE ``cache`` --
    # are full-rank by nature and must flow through as plain inputs, never
    # all-gathered. ``state_is_param`` is indexed by state position, aligned
    # with ``state_fqns``.
    param_fqns = set(dict(model.named_parameters(remove_duplicate=False)).keys())
    state_is_param = [fqn in param_fqns for fqn in state_fqns]
    state_flat, state_spec = torch.utils._pytree.tree_flatten({"model": model_state})

    # inputs is a plain dict so the traced closure unpacks it back into
    # train_fn's keyword arguments.
    user_inputs_flat, user_inputs_spec = torch.utils._pytree.tree_flatten(inputs)

    _validate_trace_leaves([*state_flat, *user_inputs_flat])
    external = get_model_external_state(model)
    _reject_state_aliases(model_state, user_inputs_flat, external)

    if not isinstance(dynamic, bool):
        raise ValueError("dynamic must be a bool")
    marked = has_dynamic_marks(user_inputs_flat)
    symbolic = dynamic or marked
    if symbolic:
        fake_mode, fake_args = build_symbolic_inputs(state_flat, user_inputs_flat)
    else:
        fake_mode = FakeTensorMode(allow_non_fake_inputs=True, shape_env=ShapeEnv(), static_shapes=True)
        fake_args = tuple(_fakeify_input(fake_mode, value) for value in (*state_flat, *user_inputs_flat))
    shards = getattr(model, "_graph_init_shards", {})
    fake_args = _restore_logical_fake_parameters(fake_mode, fake_args, model_state, shards)
    num_state_inputs = len(state_flat)

    fake_inputs = fake_args[num_state_inputs:]
    _fwd_bwd_fn, loss_dict_keys_box, unused_params = _make_fwd_bwd_fn(  # pylint: disable=C0103
        model, train_fn, state_fqns, state_is_param, state_spec, user_inputs_spec, mixed_precision
    )

    # make_fx only records ``nn_module_stack`` when the traced callable
    # carries ``_orig_mod``: its ``_init_modes_from_inputs`` then installs a
    # ``_ModuleStackTracer`` that captures which module's ``forward`` was
    # executing as each node is created. Forward nodes thereby gain the
    # module-stack metadata ``PpPass._stage_from_stack`` needs to map a node
    # to its pipeline stage. Backward nodes are annotated separately (see
    # ``_annotate_autograd_backward``), after tracing.
    _fwd_bwd_fn._orig_mod = model  # type: ignore[attr-defined]

    ctx = TracingContext(fake_mode)
    with (
        _external_graph_context(external),
        fake_mode,
        tracing(ctx),
        preserve_node_meta(),
        _skip_nested_compile(),
        torch.autograd.set_multithreading_enabled(False),
        _non_strict_tracing_context(),
        marked_input_context() if marked else contextlib.nullcontext(),
        mixed_precision.module_casts() if mixed_precision is not None else contextlib.nullcontext(),
    ):
        # Native constant padding can specialize SymInt sizes (notably on
        # NPU). Its upstream decomposition preserves causal-LM label lengths.
        decompositions = get_decompositions([torch.ops.aten.constant_pad_nd.default]) if symbolic else None
        traced_graph = make_fx(
            _fwd_bwd_fn, decomposition_table=decompositions, **_MAKE_FX_KWARGS
        )(*fake_args)

    # EP receive lengths depend on routing values even when input shapes are fixed.
    insert_deferred_runtime_asserts(traced_graph, fake_mode.shape_env, "joint_graph")
    traced_graph.recompile()

    # Stock torch's make_fx does not tag backward nodes (no torchtitan
    # ``_patch_engine_backward`` hook), so the joint graph splits into
    # fwd/bwd halves with no ``autograd_backward`` meta to key on.
    # ``_annotate_autograd_backward`` reconstructs the tag structurally so
    # ``PpPass`` can classify both halves.
    _annotate_external_backward(traced_graph, external)
    _annotate_autograd_backward(traced_graph, len(loss_dict_keys_box))

    # Copy forward metadata (nn_module_stack/stack_trace) to backward nodes so
    # passes can match nodes by module FQN on both halves of the joint graph.
    # On torchtitan's patched torch this is the primary source (the engine
    # already tagged backward nodes); on stock torch it is a no-op because
    # backward nodes carry no ``seq_nr`` that collides with a forward one.
    _copy_fwd_metadata_to_bw_nodes(traced_graph)
    _propagate_module_stack_to_bw_nodes(traced_graph)

    # Expose the state layout on the GraphModule so downstream passes can
    # identify which leading placeholders are parameters/buffers, and the
    # trainer can feed runtime state in the same order.
    traced_graph.state_fqns = state_fqns
    traced_graph.state_is_param = state_is_param
    traced_graph.num_state_inputs = num_state_inputs
    if mixed_precision is not None:
        _annotate_fsdp_compute_dtypes(traced_graph, model_state, mixed_precision, len(fake_args))
    # Kept for ``run_traced_graph`` to validate the runtime inputs' pytree
    # structure against the traced one.
    traced_graph.user_inputs_spec = user_inputs_spec
    # Key order of the traced ``loss_dict``: its values are emitted as
    # graph outputs AFTER the gradients, so ``run_traced_graph`` can split
    # (loss, grads, loss_dict) and passes can trim the trailing loss_dict
    # outputs off the gradient range.
    traced_graph.loss_dict_keys = list(loss_dict_keys_box)

    param_names = _trainable_parameter_names(model, model_state)
    param_shapes = logical_parameter_shapes(model)
    num_layers = len(model.layers) if hasattr(model, "layers") else 0

    return JointGraph(
        graph_module=traced_graph,
        inputs=[_input_meta(v) for v in inputs.values()],
        outputs=[],
        param_names=param_names,
        param_shapes=param_shapes,
        num_layers=num_layers,
        state_fqns=state_fqns,
        example_inputs=fake_args,
        unused_params=unused_params,
        external_trainability=_external_trainability(external),
        input_guards=InputGuards(user_inputs_flat, fake_inputs, fake_mode.shape_env if symbolic else None),
    )


def _validate_trainable_parameters(joint_graph: JointGraph, model: torch.nn.Module, model_state: dict) -> list[str]:
    """Validate live trainable names and order against the traced joint graph."""
    trainable = _trainable_parameter_names(model, model_state)
    # PP slices state_fqns in place while param_names describes the full trace.
    expected = [name for name in joint_graph.param_names if name in model_state]
    if trainable != expected:
        raise ValueError("Trainable parameter names changed since tracing. Recompile before running the graph.")
    return trainable


def _restore_unused_gradients(joint_graph: JointGraph, trainable: list[str], grads: list) -> None:
    """Restore None for unused parameters after all graph reductions finish."""
    # Keep tensor slots through all graph passes and collectives. Only restore
    # missing gradients after reductions so optimizers can skip these parameters.
    if joint_graph.unused_params:
        for index, name in enumerate(trainable):
            if name in joint_graph.unused_params:
                grads[index] = None


def _build_accumulation_graph(joint: JointGraph) -> torch.fx.GraphModule:
    """Specialize the scheduled joint graph for micro-batches with existing gradients.

    Copy only FX nodes, sharing submodules and constants. Consume each final
    shard after its last reduction/wait so it need not live until graph exit.
    The first micro-batch keeps the original parameter-layout initialization.
    """
    module = joint.graph_module
    graph = torch.fx.Graph()
    # FSDP may schedule gathers and waits between state and user inputs.
    # Match run_traced_graph's positional order before copying any operations.
    inputs = {node: graph.node_copy(node) for node in module.graph.nodes if node.op == "placeholder"}
    # Unused parameters still participate in collectives but have no optimizer gradient.
    active = [i for i, name in enumerate(joint.param_names) if name not in joint.unused_params]
    buffers = [graph.placeholder(f"accumulated_grad_{i}") for i in active]
    outputs = graph.graph_copy(module.graph, inputs)
    count = len(joint.param_names)
    metrics = len(getattr(module, "loss_dict_keys", ()))
    if not isinstance(outputs, (tuple, list)) or len(outputs) != 1 + count + metrics:
        raise ValueError("Joint graph output count does not match the trainable parameters and loss metrics")

    for buffer, index in zip(buffers, active):
        grad = outputs[1 + index]
        # An unreduced gradient may be a user input. Keep all placeholders first.
        anchor = buffers[-1] if grad.op == "placeholder" else grad
        with graph.inserting_before(anchor.next):
            if joint.param_names[index] in joint.cast_shards:
                grad = graph.call_function(torch.ops.aten.to.other, (grad, buffer))
            graph.call_function(torch.ops.aten.add_.Tensor, (buffer, grad))
    graph.output((outputs[0], *outputs[1 + count:]))
    graph.lint()
    return torch.fx.GraphModule(module, graph)


def _select_accumulation_graph(joint: JointGraph, model_state: dict, flat_inputs: list) -> torch.fx.GraphModule:
    """Append live gradient inputs only if all active parameters have storage."""
    # Partial resets need normal writeback. Never cache buffers across optimizer steps.
    buffers = [model_state[name].grad for name in joint.param_names if name not in joint.unused_params]
    if not buffers or any(buffer is None for buffer in buffers):
        return joint.graph_module
    if joint.accumulation_graph is None:
        joint.accumulation_graph = _build_accumulation_graph(joint)
    flat_inputs.extend(buffers)
    return joint.accumulation_graph


def _validated_replay_state(joint_graph: JointGraph, model: torch.nn.Module) -> tuple:
    """Check live model state and external gradient flags before flattening replay inputs."""
    model_state = extract_module_state(model)
    if list(model_state.keys()) != joint_graph.state_fqns:
        raise ValueError(
            "model has different parameter/buffer names than during tracing.\n"
            f"  Traced: {joint_graph.state_fqns}\n"
            f"  Got:    {list(model_state.keys())}"
        )

    external = get_model_external_state(model)
    current = _external_trainability(external)
    if current != getattr(joint_graph, "external_trainability", {}):
        raise ValueError("External Host parameter requires_grad changed since tracing. Recompile before replay.")
    trainable = _validate_trainable_parameters(joint_graph, model, model_state)
    return model_state, external, trainable


def run_traced_graph(
    joint_graph: JointGraph,
    model: torch.nn.Module,
    inputs: Dict[str, Any],
    *,
    validate_inputs: bool = True,
    accumulate_grads: bool = False,
    schedule: Any = None,
    microbatch: tuple[int, int] = (0, 1),
) -> tuple:
    """
    Execute a traced joint graph against the live model state.

    Parameters/buffers are sampled from ``model`` at call time and fed to the
    graph as static inputs (in ``joint_graph.state_fqns`` order). ``inputs``
    is flattened with the same pytree structure used at trace time (checked
    against the stored spec) and appended after the state. Runs under
    ``torch.no_grad()`` because the graph already contains the explicit
    backward ops traced by ``torch.autograd.grad``.

    FSDP is invisible here: FSDPPass shards ``model``'s parameters in place,
    so ``model.parameters()`` yields the shards the graph expects as its
    leading static inputs (the graph re-gathers them via AllGather each step).

    Args:
        joint_graph: The traced joint graph to execute.
        model: Live model whose state is fed to the graph.
        inputs: Model inputs with the traced pytree structure.
        validate_inputs: Whether to run the traced ``InputGuards`` (rank,
            dtype, device, aliasing and shape guards). Disable it when the
            caller intentionally feeds a different shape than the one traced,
            as the pipeline whole-step entry does.
        accumulate_grads: Allow the joint graph to add directly into existing
            gradient buffers, returning None for grads when it does so.
        schedule: Optional step-local FSDP schedule.
        microbatch: Index and microbatch count for the schedule.

    Returns:
        tuple: (loss, grads, loss_dict) where ``grads`` aligns with the
        model's trainable parameter list or is None after in-graph
        accumulation. Unused entries are None. ``loss_dict`` maps the traced
        loss names to their graph outputs (empty when ``train_fn`` returned
        a bare loss tensor).
    """
    model_state, external, trainable = _validated_replay_state(joint_graph, model)

    user_flat, user_spec = torch.utils._pytree.tree_flatten(inputs)
    traced_spec = getattr(joint_graph.graph_module, "user_inputs_spec", None)
    if traced_spec is not None and user_spec != traced_spec:
        raise ValueError(
            "model inputs have a different pytree structure than during "
            "tracing (keys, nesting, or leaf types changed).\n"
            f"  Traced spec: {traced_spec}\n"
            f"  Got spec:    {user_spec}"
        )

    state_flat, _ = torch.utils._pytree.tree_flatten({"model": model_state})

    # The whole-step PP entry supplies all microbatches here even when it
    # validates their individual input layouts separately.
    _reject_state_aliases(model_state, user_flat, external)
    if validate_inputs and joint_graph.input_guards is not None:
        pp_schedule = getattr(joint_graph.graph_module, "pp_schedule", None)
        guard_inputs = pp_schedule.guard_inputs(user_flat) if pp_schedule is not None else user_flat
        joint_graph.input_guards.validate(guard_inputs)

    flat_inputs = list(state_flat) + list(user_flat)

    module = joint_graph.graph_module
    scope = _external_graph_context(external)
    with torch.no_grad(), scope:
        if schedule is not None:
            outputs, publish = schedule.run(flat_inputs, *microbatch)
        else:
            if accumulate_grads:
                module = _select_accumulation_graph(joint_graph, model_state, flat_inputs)
            outputs = module(*flat_inputs)
            publish = module is joint_graph.graph_module

    loss_dict_keys = getattr(joint_graph.graph_module, "loss_dict_keys", [])
    num_loss_outputs = len(loss_dict_keys)
    if isinstance(outputs, (list, tuple)):
        loss = outputs[0]
        loss_dict = (
            dict(zip(loss_dict_keys, outputs[len(outputs) - num_loss_outputs:]))
            if num_loss_outputs
            else {}
        )
        grads = (
            list(outputs[1:len(outputs) - num_loss_outputs])
            if num_loss_outputs
            else list(outputs[1:])
        )
    else:
        loss, grads, loss_dict = outputs, [], {}
    if publish:
        _restore_unused_gradients(joint_graph, trainable, grads)
    else:
        grads = None
    return loss, grads, loss_dict
