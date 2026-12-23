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
"""
PP Pass - Pipeline-Parallel Graph Split Pass

Splits the (already FSDP-transformed) joint fwd+bwd FX graph into this
rank's pipeline stage, entirely at graph level — no model deepcopy, no
``torch.distributed.pipelining`` dependency. Where torchtitan splits at the
*module* level (``_split_module`` deepcopy + layer deletion, then wraps each
chunk in a ``PipelineStage``), this pass:

1. Attributes every FX node to a stage via ``nn_module_stack`` metadata
   (parameters are static placeholders, attributed by FQN ancestor walk).
   Root-level nodes the stack cannot resolve (residual adds written in the
   parent's ``forward``, loss glue) are attributed by their CONSUMERS, so a
   residual add sandwiched between two stages rides with the stage that
   consumes it.
2. Detects the stage boundary as the set of values crossing each cut —
   activations forward, gradients backward. Real ATen graphs cross with
   more than the trunk tensor: dynamic-shape ``sym_size`` scalars and
   parent-level views all cross, so every crossing value is shipped (int
   scalars are packed as 0-d int64 tensors by the schedule and unwrapped
   with ``item()`` on arrival).
3. Slices stage ``k`` into a forward subgraph and a backward subgraph. The
   forward outputs (all crossing activations plus every intermediate the
   backward references) become backward placeholders, so the GPipe schedule
   can run all forwards before all backwards.
4. Prunes foreign-stage submodules from the live model (torch's
   ``named_parameters`` then yields only this stage's entries, keeping the
   trainer / optimizer FSDP- and PP-agnostic).
5. Installs a self-contained pipeline schedule as a ``call_module`` node in
   a stub graph — the trainer's ``graph_module(*flat_inputs)`` dispatches to
   it unchanged, and the stub survives any later ``recompile()`` because the
   schedule lives in the graph itself, not in an overwritten ``forward``.
   ``ScheduleGPipe`` / ``Schedule1F1B`` drive one stage per rank;
   ``ScheduleInterleaved1F1B`` drives ``PassConfig.pp_chunks`` virtual stages
   per rank (VPP) using the loop mapping ``rank, rank + pp_degree, ...``.

Run order in ``PassPipeline``: AFTER ``FSDPPass``. The FSDP collectives are
value-level FX nodes that follow the data flow: this stage's all_gather /
reduce_scatter nodes land inside its slices untouched, while foreign
stages' collectives are simply never copied. Splitting first (PP before
FSDP) would instead hand ``FSDPPass`` two subgraphs and a loss-less output
list, breaking its grad-index contract. This ordering is also what makes
the PP+DP hybrid work with no extra machinery: with the eager
``MeshContext.pp_mesh`` (reused by ``GraphCompiler._init_pp_from_context``)
or the self-built 2-D ``(pp, DP)`` fallback
(``GraphCompiler._init_pp_dp_mesh``), ``FSDPPass`` shards parameters over the
intra-stage DP group and ``PpPass`` pipelines each DP replica with the same DP
replica of the neighbouring stages over the cross-stage ``"pp"`` group.
FSDP's backward re-gather / remat nodes are tagged
``autograd_backward`` by ``FSDPPass`` precisely so this pass classifies
them into the backward slice (lazy re-gather), and forward-phase reshard
nodes stay in the forward slice.
"""

__all__ = ["PpPass", "_auto_stage_split"]

import logging
import operator
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import torch
import torch.distributed as dist
from torch import fx, nn
from torch.distributed.distributed_c10d import _resolve_process_group
from torch.utils._pytree import tree_flatten

from ....models.pipeline import resolve_pipeline_layers_fqn
from ...pass_config import PassConfig, normalize_dp_mode
from ..base import GraphPass
from .pp_schedule import (
    PipelineScheduleBase,
    ScheduleInterleaved1F1B,
    get_schedule_class,
)

_LOG = logging.getLogger(__name__)

_FWD = "fwd"
_BWD = "bwd"

# FSDP/EDP gradient-reduction machinery inserted by ``FSDPPass`` (and refined by
# the overlap passes). These nodes are always stage-local: they reduce a
# parameter gradient over the *per-stage* DP group and are never the inter-stage
# activation/gradient payload. ``PpPass`` must pin them to the owning parameter's
# stage and never treat them as P2P boundary values — a reduce_scatter mis-placed
# on a neighbouring stage would run on the wrong DP group, and its c10d output
# carries no FakeTensor ``val`` meta to size a receive buffer in the first
# place. ``fsdp_grad_reduction_prepare`` tags the scale/pad/contiguous nodes that
# feed either reduction branch so the walk crosses them too.
#
# The wait node is identified by the dedicated ``fsdp_grad_reduction_wait``
# marker, NOT the generic ``wait_for`` field: FSDP forward/backward AllGather
# waits set ``wait_for`` too (see ``fsdp_pass._insert_all_gather_for_params`` /
# ``_insert_backward_gather`` and the bucketing pass), so keying on ``wait_for``
# would wrongly exclude legitimate inter-stage AllGather boundaries from the P2P
# crossing set. Only the gradient-reduction producers set the dedicated marker.
_FSDP_GRAD_COMM_TYPES = frozenset((
    "fsdp_reduce_scatter",
    "fsdp_all_reduce",
    "dp_all_reduce",
    "source_all_reduce",
    "fsdp_grad_pad",
))


def _is_fsdp_grad_machinery(node: fx.Node) -> bool:
    """Whether ``node`` is part of an FSDP gradient-reduction chain."""
    meta = node.meta
    return (
        meta.get("comm_type") in _FSDP_GRAD_COMM_TYPES
        or meta.get("fsdp_grad_reduction_wait") is True
        or meta.get("fsdp_reduce_scatter_prepare") is not None
        or meta.get("fsdp_grad_reduction_prepare") is not None
    )


def _sanitize(name: str) -> str:
    """Turn a dotted FQN into a codegen-safe placeholder name."""
    return name.replace(".", "_")


def _iter_node_args(node: fx.Node) -> Iterator[fx.Node]:
    """Yield every ``fx.Node`` reachable in ``node.args`` / ``node.kwargs``."""
    stack: List[Any] = list(node.args) + list(node.kwargs.values())
    while stack:
        item = stack.pop()
        if isinstance(item, fx.Node):
            yield item
        elif isinstance(item, (tuple, list)):
            stack.extend(item)
        elif isinstance(item, dict):
            stack.extend(item.values())


def _preferred_arg_stages(node: fx.Node, node_stage: Dict[fx.Node, int]) -> List[int]:
    """Prefer tensor dependencies, falling back to scalar stages for shape arithmetic.

    Shape arguments must not override tensor placement. Scalar-only runtime
    checks still need a producer stage to avoid moving ragged sizes across PP.
    """
    stages = []
    scalar_stages = []
    for arg in _iter_node_args(node):
        stage = node_stage.get(arg)
        if stage is None:
            continue
        val = arg.meta.get("val")
        if val is not None and not isinstance(val, torch.Tensor):
            scalar_stages.append(stage)
        else:
            stages.append(stage)
    return stages or scalar_stages


def _innermost_fqns(node: fx.Node) -> List[str]:
    """Module FQNs on ``node``'s ``nn_module_stack``, innermost first."""
    stack = node.meta.get("nn_module_stack") or {}
    return [fqn for fqn, _ in reversed(list(stack.values()))]


def _even_split(names: List[str], pp_degree: int, prefix: str = "") -> List[List[str]]:
    """Distribute ``names`` across ``pp_degree`` stages as evenly as possible.

    The first ``len(names) % pp_degree`` stages get one extra entry; each
    entry is prefixed (``prefix``) so bare child names become FQNs.
    """
    base, rem = divmod(len(names), pp_degree)
    stages: List[List[str]] = [[] for _ in range(pp_degree)]
    cursor = 0
    for s in range(pp_degree):
        size = base + (1 if s < rem else 0)
        stages[s] = [f"{prefix}{name}" for name in names[cursor : cursor + size]]
        cursor += size
    return stages


def _auto_stage_split(model: nn.Module, pp_degree: int) -> List[List[str]]:
    """Default PP split: even distribution of the model's layer container.

    Mirrors torchtitan's ``_generate_llm_fqn_per_model_part`` weighting
    without hardcoding LLM module names:

    - The first top-level child that is an ``nn.ModuleList`` with at least
      ``pp_degree`` entries is the *layer container* (typically ``layers``).
    - Top-level children registered before it go to stage 0 (input side,
      e.g. embeddings); children after it go to the last stage (output
      side, e.g. norm / lm_head).
    - Container elements are distributed as evenly as possible (see
      ``_even_split``).

    Without a qualifying container, all top-level children are split evenly
    in registration order.

    Returns:
        ``pp_degree`` lists of exact module FQNs, one per stage.
    """
    if pp_degree < 2:
        raise ValueError(f"pp_degree must be >= 2 for a PP split, got {pp_degree}")

    children = [name for name, _ in model.named_children()]

    container: Optional[str] = None
    for name, child in model.named_children():
        if isinstance(child, nn.ModuleList) and len(child) >= pp_degree:
            container = name
            break

    if container is None:
        if len(children) < pp_degree:
            raise ValueError(
                f"Cannot split {len(children)} top-level children across "
                f"{pp_degree} PP stages; provide pp_split_points with a "
                f"pipeline-adapter model"
            )
        return _even_split(children, pp_degree)

    container_mod = getattr(model, container)
    if isinstance(container_mod, nn.ModuleDict):
        elem_keys = list(container_mod.keys())
    else:
        elem_keys = [str(i) for i in range(len(container_mod))]

    idx = children.index(container)
    before, after = children[:idx], children[idx + 1 :]

    stages = _even_split(elem_keys, pp_degree, prefix=f"{container}.")
    stages[0] = before + stages[0]
    stages[-1] = stages[-1] + after
    return stages


def _require_untied_pipeline_endpoints(model: nn.Module) -> None:
    """Reject tied input/output embeddings, which PP cannot split across ranks.

    Tied ``lm_head``/``embed_tokens`` share one parameter, but pipeline
    parallelism places them on the first and last stages (different ranks).
    Without cross-stage weight replication and gradient sync, the per-rank
    copies diverge after the first optimizer step, so every graph PP path
    (manual plan, explicit split points, auto split) must refuse them.
    """
    config = getattr(model, "config", None)
    if getattr(config, "tie_word_embeddings", False):
        raise ValueError(
            "Graph pipeline parallelism requires untied input/output embeddings: "
            "tied lm_head/embed_tokens share one parameter but PP places them on "
            "different stages, so their per-rank copies would diverge without "
            "cross-stage gradient sync. Set tie_word_embeddings=False or run "
            "without pipeline parallelism."
        )
    # The config flag can be absent or stale on a custom model that still
    # wires one ``Parameter`` into both endpoints, so also compare identities.
    get_input = getattr(model, "get_input_embeddings", None)
    get_output = getattr(model, "get_output_embeddings", None)
    input_weight = getattr(get_input() if callable(get_input) else None, "weight", None)
    output_weight = getattr(get_output() if callable(get_output) else None, "weight", None)
    if input_weight is not None and input_weight is output_weight:
        raise ValueError(
            "Graph pipeline parallelism requires untied input/output embeddings: "
            "this model's input embedding and output head share the same weight "
            "parameter but PP places them on different stages. Set "
            "tie_word_embeddings=False / use separate parameters, or run "
            "without pipeline parallelism."
        )


def _container_element_keys(container: nn.Module, container_fqn: str) -> List[str]:
    """Return child keys for a ``ModuleList`` / ``ModuleDict`` container."""
    if isinstance(container, nn.ModuleDict):
        return list(container.keys())
    if isinstance(container, nn.ModuleList):
        return [str(index) for index in range(len(container))]
    raise ValueError(
        f"PP layer container '{container_fqn}' must be a ModuleList or "
        f"ModuleDict, got {type(container).__name__}"
    )


def _resolve_stage_boundaries(
    layer_count: int,
    num_stages: int,
    split_points: Optional[List[int]],
) -> List[int]:
    """Return ``num_stages + 1`` ordered boundaries over the decoder layers."""
    if num_stages > layer_count:
        raise ValueError(
            f"PP stage count ({num_stages}) must not exceed the number of "
            f"decoder layers ({layer_count})"
        )
    points = (
        list(split_points)
        if split_points is not None
        else [layer_count * index // num_stages for index in range(1, num_stages)]
    )
    if len(points) != num_stages - 1:
        raise ValueError(
            f"pp_split_points must contain {num_stages - 1} cuts for "
            f"{num_stages} stages, got {len(points)}"
        )
    boundaries = [0, *points, layer_count]
    if any(left >= right for left, right in zip(boundaries, boundaries[1:])):
        raise ValueError(
            "pp_split_points must define one nonempty ordered layer range per "
            f"pipeline stage, got {points!r}"
        )
    return boundaries


def _attach_container_siblings(
    model: nn.Module,
    container_fqn: str,
    stages: List[List[str]],
) -> None:
    """Move pre/post-container siblings onto the first/last stage in order."""
    path = container_fqn.split(".")
    # Endpoint siblings registered before/after the container along the FQN
    # path join the first/last stage. Keep them in forward-execution order:
    # shallower "before" modules run first; deeper "after" modules run before
    # their shallower ancestors' trailing siblings (e.g. model.norm before
    # lm_head for a ``model.layers`` container).
    before_parts: List[List[str]] = []
    after_parts: List[List[str]] = []
    for depth, branch in enumerate(path):
        parent_fqn = ".".join(path[:depth])
        parent = model.get_submodule(parent_fqn) if parent_fqn else model
        children = [name for name, _ in parent.named_children()]
        if branch not in children:
            raise ValueError(
                f"PP layer container '{container_fqn}' has no child '{branch}' "
                f"under '{parent_fqn or '<root>'}'"
            )
        index = children.index(branch)
        prefix = f"{parent_fqn}." if parent_fqn else ""
        before_parts.append([f"{prefix}{name}" for name in children[:index]])
        after_parts.append([f"{prefix}{name}" for name in children[index + 1 :]])
    before = [name for part in before_parts for name in part]
    after = [name for part in reversed(after_parts) for name in part]
    stages[0] = before + stages[0]
    stages[-1] = stages[-1] + after


def _container_stage_plan(
    model: nn.Module,
    container_fqn: str,
    num_stages: int,
    split_points: Optional[List[int]] = None,
) -> List[List[str]]:
    """Split an explicit decoder container into pipeline stage FQN lists.

    Mirrors eager ``partition_model``: ``split_points`` are global decoder
    indices (relative to ``container_fqn``) after stage zero; the module
    adapter owns the same container (e.g. ``model.layers``). Sibling modules
    registered before/after the container along the FQN path join the first
    and last stages respectively, so embeddings and norm/head ownership agree
    with eager stages even for nested HF layouts.

    Note:
        Sibling placement is the generic "before container -> first stage,
        after container -> last stage" rule. Adapters whose eager ``install``
        does more than reorder siblings (e.g. replicating a shared module onto
        every stage) still diverge from eager here; keep those models out of
        the generic graph split until the adapter hook is honoured.

    Args:
        model: Live model before any stage pruning.
        container_fqn: Adapter-declared decoder layer container FQN.
        num_stages: Physical stages times virtual chunks.
        split_points: Cut indices, or ``None`` for an even contiguous split.

    Returns:
        ``num_stages`` lists of module FQNs.
    """
    if num_stages < 2:
        raise ValueError(f"PP stage count must be >= 2, got {num_stages}")
    try:
        container = model.get_submodule(container_fqn)
    except AttributeError as exc:
        raise ValueError(
            f"PP layer container '{container_fqn}' does not exist on the model"
        ) from exc
    elements = _container_element_keys(container, container_fqn)
    boundaries = _resolve_stage_boundaries(
        len(elements), num_stages, split_points
    )
    stages = [
        [
            f"{container_fqn}.{elements[index]}"
            for index in range(boundaries[stage], boundaries[stage + 1])
        ]
        for stage in range(num_stages)
    ]
    _attach_container_siblings(model, container_fqn, stages)
    return stages


@dataclass
class _RunContext:
    """This rank's PP execution context, resolved and guarded for ``run``.

    ``pp_degree`` is the number of PHYSICAL ranks in the PP group, while
    ``num_stages`` is the number of VIRTUAL stages (``pp_degree * chunks``).
    Rank ``stage_idx`` owns the virtual stages in ``stage_indices`` using the
    interleaved (loop) assignment ``stage_idx, stage_idx + pp_degree, ...``.
    With the default ``chunks == 1`` the two coincide.
    """

    model: nn.Module
    pp_degree: int
    group: Any
    stage_idx: int
    chunks: int
    num_stages: int
    stage_indices: List[int]
    split_points: Optional[List[int]] = None


@dataclass
class _StageGraphs:
    """One virtual stage's sliced graphs and boundary contract."""

    stage_idx: int
    fwd_gm: fx.GraphModule
    bwd_gm: fx.GraphModule
    boundaries: "_Boundaries"
    state_indices: List[int]
    trainable_indices: List[int]


@dataclass
class _StageSplit:
    """Stage plan and per-node classification produced by ``_classify_stage``.

    Bundles what the boundary-detection and subgraph-construction phases
    need, so ``run`` orchestrates phases instead of threading a dozen
    parallel locals through every call.
    """

    state_fqns: List[str]
    state_is_param: List[bool]
    stage_plan: List[List[str]]
    node_stage: Dict[fx.Node, int]
    node_phase: Dict[fx.Node, str]
    user_input_phs: List[fx.Node]
    user_input_stages: List[int]
    user_input_stage_sets: List[Tuple[int, ...]]
    state_phs: List[fx.Node]
    stage_state_indices: List[int]
    stage_state_fqns: List[str]


@dataclass
class _GraphClassification:
    """Per-node stage/phase classification produced by ``_classify_graph``."""

    stage_state_indices: List[int]
    node_stage: Dict[fx.Node, int]
    node_phase: Dict[fx.Node, str]
    user_input_phs: List[fx.Node]
    user_input_stages: List[int]
    user_input_stage_sets: List[Tuple[int, ...]]
    state_phs: List[fx.Node]


@dataclass
class _Boundaries:
    """Boundary value lists crossing this stage's cuts.

    All lists are in joint-graph topological order so the producer and
    consumer of a cut agree on P2P ordering:

    - ``act_in``: stage-(k-1) values consumed by stage k (tensors,
      dynamic-shape scalars, parent-level views — everything a real ATen
      graph pushes across a cut).
    - ``act_out``: stage-k values consumed by stage k+1.
    - ``grad_in``: stage-(k+1) backward values consumed by stage k.
    - ``grad_out``: stage-k backward values consumed by stage k-1.
    - ``saved``: forward-phase values referenced by this stage's backward
      nodes — exported as forward outputs and replayed as backward inputs.
    """

    act_in: List[fx.Node]
    act_out: List[fx.Node]
    grad_in: List[fx.Node]
    grad_out: List[fx.Node]
    saved: List[fx.Node]


@dataclass
class _SubgraphBuilder:
    """Accumulator for assembling one stage subgraph.

    ``env`` maps already-copied same-slice nodes; ``foreign`` maps
    boundary values to their placeholder stand-ins; ``used`` carries the
    taken placeholder names for ``_unique``.
    """

    g: fx.Graph
    used: Set[str]
    env: Dict[fx.Node, fx.Node]
    foreign: Dict[fx.Node, fx.Node]

    def resolve(self, value: fx.Node, consumer: str) -> fx.Node:
        """Resolve a local node or an incoming boundary placeholder."""
        if value in self.env:
            return self.env[value]
        if value in self.foreign:
            return self.foreign[value]
        raise ValueError(
            f"Node '{consumer}' references '{value.name}' which lies "
            f"outside this stage's slice — boundary detection or "
            f"the stage plan is inconsistent"
        )


class PpPass(GraphPass):
    """Pipeline-parallel partitioning pass (graph-level stage split)."""

    name = "pp_parallel"

    def run(
        self,
        graph_module: fx.GraphModule,
        pass_config: PassConfig,
        **kwargs: Any,
    ) -> fx.GraphModule:
        """Split the joint graph to this rank's stage and install the schedule.

        Args:
            graph_module: Joint fwd+bwd FX graph (post-``FSDPPass``).
            pass_config: Parallel configuration; ``pp_degree`` (``None``
                resolves to ``world_size``) and ``pp_microbatch_size`` are
                read directly.
            **kwargs: Must include ``model`` (the live ``nn.Module``); may
                include ``pp_grad_reduction``
                (``"mean"`` / ``"sum"``, default ``"mean"``) and
                ``pp_num_microbatches`` (whole-step micro-list entry).

        Returns:
            The same graph module, rewritten into a stage stub whose
            ``call_module`` node invokes the installed pipeline schedule
            (``ScheduleGPipe`` / ``Schedule1F1B`` /
            ``ScheduleInterleaved1F1B`` per ``pass_config.pp_schedule``).
        """
        run_ctx = self._resolve_run_context(pass_config, kwargs)
        if run_ctx is None:
            return graph_module

        split = self._classify_stage(graph_module, run_ctx)
        self._build_and_install_stage(
            graph_module,
            pass_config,
            run_ctx,
            split,
            grad_reduction=str(kwargs.get("pp_grad_reduction", "mean")),
            num_microbatches=kwargs.get("pp_num_microbatches"),
            grad_dtypes=kwargs.get("pp_grad_dtypes"),
        )
        return graph_module

    @staticmethod
    def is_active(pass_config: PassConfig) -> bool:
        """Whether the pipeline will split the graph and slice full batches."""
        return (
            pass_config.pp_enabled
            and pass_config.pp_degree != 1
            and dist.is_initialized()
            and dist.get_world_size() > 1
        )

    def _resolve_run_context(
        self,
        pass_config: PassConfig,
        kwargs: Dict[str, Any],
    ) -> Optional[_RunContext]:
        """Guard and resolve the model, PP group, and this rank's stage.

        Returns:
            The run context, or ``None`` when the pass is skipped
            (distributed not initialized, ``world_size == 1``, or
            ``pp_degree < 2``).
        """
        if not self.is_active(pass_config):
            _LOG.info("Skipping pipeline partitioning without multiple active stages")
            return None

        model = kwargs.get("model")
        if model is None:
            raise ValueError(
                "PpPass requires the live model via kwargs (model=...) so it "
                "can resolve the stage plan and prune foreign-stage modules"
            )

        pp_degree, group, stage_idx = self._resolve_group_and_stage(pass_config, kwargs)
        chunks = pass_config.pp_chunks
        num_stages = pp_degree * chunks
        stage_indices = list(range(stage_idx, num_stages, pp_degree))
        _LOG.info(
            "Running: rank %s/%s owns virtual stages %s/%s, world_size=%s",
            stage_idx,
            pp_degree,
            stage_indices,
            num_stages,
            dist.get_world_size(),
        )
        return _RunContext(
            model=model,
            pp_degree=pp_degree,
            group=group,
            stage_idx=stage_idx,
            chunks=chunks,
            num_stages=num_stages,
            stage_indices=stage_indices,
            split_points=pass_config.pp_split_points,
        )

    def _classify_stage(
        self, graph_module: fx.GraphModule, run_ctx: _RunContext
    ) -> _StageSplit:
        """Resolve the stage plan and classify every node's stage + phase.

        Chains the state-list contract checks, the stage-plan resolution,
        node classification, the gradient-output anchoring with its stage
        propagation, and the adjacent-dataflow validation.

        Args:
            graph_module: Joint fwd+bwd FX graph (post-``FSDPPass``).
            run_ctx: This rank's PP execution context.

        Returns:
            The ``_StageSplit`` bundling the plan and per-node
            classification for the construction phase.
        """
        state_fqns = self._require_state_list(graph_module)
        state_is_param = self._require_is_param(graph_module, state_fqns)
        num_state_inputs = getattr(graph_module, "num_state_inputs", len(state_fqns))

        stage_plan = self._resolve_stage_plan(
            run_ctx.model, run_ctx.num_stages, run_ctx.split_points
        )
        stage_of_fqn = {fqn: s for s, fqns in enumerate(stage_plan) for fqn in fqns}

        graph_cls = self._classify_graph(
            graph_module,
            run_ctx,
            stage_of_fqn,
            state_fqns,
            num_state_inputs,
        )

        self._anchor_grad_outputs(
            graph_module,
            graph_cls.node_stage,
            stage_of_fqn,
            state_fqns,
            run_ctx.model,
        )
        self._propagate_anchor_stages(
            graph_module, graph_cls.node_stage, graph_cls.node_phase
        )
        self._validate_adjacent_dataflow(
            graph_module,
            graph_cls.node_stage,
            graph_cls.node_phase,
            set(graph_cls.user_input_phs),
        )

        return _StageSplit(
            state_fqns=state_fqns,
            state_is_param=state_is_param,
            stage_plan=stage_plan,
            node_stage=graph_cls.node_stage,
            node_phase=graph_cls.node_phase,
            user_input_phs=graph_cls.user_input_phs,
            user_input_stages=graph_cls.user_input_stages,
            user_input_stage_sets=graph_cls.user_input_stage_sets,
            state_phs=graph_cls.state_phs,
            stage_state_indices=graph_cls.stage_state_indices,
            stage_state_fqns=[state_fqns[i] for i in graph_cls.stage_state_indices],
        )

    def _build_and_install_stage(
        self,
        graph_module: fx.GraphModule,
        pass_config: PassConfig,
        run_ctx: _RunContext,
        split: _StageSplit,
        grad_reduction: str = "mean",
        num_microbatches: Optional[int] = None,
        grad_dtypes: Optional[Dict[str, torch.dtype]] = None,
    ) -> None:
        """Build the owned virtual-stage subgraphs, prune, and install the stub.

        Trainable-state resolution must precede ``_prune_live_model``: the
        gradient-output nodes map positionally onto the FULL trainable list,
        so pruning foreign-stage parameters first would shift the positions.

        Args:
            graph_module: Joint fwd+bwd FX graph, rewritten in place.
            pass_config: Parallel configuration (microbatch size read).
            run_ctx: This rank's PP execution context.
            split: Stage plan and per-node classification.
            grad_reduction: Microbatch combination the schedule must apply.
            grad_dtypes: Accumulation dtype by original parameter name.
            num_microbatches: When set, the Trainer whole-step entry supplies
                every user input once per microbatch (micro-list mode); the
                stub then takes one placeholder per (field, microbatch).
        """
        trainable_indices = self._trainable_state_indices(
            split.state_fqns, split.state_is_param, run_ctx.model
        )
        state_positions = {
            idx: pos for pos, idx in enumerate(split.stage_state_indices)
        }
        metric_nodes = self._exportable_metric_nodes(
            graph_module, split, run_ctx.num_stages
        )
        user_input_ndims = self._user_input_ndims(split.user_input_phs)

        stage_graphs = self._build_owned_stage_graphs(
            graph_module, split, run_ctx, trainable_indices, metric_nodes
        )

        keep_fqns: List[str] = []
        for stage_idx in run_ctx.stage_indices:
            keep_fqns.extend(split.stage_plan[stage_idx])
        self._prune_live_model(run_ctx.model, keep_fqns)
        # Only this stage's surviving modules can be checked against the trace at replay.
        graph_module.meta["pp_local_modules"] = frozenset(name for name, _ in run_ctx.model.named_modules())

        sched = self._build_schedule(
            stage_graphs,
            pass_config,
            run_ctx,
            split,
            trainable_indices,
            state_positions,
            grad_reduction,
            len(metric_nodes),
            user_input_ndims,
            num_microbatches=num_microbatches,
        )
        if grad_dtypes is not None:
            # Match each backward graph's parameter outputs before VPP reorders them.
            sched.grad_dtypes = [
                tuple(grad_dtypes[split.state_fqns[i]] for i in stage.trainable_indices)
                for stage in stage_graphs
            ]
        micro_list = num_microbatches is not None
        stub_user_inputs = len(split.user_input_phs) * (num_microbatches or 1)
        self._install_stub(
            graph_module,
            sched,
            split.stage_state_fqns,
            split.state_is_param,
            split.stage_state_indices,
            stub_user_inputs,
            exported_metrics=len(metric_nodes),
            micro_list=micro_list,
        )

        _LOG.info(
            "Completed: rank %s owns virtual stages %s, %d state entries, "
            "%d trainable params, %d metric output(s), reduction=%s",
            run_ctx.stage_idx,
            run_ctx.stage_indices,
            len(split.stage_state_fqns),
            sum(len(stage.trainable_indices) for stage in stage_graphs),
            len(metric_nodes),
            grad_reduction,
        )

    def _build_owned_stage_graphs(
        self,
        graph_module: fx.GraphModule,
        split: _StageSplit,
        run_ctx: _RunContext,
        trainable_indices: List[int],
        metric_nodes: List[fx.Node],
    ) -> List[_StageGraphs]:
        """Build the forward/backward subgraphs for every owned virtual stage."""
        stage_graphs: List[_StageGraphs] = []
        for stage_idx in run_ctx.stage_indices:
            boundaries = self._find_boundaries(
                graph_module,
                split.node_stage,
                split.node_phase,
                run_ctx.num_stages,
                stage_idx,
                split.user_input_phs,
                split.user_input_stage_sets,
            )
            stage_state_indices = [
                idx
                for idx in split.stage_state_indices
                if split.node_stage[split.state_phs[idx]] == stage_idx
            ]
            stage_state_set = set(stage_state_indices)
            stage_trainable = [i for i in trainable_indices if i in stage_state_set]
            fwd_gm, bwd_gm = self._build_stage_graphs(
                graph_module,
                split,
                boundaries,
                stage_idx,
                run_ctx.num_stages,
                stage_state_indices,
                trainable_indices,
                metric_nodes,
            )
            stage_graphs.append(
                _StageGraphs(
                    stage_idx=stage_idx,
                    fwd_gm=fwd_gm,
                    bwd_gm=bwd_gm,
                    boundaries=boundaries,
                    state_indices=stage_state_indices,
                    trainable_indices=stage_trainable,
                )
            )
        return stage_graphs

    def _build_stage_graphs(
        self,
        graph_module: fx.GraphModule,
        split: _StageSplit,
        boundaries: _Boundaries,
        stage_idx: int,
        num_stages: int,
        stage_state_indices: List[int],
        trainable_indices: List[int],
        metric_nodes: Sequence[fx.Node] = (),
    ) -> Tuple[fx.GraphModule, fx.GraphModule]:
        """Build one virtual stage's forward and backward subgraphs."""
        stage_state_fqns = [split.state_fqns[i] for i in stage_state_indices]
        fwd_gm, fwd_out_orig = self._build_fwd_graph(
            graph_module,
            split,
            boundaries,
            stage_idx,
            num_stages,
            stage_state_indices,
            stage_state_fqns,
            metric_nodes,
        )
        bwd_gm = self._build_bwd_graph(
            graph_module,
            split,
            boundaries,
            stage_idx,
            num_stages,
            stage_state_indices,
            stage_state_fqns,
            fwd_out_orig,
            trainable_indices,
        )
        return fwd_gm, bwd_gm

    # ------------------------------------------------------------------
    # Tracer contract helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _require_state_list(graph_module: fx.GraphModule) -> List[str]:
        """Return the graph's live ``state_fqns`` list (shared with JointGraph).

        The tracer attaches the SAME list object to the GraphModule and the
        ``JointGraph``; mutating it in place (done in ``_install_stub``)
        keeps ``run_traced_graph``'s validation consistent with the pruned
        model. Copying here would desynchronize the two.
        """
        state_fqns = getattr(graph_module, "state_fqns", None)
        if state_fqns is None:
            raise ValueError(
                "PpPass requires the tracer's state_fqns attribute on the "
                "joint graph (attach it via trace_model_graph)"
            )
        return state_fqns

    @staticmethod
    def _require_is_param(
        graph_module: fx.GraphModule, state_fqns: List[str]
    ) -> List[bool]:
        """Return the graph's live ``state_is_param`` list, defaulting to
        all-params (matching the tracer's fallback for older traces)."""
        state_is_param = getattr(graph_module, "state_is_param", None)
        if state_is_param is None:
            state_is_param = [True] * len(state_fqns)
            graph_module.state_is_param = state_is_param
        return state_is_param

    @staticmethod
    def _loss_node(graph_module: fx.GraphModule) -> Optional[fx.Node]:
        """The original joint graph's loss node (output index 0)."""
        output = next((n for n in graph_module.graph.nodes if n.op == "output"), None)
        if output is None:
            return None
        returned = output.args[0]
        if isinstance(returned, (list, tuple)) and returned:
            first = returned[0]
            if isinstance(first, fx.Node):
                return first
        return None

    @staticmethod
    def _loss_dict_nodes(graph_module: fx.GraphModule) -> List[fx.Node]:
        """The traced ``loss_dict`` output nodes (trailing graph outputs).

        The tracer emits them after the gradients (``run_traced_graph`` slices
        them off the tail), so they are the last ``len(loss_dict_keys)``
        entries of the joint graph's output tuple:
        ``(loss, *grads, *loss_dict_values)``. A non-node tail means the traced
        output layout no longer matches that contract, so fail loudly instead
        of silently mislabeling trailing gradient outputs as metrics.
        """
        keys = list(getattr(graph_module, "loss_dict_keys", None) or ())
        if not keys:
            return []
        output = next((n for n in graph_module.graph.nodes if n.op == "output"), None)
        returned = output.args[0] if output is not None else ()
        if not isinstance(returned, (list, tuple)) or len(returned) <= len(keys):
            raise ValueError(
                "Joint graph output layout mismatch: expected a "
                "(loss, *grads, *loss_dict) tuple with more than "
                f"{len(keys)} output(s) for loss_dict keys "
                f"({', '.join(keys)}), got {returned!r}. The tracer must emit "
                "loss_dict outputs after the loss and gradient outputs; update "
                "PpPass._loss_dict_nodes if that contract changed."
            )
        tail = returned[len(returned) - len(keys) :]
        if not all(isinstance(node, fx.Node) for node in tail):
            raise ValueError(
                "Joint graph output layout mismatch: the trailing "
                f"{len(keys)} output(s) expected to be the loss_dict values "
                f"({', '.join(keys)}) are not FX nodes. The tracer must emit "
                "loss_dict outputs after the gradient outputs; update "
                "PpPass._loss_dict_nodes if that contract changed."
            )
        return list(tail)

    def _exportable_metric_nodes(
        self,
        graph_module: fx.GraphModule,
        split: "_StageSplit",
        num_stages: int,
    ) -> List[fx.Node]:
        """Metric nodes the last stage's forward subgraph can export.

        A traced ``loss_dict`` value is exportable when it is a forward-phase
        node owned by the last virtual stage. Non-exportable values are dropped
        individually and ``loss_dict_keys`` is filtered to the same order, so
        the schedule's trailing outputs stay aligned with the keys
        ``run_traced_graph`` consumes. The loss-family values are themselves
        last-stage forward nodes, so a non-exportable diagnostic no longer
        drops them.
        """
        nodes = self._loss_dict_nodes(graph_module)
        keys = list(getattr(graph_module, "loss_dict_keys", None) or ())
        if not nodes:
            if keys:
                _LOG.warning(
                    "loss_dict output(s) %s are not graph outputs of the last "
                    "PP stage — graph PP cannot export them; dropping the "
                    "traced metrics for this run",
                    ", ".join(keys),
                )
                graph_module.loss_dict_keys = []
            return []
        last_stage = num_stages - 1
        exported_nodes: List[fx.Node] = []
        exported_keys: List[str] = []
        dropped_keys: List[str] = []
        for node, key in zip(nodes, keys):
            if (
                split.node_phase.get(node) == _FWD
                and split.node_stage.get(node) == last_stage
            ):
                exported_nodes.append(node)
                exported_keys.append(key)
            else:
                dropped_keys.append(key)
        if dropped_keys:
            _LOG.warning(
                "loss_dict output(s) %s are not forward values of the last PP "
                "stage — graph PP cannot export them; keeping %s",
                ", ".join(dropped_keys),
                ", ".join(exported_keys) or "<no metrics>",
            )
            graph_module.loss_dict_keys = exported_keys
        return exported_nodes

    @staticmethod
    def _user_input_ndims(
        user_input_phs: Sequence[fx.Node],
    ) -> List[Optional[int]]:
        """Traced rank of every flattened user input (``None`` when unknown).

        A 0-dim entry marks a per-microbatch scalar (the Trainer's token
        counts): the schedule indexes those per microbatch instead of slicing
        them along a batch dim.
        """
        ndims: List[Optional[int]] = []
        for ph in user_input_phs:
            val = ph.meta.get("val")
            ndims.append(val.ndim if isinstance(val, torch.Tensor) else None)
        return ndims

    # ------------------------------------------------------------------
    # Group / plan resolution
    # ------------------------------------------------------------------

    def _resolve_group_and_stage(
        self, pass_config: PassConfig, kwargs: Dict[str, Any]
    ) -> Tuple[int, Any, int]:
        """Resolve PP degree, process group, and this rank's stage index.

        Two layouts are supported:

        - **PP+DP hybrid** (``pp_group_name`` kwarg): the group spans one rank
          per stage at this rank's DP position, so the stage index is simply
          this rank's position within the group and every DP replica of a stage
          pipelines with the same DP replica of its neighbours. Registered
          either from the eager ``MeshContext.pp_mesh``
          (``GraphCompiler._init_pp_from_context``, ``pp_from_context=True`` —
          already validated, so HSDP/TP/CP are allowed) or from the self-built
          2-D ``(pp, DP)`` mesh (``_init_pp_dp_mesh``, which requires
          ``pp_degree * dp_degree == world_size`` and rejects HSDP).
        - **Pure PP** (no ``pp_group_name``): the group is the whole world and
          each rank owns one or more virtual stages. ``fsdp_enabled`` is
          rejected here — a 1-D fallback FSDP mesh spans the whole world and
          would shard parameters across stage boundaries; the hybrid must go
          through a pp group (eager mesh or the 2-D fallback).

        A single PP process group carries both forward activations and
        backward gradients; the schedule keeps the two ends of every
        neighbour pair's FIFO complementary (see ``Schedule1F1B`` and
        ``ScheduleInterleaved1F1B``).
        """
        pp_group_name = kwargs.get("pp_group_name")
        if pp_group_name is not None:
            return self._resolve_from_pp_group(
                pass_config,
                pp_group_name,
                from_context=bool(kwargs.get("pp_from_context", False)),
            )

        world_size = dist.get_world_size()
        rank = dist.get_rank()
        pp_degree = pass_config.pp_degree or world_size

        if pp_degree not in (1, world_size):
            raise ValueError(
                f"Without a pp process group only pure-PP is supported: "
                f"pp_degree={pp_degree} must equal world_size={world_size} "
                f"(or be 1 to disable PP). For the PP+DP hybrid pass "
                f"pp_group_name: GraphCompiler registers the cross-stage 'pp' "
                f"group from MeshContext.pp_mesh or a self-built 2-D "
                f"(pp, DP) mesh."
            )
        if pass_config.fsdp_enabled:
            raise ValueError(
                "PP+FSDP hybrid requires a cross-stage 'pp' group expressing "
                "both dimensions: let GraphCompiler register it "
                "(fsdp_enabled=True + pp_enabled=True, which passes "
                "pp_group_name to this pass). The 1-D fallback "
                "FSDP mesh spans the whole world and cannot host PP — FSDP "
                "would shard parameters across stage boundaries. Run pure-PP "
                "(fsdp_enabled=False, pp_degree == world_size) or the mesh "
                "path."
            )

        group = dist.new_group(list(range(world_size)))
        # Pure-PP (pp_degree == world_size, checked above), so each rank's
        # physical stage index is its rank. Keep the general formula so a
        # future DP-replication layout (pp_degree < world_size) maps
        # rank->stage contiguously rather than silently assuming 1:1.
        stage_idx = rank * pp_degree // world_size
        return pp_degree, group, stage_idx

    def _resolve_from_pp_group(
        self,
        pass_config: PassConfig,
        group_name: str,
        *,
        from_context: bool = False,
    ) -> Tuple[int, Any, int]:
        """Resolve stage/pp-degree from the registered ``"pp"`` group.

        The configured ``pp_degree`` (when set) must always match the group
        size. When the group came from an eager ``MeshContext`` (``from_context``
        — its ``pp_mesh``), the DP/HSDP/TP/CP topology was already validated by
        ``MeshContext.build_meshs``, so HSDP is allowed and the ``pp_degree *
        dp_degree == world_size`` cross-check is skipped (it only holds for the
        self-built 2-D fallback where the DP degree defines the world tiling).

        Without a context (the isolated 2-D fallback), HSDP needs a 3-D mesh and
        is rejected outright, and ``pp_degree * dp_degree`` must tile the world.
        """
        group = _resolve_process_group(group_name)
        pp_degree = dist.get_world_size(group)
        stage_idx = dist.get_rank(group)

        configured = pass_config.pp_degree
        if configured is not None and configured != pp_degree:
            raise ValueError(
                f"pass_config.pp_degree={configured} does not match the "
                f"registered pp group size ({pp_degree})"
            )

        if pass_config.fsdp_enabled and not from_context:
            dp_mode = normalize_dp_mode(pass_config.dp_mode)
            if dp_mode == "hsdp":
                raise ValueError(
                    "PP + HSDP requires a 3-D (pp, dp_replicate, fsdp_shard) "
                    "mesh; supply an eager MeshContext (pp_mesh) or run PP "
                    "with dp_mode='fsdp' or 'ddp'"
                )
            dp_degree = (
                pass_config.fsdp_degree
                if dp_mode == "fsdp"
                else pass_config.dp_replicate_degree
            )
            world_size = dist.get_world_size()
            if dp_degree is None:
                if world_size % pp_degree != 0:
                    raise ValueError(
                        f"world_size ({world_size}) not divisible by the pp "
                        f"group size ({pp_degree}); cannot derive the DP "
                        f"degree"
                    )
                dp_degree = world_size // pp_degree
            if pp_degree * dp_degree != world_size:
                raise ValueError(
                    f"PP+DP degrees must tile the world: pp_degree "
                    f"({pp_degree}) x dp_degree ({dp_degree}) != world_size "
                    f"({world_size})"
                )

        _LOG.info(
            "Resolved stage %s/%s from pp group '%s'", stage_idx, pp_degree, group_name
        )
        return pp_degree, group, stage_idx

    def _resolve_stage_plan(
        self,
        model: nn.Module,
        num_stages: int,
        split_points: Optional[List[int]] = None,
    ) -> List[List[str]]:
        """Resolve the per-virtual-stage module FQN lists.

        Eager ``PipelineConfig.split_points`` (resolved against the model
        adapter's ``layers_fqn``) takes precedence, then the auto split. The
        auto split prefers the model adapter's decoder container (mirroring
        eager ``partition_model``'s empty-``split_points`` behaviour) and only
        falls back to the generic top-level scan when the model declares no
        pipeline adapter.
        """
        _require_untied_pipeline_endpoints(model)
        if split_points:
            stage_plan = _container_stage_plan(
                model,
                resolve_pipeline_layers_fqn(model),
                num_stages,
                split_points,
            )
        else:
            stage_plan = self._auto_stage_plan(model, num_stages)

        known = dict(model.named_modules())
        for s, fqns in enumerate(stage_plan):
            for fqn in fqns:
                if fqn not in known:
                    raise ValueError(f"Stage {s} declares unknown module '{fqn}'")
        self._warn_unassigned_modules(model, stage_plan)
        return stage_plan

    @staticmethod
    def _auto_stage_plan(model: nn.Module, num_stages: int) -> List[List[str]]:
        """Even-split the adapter container, else the generic top-level scan.

        Eager ``partition_model`` splits the model adapter's ``layers_fqn``
        evenly when no cut points are given. The generic ``_auto_stage_split``
        only scans top-level children, so on a nested HF layout (e.g. root
        ``model`` + ``lm_head``) it would cut on the wrong boundary. Prefer
        the adapter container and fall back to the generic scan only when the
        model declares no pipeline adapter (``resolve_pipeline_layers_fqn``
        raises for models that are not pipeline-partitionable).
        """
        try:
            container_fqn = resolve_pipeline_layers_fqn(model)
        except (AttributeError, TypeError, ValueError):
            return _auto_stage_split(model, num_stages)
        return _container_stage_plan(model, container_fqn, num_stages)

    @staticmethod
    def _warn_unassigned_modules(model: nn.Module, stage_plan: List[List[str]]) -> None:
        """Warn about live modules no stage declares.

        A module that is neither declared itself, nor lives inside a
        declared one, nor is an ancestor of a declared one (a container
        whose elements are declared) has its graph nodes attributed by
        the dataflow fallbacks (consumer stage, then last stage) — rarely
        what a manual plan intends. Auto splits declare every top-level
        child, so they never warn.
        """
        declared = [fqn for fqns in stage_plan for fqn in fqns]
        unassigned: List[str] = []
        for fqn, _ in model.named_modules():
            if not fqn:
                # Root: parent-level glue is attributed by dataflow.
                continue
            covered = any(
                fqn == d or fqn.startswith(d + ".") or d.startswith(fqn + ".")
                for d in declared
            )
            if not covered:
                unassigned.append(fqn)
        if not unassigned:
            return
        shown = unassigned[:10]
        if len(unassigned) > len(shown):
            shown.append(f"... {len(unassigned) - len(shown)} more")
        _LOG.warning(
            "No PP stage declares modules %s — their nodes ride with the "
            "dataflow attribution (consumer stage, then last stage). "
            "Declare them via pp_split_points if that is not intended.",
            shown,
        )

    # ------------------------------------------------------------------
    # Node classification (stage + phase, topo order)
    # ------------------------------------------------------------------

    def _classify_graph(  # pylint: disable=too-many-locals
        self,
        graph_module: fx.GraphModule,
        run_ctx: _RunContext,
        stage_of_fqn: Dict[str, int],
        state_fqns: Sequence[str],
        num_state_inputs: int,
    ) -> _GraphClassification:
        """Resolve every node's stage and fwd/bwd phase in topological order.

        Phase: explicit ``autograd_backward`` tag, else inherited from args
        (post-trace inserts such as FSDP's reduce_scatter/wait inherit the
        bwd phase through their grad arguments).

        Stage resolution, in priority order:

        1. ``nn_module_stack`` walk (traced nodes, innermost module first)
        2. argument inheritance (post-trace inserts — state placeholders
           win, since backward compute nodes reference their params)
        3. consumer attribution for stack-less root-level glue (residual
           adds written in the parent's forward): the stage of their
           consumers, minimum when several — resolved in reverse topo
        4. last stage as the final fallback (loss chain, dead nodes)

        User-input placeholders are NOT anchors: they are routed AFTER the
        fwd/bwd classification by dataflow (``_route_user_inputs``) — each
        rides with the single stage that consumes it, so kwargs-general
        inputs (multiple features on stage 0, several labels on the last
        stage, an auxiliary input on a middle stage) all work without
        positional heuristics.

        ``stage_state_indices`` lists the state entries owned by the virtual
        stages THIS rank owns (``run_ctx.stage_indices``); every state
        placeholder still gets a stage so foreign consumers can be
        attributed.

        Root-level state (no stage-owning module ancestor) is assigned to
        the stage of its (single) consumer; multi-stage consumption is the
        RoPE-cache-shaped error case and fails with an actionable message.
        """
        graph = graph_module.graph
        placeholders = [n for n in graph.nodes if n.op == "placeholder"]
        state_ph_set = set(placeholders[:num_state_inputs])
        num_stages = run_ctx.num_stages

        node_stage: Dict[fx.Node, int] = {}
        node_phase: Dict[fx.Node, str] = {}

        (
            state_phs,
            deferred_state,
            stage_state_indices,
            user_input_phs,
        ) = self._classify_placeholders(
            placeholders,
            node_stage,
            node_phase,
            state_fqns,
            stage_of_fqn,
            num_state_inputs,
            run_ctx,
        )
        self._classify_forward_nodes(
            graph, state_ph_set, stage_of_fqn, num_stages, node_stage, node_phase
        )
        self._classify_backward_nodes(
            graph, state_ph_set, num_stages, node_stage, node_phase, stage_of_fqn
        )
        user_input_stages, user_input_stage_sets = self._route_user_inputs(
            user_input_phs, node_stage, num_stages
        )
        self._assign_deferred_state(
            deferred_state,
            state_phs,
            state_fqns,
            node_stage,
            run_ctx.stage_indices,
            stage_state_indices,
        )

        return _GraphClassification(
            stage_state_indices=sorted(stage_state_indices),
            node_stage=node_stage,
            node_phase=node_phase,
            user_input_phs=user_input_phs,
            user_input_stages=user_input_stages,
            user_input_stage_sets=user_input_stage_sets,
            state_phs=state_phs,
        )

    def _classify_placeholders(  # pylint: disable=too-many-locals
        self,
        placeholders: List[fx.Node],
        node_stage: Dict[fx.Node, int],
        node_phase: Dict[fx.Node, str],
        state_fqns: Sequence[str],
        stage_of_fqn: Dict[str, int],
        num_state_inputs: int,
        run_ctx: _RunContext,
    ) -> Tuple[List[fx.Node], List[int], List[int], List[fx.Node]]:
        """Classify placeholder nodes and collect this stage's state entries.

        Only STATE placeholders get a stage here (via their FQN's module
        ancestor); user-input placeholders are routed later by dataflow
        (``_route_user_inputs``), once their consumers' stages are known.

        Args:
            placeholders: All placeholder nodes in graph order.
            node_stage: Stage assignment accumulator to fill.
            node_phase: Phase assignment accumulator to fill.
            state_fqns: FQNs of the traced state entries (params/buffers).
            stage_of_fqn: Module FQN -> owning stage map.
            num_state_inputs: Number of leading state placeholders.
            run_ctx: This rank's PP execution context.

        Returns:
            ``(state_phs, deferred_state, stage_state_indices,
            user_input_phs)``. ``deferred_state`` lists root-level state
            indices whose stage is resolved later from their consumers.
        """
        state_phs: List[fx.Node] = []
        deferred_state: List[int] = []
        stage_state_indices: List[int] = []
        for idx, ph in enumerate(placeholders):
            node_phase[ph] = _FWD
            if idx < num_state_inputs:
                stage = self._state_stage(state_fqns[idx], stage_of_fqn)
                state_phs.append(ph)
                if stage is None:
                    deferred_state.append(idx)
                else:
                    node_stage[ph] = stage
                    if stage in run_ctx.stage_indices:
                        stage_state_indices.append(idx)
        user_input_phs = list(placeholders[num_state_inputs:])
        return state_phs, deferred_state, stage_state_indices, user_input_phs

    @staticmethod
    def _route_user_inputs(
        user_input_phs: List[fx.Node],
        node_stage: Dict[fx.Node, int],
        num_stages: int,
    ) -> Tuple[List[int], List[Tuple[int, ...]]]:
        """Assign each user-input placeholder to the stages consuming it.

        Runs after the fwd/bwd classification, so every consumer node
        already carries its final stage (user inputs are deliberately not
        anchors — see ``_classify_graph``). Every rank receives the full
        flattened input list, so an input consumed on several stages (an
        embedding's token ids reused by its backward, a mask/position ids
        shared by many layers) is replicated directly to each consumer with
        no P2P. An input consumed by NO node (an ignored kwarg — the
        hand-built test fixtures' ``y``, an ``epoch`` scalar train_fn never
        reads) is warned about and routed to the last stage, where unused
        inputs have always ridden.

        Args:
            user_input_phs: User-input placeholders in stub arg order.
            node_stage: Final per-node stage assignment (fwd+bwd done).
            num_stages: Total PP stage count.

        Returns:
            ``(primary_stages, stage_sets)`` in stub arg order.
            ``primary_stages[i]`` is the first consumer stage (kept for
            diagnostics and backward compatibility); ``stage_sets[i]`` is
            every stage that consumes the input.
        """
        primary: List[int] = []
        stage_sets: List[Tuple[int, ...]] = []
        for ph in user_input_phs:
            consumer_stages = {
                node_stage[u]
                for u in ph.users
                if u.op != "output" and node_stage.get(u) is not None
            }
            if not consumer_stages:
                _LOG.warning(
                    "Model input '%s' is not consumed by the traced graph — "
                    "routing it to the last stage with the other unused "
                    "inputs (a misspelled keyword argument would leave its "
                    "tensor unused too)",
                    ph.name,
                )
                consumers = (num_stages - 1,)
            else:
                consumers = tuple(sorted(consumer_stages))
            node_stage[ph] = consumers[0]
            primary.append(consumers[0])
            stage_sets.append(consumers)
            _LOG.info(
                "User input '%s' routed to stages %s of %s",
                ph.name,
                consumers,
                num_stages,
            )
        return primary, stage_sets

    def _classify_forward_nodes(
        self,
        graph: fx.Graph,
        state_ph_set: Set[fx.Node],
        stage_of_fqn: Dict[str, int],
        num_stages: int,
        node_stage: Dict[fx.Node, int],
        node_phase: Dict[fx.Node, str],
    ) -> None:
        """Assign stages to forward nodes in topological order.

        Anchors: module stack, then state-ph args, then max-args over
        tensor inputs, falling back to resolved scalar inputs when no
        tensor stage is known. Leftover root-level glue rides with its
        consumers (reverse topo), else the last stage.
        """
        floating: List[fx.Node] = []
        for node in graph.nodes:
            if node.op in ("placeholder", "output"):
                continue
            phase = _BWD if node.meta.get("autograd_backward", False) else _FWD
            if phase == _FWD:
                for arg in _iter_node_args(node):
                    if node_phase.get(arg) == _BWD:
                        phase = _BWD
                        break
            node_phase[node] = phase
            if phase == _FWD:
                stage = self._resolve_fwd_stage(
                    node, node_stage, state_ph_set, stage_of_fqn
                )
                if stage is None:
                    floating.append(node)
                else:
                    node_stage[node] = stage

        self._assign_floating_nodes(floating, num_stages, node_stage)

    def _resolve_fwd_stage(
        self,
        node: fx.Node,
        node_stage: Dict[fx.Node, int],
        state_ph_set: Set[fx.Node],
        stage_of_fqn: Dict[str, int],
    ) -> Optional[int]:
        """Resolve a forward node's stage anchor.

        Priority: module stack, then state-ph args, then max-args over
        tensor inputs, falling back to resolved scalar inputs when no
        tensor stage is known. ``None`` means root-level glue to be resolved
        from its consumers (see ``_assign_floating_nodes``).
        """
        stage = self._stage_from_stack(node, stage_of_fqn)
        if stage is None:
            stage = self._stage_from_state_arg(node, node_stage, state_ph_set)
        if stage is None:
            arg_stages = _preferred_arg_stages(node, node_stage)
            if arg_stages:
                stage = max(arg_stages)
        return stage

    @staticmethod
    def _assign_floating_nodes(
        floating: List[fx.Node],
        num_stages: int,
        node_stage: Dict[fx.Node, int],
    ) -> None:
        """Resolve unanchored nodes in reverse topological order once their users have stages."""
        for node in reversed(floating):
            consumer_stages = {
                node_stage[u]
                for u in node.users
                if u.op != "output" and node_stage.get(u) is not None
            }
            node_stage[node] = (
                min(consumer_stages) if consumer_stages else num_stages - 1
            )

    def _classify_backward_nodes(
        self,
        graph: fx.Graph,
        state_ph_set: Set[fx.Node],
        num_stages: int,
        node_stage: Dict[fx.Node, int],
        node_phase: Dict[fx.Node, str],
        stage_of_fqn: Dict[str, int],
    ) -> None:
        """Assign stages to backward nodes in topological order.

        Recomputed nodes follow their original forward stage so that ragged
        routing stays local. Other nodes follow the earliest tensor input, falling back
        to scalar inputs for shape arithmetic. Gradients
        born downstream are shipped down during the backward sweep, and
        upstream activations arrive as replayed forward outputs. Weight-
        gradient nodes that consume early activations are corrected by
        the positional anchor (the param's stage owns its grad).
        """
        floating: List[fx.Node] = []
        forward_stages = {
            node.name: stage for node, stage in node_stage.items() if node_phase.get(node) == _FWD
        }
        for node in graph.nodes:
            if node.op in ("placeholder", "output"):
                continue
            if node_phase[node] != _BWD:
                continue
            original = node.meta.get("ac_recomputed_from")
            if original is not None:
                stage = forward_stages.get(original)
                if stage is None:
                    # Checkpointing can erase the original after redirecting its last user.
                    stage = self._resolve_fwd_stage(node, node_stage, state_ph_set, stage_of_fqn)
            else:
                stage = self._stage_from_state_arg(node, node_stage, state_ph_set)
                if stage is None:
                    stage = min(_preferred_arg_stages(node, node_stage), default=None)
            if stage is None:
                # Input-free factories such as topk backward's zeros need the scatter's stage.
                floating.append(node)
            else:
                node_stage[node] = stage

        self._assign_floating_nodes(floating, num_stages, node_stage)

    def _assign_deferred_state(
        self,
        deferred_state: List[int],
        state_phs: List[fx.Node],
        state_fqns: Sequence[str],
        node_stage: Dict[fx.Node, int],
        owned_stages: Sequence[int],
        stage_state_indices: List[int],
    ) -> None:
        """Assign root-level state to the stage of its (single) consumer.

        Multi-stage consumption is the RoPE-cache-shaped error case and
        fails with an actionable message.
        """
        owned = set(owned_stages)
        for idx in deferred_state:
            ph = state_phs[idx]
            consumer_stages = {node_stage[u] for u in ph.users if u.op != "output"}
            if len(consumer_stages) > 1:
                raise ValueError(
                    f"Root-level state '{state_fqns[idx]}' is consumed by "
                    f"stages {sorted(consumer_stages)} — v1 requires state "
                    f"to live under a single stage's module (e.g. move a "
                    f"shared RoPE cache under a per-stage module or split "
                    f"it per stage)"
                )
            stage = next(iter(consumer_stages), 0)
            node_stage[ph] = stage
            if stage in owned:
                stage_state_indices.append(idx)
            _LOG.info(
                "Root-level state '%s' assigned to stage %s by its consumer",
                state_fqns[idx],
                stage,
            )

    def _state_stage(self, fqn: str, stage_of_fqn: Dict[str, int]) -> Optional[int]:
        """Stage of a state entry via longest-ancestor walk over its FQN."""
        parts = fqn.split(".")
        for i in range(len(parts) - 1, 0, -1):
            stage = stage_of_fqn.get(".".join(parts[:i]))
            if stage is not None:
                return stage
        return stage_of_fqn.get(fqn)

    def _stage_from_stack(
        self, node: fx.Node, stage_of_fqn: Dict[str, int]
    ) -> Optional[int]:
        """Stage from ``nn_module_stack``, innermost module first."""
        for fqn in _innermost_fqns(node):
            stage = stage_of_fqn.get(fqn)
            if stage is not None:
                return stage
        return None

    def _stage_from_state_arg(
        self,
        node: fx.Node,
        node_stage: Dict[fx.Node, int],
        state_ph_set: Set[fx.Node],
    ) -> Optional[int]:
        """Stage from a state-placeholder argument, if any.

        Post-trace inserts (FSDP collectives, weight-grad compute) reference
        their owning stage's parameters — a state placeholder arg pins the
        node to that stage. Generic argument inheritance is deliberately
        NOT done here: it would let an early-stage argument pull a node
        against the dataflow (see the max/min-args rules in
        ``_classify_graph``).
        """
        for arg in _iter_node_args(node):
            if arg in state_ph_set:
                return node_stage.get(arg)
        return None

    @staticmethod
    def _propagate_anchor_stages(
        graph_module: fx.GraphModule,
        node_stage: Dict[fx.Node, int],
        node_phase: Dict[fx.Node, str],
    ) -> None:
        """Pull bwd args up to anchored consumers (one reverse-topo pass).

        A bwd value consumed by a DOWNSTREAM-stage bwd node must be
        recomputed there: gradients flow downstream -> upstream, so a
        downstream consumer cannot receive an upstream-born bwd value in
        time (its own bwd sweep runs first). Fwd-phase args are untouched —
        they arrive as replayed forward outputs; downstream-born args are
        untouched — they arrive via the grad crossings.

        A single REVERSE topological sweep reaches the fixpoint: a node is
        visited only after every user of it has been visited and pulled it
        to its final stage, so the node propagates its final value to its
        own args. The previous iterate-to-fixpoint loop was quadratic in
        the worst case on large joint graphs.
        """
        # Validate the proposed moves before committing any of them. A
        # downstream backward cannot wait for an upstream stage to re-gather
        # its parameters, and moving the gather would orphan its local shard.
        moves: Dict[fx.Node, int] = {}
        for node in reversed(list(graph_module.graph.nodes)):
            if node.op in ("placeholder", "output"):
                continue
            if node_phase.get(node) != _BWD:
                continue
            stage = moves.get(node, node_stage.get(node))
            if stage is None:
                continue
            for arg in _iter_node_args(node):
                if node_phase.get(arg) != _BWD or node_stage.get(arg) is None:
                    continue
                if moves.get(arg, node_stage[arg]) >= stage:
                    continue
                if arg.meta.get("comm_type") == "fsdp_all_gather_backward" or _is_fsdp_grad_machinery(arg):
                    raise ValueError(
                        f"Backward node '{node.name}' on stage {stage} requires "
                        f"stage-local FSDP node '{arg.name}' for parameter "
                        f"'{arg.meta.get('param_name')}' on stage {node_stage[arg]}. "
                        "Backward values cannot flow to a later pipeline stage."
                    )
                moves[arg] = stage
        node_stage.update(moves)
        PpPass._localize_boundary_projections(graph_module.graph, node_stage, node_phase)

    @staticmethod
    def _localize_boundary_projections(
        graph: fx.Graph, node_stage: Dict[fx.Node, int], node_phase: Dict[fx.Node, str]
    ) -> None:
        """Project on the sender unless the same receiver needs the whole sequence."""
        for source in graph.nodes:
            if source.op in ("placeholder", "output") or not isinstance(source.meta.get("val"), (tuple, list)):
                continue
            owner = node_stage[source]
            remote: Dict[int, List[fx.Node]] = {}
            for user in source.users:
                if user.op != "output" and node_stage[user] != owner:
                    remote.setdefault(node_stage[user], []).append(user)
            for receiver, users in remote.items():
                if all(user.target is operator.getitem and isinstance(user.args[1], int) for user in users):
                    PpPass._move_projections(graph, source, users, node_stage, node_phase)
                else:
                    PpPass._reuse_received_sequence(graph, source, receiver, node_stage, node_phase)

    @staticmethod
    def _reuse_received_sequence(
        graph: fx.Graph, source: fx.Node, receiver: int,
        node_stage: Dict[fx.Node, int], node_phase: Dict[fx.Node, str],
    ) -> None:
        """Read already-projected items from a sequence the receiver gets anyway."""
        for item in list(source.users):
            if item.target is not operator.getitem or node_stage.get(item) != node_stage[source]:
                continue
            if not isinstance(item.args[1], int):
                continue
            for user in list(item.users):
                if user.op == "output" or node_stage[user] != receiver:
                    continue
                with graph.inserting_before(user):
                    local = graph.call_function(operator.getitem, item.args)
                local.meta = item.meta.copy()
                node_stage[local] = receiver
                node_phase[local] = node_phase[user]
                user.replace_input_with(item, local)

    @staticmethod
    def _move_projections(
        graph: fx.Graph, source: fx.Node, users: List[fx.Node],
        node_stage: Dict[fx.Node, int], node_phase: Dict[fx.Node, str],
    ) -> None:
        """Keep direct gradient outputs anchored to their parameter stage."""
        owner = node_stage[source]
        for node in users:
            index = node.args[1]
            if any(user.op == "output" for user in node.users):
                with graph.inserting_before(node):
                    projection = graph.call_function(operator.getitem, (source, index))
                projection.meta = node.meta.copy()
                node_phase[projection] = node_phase[source]
                node_stage[projection] = owner
                if isinstance(node.meta.get("val"), torch.Tensor):
                    node.target = torch.ops.aten.alias.default
                    node.args = (projection,)
                else:
                    # Preserve the output node for non-tensor projections too.
                    node.args = ((projection,), 0)
            else:
                node_stage[node] = owner
                node_phase[node] = node_phase[source]

    # ------------------------------------------------------------------
    # Boundary detection
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_adjacent_dataflow(
        graph_module: fx.GraphModule,
        node_stage: Dict[fx.Node, int],
        node_phase: Dict[fx.Node, str],
        user_input_phs: Optional[Set[fx.Node]] = None,
    ) -> None:
        """Reject dataflow v1 cannot ship before it reaches the slice copy.

        v1 ships forward activations toward HIGHER stages and backward
        gradients toward LOWER stages, between NEIGHBOURING stages only. Two
        shapes have no route and must fail up front instead of dying later
        inside ``_copy_node`` / the fwd-output assembly with a generic
        "outside this stage's slice" error:

        * ``abs(producer - consumer) > 1`` — the value would have to transit
          intermediate stages untouched (e.g. a dense skip across 2+ cuts).
        * a forward-phase value produced on stage ``j`` and consumed on stage
          ``k < j`` — the forward pass never moves activations backwards. This
          is exactly the shape produced when a decoder-loop-shared module (a
          RoPE/position-embedding sibling consumed by every layer) is pinned to
          a single later stage by the stage plan; such a module has to be
          recomputed on every stage or kept out of the pipeline split.

        Backward-phase edges are exempt from the direction check: gradients
        legitimately flow from a later stage's producer to an earlier stage's
        consumer, and the ``abs`` rule already bounds the distance.

        User-input placeholders are exempt from both checks: every rank
        receives the full flattened input list, so ``_route_user_inputs``
        intentionally replicates an input consumed by several (possibly
        non-adjacent) stages instead of shipping it over P2P. State
        placeholders are still checked (a parameter must stay on the stage the
        plan assigned it to).

        Raises:
            ValueError: When any producer-consumer pair spans more than one
                stage cut, or when a forward value crosses a cut backwards.
        """
        user_input_phs = user_input_phs or set()
        for node in graph_module.graph.nodes:
            if node.op == "output":
                continue
            producer = node_stage.get(node)
            if producer is None:
                continue
            replicated = node in user_input_phs
            for user in node.users:
                if user.op == "output":
                    continue
                consumer = node_stage.get(user)
                if consumer is None:
                    continue
                if not replicated and abs(consumer - producer) > 1:
                    raise ValueError(
                        f"Value '{node.name}' is produced on stage {producer} "
                        f"but consumed on stage {consumer}: v1 ships boundary "
                        f"values between neighbouring stages only. A skip "
                        f"connection spanning 2+ stages or a stage plan that "
                        f"leaves modules unattributed produces this — adjust "
                        f"pipeline.split_points so the dataflow crosses one cut "
                        f"at a time."
                    )
                if (
                    not replicated
                    and node_phase.get(node) == _FWD
                    and node_phase.get(user) == _FWD
                    and consumer < producer
                ):
                    raise ValueError(
                        f"Forward value '{node.name}' is produced on stage "
                        f"{producer} but consumed on the earlier stage "
                        f"{consumer}: the forward pass only ships activations "
                        f"toward higher stages. A module shared across the "
                        f"decoder loop (e.g. a rotary/position-embedding "
                        f"sibling of the layer container) is assigned to a "
                        f"single later stage by the stage plan; recompute it "
                        f"on every stage or keep it out of the pipeline split."
                    )

    def _anchor_grad_outputs(
        self,
        graph_module: fx.GraphModule,
        node_stage: Dict[fx.Node, int],
        stage_of_fqn: Dict[str, int],
        state_fqns: Sequence[str],
        model: Optional[nn.Module],
    ) -> None:
        """Pin each gradient-output node to its parameter's stage.

        Gradient-output node i differentiates the i-th trainable parameter
        (positional mapping, mirroring the tracer); it runs on the stage
        owning that parameter even when min-args would place it upstream
        (a later stage's weight-grad consumes an earlier stage's
        activation, replayed from the forward outputs).
        """
        output = next((n for n in graph_module.graph.nodes if n.op == "output"), None)
        if output is None or model is None:
            return
        returned = output.args[0]
        if not isinstance(returned, (list, tuple)):
            return
        state_is_param = getattr(
            graph_module, "state_is_param", [True] * len(state_fqns)
        )
        trainable = self._trainable_state_indices(state_fqns, state_is_param, model)
        for i, grad_node in enumerate(returned[1:]):
            if i >= len(trainable) or not isinstance(grad_node, fx.Node):
                continue
            pstage = self._state_stage(state_fqns[trainable[i]], stage_of_fqn)
            if pstage is not None:
                node_stage[grad_node] = pstage
                self._pin_grad_reduction_chain(grad_node, pstage, node_stage)

    @staticmethod
    def _pin_grad_reduction_chain(
        grad_node: fx.Node, stage: int, node_stage: Dict[fx.Node, int]
    ) -> None:
        """Pin an FSDP gradient-reduction chain to its parameter's stage.

        ``FSDPPass._build_grad_reduction_nodes`` emits ``mul``/pad ->
        ``reduce_scatter`` (or replicated ``all_reduce``) -> ``wait`` after the
        autograd gradient and tags each node with ``comm_type`` /
        ``fsdp_reduce_scatter_prepare`` / ``fsdp_grad_reduction_prepare`` /
        ``wait_for``. The autograd node's ``nn_module_stack`` reflects the
        forward op that produced the *output* gradient, so at a stage cut the
        whole reduction chain can be classified onto the downstream stage while
        the parameter it shards lives upstream. Pinning every tagged node in the
        chain to the parameter's stage keeps the collective on the correct
        (per-stage) DP group; the untagged autograd values feeding the chain
        stay where they are and cross as ordinary boundary gradients.

        Args:
            grad_node: The gradient-output node (after FSDP reduction).
            stage: The stage owning the parameter this gradient belongs to.
            node_stage: Per-node stage map updated in place.
        """
        stack = [grad_node]
        while stack:
            node = stack.pop()
            if not _is_fsdp_grad_machinery(node):
                continue
            if node_stage.get(node) != stage:
                node_stage[node] = stage
            for arg in node.args:
                if isinstance(arg, fx.Node):
                    stack.append(arg)

    @staticmethod
    def _crossing_values(
        nodes: List[fx.Node],
        node_stage: Dict[fx.Node, int],
        node_phase: Dict[fx.Node, str],
        producer: int,
        consumer: int,
        phase: Optional[str],
    ) -> List[fx.Node]:
        """Values produced by ``producer`` and consumed by ``consumer``.

        FSDP/EDP gradient-reduction machinery is skipped: it is stage-local and
        must never be shipped as an inter-stage boundary value.

        Args:
            nodes: Candidate graph nodes (placeholders/outputs excluded).
            node_stage: Per-node stage map.
            node_phase: Per-node ``fwd``/``bwd`` phase map.
            producer: Stage that produces the value.
            consumer: Stage that consumes it.
            phase: ``"fwd"``/``"bwd"`` filter, or ``None`` to match either
                (backward crossings may carry gradients as well as
                functionalized forward views).

        Returns:
            Crossing nodes in graph topological order.
        """
        found: List[fx.Node] = []
        for node in nodes:
            if node_stage.get(node) != producer:
                continue
            if _is_fsdp_grad_machinery(node):
                continue
            if phase is not None and node_phase.get(node) != phase:
                continue
            if any(node_stage.get(user) == consumer for user in node.users):
                found.append(node)
        return found

    def _find_boundaries(  # pylint: disable=too-many-locals
        self,
        graph_module: fx.GraphModule,
        node_stage: Dict[fx.Node, int],
        node_phase: Dict[fx.Node, str],
        num_stages: int,
        stage_idx: int,
        user_input_phs: Sequence[fx.Node],
        user_input_stage_sets: Sequence[Sequence[int]],
    ) -> _Boundaries:
        """Locate the value lists crossing this virtual stage's cuts.

        Returns:
            The ``_Boundaries`` lists, all in joint-graph topological order
            so the producer and consumer of a cut agree on P2P ordering.
            See ``_Boundaries`` for the per-field semantics.
        """
        k = stage_idx
        is_last = k == num_stages - 1
        nodes = [
            n for n in graph_module.graph.nodes if n.op not in ("placeholder", "output")
        ]

        def crossing(
            producer: int, consumer: int, phase: Optional[str]
        ) -> List[fx.Node]:
            """Values produced by one stage and consumed by another.

            Args:
                producer: Stage that produces the value.
                consumer: Stage that consumes it.
                phase: Optional phase filter (``"fwd"``/``"bwd"``).
            """
            return self._crossing_values(
                nodes, node_stage, node_phase, producer, consumer, phase
            )

        # FWD-phase only: values born in this stage's forward sweep and
        # consumed downstream. Bwd-phase values cannot ship forward (they
        # do not exist yet during the forward sweep); downstream-born
        # gradients flow back via grad crossings below.
        act_in_list = crossing(k - 1, k, _FWD) if k > 0 else []
        act_out_list = [] if is_last else crossing(k, k + 1, _FWD)
        # Backward crossings are phase-AGNOSTIC: besides plain gradients,
        # functionalized views (fwd nodes) can be consumed by an earlier
        # stage's backward (weight-grad compute) — those values flow back
        # during the backward sweep just the same.
        grad_in_list = [] if is_last else crossing(k + 1, k, None)
        grad_out_list = crossing(k, k - 1, None) if k > 0 else []

        # Forward-phase values the backward references. Stage-owned
        # placeholders (state / routed user inputs of this stage) may appear
        # and round-trip through the forward outputs; foreign placeholders
        # cannot be shipped and fail loudly during the slice copy.
        stage_owned_phs = {
            p
            for p in graph_module.graph.nodes
            if p.op == "placeholder" and node_stage.get(p) == k
        }
        stage_owned_phs.update(
            ph
            for ph, stages in zip(user_input_phs, user_input_stage_sets)
            if k in stages
        )
        saved = self._collect_saved_values(
            nodes,
            node_stage,
            node_phase,
            k,
            stage_owned_phs,
            set(act_in_list),
            grad_out_list,
        )
        return _Boundaries(
            act_in=act_in_list,
            act_out=act_out_list,
            grad_in=grad_in_list,
            grad_out=grad_out_list,
            saved=saved,
        )

    @staticmethod
    def _collect_saved_values(
        nodes: List[fx.Node],
        node_stage: Dict[fx.Node, int],
        node_phase: Dict[fx.Node, str],
        stage_idx: int,
        stage_owned_phs: Set[fx.Node],
        act_in_set: Set[fx.Node],
        grad_out_list: List[fx.Node],
    ) -> List[fx.Node]:
        """Forward-phase values this stage's backward references.

        Stage-owned placeholders (state / routed user inputs of this stage)
        may appear and round-trip through the forward outputs; foreign
        placeholders cannot be shipped and fail loudly during the slice
        copy. Fwd-phase values this stage must ship BACKWARD (consumed by
        the previous stage's backward) ride the fwd outputs as
        pass-throughs: computed once in the fwd subgraph, replayed into
        the bwd subgraph, and appended to its outputs.
        """
        saved: List[fx.Node] = []
        seen: Set[fx.Node] = set()
        for node in nodes:
            if node_phase[node] != _BWD or node_stage[node] != stage_idx:
                continue
            for arg in _iter_node_args(node):
                if not isinstance(arg, fx.Node) or arg in seen:
                    continue
                # Fwd-phase values replay from the fwd outputs; bwd-phase
                # values are only shippable when they arrived as boundary
                # inputs (e.g. gradient-shape sym_size scalars).
                if node_phase.get(arg) != _FWD and arg not in act_in_set:
                    continue
                if arg.op == "placeholder":
                    if arg not in stage_owned_phs:
                        continue
                elif node_stage[arg] > stage_idx:
                    # Downstream forward values arrive via grad_in during backward.
                    continue
                seen.add(arg)
                saved.append(arg)
        for v in grad_out_list:
            if node_phase[v] == _FWD and v not in seen:
                seen.add(v)
                saved.append(v)
        return saved

    # ------------------------------------------------------------------
    # Subgraph construction
    # ------------------------------------------------------------------

    @staticmethod
    def _unique(name: str, used: Set[str]) -> str:
        """Return ``name`` (or a suffixed variant) not yet in ``used``."""
        candidate = name
        suffix = 1
        while candidate in used:
            candidate = f"{name}_{suffix}"
            suffix += 1
        used.add(candidate)
        return candidate

    def _copy_node(
        self,
        builder: _SubgraphBuilder,
        node: fx.Node,
    ) -> None:
        """Copy ``node`` into ``builder.g``, remapping args through the
        builder's env/foreign maps.

        ``env`` maps already-copied same-slice nodes; ``foreign`` maps
        boundary values to their placeholder stand-ins. The copy is
        registered under ``builder.env[node]``; nothing is returned —
        callers consume the copy through the builder's maps.
        """
        if node.op == "get_attr":
            raise ValueError(
                f"Unexpected get_attr node '{node.name}' — the tracer "
                f"contracts parameters/buffers to be static placeholders"
            )

        def map_fn(a: Any) -> Any:
            """Remap a single arg: env first, then foreign placeholders."""
            return builder.resolve(a, node.name) if isinstance(a, fx.Node) else a

        new_args = fx.map_arg(node.args, map_fn)
        new_kwargs = fx.map_arg(node.kwargs, map_fn)
        new_node = builder.g.create_node(node.op, node.target, new_args, new_kwargs)
        new_node.meta = dict(node.meta)
        builder.env[node] = new_node

    def _build_fwd_graph(
        self,
        graph_module: fx.GraphModule,
        split: _StageSplit,
        boundaries: _Boundaries,
        stage_idx: int,
        num_stages: int,
        state_indices: Sequence[int],
        state_fqns: Sequence[str],
        metric_nodes: Sequence[fx.Node] = (),
    ) -> Tuple[fx.GraphModule, List[fx.Node]]:
        """Build one virtual stage's forward subgraph.

        Outputs: ``(*act_out, *saved)`` for non-last stages, ``(loss,
        *saved, *metrics)`` for the last one — where ``saved`` contains every
        forward-phase value the backward references that is not already
        crossing. The schedule ships the crossing prefix and replays the
        full output tuple into the backward subgraph.

        Returns:
            ``(fwd_gm, fwd_out_orig)`` — the subgraph module together with
            the ORIGINAL nodes at each output position, so the backward
            builder can key its placeholder mapping on them.
        """
        is_last = stage_idx == num_stages - 1
        builder = _SubgraphBuilder(g=fx.Graph(), used=set(), env={}, foreign={})

        self._create_fwd_placeholders(
            builder, split, boundaries, stage_idx, state_indices, state_fqns
        )

        for node in graph_module.graph.nodes:
            if node.op in ("placeholder", "output"):
                continue
            if split.node_phase[node] != _FWD or split.node_stage[node] != stage_idx:
                continue
            self._copy_node(builder, node)

        loss_node = self._loss_node(graph_module)
        out_orig = self._resolve_fwd_outputs(
            boundaries.act_out,
            boundaries.saved,
            loss_node,
            is_last,
            metric_nodes if is_last else (),
        )
        out_nodes = [
            builder.env[n] if n in builder.env else builder.foreign[n] for n in out_orig
        ]
        builder.g.output(tuple(out_nodes))
        return fx.GraphModule(nn.Module(), builder.g), out_orig

    def _create_fwd_placeholders(
        self,
        builder: _SubgraphBuilder,
        split: _StageSplit,
        boundaries: _Boundaries,
        stage_idx: int,
        state_indices: Sequence[int],
        state_fqns: Sequence[str],
    ) -> None:
        """Create the fwd subgraph's placeholders (state / boundary / inputs).

        Incoming boundary values (virtual stage > 0) become placeholders;
        each stage additionally takes the user inputs routed to it (stage 0
        typically the feature batch, the last stage the labels; see
        ``_route_user_inputs``).
        """
        for i, orig_idx in enumerate(state_indices):
            ph = builder.g.placeholder(
                self._unique(_sanitize(state_fqns[i]), builder.used)
            )
            ph.meta = dict(split.state_phs[orig_idx].meta)
            builder.env[split.state_phs[orig_idx]] = ph

        for i, act in enumerate(boundaries.act_in):
            ph = builder.g.placeholder(self._unique(f"pp_act_in_{i}", builder.used))
            ph.meta = dict(act.meta)
            builder.foreign[act] = ph

        for i, (ph, stages) in enumerate(
            zip(split.user_input_phs, split.user_input_stage_sets)
        ):
            if stage_idx not in stages:
                continue
            in_ph = builder.g.placeholder(self._unique(f"pp_input_{i}", builder.used))
            in_ph.meta = dict(ph.meta)
            builder.env[ph] = in_ph

    @staticmethod
    def _resolve_fwd_outputs(
        act_out_list: List[fx.Node],
        saved: List[fx.Node],
        loss_node: Optional[fx.Node],
        is_last: bool,
        metric_nodes: Sequence[fx.Node] = (),
    ) -> List[fx.Node]:
        """Order the fwd subgraph's outputs: boundary values first, then saved.

        The last stage additionally exports the traced ``loss_dict`` metrics
        at the very tail, so the schedule can reduce and publish them next to
        the loss.
        """
        if is_last:
            if loss_node is None:
                raise ValueError("Last PP stage requires a loss node in the output")
            out_orig: List[fx.Node] = [loss_node]
        else:
            if not act_out_list:
                raise ValueError(
                    "Stage ships no boundary values but is not the last "
                    "stage — the stage plan does not cut the graph"
                )
            out_orig = list(act_out_list)

        crossing_ids = {id(v) for v in act_out_list}
        for node in saved:
            if id(node) in crossing_ids or (is_last and node is loss_node):
                continue
            out_orig.append(node)
        if is_last:
            # Append every metric at the very tail (even one that repeats an
            # earlier output) so the schedule's trailing ``num_metric_outputs``
            # slice always lines up with the traced ``loss_dict_keys`` order.
            out_orig.extend(metric_nodes)
        return out_orig

    def _build_bwd_graph(
        self,
        graph_module: fx.GraphModule,
        split: _StageSplit,
        boundaries: _Boundaries,
        stage_idx: int,
        num_stages: int,
        state_indices: Sequence[int],
        state_fqns: Sequence[str],
        fwd_out_orig: List[fx.Node],
        trainable_indices: List[int],
    ) -> fx.GraphModule:
        """Build one virtual stage's backward subgraph.

        Placeholders: ``(*state, *grad_in, *fwd_outputs)`` — the schedule
        passes the received boundary gradients and then the forward
        outputs verbatim (on the last stage a single ``ones_like(loss)``
        takes the gradient slots' place). Outputs: ``(*param_grads,)``
        plus the boundary gradients for every stage except stage 0.
        """
        builder = _SubgraphBuilder(g=fx.Graph(), used=set(), env={}, foreign={})
        self._create_bwd_placeholders(
            builder,
            graph_module,
            split,
            boundaries,
            stage_idx,
            num_stages,
            state_indices,
            state_fqns,
            fwd_out_orig,
        )

        stage_bwd_set = self._collect_stage_bwd_nodes(
            graph_module.graph, split.node_stage, split.node_phase, stage_idx
        )

        # Gradient-output nodes of this stage's trainable params (by state
        # index identity, not module attribution — post-trace inserts like
        # zeros_like carry no module stack). A LIST — output order is the
        # positional gradient contract; only membership uses the set.
        stage_grad_nodes = self._stage_grad_nodes(
            graph_module.graph, trainable_indices, set(state_indices)
        )
        stage_grad_set = set(stage_grad_nodes)

        for node in graph_module.graph.nodes:
            if node.op in ("placeholder", "output"):
                continue
            if node not in stage_bwd_set and node not in stage_grad_set:
                continue
            self._copy_node(builder, node)

        out_nodes = [builder.env[gn] for gn in stage_grad_nodes]
        # Forward values sent upstream are replayed through saved placeholders.
        out_nodes.extend(builder.resolve(gn, f"stage {stage_idx} grad_out") for gn in boundaries.grad_out)
        builder.g.output(tuple(out_nodes))
        return fx.GraphModule(nn.Module(), builder.g)

    @staticmethod
    def _collect_stage_bwd_nodes(
        graph: fx.Graph,
        node_stage: Dict[fx.Node, int],
        node_phase: Dict[fx.Node, str],
        stage_idx: int,
    ) -> Set[fx.Node]:
        """Bwd-phase nodes owned by ``stage_idx``, as a set.

        Membership is probed once per graph node by ``_build_bwd_graph``
        and real joint graphs carry tens of thousands of nodes.
        """
        return {
            node
            for node in graph.nodes
            if node.op not in ("placeholder", "output")
            and node_phase[node] == _BWD
            and node_stage[node] == stage_idx
        }

    def _create_bwd_placeholders(
        self,
        builder: _SubgraphBuilder,
        graph_module: fx.GraphModule,
        split: _StageSplit,
        boundaries: _Boundaries,
        stage_idx: int,
        num_stages: int,
        state_indices: Sequence[int],
        state_fqns: Sequence[str],
        fwd_out_orig: List[fx.Node],
    ) -> None:
        """Create the bwd subgraph's placeholders (state / grads / fwd outs).

        The schedule passes the received boundary gradients and then the
        forward outputs verbatim (on the last stage a single
        ``ones_like(loss)`` takes the gradient slots' place). The
        ``foreign`` entries double as the remap for backward nodes
        referencing forward values.
        """
        for i, orig_idx in enumerate(state_indices):
            ph = builder.g.placeholder(
                self._unique(_sanitize(state_fqns[i]), builder.used)
            )
            ph.meta = dict(split.state_phs[orig_idx].meta)
            builder.env[split.state_phs[orig_idx]] = ph

        for i, grad in enumerate(boundaries.grad_in):
            ph = builder.g.placeholder(self._unique(f"pp_grad_in_{i}", builder.used))
            ph.meta = dict(grad.meta)
            builder.foreign[grad] = ph
        if not boundaries.grad_in and stage_idx == num_stages - 1:
            # Last stage: the schedule feeds ones_like(loss) into the
            # single gradient slot.
            ph = builder.g.placeholder(self._unique("pp_grad_ones", builder.used))
            loss = self._loss_node(graph_module)
            if loss is not None:
                ph.meta = dict(loss.meta)

        # One placeholder per forward output, same order — the schedule
        # passes the forward outputs verbatim after the gradients.
        for orig in fwd_out_orig:
            ph = builder.g.placeholder(
                self._unique(f"pp_fwd_{orig.name}", builder.used)
            )
            ph.meta = dict(orig.meta)
            builder.foreign[orig] = ph

    @staticmethod
    def _stage_grad_nodes(
        graph: fx.Graph, trainable_indices: List[int], stage_state_set: Set[int]
    ) -> List[fx.Node]:
        """Gradient-output nodes of the stage's trainable params."""
        output = next((n for n in graph.nodes if n.op == "output"), None)
        returned = output.args[0] if output is not None else []
        stage_grad_nodes: List[fx.Node] = []
        for i, grad_node in enumerate(returned[1:]):
            if i >= len(trainable_indices):
                break
            if trainable_indices[i] in stage_state_set:
                stage_grad_nodes.append(grad_node)
        return stage_grad_nodes

    # ------------------------------------------------------------------
    # Live model pruning
    # ------------------------------------------------------------------

    def _prune_live_model(self, model: nn.Module, keep_fqns: List[str]) -> None:
        """Remove foreign-stage submodules from the live model in place.

        Mirrors torchtitan's ``_split_module`` (``None``-out unkept
        children, filter ModuleList/ModuleDict entries) while PRESERVING
        original index keys — reindexing a ModuleList would rename the
        surviving parameters' FQNs and break ``run_traced_graph``'s state
        validation against the sliced ``state_fqns``. Manual plans may cut
        inside a container element; such elements are recursed into
        (mixed subtree), exactly like plain modules.
        """
        keep = set(keep_fqns)

        def is_kept(fqn: str) -> bool:
            """True when ``fqn`` equals or descends from a stage module."""
            return any(fqn == kf or fqn.startswith(kf + ".") for kf in keep)

        def prune_container_child(child: nn.Module, cfqn: str) -> None:
            """Prune a ModuleList/ModuleDict child, preserving index keys.

            Reindexing would rename the surviving parameters' FQNs and break
            ``run_traced_graph``'s state validation. An element is kept
            whole, deleted, or recursed into when a manual plan cuts inside
            it (same rule as plain modules).
            """
            children = child._modules  # pylint: disable=protected-access
            keys = list(children.keys())
            if all(is_kept(f"{cfqn}.{key}") for key in keys):
                return
            for key in keys:
                elem_fqn = f"{cfqn}.{key}"
                if is_kept(elem_fqn):
                    continue
                elem = children[key]
                descendants = [f for f, _ in elem.named_modules() if f]
                if any(is_kept(f"{elem_fqn}.{f}") for f in descendants):
                    prune(elem, elem_fqn + ".")
                else:
                    del children[key]

        def prune_plain_child(
            mod: nn.Module, name: str, child: nn.Module, cfqn: str
        ) -> None:
            """Prune a non-container child: delete it or recurse when mixed."""
            descendants = [f for f, _ in child.named_modules() if f]
            if not descendants:
                # Leaf module (e.g. a bare Linear): keep only if declared.
                if not is_kept(cfqn):
                    setattr(mod, name, None)
                return
            if not any(is_kept(f"{cfqn}.{f}") for f in descendants):
                setattr(mod, name, None)
            else:
                # Mixed subtree (manual plans may cut inside a child).
                prune(child, cfqn + ".")

        def prune(mod: nn.Module, prefix: str) -> None:
            """Recursively prune non-stage children under ``prefix``."""
            for name, child in list(mod.named_children()):
                cfqn = f"{prefix}{name}"
                if is_kept(cfqn):
                    # Declared (or ancestor of a declared) stage module —
                    # keep the whole subtree.
                    continue
                if isinstance(child, (nn.ModuleList, nn.ModuleDict)):
                    prune_container_child(child, cfqn)
                    continue
                prune_plain_child(mod, name, child, cfqn)

        prune(model, "")

    # ------------------------------------------------------------------
    # Schedule + stub installation
    # ------------------------------------------------------------------

    def _trainable_state_indices(
        self,
        state_fqns: Sequence[str],
        state_is_param: Sequence[bool],
        model: Optional[nn.Module],
    ) -> List[int]:
        """Trainable-parameter state indices, mirroring the tracer's order."""
        param_lookup = (
            dict(model.named_parameters(remove_duplicate=False))
            if model is not None
            else {}
        )
        trainable: List[int] = []
        for idx, fqn in enumerate(state_fqns):
            if idx < len(state_is_param) and not state_is_param[idx]:
                continue
            param = param_lookup.get(fqn)
            if param is not None and param.requires_grad:
                trainable.append(idx)
        return trainable

    @staticmethod
    def _value_spec(
        nodes: Sequence[fx.Node], stage_idx: int, kind: str
    ) -> List[Tuple[Any, ...]]:
        """Build the schedule's recv descriptor for a boundary value list.

        Tensor values yield ``("tensor", shape, dtype, device)``; int/SymInt
        scalars (dynamic-shape ``sym_size`` nodes) yield ``("scalar",)``
        and are shipped as 0-d int64 tensors, unwrapped via ``item()``.
        Scalars carry no device of their own — the schedule anchors them to
        the first tensor entry's device, so a non-empty list must contain
        at least one tensor. Whole sequences retain their pytree structure
        in the descriptor so only their non-None leaves need communication.
        """

        def describe(value: Any, name: str) -> Tuple[Any, ...]:
            """Describe a single wire value, keeping optional slots local."""
            if isinstance(value, torch.Tensor):
                return ("tensor", tuple(int(dim) for dim in value.shape), value.dtype, value.device)
            if value is None:
                return ("none",)
            try:
                operator.index(value)
            except TypeError as exc:
                raise ValueError(
                    f"Boundary {kind} value '{name}' on stage {stage_idx} "
                    f"is a non-integer scalar ({type(value).__name__})"
                ) from exc
            return ("scalar",)

        spec = []
        has_tensor = False
        for node in nodes:
            value = node.meta.get("val")
            if value is None:
                raise ValueError(
                    f"Boundary {kind} value '{node.name}' on stage {stage_idx} "
                    "has no 'val' meta (traced without FakeTensor metadata) — cannot size the P2P receive buffer"
                )
            if isinstance(value, (tuple, list)):
                leaves, structure = tree_flatten(value)
                entries = [describe(leaf, node.name) for leaf in leaves]
                spec.append(("tree", structure, entries))
                has_tensor |= any(entry[0] == "tensor" for entry in entries)
            else:
                spec.append(describe(value, node.name))
                has_tensor |= isinstance(value, torch.Tensor)
        if nodes and not has_tensor:
            raise ValueError(
                f"Boundary {kind} list on stage {stage_idx} carries only "
                f"scalar values — no tensor entry to anchor the P2P "
                f"receive device on"
            )
        return spec

    def _build_schedule(
        self,
        stage_graphs: Sequence[_StageGraphs],
        pass_config: PassConfig,
        run_ctx: _RunContext,
        split: _StageSplit,
        trainable_indices: Sequence[int],
        state_positions: Dict[int, int],
        grad_reduction: str = "mean",
        num_metric_outputs: int = 0,
        user_input_ndims: Optional[Sequence[Optional[int]]] = None,
        num_microbatches: Optional[int] = None,
    ) -> PipelineScheduleBase:
        """Assemble this rank's pipeline schedule (``pass_config.pp_schedule``).

        Receive descriptors come from the boundary values' fake-tensor
        ``val`` metas; the send side packs by value type at runtime. The
        single-stage schedules take one graph pair; the interleaved schedule
        takes every virtual stage this rank owns. ``num_microbatches`` selects
        the micro-list input contract (see ``PipelineScheduleBase``).
        """
        schedule_cls = get_schedule_class(pass_config.pp_schedule)
        if issubclass(schedule_cls, ScheduleInterleaved1F1B):
            return self._build_interleaved_schedule(
                schedule_cls,
                stage_graphs,
                pass_config,
                run_ctx,
                split,
                trainable_indices,
                state_positions,
                grad_reduction,
                num_metric_outputs,
                user_input_ndims,
                num_microbatches=num_microbatches,
            )
        if run_ctx.chunks != 1:
            raise ValueError(
                f"pp_chunks={run_ctx.chunks} requires the interleaved "
                f"schedule, got {pass_config.pp_schedule!r}"
            )
        return self._build_single_stage_schedule(
            schedule_cls,
            stage_graphs[0],
            pass_config,
            run_ctx,
            split,
            grad_reduction,
            num_metric_outputs,
            user_input_ndims,
            num_microbatches=num_microbatches,
        )

    def _build_single_stage_schedule(
        self,
        schedule_cls: Any,
        stage: _StageGraphs,
        pass_config: PassConfig,
        run_ctx: _RunContext,
        split: _StageSplit,
        grad_reduction: str = "mean",
        num_metric_outputs: int = 0,
        user_input_ndims: Optional[Sequence[Optional[int]]] = None,
        num_microbatches: Optional[int] = None,
    ) -> PipelineScheduleBase:
        """Build one of the single-virtual-stage schedules (GPipe / 1F1B)."""
        boundaries = stage.boundaries
        stage_idx = stage.stage_idx
        recv_spec = (
            self._value_spec(boundaries.act_in, stage_idx, "activation")
            if stage_idx > 0
            else []
        )
        grad_recv_spec = (
            self._value_spec(boundaries.grad_in, stage_idx, "gradient")
            if stage_idx < run_ctx.num_stages - 1
            else []
        )
        return schedule_cls(
            stage.fwd_gm,
            stage.bwd_gm,
            stage_idx=stage_idx,
            pp_degree=run_ctx.num_stages,
            num_state=len(split.stage_state_fqns),
            num_trainable=len(stage.trainable_indices),
            num_send=len(boundaries.act_out),
            grad_send_count=len(boundaries.grad_out),
            microbatch_size=pass_config.pp_microbatch_size,
            pp_group=run_ctx.group,
            recv_spec=recv_spec,
            grad_recv_spec=grad_recv_spec,
            user_input_stages=split.user_input_stages,
            user_input_stage_sets=split.user_input_stage_sets,
            grad_reduction=grad_reduction,
            num_metric_outputs=num_metric_outputs,
            user_input_ndims=user_input_ndims,
            num_microbatches=num_microbatches,
        )

    def _build_interleaved_schedule(  # pylint: disable=too-many-locals
        self,
        schedule_cls: Any,
        stage_graphs: Sequence[_StageGraphs],
        pass_config: PassConfig,
        run_ctx: _RunContext,
        split: _StageSplit,
        trainable_indices: Sequence[int],
        state_positions: Dict[int, int],
        grad_reduction: str = "mean",
        num_metric_outputs: int = 0,
        user_input_ndims: Optional[Sequence[Optional[int]]] = None,
        num_microbatches: Optional[int] = None,
    ) -> PipelineScheduleBase:
        """Build the VPP schedule from this rank's virtual-stage graph list."""
        owned_pos = {v: i for i, v in enumerate(run_ctx.stage_indices)}
        grad_owner = [
            owned_pos[split.node_stage[split.state_phs[idx]]]
            for idx in trainable_indices
            if idx in state_positions
        ]
        state_positions_per_stage = [
            [state_positions[i] for i in stage.state_indices] for stage in stage_graphs
        ]
        recv_specs = [
            self._recv_spec_for(stage, run_ctx.num_stages, gradient=False)
            for stage in stage_graphs
        ]
        grad_recv_specs = [
            self._recv_spec_for(stage, run_ctx.num_stages, gradient=True)
            for stage in stage_graphs
        ]
        return schedule_cls(
            [stage.fwd_gm for stage in stage_graphs],
            [stage.bwd_gm for stage in stage_graphs],
            stage_indices=list(run_ctx.stage_indices),
            num_stages=run_ctx.num_stages,
            pp_degree=run_ctx.pp_degree,
            state_positions=state_positions_per_stage,
            num_states=[len(stage.state_indices) for stage in stage_graphs],
            num_trainables=[len(stage.trainable_indices) for stage in stage_graphs],
            num_sends=[len(stage.boundaries.act_out) for stage in stage_graphs],
            grad_send_counts=[len(stage.boundaries.grad_out) for stage in stage_graphs],
            microbatch_size=pass_config.pp_microbatch_size,
            pp_group=run_ctx.group,
            recv_specs=recv_specs,
            grad_recv_specs=grad_recv_specs,
            user_input_stages=split.user_input_stages,
            user_input_stage_sets=split.user_input_stage_sets,
            grad_owner=grad_owner,
            grad_reduction=grad_reduction,
            num_metric_outputs=num_metric_outputs,
            user_input_ndims=user_input_ndims,
            num_microbatches=num_microbatches,
        )

    def _recv_spec_for(
        self,
        stage: _StageGraphs,
        num_stages: int,
        gradient: bool,
    ) -> List[Tuple[Any, ...]]:
        """Build one virtual stage's activation or gradient receive specs."""
        if gradient:
            if stage.stage_idx >= num_stages - 1:
                return []
            return self._value_spec(
                stage.boundaries.grad_in, stage.stage_idx, "gradient"
            )
        if stage.stage_idx == 0:
            return []
        return self._value_spec(stage.boundaries.act_in, stage.stage_idx, "activation")

    def _install_stub(
        self,
        graph_module: fx.GraphModule,
        sched: PipelineScheduleBase,
        stage_state_fqns: List[str],
        state_is_param: Sequence[bool],
        stage_state_indices: List[int],
        num_user_inputs: int,
        exported_metrics: int = 0,
        micro_list: bool = False,
    ) -> None:
        """Rewrite the graph module into a schedule-dispatching stub.

        The schedule is added as a submodule and invoked through a
        ``call_module`` node, so it survives any later ``recompile()`` and
        the trainer's ``graph_module(*flat_inputs)`` dispatches to it
        unchanged. The stub takes ``(*state, *user_inputs)`` — every rank
        receives the full flattened user-input list; the schedule picks
        the inputs routed to this stage. ``state_fqns`` /
        ``state_is_param`` are updated IN PLACE (the JointGraph shares the
        list objects).

        ``loss_dict_keys`` stays attached when the last stage exports the
        traced metrics (the schedule returns them after the gradients, which
        is exactly what ``run_traced_graph`` slices). ``_exportable_metric_nodes``
        keeps it aligned with the exported subset before this point; the check
        below only guards an unexpected mismatch.
        """
        g = fx.Graph()
        used: Set[str] = set()
        state_phs = [
            g.placeholder(self._unique(_sanitize(fqn), used))
            for fqn in stage_state_fqns
        ]
        user_phs = [
            g.placeholder(self._unique(f"pp_input_{i}", used))
            for i in range(num_user_inputs)
        ]

        graph_module.add_module("pp_schedule", sched)
        call = g.call_module("pp_schedule", args=tuple(state_phs) + tuple(user_phs))
        g.output(call)

        graph_module.graph = g
        graph_module.state_fqns[:] = stage_state_fqns
        graph_module.state_is_param[:] = [
            state_is_param[i] for i in stage_state_indices
        ]
        graph_module.num_state_inputs = len(stage_state_fqns)
        if micro_list:
            # Runtime inputs replace every single-microbatch leaf with a list
            # over microbatches, so the traced pytree spec no longer matches.
            # ``PipelineScheduleBase._split_inputs`` validates the arity.
            graph_module.user_inputs_spec = None
        loss_dict_keys = list(getattr(graph_module, "loss_dict_keys", None) or ())
        if len(loss_dict_keys) != exported_metrics:
            _LOG.warning(
                "PP graph schedule exports %d loss_dict output(s) but %d key(s) "
                "remain (%s); truncating the keys to the exported tail",
                exported_metrics,
                len(loss_dict_keys),
                ", ".join(loss_dict_keys),
            )
            graph_module.loss_dict_keys = loss_dict_keys[:exported_metrics]
        graph_module.recompile()
