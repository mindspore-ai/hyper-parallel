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
FSDP / DDP / HSDP Pass - Data Parallel Partitioning Pass

Operates on the joint fwd+bwd graph produced by the tracer, where
parameters/buffers are **static inputs** (leading placeholders), not get_attr
nodes. The data-parallel mode comes from ``PassConfig.dp_mode`` and mirrors
simplefsdp's ``data_parallel`` modes:

- ``"fsdp"`` (fully_shard): parameters sharded on dim 0; forward all_gather,
  backward reduce_scatter.
- ``"ddp"`` (replicate): parameters stay replicated; no all_gather, gradients
  are all-reduced on the ``dp_replicate`` axis.
- ``"hsdp"`` (hybrid_shard): parameters replicated on ``dp_replicate`` and
  sharded on ``fsdp``; forward all_gather on ``fsdp``, backward reduce_scatter
  on ``fsdp`` then all_reduce on ``dp_replicate``.

``FsdpParamSpec`` may override the shard and replicate axes per parameter.
This is how expert parameters use their own EDP topology: shard on
``edp_shard`` and, when ``edp_replicate > 1``, all-reduce the local shard on
``edp_replicate`` — the same chain as HSDP but on expert-only groups.

Responsibilities:
1. Identify trainable parameter placeholders
2. Insert AllGather after each such placeholder (Shard -> Replicate), so the
   computation body operates on full parameters while the graph input stays
   sharded (skipped for ``"ddp"``)
3. Insert gradient reduction on the gradient outputs of DP parameters —
   reduce_scatter (FSDP/HSDP) and/or all_reduce (DDP/HSDP)
4. Physically shard the *live model's* parameters in place (dim 0, by FSDP
   rank) for FSDP/HSDP, so ``model.parameters()`` already holds the local
   shard and the trainer / optimizer need no DP awareness at all
5. Reshard (``fsdp_reshard_after_forward``): sink each AllGather to its first
   forward use, free the replicated parameter after its last forward read,
   and, for parameters the backward still needs, re-gather plus rematerialize
   the saved view chain just before the first backward consumer. Peak memory
   tracks the forward working set instead of every replicated parameter.

All DP logic (which parameters, the collectives, and the sharding itself)
lives in this pass; the trainer simply feeds ``model.parameters()``.
"""

__all__ = ["FSDPPass", "SourceGradientReductionPass", "FsdpParamSpec", "FsdpPlan"]

import logging
import operator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Mapping, Optional, Set, Tuple

import torch
import torch.distributed as dist
from torch import fx, nn
from torch._subclasses import FakeTensor
from torch.distributed.distributed_c10d import _resolve_process_group
from torch.fx.node import _side_effectful_functions
from torch.ops import _c10d_functional, prims
from torch.utils._pytree import tree_leaves

from ...pass_config import GradientReduction, PassConfig, normalize_dp_mode
from ..base import GraphPass
from ..graph_metadata import written_nodes
from ..overlap.overlap_grad_comm import _alias_ancestors
from ..overlap.utils import rs_layout_preparation

_LOG = logging.getLogger(__name__)

_GETITEM = operator.getitem
_UNSAFE_VIEW = getattr(torch.ops.aten, "_unsafe_view").default
_DEFAULT_GRADIENT_REDUCTION = GradientReduction()


@dataclass(frozen=True)
class FsdpParamSpec:
    """How ``FSDPPass`` handles one parameter.

    ``mode`` selects the top-level policy; ``pad_policy`` only applies when
    ``mode == "shard"`` and dim 0 is not divisible by ``degree``.

    ``replicate_group_name`` / ``replicate_degree`` add a second, orthogonal
    data-parallel axis (HSDP's ``dp_replicate`` or EDP's ``edp_replicate``).
    The primary axis (``group_name`` / ``degree``) is reduced first, then the
    replicate axis: a sharded parameter reduce-scatters on the shard group and
    all-reduces the local shard on the replicate group; a replicated parameter
    all-reduces on the replicate group only.
    """

    group_name: str
    degree: int
    mode: str = "shard"
    pad_policy: str = "pad"
    replicate_group_name: Optional[str] = None
    replicate_degree: int = 1

    def __post_init__(self) -> None:
        if self.mode not in ("shard", "replicate", "skip"):
            raise ValueError(f"Invalid FSDP shard mode: {self.mode!r}")
        if self.pad_policy not in ("pad", "error", "replicate"):
            raise ValueError(f"Invalid FSDP pad policy: {self.pad_policy!r}")
        if isinstance(self.degree, bool) or not isinstance(self.degree, int) or self.degree < 1:
            raise ValueError(f"FSDP shard degree must be a positive integer, got {self.degree!r}")
        if (
            isinstance(self.replicate_degree, bool)
            or not isinstance(self.replicate_degree, int)
            or self.replicate_degree < 1
        ):
            raise ValueError(
                "FSDP replicate degree must be a positive integer, got "
                f"{self.replicate_degree!r}"
            )
        if self.replicate_degree > 1 and not self.replicate_group_name:
            raise ValueError("A replicate degree > 1 requires replicate_group_name")


@dataclass(frozen=True)
class FsdpPlan:
    """Per-parameter overrides; unlisted parameters use the pass default."""

    params: Mapping[str, FsdpParamSpec] = field(default_factory=dict)

    def spec(self, fqn: str) -> Optional[FsdpParamSpec]:
        """Return the override for ``fqn`` or ``None`` when unlisted."""
        return self.params.get(fqn)


def tag_gradient_identity(wait: fx.Node, param_name: str, state_idx: int) -> None:
    """Attach the known output-to-parameter identity to a reduction chain.

    Args:
        wait: Final waited gradient returned by FSDPPass.
        param_name: Canonical traced parameter FQN.
        state_idx: Position in the traced state inputs.
    """
    node = wait
    while node.op == "call_function" and str(node.target).startswith(
        "_c10d_functional."
    ):
        node.meta.update(param_name=param_name, state_idx=state_idx)
        if not node.args or not isinstance(node.args[0], fx.Node):
            break
        if node.meta.get("comm_type") == "source_all_reduce":
            node = node.args[0].args[0]  # Skip the source collective's contiguous input.
            continue
        node = node.args[0]


def _annotate_rs_spec(node: fx.Node, degree: int) -> None:
    """Attach packed input/output shapes to one reduce-scatter node."""
    source = node.args[0]
    preparation = rs_layout_preparation(node)
    if preparation:
        # Contiguous changes strides, not the padded shape/dtype/device.
        source = preparation[0].args[0]
    # Pre-reduction scaling preserves the gradient layout.
    if source.target == torch.ops.aten.mul.Tensor and source.meta.get("fsdp_reduce_scatter_prepare") == node.name:
        source = source.args[0]
    value = source.meta.get("val")
    spec = source.meta.get("fsdp_padded_input_spec")
    if spec is None and value is not None and hasattr(value, "shape"):
        spec = {
            "shape": tuple(value.shape),
            "dtype": value.dtype,
            "device": str(value.device),
        }
    if spec is None:
        return
    shape = spec["shape"]
    static = shape and all(
        isinstance(dim, int) and not isinstance(dim, bool) and dim > 0 for dim in shape
    )
    if not static or shape[0] % degree:
        return
    node.meta["fsdp_bucket_spec"] = {
        "input_shape": tuple(shape),
        "output_shape": (shape[0] // degree, *shape[1:]),
        "dtype": spec["dtype"],
        "device": spec["device"],
    }


def _annotate_ag_spec(node: fx.Node, degree: int, params: dict) -> None:
    """Attach shard/full shapes of one all-gather node from its parameter."""
    param = params.get(node.meta.get("param_name"))
    if param is None:
        return
    shape = tuple(param.shape)
    if not shape or any(
        not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0 for dim in shape
    ):
        return
    node.meta["fsdp_bucket_spec"] = {
        "input_shape": shape,
        "output_shape": (shape[0] * degree, *shape[1:]),
        "dtype": node.meta.get("fsdp_compute_dtype", param.dtype),
        "device": str(param.device),
    }


def annotate_fsdp_bucket_specs(graph_module: fx.GraphModule, model: nn.Module) -> None:
    """Record actual padded shard shapes after the live model has been sharded.

    Args:
        graph_module: Graph transformed by FSDPPass.
        model: Live model whose parameters now have their rank-local shard shapes.
    """
    params = dict(model.named_parameters())
    for node in graph_module.graph.nodes:
        kind = node.meta.get("comm_type")
        if kind not in (
            "fsdp_all_gather",
            "fsdp_all_gather_backward",
            "fsdp_reduce_scatter",
        ):
            continue
        degree = node.meta.get("fsdp_degree")
        if (not isinstance(degree, int) or isinstance(degree, bool)) or degree <= 1:
            continue
        if kind == "fsdp_reduce_scatter":
            _annotate_rs_spec(node, degree)
        else:
            _annotate_ag_spec(node, degree, params)


def _is_redundant_param_cast(node: fx.Node, parameter: fx.Node) -> bool:
    """Match the exact dtype-only copy that AllGather already performs."""
    dtype = parameter.meta.get("fsdp_compute_dtype")
    if dtype is None or node.op != "call_function" or node.args != (parameter,):
        return False
    schema = getattr(node.target, "_schema", None)
    return (
        getattr(schema, "name", None) == "aten::_to_copy"
        and getattr(schema, "overload_name", None) == ""
        and node.kwargs == {"dtype": dtype}
    )


def _gather_input(graph: fx.Graph, parameter: fx.Node) -> fx.Node:
    """Cast the local shard before gathering it in the compute dtype."""
    dtype = parameter.meta.get("fsdp_compute_dtype")
    if dtype is None:
        return parameter
    # The prefetch pass can move this functional cast with its AllGather.
    result = graph.call_function(prims.convert_element_type.default, args=(parameter, dtype))
    value = parameter.meta.get("val")
    if value is not None:
        result.meta["val"] = value.to(dtype)
    return result


def _free_tensor_storage(tensor: torch.Tensor, *_grad_aliases: torch.Tensor) -> None:
    """Release ``tensor``'s storage in place (FSDP reshard free step).

    Inserted as a side-effecting FX node between an unsharded parameter's last
    forward reader and its backward re-gather, so the replicated full
    parameter (and every view aliasing it) does not stay resident for the
    whole joint graph. Returns ``None``; the node exists only for its effect.
    Mirrors ``fully_shard``'s ``free_unsharded_param`` storage release.
    Gradient aliases are FX dependencies for reduction scheduling.
    """
    # FakeTensorProp (InductorPass shape propagation) executes this node on
    # fake values whose storage cannot be resized; there is nothing to free.
    if isinstance(tensor, FakeTensor):
        return
    # Replay handles borrow graph-pool storage. Resizing their non-owning
    # Storage would only invalidate the address needed by the next replay.
    if getattr(tensor, "_aclgraph_non_owning", False):
        return
    if isinstance(tensor, torch.Tensor) and tensor.untyped_storage().size() > 0:
        tensor.untyped_storage().resize_(0)


# FX dead-code elimination drops call_function nodes it judges pure; our free
# op is pure to FX but has a real side effect. Register it so a later
# ``eliminate_dead_code`` (a future pass, or a user) cannot delete the free.
_side_effectful_functions.add(_free_tensor_storage)


@dataclass
class _UnshardedParam:
    """Forward all_gather that materializes one FSDP parameter.

    ``param_node`` is the sharded placeholder (graph input); ``ag_node`` /
    ``wait_node`` produce and expose the replicated (unsharded) full parameter
    the forward — and, after a reshard re-gather, the backward — read.
    """

    param_node: fx.Node
    ag_node: fx.Node
    wait_node: fx.Node


@dataclass
class _DpParamClassification:
    """How DP handles each trainable parameter's gradient.

    Produced by ``_classify_dp_params``:

    - ``sharded_nodes``: marked, trainable parameter placeholders that get an
      AllGather (Shard -> Replicate) and a reduce_scatter gradient, and are
      physically sharded in the live model. Dim-0-divisible params are chunked
      directly; non-divisible ones are pad-sharded (see ``_PaddedParam``).
    - ``replicated_indices``: state indices of parameters kept replicated (never
      chunked) whose gradient is averaged over the DP group with ``all_reduce``
      instead of reduce-scattered — a 0-dim scalar cannot be sharded.
    """

    sharded_nodes: List[fx.Node]
    replicated_indices: Set[int]


@dataclass
class _PaddedParam:
    """A marked parameter that cannot be sharded evenly, pad-sharded instead.

    Mirrors eager ``fully_shard`` (``core/fully_shard/hsdp_param.py``): dim 0 of
    ``n`` elements is zero-padded to ``n_pad = ceil(n / degree) * degree`` so
    every rank owns a uniform ``n_pad / degree``-element shard. The graph
    narrows the gathered ``[n_pad, ...]`` back to ``[n, ...]`` for the compute,
    and the backward pads the ``[n, ...]`` gradient back to ``[n_pad, ...]``
    before reduce_scatter, so the returned local gradient matches the padded
    shard (the padding region gets an all-zero gradient, hence never moves).
    """

    n: int
    n_pad: int
    dim0_pad: int
    ndim: int


@dataclass(frozen=True)
class _GradReductionInfo:
    """A parameter's selected mesh view and independent normalization policy."""

    group_name: str
    degree: int
    reduction: GradientReduction
    replicate_group_name: Optional[str] = None
    replicate_degree: int = 1


@contextmanager
def _insertion_point(
    graph: fx.Graph, anchor: Optional[fx.Node], fallback: fx.Node
) -> Iterator[None]:
    """Yield a graph insertion context.

    Owns the ``anchor``-vs-``fallback`` choice so the gather-insertion body
    stays a single code path: when ``anchor`` is given, new nodes land right
    before it; otherwise they land right after ``fallback``.
    """
    if anchor is None:
        with graph.inserting_after(fallback):
            yield
    else:
        with graph.inserting_before(anchor):
            yield


class FSDPPass(GraphPass):
    """
        FSDP Partitioning Pass (Module-Level, static-input graph)

        Responsibilities:
        1. Only shard parameters in modules marked for FSDP wrapping
        2. Insert AllGather after each FSDP parameter placeholder
           (Shard -> Replicate)
        3. Insert ReduceScatter after Backward (Replicate -> Shard)
        4. Physically shard the live model's parameters in place so the
           trainer / optimizer stay FSDP-agnostic

    Key Difference from Old Implementation:
    - Old: shard all parameters via get_attr nodes and physically rewrite the
      GraphModule's stored tensors
    - New: parameters are static graph inputs; the pass inserts collectives
      into the graph and shards the live model's parameters in place
    """

    name = "fsdp_parallel"

    def __init__(self, fsdp_group_name: Optional[str] = None) -> None:
        """Initialize FSDP pass state.

        Args:
            fsdp_group_name: Process-group name registered for FSDP
                collectives. Defaults to ``"fsdp"``. May be overridden
                per-run via the ``fsdp_group_name`` kwarg in ``run``.
        """
        super().__init__()
        self._fsdp_group_name = fsdp_group_name or "fsdp"
        # Resolved from ``pass_config.fsdp_degree`` (or world_size) at
        # ``run`` entry; left as ``None`` here so a stray access before
        # ``run`` fails loudly instead of silently using a wrong default.
        self._fsdp_degree: Optional[int] = None
        self._fsdp_plan: Optional[FsdpPlan] = None
        self._default_spec: Optional[FsdpParamSpec] = None
        self._gradient_reductions: Dict[str, GradientReduction] = {}
        self._source_gradient_groups: Dict[str, str] = {}
        # Data-parallel mode ("fsdp" | "ddp" | "hsdp") and the replicate-axis
        # group/degree used by DDP / HSDP gradient reduction.
        self._dp_mode = "fsdp"
        self._dp_replicate_group_name = "dp_replicate"
        self._dp_replicate_degree: Optional[int] = None
        self._processed_params: Set[str] = set()
        self._fsdp_modules: Set[str] = set()
        # Per-param forward all_gather record (the unsharded parameter),
        # populated by ``_insert_all_gather_for_params`` and consumed by the
        # reshard step.
        self._unsharded_params: Dict[str, _UnshardedParam] = {}
        # Non-divisible marked params keyed by FQN; populated by
        # ``_classify_dp_params`` and consumed by the all_gather / grad-reduce /
        # live-shard steps so they are pad-sharded like eager ``fully_shard``.
        self._padded_params: Dict[str, _PaddedParam] = {}

    def run(
        self,
        graph_module: fx.GraphModule,
        pass_config: PassConfig,
        **kwargs: Any,
    ) -> fx.GraphModule:
        """Insert AllGather/ReduceScatter and shard the live model.

        Args:
            graph_module: Joint fwd+bwd FX graph from the tracer.
            pass_config: Parallel configuration. ``fsdp_degree`` is
                read directly; ``None`` falls back to ``world_size`` (the
                FSDP-only path). A ``TypeError`` here means a non-Protocol
                config was passed — fix at the caller, do not paper over.
            **kwargs: Must include ``model`` (the live ``nn.Module``);
                ``fsdp_group_name`` may override the pass default.

        Returns:
            The transformed graph module.
        """
        if not dist.is_initialized() or dist.get_world_size() == 1:
            _LOG.info("Skipped: distributed not initialized or world_size=1")
            return graph_module

        model = self._setup_dp_config(pass_config, kwargs)

        # Identify DP parameter placeholders. The joint graph's
        # parameters/buffers are static inputs (leading placeholders, not
        # get_attr nodes): locate them by position via the state layout the
        # tracer attached, then keep only those in DP-marked modules. For
        # FSDP/HSDP a marked param whose leading dim is not divisible by the
        # shard degree is pad-sharded (like eager fully_shard) so it is still
        # sharded and gradient-reduced; scalars stay replicated. DDP has no
        # shard axis so every marked parameter is reduced.
        state_fqns = getattr(graph_module, "state_fqns", [])
        num_state_inputs = getattr(graph_module, "num_state_inputs", 0)
        # Param-vs-buffer flag per leading state input. Absent on graphs
        # traced before this flag existed; default to all-params so old
        # traces keep the previous (parameter-only) behaviour.
        state_is_param = getattr(graph_module, "state_is_param", None)

        self._reset_run_state()
        classification = self._classify_dp_params(
            graph_module, state_fqns, num_state_inputs, state_is_param, model
        )
        param_nodes = classification.sharded_nodes
        graph_module.fsdp_sharded_param_names = frozenset(
            node.meta["param_name"] for node in param_nodes
        )
        self._validate_initialized_shards(model, graph_module.fsdp_sharded_param_names)
        graph_module.fsdp_padded_params = {
            name: (info.n, info.n_pad) for name, info in self._padded_params.items()
        }

        _LOG.info(
            "Identified %d sharded (incl. %d pad-sharded) + %d replicated DP "
            "parameter nodes out of %d total state inputs",
            len(param_nodes),
            len(self._padded_params),
            len(classification.replicated_indices),
            num_state_inputs,
        )

        if not param_nodes and not classification.replicated_indices and not self._gradient_reductions:
            _LOG.warning("No DP parameters found, check model structure")
            return graph_module

        graph_module = self._apply_dp_transforms(
            graph_module,
            model,
            classification,
            pass_config,
            state_fqns,
            num_state_inputs,
            state_is_param,
        )

        _LOG.info(
            "Completed dp_mode=%s, processed %d parameters",
            self._dp_mode,
            len(param_nodes),
        )

        graph_module.recompile()
        return graph_module

    def _setup_dp_config(
        self, pass_config: PassConfig, kwargs: Dict[str, Any]
    ) -> nn.Module:
        """Resolve run-time DP config, stash it on ``self``, return the model.

        Reads ``dp_mode`` / ``fsdp_degree`` / ``dp_replicate_degree`` off
        ``pass_config`` (the last two fall back to ``world_size`` when unset)
        and the group names / ``model`` off ``kwargs``.

        Returns:
            The live ``nn.Module`` to physically shard.

        Raises:
            ValueError: If ``model`` is missing from ``kwargs``.
        """
        self._dp_mode = normalize_dp_mode(getattr(pass_config, "dp_mode", "fsdp"))
        # FSDP shard-axis group size: use the explicitly configured degree when
        # present (required for TP+FSDP / HSDP, where the FSDP group is a
        # proper sub-group of the world — using world_size would over-shard
        # along the TP axis).
        configured = pass_config.fsdp_degree
        self._fsdp_degree = configured if configured else dist.get_world_size()
        self._fsdp_group_name = kwargs.get("fsdp_group_name", self._fsdp_group_name)
        self._fsdp_plan = kwargs.get("fsdp_plan")
        self._gradient_reductions = dict(kwargs.get("gradient_reductions", {}))
        self._source_gradient_groups = dict(kwargs.get("source_gradient_groups", {}))
        self._defer_replica_all_reduce = kwargs.get("defer_replica_all_reduce", False)
        self._defer_fused_grad_writeback = self._defer_replica_all_reduce and kwargs.get("comm_fusion", False)
        self._dp_replicate_group_name = kwargs.get(
            "dp_replicate_group_name", self._dp_replicate_group_name
        )
        # Replicate-axis degree used by DDP / HSDP gradient reduction.
        replicate_degree = getattr(pass_config, "dp_replicate_degree", None)
        if self._dp_mode == "ddp":
            self._dp_replicate_degree = replicate_degree or dist.get_world_size()
        elif self._dp_mode == "hsdp":
            self._dp_replicate_degree = replicate_degree or (
                dist.get_world_size() // self._fsdp_degree
            )
        else:
            self._dp_replicate_degree = replicate_degree
        if self._dp_mode == "ddp":
            self._default_spec = FsdpParamSpec(
                self._dp_replicate_group_name,
                self._dp_replicate_degree,
                mode="replicate",
            )
        elif self._dp_mode == "hsdp":
            self._default_spec = FsdpParamSpec(
                self._fsdp_group_name,
                self._fsdp_degree,
                replicate_group_name=self._dp_replicate_group_name,
                replicate_degree=self._dp_replicate_degree,
            )
        else:
            self._default_spec = FsdpParamSpec(
                self._fsdp_group_name,
                self._fsdp_degree,
            )
        model = kwargs.get("model")
        if model is None:
            raise ValueError(
                "FSDPPass requires the live model via kwargs (model=...) so it "
                "can physically shard parameters; the trainer passes it through "
                "in compile()"
            )

        _LOG.info(
            "Running dp_mode=%s fsdp_degree=%s dp_replicate_degree=%s world_size=%s",
            self._dp_mode,
            self._fsdp_degree,
            self._dp_replicate_degree,
            dist.get_world_size(),
        )
        return model

    def _reset_run_state(self) -> None:
        """Clear per-run state so a reused pass does not carry names across graphs."""
        self._processed_params = set()
        self._fsdp_modules = set()
        self._unsharded_params = {}
        self._padded_params = {}

    def _apply_dp_transforms(
        self,
        graph_module: fx.GraphModule,
        model: nn.Module,
        classification: _DpParamClassification,
        pass_config: PassConfig,
        state_fqns: List[str],
        num_state_inputs: int,
        state_is_param: Optional[List[bool]],
    ) -> fx.GraphModule:
        """Insert gather / grad-reduce / reshard and shard the live model.

        Parameters whose spec shards on a real axis (FSDP/HSDP/EDP) also
        all_gather for the forward and are pad/sharded in the live model.
        Parameters whose spec only reduces a replicate axis (DDP, or a
        singleton expert shard) keep their full storage.
        """
        param_nodes = classification.sharded_nodes
        if param_nodes:
            graph_module = self._insert_all_gather_for_params(
                graph_module, param_nodes, pass_config
            )

        sharded_param_indices = frozenset(
            node.meta["state_idx"] for node in param_nodes
        )
        graph_module = self._insert_grad_reduction(
            graph_module,
            sharded_param_indices,
            classification.replicated_indices,
            state_fqns,
            num_state_inputs,
            state_is_param,
            model,
        )

        if param_nodes:
            # Reshard: free each replicated parameter once forward is done and
            # re-gather + rematerialize it for the backward. Runs after the
            # grad reduction so saved gradients can be ordered after writes.
            graph_module = self._insert_reshard_logic(
                graph_module, param_nodes, pass_config
            )

            # Shard the live model's parameters in place (dim 0, by this rank's
            # index in the FSDP group). ``model.parameters()`` then yields the
            # shards, so the trainer's optimizer / grad accumulation stay
            # DP-agnostic; the graph re-gathers each step.
            self._shard_live_model_params(model)
            annotate_fsdp_bucket_specs(graph_module, model)

        return graph_module

    def _param_spec(self, name: str) -> FsdpParamSpec:
        """Return the shard policy for one parameter."""
        if self._fsdp_plan is not None:
            spec = self._fsdp_plan.spec(name)
            if spec is not None:
                return spec
        if self._default_spec is None:
            raise RuntimeError("FSDPPass default shard spec is not initialized")
        return self._default_spec

    def _param_group(self, name: str) -> tuple[str, int]:
        """Choose the shard group and degree for one parameter."""
        spec = self._param_spec(name)
        return spec.group_name, spec.degree

    def _classify_dp_params(
        self,
        graph_module: fx.GraphModule,
        state_fqns: List[str],
        num_state_inputs: int,
        state_is_param: Optional[List[bool]] = None,
        model: Optional[nn.Module] = None,
    ) -> _DpParamClassification:
        """Classify parameter placeholders by how DP handles their gradient.

        Parameters are the leading ``num_state_inputs`` placeholders of the
        joint graph, in ``state_fqns`` order.

        Buffers (e.g. RoPE's non-persistent ``cache``) and frozen parameters
        are skipped: the tracer omits them from the gradient list and the
        live-model sharder leaves them full-size. The pad-shard decision is
        delegated to ``_marked_param_stays_replicated``.

        Returns:
            A ``_DpParamClassification`` (see its docstring).
        """
        sharded_nodes: List[fx.Node] = []
        replicated_indices: Set[int] = set()

        placeholders = [n for n in graph_module.graph.nodes if n.op == "placeholder"]
        if len(placeholders) < num_state_inputs:
            return _DpParamClassification(sharded_nodes, replicated_indices)

        # Build a FQN -> Parameter lookup so the divisibility gate uses the
        # same source of truth as ``_shard_live_model_params`` (which iterates
        # ``model.named_parameters``). ``state_fqns`` covers both parameters
        # and buffers; only parameters are reachable here because buffers are
        # filtered out by ``state_is_param`` above.
        param_lookup: Dict[str, nn.Parameter] = (
            dict(model.named_parameters(remove_duplicate=False))
            if model is not None
            else {}
        )

        init_shards = getattr(model, "_graph_init_shards", {})
        for idx in range(num_state_inputs):
            fqn, param, skip = self._resolve_dp_param(
                idx, state_fqns, state_is_param, param_lookup, model
            )
            if skip:
                continue

            spec = self._param_spec(fqn)
            if spec.mode == "skip":
                continue
            _, degree = self._param_group(fqn)
            shard = init_shards.get(fqn)
            if shard is not None:
                if spec.mode != "shard" or degree != shard.degree:
                    raise ValueError(f"Graph FSDP shard plan changed after initializing {fqn}")
                param = placeholders[idx].meta["val"]
            if spec.mode == "replicate":
                replicated_indices.add(idx)
                continue

            if self._marked_param_stays_replicated(fqn, param):
                replicated_indices.add(idx)
                continue

            sharded_nodes.append(
                self._mark_sharded_param(idx, fqn, degree, placeholders[idx], param)
            )

        return _DpParamClassification(sharded_nodes, replicated_indices)

    @staticmethod
    def _validate_initialized_shards(model: Optional[nn.Module], sharded_names: frozenset[str]) -> None:
        """Reject pre-sharded parameters that would be skipped or replicated."""
        missing = getattr(model, "_graph_init_shards", {}).keys() - sharded_names
        if missing:
            raise ValueError(f"Graph FSDP plan does not shard pre-initialized parameters: {sorted(missing)}")

    def _resolve_dp_param(
        self,
        idx: int,
        state_fqns: List[str],
        state_is_param: Optional[List[bool]],
        param_lookup: Dict[str, nn.Parameter],
        model: Optional[nn.Module],
    ) -> Tuple[Optional[str], Optional[nn.Parameter], bool]:
        """Resolve one state placeholder to ``(fqn, param, skip)``.

        Buffers and frozen parameters are skipped: the tracer omits them from
        the gradient list and the live-model sharder leaves them full-size.
        """
        if state_is_param is not None and not state_is_param[idx]:
            # Buffer, not a parameter -> never FSDP-sharded.
            return None, None, True

        fqn = state_fqns[idx]
        param = param_lookup.get(fqn)
        if model is not None and param is None:
            return None, None, True

        if param is not None and not param.requires_grad:
            _LOG.info("Skip %s: requires_grad=False (frozen)", fqn)
            return None, None, True
        return fqn, param, False

    def _mark_sharded_param(
        self,
        idx: int,
        fqn: str,
        degree: int,
        node: fx.Node,
        param: Optional[nn.Parameter],
    ) -> fx.Node:
        """Tag a DP-sharded placeholder and record its live-model shard size."""
        node.meta["state_idx"] = idx
        node.meta["param_name"] = fqn
        node.meta["fsdp_degree"] = degree
        node.meta["is_param"] = True
        # Record the TP-local, unsharded size before live-model FSDP slicing.
        value = param if param is not None else node.meta.get("val")
        if isinstance(value, torch.Tensor) and isinstance(value.numel(), int):
            dtype = node.meta.get("fsdp_compute_dtype", value.dtype)
            node.meta["fsdp_unsharded_nbytes"] = value.numel() * dtype.itemsize
        self._fsdp_modules.add(self._get_parent_module_fqn(fqn))
        return node

    def _marked_param_stays_replicated(
        self, fqn: str, param: Optional[nn.Parameter]
    ) -> bool:
        """Decide whether a marked param is kept replicated instead of sharded.

        A marked param whose dim 0 is not divisible by its shard degree cannot
        be chunked evenly. A 0-dim scalar cannot be padded along dim 0, so it
        stays replicated and its gradient is averaged over the shard axis.
        Every other non-divisible param is recorded for pad-sharding (mirroring
        eager ``fully_shard``): dim 0 is zero-padded to a multiple of the
        degree, so it is still sharded and gradient-reduced. The divisibility
        decision is driven by the param's own spec (dense ``fsdp``/``hsdp`` or
        expert ``fsdp_expert``), not the dense ``dp_mode``: a replicated-only
        dense mode (``ddp``) may still shard expert params on ``fsdp_expert``.
        """
        if param is None:
            return False
        spec = self._param_spec(fqn)
        _, degree = self._param_group(fqn)
        shape = param.shape
        if spec.pad_policy == "replicate":
            return True
        if not shape:
            if spec.pad_policy == "error":
                raise ValueError(
                    f"Parameter {fqn} with shape {tuple(shape)} cannot be sharded "
                    f"across group {spec.group_name!r} degree {degree}"
                )
            _LOG.info(
                "Scalar param %s stays replicated: 0-dim cannot be "
                "pad-sharded; its gradient will be all-reduced",
                fqn,
            )
            return True
        if shape[0] % degree == 0:
            return False
        if spec.pad_policy == "error":
            raise ValueError(
                f"Parameter {fqn} with shape {tuple(shape)} cannot be sharded "
                f"across group {spec.group_name!r} degree {degree}"
            )
        n = int(shape[0])
        n_pad = -(-n // degree) * degree
        self._padded_params[fqn] = _PaddedParam(
            n=n, n_pad=n_pad, dim0_pad=n_pad - n, ndim=param.ndim
        )
        _LOG.info(
            "Param %s pad-sharded: dim 0 %d -> %d (fsdp_degree %d)",
            fqn,
            n,
            n_pad,
            degree,
        )
        return False


    def _shard_live_model_params(self, model: nn.Module) -> None:
        """
        Physically shard the live model's parameters in place (dim 0).

        After this, model.parameters() yields the local shards.
        """
        # Use each param's own group's local rank (NOT the global rank) as the
        # chunk index — when a shard degree < world_size (TP+FSDP, EDP), the
        # global rank exceeds the chunk count and causes IndexError. Resolved
        # lazily per distinct group so a replicated-only mode (DDP) never
        # touches the dense "fsdp" group, which is not registered in that mode.
        group_ranks = {}
        group_members = {}
        sharded_count = 0
        init_shards = getattr(model, "_graph_init_shards", {})

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            spec = self._param_spec(name)
            if spec.mode != "shard" or spec.pad_policy == "replicate":
                continue
            group_name, degree = spec.group_name, spec.degree

            if group_name not in group_ranks:
                group = _resolve_process_group(group_name)
                group_ranks[group_name] = dist.get_rank(group=group)
                if init_shards:
                    group_members[group_name] = tuple(dist.get_process_group_ranks(group))
            rank = group_ranks[group_name]
            initialized = init_shards.get(name)
            if initialized is not None:
                expected_shape = (initialized.rows_per_rank, *initialized.shape[1:])
                expected = (initialized.rank, initialized.degree, expected_shape, initialized.group_ranks)
                actual = (rank, degree, tuple(param.shape), group_members[group_name])
                if actual != expected:
                    raise ValueError(f"Graph FSDP shard layout changed after initializing {name}")
                sharded_count += 1
                continue

            # Pad-shard a non-divisible param (recorded by
            # ``_classify_dp_params``): zero-pad dim 0 to a multiple of the
            # degree, then take this rank's equal-size chunk — exactly what
            # eager ``fully_shard`` does. A 0-dim scalar cannot be padded and
            # stays replicated.
            pad_info = self._padded_params.get(name)
            if pad_info is not None:
                original_shape = param.shape
                self._materialize_padded_shard(param, pad_info.dim0_pad, degree, rank)
                sharded_count += 1
                _LOG.info(
                    "Pad-sharded %s: %s -> %s",
                    name,
                    list(original_shape),
                    list(param.shape),
                )
                continue

            # Mirror ``_classify_dp_params``: a 0-dim scalar stays replicated.
            if not param.shape or param.shape[0] % degree != 0:
                _LOG.info(
                    "Skip %s: dim 0 (%s) not divisible by fsdp_degree (%s)",
                    name,
                    param.shape[0] if param.shape else "scalar",
                    degree,
                )
                continue

            original_shape = param.shape
            param.data = param.detach().chunk(degree, dim=0)[rank].clone()
            sharded_count += 1
            _LOG.info(
                "Sharded %s: %s -> %s",
                name,
                list(original_shape),
                list(param.shape),
            )

        _LOG.info("Total sharded parameters: %d", sharded_count)

    @staticmethod
    def _materialize_padded_shard(param: nn.Parameter, padding: int, degree: int, rank: int) -> None:
        """Materialize an equal-length local shard for a dimension-zero pad."""
        full = param.detach()
        if padding:
            full = torch.cat([full, full.new_zeros((padding, *full.shape[1:]))], dim=0)
        param.data = full.chunk(degree, dim=0)[rank].clone()

    def _get_parent_module_fqn(self, param_fqn: str) -> str:
        """
        Get parent module FQN from parameter FQN.

        e.g., "layers.0.attention.wq.weight" -> "layers.0.attention.wq"
        """
        parts = param_fqn.split(".")
        return ".".join(parts[:-1]) if len(parts) > 1 else param_fqn

    def _set_gather_metadata(self, gather: fx.Node, wait: fx.Node) -> None:
        """Describe the full gathered buffer without allocating real parameter storage."""
        # The traced placeholder still describes the full TP-local parameter.
        # The gather input also reflects any pre-collective compute cast.
        value = gather.args[0].meta.get("val")
        if not isinstance(value, FakeTensor):
            return
        padding = self._padded_params.get(gather.meta.get("param_name"))
        shape = (padding.n_pad, *value.shape[1:]) if padding is not None else value.shape
        gathered = value.new_empty(shape)
        gather.meta["val"] = gathered
        wait.meta["val"] = gathered

    def _insert_all_gather_for_params(
        self,
        graph_module: fx.GraphModule,
        param_nodes: List[fx.Node],
        pass_config: PassConfig,
    ) -> fx.GraphModule:
        """
        Insert AllGather for each FSDP parameter placeholder.

        Parameter state: Shard -> Replicate. All subsequent uses of the
        placeholder are rewired to the unsharded (replicated) tensor, so the
        computation body keeps operating on full parameters while the graph
        input stays sharded. The gather is placed after the placeholder, or
        sunk to just before the first consumer when reshard is enabled.

        When reshard is enabled the gather is **sunk** to just before the
        parameter's first consumer instead of sitting next to the placeholder.
        All state placeholders lead the graph, so an unsunk gather would
        materialize every full parameter before any compute runs, leaving the
        reshard free step nothing to reclaim; sinking is what makes peak
        memory track the forward working set.
        """
        graph = graph_module.graph

        for param_node in param_nodes:
            if param_node.name in self._processed_params:
                continue

            sink = pass_config.fsdp_reshard_after_forward
            if sink and not param_node.users:
                # Dead parameter: a gather would materialize a full replica
                # nobody reads, and reshard would never free it. Leave the
                # placeholder sharded.
                self._processed_params.add(param_node.name)
                continue
            anchor = self._first_user(param_node) if sink else None

            group_name, degree = self._param_group(
                param_node.meta.get("param_name", "")
            )

            # AllGather + immediate wait for correctness; FsdpOverlapPass may
            # sink the wait past independent compute later.
            with _insertion_point(graph, anchor, param_node):
                gather_input = _gather_input(graph, param_node)
            with _insertion_point(graph, anchor, gather_input):
                ag_node = graph.call_function(
                    _c10d_functional.all_gather_into_tensor,
                    args=(gather_input, degree, group_name),
                )
                dtype = param_node.meta.get("fsdp_compute_dtype")
                if dtype is not None:
                    ag_node.meta["fsdp_compute_dtype"] = dtype
                ag_node.meta["comm_type"] = "fsdp_all_gather"
                ag_node.meta["comm_group"] = group_name
                ag_node.meta["param_node"] = param_node.name
                ag_node.meta["param_name"] = param_node.meta.get("param_name")
                ag_node.meta["state_idx"] = param_node.meta.get("state_idx")
                ag_node.meta["fsdp_degree"] = degree
                ag_node.meta["fsdp_unsharded_nbytes"] = param_node.meta.get(
                    "fsdp_unsharded_nbytes"
                )

            # Insert the wait in its own block: a wait placed in the same block
            # as the gather would land *before* the gather it depends on (the
            # first insert inside ``inserting_after(X)`` lands right after
            # ``X``), and codegen would emit
            # ``wait_tensor(all_gather_into_tensor)`` before that variable is
            # assigned.
            with graph.inserting_after(ag_node):
                wait_node = graph.call_function(
                    _c10d_functional.wait_tensor,
                    args=(ag_node,),
                )
                wait_node.meta["wait_for"] = ag_node.name
            self._set_gather_metadata(ag_node, wait_node)

            param_node.meta["fsdp_sharded"] = True
            param_node.meta["fsdp_ag_node"] = ag_node.name
            self._unsharded_params[param_node.name] = _UnshardedParam(
                param_node=param_node, ag_node=ag_node, wait_node=wait_node
            )

            # Pad-sharded parameter: the gather produced the padded full tensor
            # ``[n_pad, ...]``; narrow it back to the real ``[n, ...]`` and route
            # every consumer to that view. Use the ``aten`` overload (not the
            # ``torch.narrow`` builtin) so its schema's ``alias_info`` marks it a
            # view: ``_propagates_alias`` keys off that schema, so the reshard
            # alias walk (free / rematerialize) tracks the narrow and does not
            # free the padded gather out from under its forward consumers.
            replacement = wait_node
            pad_info = self._padded_params.get(param_node.meta.get("param_name"))
            if pad_info is not None:
                with graph.inserting_after(wait_node):
                    replacement = graph.call_function(
                        torch.ops.aten.narrow.default,
                        args=(wait_node, 0, 0, pad_info.n),
                    )
                replacement.meta["param_name"] = param_node.meta.get("param_name")
                replacement.meta["state_idx"] = param_node.meta.get("state_idx")
                if "val" in wait_node.meta:
                    replacement.meta["val"] = wait_node.meta["val"].narrow(0, 0, pad_info.n)

            for user in list(param_node.users):
                if user in (gather_input, ag_node, wait_node):
                    continue
                if _is_redundant_param_cast(user, param_node):
                    # Preserve reshard's last-reader tracking without a second full-size copy.
                    user.replace_all_uses_with(replacement)
                    graph.erase_node(user)
                else:
                    user.replace_input_with(param_node, replacement)

            self._processed_params.add(param_node.name)

        return graph_module

    @staticmethod
    def _first_user(param_node: fx.Node) -> Optional[fx.Node]:
        """Earliest (in graph order) consumer of ``param_node``.

        Placeholders are all at the top; their consumers are spread through
        the forward. Returning the earliest consumer lets the gather sink
        next to the first real use. ``None`` when the placeholder is unused
        (then the gather stays next to the placeholder).
        """
        # A cast removed by this pass must not pin the gather to the graph entry.
        users = {
            consumer
            for user in param_node.users
            for consumer in (user.users if _is_redundant_param_cast(user, param_node) else (user,))
            if consumer.op != "output"
        }
        if not users:
            return None
        # A view used only as a gradient can be tagged backward even when
        # created before the first forward read. Its gather must dominate it.
        return min(users)

    def _insert_grad_reduction(  # pylint: disable=too-many-locals
        self,
        graph_module: fx.GraphModule,
        sharded_param_indices: Set[int],
        replicated_param_indices: Set[int],
        state_fqns: List[str],
        num_state_inputs: int,
        state_is_param: Optional[List[bool]] = None,
        model: Optional[nn.Module] = None,
    ) -> fx.GraphModule:
        """Insert gradient reduction on the gradient outputs of DP parameters.

        The joint graph returns ``[loss, grad0, grad1, ...]`` from the fwd+bwd
        function; gradient ``i`` (output index ``i+1``) corresponds to the
        ``i``-th trainable parameter (``state_fqns`` order, buffers and frozen
        params skipped, mirrored by ``_build_trainable_state_indices``). For a
        parameter in ``sharded_param_indices`` (a real shard axis) the per-spec
        chain applies: reduce_scatter on the spec's primary ``group_name``
        (Replicate -> Shard), then, when the spec carries a
        ``replicate_group_name`` with degree > 1 (HSDP / EDP), all_reduce on
        that replicate axis (shard axis first, so the cross-axis message is
        already sharded). Pad-sharded params (``_padded_params``) zero-pad their
        ``[n, ...]`` gradient back to ``[n_pad, ...]`` first so the local
        gradient matches the padded shard.

        For a parameter in ``replicated_param_indices`` (a marked 0-dim scalar,
        or a partial-plan leftover that fell back to DDP) no shard axis exists,
        so the gradient is reduced with all_reduce instead. Ordinary parameters
        average over the DP axes; source-layout parameters use their explicit
        reduction policy. Gradients outside the DP modules stay full.
        """
        graph = graph_module.graph

        output_node = next((n for n in graph.nodes if n.op == "output"), None)
        if output_node is None:
            return graph_module

        returned = output_node.args[0]
        if not isinstance(returned, (list, tuple)):
            # Model returned a single value (e.g. just loss) -> no grads.
            return graph_module

        trainable_state_indices = self._build_trainable_state_indices(
            state_fqns, num_state_inputs, state_is_param, model
        )

        new_returned = list(returned)
        deferred = {}
        # ``train_fn`` may append the traced ``loss_dict`` outputs AFTER the
        # gradients (see ``trace_model_graph``); those are not gradients and
        # must stay outside the reduce_scatter range.
        num_loss_outputs = len(getattr(graph_module, "loss_dict_keys", []))
        num_grads = len(new_returned) - 1 - num_loss_outputs  # index 0 is the loss
        if num_grads != len(trainable_state_indices):
            raise ValueError(
                f"Gradient count ({num_grads}) does not match trainable "
                f"parameter count ({len(trainable_state_indices)}). The "
                f"traced graph and the live model disagree on which "
                f"parameters are trainable; refusing to insert gradient "
                f"reduction to avoid silent gradient/state misalignment."
            )

        # Index 0 is the loss; gradients start at index 1. Gradient i+1
        # corresponds to trainable parameter i, whose state_idx is
        # trainable_state_indices[i]. The trailing loss_dict outputs are
        # named loss values, not gradients.
        for i in range(1, len(new_returned) - num_loss_outputs):
            grad_node = new_returned[i]
            if not isinstance(grad_node, fx.Node):
                continue

            state_idx = trainable_state_indices[i - 1]
            fqn = state_fqns[state_idx]
            spec = self._param_spec(fqn)
            if spec.mode == "skip":
                continue
            if state_idx in sharded_param_indices:
                replicated = False
                pad_info = self._padded_params.get(fqn)
            elif state_idx in replicated_param_indices:
                replicated = True
                pad_info = None
            elif spec.mode == "replicate":
                replicated = True
                pad_info = None
            elif spec.degree == 1 and fqn in self._gradient_reductions:
                replicated = True
                pad_info = None
            else:
                continue

            reduction_info = self._grad_reduction_info(fqn, spec, i - 1, deferred)
            with graph.inserting_before(output_node):
                new_returned[i] = self._build_grad_reduction_nodes(
                    graph,
                    grad_node,
                    reduction_info,
                    replicated=replicated,
                    pad_info=pad_info,
                    source_group=self._source_gradient_groups.get(fqn),
                )
                tag_gradient_identity(new_returned[i], fqn, state_idx)

        if deferred:
            graph_module.meta["deferred_replica_gradients"] = deferred
        output_node.args = (type(returned)(new_returned),) + tuple(output_node.args[1:])

        return graph_module

    def _grad_reduction_info(
        self,
        fqn: str,
        spec: FsdpParamSpec,
        grad_index: int,
        deferred: Dict[int, Tuple[Optional[str], str]],
    ) -> _GradReductionInfo:
        """Select reduction groups and record gradients to write back on the last microbatch."""
        reduction = self._gradient_reductions.get(fqn, _DEFAULT_GRADIENT_REDUCTION)
        replicate_group = spec.replicate_group_name
        if self._defer_replica_all_reduce and replicate_group and spec.replicate_degree > 1:
            deferred[grad_index] = (replicate_group, reduction.reduce_op)
            replicate_group = None
        elif self._defer_fused_grad_writeback:
            # Eager fusion holds every managed bucket in its communication dtype until the last microbatch.
            deferred[grad_index] = (None, reduction.reduce_op)
        return _GradReductionInfo(spec.group_name, spec.degree, reduction, replicate_group, spec.replicate_degree)

    @staticmethod
    def _insert_source_gradient_reduction(
        graph: fx.Graph, gradient: fx.Node, group_name: str
    ) -> fx.Node:
        """Sum replicated source-layout contributions after completed DP reduction."""
        contiguous = graph.call_function(torch.ops.aten.contiguous.default, args=(gradient,))
        # Tag as reduction preparation so PpPass pins this bridge (and the
        # primary reduction it consumes) to the owning parameter's stage.
        contiguous.meta.update(autograd_backward=True, fsdp_grad_reduction_prepare=True)
        reduced = graph.call_function(
            _c10d_functional.all_reduce, args=(contiguous, "sum", group_name)
        )
        reduced.meta.update(comm_type="source_all_reduce", comm_group=group_name, autograd_backward=True)
        return FSDPPass._insert_wait(graph, reduced)

    @staticmethod
    def _pad_gradient(graph: fx.Graph, gradient: fx.Node, source: fx.Node, pad_info: _PaddedParam) -> fx.Node:
        """Pad the gradient and retain the physical layout expected by collective lowering."""
        # Pad tuples address dimensions from last to first; only dim 0 grows.
        pad_tuple = tuple([0, 0] * (pad_info.ndim - 1) + [0, pad_info.dim0_pad])
        padded = graph.call_function(torch.ops.aten.constant_pad_nd.default, args=(gradient, pad_tuple))
        padded.meta["comm_type"] = "fsdp_grad_pad"
        value = source.meta.get("val")
        if value is not None and hasattr(value, "shape"):
            padded.meta["fsdp_padded_input_spec"] = {
                "shape": (pad_info.n_pad, *value.shape[1:]),
                "dtype": value.dtype,
                "device": str(value.device),
            }
        return padded

    def _build_grad_reduction_nodes(
        self,
        graph: fx.Graph,
        grad_node: fx.Node,
        info: _GradReductionInfo,
        replicated: bool = False,
        pad_info: Optional[_PaddedParam] = None,
        source_group: Optional[str] = None,
    ) -> fx.Node:
        """Build and return the waited gradient-reduction node for ``grad_node``.

        The returned (wait) node replaces ``grad_node`` in the graph output.
        Emits the per-spec reduction chain: the primary axis (shard
        ``reduce_scatter`` or replicate ``all_reduce``) followed by the optional
        replicate axis (HSDP ``dp_replicate`` / EDP ``edp_replicate``). When
        ``pad_info`` is given the parameter is pad-sharded: the real ``[n, ...]``
        gradient is zero-padded on dim 0 to ``[n_pad, ...]`` before the
        reduce_scatter, so the scattered local gradient matches the padded live
        shard (mirrors eager ``fully_shard``'s padded grad buffer). When
        ``replicated`` is True the parameter stays full, so its gradient is
        reduced over the primary group with ``all_reduce`` instead of
        reduce-scattered — a reduce_scatter would change the shape and desync
        the graph from the live model.

        Every collective is waited on before its result is consumed. A chained
        collective runs on a different process-group stream (HSDP's
        reduce_scatter is on ``fsdp`` while the all_reduce is on
        ``dp_replicate``), so without the intermediate wait the all_reduce could
        read a partially written shard. This mirrors eager ``fully_shard``,
        which orders the all_reduce stream after the reduce_scatter stream.
        """
        replicate_group = info.replicate_group_name
        has_replicate = bool(replicate_group) and info.replicate_degree > 1
        preparation: List[fx.Node] = []
        reduced, emitted = self._prepare_and_reduce_primary(
            graph, grad_node, info, replicated, pad_info, preparation
        )
        if emitted and (source_group or has_replicate):
            reduced = self._insert_wait(graph, reduced)
            emitted = False
        if source_group is not None:
            reduced = self._insert_source_gradient_reduction(graph, reduced, source_group)
        if has_replicate:
            reduced = self._apply_replica_grad_reduction(
                graph, reduced, info, replicate_group
            )
            emitted = True

        # Tag every pre-reduction preparation (scale/pad/contiguous) so PpPass
        # can pin the whole chain to the owning parameter's stage even on the
        # replicated/all_reduce path, where no reduce_scatter node owns the
        # ``fsdp_reduce_scatter_prepare`` tag.
        for node in preparation:
            node.meta["fsdp_grad_reduction_prepare"] = True

        return self._insert_wait(graph, reduced) if emitted else reduced

    def _prepare_and_reduce_primary(
        self,
        graph: fx.Graph,
        grad_node: fx.Node,
        info: _GradReductionInfo,
        replicated: bool,
        pad_info: Optional[_PaddedParam],
        preparation: List[fx.Node],
    ) -> Tuple[fx.Node, bool]:
        """Apply scale/pad prep then the primary-axis gradient collective."""
        reduced = grad_node
        if info.reduction.scale is not None:
            reduced = graph.call_function(
                torch.ops.aten.mul.Tensor, args=(reduced, info.reduction.scale)
            )
            preparation.append(reduced)
        if pad_info is not None:
            reduced = self._pad_gradient(graph, reduced, grad_node, pad_info)
            preparation.append(reduced)
        return self._apply_primary_grad_reduction(
            graph, reduced, info, replicated, preparation
        )

    def _apply_primary_grad_reduction(
        self,
        graph: fx.Graph,
        reduced: fx.Node,
        info: _GradReductionInfo,
        replicated: bool,
        preparation: List[fx.Node],
    ) -> Tuple[fx.Node, bool]:
        """Emit the primary-axis collective (replicated all_reduce or shard RS)."""
        group_name, degree = info.group_name, info.degree
        if replicated and degree > 1:
            # Replicated parameter (a 0-dim scalar, a DDP parameter, or a
            # partial-plan leftover): average the full gradient over the primary
            # group so every replica takes the same optimizer step. DDP's
            # primary group *is* the replicate axis, so tag it as such.
            ar_node = graph.call_function(
                _c10d_functional.all_reduce,
                args=(reduced, info.reduction.reduce_op, group_name),
            )
            if group_name == self._dp_replicate_group_name:
                ar_node.meta.update(comm_type="dp_all_reduce", dp_replicate_degree=degree)
            else:
                ar_node.meta.update(comm_type="fsdp_all_reduce", fsdp_degree=degree)
            ar_node.meta["autograd_backward"] = True
            ar_node.meta["comm_group"] = group_name
            return ar_node, True
        if degree <= 1:
            return reduced, False
        # Matmul backward can return a transposed view on NPU, including dense router weights.
        reduced = graph.call_function(torch.ops.aten.contiguous.default, args=(reduced,))
        preparation.append(reduced)
        rs_node = graph.call_function(
            _c10d_functional.reduce_scatter_tensor,
            args=(
                reduced,
                info.reduction.reduce_op,
                degree,
                group_name,
            ),
        )
        rs_node.meta.update(
            comm_type="fsdp_reduce_scatter",
            comm_group=group_name,
            fsdp_degree=degree,
            autograd_backward=True,
        )
        for node in preparation:
            node.meta.update(autograd_backward=True, fsdp_reduce_scatter_prepare=rs_node.name)
        return rs_node, True

    @staticmethod
    def _apply_replica_grad_reduction(
        graph: fx.Graph,
        reduced: fx.Node,
        info: _GradReductionInfo,
        replicate_group: str,
    ) -> fx.Node:
        """All-reduce the primary result over the replicate axis."""
        ar_node = graph.call_function(
            _c10d_functional.all_reduce,
            args=(reduced, info.reduction.reduce_op, replicate_group),
        )
        ar_node.meta.update(
            comm_type="dp_all_reduce",
            comm_group=replicate_group,
            dp_replicate_degree=info.replicate_degree,
            autograd_backward=True,
        )
        return ar_node

    @staticmethod
    def _insert_wait(graph: fx.Graph, tensor_node: fx.Node) -> fx.Node:
        """Append ``wait_tensor(tensor_node)`` and return the waited node."""
        wait_node = graph.call_function(
            _c10d_functional.wait_tensor,
            args=(tensor_node,),
        )
        wait_node.meta["wait_for"] = tensor_node.name
        # Dedicated marker so PpPass pins the reduction chain without keying on
        # the generic ``wait_for`` (shared with AllGather waits).
        wait_node.meta["fsdp_grad_reduction_wait"] = True
        wait_node.meta["autograd_backward"] = True
        return wait_node

    @staticmethod
    def _build_trainable_state_indices(
        state_fqns: List[str],
        num_state_inputs: int,
        state_is_param: Optional[List[bool]],
        model: Optional[nn.Module],
    ) -> List[int]:
        """
        Return state indices of trainable parameters, in ``state_fqns`` order.

        Mirrors the tracer's ``params`` list construction (skip buffers via
        ``state_is_param``, skip frozen params via ``requires_grad``) so
        gradient ``i`` maps to ``trainable_state_indices[i]``. Reproducing this
        filter here is what keeps reduce_scatter aligned for models with
        buffers or frozen params.
        """
        if model is None:
            # Without the model we cannot inspect requires_grad; fall back to
            # the all-trainable assumption. The grad-count check in the caller
            # raises if that assumption is wrong, so misalignment is not silent.
            return list(range(num_state_inputs))

        param_lookup = dict(model.named_parameters(remove_duplicate=False))
        trainable: List[int] = []
        for idx in range(num_state_inputs):
            if state_is_param is not None and not state_is_param[idx]:
                continue
            param = param_lookup.get(state_fqns[idx])
            if param is not None and param.requires_grad:
                trainable.append(idx)
        return trainable

    def _insert_reshard_logic(
        self,
        graph_module: fx.GraphModule,
        param_nodes: List[fx.Node],
        pass_config: PassConfig,
    ) -> fx.GraphModule:
        """Reshard each FSDP parameter after forward (FSDP release).

        For every FSDP parameter whose all_gather was inserted by
        ``_insert_all_gather_for_params``:

        1. Free the replicated full parameter once its last forward reader —
           including forward views aliasing it — has run.
        2. If the backward still needs the parameter (directly or through a
           saved forward view), insert a fresh all_gather just before the
           first backward consumer and rematerialize the saved view chain, so
           the backward computes the exact same values from the re-gathered
           (unsharded) parameter.
        3. Free that backward re-gather once its last backward reader runs.

        Steps 1-3 keep only the forward working set resident during forward and
        only the active layer's parameter resident during backward, instead of
        every replicated parameter for the whole joint graph.

        Deferred accumulation also needs a post-write gradient producer
        when the forward gather stays resident.
        """
        reshard = pass_config.fsdp_reshard_after_forward
        if not reshard and not pass_config.defer_shard_reduction:
            return graph_module

        for param_node in param_nodes:
            record = self._unsharded_params.get(param_node.name)
            if record is None:
                continue
            self._reshard_param(graph_module.graph, record, reshard)
        return graph_module

    def _reshard_param(self, graph: fx.Graph, record: _UnshardedParam, reshard: bool) -> None:
        """Reshard one FSDP parameter (free + backward re-gather/remat)."""
        wait = record.wait_node
        alias_nodes = self._alias_descendants(wait)
        written = self._has_forward_write(alias_nodes | {wait})
        if not reshard and not written:
            return
        order = {n: i for i, n in enumerate(graph.nodes)}

        # Alias (view) descendants the backward reads must be rematerialized
        # from the re-gathered parameter; the unsharded tensor itself may be
        # consumed directly by the backward in some models.
        needed = [
            n for n in [wait, *alias_nodes] if self._feeds_backward(n, alias_nodes)
        ]

        # A re-gather would drop writes performed through sibling views.
        if written and needed:
            self._save_written_gradients(graph, wait, order)
            return

        # Remat plan first: the forward free is only safe once every backward
        # consumer has been rewired onto fresh (re-gathered) storage. If the
        # view chain cannot be cloned, keep the previous resident-for-the-graph
        # behavior — a missed free costs memory, a misordered one is unsound.
        if reshard and self._rematerialize_for_backward(graph, record, needed, order):
            self._insert_reshard_free(graph, wait, record, order, backward=False)

    def _save_written_gradients(self, graph: fx.Graph, wait: fx.Node, order: Dict[fx.Node, int]) -> None:
        """Read saved views after all forward writes, including views tagged backward."""
        aliases = {user for user, shares in self._alias_uses(wait, backward=True) if shares}
        for node in sorted(aliases | {wait}, key=order.__getitem__):
            if node.meta.get("fsdp_grad_reduction_prepare"):
                continue
            users = [
                u for u in node.users if u.meta.get("fsdp_grad_reduction_prepare")
                or u.meta.get("comm_type") in ("fsdp_all_reduce", "dp_all_reduce", "source_all_reduce")
            ]
            if users:
                with graph.inserting_before(min(users, key=order.__getitem__)):
                    saved = graph.call_function(torch.ops.aten.alias.default, (node,))
                self._copy_recreated_meta(node, saved)
                saved.meta["autograd_backward"] = True
                for user in users:
                    user.replace_input_with(node, saved)

    @staticmethod
    def _has_forward_write(aliases: Set[fx.Node]) -> bool:
        """Check writable arguments, including tensor lists, across the full alias set."""
        forward_users = (u for node in aliases for u in node.users if not u.meta.get("autograd_backward"))
        for user in forward_users:
            schema = getattr(user.target, "_schema", None)
            if schema is not None and schema.is_mutable and not aliases.isdisjoint(written_nodes(user)):
                return True
        return False

    def _rematerialize_for_backward(
        self,
        graph: fx.Graph,
        record: _UnshardedParam,
        needed: List[fx.Node],
        order: Dict[fx.Node, int],
    ) -> bool:
        """Re-gather ahead of the first backward consumer and remat views.

        The saved forward view chain is cloned against the re-gathered
        parameter so the backward reads identical values from a fresh,
        correctly-sized tensor.

        Returns:
            ``True`` when the free may proceed — no backward consumer exists,
            or every one of them was rewired onto rematerialized storage.
            ``False`` when a needed view cannot be cloned; the caller must
            keep the unsharded parameter resident.
        """
        backward_users = [
            u for n in needed for u in n.users if u.meta.get("autograd_backward", False)
        ]
        if not backward_users:
            return True

        wait = record.wait_node
        uncloneable = [n for n in needed if n is not wait and not self._cloneable(n)]
        if uncloneable:
            _LOG.warning(
                "FSDP reshard: cannot rematerialize %s for '%s'; keeping the "
                "unsharded parameter resident",
                [n.format_node() for n in uncloneable],
                record.param_node.meta.get("param_name"),
            )
            return False

        anchor = min(backward_users, key=lambda u: order.get(u, len(order)))
        wait2 = self._insert_backward_gather(graph, record, anchor)

        recreate: Dict[fx.Node, fx.Node] = {wait: wait2}
        last_inserted = wait2
        for node in sorted(
            (n for n in needed if n is not wait), key=lambda n: order[n]
        ):
            last_inserted = self._clone_with_remap(
                graph, node, recreate, wait, wait2, last_inserted
            )

        self._rewire_backward_users(recreate)
        # Rematerialized weight projections can be the only readers of a direction.
        # Remove just their dead forward views so packing sees the live fields.
        if any(n.meta.get("fsdp_weight_read") for n in recreate):
            for original in reversed(recreate):
                if original is not wait and not original.users:
                    graph.erase_node(original)
        self._insert_reshard_free(graph, wait2, record, order, backward=True)
        return True

    @staticmethod
    def _cloneable(node: fx.Node) -> bool:
        """Whether ``node`` can be cloned as a rematerialized view op."""
        # Replaying set would re-read a potentially freed self. Never replay writes either.
        if node.target is torch.ops.aten.set.source_Tensor:
            return False
        schema = getattr(node.target, "_schema", None)
        return node.op == "call_function" and callable(node.target) and not getattr(schema, "is_mutable", False)

    def _insert_backward_gather(
        self, graph: fx.Graph, record: _UnshardedParam, anchor: fx.Node
    ) -> fx.Node:
        """Insert the backward all_gather + wait pair before ``anchor``."""
        group_name, degree = self._param_group(
            record.param_node.meta.get("param_name", "")
        )
        with graph.inserting_before(anchor):
            gather_input = _gather_input(graph, record.param_node)
            if gather_input is not record.param_node:
                gather_input.meta["autograd_backward"] = True
            ag_node = graph.call_function(
                _c10d_functional.all_gather_into_tensor,
                args=(gather_input, degree, group_name),
            )
            dtype = record.param_node.meta.get("fsdp_compute_dtype")
            if dtype is not None:
                ag_node.meta["fsdp_compute_dtype"] = dtype
            ag_node.meta["comm_type"] = "fsdp_all_gather_backward"
            ag_node.meta["comm_group"] = group_name
            ag_node.meta["param_node"] = record.param_node.name
            ag_node.meta["param_name"] = record.param_node.meta.get("param_name")
            ag_node.meta["state_idx"] = record.param_node.meta.get("state_idx")
            ag_node.meta["fsdp_degree"] = degree
            ag_node.meta["fsdp_unsharded_nbytes"] = record.param_node.meta.get(
                "fsdp_unsharded_nbytes"
            )
            # This gather lives in the backward half; tag it so downstream
            # passes (e.g. PpPass phase classification) do not mistake it and
            # its remat clones for forward nodes — their only arg is a forward
            # state placeholder, which would otherwise imply the forward phase.
            ag_node.meta["autograd_backward"] = True
        with graph.inserting_before(anchor):
            wait_node = graph.call_function(
                _c10d_functional.wait_tensor, args=(ag_node,)
            )
            wait_node.meta["wait_for"] = ag_node.name
            wait_node.meta["autograd_backward"] = True
        self._set_gather_metadata(ag_node, wait_node)
        return wait_node

    def _clone_with_remap(
        self,
        graph: fx.Graph,
        node: fx.Node,
        recreate: Dict[fx.Node, fx.Node],
        wait: fx.Node,
        wait2: fx.Node,
        insert_after: fx.Node,
    ) -> fx.Node:
        """Clone ``node`` after ``insert_after``, remapping args to re-gathers."""
        args = tuple(self._remap_arg(a, recreate, wait, wait2) for a in node.args)
        kwargs = {
            k: self._remap_arg(v, recreate, wait, wait2) for k, v in node.kwargs.items()
        }
        with graph.inserting_after(insert_after):
            clone = graph.call_function(node.target, args=args, kwargs=kwargs)
        self._copy_recreated_meta(node, clone)
        # Rematerialized views serve the backward half, so they carry the
        # backward phase (see ``_insert_backward_gather``).
        clone.meta["autograd_backward"] = True
        recreate[node] = clone
        return clone

    @staticmethod
    def _rewire_backward_users(recreate: Dict[fx.Node, fx.Node]) -> None:
        """Point every backward consumer of an original node at its clone."""
        for original, clone in recreate.items():
            for user in list(original.users):
                if user.meta.get("autograd_backward", False):
                    user.replace_input_with(original, clone)

    def _insert_reshard_free(
        self,
        graph: fx.Graph,
        tensor: fx.Node,
        record: _UnshardedParam,
        order: Dict[fx.Node, int],
        backward: bool,
    ) -> None:
        """Free ``tensor``'s storage after its last reader in the phase."""
        grad_aliases: List[fx.Node] = []
        last_reader = self._last_data_reader(tensor, order, backward=backward, grad_aliases=grad_aliases)
        if last_reader is None:
            return
        comm_type = "fsdp_reshard_free_backward" if backward else "fsdp_reshard_free"
        with graph.inserting_after(last_reader):
            free_node = graph.call_function(_free_tensor_storage, args=(tensor, *grad_aliases))
            free_node.meta["comm_type"] = comm_type
            free_node.meta["param_name"] = record.param_node.meta.get("param_name")
            if backward:
                free_node.meta["autograd_backward"] = True

    def _alias_descendants(self, root: fx.Node) -> Set[fx.Node]:
        """Forward view descendants of ``root`` (nodes aliasing its storage).

        Only aliasing ops propagate: an op that allocates a new tensor
        (``mm``, ``addmm``, ``relu``, ...) copies the data out, so freeing
        ``root``'s storage does not invalidate it and it need not be
        rematerialized. Backward nodes terminate the walk.
        """
        return {user for user, aliases in self._alias_uses(root, backward=False) if aliases}

    def _alias_uses(self, root: fx.Node, backward: bool) -> Iterator[Tuple[fx.Node, bool]]:
        """Walk storage uses, keeping distinct return slots until a tuple is indexed."""
        stack = [(root, (0,))]
        seen = set()
        while stack:
            current, slots = stack.pop()
            if (current, slots) in seen:
                continue
            seen.add((current, slots))
            for user in current.users:
                if not backward and user.meta.get("autograd_backward"):
                    continue
                outputs = self._propagates_alias(user, current, slots)
                yield user, bool(outputs)
                if outputs:
                    stack.append((user, outputs))

    @staticmethod
    def _selected_slot(node: fx.Node, source: fx.Node) -> Optional[int]:
        """Separate tuple outputs, while list views have one shared schema slot."""
        if node.target is _GETITEM and isinstance(node.args[1], int):
            returns = getattr(getattr(source.target, "_schema", None), "returns", ())
            if len(returns) > 1:
                return node.args[1] % len(returns)
        return None

    @classmethod
    def _propagates_alias(cls, node: fx.Node, source: fx.Node, slots: Tuple[int, ...]) -> Tuple[int, ...]:
        """Return the output slots sharing storage with this specific input edge."""
        if node.op != "call_function":
            return ()
        target, aten = node.target, torch.ops.aten
        if node.meta.get("fsdp_weight_read") and node.args[0] is source:
            # Lowering replaces every data and scale output with a packed weight read.
            # Track all tuple slots so backward can re-gather just the directions it uses.
            returns = getattr(getattr(target, "_schema", None), "returns", ())
            return tuple(range(len(returns))) or (0,)
        if target is _GETITEM:
            container, index = node.args
            if isinstance(container, (list, tuple, dict)) and isinstance(index, (int, str)):
                return (0,) if container[index] is source else ()
            slot = cls._selected_slot(node, source)
            return (0,) if container is source and (slot is None or slot in slots) else ()

        # Schema exceptions: both set bindings alias source, while these views alias self.
        if target in (aten.set.source_Tensor, aten.set_.source_Tensor):
            position, name = 1, "source"
        else:
            if target is aten.dequantize.self:
                # Dense FP32 dequantize may alias self. Treat unknown dtypes conservatively.
                meta = source.meta.get("val", source.meta.get("tensor_meta"))
                if getattr(meta, "dtype", None) not in (None, torch.float32):
                    return ()
            elif target not in (aten.lift.default, _UNSAFE_VIEW,
                                aten.unsafe_split.Tensor, aten.unsafe_split_with_sizes.default):
                return cls._schema_aliases(node, source)
            position, name = 0, "self"
        value = node.args[position] if position < len(node.args) else node.kwargs.get(name)
        return (0,) if value is source else ()

    @staticmethod
    def _schema_aliases(node: fx.Node, source: fx.Node) -> Tuple[int, ...]:
        """Match input and output alias labels, including the wildcard of list views."""
        schema = getattr(node.target, "_schema", None)
        names = set()
        for position, argument in enumerate(getattr(schema, "arguments", ())):
            info = argument.alias_info
            if info is None:
                continue
            value = node.args[position] if position < len(node.args) else node.kwargs.get(argument.name)
            if any(leaf is source for leaf in tree_leaves(value)):
                names.update(info.before_set | info.after_set)
        if not names:
            return ()
        outputs = []
        for index, result in enumerate(schema.returns):
            info = result.alias_info
            if info is not None:
                labels = info.before_set | info.after_set
                if "*" in names or "*" in labels or names.intersection(labels):
                    outputs.append(index)
        return tuple(outputs)

    @classmethod
    def storage_roots(cls, value: fx.Node) -> Set[Tuple[fx.Node, int]]:
        """Walk the parameter lifetime edges in reverse to find a gradient's storage origins."""
        roots, seen = set(), set()
        stack = [(value, 0)]
        while stack:
            item = stack.pop()
            if item in seen:
                continue
            seen.add(item)
            node, slot = item
            parents = []
            for source in node.all_input_nodes:
                source_slot = cls._selected_slot(node, source) or 0
                if slot in cls._propagates_alias(node, source, (source_slot,)):
                    parents.append((source, source_slot))
            if parents:
                stack.extend(parents)
            else:
                roots.add(item)
        return roots

    def _feeds_backward(self, node: fx.Node, alias_nodes: Set[fx.Node]) -> bool:
        """Whether ``node`` (or an aliasing descendant) is read by backward."""
        memo: Dict[fx.Node, bool] = {}

        def visit(current: fx.Node) -> bool:
            """Whether ``current`` or an aliasing descendant reaches backward.

            Args:
                current: Node to test.

            Returns:
                True when a backward node consumes the node or its aliases.
            """
            if current in memo:
                return memo[current]
            memo[current] = False  # cycle guard (aliasing is a DAG)
            result = False
            for user in current.users:
                if user.meta.get("autograd_backward", False):
                    result = True
                    break
                if user in alias_nodes and visit(user):
                    result = True
                    break
            memo[current] = result
            return result

        return visit(node)

    def _storage_escapes(self, user: fx.Node, aliases: bool) -> bool:
        """Protect returned tensors and set_ bindings to external or redirected storage."""
        if user.op == "output":
            return True
        if user.target is not torch.ops.aten.set_.source_Tensor:
            return False
        target = user.args[0] if user.args else user.kwargs["self"]
        if not aliases or target.op in ("placeholder", "get_attr") or target.is_impure():
            return True
        return any(self._propagates_alias(target, arg, (0,)) for arg in target.all_input_nodes)

    def _last_data_reader(
        self, root: fx.Node, order: Dict[fx.Node, int], backward: bool,
        grad_aliases: Optional[List[fx.Node]] = None,
    ) -> Optional[fx.Node]:
        """Follow the gathered storage through views, bounds checks and collective waits."""
        last: Optional[fx.Node] = None
        last_pos = -1
        for user, aliases in self._alias_uses(root, backward):
            if self._storage_escapes(user, aliases):
                return None
            if bool(user.meta.get("autograd_backward", False)) != backward:
                continue
            if user.meta.get("comm_type") == "fsdp_reduce_scatter":
                # Wait sinking needs each missed alias as a dependency. Preparation
                # nodes themselves are absent from the first microbatch.
                preparation = rs_layout_preparation(user)
                if grad_aliases is not None and preparation:
                    grad = preparation[0].args[0]
                    if root not in _alias_ancestors([grad]):
                        grad_aliases.append(grad)
                user = next((n for n in user.users if n.target == _c10d_functional.wait_tensor), user)
            pos = order.get(user, -1)
            if pos > last_pos:
                last_pos = pos
                last = user
        return last

    @classmethod
    def _remap_arg(
        cls,
        arg: Any,
        recreate: Dict[fx.Node, fx.Node],
        wait: fx.Node,
        wait2: fx.Node,
    ) -> Any:
        """Rewrite an op arg for a rematerialized clone (nested containers)."""
        if arg is wait:
            return wait2
        if isinstance(arg, fx.Node):
            return recreate.get(arg, arg)
        if isinstance(arg, tuple):
            return tuple(cls._remap_arg(a, recreate, wait, wait2) for a in arg)
        if isinstance(arg, list):
            return [cls._remap_arg(a, recreate, wait, wait2) for a in arg]
        if isinstance(arg, dict):
            return {k: cls._remap_arg(v, recreate, wait, wait2) for k, v in arg.items()}
        return arg

    @staticmethod
    def _copy_recreated_meta(original: fx.Node, clone: fx.Node) -> None:
        """Copy the module/stack/shape metadata a remat clone needs."""
        for key in (
            "nn_module_stack",
            "custom",
            "stack_trace",
            "tensor_meta",
            "val",
            "fsdp_weight_read",
        ):
            value = original.meta.get(key)
            if value is not None:
                clone.meta[key] = value


class SourceGradientReductionPass(GraphPass):
    """Apply source-layout gradient scaling and replicate-axis all-reduce.

    Used when dense DP sharding is disabled (``fsdp_enabled=False``) but a
    TP/CP source layout still needs its gradients normalized and summed over
    replicated source axes. ``FSDPPass`` owns the same work when dense DP is
    enabled, so this pass is a no-op in that case.
    """

    name = "source_gradient_reduction"

    def run(
        self,
        graph_module: fx.GraphModule,
        pass_config: PassConfig,
        **kwargs: Any,
    ) -> fx.GraphModule:
        """Rewrite the joint graph's gradient outputs for source-layout sync.

        Args:
            graph_module: Traced joint fwd+bwd FX graph.
            pass_config: Parallel configuration; only used to skip when dense
                DP is enabled and ``FSDPPass`` already handles source layouts.
            **kwargs: ``model`` plus the compiler's ``gradient_reductions`` and
                ``source_gradient_groups`` policies.

        Returns:
            The transformed graph module.
        """
        if pass_config.fsdp_enabled:
            return graph_module
        if not dist.is_initialized() or dist.get_world_size() == 1:
            _LOG.info("Skipped: distributed not initialized or world_size=1")
            return graph_module
        reductions = dict(kwargs.get("gradient_reductions", {}))
        source_groups = dict(kwargs.get("source_gradient_groups", {}))
        if not reductions and not source_groups:
            return graph_module
        model = self._require_model(kwargs)
        output_node = self._output_node(graph_module.graph)
        if output_node is None:
            return graph_module
        changed = self._rewrite_outputs(
            graph_module, output_node, reductions, source_groups, model
        )
        if changed:
            graph_module.recompile()
        return graph_module

    @staticmethod
    def _require_model(kwargs: Dict[str, Any]) -> nn.Module:
        """Return the live model required to align gradients with trainable params."""
        model = kwargs.get("model")
        if model is None:
            raise ValueError(
                "SourceGradientReductionPass requires the live model via "
                "kwargs (model=...) to align gradients with trainable params"
            )
        return model

    @staticmethod
    def _output_node(graph: fx.Graph) -> Optional[fx.Node]:
        """Return the graph's output node, if present."""
        return next((n for n in graph.nodes if n.op == "output"), None)

    def _rewrite_outputs(
        self,
        graph_module: fx.GraphModule,
        output_node: fx.Node,
        reductions: Dict[str, GradientReduction],
        source_groups: Dict[str, str],
        model: nn.Module,
    ) -> bool:
        """Rewrite matching gradient outputs and return whether anything changed."""
        returned = output_node.args[0]
        if not isinstance(returned, (list, tuple)):
            return False
        graph = graph_module.graph
        state_fqns = getattr(graph_module, "state_fqns", [])
        num_state_inputs = getattr(graph_module, "num_state_inputs", 0)
        state_is_param = getattr(graph_module, "state_is_param", None)
        trainable = self._trainable_state_indices(
            state_fqns, num_state_inputs, state_is_param, model
        )
        num_loss_outputs = len(getattr(graph_module, "loss_dict_keys", []))
        num_grads = len(returned) - 1 - num_loss_outputs
        if num_grads != len(trainable):
            raise ValueError(
                f"Gradient count ({num_grads}) does not match trainable "
                f"parameter count ({len(trainable)}). The traced graph and "
                "the live model disagree on which parameters are trainable; "
                "refusing to insert source gradient reduction."
            )
        new_returned = list(returned)
        changed = False
        for i in range(1, len(new_returned) - num_loss_outputs):
            grad_node = new_returned[i]
            if not isinstance(grad_node, fx.Node):
                continue
            state_idx = trainable[i - 1]
            fqn = state_fqns[state_idx]
            reduction = reductions.get(fqn)
            source_group = source_groups.get(fqn)
            scale = reduction.scale if reduction is not None else None
            if scale is None and source_group is None:
                continue
            with graph.inserting_before(output_node):
                new_returned[i] = self._source_gradient_chain(
                    graph, grad_node, fqn, state_idx, scale, source_group
                )
            changed = True
        if changed:
            output_node.args = (
                type(returned)(new_returned),
            ) + tuple(output_node.args[1:])
        return changed

    @staticmethod
    def _trainable_state_indices(
        state_fqns: List[str],
        num_state_inputs: int,
        state_is_param: Optional[List[bool]],
        model: nn.Module,
    ) -> List[int]:
        """Return state indices of trainable parameters in ``state_fqns`` order."""
        return FSDPPass._build_trainable_state_indices(  # pylint: disable=protected-access
            state_fqns, num_state_inputs, state_is_param, model
        )

    @staticmethod
    def _source_gradient_chain(
        graph: fx.Graph,
        gradient: fx.Node,
        fqn: str,
        state_idx: int,
        scale: Optional[float],
        source_group: Optional[str],
    ) -> fx.Node:
        """Apply scaling and optional replicate-axis all-reduce to one gradient."""
        reduced = gradient
        preparation = []
        if scale is not None:
            reduced = graph.call_function(
                torch.ops.aten.mul.Tensor, args=(reduced, scale)
            )
            preparation.append(reduced)
        if source_group is not None:
            reduced = FSDPPass._insert_source_gradient_reduction(  # pylint: disable=protected-access
                graph, reduced, source_group
            )
        for node in preparation:
            node.meta.update(
                autograd_backward=True,
                fsdp_grad_reduction_prepare=True,
            )
        tag_gradient_identity(reduced, fqn, state_idx)
        return reduced
