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
Graph Compiler - compile a model into a parallel graph and run fwd+bwd.

Compiler surface of the graph-mode stack:

- ``compile`` traces the model into a joint forward+backward FX graph and
  runs the partitioning passes (FSDP / PP / overlap) on it.
- ``forward_backward`` executes the compiled graph against the live model
  state and deposits gradients into ``param.grad`` (accumulating, so several
  micro-batch calls may run before the caller's optimizer step).

Training-policy concerns (optimizer, dataloader loop, logging, batch device
placement) are deliberately out of scope; callers own them.
"""

from __future__ import annotations

__all__ = ["GraphCompiler"]

import logging
import math
import random
from collections import Counter
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch._prims_common import make_contiguous_strides_for
from torch.distributed.distributed_c10d import (
    _register_process_group,
    _resolve_process_group,
)
from torch.ops import _c10d_functional
from torch.utils._pytree import tree_flatten

from hyper_parallel.core.dtensor.device_mesh import DeviceMesh, init_device_mesh
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard, StridedShard
from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.models.build_options import FSDP2Config, get_device_type
from hyper_parallel.models.external_state import get_model_external_state, validate_host_joint_fsdp

from . import checkpoint_metadata, optimizer_state
from .gradient_accumulation import GradientSchedule
from .mixed_precision import GraphMixedPrecision
from .replica_gradients import ReplicaGradients, ReplicaLayout
from .pass_config import (
    GradientReduction,
    PassConfig,
    build_pass_config_from_trainer_config,
    normalize_dp_mode,
)
from .passes.pipeline import PassPipeline
from .passes.inductor_pass import validate_inductor_backend
from .passes.parallel.fsdp_pass import FsdpParamSpec, FsdpPlan
from .passes.parallel.pp_pass import PpPass
from .passes.activation_checkpoint import prepare_activation_checkpoint
from .passes.aclgraph_runtime import teardown_aclgraph
from .tracer.dynamic_shapes import has_dynamic_marks
from .tracer.graph_tracer import JointGraph, logical_parameter_shapes, run_traced_graph, trace_model_graph

_LOG = logging.getLogger(__name__)


def _reusable_shard_slots(joint: JointGraph) -> frozenset[int]:
    """Find exclusive, out-of-place collective results in the final FX graph."""
    module = joint.graph_module
    output = module.graph.find_nodes(op="output")[0]
    values = output.args[0]
    uses = Counter(value for value in values if isinstance(value, torch.fx.Node))
    slots = set()
    for index, name in enumerate(joint.param_names):
        if name not in module.fsdp_sharded_param_names or name in joint.unused_params:
            continue
        wait = values[1 + index]
        if not isinstance(wait, torch.fx.Node) or wait.target != _c10d_functional.wait_tensor:
            continue
        # A source-layout all-reduce can follow RS. Only take the last wait,
        # never a bucket slice, intermediate result or another returned alias.
        if wait.meta.get("param_name") != name or len(wait.users) != 1 or uses[wait] != 1:
            continue
        launch = wait.args[0]
        if len(launch.users) == 1 and launch.target in (
            _c10d_functional.reduce_scatter_tensor, _c10d_functional.all_reduce
        ):
            slots.add(index)
    return frozenset(slots)


def _matches_grad_layout(param: torch.Tensor, grad: torch.Tensor) -> bool:
    """Require standalone storage with the same layout as the optimizer parameter."""
    return (
        # A tensor subclass without view metadata cannot prove exclusive ownership.
        not grad.requires_grad and not grad.is_inference() and getattr(grad, "_base", grad) is None
        and grad.dtype == param.dtype and grad.device == param.device
        and grad.shape == param.shape and grad.stride() == param.stride()
        and grad.storage_offset() == 0 and grad.untyped_storage().nbytes() == grad.numel() * grad.element_size()
    )


@contextmanager
def _preserve_python_rng():
    """Keep tracing and graph passes from advancing the training RNG.

    Lazy compilation happens again after checkpoint restore. Compiler-only
    random draws must not change the restored Python random stream.
    """
    state = random.getstate()
    try:
        yield
    finally:
        random.setstate(state)


def _get_graph_fsdp_config(trainer_config: Optional[Any]) -> Optional[FSDP2Config]:
    """Reject eager-only communication options at compiler construction."""
    config = getattr(trainer_config, 'fsdp_config', None)
    if (
        getattr(config, "comm_fusion_modules", ())
        or getattr(config, "reduce_comm_interval", None) is not None
    ):
        raise ValueError("FSDP comm_fusion_modules and reduce_comm_interval require eager execution")
    return config


class GraphCompiler:
    """
    Graph-mode Compiler

    Users provide model code and parallel configuration.
    The compiler handles graph capture and all parallel logic
    (FSDP / PP / overlap passes), then runs forward+backward per step.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        train_fn: Callable,
        pass_config: Optional[PassConfig] = None,
        trainer_config: Optional[Any] = None,
        device: Optional[torch.device] = None,
        mesh_context: Optional[Any] = None,
        dynamic: Optional[bool] = None,
        source_shard_info: Optional[dict] = None,
    ) -> None:
        """
        Args:
            model: Model to compile
            train_fn: Training function signature: (model, input, label) -> loss
            pass_config: Parallel configuration. When omitted, the compiler
                projects ``trainer_config`` onto a graph-mode ``PassConfig``;
                if both are omitted, it uses ``PassConfig()``.
            trainer_config: Optional trainer topology used only to infer a
                default ``PassConfig`` when ``pass_config`` is omitted.
            device: Device to place the model and run the graph on. Defaults
                to the available accelerator (CUDA/NPU), otherwise CPU.
            mesh_context: Optional automodel ``MeshContext`` carrying the
                pre-built parallel meshes. Model forwards retain their TP/EP
                groups; the compiler registers the dense shard sub-mesh under
                ``"fsdp"``, the expert EDP shard sub-mesh under
                ``"fsdp_expert"``, and (when the expert mesh replicates) the
                expert EDP replicate sub-mesh under ``"fsdp_expert_replicate"``.
            dynamic: Enable symbolic tracing of marked dimensions. Defaults to trainer_config.compile.dynamic.
            source_shard_info: Source placements and meshes returned by apply_sharding_plan,
                before FSDP cuts the localized parameters.
        """
        if (getattr(mesh_context, "vp_size", 1) > 1
                or any("vp" in (getattr(mesh, "mesh_dim_names", ()) or ())
                       for _, mesh in (source_shard_info or {}).values())):
            raise ValueError("Graph compilation does not yet support vocabulary row or storage sharding")
        compile_config = getattr(trainer_config, "compile", None)
        self.dynamic = (
            getattr(compile_config, "dynamic", False) if dynamic is None else dynamic
        )
        if not isinstance(self.dynamic, bool):
            raise ValueError("dynamic must be a bool")
        self.model = model
        self.train_fn = train_fn
        # Snapshot the pre-partition parameter identities: graph PP prunes
        # foreign-stage modules in place, and later optimizer cleanup must only
        # drop parameters that were actually removed, never unrelated
        # optimizer-owned tensors such as FP32 masters or host parameters.
        self._pre_compile_parameter_ids = {id(parameter) for parameter in model.parameters()}
        self._explicit_pass_config = pass_config is not None
        self.pass_config = self._resolve_pass_config(
            pass_config=pass_config,
            trainer_config=trainer_config,
            mesh_context=mesh_context,
        )
        self._mesh_context = mesh_context
        self.source_shard_info = source_shard_info
        self._fsdp_mesh = None
        self._expert_fsdp_mesh = None
        self._expert_shard_degree: Optional[int] = None
        self._expert_replicate_group_name: Optional[str] = None
        self._expert_replicate_degree: int = 1
        self._fsdp_config = _get_graph_fsdp_config(trainer_config)
        # Set by ``forward_backward_micro_batches`` before the lazy compile:
        # that whole-step entry follows the Trainer loss contract (every
        # microbatch loss is a token-weighted numerator, normalized later by
        # ``prepare_optimizer_step``), so a PP schedule must SUM its
        # microbatches. The single-call ``forward_backward`` entry keeps the
        # legacy self-normalized mean.
        self._whole_step_call = False
        # Whole-step graph PP microbatch count; read by ``_build_pass_kwargs``
        # so PpPass installs per-(field, microbatch) stub placeholders.
        self._pp_num_microbatches: Optional[int] = None
        # Canonical user-input layout captured on the first whole-step compile.
        # The PP stub binds inputs positionally to the traced ``user_inputs_spec``
        # order, so every later step is re-flattened against this spec rather
        # than its own dict insertion order (which may change between steps).
        self._pp_input_spec: Any = None
        # Per flattened user input: (shape, dtype, device) for tensors, else
        # ``None``. Check these before lazy compilation mutates the model.
        self._pp_input_leaf_meta: Optional[
            List[Optional[Tuple[Tuple[int, ...], torch.dtype, torch.device]]]
        ] = None
        # Exact leaf type per flattened user input, so a leaf that was a
        # constant (``None``/int/bool) at trace time cannot silently become a
        # tensor later and be ignored by the tensor-only metadata check.
        self._pp_input_leaf_types: Optional[List[type]] = None
        # Non-tensor leaf value per flattened input (``None`` for tensors). The
        # tracer bakes Python constants into the graph -- a value used in
        # ``if``/loops selects one branch at trace time -- so a later change of
        # the same type (``False`` -> ``True``) must fail instead of silently
        # replaying the first branch.
        self._pp_input_leaf_values: Optional[List[Any]] = None
        self._fp32_main_params = getattr(getattr(trainer_config, "optimizer", None), "fp32_main_params", False)
        self._mixed_precision: Optional[GraphMixedPrecision] = None
        self._requires_replica_sync: Optional[bool] = None
        self._first_microbatch: Optional[bool] = None
        self._microbatch = (0, 1)
        self._gradient_schedule: Optional[GradientSchedule] = None
        self._reusable_grad_slots: frozenset[int] = frozenset()
        self._replica_sync_prepared = False
        self._replica_gradients: Optional[ReplicaGradients] = None
        self._parameter_meshes = {}
        self._parameter_groups = {}
        self._parameter_order = {}
        self._parameter_shapes = {}
        self._parameter_layouts = None
        self._optimizer_layout_source = None
        self._optimizer_parameter_layouts = None
        self._layout_signature = None
        self._source_parameter_layouts = None
        self._source_layout_signature = None
        self._post_compile_hooks: List[Callable[[], None]] = []
        self._post_compile_error: Optional[BaseException] = None
        self._compile_started = False
        self.device = device or torch.device(get_device_type())

        self.pass_config.validate()

        self._joint_graph = None
        self._expert_param_names: set[str] = set()
        self._pytree_pre_hook: Optional[Callable[[], None]] = None
        # Set when the PP hybrid mesh registered a "pp" process group; makes
        # ``_build_pass_kwargs`` hand the group name to ``PpPass``.
        self._pp_group_name: Optional[str] = None
        # Logical name -> process-unique registered name (collisions across
        # GraphCompiler instances get a deterministic suffix).
        self._mesh_group_names: Dict[str, str] = {}
        # True when the "pp" group came from an eager ``MeshContext.pp_mesh``
        # rather than the self-built 2-D ``(pp, DP)`` fallback. ``PpPass`` uses
        # it to trust the already-validated topology (HSDP, TP/CP tiles).
        self._pp_from_context = False

    @staticmethod
    def _resolve_pass_config(
        *,
        pass_config: Optional[PassConfig],
        trainer_config: Optional[Any],
        mesh_context: Optional[Any],
    ) -> PassConfig:
        """Resolve pass configuration from explicit or trainer-level input."""
        if pass_config is not None:
            return pass_config
        if trainer_config is not None:
            # Keep CP gradients on the deferred replica axis even with one shard.
            # Ordinary replica-only meshes use the DDP promotion during mesh init.
            replica_sync = (
                GraphCompiler._is_replica_only_dp(mesh_context)
                and getattr(mesh_context, "cp_size", 1) > 1
                and getattr(mesh_context, "pp_size", 1) == 1
            )
            return build_pass_config_from_trainer_config(
                trainer_config, fsdp_enabled=True if replica_sync else None,
                dp_size=getattr(mesh_context, "dp_size", None),
            )
        return PassConfig()

    @property
    def is_compiled(self) -> bool:
        """Whether a joint graph has already been compiled."""
        return self._joint_graph is not None

    @property
    def parameter_layouts(self) -> Optional[dict]:
        """Final parameter-identity layouts, available after lazy compilation.

        Cache metadata only: gradients may be replaced on every optimizer step.
        Replacing a parameter invalidates the mapping, as does compiling again.
        """
        if self._joint_graph is None:
            return None
        parameters = dict(self.model.named_parameters())
        signature = tuple((id(param), tuple(param.shape), param.dtype, param.device) for param in parameters.values())
        if signature != self._layout_signature:
            layouts = self._build_parameter_layouts(parameters)
            external = get_model_external_state(self.model)
            bind = getattr(external, "bind_joint_layouts", None)
            if bind is not None:
                sharded = getattr(self._joint_graph.graph_module, "fsdp_sharded_param_names", ())
                valid_rows = {
                    param: self._valid_shard_rows(name, param)
                    for name, param in parameters.items() if name in sharded
                }
                bind(layouts, valid_rows=valid_rows)
            self._parameter_layouts = layouts
            self._layout_signature = signature
            self._joint_graph.graph_module.parameter_layouts = self._parameter_layouts
        return self._parameter_layouts

    def _valid_shard_rows(self, name: str, parameter: torch.nn.Parameter) -> int:
        """Count the local row prefix before padding, on this parameter's FSDP or EDP axis."""
        mesh = self._parameter_fsdp_mesh(name)
        axis = self._fsdp_shard_axis(mesh)
        coordinate = mesh.get_coordinate()
        if coordinate is None:
            raise ValueError(f"Current rank is outside the FSDP mesh for graph optimizer parameter {name!r}")
        rows = parameter.shape[0]
        remaining = self._parameter_shapes[name][0] - coordinate[axis] * rows
        return min(rows, max(remaining, 0))

    @property
    def optimizer_parameter_layouts(self) -> Optional[dict]:
        """Return logical layouts and valid local shapes after physical sharding.

        Matrix optimizers and external joint clipping share the pass's
        ceil-chunk row bounds, including empty trailing shards.
        """
        layouts = self.parameter_layouts
        if layouts is None:
            return None
        if layouts is self._optimizer_layout_source:
            return self._optimizer_parameter_layouts
        sharded = getattr(self._joint_graph.graph_module, "fsdp_sharded_param_names", frozenset())
        replicate_names = getattr(self._fsdp_config, "replicate_params", None) or ()
        replicas = {self.model.get_parameter(name) for name in replicate_names}
        result = {}
        for name, parameter in self.model.named_parameters():
            if parameter not in layouts:
                continue
            shape = self._parameter_shapes.get(name)
            if shape is None:
                raise ValueError(f"Missing pre-shard shape for graph optimizer parameter {name!r}")
            local_shape = tuple(parameter.shape)
            mesh = self._parameter_meshes.get(name)
            # Eager retains Shard(0) even on a size-one axis. Muon uses that placement
            # to group updates, while clipping and checkpoints need the original storage layout.
            singleton_shard = name not in sharded and self._is_singleton_shard_mesh(mesh)
            if singleton_shard and parameter.requires_grad and parameter.ndim > 0 and parameter not in replicas:
                layout = self._build_parameter_layout(
                    parameter, mesh, self.source_layout_for_parameter(name), sharded=True, unsharded_shape=shape,
                )
                result[parameter] = (layout, local_shape)
                continue
            if name in sharded:
                local_shape = (self._valid_shard_rows(name, parameter), *local_shape[1:])
            source_layout = self.source_global_layout(name, len(shape))
            if source_layout is not None:
                shape = source_layout.get_global_shape(shape)
            layout = layouts[parameter]
            if tuple(shape) != tuple(layout.tensor_shape):
                layout = copy(layout)
                layout.set_tensor_meta(tuple(shape), make_contiguous_strides_for(shape), parameter.dtype)
            result[parameter] = (layout, local_shape)
        # _build_parameter_layout puts the DP mesh first: DDP/HSDP replicate on axis 0,
        # while shard-only meshes have no replica axis. Never deduplicate over appended TP/EP axes.
        for parameter, (layout, _) in result.items():
            # pylint: disable-next=protected-access
            parameter._hsdp_replica_mesh_dim = 0 if layout.placements[0].is_replicate() else None
        self._optimizer_layout_source = layouts
        self._optimizer_parameter_layouts = result
        return result

    @property
    def source_parameter_layouts(self) -> Optional[dict]:
        """Layouts of live parameter storage before compile, including pre-initialized FSDP shards."""
        if self._joint_graph is not None:
            return None
        parameters = dict(self.model.named_parameters())
        signature = tuple((id(param), tuple(param.shape), param.dtype, param.device) for param in parameters.values())
        if signature != self._source_layout_signature:
            self._source_parameter_layouts = (
                checkpoint_metadata.build_source_parameter_layouts(self, parameters)
            )
            self._source_layout_signature = signature
        return self._source_parameter_layouts

    @property
    def joint_graph(self) -> Optional[Any]:
        """The compiled joint graph, or ``None`` before lazy compilation."""
        return self._joint_graph

    @property
    def mesh_context(self) -> Optional[Any]:
        """The automodel mesh context attached at construction, if any."""
        return self._mesh_context

    @property
    def parameter_shapes(self) -> Dict[str, Tuple[int, ...]]:
        """Pre-shard parameter shapes captured at compile time (name -> shape)."""
        return self._parameter_shapes

    def ensure_expert_param_names(self) -> None:
        """Populate expert FQNs from the model when no plan already provides them.

        Checkpoint metadata can be requested before the lazy compile, so this
        mirrors the expert discovery ``_init_expert_dp`` performs during mesh
        setup.
        """
        if self._expert_param_names or self._mesh_context is None:
            return
        if getattr(self._mesh_context, "ep_size", 1) <= 1:
            return
        self._expert_param_names = self._discover_expert_param_names()

    def _discover_expert_param_names(self) -> set[str]:
        """Resolve EP parameter owners and their aliases from source layouts or bound local experts."""
        parameters = {
            id(parameter)
            for module in self.model.modules()
            if hasattr(module, "local_expert_count")
            for parameter in module.parameters(recurse=False)
        }
        named = dict(self.model.named_parameters(remove_duplicate=False))
        # EP ownership also covers expert-parallel module families.
        for name, (_, mesh) in (self.source_shard_info or {}).items():
            if name in named and "ep" in (getattr(mesh, "mesh_dim_names", None) or ()):
                parameters.add(id(named[name]))
        return {name for name, parameter in named.items() if id(parameter) in parameters}

    def _validate_compile_mode(self) -> None:
        """Reject unsupported ownership and dynamic pipeline combinations."""
        external = get_model_external_state(self.model)
        if external is not None and (external.parameters or hasattr(external, "validate_joint_graph")):
            validate = getattr(external, "validate_joint_graph", None)
            if not callable(validate):
                raise ValueError("GraphCompiler does not support externally managed parameters without graph bindings")
            validate_host_joint_fsdp(self._fsdp_config)
            validate(self.pass_config, self._fp32_main_params)

        # Validate the terminal backend before tracing / partitioning mutates
        # the live model, so a missing DVM backend fails on a retry-safe state.
        validate_inductor_backend(self.pass_config)

        if self.dynamic and self.pass_config.pp_enabled:
            raise ValueError(
                "Dynamic shapes with pipeline parallel are not supported yet; disable PP or dynamic shapes"
            )

    def _build_mixed_precision(self) -> Optional[GraphMixedPrecision]:
        """Reuse eager precision and reject combinations requiring a different sync schedule."""
        config = self._fsdp_config
        if not isinstance(config, FSDP2Config):
            return None
        precision = config.mix_precision
        if not any((precision.param_dtype, precision.reduce_dtype, precision.output_dtype, precision.custom_params)):
            return None
        multi_rank = dist.is_initialized() and dist.get_world_size() > 1
        if not self.pass_config.fsdp_enabled:
            # A one-rank trainer can apply the dtype policy without enabling FSDP passes.
            if self._explicit_pass_config or multi_rank:
                return None
        mesh = self._mesh_context or MeshContext()
        manager = FSDP2Manager(config, mesh, self._fp32_main_params)
        policy, modules = manager.mixed_precision_bindings(self.model, self.source_shard_info)
        mixed_precision = GraphMixedPrecision(self.model, policy, modules)
        if self.pass_config.defer_shard_reduction:
            if policy.apply_grad_on_fp32_main_grad:
                raise ValueError("Deferred reduction does not support separate FP32 main_grad writeback")
            if any(compute is not None for compute, _ in mixed_precision.parameter_dtypes.values()):
                raise ValueError("Parameter casts do not support deferred gradient sync")
        # Module I/O casts can still apply with the existing communication schedule.
        if not mixed_precision.has_param_or_grad_casts:
            return mixed_precision
        # FSDP/HSDP replica axes are supported (replica mixed precision); only CP
        # still needs a different sync schedule.
        if mesh.cp_size > 1:
            raise ValueError("Graph FSDP mixed precision requires CP=1")
        if config.replicate_params:
            raise ValueError("Graph FSDP mixed precision does not support replicate_params")
        return mixed_precision

    def _prepare_ac_scope(self) -> Any:
        """Resolve activation-checkpoint scope before the joint trace."""
        if self.pass_config.ac_mode == "off":
            return None
        return prepare_activation_checkpoint(self.model, self.pass_config)

    def _trace_kwargs(self) -> dict[str, Any]:
        """Return the optional ``trace_model_graph`` keyword arguments."""
        trace_kwargs: dict[str, Any] = {}
        if self._mixed_precision is not None:
            trace_kwargs["mixed_precision"] = self._mixed_precision
        if self.dynamic:
            trace_kwargs["dynamic"] = True
        return trace_kwargs

    def compile(self, **inputs: Any) -> None:
        """
        Compile model into parallel graph

        Users can explicitly call this, or it will be automatically compiled
        at first forward_backward

        Args:
            **inputs: Model inputs, forwarded to ``train_fn`` as keyword
                arguments and used to trace the joint graph
        """
        self._compile(inputs, full_pp_batch=False)

    @staticmethod
    def _first_pp_microbatch(inputs: dict, size: int) -> dict:
        """Slice batched leaves once per tensor, preserving repeated input identities."""
        leaves, spec = tree_flatten(inputs)
        batched = [value for value in leaves if isinstance(value, torch.Tensor) and value.ndim]
        if not batched:
            raise ValueError("PP requires at least one batched tensor model input")
        batch = batched[0].shape[0]
        if not batch or batch % size:
            raise ValueError(f"PP requires a positive batch size divisible by pp_microbatch_size {size}, got {batch}")
        views = {}
        for value in batched:
            if value.shape[0] != batch:
                raise ValueError(f"PP expected batch size {batch} for all batched inputs, got {value.shape[0]}")
            if id(value) not in views:
                views[id(value)] = value[:size]
        return spec.unflatten([views.get(id(value), value) for value in leaves])

    @_preserve_python_rng()
    def _compile(self, inputs: dict, *, full_pp_batch: bool) -> None:
        """Prepare the trace sample after any custom pytree registration."""
        if self._compile_started:
            raise RuntimeError(
                "GraphCompiler.compile() may only be called once: the "
                "partitioning passes mutate the live model in place, so "
                "re-compiling (even after a failed attempt) would trace an "
                "already-partitioned model"
            )
        self._validate_compile_mode()
        self._prepare_pytree()
        if self.pass_config.pp_enabled and has_dynamic_marks(tree_flatten(inputs)[0]):
            raise ValueError("Dynamic input marks are incompatible with pipeline parallel tracing")

        self._validate_ep_topology()
        self._validate_tp_topology()

        if (
            self._needs_mesh_init()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            self._init_device_mesh(self._mesh_context)

        # Mesh initialization can infer a single pipeline stage from the DP degree.
        if full_pp_batch and PpPass.is_active(self.pass_config):
            inputs = self._first_pp_microbatch(inputs, self.pass_config.pp_microbatch_size)

        # Activation checkpointing must resolve its scope BEFORE tracing so
        # block discovery happens once. The pass receives the same scope; a
        # directly injected scope's optional runtime hook also runs here, before
        # the model's forward reads the state it configures.
        ac_scope = self._prepare_ac_scope()

        self._bind_parameter_meshes()
        self._parameter_shapes = logical_parameter_shapes(self.model)
        self._layout_signature = None

        self._mixed_precision = self._build_mixed_precision()
        joint_graph = trace_model_graph(
            self.model, self.train_fn, inputs, **self._trace_kwargs()
        )

        config = self.pass_config
        if config.defer_shard_reduction:
            # Capture only after the microbatch graphs have been specialized.
            config = replace(config, aclgraph_mode="off")
        pipeline = PassPipeline.from_config(config)

        pass_kwargs = self._build_pass_kwargs()
        # Backend compilation and capture passes use fake inputs to refresh
        # metadata on regions transformed by earlier passes.
        pass_kwargs["example_inputs"] = joint_graph.example_inputs
        if ac_scope is not None:
            pass_kwargs["ac_scope"] = ac_scope

        # Mutating passes make retries unsafe even if a later backend fails.
        self._compile_started = True
        self._replica_sync_prepared = pass_kwargs.get("defer_replica_all_reduce", False)
        # Partitioning passes may return a new GraphModule.
        joint_graph.graph_module = pipeline.run(joint_graph.graph_module, **pass_kwargs)

        if joint_graph.input_guards is not None:
            joint_graph.input_guards.refresh()
        self._joint_graph = joint_graph
        hooks, self._post_compile_hooks = self._post_compile_hooks, []
        self._run_post_compile_hooks([
            self._refresh_external_layouts, self._init_replica_gradients, *hooks, self._init_accumulation,
        ])

    def _init_accumulation(self) -> None:
        """Specialize the final graph after parallel layout and replica setup."""
        joint_graph = self._joint_graph
        precision = self._mixed_precision
        dtypes = precision.parameter_dtypes if precision else {}
        if self.pass_config.defer_shard_reduction:
            if self._replica_gradients is not None:
                raise ValueError("Cannot defer both shard and replica reductions")
            promote = {name for name, (_, reduce) in dtypes.items() if reduce == torch.float32}
            self._gradient_schedule = GradientSchedule(joint_graph, self.pass_config, self.model, promote)
        elif precision is not None:
            # The ordinary .grad path rounds reduced shards to storage dtype
            # before each add. Keep separate main_grad and compute casts on their existing path.
            if not precision.policy.apply_grad_on_fp32_main_grad and not any(c for c, _ in dtypes.values()):
                joint_graph.cast_shards = {name for name, (_, reduce) in dtypes.items() if reduce is not None}
        elif self._can_accumulate_shards():
            self._reusable_grad_slots = _reusable_shard_slots(joint_graph)

    def _refresh_external_layouts(self) -> None:
        """Publish final storage layouts before initial hooks and after parameter replacement."""
        if hasattr(get_model_external_state(self.model), "bind_joint_layouts"):
            # The property rebinds the external state only on cache invalidation.
            _ = self.parameter_layouts

    def _run_post_compile_hooks(self, hooks: List[Callable[[], None]]) -> None:
        """Keep a failed initialization from exposing a partially restored graph."""
        try:
            for hook in hooks:
                hook()
        except BaseException as exc:
            self._post_compile_error = exc
            raise

    def add_post_compile_hook(self, hook: Callable[[], None]) -> None:
        """Run ``hook`` once the next lazy compile has sharded the live model.

        Args:
            hook: No-argument callable invoked after the passes mutate the live
                model; if compilation already happened it runs immediately.
        """
        if self._post_compile_error is not None:
            raise RuntimeError(
                "Graph post-compile initialization failed; rebuild the trainer"
            ) from self._post_compile_error
        if self.is_compiled:
            self._run_post_compile_hooks([hook])
            return
        self._post_compile_hooks.append(hook)

    def reshard_optimizer_state(self, optimizers: Any) -> None:
        """Re-shard pre-compile optimizer state onto the live FSDP shards.

        Restored moments are dense at the pre-compile parameter shapes; once the
        passes shard the model they must follow the same padded chunk geometry
        or the first optimizer step sees a shape mismatch. See
        :func:`~hyper_parallel.compile.optimizer_state.reshard_optimizer_state`.

        Args:
            optimizers: One optimizer or a list of optimizers whose leaf
                ``state`` tensors should be re-sharded in place.
        """
        optimizer_state.reshard_optimizer_state(self, optimizers)

    def prune_optimizer_parameters(self, optimizers: Any) -> int:
        """Drop model parameters removed by graph partitioning from optimizers.

        Pipeline partitioning prunes foreign-stage modules from the live model,
        leaving the pre-compile optimizer's parameter groups pointing at
        parameters the model no longer owns. Saving such an optimizer makes the
        distributed checkpoint optimizer state-dict builder fail to map their
        IDs onto model FQNs. Call this from a post-compile hook so the optimizer
        matches the live model before the first update or checkpoint save.

        Args:
            optimizers: One optimizer or a list of optimizers whose leaf
                parameter groups and state should be pruned in place.

        Returns:
            The number of stale parameter slots removed.
        """
        return optimizer_state.prune_optimizer_parameters(self, optimizers)

    def attach_shard_metadata(self, *, strict_strided: bool = True) -> None:
        """Annotate graph-sharded parameters for HF export and DCP consumers.

        Args:
            strict_strided: Raise on a strided FSDP shard (export cannot describe
                it). Optimizer resharding passes False so an unrelated strided
                parameter does not block resharding of parameters that do have
                optimizer state.
        """
        checkpoint_metadata.attach_shard_metadata(self, strict_strided=strict_strided)

    def attach_source_shard_metadata(self) -> None:
        """Annotate live parameter shards for checkpointing before compile."""
        checkpoint_metadata.attach_source_shard_metadata(self)

    def _init_replica_gradients(self) -> None:
        """Build the replica reduction after the joint graph is available."""
        reductions = self._joint_graph.graph_module.meta.get("deferred_replica_gradients")
        if not reductions:
            return
        reductions = {
            index: policy for index, policy in reductions.items()
            if self._joint_graph.param_names[index] not in self._joint_graph.unused_params
        }
        if not reductions:
            return
        params = dict(self.model.named_parameters())
        dtypes = self._mixed_precision.parameter_dtypes if self._mixed_precision else {}
        layouts = {}
        for index, (group, _) in reductions.items():
            name = self._joint_graph.param_names[index]
            if group is None or name not in self._parameter_order:
                continue
            compute, reduce = dtypes.get(name, (None, None))
            param = params[name]
            layouts[index] = ReplicaLayout(*self._parameter_order[name], reduce or compute or param.dtype, param.shape)
        self._replica_gradients = ReplicaGradients(
            reductions, layouts, comm_fusion=getattr(self._fsdp_config, "comm_fusion", False)
        )

    def discard_step(self) -> None:
        """Drop unpublished gradients and retained parameters without evicting compiled graphs."""
        self._microbatch = (0, 1)
        if self._gradient_schedule is not None:
            self._gradient_schedule.reset()
        if self._replica_gradients is not None:
            self._replica_gradients.reset()

    def set_microbatch(self, index: int, count: int) -> None:
        """Select the next joint graph for a step with deferred FSDP reduction.

        Args:
            index: Zero-based microbatch index in the current optimizer step.
            count: Number of microbatches in this step.
        """
        if not 0 <= index < count:
            raise ValueError(f"Invalid microbatch {index} of {count}")
        self._microbatch = (index, count)
        if index == 0 and self._gradient_schedule is not None:
            self._gradient_schedule.reset()

    def set_requires_replica_sync(self, required: Optional[bool], *, new_step: bool = False) -> None:
        """Set the replica synchronization policy for the next microbatch.

        Args:
            required: Whether to reduce now. None uses the default immediate sync.
            new_step: Mark the first microbatch and discard stale replica gradients.

        Raises:
            ValueError: If PP is asked to defer stage-local replica synchronization.
            RuntimeError: If a policy is requested after compiling a non-PP inline-only graph.
        """
        if self.pass_config.pp_enabled:
            # PP prunes foreign parameters after FSDP records global gradient indices.
            if required is False:
                raise ValueError("Graph PP does not support deferred replica synchronization")
            return
        if required is not None and self.is_compiled and not self._replica_sync_prepared:
            raise RuntimeError("Call set_requires_replica_sync before compiling the graph")
        self._requires_replica_sync = required
        self._first_microbatch = new_step
        if new_step and self._replica_gradients is not None:
            self._replica_gradients.reset()

    def forward_backward(self, **inputs: Any) -> Any:
        """
        Execute one compiled forward+backward step.

        Compiles lazily on the first call. Gradients are ACCUMULATED into
        ``param.grad`` (not overwritten), so several micro-batch calls may
        run before the caller's optimizer step / zero_grad. With PP, lazy
        compilation traces the first microbatch of the full batch. For
        per-microbatch scalar vectors, explicitly compile with a scalar
        sample so the schedule can distinguish them from batched vectors.

        Args:
            **inputs: Model inputs, forwarded to ``train_fn`` as keyword
                arguments (must live on the compiler's device)

        Returns:
            tuple: ``(loss, loss_dict)`` — the backward loss and the named
            loss values emitted by ``train_fn`` as extra graph outputs after
            the gradients (empty when ``train_fn`` returned a bare loss
            tensor).
        """
        if self._post_compile_error is not None:
            raise RuntimeError(
                "Graph post-compile initialization failed; rebuild the trainer"
            ) from self._post_compile_error
        if self._joint_graph is None:
            if self.pass_config.pp_enabled:
                self._compile(inputs, full_pp_batch=True)
            else:
                self.compile(**inputs)
        else:
            schedule = getattr(
                getattr(self._joint_graph, "graph_module", None),
                "pp_schedule",
                None,
            )
            if schedule is not None and getattr(schedule, "grad_reduction", "mean") == "sum":
                raise ValueError(
                    "GraphCompiler was compiled for a whole optimizer step "
                    "(forward_backward_micro_batches); this single-call "
                    "forward_backward() entry feeds one value per field into a "
                    "micro-list schedule. Build a fresh compiler for the "
                    "single-call path, or keep using "
                    "forward_backward_micro_batches()."
                )

        loss, grads, loss_dict = self._run_graph(**inputs)
        if grads is not None:
            self._accumulate_grads(grads)

        return loss, loss_dict

    def forward_backward_micro_batches(
        self, micro_batches: Sequence[dict]
    ) -> Tuple[Any, Dict[str, Any], List[Dict[str, Any]]]:
        """Run one optimizer step's micro-batches in a single graph call.

        Pipeline parallelism needs the whole step inside one schedule
        invocation: ``PpPass`` installs a schedule that pipelines every
        microbatch, so the caller must hand them over together (mirroring the
        eager ``pipeline_forward_backward(batches, count)`` contract). The
        joint graph is traced with the FIRST micro-batch — its baked shapes
        describe one microbatch.

        Under graph PP each per-microbatch value is passed through untouched:
        no concatenation or slicing copies the step batch. The schedule
        indexes each microbatch directly, so non-batch-aligned, per-microbatch
        and custom-pytree inputs work exactly as in eager.

        Args:
            micro_batches: One ``train_fn`` keyword mapping per micro-batch.
                Each leaf is forwarded once per microbatch (referenced, not
                copied); every micro-batch must share the first (traced)
                spec's key set and nesting. Key insertion order may differ:
                leaves are realigned to the order pinned by the first
                (traced) step.

        Returns:
            ``(loss, loss_dict, per_microbatch_metrics)`` — the step loss and
            named metrics reduced by the installed schedule (empty
            ``per_microbatch_metrics`` when the schedule publishes none).
        """
        if not micro_batches:
            raise ValueError("forward_backward_micro_batches needs at least one micro-batch")
        if not self.pass_config.pp_enabled:
            raise ValueError(
                "forward_backward_micro_batches() requires graph pipeline "
                "parallelism; use forward_backward() for the single-call entry"
            )
        if self._post_compile_error is not None:
            raise RuntimeError(
                "Graph post-compile initialization failed; rebuild the trainer"
            ) from self._post_compile_error
        if self._joint_graph is None:
            self._prepare_pytree()
        # Validate the step layout before the lazy compile bakes the first
        # microbatch's shapes into the graph: structure and (static) shapes.
        # The canonical spec is pinned by the first compile and reused on every
        # later step, so a different dict key order cannot silently reorder the
        # positional PP stub bindings.
        if self._joint_graph is None or self._pp_input_spec is None:
            first_flat, self._pp_input_spec = tree_flatten(micro_batches[0])
            self._pp_input_leaf_meta = [
                self._tensor_meta(value) for value in first_flat
            ]
            self._pp_input_leaf_types = [value.__class__ for value in first_flat]
            self._pp_input_leaf_values = [
                None if isinstance(value, torch.Tensor) else value
                for value in first_flat
            ]
        run_inputs = self._micro_batch_list_inputs(micro_batches, self._pp_input_spec)
        self._validate_micro_batch_inputs(micro_batches)
        if self._joint_graph is None:
            # This whole-step entry owns the Trainer loss contract, so record
            # the reduction/microbatch-count only once validation succeeds and
            # immediately before the lazy compile consumes them; a failed
            # whole-step call must not leave ``mean`` -> ``sum`` state behind
            # for a later single-call compile.
            self._whole_step_call = True
            self._pp_num_microbatches = len(micro_batches)
            self.compile(**micro_batches[0])
        # Validate after the (possibly first) lazy compile too: if PpPass was
        # skipped during that compile the graph has no schedule, and running it
        # with the field-major micro-list would otherwise fail deep inside
        # ``run_traced_graph`` with a misleading pytree-structure error.
        self._validate_compiled_schedule(len(micro_batches))

        # The grouped stub has a different pytree from the traced microbatch.
        # Check every original batch before any stage starts communication.
        guards = getattr(self._joint_graph, "input_guards", None)
        if guards is not None:
            for index, batch in enumerate(micro_batches):
                try:
                    guards.validate(self._pp_input_spec.flatten_up_to(batch))
                except ValueError as exc:
                    raise ValueError(f"Invalid graph PP micro-batch {index}: {exc}") from exc

        loss, grads, loss_dict = self._run_graph(validate_inputs=False, **run_inputs)
        self._accumulate_grads(grads)
        return loss, loss_dict, self._published_microbatch_metrics(loss_dict)

    def _validate_compiled_schedule(self, num_microbatches: int) -> None:
        """Require a whole-step-compatible PP schedule on the compiled graph.

        The whole-step entry is only valid when ``PpPass`` actually installed a
        schedule and compiled it with the ``sum`` reduction for this
        microbatch count. ``PpPass`` can skip (e.g. distributed is not
        initialized or ``world_size == 1``) even though the trainer requested
        pipeline parallelism; checking here turns that into a clear error
        instead of the opaque pytree-structure failure that running a non-PP
        graph on micro-list inputs would raise.

        Args:
            num_microbatches: Microbatches this step supplies.

        Raises:
            ValueError: When the compiled graph has no PP schedule, was
                compiled with ``mean`` reduction, or baked a different
                microbatch count.
        """
        schedule = getattr(
            getattr(self._joint_graph, "graph_module", None),
            "pp_schedule",
            None,
        )
        if schedule is None:
            raise ValueError(
                "GraphCompiler was compiled without a PP schedule even though "
                "graph pipeline parallelism is enabled (the PpPass may have "
                "been skipped); rebuild the trainer with the distributed "
                "process group initialized"
            )
        if getattr(schedule, "grad_reduction", "sum") != "sum":
            raise ValueError(
                "GraphCompiler was compiled through forward_backward() with "
                "mean microbatch reduction; build a fresh compiler and call "
                "forward_backward_micro_batches() first so graph PP compiles "
                "with the whole-step contract"
            )
        compiled_count = getattr(schedule, "num_microbatches", None)
        if compiled_count is not None and compiled_count != num_microbatches:
            raise ValueError(
                "Graph PP stub was compiled for a different microbatch "
                f"count ({compiled_count}) than this step supplies "
                f"({num_microbatches}). Graph PP bakes one microbatch "
                "count into the schedule at the first compile, so a step "
                "whose microbatch count changes needs a fresh compiler: "
                "dynamic per-step microbatch counts are not supported yet. "
                "Keep the global batch / microbatch size fixed and rebuild "
                "the trainer if the count must change."
            )

    @staticmethod
    def _micro_batch_list_inputs(
        micro_batches: Sequence[dict], spec: Any = None
    ) -> dict:
        """Turn the step into one input list per leaf, without copying.

        Built from the traced pytree spec so each micro-batch's value is
        forwarded verbatim (tensors are referenced, not concatenated). The
        result flattens field-major / microbatch-minor, matching
        ``PpPass``'s per-(field, microbatch) stub placeholders.

        ``spec`` is the canonical (first-compile) structure. Flattening each
        micro-batch against it rather than against its own key order keeps the
        positional stub bindings stable even when a later step inserts the
        same keys in a different order.
        """
        if spec is None:
            _, spec = tree_flatten(micro_batches[0])
        flat_per_microbatch = []
        for batch_index, batch in enumerate(micro_batches):
            try:
                flat = spec.flatten_up_to(batch)
            except ValueError as exc:
                raise ValueError(
                    "Micro-batches carry different pytree structures; graph PP "
                    "passes each micro-batch verbatim and cannot reconcile them "
                    f"(micro-batch {batch_index}: {exc})"
                ) from exc
            flat_per_microbatch.append(flat)
        grouped = [
            [flat[i] for flat in flat_per_microbatch]
            for i in range(spec.num_leaves)
        ]
        return GraphCompiler._rebuild_grouped_inputs(spec, grouped)

    @staticmethod
    def _rebuild_grouped_inputs(spec: Any, grouped: Sequence[list]) -> Any:
        """Rebuild grouped leaves without invoking custom pytree unflatten.

        A custom node's registered unflatten may require real tensor leaves --
        for example to read ``shape`` while rebuilding packed-attention
        geometry. Calling it with one list of micro-batch tensors per leaf
        fails before the PP schedule can index them. Rebuild only the built-in
        mapping/sequence containers so sibling order is preserved; represent
        every custom node as a plain list of its rebuilt children. Flattening
        that list yields the same leaf order for the micro-list PP stub, which
        receives flat per-(field, microbatch) inputs and never needs the
        custom node itself.

        Args:
            spec: Canonical pytree spec captured from the first micro-batch.
            grouped: One list of micro-batch values per flattened leaf.

        Returns:
            A structure whose ``tree_flatten`` preserves the original leaf
            order while keeping custom unflatten out of the grouped rebuild.
        """
        offset = 0

        def rebuild(node: Any) -> Any:
            """Rebuild one spec node, advancing the flat leaf offset.

            Args:
                node: Pytree spec node to rebuild.
            """
            nonlocal offset
            if node.is_leaf():
                value = grouped[offset]
                offset += 1
                return value
            children = [rebuild(child) for child in node.children()]
            node_type = node.type
            # Only the builtin containers have a key-list ``context`` that
            # ``dict(zip(...))`` can consume. A registered dict subclass (e.g.
            # ``defaultdict``) may carry a different context layout, so fall
            # through to a plain list of children, which preserves leaf order.
            if node_type is dict:
                return dict(zip(node.context, children))
            if node_type is list:
                return children
            if node_type is tuple:
                return tuple(children)
            if isinstance(node.context, type) and hasattr(node.context, "_fields"):
                return node.context(*children)
            return children

        return rebuild(spec)

    @staticmethod
    def _tensor_meta(value: Any) -> Optional[Tuple[Tuple[int, ...], torch.dtype, torch.device]]:
        """Return ``(shape, dtype, device)`` for a tensor leaf, else ``None``."""
        if not isinstance(value, torch.Tensor):
            return None
        return (tuple(value.shape), value.dtype, value.device)

    def _validate_micro_batch_inputs(self, micro_batches: Sequence[dict]) -> None:
        """Require every micro-batch to match the traced first one's leaves.

        The joint graph is traced once on the first micro-batch and the
        whole-step entry checks the layout before lazy compilation. A later
        micro-batch (or a later step) with a different shape, dtype or device
        would silently run against the baked graph. The reference metadata is
        pinned by the first whole-step compile, not by the current step's first
        micro-batch. Skip the check when the graph is traced with dynamic
        shapes; dtype/device are still checked because dynamic tracing does not
        relax them.
        """
        traced_meta, traced_types, traced_values = self._traced_leaf_signatures(micro_batches[0])
        spec = self._pp_input_spec
        check_shapes = not self.dynamic
        for batch_index, batch in enumerate(micro_batches):
            flat = spec.flatten_up_to(batch) if spec is not None else tree_flatten(batch)[0]
            for leaf_index, (traced, value) in enumerate(zip(traced_meta, flat)):
                self._require_leaf_kind(traced_types, value, batch_index, leaf_index)
                self._require_leaf_value(traced_types, traced_values, value, batch_index, leaf_index)
                self._require_tensor_leaf(traced, value, batch_index, leaf_index, check_shapes)

    def _traced_leaf_signatures(
        self, first_batch: dict
    ) -> Tuple[
        Optional[List[Optional[Tuple[Tuple[int, ...], torch.dtype, torch.device]]]],
        Optional[List[type]],
        Optional[List[Any]],
    ]:
        """Return the pinned ``(tensor-meta, leaf-type, leaf-value)`` signatures."""
        if self._pp_input_leaf_meta is not None:
            return (
                self._pp_input_leaf_meta,
                self._pp_input_leaf_types,
                self._pp_input_leaf_values,
            )
        first_flat, _ = tree_flatten(first_batch)
        return (
            [self._tensor_meta(value) for value in first_flat],
            [value.__class__ for value in first_flat],
            [None if isinstance(value, torch.Tensor) else value for value in first_flat],
        )

    @staticmethod
    def _require_leaf_kind(
        traced_types: Optional[List[type]],
        value: Any,
        batch_index: int,
        leaf_index: int,
    ) -> None:
        """Reject a leaf whose tensor/constant kind changed after the trace."""
        if traced_types is None:
            return
        traced_type = traced_types[leaf_index]
        value_is_tensor = isinstance(value, torch.Tensor)
        traced_is_tensor = issubclass(traced_type, torch.Tensor)
        kind_matches = value_is_tensor == traced_is_tensor and (
            traced_is_tensor or value.__class__ is traced_type
        )
        if kind_matches:
            return
        raise ValueError(
            f"Micro-batch {batch_index} input leaf {leaf_index} has "
            f"type {type(value).__name__} but the traced first "
            f"micro-batch has {traced_type.__name__}; graph PP "
            "requires every micro-batch in every step to share "
            "its input leaf kinds (a constant must not become a "
            "tensor or vice versa)"
        )

    @staticmethod
    def _leaf_values_equal(traced: Any, value: Any) -> bool:
        """Compare non-tensor leaf values without assuming a boolean ``==``."""
        if traced is value:
            return True
        try:
            return bool(traced == value)
        except Exception:  # pylint: disable=broad-except
            return False

    @classmethod
    def _require_leaf_value(
        cls,
        traced_types: Optional[List[type]],
        traced_values: Optional[List[Any]],
        value: Any,
        batch_index: int,
        leaf_index: int,
    ) -> None:
        """Reject a non-tensor leaf whose value changed after the trace.

        The tracer bakes Python constants into the graph, so a same-type change
        such as ``shift_tokens=False`` -> ``True`` would otherwise replay the
        first step's control-flow branch and silently train the wrong path.
        """
        if traced_types is None or traced_values is None:
            return
        if issubclass(traced_types[leaf_index], torch.Tensor):
            return
        traced_value = traced_values[leaf_index]
        if cls._leaf_values_equal(traced_value, value):
            return
        raise ValueError(
            f"Micro-batch {batch_index} input leaf {leaf_index} changed from "
            f"{traced_value!r} to {value!r}; graph PP bakes non-tensor inputs "
            "as Python constants (a value used in control flow selects one "
            "branch at trace time), so it must stay constant across "
            "micro-batches and steps. Rebuild the compiler for a new value."
        )

    @staticmethod
    def _require_tensor_leaf(
        traced: Optional[Tuple[Tuple[int, ...], torch.dtype, torch.device]],
        value: Any,
        batch_index: int,
        leaf_index: int,
        check_shapes: bool,
    ) -> None:
        """Reject a tensor leaf whose shape/dtype/device diverges from the trace."""
        if traced is None or not isinstance(value, torch.Tensor):
            return
        traced_shape, traced_dtype, traced_device = traced
        if value.dtype != traced_dtype or value.device != traced_device:
            raise ValueError(
                f"Micro-batch {batch_index} input leaf {leaf_index} has "
                f"dtype/device {value.dtype}/{value.device} but the traced "
                f"first micro-batch has {traced_dtype}/{traced_device}; "
                "graph PP requires every micro-batch in every step to "
                "share input dtype and device"
            )
        if check_shapes and tuple(value.shape) != traced_shape:
            raise ValueError(
                f"Micro-batch {batch_index} input leaf {leaf_index} has "
                f"shape {tuple(value.shape)} but the traced first "
                f"micro-batch has {traced_shape}; static graph PP "
                "requires every micro-batch in every step to share "
                "shapes (graph PP does not support dynamic tracing)"
            )

    def _published_microbatch_metrics(
        self, loss_dict: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Split the schedule's published per-microbatch rows into mappings.

        Column 0 of every row is the microbatch loss (already folded into the
        returned step loss); the remaining columns are the traced
        ``loss_dict`` values, keyed exactly like the eager pipeline runtime's
        per-microbatch metrics.
        """
        schedule = getattr(self._joint_graph.graph_module, "pp_schedule", None)
        rows = getattr(schedule, "last_microbatch_rows", None)
        if rows is None:
            return []
        keys = list(loss_dict)
        return [
            {name: rows[index, column + 1] for column, name in enumerate(keys)}
            for index in range(rows.shape[0])
        ]

    def _prepare_pytree(self) -> None:
        """Run registration once before flattening inputs, even if validation later fails."""
        if self._pytree_pre_hook is not None:
            self._pytree_pre_hook()
            self._pytree_pre_hook = None

    def set_pytree_pre_hook(self, hook: Callable[[], None]) -> "GraphCompiler":
        """Register a no-arg hook run once before input preparation for tracing.

        Args:
            hook: Callback that prepares model state before tracing.
        """
        self._pytree_pre_hook = hook
        return self

    def close(self) -> None:
        """Release captured graphs before distributed process-group teardown."""
        if self._replica_gradients is not None:
            self._replica_gradients.reset()
        if self._gradient_schedule is not None:
            self._gradient_schedule.close()
        if self._joint_graph is not None:
            teardown_aclgraph(self._joint_graph.graph_module)

    def to(self, device: torch.device) -> "GraphCompiler":
        """Move the model to ``device`` and remember it for graph execution.

        Args:
            device: Target device for the model and graph inputs.
        """
        self.device = torch.device(device)
        self.model = self.model.to(self.device)
        return self

    def source_layout_for_parameter(self, name: str) -> Optional[tuple]:
        """Resolve pre-FSDP placement, including tied and replicated parameters.

        Args:
            name: Parameter FQN in the live model.

        Returns:
            The source ``(placements, mesh)`` pair, or None for a plain local model.
        """
        if self.source_shard_info is not None:
            if name in self.source_shard_info:
                return self.source_shard_info[name]
            parameters = dict(self.model.named_parameters(remove_duplicate=False))
            for alias, layout in self.source_shard_info.items():
                if parameters.get(alias) is parameters.get(name):
                    return layout
        context = self._mesh_context
        if context is None:
            return None
        if name in self._expert_param_names:
            return ((Shard(0),), context.fsdp_moe_mesh["ep"])
        mesh = context.fsdp_non_moe_mesh
        if mesh is not None and "tp" in mesh.mesh_dim_names:
            return ((Replicate(),), mesh["tp"])
        return None

    def source_global_layout(self, name: str, ndim: int) -> Optional[Layout]:
        """Build the pre-FSDP source layout for one parameter, if sharded.

        Args:
            name: Parameter FQN in the live model.
            ndim: Number of tensor dims the source placements map onto.

        Returns:
            The source layout, or None when the parameter has no source shard.
        """
        source = self.source_layout_for_parameter(name)
        if source is None or source[1] is None:
            return None
        layout = Layout.from_device_mesh(source[1])
        layout.set_placements(tuple(source[0] or ()))
        layout.placement_to_tensor_map(ndim)
        return layout

    def _build_parameter_layouts(self, parameters: dict) -> Optional[dict]:
        """Describe actual local storage using common FSDP layout construction."""
        context = self._mesh_context
        sharded = getattr(self._joint_graph.graph_module, "fsdp_sharded_param_names", frozenset())
        if context is None and self._fsdp_mesh is None and not self._parameter_meshes and not sharded:
            return None
        if self._fsdp_mesh is None and context is not None:
            # Plain graph mode still needs metadata, without creating collectives.
            self._init_mesh_from_context(context, self.pass_config.dp_mode, register_groups=False)
        layouts = {}
        external = get_model_external_state(self.model)
        ignored = set(external.parameters.values()) if external is not None else set()
        for name, parameter in parameters.items():
            if parameter in ignored:
                continue
            # Frozen parameters still need a layout: they carry no gradient, but
            # checkpoint export/DCP still gather and chop their weights, so they
            # cannot be skipped here (grad clipping filters them separately).
            mesh = self._parameter_fsdp_mesh(name)
            layouts[parameter] = self._build_parameter_layout(
                parameter, mesh, self.source_layout_for_parameter(name), sharded=name in sharded,
                unsharded_shape=self._parameter_shapes.get(name, tuple(parameter.shape)),
            )
        return layouts

    def _parameter_fsdp_mesh(self, name: str) -> DeviceMesh:
        """Return the mesh used to shard the named live parameter."""
        mesh = self._parameter_meshes.get(name)
        if mesh is None:
            mesh = self._expert_fsdp_mesh if name in self._expert_param_names else self._fsdp_mesh
        if mesh is None:
            raise ValueError(f"Graph parameter {name!r} requires an initialized FSDP mesh or parameter binding")
        return mesh

    @staticmethod
    def _is_singleton_shard_mesh(mesh: Optional[DeviceMesh]) -> bool:
        """Return whether the last mesh axis is a size-one FSDP or EDP shard axis."""
        return (
            mesh is not None
            and bool(mesh.mesh_dim_names)
            and mesh.mesh_dim_names[-1] in ("fsdp_shard", "edp_shard", "dp_shard")
            and mesh.size(-1) == 1
        )

    @staticmethod
    def _fsdp_shard_axis(mesh: DeviceMesh) -> int:
        """Resolve the axis used for physical FSDP or EDP row sharding."""
        for index, name in enumerate(mesh.mesh_dim_names or ()):
            if name in ("fsdp_shard", "edp_shard", "fsdp", "dp", "dp_shard"):
                return index
        raise ValueError(f"A physically sharded parameter requires a shard mesh axis; got {mesh.mesh_dim_names}")

    @staticmethod
    def _build_parameter_layout(
        parameter: torch.nn.Parameter, fsdp_mesh: DeviceMesh, source: Optional[tuple], *,
        sharded: bool, unsharded_shape: Tuple[int, ...],
    ) -> Layout:
        """Describe actual local storage without changing parameters or source metadata.

        Args:
            parameter: Live parameter after physical FSDP slicing.
            fsdp_mesh: Selected data-parallel child mesh.
            source: Source TP/EP placements and mesh before FSDP.
            sharded: Whether the pass physically sliced this parameter.
            unsharded_shape: Local shape before FSDP padding and slicing.
        """
        mesh = fsdp_mesh
        placements = [Replicate() for _ in range(mesh.ndim)]
        shape = tuple(unsharded_shape)
        axis = None
        if sharded:
            axis = GraphCompiler._fsdp_shard_axis(mesh)
            if parameter.ndim == 0:
                raise ValueError("A physically sharded parameter requires a non-scalar shape")
            shape = (parameter.shape[0] * mesh.size(axis), *shape[1:])
        if source is not None and source[1] is not None:
            source_placements, source_mesh = source
            source_layout = Layout.from_device_mesh(source_mesh)
            source_layout.set_placements(tuple(source_placements))
            source_layout.placement_to_tensor_map(len(shape))
            shape = source_layout.get_global_shape(shape)
            mesh = DeviceMesh.concatenate([fsdp_mesh, source_mesh])
            placements.extend(source_placements)
        if axis is not None:
            split_factor = math.prod(mesh.mesh_shape[index] for index, value in enumerate(placements)
                                     if index != axis and value.is_shard(0))
            placements[axis] = StridedShard(0, split_factor) if split_factor > 1 else Shard(0)
        layout = Layout.from_device_mesh(mesh)
        layout.set_placements(tuple(placements))
        layout.placement_to_tensor_map(len(shape))
        layout.set_tensor_meta(tuple(shape), make_contiguous_strides_for(shape), parameter.dtype)
        return layout

    def _bind_parameter_meshes(self) -> None:
        """Reuse eager unit discovery and managed identities without eager hooks."""
        self._parameter_meshes = {}
        self._parameter_groups = {}
        self._parameter_order = {}
        if (
            not self.pass_config.fsdp_enabled
            or not isinstance(self._fsdp_config, FSDP2Config)
            or self._mesh_context is None
        ):
            return
        manager = FSDP2Manager(self._fsdp_config, self._mesh_context)
        external = get_model_external_state(self.model)
        options = {"ignored_params": set(external.parameters.values())} if external is not None else {}
        units = manager.parameter_mesh_units(self.model, self.source_shard_info, **options)
        bindings = {
            param: (mesh, unit, position)
            for unit, (mesh, params) in enumerate(units)
            for position, param in enumerate(params)
        }
        registered = {}
        for name, parameter in self.model.named_parameters(remove_duplicate=False):
            if parameter not in bindings:
                continue
            mesh, unit, position = bindings[parameter]
            self._parameter_order[name] = (unit, position)
            self._parameter_meshes[name] = mesh
            shard = mesh[mesh.mesh_dim_names[-1]]
            ranks = tuple(shard.rank_list)
            if ranks not in registered:
                group = f"fsdp_unit_{len(registered)}"
                self._register_mesh_group(group, shard)
                registered[ranks] = self._registered_group_name(group)
            self._parameter_groups[name] = (registered[ranks], shard.size())

    def _mesh_device_type(self) -> str:
        """Return the backend of the self-built mesh, honoring ``device``."""
        return torch.device(self.device).type

    def _needs_mesh_init(self) -> bool:
        """Whether ``compile`` must register process groups before tracing.

        FSDP always needs its DP group. A PP hybrid reuses the eager
        ``MeshContext.pp_mesh`` even when FSDP is off (pure PP + TP/CP). A
        non-PP shard-less replicate mesh is promoted to effective DDP (see
        ``_promote_replica_only_dp``), so it must register ``dp_replicate``
        too instead of silently leaving replicas unsynchronized. A non-PP
        sharding mesh with FSDP off also initialises, so the conflict check in
        ``_init_device_mesh`` rejects it rather than silently skipping.

        A PP-enabled run always initialises when a mesh context is supplied, so
        ``_init_pp_from_context`` can validate the topology (``pp_size>1`` and
        ``pp_degree`` agreement) and ``_reject_shard_without_fsdp`` can run. A
        ``pp_size==1`` context is then rejected there instead of silently
        skipping init and letting ``PpPass`` treat the world (DP) ranks as PP
        stages on its fallback group.
        """
        context = self._mesh_context
        if context is None:
            return self.pass_config.fsdp_enabled
        if self.pass_config.fsdp_enabled:
            return True
        if self.pass_config.pp_enabled:
            return True
        shard = getattr(context, "dp_shard_size", None)
        replicate = getattr(context, "dp_replicate_size", None)
        # A sharding mesh reaches the conflict check in ``_init_device_mesh``;
        # a shard-less replicate mesh gets promoted to effective DDP.
        return isinstance(shard, int) and shard >= 1 and (
            shard > 1 or (isinstance(replicate, int) and replicate > 1)
        )

    def _reject_shard_without_fsdp(self, mesh_context: Any) -> None:
        """Reject a sharding mesh while the FSDP passes are disabled.

        Respecting an explicit ``fsdp_enabled=False`` on a mesh whose DP axis
        shards (``dp_shard_size>1``) would leave each shard rank with full,
        unsynchronized parameters, so surface the conflict instead of producing
        a silently divergent graph. Shared by the PP and non-PP context paths.
        """
        if self.pass_config.fsdp_enabled:
            return
        shard = getattr(mesh_context, "dp_shard_size", None)
        if isinstance(shard, int) and shard > 1:
            raise ValueError(
                "Graph mode with a MeshContext whose dp_shard_size="
                f"{shard} > 1 needs sharded DP, but "
                "pass_config.fsdp_enabled=False. Set fsdp_enabled=True (or "
                "use dp_shard_size=1 for pure DDP) so FSDPPass shards and "
                "reduces the parameters"
            )

    @staticmethod
    def _is_replica_only_dp(mesh_context: Any) -> bool:
        """Return whether the dense mesh needs DDP without parameter sharding."""
        shard = getattr(mesh_context, "dp_shard_size", None)
        replicate = getattr(mesh_context, "dp_replicate_size", None)
        return (
            isinstance(shard, int)
            and shard == 1
            and isinstance(replicate, int)
            and replicate > 1
        )

    def _promote_replica_only_dp(self, mesh_context: Any, dp_mode: str) -> str:
        """Promote a shard-less replicate mesh to effective DDP.

        A ``MeshContext`` with a data-parallel replicate axis but sharding off
        (``dp_shard_size==1``) is plain DDP: parameters stay whole and their
        gradients must be all-reduced over the replicate axis. The trainer
        derives FSDP intent only from the shard size, so without this promotion
        ``FSDPPass`` never runs and replicas silently diverge. Mirrors eager
        ``fully_shard``.

        Args:
            mesh_context: Eager-automodel ``MeshContext`` with a replicate axis.
            dp_mode: Currently requested normalized DP mode.

        Returns:
            ``"ddp"`` when promoted, else ``dp_mode`` unchanged.
        """
        if self.pass_config.fsdp_enabled:
            return dp_mode
        if self._is_replica_only_dp(mesh_context):
            _LOG.info(
                "MeshContext: dp_shard_size==1 with dp_replicate_size=%d; "
                "promoting to DDP gradient reduction",
                mesh_context.dp_replicate_size,
            )
            self.pass_config.fsdp_enabled = True
            self.pass_config.dp_mode = "ddp"
            return "ddp"
        return dp_mode

    def _init_device_mesh(self, mesh_context: Optional[Any] = None):
        """Initialize the DP process group(s) for the configured ``dp_mode``.

        Four modes (see ``PassConfig.dp_mode``), matching simplefsdp's
        ``data_parallel`` and the eager ``fully_shard`` conventions:

        * ``"fsdp"`` (default): a 1-D ``("fsdp_shard",)`` mesh; the group is
          registered under the graph-mode name ``"fsdp"``.
        * ``"ddp"``: a 1-D ``("fsdp_replicate",)`` mesh; registered under
          ``"dp_replicate"`` (no parameter sharding, grads all-reduced).
        * ``"hsdp"``: a 2-D ``("fsdp_replicate", "fsdp_shard")`` mesh
          (replicate, shard); both groups registered.
        * PP hybrid (``pp_enabled``): reused from an eager ``MeshContext``
          (``pp_mesh`` + per-stage DP/expert tiles) when one is supplied, or a
          self-built 2-D ``(pp, DP)`` mesh otherwise — see
          ``_init_pp_from_context`` / ``_init_pp_dp_mesh``; the intra-stage DP
          group and the cross-stage ``"pp"`` group are both registered.

        An external automodel ``MeshContext`` is reused when provided — its
        ``fsdp_replicate`` / ``fsdp_shard`` sub-meshes are registered under the
        graph-mode names, mirroring the eager ``FSDP2Manager``. The fallback
        builds the mesh with the repo ``init_device_mesh`` (the same builder the
        eager stack uses) and only supports pure DP (``tp_size == 1``) plus the
        PP hybrid; TP topologies must supply a ``MeshContext``.
        """
        dp_mode = normalize_dp_mode(self.pass_config.dp_mode)
        if self.pass_config.pp_enabled:
            if mesh_context is not None:
                self._init_pp_from_context(dp_mode, mesh_context)
            else:
                self._init_pp_dp_mesh(dp_mode, None)
            return

        if mesh_context is not None:
            self._reject_shard_without_fsdp(mesh_context)
            dp_mode = self._promote_replica_only_dp(mesh_context, dp_mode)
            self._init_mesh_from_context(mesh_context, dp_mode)
            self._init_expert_dp(mesh_context)
            return

        device_type = self._mesh_device_type()
        world_size = dist.get_world_size()
        rank_list = tuple(range(world_size))

        if dp_mode == "ddp":
            mesh = init_device_mesh(
                device_type,
                (world_size,),
                mesh_dim_names=("fsdp_replicate",),
                rank_list=rank_list,
                init_backend=True,
            )
            self._fsdp_mesh = mesh
            self._register_mesh_group("dp_replicate", mesh["fsdp_replicate"])
            self.pass_config.dp_replicate_degree = mesh["fsdp_replicate"].size()
            return

        if dp_mode == "hsdp":
            shard, replicate = self._resolve_hsdp_degrees(world_size)
            mesh = init_device_mesh(
                device_type,
                (replicate, shard),
                mesh_dim_names=("fsdp_replicate", "fsdp_shard"),
                rank_list=rank_list,
                init_backend=True,
            )
            self._fsdp_mesh = mesh
            self._register_mesh_group("dp_replicate", mesh["fsdp_replicate"])
            self._register_mesh_group("fsdp", mesh["fsdp_shard"])
            self.pass_config.dp_replicate_degree = mesh["fsdp_replicate"].size()
            self.pass_config.fsdp_degree = mesh["fsdp_shard"].size()
            return

        # dp_mode == "fsdp" (default): 1-D shard mesh over the whole world.
        mesh = init_device_mesh(
            device_type,
            (world_size,),
            mesh_dim_names=("fsdp_shard",),
            rank_list=rank_list,
            init_backend=True,
        )
        self._fsdp_mesh = mesh
        self._register_mesh_group("fsdp", mesh["fsdp_shard"])
        # Back-fill, mirroring the external-mesh branch: FSDPPass resolves the
        # group size from ``fsdp_degree`` (falling back to world_size when
        # ``None``), so setting it here keeps the two paths consistent.
        self.pass_config.fsdp_degree = world_size

    def _validate_ep_topology(self) -> None:
        """Require data-parallel handling for expert weights within each stage."""
        context = self._mesh_context
        if context is None or getattr(context, "ep_size", 1) <= 1:
            return
        # Mesh initialization promotes replica-only dense DP to DDP after topology validation.
        if not self.pass_config.fsdp_enabled and not (
            self._is_replica_only_dp(context) and dist.is_initialized() and dist.get_world_size() > 1
        ):
            raise ValueError(
                "Graph EP requires fsdp_enabled=True so expert parameters can "
                "be sharded over the EDP mesh"
            )
        if getattr(context, "pp_size", 1) > 1 and not self.pass_config.pp_enabled:
            raise ValueError("Graph EP with pp_size > 1 requires pp_enabled=True")

    def _validate_tp_topology(self) -> None:
        """Require a source sharding plan before tracing a TP-sharded model."""
        tp_size = getattr(self._mesh_context, "tp_size", None)
        if isinstance(tp_size, int) and tp_size > 1 and not self.source_shard_info:
            raise ValueError(
                "Graph TP requires source_shard_info from the sharding plan"
            )

    def _init_expert_dp(self, context: Any) -> None:
        """Bind expert parameters to their EDP shard and replicate groups."""
        if getattr(context, "ep_size", 1) <= 1:
            return
        mesh = context.fsdp_moe_mesh
        if mesh is None or "edp_shard" not in mesh.mesh_dim_names:
            raise ValueError("Graph EP requires the expert data-parallel shard mesh")
        self._expert_param_names = self._discover_expert_param_names()
        if not self._expert_param_names:
            raise ValueError("Graph EP requires bound local expert parameters")
        names = tuple(mesh.mesh_dim_names)
        shard_mesh = mesh["edp_shard"]
        self._expert_shard_degree = shard_mesh.size()
        self._register_mesh_group("fsdp_expert", shard_mesh)
        if "edp_replicate" in names:
            replicate_mesh = mesh["edp_replicate"]
            self._expert_replicate_degree = replicate_mesh.size()
            self._register_mesh_group("fsdp_expert_replicate", replicate_mesh)
            self._expert_replicate_group_name = self._registered_group_name(
                "fsdp_expert_replicate"
            )
            expert_dims = tuple(
                name for name in names if name in ("edp_replicate", "edp_shard")
            )
            self._expert_fsdp_mesh = mesh[expert_dims]
        else:
            self._expert_replicate_group_name = None
            self._expert_replicate_degree = 1
            self._expert_fsdp_mesh = shard_mesh

    def _init_pp_from_context(self, dp_mode: str, mesh_context: Any) -> None:
        """Wire PP up to the eager ``MeshContext`` mesh instead of a private one.

        The eager ``MeshContext.build_meshs`` already builds the root
        ``(pp, dp, cp, tp)`` mesh and exposes ``pp_mesh`` — the 1-D cross-stage
        group at this DP/CP/TP coordinate — alongside the per-stage
        ``fsdp_non_moe_mesh`` / ``fsdp_moe_mesh`` tiles. Reusing those keeps the
        graph PP hybrid on exactly the same device mesh as eager:

        * the cross-stage ``"pp"`` group is ``mesh_context.pp_mesh`` (so PP
          pipelines each DP replica with the same replica of its neighbours);
        * FSDP/HSDP shards only inside the per-stage tile (never across stage
          boundaries), TP/CP keep their original mesh and expert parameters
          use the stage-local EDP groups from ``fsdp_moe_mesh``.

        Args:
            dp_mode: Normalized DP mode (``"fsdp"``, ``"hsdp"`` or ``"ddp"``).
            mesh_context: Eager-automodel ``MeshContext`` carrying ``pp_mesh``.
        """
        pp_size = int(getattr(mesh_context, "pp_size", 1) or 1)
        if pp_size < 2:
            raise ValueError(
                "pass_config.pp_enabled=True requires a MeshContext with "
                f"pp_size>1, but the supplied context has pp_size={pp_size}. "
                "Set pp_enabled=False or rebuild the topology with "
                "accelerator.pp_size>1; a pp_size==1 mesh cannot host PP "
                "stages and would otherwise split the DP ranks as pipeline "
                "stages"
            )
        pp_mesh = getattr(mesh_context, "pp_mesh", None)
        if pp_mesh is None:
            raise ValueError(
                "PP composed with a MeshContext requires mesh_context.pp_mesh; "
                "build the topology with MeshContext.build_meshs() so the "
                "cross-stage 'pp' group is available"
            )
        # Validate the configured degree against the mesh before mutating any
        # pass-config state, so a mismatch cannot leave a promoted/partially
        # initialised config behind for a retry to trip over.
        pp_degree = pp_mesh.size()
        configured = self.pass_config.pp_degree
        if configured is not None and configured != pp_degree:
            raise ValueError(
                f"pass_config.pp_degree={configured} does not match the eager "
                f"MeshContext pp_mesh size ({pp_degree})"
            )
        self._reject_shard_without_fsdp(mesh_context)
        # A shard-less replicate mesh is plain DDP (see the helper): promote it
        # so FSDPPass all-reduces the full gradient over the replicate axis
        # instead of leaving replicas unsynchronized.
        dp_mode = self._promote_replica_only_dp(mesh_context, dp_mode)
        self._register_mesh_group("pp", pp_mesh)
        self._pp_group_name = self._registered_group_name("pp")
        self._pp_from_context = True
        self.pass_config.pp_degree = pp_degree
        # Register the intra-stage DP/EDP groups from the same mesh. FSDP-off
        # pure PP + TP/CP only needs the pp group above; the source-layout
        # handling already reads TP/CP straight from the MeshContext.
        if self.pass_config.fsdp_enabled:
            self._init_mesh_from_context(mesh_context, dp_mode)
            self._init_expert_dp(mesh_context)
        _LOG.info(
            "PP+MeshContext mesh: pp_group=%s pp_degree=%s dp_mode=%s",
            "pp",
            self.pass_config.pp_degree,
            dp_mode,
        )

    def _init_pp_dp_mesh(
        self, dp_mode: str, mesh_context: Optional[Any] = None
    ) -> None:
        """Build the fallback 2-D ``(pp, DP)`` mesh for PP+FSDP/DDP.

        Used only when no eager ``MeshContext`` is supplied; a context-backed
        run goes through ``_init_pp_from_context`` instead. Builds the mesh over
        the identity rank list (``rank = pp_idx * dp_size + dp_idx``, PP-outer)
        and registers the intra-stage DP group plus the cross-stage ``"pp"``
        group that ``PpPass`` pipelines over.

        Args:
            dp_mode: Normalized DP mode (``"fsdp"`` or ``"ddp"``).
            mesh_context: Must be ``None``; a context is handled by
                ``_init_pp_from_context``.

        Raises:
            ValueError: On a ``mesh_context``, ``"hsdp"``, missing degrees, or
                degrees that do not tile the world.
        """
        if mesh_context is not None:
            raise ValueError(
                "PP composed with an external automodel MeshContext is handled "
                "by _init_pp_from_context; the 2-D fallback builder only runs "
                "without a mesh_context"
            )
        if dp_mode == "hsdp":
            raise ValueError(
                "PP + HSDP requires a 3-D (pp, dp_replicate, fsdp_shard) "
                "mesh, which is not supported yet; run PP with dp_mode='fsdp' "
                "or 'ddp'"
            )
        pp_degree, dp_degree, dp_mesh_name = self._resolve_pp_dp_degrees(dp_mode)
        world_size = dist.get_world_size()
        mesh = init_device_mesh(
            self._mesh_device_type(),
            (pp_degree, dp_degree),
            mesh_dim_names=("pp", dp_mesh_name),
            rank_list=tuple(range(world_size)),
            init_backend=True,
        )
        self._register_pp_dp_groups(mesh, dp_mode, dp_mesh_name, pp_degree, dp_degree)
        _LOG.info(
            "PP+DP mesh: pp_degree=%s dp_mode=%s dp_degree=%s world_size=%s",
            pp_degree,
            dp_mode,
            dp_degree,
            world_size,
        )

    def _resolve_pp_dp_degrees(self, dp_mode: str) -> Tuple[int, int, str]:
        """Resolve and validate the ``(pp, DP)`` degrees and DP dim name."""
        world_size = dist.get_world_size()
        pp_degree = self.pass_config.pp_degree
        if dp_mode == "ddp":
            dp_degree = self.pass_config.dp_replicate_degree
            dp_mesh_name = "dp_replicate"
        else:
            dp_degree = self.pass_config.fsdp_degree
            dp_mesh_name = "fsdp_shard"
        if pp_degree is None and dp_degree is None:
            raise ValueError(
                "PP + DP hybrid requires pp_degree together with (or instead "
                "of) fsdp_degree / dp_replicate_degree so the 2-D mesh can be "
                "sized; got both None"
            )
        if pp_degree is None:
            if world_size % dp_degree != 0:
                raise ValueError(
                    f"world_size ({world_size}) not divisible by the DP degree "
                    f"({dp_degree}); cannot derive pp_degree"
                )
            pp_degree = world_size // dp_degree
        if dp_degree is None:
            if world_size % pp_degree != 0:
                raise ValueError(
                    f"world_size ({world_size}) not divisible by pp_degree "
                    f"({pp_degree}); cannot derive the DP degree"
                )
            dp_degree = world_size // pp_degree
        if pp_degree * dp_degree != world_size:
            raise ValueError(
                f"PP+DP degrees must tile the world: pp_degree ({pp_degree}) "
                f"x dp_degree ({dp_degree}) != world_size ({world_size})"
            )
        return pp_degree, dp_degree, dp_mesh_name

    def _register_pp_dp_groups(
        self, mesh: Any, dp_mode: str, dp_mesh_name: str, pp_degree: int, dp_degree: int
    ) -> None:
        """Register both hybrid groups and back-fill the pass-config degrees."""
        self._fsdp_mesh = mesh[dp_mesh_name]
        self._register_mesh_group("pp", mesh["pp"])
        self._register_mesh_group(
            "fsdp" if dp_mesh_name == "fsdp_shard" else "dp_replicate",
            mesh[dp_mesh_name],
        )
        self._pp_group_name = self._registered_group_name("pp")
        self.pass_config.pp_degree = pp_degree
        if dp_mode == "ddp":
            self.pass_config.dp_replicate_degree = dp_degree
        else:
            self.pass_config.fsdp_degree = dp_degree

    def _init_mesh_from_context(self, mesh_context: Any, dp_mode: str, *, register_groups: bool = True) -> None:
        """Resolve and register the DP group(s) from an automodel ``MeshContext``.

        Reuses automodel's already-built mesh (boundary forwards hold the TP
        group object directly) and registers the ``fsdp_replicate`` /
        ``fsdp_shard`` sub-meshes under the graph-mode names ``"dp_replicate"``
        / ``"fsdp"``. The effective mode is first reconciled with the mesh
        topology (see ``_reconcile_mode_with_context``), mirroring the eager
        ``FSDP2Manager`` selection for prebuilt and compatibility meshes.

        Args:
            mesh_context: Existing data/model parallel topology.
            dp_mode: Requested data-parallel mode.
            register_groups: False for metadata-only access in plain graph mode.
        """
        fsdp_mesh = (
            getattr(mesh_context, "fsdp_non_moe_mesh", None) or mesh_context.device_mesh
        )
        names = tuple(getattr(fsdp_mesh, "mesh_dim_names", ()) or ())
        dp_mode = self._reconcile_mode_with_context(mesh_context, dp_mode)
        self.pass_config.dp_mode = dp_mode

        if dp_mode == "ddp":
            dim = self._first_dim(names, ("fsdp_replicate", "dp_replicate", "dp"))
            if dim is None:
                raise ValueError(
                    "dp_mode='ddp' needs a replicate axis among "
                    "('fsdp_replicate', 'dp_replicate', 'dp') in the mesh "
                    f"dims {names}"
                )
            sub = fsdp_mesh[dim]
            self._fsdp_mesh = sub
            if register_groups:
                self._register_mesh_group("dp_replicate", sub)
            self.pass_config.dp_replicate_degree = sub.size()
            return

        if dp_mode == "hsdp":
            rep_dim = self._first_dim(names, ("fsdp_replicate", "dp_replicate"))
            shard_dim = self._first_dim(names, ("fsdp_shard", "fsdp", "dp_shard", "dp"))
            if rep_dim is None or shard_dim is None:
                raise ValueError(
                    "dp_mode='hsdp' needs both a replicate axis "
                    "('fsdp_replicate'/'dp_replicate') and a shard axis "
                    f"('fsdp_shard'/'fsdp'/'dp') in the mesh dims {names}"
                )
            rep_sub = fsdp_mesh[rep_dim]
            shard_sub = fsdp_mesh[shard_dim]
            if shard_dim == "dp_shard" and "cp" in names:
                shard_sub = fsdp_mesh[(shard_dim, "cp")].flatten("fsdp_shard")
                self._fsdp_mesh = DeviceMesh.concatenate([rep_sub, shard_sub])
            else:
                self._fsdp_mesh = fsdp_mesh[(rep_dim, shard_dim)]
            if register_groups:
                self._register_mesh_group("dp_replicate", rep_sub)
                self._register_mesh_group("fsdp", shard_sub)
            self.pass_config.dp_replicate_degree = rep_sub.size()
            self.pass_config.fsdp_degree = shard_sub.size()
            return

        # dp_mode == "fsdp": automodel's fsdp_non_moe_mesh is
        # ("fsdp_replicate","fsdp_shard","tp"); device_mesh (cp=1) is
        # ("dp","cp","tp") and "dp" is the FSDP axis.
        dim = self._first_dim(names, ("fsdp_shard", "dp_shard", "dp"))
        sub = fsdp_mesh[dim]
        if dim == "dp_shard" and "cp" in names:
            sub = fsdp_mesh[(dim, "cp")].flatten("fsdp_shard")
        self._fsdp_mesh = sub
        if register_groups:
            self._register_mesh_group("fsdp", sub)
        self.pass_config.fsdp_degree = sub.size()

    def _reconcile_mode_with_context(self, mesh_context: Any, dp_mode: str) -> str:
        """Align ``dp_mode`` with the ``MeshContext`` topology (eager parity).

        Eager uses the declared replica size for prebuilt dense meshes and
        the actual replica axis for compatibility world meshes.

        Raises:
            ValueError: When ``dp_mode='ddp'`` but the mesh shards
                (``dp_shard_size > 1``).
        """
        rep = getattr(mesh_context, "dp_replicate_size", None)
        shard = getattr(mesh_context, "dp_shard_size", None)
        if getattr(mesh_context, "fsdp_non_moe_mesh", None) is None:
            world_mesh = mesh_context.device_mesh
            if "dp_replicate" in (getattr(world_mesh, "mesh_dim_names", None) or ()):
                rep = world_mesh["dp_replicate"].size()
        if not isinstance(rep, int):
            # Not a real MeshContext (e.g. a test stub): leave the mode as-is.
            return dp_mode
        if dp_mode == "fsdp" and rep > 1:
            _LOG.warning(
                "dp_mode='fsdp' but the mesh has %d replicas; "
                "using 'hsdp' to match the mesh",
                rep,
            )
            return "hsdp"
        if dp_mode == "hsdp" and rep <= 1:
            _LOG.warning(
                "dp_mode='hsdp' but the mesh has %d replicas; "
                "using 'fsdp'",
                rep,
            )
            return "fsdp"
        if dp_mode == "ddp" and isinstance(shard, int) and shard > 1:
            raise ValueError(
                "dp_mode='ddp' requires a non-sharding mesh "
                f"(dp_shard_size=1), got dp_shard_size={shard}; use 'hsdp'"
            )
        return dp_mode

    @staticmethod
    def _first_dim(names: tuple, candidates: tuple) -> Optional[str]:
        """Return the first candidate axis present in ``names`` (or None)."""
        for cand in candidates:
            if cand in names:
                return cand
        return None

    def _register_mesh_group(self, name: str, sub_mesh: Any) -> str:
        """Register ``sub_mesh``'s process group under a process-unique name."""
        group = sub_mesh.get_group()
        candidate = name
        suffix = 0
        while True:
            try:
                existing = _resolve_process_group(candidate)
            except (RuntimeError, ValueError):
                _register_process_group(candidate, group)
                break
            if existing is group:
                break
            suffix += 1
            candidate = f"{name}_{suffix}"
        self._mesh_group_names[name] = candidate
        return candidate

    def _registered_group_name(self, logical_name: str) -> str:
        """Return the process-unique name registered for ``logical_name``."""
        return self._mesh_group_names.get(logical_name, logical_name)

    def _resolve_hsdp_degrees(self, world_size: int) -> Tuple[int, int]:
        """Resolve ``(shard, replicate)`` for a fallback 2-D HSDP mesh.

        Either degree may be left ``None`` and is derived from ``world_size``
        and the other; both must be consistent with ``world_size``.

        Raises:
            ValueError: When both are ``None``, a degree does not divide
                ``world_size``, or the product does not equal ``world_size``.
        """
        shard = self.pass_config.fsdp_degree
        replicate = self.pass_config.dp_replicate_degree
        if shard is None and replicate is None:
            raise ValueError(
                "dp_mode='hsdp' requires fsdp_degree and/or "
                "dp_replicate_degree to build the 2-D (dp_replicate, fsdp) mesh"
            )
        if shard is None:
            if world_size % replicate != 0:
                raise ValueError(
                    f"world_size ({world_size}) not divisible by "
                    f"dp_replicate_degree ({replicate})"
                )
            shard = world_size // replicate
        if replicate is None:
            if world_size % shard != 0:
                raise ValueError(
                    f"world_size ({world_size}) not divisible by fsdp_degree ({shard})"
                )
            replicate = world_size // shard
        if shard * replicate != world_size:
            raise ValueError(
                f"hsdp degrees fsdp_degree={shard} x "
                f"dp_replicate_degree={replicate} != world_size={world_size}"
            )
        return shard, replicate

    def _dp_replicate_plan_degree(self) -> Optional[int]:
        """Resolve the replicate degree for the dense FSDP plan."""
        degree = self.pass_config.dp_replicate_degree
        if degree is None and self._mesh_context is not None:
            size = getattr(self._mesh_context, "dp_replicate_size", None)
            if isinstance(size, int) and size > 1:
                degree = size
        return degree

    def _ddp_fsdp_specs(self) -> dict[str, FsdpParamSpec]:
        """Build dense DDP specs while preserving the expert bindings.

        Experts keep their EDP shard/replicate axes (dense DDP only replicates
        the full gradient); the expert override reads their bound shard group
        and reuses it.
        """
        replicate_degree = self._dp_replicate_plan_degree()
        specs = {
            name: FsdpParamSpec(group, degree)
            for name, (group, degree) in self._parameter_groups.items()
            if name in self._expert_param_names
        }
        if replicate_degree is not None:
            specs.update({
                name: FsdpParamSpec(
                    self._registered_group_name("dp_replicate"),
                    replicate_degree,
                    mode="replicate",
                )
                for name in self._parameter_groups
                if name not in self._expert_param_names
            })
        return specs

    def _replica_degree_for_param(
        self, name: str, fallback_degree: Optional[int]
    ) -> int:
        """Resolve one parameter's replica-axis degree from its mesh binding."""
        mesh = self._parameter_meshes.get(name)
        if mesh is None:
            return fallback_degree or 1
        replicas = self._first_dim(
            mesh.mesh_dim_names, ("fsdp_replicate", "dp_replicate")
        )
        return mesh.size(mesh.mesh_dim_names.index(replicas)) if replicas else 1

    def _sharded_fsdp_specs(self) -> dict[str, FsdpParamSpec]:
        """Build FSDP/HSDP specs, re-attaching each unit's replica axis.

        FSDP/HSDP read the per-parameter mesh's replica axis so a unit that
        omits it stays shard-only; fall back to the dense replicate degree when
        a binding is unavailable (e.g. the self-built fallback mesh).
        """
        fallback_degree = self._dp_replicate_plan_degree()
        specs: dict[str, FsdpParamSpec] = {}
        for name, (group, degree) in self._parameter_groups.items():
            replicate_degree = self._replica_degree_for_param(name, fallback_degree)
            if replicate_degree > 1 and replicate_degree != self.pass_config.dp_replicate_degree:
                raise ValueError(
                    f"FSDP parameter {name!r} has a replica axis incompatible with the dense mesh"
                )
            specs[name] = FsdpParamSpec(
                group, degree,
                mode="replicate" if degree == 1 else "shard",
                replicate_group_name=(
                    self._registered_group_name("dp_replicate")
                    if replicate_degree > 1 else None
                ),
                replicate_degree=replicate_degree,
            )
        return specs

    def _apply_expert_fsdp_specs(self, specs: dict[str, FsdpParamSpec]) -> None:
        """Override expert entries with their EDP shard/replicate policy."""
        if not self._expert_param_names:
            return
        if self._expert_fsdp_mesh is None or self._expert_shard_degree is None:
            raise ValueError("Expert parameters require fsdp_moe_mesh['edp_shard']")
        for name in self._expert_param_names:
            bound = specs.get(name)
            group = (
                bound.group_name if bound is not None
                else self._registered_group_name("fsdp_expert")
            )
            degree = bound.degree if bound is not None else self._expert_shard_degree
            specs[name] = FsdpParamSpec(
                group,
                degree,
                mode="replicate" if degree == 1 else "shard",
                pad_policy="pad",
                replicate_group_name=self._expert_replicate_group_name,
                replicate_degree=self._expert_replicate_degree,
            )

    def _build_fsdp_plan(self) -> Optional[FsdpPlan]:
        """Build per-parameter shard policies for the FSDP pass.

        ``_parameter_groups`` records the primary (shard-unit) axis; the second
        data-parallel axis is re-attached here: HSDP all-reduces the shard on
        ``dp_replicate`` after the reduce_scatter, and DDP keeps dense parameters
        whole and all-reduces their full gradient on ``dp_replicate``. Dropping
        it would leave replicas unsynchronized (the live model is still
        partitioned, but no collective bridges the replicate axis).
        """
        dp_mode = normalize_dp_mode(self.pass_config.dp_mode)
        if dp_mode == "ddp":
            specs = self._ddp_fsdp_specs()
        else:
            specs = self._sharded_fsdp_specs()
        self._apply_expert_fsdp_specs(specs)
        return FsdpPlan(specs) if specs else None

    def _should_defer_replica_all_reduce(self) -> bool:
        """Prepare replica writeback before the optimizer step sizes are known."""
        if self.pass_config.pp_enabled:
            return False
        if self._requires_replica_sync is not None:
            return True
        return self._expert_replicate_degree > 1 or (
            normalize_dp_mode(self.pass_config.dp_mode) == "hsdp"
            and (self.pass_config.dp_replicate_degree or 1) > 1
        )

    def _needs_source_reduction_policy(self) -> bool:
        """Whether source-layout gradient reduction policies must be prepared."""
        if self.pass_config.fsdp_enabled:
            return True
        if not self.source_shard_info:
            return False
        if self._mesh_context is not None:
            return True
        for _, (_, mesh) in self.source_shard_info.items():
            shape = getattr(mesh, "mesh_shape", None)
            if isinstance(shape, tuple) and any(dim > 1 for dim in shape):
                return True
        return False

    def _build_pass_kwargs(self) -> dict:
        """
        Build kwargs to pass to passes.
        """
        kwargs = {}

        # Live model: partitioning passes (FSDPPass) physically shard
        # parameters in place, keeping the compiler FSDP-agnostic.
        kwargs["model"] = self.model

        if self.pass_config.fsdp_enabled:
            kwargs["fsdp_group_name"] = self._registered_group_name("fsdp")
            if self._should_defer_replica_all_reduce():
                kwargs["defer_replica_all_reduce"] = True
                kwargs["comm_fusion"] = getattr(self._fsdp_config, "comm_fusion", False)
                if kwargs["comm_fusion"]:
                    kwargs["fsdp_unit_order"] = self._parameter_order
            fsdp_plan = self._build_fsdp_plan()
            if fsdp_plan is not None:
                kwargs["fsdp_plan"] = fsdp_plan
            # DDP / HSDP also reduce gradients on the replicate axis.
            if normalize_dp_mode(self.pass_config.dp_mode) in ("ddp", "hsdp"):
                kwargs["dp_replicate_group_name"] = self._registered_group_name(
                    "dp_replicate"
                )
        if self._needs_source_reduction_policy():
            # With dense DP disabled, SourceGradientReductionPass consumes
            # these to normalize and sum TP/CP source-layout gradients.
            kwargs.update(self._source_reduction_kwargs())

        kwargs.update(self._pp_pass_kwargs())
        return kwargs

    def _pp_pass_kwargs(self) -> dict:
        """Collect pipeline precision, communication and microbatch settings."""
        kwargs = {}
        if self.pass_config.pp_enabled and self._mixed_precision is not None:
            use_main = self._mixed_precision.policy.apply_grad_on_fp32_main_grad
            kwargs["pp_grad_dtypes"] = {
                name: torch.float32 if use_main else param.dtype
                for name, param in self.model.named_parameters(remove_duplicate=False)
                if param.requires_grad
            }

        # The PP hybrid mesh registered the cross-stage "pp" group; PpPass
        # resolves its stage index from it and runs boundary P2P over it.
        # Pure PP (fsdp_enabled=False) leaves it unset — PpPass then builds
        # its world-sized group itself.
        if self.pass_config.pp_enabled and self._pp_group_name is not None:
            kwargs["pp_group_name"] = self._pp_group_name
            kwargs["pp_from_context"] = self._pp_from_context

        # The whole-step entry pipelines an optimizer step per graph call and
        # accumulates token-weighted numerators, so the schedule must sum its
        # microbatches; the single-call entry keeps the legacy mean.
        kwargs["pp_grad_reduction"] = (
            "sum" if self._whole_step_call else "mean"
        )
        # The whole-step entry hands each microbatch over separately; PpPass
        # uses the count to install per-(field, microbatch) stub placeholders.
        if self._whole_step_call and self.pass_config.pp_enabled:
            num_microbatches = self._pp_num_microbatches
            if num_microbatches is None:
                raise ValueError(
                    "graph PP whole-step compile requires the microbatch count"
                )
            kwargs["pp_num_microbatches"] = num_microbatches

        return kwargs

    def _source_reduction_kwargs(self) -> dict:
        """Lower eager source-layout normalization and replicated-axis synchronization."""
        names = (
            dict(self.model.named_parameters(remove_duplicate=False))
            if self.source_shard_info is not None else self._expert_param_names
        )
        if not names:
            return {}
        if self._mesh_context is None:
            raise ValueError("Graph source-layout reduction requires MeshContext")
        context = self._mesh_context
        loss_replicas = 1 if context.loss_parallel else context.tp_size
        reduction = GradientReduction("sum", context.dp_size * context.cp_size * loss_replicas)
        result = {"gradient_reductions": dict.fromkeys(names, reduction)}
        if self.source_shard_info is None:
            return result
        groups, registered = {}, {}
        for name in names:
            layout = self.source_layout_for_parameter(name)
            if layout is None:
                continue
            placements, mesh = layout
            if mesh is None or not placements:
                continue
            axes = tuple(axis for index, axis in enumerate(mesh.mesh_dim_names)
                         if placements[index].is_replicate() and mesh.size(index) > 1)
            if not axes:
                continue
            replica_mesh = mesh[axes].flatten()
            ranks = tuple(replica_mesh.rank_list)
            if ranks not in registered:
                group_name = f"fsdp_source_{len(registered)}"
                self._register_mesh_group(group_name, replica_mesh)
                registered[ranks] = self._registered_group_name(group_name)
            groups[name] = registered[ranks]
        result["source_gradient_groups"] = groups
        return result

    def _run_graph(self, *, validate_inputs: bool = True, **inputs):
        """Execute compiled graph.

        Args:
            validate_inputs: Forwarded to ``run_traced_graph``. The pipeline
                whole-step entry disables the traced ``InputGuards`` because it
                feeds one value list per (field, microbatch) — the step batch
                is neither concatenated nor sliced — so the flattened input
                count and the per-leaf shapes differ from the single traced
                microbatch by design; the schedule indexes the microbatches.
            **inputs: Model inputs forwarded to the compiled graph.
        """
        if self._joint_graph is None:
            raise RuntimeError(
                "Graph not compiled. Call compiler.compile() or "
                "compiler.forward_backward() first."
            )

        if self._post_compile_error is not None:
            raise RuntimeError(
                "Graph post-compile initialization failed; rebuild the trainer"
            ) from self._post_compile_error
        self._refresh_external_layouts()
        # The joint graph's parameters/buffers are static inputs: feed the
        # live (FSDP-sharded) model state in FQN order each step.
        return run_traced_graph(
            self._joint_graph,
            self.model,
            inputs,
            validate_inputs=validate_inputs,
            accumulate_grads=self._can_accumulate_shards(),
            schedule=self._gradient_schedule,
            microbatch=self._microbatch,
        )

    def _can_accumulate_shards(self) -> bool:
        """Only an unwrapped FX graph exposes optimizer-ready shards."""
        return (
            bool(getattr(self._joint_graph.graph_module, "fsdp_sharded_param_names", ()))
            and not self.pass_config.pp_enabled
            and self.pass_config.inductor_mode == "off"
            and self.pass_config.aclgraph_mode == "off"
            and self._replica_gradients is None
            and (self._mixed_precision is None or bool(self._joint_graph.cast_shards))
        )

    def _reusable_slots_for_step(self, trainable: List[torch.nn.Parameter]) -> frozenset[int]:
        """Only adopt owned output shards at the start of an accumulation step."""
        # Direct forward_backward callers need not signal microbatch boundaries.
        first = self._first_microbatch
        if first is None and self._reusable_grad_slots:
            first = all(p.grad is None for p in trainable)
        return self._reusable_grad_slots if first else frozenset()

    def _accumulate_grads(self, grads: List[Optional[torch.Tensor]]) -> None:
        """Accumulate graph-computed gradients into the live model's parameters.

        The graph emits gradients in ``state_fqns`` order (trainable
        parameters only, shared parameters included once per FQN), which
        diverges from ``model.parameters()`` (deduplicated) when the model
        ties weights. Mapping by FQN keeps every gradient on the right
        parameter; the count check refuses to assign on mismatch instead of
        letting ``zip`` silently truncate.

        Accumulation (not overwrite) keeps ``forward_backward`` composable:
        several micro-batch steps may run before the caller's optimizer step
        (which ends with ``zero_grad``), so per-step grads must sum into
        ``param.grad``. Consume the owned graph outputs as each gradient is
        copied or accumulated, shortening the lifetime of the returned shards.
        """
        # ``state_is_param`` is attached to the traced GraphModule by
        # ``trace_model_graph``, not to the JointGraph dataclass itself.
        state_is_param = getattr(self._joint_graph.graph_module, "state_is_param", None)
        fqn_to_param = dict(self.model.named_parameters(remove_duplicate=False))
        trainable = self._trainable_params_in_state_order(
            self._joint_graph.state_fqns, state_is_param, fqn_to_param
        )
        if len(trainable) != len(grads):
            raise ValueError(
                f"Gradient count ({len(grads)}) does not match trainable "
                f"parameter count ({len(trainable)}). The traced graph and "
                f"the live model disagree on which parameters are trainable; "
                f"refusing to assign gradients to avoid silent misalignment."
            )

        precision = self._mixed_precision
        if self._replica_gradients is not None:
            self._replica_gradients.accumulate(grads, self._requires_replica_sync is not False)
        use_main = precision is not None and precision.policy.apply_grad_on_fp32_main_grad
        attribute = "main_grad" if use_main else "grad"
        reusable = self._reusable_slots_for_step(trainable)
        # Keep the FQN order while releasing each output in constant time.
        grads.reverse()
        for index, param in enumerate(trainable):
            grad = grads.pop()
            if grad is None:
                continue
            if precision is not None and not use_main:
                # Eager rounds each reduced microbatch before adding to storage-dtype .grad.
                grad = grad.to(param.dtype)
            accumulated = getattr(param, attribute, None)
            if accumulated is None:
                if index in reusable and _matches_grad_layout(param, grad):
                    param.grad = grad
                    continue
                # Match eager's gradient layout so optimizer kernels see the
                # parameter's strides rather than a backward matmul's view.
                accumulated = torch.empty_like(param, dtype=grad.dtype if use_main else param.dtype)
                accumulated.copy_(grad)
                setattr(param, attribute, accumulated)
            else:
                accumulated.add_(grad)

    @staticmethod
    def _trainable_params_in_state_order(
        state_fqns: List[str],
        state_is_param: Optional[List[bool]],
        fqn_to_param: Dict[str, torch.nn.Parameter],
    ) -> List[torch.nn.Parameter]:
        """Return the live trainable parameters in the graph's state order.

        Mirrors the tracer's gradient emission order (``state_fqns`` order,
        parameters only, trainable only, shared parameters kept per FQN), so
        gradient ``i`` belongs to the returned parameter ``i``. Buffers share
        ``state_fqns`` but are absent from the parameter lookup; they are
        skipped explicitly so a missing ``state_is_param`` flag (old traces)
        degrades to parameter-only instead of raising KeyError.
        """
        trainable: List[torch.nn.Parameter] = []
        for idx, fqn in enumerate(state_fqns):
            if state_is_param is not None and not state_is_param[idx]:
                continue
            param = fqn_to_param.get(fqn)
            if param is not None and param.requires_grad:
                trainable.append(param)
        return trainable
