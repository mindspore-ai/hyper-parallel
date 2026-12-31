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
"""Internal model construction pipeline (05 §15.2.1).

``instantiate_infrastructure`` builds the ShardingPlanner/FSDP2 adapter from
a resolved ``DistributedSetup``; ``apply_model_infrastructure`` runs the
fixed build order — pre-sharding features -> module replacement ->
plan/apply sharding -> activation checkpoint/swap -> FSDP2 ->
materialize/load -> compile. This module consumes only normalized
AutoModels objects and never imports trainer config (05 §15.2.6).
"""

import fnmatch
import logging
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from types import MethodType
from typing import Any, Dict, Literal, Optional, Union

import torch
from torch import nn

from hyper_parallel import DTensor
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.activation_memory import ActivationWrapper
from hyper_parallel.trainer.runtime.timers import get_timers
from hyper_parallel.core.fully_shard.hsdp_utils import get_hsdp_state
from hyper_parallel.high_availability.group_registry import is_recovery_bootstrapping
from hyper_parallel.components.modules.runtime import prepare_module_runtimes
from hyper_parallel.components.optim.quantized_parameters import build_quantized_shard_placement
from hyper_parallel.components.checkpoint.huggingface_checkpointer import (
    HuggingFaceCheckpointer,
)

from hyper_parallel.models._transformers.checkpoint_loader import (
    _finalize_model_loading,
)
from hyper_parallel.models.build_options import CompileConfig
from hyper_parallel.models.pipeline import partition_model
from hyper_parallel.models.materialization import (
    MaterializationContext,
    fp32_rebuildable_buffer_ids,
    rebuild_materialized_state,
    restore_fp32_rebuildable_buffers,
)
from hyper_parallel.distributed.activation_checkpoint import (
    _apply_activation_checkpointing,
)
from hyper_parallel.distributed.compile import (
    _normalize_compile_config,
    _resolve_compile_config,
    apply_compile,
)
from hyper_parallel.distributed._builder.fsdp_adapter import (
    FSDP2Manager,
    _apply_fsdp2,
    _instantiate_fsdp2,
)
from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.distributed.apply import apply_sharding_plan
from hyper_parallel.distributed.module_binding import validate_materialized_modules
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.components.modules.module_family import collect_family_modules
from hyper_parallel.models.module_build import (
    attach_build_context, build_module_context, prepare_model_components, resolve_effective_model_spec,
)
from hyper_parallel.models.registry import _resolve_custom_model_cls, resolve_model_adapter
from hyper_parallel.models.external_state import (
    ExternalBuildContext,
    ExternalLoadContext,
    get_model_external_state,
    validate_host_joint_fsdp,
)
from hyper_parallel.models.replacement import apply_method_replacements

logger = logging.getLogger(__name__)


def instantiate_infrastructure(
    distributed_setup: Optional[DistributedSetup] = None,
    device: Optional[torch.device] = None,
    compile_config: Optional[Union[CompileConfig, dict]] = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Instantiate distributed infrastructure components.

    Following design doc 01 §8.2.

    Args:
        distributed_setup: Normalized topology and planner settings.
        device: Device selected for later model materialization.
        compile_config: Optional compilation settings.
        **kwargs: Reserved build options.

    Returns:
        (sharding_planner, fsdp2_manager) tuple.

    """
    del kwargs, device
    compile_config = _normalize_compile_config(compile_config)
    # ShardingPlanner — already implemented in distributed/_builder.
    # DistributedSetup.plan_overrides is the NORMALIZED
    # ``{match: ModuleShardingSpec}`` mapping: the Trainer desugars its raw
    # YAML PlanOverride entries onto the setup before model construction
    # (05 §15.2.6), so the planner has exactly one override interface.
    plan_overrides = getattr(distributed_setup, "plan_overrides", None)
    sharding_planner = ShardingPlanner(
        plan_overrides=plan_overrides,
        # F4b escape hatch (accuracy_fix_plan.md §2): exploratory debugging
        # only — downgrades the uncovered-trainable-param hard error to a
        # warning. Defaults to fail-fast.
        allow_uncovered_params=getattr(
            distributed_setup, "allow_uncovered_params", False))

    graph_mode_requested = (
        compile_config.selects_graph_compiler()
        if compile_config is not None
        else False
    )

    # FSDP2Manager: build from strategy config if available
    fsdp2_manager = None
    mesh = distributed_setup.mesh_context if distributed_setup is not None else None
    strategy_cfg = distributed_setup.strategy_config if distributed_setup is not None else None
    if graph_mode_requested:
        if getattr(mesh, "vp_size", 1) > 1:
            raise ValueError("Graph compilation does not yet support vp_size > 1")
        strategy_cfg = None
    if strategy_cfg is not None:
        fsdp2_manager = _instantiate_fsdp2(
            config=strategy_cfg,
            mesh_context=mesh,
            fp32_main_params=distributed_setup.fp32_main_params,
        )

    if fsdp2_manager is None:
        logger.info("FSDP2Manager: no strategy_config provided; skipping FSDP2 wrap")
    else:
        logger.info("FSDP2Manager instantiated with %s", type(fsdp2_manager.config).__name__)

    return sharding_planner, fsdp2_manager


def _init_model(
    cls,                          # HyperAutoModelForCausalLM etc.
    pretrained_model_name_or_path: Optional[str],
    hf_config,                    # AutoConfig.from_pretrained() result
    attn_implementation: str,
    torch_dtype,
    is_hf_model: bool,
    *model_args,
    **kwargs,
) -> tuple[bool, nn.Module]:
    """Initialize model — dispatching to custom or HF path.

    Following design doc 01 §7.

    Args:
        cls: The HyperAutoModel* class.
        pretrained_model_name_or_path: HF hub repo ID or local path (None for from_config).
        hf_config: PretrainedConfig from AutoConfig.
        attn_implementation: "sdpa" / "flash_attention_2" / "eager".
        torch_dtype: "auto" / "bfloat16" / etc.
        is_hf_model: True = HF native, False = custom implementation.
        *model_args: Extra positional args for model constructor.
        **kwargs: Extra keyword args.

    Returns:
        (is_custom_model, model)
    """
    architectures = getattr(hf_config, "architectures", []) or []
    arch_name = architectures[0] if architectures else ""

    # ── Path A: HF native ──
    if is_hf_model:
        if pretrained_model_name_or_path is None:
            config_kwargs = dict(kwargs)
            if torch_dtype != "auto":
                config_kwargs["dtype"] = torch_dtype
            config_kwargs["attn_implementation"] = attn_implementation
            model = getattr(cls, "_from_config_parent_class")(
                hf_config,
                **config_kwargs,
            )
        else:
            model = getattr(cls, "_from_pretrained_parent_class")(
                pretrained_model_name_or_path,
                *model_args,
                config=hf_config,
                torch_dtype=torch_dtype,
                attn_implementation=attn_implementation,
                **kwargs,
            )
        return False, model

    # ── Path B: Custom model implementation ──
    custom_model_cls = _resolve_custom_model_cls(arch_name)
    if custom_model_cls is None:
        # Fallback to HF native
        logger.warning(
            "Custom model class for %s not found; falling back to HF native.",
            arch_name,
        )
        if pretrained_model_name_or_path is None:
            config_kwargs = dict(kwargs)
            if torch_dtype != "auto":
                config_kwargs["dtype"] = torch_dtype
            config_kwargs["attn_implementation"] = attn_implementation
            model = getattr(cls, "_from_config_parent_class")(
                hf_config, **config_kwargs
            )
        else:
            model = getattr(cls, "_from_pretrained_parent_class")(
                pretrained_model_name_or_path,
                *model_args,
                config=hf_config,
                torch_dtype=torch_dtype,
                attn_implementation=attn_implementation,
                **kwargs,
            )
        return False, model

    # Instantiate custom model
    if pretrained_model_name_or_path is not None:
        model = custom_model_cls.from_pretrained(
            pretrained_model_name_or_path,
            *model_args,
            config=hf_config,
            torch_dtype=torch_dtype,
            **kwargs,
        )
    else:
        model = custom_model_cls.from_config(
            hf_config,
            *model_args,
            **kwargs,
        )

    return True, model


def _has_module_owned_layouts(model):
    """Family/native declarations remain active even for a size-one job."""
    spec = resolve_model_adapter(model)
    if spec is not None and (spec.sharding is not None or spec.native_parallel is not None):
        return True
    return any(boundary.info.resolved.sharding is not None for boundary in collect_family_modules(model))


def _prune_pipeline_parameter_contracts(model: nn.Module, plan: Any) -> None:
    """Remove only parameter contracts retired by the pipeline partition installer."""
    removed = getattr(model, "_hp_pipeline_removed_parameters", frozenset())
    if not removed:
        return
    for fqn, spec in plan.modules.items():
        if spec.params is not None:
            spec.params = {
                name: layout for name, layout in spec.params.items()
                if (f"{fqn}.{name}" if fqn else name) not in removed
            }


def _plan_and_apply_sharding(
    model: nn.Module,
    mesh,
    sharding_planner,
    is_hf_model: bool,
    validate_placement: bool,
) -> tuple[nn.Module, Optional[dict]]:
    """Plan parameter layouts and apply dual-mode sharding when requested."""
    model_sharding_requested = (
        mesh is not None
        and any(size > 1 for size in (
            mesh.tp_size, mesh.cp_size, mesh.ep_size,
            getattr(mesh, "vp_size", 1),
        ))
    )
    if (
        sharding_planner is None
        or mesh is None
        or (is_hf_model and not model_sharding_requested and not _has_module_owned_layouts(model))
    ):
        return model, None
    if mesh.device_mesh is None:
        logger.warning("MeshContext has no device_mesh; skipping sharding")
        return model, None

    logger.info(
        "Running ShardingPlanner.plan(tp=%d, cp=%d, ep=%d, vp=%d, "
        "sequence_parallel=%s, loss_parallel=%s)",
        mesh.tp_size,
        mesh.cp_size,
        mesh.ep_size,
        getattr(mesh, "vp_size", 1),
        mesh.sequence_parallel,
        mesh.loss_parallel,
    )
    plan = sharding_planner.plan(
        model,
        mesh.device_mesh,
        tp_size=mesh.tp_size,
        cp_size=mesh.cp_size,
        ep_size=mesh.ep_size,
        vp_size=getattr(mesh, "vp_size", 1),
        sequence_parallel=mesh.sequence_parallel,
        loss_parallel=mesh.loss_parallel,
    )
    _prune_pipeline_parameter_contracts(model, plan)
    model, source_shard_info = apply_sharding_plan(
        model,
        plan,
        mesh,
        validate_mode=validate_placement,
    )
    logger.info("Sharding plan applied; source_shard_info keys=%d", len(source_shard_info or {}))
    return model, source_shard_info


def _move_model_to_device(
    model: nn.Module,
    is_meta_device: bool,
    device,
) -> nn.Module:
    """Materialize meta parameters or move an initialized model to its device."""
    if device is None:
        return model
    if not is_meta_device:
        model.to(device)
        logger.info("Model moved to %s", device)
        return model

    _to_empty_preserving_nonpersistent_buffers(model, device)
    return model


def _to_empty_preserving_nonpersistent_buffers(model: nn.Module, device: torch.device) -> None:
    """Materialize storage while preserving parameter aliases and config-derived buffers."""
    snapshots = []
    parameter_slots: dict[int, list[tuple[nn.Module, str]]] = {}
    for module in model.modules():
        for name, parameter in module._parameters.items():  # pylint: disable=W0212
            if parameter is not None:
                parameter_slots.setdefault(id(parameter), []).append((module, name))
        for name in module._non_persistent_buffers_set:  # pylint: disable=W0212
            buffer = module._buffers.get(name)  # pylint: disable=W0212
            if buffer is None:
                continue
            if isinstance(buffer, DTensor):
                logger.warning(
                    "Non-persistent DTensor buffer %s on %s cannot be preserved across materialization",
                    name,
                    type(module).__name__,
                )
                continue
            if buffer.is_meta:
                logger.warning(
                    "Non-persistent buffer %s on %s is on meta and cannot be preserved across materialization",
                    name,
                    type(module).__name__,
                )
                continue
            snapshots.append((module, name, buffer.detach().clone()))

    model.to_empty(device=device)
    # Module._apply may replace a shared meta Parameter separately in each slot.
    # Preserve only aliases that still exist after distributed wrapping.
    for slots in parameter_slots.values():
        if len(slots) > 1:
            owner, name = slots[0]
            parameter = owner._parameters[name]  # pylint: disable=W0212
            for module, name in slots[1:]:
                module._parameters[name] = parameter  # pylint: disable=W0212
    for module, name, buffer in snapshots:
        current = module._buffers[name]  # pylint: disable=W0212
        module._buffers[name] = buffer.to(device=current.device)  # pylint: disable=W0212


def _reset_module_tree(module: nn.Module, visited: set[int], *, only_deferred: bool = False) -> None:
    """Visit children before their owner, optionally limiting resets to deferred components."""
    if id(module) in visited:
        return
    visited.add(id(module))
    for child in module.children():
        _reset_module_tree(child, visited, only_deferred=only_deferred)
    # Activation wrappers forward reset_parameters to the child already visited.
    if isinstance(module, ActivationWrapper):
        return
    if only_deferred and not getattr(module, "_hp_reset_after_materialization", False):
        return
    reset_parameters = getattr(module, "reset_parameters", None)
    if callable(reset_parameters):
        reset_parameters()


def _clear_initialization_flags(model: nn.Module) -> None:
    """Enable a fresh model policy while retaining externally initialized parameter guards."""
    for module in model.modules():
        module._is_hf_initialized = False  # pylint: disable=W0212
    external = get_model_external_state(model)
    external_ids = {id(parameter) for parameter in external.parameters.values()} if external else set()
    for tensor in (*model.parameters(), *model.buffers()):
        if id(tensor) not in external_ids:
            tensor._is_hf_initialized = False  # pylint: disable=W0212


@torch.no_grad()
def _initialize_model_weights(model: nn.Module) -> None:
    """Apply component defaults before the native model policy, which owns final values."""
    _clear_initialization_flags(model)
    initialize_weights = getattr(model, "initialize_weights", None)
    if not callable(initialize_weights):
        initialize_weights = getattr(model, "init_weights", None)
    if callable(initialize_weights):
        _reset_module_tree(model, set(), only_deferred=True)
        # Defaults must not convince HF that its model-specific initialization already ran.
        _clear_initialization_flags(model)
        adapter = resolve_model_adapter(model)
        context = getattr(adapter, "initialization_context", None)
        with context(model) if context is not None else nullcontext():
            initialize_weights()
    else:
        _reset_module_tree(model, set())
    logger.info("Initialized model state with component defaults followed by the model policy")


def _apply_model_method_replacements(model: nn.Module, distributed_setup: Any, low_precision_config: Any) -> None:
    """Apply configured methods using the prepared model's logical context."""
    rules = getattr(distributed_setup, "method_replacements", None) or ()
    if not rules:
        return
    context = getattr(model, "_hp_module_build_context", None)
    if context is None:
        context = build_module_context(
            distributed_setup, low_precision_config=low_precision_config, config=getattr(model, "config", None),
        )
    context = {**context, "mesh_context": getattr(distributed_setup, "mesh_context", None)}
    apply_method_replacements(model, rules, context=context)


def _apply_pre_sharding_features(
    peft_config: Optional[Any],
    qat_config: Optional[Any],
    fp8_config: Optional[Any],
) -> None:
    """Apply or report optional features that precede sharding."""
    if peft_config is not None:
        logger.warning("PEFT injection not implemented in stub")
    if qat_config is not None:
        logger.warning("QAT not implemented in stub")
    if fp8_config is not None:
        logger.warning("FP8 not implemented in stub")


def _apply_parameter_freezing(model: nn.Module, freeze_config: Any) -> None:
    """Freeze the parameters of every module whose FQN matches ``freeze_config``.

    Runs after module replacement and **before** plan/FSDP derivation: FSDP decides
    which parameters join the gradient reduction from ``requires_grad``, so freeing
    the tower later would leave it in the all-reduce while its weights never move.
    A frozen tower also stops autograd at its output, so its backward pass and its
    saved activations disappear entirely -- which is the point when comparing
    against a pipeline that freezes the same tower.

    Args:
        model: The model being built.
        freeze_config: One module-name glob or a list of them (``fnmatch`` against
            the fully qualified module name), e.g. ``["model.vision_tower*"]``.

    Raises:
        ValueError: If no module matches. A silently unfrozen tower would invalidate
            any A/B built on top of it, so fail loudly instead.
    """
    patterns = [freeze_config] if isinstance(freeze_config, str) else list(freeze_config)
    if not patterns:
        return
    matched, frozen_tensors, frozen_numel = [], 0, 0
    for name, module in model.named_modules():
        if not name or not any(fnmatch.fnmatch(name, pattern) for pattern in patterns):
            continue
        # Track the match itself, not "did we newly freeze something": an already-frozen
        # tower must not be reported as a misspelled pattern on a second call.
        matched.append(name)
        for parameter in module.parameters(recurse=True):
            if parameter.requires_grad:
                parameter.requires_grad = False
                frozen_tensors += 1
                frozen_numel += parameter.numel()
    if not matched:
        raise ValueError(
            f"freeze_config={patterns!r} matched no parameter in the model; the names are "
            "matched with fnmatch against each module's fully qualified name "
            "(e.g. 'model.vision_tower*')"
        )
    logger.info(
        "Froze %d parameter tensors (%.1fM elements) under %d module(s) matching %s",
        frozen_tensors, frozen_numel / 1e6, len(matched), patterns,
    )


def _apply_materialization_adapter(model: nn.Module) -> None:
    """Let a family adapter declare derived state on native or custom models."""
    adapter_spec = resolve_model_adapter(model)
    provider = getattr(adapter_spec, "materialization", None)
    if provider is None:
        return
    if not callable(provider):
        raise TypeError("ModelAdapterSpec.materialization must be callable")
    result = provider(model)  # pylint: disable=not-callable
    if result is not None:
        raise TypeError("ModelAdapterSpec.materialization must mutate the model and return None")


def _apply_activation_features(
    model: nn.Module,
    activation_checkpoint: Optional[Any],
    compile_for_execution: bool,
) -> nn.Module:
    """Apply the unified activation-checkpoint configuration."""
    for parameter in model.parameters():
        if not hasattr(parameter, "fsdp_full_recompute"):
            parameter.fsdp_full_recompute = False
    activation_checkpoint_mode = getattr(activation_checkpoint, "mode", None)
    if activation_checkpoint is not None and activation_checkpoint_mode != "off":
        model = _apply_activation_checkpointing(
            model,
            activation_checkpoint,
            enable_compile=compile_for_execution,
        )
        adapter_spec = resolve_model_adapter(model)
        provider = getattr(adapter_spec, "activation_checkpointing", None)
        if provider is not None:
            if not callable(provider):
                raise TypeError("ModelAdapterSpec.activation_checkpointing must be callable")
            # Model-owned checkpoint code may replay weights outside our wrappers.
            for parameter in model.parameters():
                parameter.fsdp_full_recompute = True
            result = provider(model)
            if result is not None:
                raise TypeError(
                    "ModelAdapterSpec.activation_checkpointing must mutate the model and return None"
                )
    return model


def _uses_host_engram(model: nn.Module) -> bool:
    """Identify explicit Host builds before the adapter binds its tables."""
    return getattr(getattr(model, "config", None), "engram_storage_backend", None) == "host"


def _needs_deferred_host_init(model: nn.Module, external: Any, load_base_model: bool) -> bool:
    """Check whether a directly constructed model still needs its Host table initialized."""
    if not _uses_host_engram(model) or external is None or not any(p.is_meta for p in external.parameters.values()):
        return False
    if load_base_model or not all(p.is_meta for p in external.parameters.values()):
        raise ValueError("Deferred Host weights require fresh initialization or a full meta checkpoint build")
    return True


def _materialize_and_load_model(
    model: nn.Module,
    *,
    is_meta_device: bool,
    device: Optional[torch.device],
    load_base_model: bool,
    pretrained_path: Optional[str],
    weights_mapping: Any,
) -> nn.Module:
    """Materialize model storage and load or initialize meta-device weights."""
    timers = get_timers()
    model = _move_model_to_device(model, is_meta_device, device)
    if is_recovery_bootstrapping():
        # Peers are parked in MindIO. Only allocate persistent local shards;
        # repair installs their values before the first model collective.
        external = get_model_external_state(model)
        if external is not None:
            external.materialize_for_recovery()
        return model
    external = get_model_external_state(model)
    if not is_meta_device and not _needs_deferred_host_init(model, external, load_base_model):
        return model
    if external is not None:
        external_result = external.materialize(ExternalLoadContext(
            load_base_model=load_base_model,
            pretrained_path=pretrained_path,
            weights_mapping=weights_mapping,
        ))
        if external_result.target_fqns != frozenset(external.parameters):
            raise RuntimeError("External materialization did not cover exactly its parameters")
    if not is_meta_device:
        return model
    if load_base_model:
        _attach_source_checkpoint_layouts(model)
        state = {"model": model}
        timers("pretrained_weights_load").start()
        HuggingFaceCheckpointer(weights_mapping=weights_mapping).load(
            pretrained_path, state, strict_model=False,
        )
        timers("pretrained_weights_load").stop()
        load_report = state["load_report"]
        load_report = _finalize_model_loading(model, load_report, strict=True)
        model._hp_checkpoint_load_report = load_report  # pylint: disable=protected-access
        reason = "checkpoint_load"
    else:
        fingerprint = getattr(external, "weight_digests", None)
        before_init = fingerprint() if fingerprint is not None else None
        timers("weights_initialize").start()
        if getattr(model, "_graph_init_shards", None):
            # Keep the optional graph package out of non-graph model builds.
            from hyper_parallel.compile.graph_shard_init import shard_initialization_context  # pylint: disable=C0415

            with shard_initialization_context(model):
                _initialize_model_weights(model)
        else:
            _initialize_model_weights(model)
        timers("weights_initialize").stop()
        if fingerprint is not None and fingerprint() != before_init:
            raise RuntimeError("External model parameters changed during ordinary weight initialization")
        reason = "random_init"
    rebuild_materialized_state(
        model,
        MaterializationContext(
            reason=reason,
            device=torch.device(device),
            strict=True,
        ),
    )
    if external is not None:
        external.check_identities()
    return model


def _attach_source_checkpoint_layouts(model: nn.Module) -> None:
    """Describe graph TP/EP local storage before the compiler exists.

    Materialization replaces meta parameters, so attach layouts to the live
    tensors immediately before pretrained loading. Eager FSDP already owns
    its parameter layouts and does not expose ``_source_shard_info``.
    """
    for name, (placements, mesh) in (getattr(model, "_source_shard_info", None) or {}).items():
        if mesh is None or not any(placement.is_shard() for placement in placements):
            continue
        parameter = model.get_parameter(name)
        if isinstance(parameter, DTensor):
            continue
        layout = Layout.from_device_mesh(mesh)
        layout.set_placements(tuple(placements))
        layout.placement_to_tensor_map(parameter.ndim)
        parameter._sharding_spec = layout  # pylint: disable=protected-access


def _validate_external_state_build(external: Any, compile_for_execution: bool,
                                   distributed_setup: Any,
                                   fsdp2_manager: Optional[FSDP2Manager],
                                   model_init_dtype: Optional[torch.dtype], *, graph_mode: bool = False) -> None:
    """Reject unsupported optimizer, compile, and FSDP precision settings."""
    if external is None:
        return
    if compile_for_execution:
        raise ValueError("External Host state does not support torch.compile")
    fp32_main_params = getattr(distributed_setup, "fp32_main_params", None)
    expected_reduce_dtype = {
        (torch.float32, True): "float32",
        (torch.bfloat16, False): "bfloat16",
    }.get((model_init_dtype, fp32_main_params))
    if expected_reduce_dtype is None:
        raise ValueError("External Host state requires float32 with fp32 main parameters "
                         "or bfloat16 without fp32 main parameters")
    strategy = getattr(fsdp2_manager, "config", None)
    if graph_mode and fsdp2_manager is None:
        strategy = getattr(distributed_setup, "strategy_config", None)
        if model_init_dtype != torch.bfloat16 or fp32_main_params:
            raise ValueError("Host joint graph requires bfloat16 initialization without fp32 main parameters")
    if graph_mode:
        validate_host_joint_fsdp(strategy)
    precision = getattr(strategy, "mix_precision", None)
    if (precision is None or (graph_mode and getattr(precision, "custom_params", None))
            or precision.param_dtype != "bfloat16"
            or precision.reduce_dtype != expected_reduce_dtype
            or precision.cast_forward_inputs or precision.output_dtype is not None):
        raise ValueError(f"External Host state requires BF16 forward and {expected_reduce_dtype} reduction policy")


def _create_external_state(model: nn.Module, mesh: Optional[MeshContext],
                           source_shard_info: Any, device: Optional[torch.device],
                           is_meta_device: bool, model_init_dtype: Optional[str],
                           validate_placement: bool, compile_for_execution: bool,
                           distributed_setup: Any, fsdp2_manager: Optional[FSDP2Manager], *,
                           graph_mode: bool = False) -> Any:
    """Create and validate the model-owned external state after sharding."""
    adapter_spec = resolve_model_adapter(model)
    provider = getattr(adapter_spec, "external_state", None)
    if provider is None:
        return None
    resolved_dtype = _resolve_model_init_dtype(model_init_dtype)
    external = provider(model, ExternalBuildContext(  # pylint: disable=not-callable
        mesh_context=mesh,
        source_shard_info=source_shard_info,
        init_device=device if is_meta_device or (graph_mode and _uses_host_engram(model)) else None,
        model_init_dtype=resolved_dtype,
        validate_placement=validate_placement,
    ))
    model._hp_external_state = external  # pylint: disable=protected-access
    _validate_external_state_build(external, compile_for_execution, distributed_setup, fsdp2_manager,
                                   resolved_dtype, graph_mode=graph_mode)
    return external


def _maybe_apply_module_replacements(
    model: nn.Module,
    distributed_setup: Optional[Any],
    low_precision_config: Optional[Any],
    load_base_model: bool,
    *,
    graph_compiler: bool = False,
) -> tuple:
    """Prepare source and directly composed components through the same entry point."""
    context = getattr(model, "_hp_module_build_context", None)
    if context is None:
        spec = resolve_effective_model_spec(getattr(model, "config", None))
        context = build_module_context(
            distributed_setup, low_precision_config=low_precision_config, model_spec=spec,
            config=getattr(model, "config", None), graph_compiler=graph_compiler,
        )
        attach_build_context(model, context)
    return prepare_model_components(model, context, capture_checkpoint_metadata=load_base_model)


def _tie_model_weights_before_parallelism(model: nn.Module) -> None:
    """Establish declared parameter aliases before distributed wrapping.

    Args:
        model: Constructed model whose static tied-weight mapping is available.

    Raises:
        ValueError: If the model cannot establish its declared parameter aliases.
    """
    tied_mapping = getattr(model, "all_tied_weights_keys", None) or {}
    if not tied_mapping:
        return
    tie_weights = getattr(model, "tie_weights", None)
    if not callable(tie_weights):
        raise ValueError("Model declares tied weights but has no callable tie_weights()")
    tie_weights(recompute_mapping=False)
    for target_name, source_name in tied_mapping.items():
        target = model.get_parameter_or_buffer(target_name)
        source = model.get_parameter_or_buffer(source_name)
        if target is not source:
            raise ValueError(
                "Model tie_weights() did not establish parameter identity for "
                f"{target_name} and {source_name}"
            )


@contextmanager
def _preserve_initialization_identity(model: nn.Module) -> Iterator[None]:
    """Keep HF's source-class initialization policy until wrapped weights are initialized."""
    with ExitStack() as restore:
        for module in model.modules():
            predicate = getattr(type(module), "is_custom_code", None)
            if not isinstance(predicate, MethodType) or "is_custom_code" in vars(module):
                continue
            # HF would classify the dynamic FSDP subclass as custom code and skip
            # parent-owned initialization, e.g. a MoE block initializing its router.
            module.is_custom_code = predicate
            restore.callback(delattr, module, "is_custom_code")
        yield


def _apply_fsdp2_with_external(
    model: nn.Module,
    fsdp2_manager: Optional[FSDP2Manager],
    source_shard_info: Any,
    external: Optional[Any],
) -> nn.Module:
    """Wrap FSDP2 around the model, excluding external-state parameters."""
    ignored_params = set(external.parameters.values()) if external is not None else None
    placement_factory = None
    low_precision = getattr(model, "_hp_module_build_context", {}).get("low_precision")
    if fsdp2_manager is not None and getattr(low_precision, "enabled", False):
        placement_factory = build_quantized_shard_placement
    # Step 10: both dual modes use FSDP2. In validate mode the parameters stay
    # as DTensors, and FSDP derives their source layouts directly.
    model = _apply_fsdp2(
        model,
        fsdp2_manager,
        source_shard_info,
        ignored_params=ignored_params,
        placement_factory=placement_factory,
    )
    if fsdp2_manager is None and source_shard_info is not None:
        # Local graph parameters retain the planner's source layout for
        # gradient synchronization and global norm accounting.
        setattr(model, "_source_shard_info", source_shard_info)
    if external is not None:
        model._hp_external_state = external  # pylint: disable=protected-access
    return model


def _finalize_materialized_model(model: nn.Module, model_init_dtype: Optional[str], external: Any) -> None:
    """Prepare materialized modules and their runtimes before compilation."""
    # Final dtype conversion belongs to the atomic build (05 stage-5 item
    # 5): the Trainer never patches model dtype after construction.
    apply_model_init_dtype(model, model_init_dtype)
    # Parameter swapping during dtype conversion drops Python tensor attributes.
    # Restore graph source layouts for verification and pre-compile export.
    _attach_source_checkpoint_layouts(model)
    validate_materialized_modules(model)
    prepare_module_runtimes(model)
    if external is not None:
        external.check_identities()


def _apply_pipeline_partition(model: nn.Module, distributed_setup: Any, graph_mode_requested: bool, mesh: Any) -> None:
    """Install the eager model partition before sharding and materialization."""
    pipeline_config = getattr(distributed_setup, "pipeline_config", None)
    if pipeline_config is not None and not graph_mode_requested:
        partition_model(model, mesh, pipeline_config, distributed_setup.pipeline_chunk_index)


def _validate_legacy_activation_options(options: dict[str, Any]) -> None:
    """Reject legacy activation options before building the model."""
    unsupported_activation_options = sorted(
        set(options) & {
            "activation_swap",
            "activation_checkpoint_selection",
            "allow_cache_entry_mutation",
            "swap_inputs",
        }
    )
    if unsupported_activation_options:
        raise ValueError(
            "unsupported legacy activation options: "
            f"{unsupported_activation_options}"
        )


def apply_model_infrastructure(
    model: nn.Module,
    mesh: Optional[MeshContext] = None,
    sharding_planner: Optional[ShardingPlanner] = None,
    fsdp2_manager: Optional[FSDP2Manager] = None,
    peft_config: Optional[Any] = None,
    qat_config: Optional[Any] = None,
    fp8_config: Optional[Any] = None,
    freeze_config: Optional[Any] = None,
    compile_config: Optional[Union[CompileConfig, dict]] = None,
    activation_checkpoint: Optional[Any] = None,
    is_meta_device: bool = False,
    is_hf_model: bool = False,
    device: Optional[torch.device] = None,
    load_base_model: bool = False,
    pretrained_path: Optional[str] = None,
    validate_placement: bool = False,
    low_precision_config: Optional[Any] = None,
    model_init_dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None,
    **kwargs: Any,
) -> nn.Module:
    """Apply sharding, activation wrappers, FSDP2, initialization and compilation.

    The execution order is: parallel layout -> activation wrappers -> FSDP2 ->
    materialization/loading -> model_init_dtype conversion -> per-layer compile.
    Placement validation keeps the DTensor placement path and skips compile;
    FSDP2 consumes DTensor parameter layouts in both modes.

    Args:
        model: Final or source model tree for this build.
        mesh: Job mesh carrying the logical parallel axes.
        sharding_planner: Planner used to derive and apply logical layouts.
        fsdp2_manager: Main-repository FSDP2 lifecycle manager, when configured.
        peft_config: Optional parameter-efficient adaptation settings.
        qat_config: Optional quantization-aware training settings.
        fp8_config: Optional model precision settings.
        freeze_config: Model subtrees whose parameters are frozen before planning.
        compile_config: Optional compilation settings.
        activation_checkpoint: Unified activation-checkpoint configuration.
        is_meta_device: Whether parameters need storage materialization.
        is_hf_model: Whether the source follows the HF model contract.
        device: Target device for initialization and loading.
        load_base_model: Whether to load a pretrained checkpoint after layout.
        pretrained_path: Source checkpoint directory or identifier.
        validate_placement: Whether to validate runtime tensor placements.
        low_precision_config: Normalized online precision policy.
        model_init_dtype: Model initialization dtype override.

    """

    _validate_legacy_activation_options(kwargs)

    distributed_setup = kwargs.get("distributed_setup")
    compile_config, compile_for_execution = _resolve_compile_config(
        compile_config, validate_placement, fsdp2_manager
    )
    graph_mode_requested = compile_config is not None and compile_config.selects_graph_compiler()
    # Check explicit Host builds before the planner can mutate parameters.
    # The provider-based check also covers models discovered during assembly.
    if graph_mode_requested and _uses_host_engram(model):
        validate_host_joint_fsdp(getattr(distributed_setup, "strategy_config", None))
    _apply_pre_sharding_features(peft_config, qat_config, fp8_config)

    model, weights_mapping = _maybe_apply_module_replacements(
        model, distributed_setup, low_precision_config, load_base_model,
        graph_compiler=graph_mode_requested,
    )
    if is_meta_device:
        _apply_materialization_adapter(model)

    _tie_model_weights_before_parallelism(model)

    if freeze_config is not None:
        _apply_parameter_freezing(model, freeze_config)

    _apply_model_method_replacements(model, distributed_setup, low_precision_config)

    _apply_pipeline_partition(model, distributed_setup, graph_mode_requested, mesh)

    # Steps 7-8: plan and apply parameter/activation layouts.
    model, source_shard_info = _plan_and_apply_sharding(
        model, mesh, sharding_planner, is_hf_model, validate_placement,
    )

    # The joint graph applies activation recomputation after tracing.
    if not graph_mode_requested:
        model = _apply_activation_features(model, activation_checkpoint, compile_for_execution)
    external = _create_external_state(
        model, mesh, source_shard_info, device, is_meta_device, model_init_dtype,
        validate_placement, compile_for_execution, distributed_setup, fsdp2_manager,
        graph_mode=graph_mode_requested,
    )
    # Trainer binds the loss after wrapping. Functional projections must already
    # belong to the root when the eager or graph plan is resolved.
    if getattr(distributed_setup, "loss_reads_head_weight", False) is True:
        model._hp_loss_reads_head_weight = True  # pylint: disable=protected-access
    if graph_mode_requested and fsdp2_manager is None:
        # Keep the graph package out of eager and per-layer torch.compile builds.
        from hyper_parallel.compile.graph_shard_init import maybe_shard_meta_parameters  # pylint: disable=C0415

        maybe_shard_meta_parameters(
            model, mesh, distributed_setup, source_shard_info, is_meta_device=is_meta_device,
            load_base_model=load_base_model, validate_placement=validate_placement, external=external,
        )
    preserve_identity = is_meta_device and not load_base_model and fsdp2_manager is not None
    with _preserve_initialization_identity(model) if preserve_identity else nullcontext():
        model = _apply_fsdp2_with_external(model, fsdp2_manager, source_shard_info, external)
        model = _materialize_and_load_model(
            model, is_meta_device=is_meta_device, device=device,
            load_base_model=load_base_model, pretrained_path=pretrained_path, weights_mapping=weights_mapping,
        )

    _finalize_materialized_model(model, model_init_dtype, external)

    if compile_for_execution:
        model = apply_compile(model, compile_config)

    return model


_MODEL_INIT_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _resolve_model_init_dtype(
        model_init_dtype: Optional[Literal["float16", "bfloat16", "float32"]],
) -> Optional[torch.dtype]:
    """Resolve the configured final model initialization dtype."""
    if model_init_dtype is None:
        return None
    if model_init_dtype not in _MODEL_INIT_DTYPES:
        raise ValueError(
            "model_init_dtype must be one of float16, bfloat16, float32, "
            f"or null; got {model_init_dtype!r}"
        )
    return _MODEL_INIT_DTYPES[model_init_dtype]


def _model_tensor_identities(model: nn.Module) -> Dict[str, int]:
    """Capture Parameter and DTensor-buffer identities by FQN."""
    identities = {
        f"parameter:{name}": id(parameter)
        for name, parameter in model.named_parameters(remove_duplicate=False)
    }
    identities.update({
        f"buffer:{name}": id(buffer)
        for name, buffer in model.named_buffers(remove_duplicate=False)
        if isinstance(buffer, DTensor)
    })
    return identities


def _dtensor_layouts(model: nn.Module) -> Dict[int, tuple[Any, tuple[Any, ...]]]:
    """Capture DTensor mesh and placements before dtype conversion."""
    return {
        id(tensor): (tensor.device_mesh, tuple(tensor.placements))
        for tensor in list(model.parameters()) + list(model.buffers())
        if isinstance(tensor, DTensor)
    }


def _refresh_hsdp_precision_state(model: nn.Module) -> None:
    """Refresh FSDP storage and dtype metadata after model conversion."""
    visited_states = set()
    for module in model.modules():
        hsdp_state = get_hsdp_state(module)
        if hsdp_state is None or id(hsdp_state) in visited_states:
            continue
        visited_states.add(id(hsdp_state))
        for hsdp_param in hsdp_state.hsdp_params:
            hsdp_param.reset_sharded_param()
            hsdp_param.init_dtype_attrs(hsdp_state.mp_policy)


def _model_fp32_parameter_ids(model: nn.Module) -> set[int]:
    """Collect parameters declared by modules through local ``fp32_parameter_names``."""
    return {
        id(parameter)
        for module in model.modules()
        for name, parameter in module.named_parameters(recurse=False, remove_duplicate=False)
        if name in getattr(module, "fp32_parameter_names", ())
    }


def _validate_model_state_dtype(
        model: nn.Module,
        target_dtype: torch.dtype,
) -> None:
    """Validate floating model parameters and buffers against a resolved dtype."""
    external = get_model_external_state(model)
    external_ids = {id(parameter) for parameter in external.parameters.values()} if external is not None else set()
    fp32_ids = _model_fp32_parameter_ids(model)
    preserved_buffers = _nonpersistent_buffer_names(model)
    fp32_buffer_ids = fp32_rebuildable_buffer_ids(model)
    mismatched = [
        name
        for name, tensor in (
            list(model.named_parameters(remove_duplicate=False))
            + list(model.named_buffers(remove_duplicate=False))
        )
        if id(tensor) not in external_ids
        and (tensor.is_floating_point() or id(tensor) in fp32_ids)
        and getattr(tensor, "_model_init_dtype", tensor.dtype) != (
            torch.float32 if id(tensor) in fp32_ids else target_dtype
        )
        and id(tensor) not in fp32_buffer_ids
        and name not in preserved_buffers
    ]
    if mismatched:
        raise RuntimeError(
            "Model initialization dtype validation failed for: "
            f"{', '.join(sorted(mismatched))}"
        )


def validate_model_init_dtype(
        model: nn.Module,
        model_init_dtype: Optional[Literal["float16", "bfloat16", "float32"]],
) -> None:
    """Validate model state without converting live parameters.

    Use this after checkpoint restore, when FSDP and optimizer objects already
    reference the model parameters. Dtype conversion belongs to the atomic model
    build before those runtime relationships are established.

    Args:
        model: Model whose floating parameters and buffers are validated.
        model_init_dtype: Required initialization dtype, or ``None`` to disable
            validation.
    """
    target_dtype = _resolve_model_init_dtype(model_init_dtype)
    if target_dtype is None:
        return
    _validate_model_state_dtype(model, target_dtype)


def _snapshot_nonpersistent_buffers(model: nn.Module) -> list[tuple[nn.Module, str, torch.Tensor]]:
    """Clone config-derived buffers before global dtype conversion."""
    snapshots = []
    for module in model.modules():
        for name in module._non_persistent_buffers_set:  # pylint: disable=W0212
            buffer = module._buffers.get(name)  # pylint: disable=W0212
            if buffer is None or isinstance(buffer, DTensor) or buffer.is_meta:
                continue
            snapshots.append((module, name, buffer.detach().clone()))
    return snapshots


def _restore_nonpersistent_buffers(
        snapshots: list[tuple[nn.Module, str, torch.Tensor]],
) -> None:
    """Restore non-persistent buffers with their original values and dtypes."""
    for module, name, buffer in snapshots:
        current = module._buffers.get(name)  # pylint: disable=W0212
        device = buffer.device if current is None or current.is_meta else current.device
        module._buffers[name] = buffer.to(device=device)  # pylint: disable=W0212


def _nonpersistent_buffer_names(model: nn.Module) -> set[str]:
    """Return fully qualified names of non-persistent buffers."""
    names = set()
    for module_name, module in model.named_modules(remove_duplicate=False):
        for tensor_name in module._non_persistent_buffers_set:  # pylint: disable=W0212
            if module._buffers.get(tensor_name) is None:  # pylint: disable=W0212
                continue
            names.add(f"{module_name}.{tensor_name}" if module_name else tensor_name)
    return names


def apply_model_init_dtype(
        model: nn.Module,
        model_init_dtype: Optional[Literal["float16", "bfloat16", "float32"]],
) -> None:
    """Convert initialized model floating state to the configured final dtype.

    Moved from ``trainer/model_init_dtype.py`` (05 stage-5 item 5): the
    final dtype is part of the atomic model construction, not a Trainer
    post-build patch.

    Args:
        model: Model whose loaded or newly initialized floating state is converted.
        model_init_dtype: Final initialization dtype, or ``None`` for no conversion.
    """
    target_dtype = _resolve_model_init_dtype(model_init_dtype)
    if target_dtype is None:
        return

    identities_before = _model_tensor_identities(model)
    layouts_before = _dtensor_layouts(model)
    nonpersistent_buffers = _snapshot_nonpersistent_buffers(model)
    swap_on_conversion = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        model.to(dtype=target_dtype)
    finally:
        torch.__future__.set_swap_module_params_on_conversion(swap_on_conversion)
    _restore_nonpersistent_buffers(nonpersistent_buffers)

    if _model_tensor_identities(model) != identities_before:
        raise RuntimeError(
            "Model initialization dtype conversion replaced a Parameter or DTensor identity"
        )
    for tensor in list(model.parameters()) + list(model.buffers()):
        previous_layout = layouts_before.get(id(tensor))
        if previous_layout is None:
            continue
        if (
            tensor.device_mesh is not previous_layout[0]
            or tuple(tensor.placements) != previous_layout[1]
        ):
            raise RuntimeError(
                "Model initialization dtype conversion changed a DTensor layout"
            )

    # Family-declared float32 derived buffers (rebuildable with an fp32
    # source) keep their declared precision across the cast: stock modeling
    # computes them in fp32 and the forward implicitly re-widens from the
    # stored value, so bf16 storage pre-rounds every position-dependent
    # logit. Fail loudly rather than silently degrade precision.
    restored = restore_fp32_rebuildable_buffers(model)
    if restored:
        logger.info(
            "Kept %d family-declared derived buffers in float32: %s",
            len(set(restored)), sorted(set(restored)),
        )

    _refresh_hsdp_precision_state(model)
    _validate_model_state_dtype(model, target_dtype)


def _validate_optimize_dtype(
        model: nn.Module,
        fp32_main_params: bool,
) -> None:
    """Reject FP16 parameters without FP32 main parameters.

    This check runs after model loading and ``model_init_dtype`` conversion,
    before optimizer construction, so model initialization choices determine
    whether optimizer updates use fp32 parameters.
    """
    if fp32_main_params:
        return

    fp16_parameters = [
        name
        for name, parameter in model.named_parameters()
        if parameter.dtype == torch.float16
    ]
    if not fp16_parameters:
        return

    parameter_summary = ", ".join(fp16_parameters[:5])
    if len(fp16_parameters) > 5:
        parameter_summary += ", ..."
    raise ValueError(
        "FP16 optimizer updates require optimizer.fp32_main_params=true; "
        f"found FP16 parameters: {parameter_summary}. Set model_init_dtype: bfloat16 or float32."
    )
