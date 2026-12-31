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
"""Codegen-owned model observation layered over the native AutoModel API."""

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import inspect
import random
from typing import Any, Callable, Iterator, Optional

import torch

from hyper_parallel.codegen.manager import ensure_codegen_artifact_from_snapshot
from hyper_parallel.codegen.session import CodegenBuildSession
from hyper_parallel.components.modules.config import resolve_optimized_modules
from hyper_parallel.components.modules.module_family import (
    FamilyBuildInfo, _family_model_config_scope, get_family_build_info,
)
from hyper_parallel.core.dtensor.init_weights import init_empty_weights
from hyper_parallel.distributed._builder.applier import (
    _get_active_mesh,
    _preflight_compute_injection,
)
from hyper_parallel.models._transformers import auto_model, model_builder
from hyper_parallel.models import module_build, replacement as replacement_api


_OPTIMIZED_MODULE_DEFAULTS = resolve_optimized_modules()


def _prepare_model_source_compat(adapter: Any) -> None:
    """Run an optional model-owned compatibility hook before construction."""
    loader = getattr(adapter, "codegen", None) if adapter is not None else None
    provider = loader() if loader is not None else None
    prepare = getattr(provider, "prepare_model_import", None)
    if prepare is not None:
        prepare()


@dataclass
class CodegenModelBuildResult:
    """Result populated by one scoped offline model observation."""

    artifact_layout: Optional[Any] = None
    snapshot: Optional[Any] = None
    model: Optional[Any] = field(default=None, repr=False)


@contextmanager
def _codegen_model_init_context() -> Iterator[None]:
    """Build codegen's observation model with parameters and buffers on meta."""
    with init_empty_weights(include_buffers=True), auto_model._model_init_context(  # pylint: disable=protected-access
        True
    ):
        yield


def _codegen_current_device() -> torch.device:
    """Preserve the target backend without querying an ordinal that lazily initializes it."""
    return torch.device(auto_model.get_device_type())


def _record_source(
    session: CodegenBuildSession,
    model: Any,
    hf_config: Any,
    pretrained_model_name_or_path: Any,
    is_hf_model: bool,
) -> None:
    """Record deterministic source identity from the constructed meta model."""
    model_type = type(model)
    source_path = inspect.getsourcefile(model_type)
    architectures = list(getattr(hf_config, "architectures", None) or ())
    architecture = architectures[0] if architectures else model_type.__name__
    session.record_source({
        "model_type": getattr(hf_config, "model_type", None),
        "architecture": architecture,
        "architectures": architectures,
        "model_class": f"{model_type.__module__}:{model_type.__qualname__}",
        "module_name": model_type.__module__,
        "file_path": source_path,
        "pretrained_model_name_or_path": (
            None if pretrained_model_name_or_path is None else str(pretrained_model_name_or_path)
        ),
        "is_hf_model": bool(is_hf_model),
    })


def _observe_replacements(
    model: Any,
    distributed_setup: Any,
    low_precision_config: Any,
    load_base_model: bool,
    session: CodegenBuildSession,
) -> Any:
    """Apply native replacement declarations while recording their result."""
    specs = list(getattr(distributed_setup, "module_replacements", None) or ())
    original_compile = module_build.compile_module_replacements

    def _observe_compile(*args: Any, **kwargs: Any) -> Any:
        plan = original_compile(*args, **kwargs)
        specs[:] = plan.specs
        return plan

    module_build.compile_module_replacements = _observe_compile
    try:
        with _observe_replacement_installations(specs) as applications:
            model, _ = model_builder._maybe_apply_module_replacements(  # pylint: disable=protected-access
                model, distributed_setup, low_precision_config, load_base_model,
            )
    except replacement_api.ModuleReplacementMatchError as exc:
        session.record_replacements(
            declarations=replacement_api.describe_replacement_declarations(specs),
            applications=(), unmatched=exc.unmatched,
        )
        raise
    finally:
        module_build.compile_module_replacements = original_compile
    session.record_replacements(
        declarations=replacement_api.describe_replacement_declarations(specs),
        applications=applications, unmatched=(),
    )
    return model


def _family_construction_context(
    family: FamilyBuildInfo, candidate: torch.nn.Module, context: Mapping[str, Any], source: torch.nn.Module,
) -> dict[str, Any]:
    """Capture the resolved model and parallel settings needed to replay a replacement."""
    # Expert constructors need the model depth even when the source layer has no config.
    construction_context = {f"{axis}_size": size for axis, size in family.resolved.axis_sizes.items()}
    if context.get("num_layers") is not None:
        construction_context["num_layers"] = context["num_layers"]
    resolved = family.resolved
    group = resolved.family.name
    if group == "routed_grouped_experts":
        group = "grouped_experts"
    # A root value equal to the default can still override a different source setting on replay.
    source_options = resolve_optimized_modules(getattr(source, "config", None)).get(group, {})
    overrides = {
        name: resolved.arguments[name]
        for name, default in _OPTIMIZED_MODULE_DEFAULTS.get(group, {}).items()
        if name in resolved.arguments and (resolved.arguments[name] != default or source_options[name] != default)
    }
    model_options = {"optimized_modules": {group: overrides}} if overrides else {}
    if group == "grouped_experts" and isinstance(resolved.constructor, type):
        # A packed HF source may leave routing width and initialization on its owning config.
        model_options.update(top_k=candidate.config.top_k, init_method_std=candidate.config.init_method_std,
                             swiglu_limit=candidate.config.swiglu_limit)
    if model_options:
        construction_context["module_configs"] = (model_options,)
    if resolved.family.parallel_axis == "ep" and context.get("ep_config") is not None:
        # Preserve effective EP policy values without recording runtime objects or explicit factory kwargs.
        ep_config = {
            name: resolved.arguments[name]
            for name in ("megakernel", "moonep", "overlap_shared_expert", "dispatch_mode",
                         "initial_capacity_factor", "capacity_growth_factor", "moonep_replica_capacity")
            if name in resolved.arguments and name not in family.request.kwargs
        }
        if ep_config:
            construction_context["ep_config"] = ep_config
    return construction_context


@contextmanager
def _observe_replacement_installations(specs: Sequence[Any]) -> Iterator[list[dict[str, Any]]]:
    """Record metadata only after the shared installer commits a prepared candidate."""
    applications: list[dict[str, Any]] = []
    spec_indexes = {id(spec): index for index, spec in enumerate(specs)}
    pending = {}
    original_prepare = replacement_api._prepare_replacement_target  # pylint: disable=protected-access
    original_install = replacement_api._install_module_candidates  # pylint: disable=protected-access

    def _observe_prepare(target: Any, *args: Any, **kwargs: Any) -> Any:
        candidate, transforms = original_prepare(target, *args, **kwargs)
        if id(target.spec) not in spec_indexes:
            spec_indexes.update({id(spec): index for index, spec in enumerate(specs)})
        index = spec_indexes.setdefault(id(target.spec), len(spec_indexes))
        pending[(target.module_fqns, id(candidate))] = {
            "rule_id": replacement_api._replacement_rule_id(target.spec, index),  # pylint: disable=protected-access
            "module_fqns": list(target.module_fqns),
            "primary_fqn": target.module_fqns[0],
            "source_type": replacement_api._symbol_path(type(target.source)),
            "replacement_type": replacement_api._symbol_path(type(candidate)),
            "weight_transforms": [replacement_api._symbol_path(type(transform)) for transform in transforms],
        }
        family = get_family_build_info(candidate)
        if family is not None:
            context = args[0] if args else kwargs["context"]
            construction_context = _family_construction_context(family, candidate, context, target.source)
            parameters = inspect.signature(family.request.target).parameters
            # Replacement snapshots must not let direct-construction defaults override the source layer.
            factory_kwargs = {
                name: value for name, value in family.request.kwargs.items()
                if parameters[name].kind is inspect.Parameter.KEYWORD_ONLY or value != parameters[name].default
            }
            pending[(target.module_fqns, id(candidate))]["family_request"] = {
                "factory": replacement_api._symbol_path(family.request.target),  # pylint: disable=protected-access
                "kwargs": factory_kwargs,
                "context": construction_context,
            }
        return candidate, transforms

    def _observe_install(root: Any, candidates: Any) -> Any:
        candidates = tuple(candidates)
        source_scopes = {}
        for fqn, module in root.named_modules(remove_duplicate=False):
            source_scopes.setdefault(replacement_api._symbol_path(type(module)), []).append(fqn)
        result = original_install(root, candidates)
        for fqns, _, candidate in candidates:
            record = pending.pop((fqns, id(candidate)), None)
            if record is not None:
                record["construction"] = {
                    "implementation": record["replacement_type"],
                    "source_fqns": sorted(source_scopes.get(record["source_type"], [])),
                }
                if hasattr(candidate, "rms_norm_cast_order"):
                    record["construction"]["arguments"] = {
                        "cast_order": candidate.rms_norm_cast_order, "fp32_weight": candidate.fp32_weight,
                    }
                applications.append(record)
        return result

    replacement_api._prepare_replacement_target = _observe_prepare  # pylint: disable=protected-access
    replacement_api._install_module_candidates = _observe_install  # pylint: disable=protected-access
    try:
        yield applications
    finally:
        replacement_api._prepare_replacement_target = original_prepare  # pylint: disable=protected-access
        replacement_api._install_module_candidates = original_install  # pylint: disable=protected-access


def _observe_plan(
    model: Any,
    mesh: Any,
    sharding_planner: Any,
    is_hf_model: bool,
    session: CodegenBuildSession,
) -> None:
    """Derive a native plan without applying distributed runtime operations."""
    model_sharding_requested = (
        mesh is not None
        and any(size > 1 for size in (
            mesh.tp_size, mesh.cp_size, mesh.ep_size,
            getattr(mesh, "vp_size", 1), getattr(mesh, "vdp_shard_size", 1),
        ))
    )
    if sharding_planner is None:
        session.mark_not_required("planner_unavailable")
        return
    if mesh is None:
        session.mark_not_required("mesh_unavailable")
        return
    if mesh.device_mesh is None:
        session.mark_not_required("device_mesh_unavailable")
        return
    if (is_hf_model and not model_sharding_requested
            and not model_builder._has_module_owned_layouts(model)):  # pylint: disable=protected-access
        if session.has_replacement_applications:
            session.observe_plan(None, None, mesh)
        else:
            session.mark_not_required("pure_data_parallel")
        return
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
    active_mesh = _get_active_mesh(mesh.device_mesh, plan.mesh_dim_names)
    _preflight_compute_injection(plan, active_mesh, model=model)
    session.observe_plan(plan, model, mesh)


def _publish_session(
    session: CodegenBuildSession,
    artifact_dir: Optional[str],
    result: CodegenModelBuildResult,
) -> Any:
    """Publish an offline snapshot while preserving host RNG state."""
    cpu_rng_state = torch.get_rng_state()
    python_rng_state = random.getstate()

    def _publish(snapshot: Any) -> None:
        """Publish one snapshot and restore RNG state afterward."""
        try:
            result.artifact_layout = ensure_codegen_artifact_from_snapshot(snapshot, artifact_dir)
        finally:
            torch.set_rng_state(cpu_rng_state)
            random.setstate(python_rng_state)

    return session.finish(_publish)


def _codegen_build_model(
    session: CodegenBuildSession, artifact_dir: Optional[str], result: CodegenModelBuildResult,
    on_observed: Optional[Callable[[Any], None]] = None,
):
    """Create the classmethod used only while the CLI constructs a meta model."""

    def _build_model(
        cls,
        pretrained_model_name_or_path,
        *model_args,
        is_hf_model,
        hf_config,
        mesh,
        sharding_planner,
        fsdp2_manager,
        peft_config,
        torch_dtype,
        attn_implementation,
        validate_placement,
        load_base_model,
        distributed_setup=None,
        qat_config=None,
        fp8_config=None,
        compile_config=None,
        freeze_config=None,
        activation_checkpoint=None,
        model_init_dtype=None,
        **kwargs,
    ) -> Any:
        """Construct and observe a meta model without runtime infrastructure."""
        del (
            fsdp2_manager,
            validate_placement,
            activation_checkpoint,
        )
        force_hf = bool(kwargs.pop("force_hf", False))
        factory, context = auto_model._resolve_module_construction(  # pylint: disable=protected-access
            kwargs, hf_config, distributed_setup, model_init_dtype or torch_dtype, compile_config,
        )
        init_kwargs = auto_model._model_init_kwargs(  # pylint: disable=protected-access
            dict(kwargs),
            load_base_model=False,
        )
        if "trust_remote_code" in kwargs:
            init_kwargs["trust_remote_code"] = kwargs["trust_remote_code"]
        _prepare_model_source_compat(context["model_spec"])
        with _codegen_model_init_context(), _family_model_config_scope(context.get("module_configs", ())):
            if factory is not None:
                if model_args:
                    raise ValueError("model_factory uses config and context, not additional positional model arguments")
                model = auto_model.construct_family_model(factory, hf_config, context=context)
            else:
                _, model = auto_model._init_model(  # pylint: disable=protected-access
                    cls, None, hf_config, attn_implementation, torch_dtype, is_hf_model,
                    *model_args, **init_kwargs,
                )
                auto_model.attach_build_context(model, context)
                # Stock HF model under force_hf must not inherit the family's module-owned layouts.
                model._hp_force_hf = force_hf  # pylint: disable=protected-access
        _record_source(
            session,
            model,
            hf_config,
            pretrained_model_name_or_path,
            is_hf_model,
        )
        model_builder._apply_pre_sharding_features(  # pylint: disable=protected-access
            peft_config,
            qat_config,
            fp8_config,
        )
        model = _observe_replacements(
            model,
            distributed_setup,
            getattr(distributed_setup, "low_precision_config", None),
            load_base_model,
            session,
        )
        model_builder._tie_model_weights_before_parallelism(model)  # pylint: disable=protected-access
        if freeze_config is not None:
            model_builder._apply_parameter_freezing(  # pylint: disable=protected-access
                model,
                freeze_config,
            )
        model_builder._apply_model_method_replacements(  # pylint: disable=protected-access
            model, distributed_setup, getattr(distributed_setup, "low_precision_config", None),
        )
        _observe_plan(model, mesh, sharding_planner, is_hf_model, session)
        if on_observed is not None:
            on_observed(model)
        else:
            snapshot = _publish_session(session, artifact_dir, result)
            result.snapshot = snapshot
            model._hp_codegen_snapshot = snapshot  # pylint: disable=protected-access
        model.train()
        return model

    return _build_model


@contextmanager
def use_codegen_model_build_overlay(
    session: CodegenBuildSession,
    artifact_dir: Optional[str] = None,
    *,
    defer_publish: bool = False,
) -> Iterator[CodegenModelBuildResult]:
    """Temporarily replace AutoModel's final build step for offline codegen.

    Args:
        session: Build session receiving native observations and emitted artifacts.
        artifact_dir: Optional output directory for generated sources.
        defer_publish: Observe and publish after the configured outer factory returns.
    """
    model_class = auto_model._BaseHyperAutoModelClass  # pylint: disable=protected-access
    original = model_class.__dict__["_build_model"]
    original_device = auto_model._current_device  # pylint: disable=protected-access
    result = CodegenModelBuildResult()
    pending = []

    def _defer(model: Any) -> None:
        """Keep live references only inside this factory observation scope."""
        result.model = model
        pending.append((model, {fqn: module.forward for fqn, module in model.named_modules()}))

    model_class._build_model = classmethod(  # pylint: disable=protected-access
        _codegen_build_model(session, artifact_dir, result, _defer if defer_publish else None)
    )
    auto_model._current_device = _codegen_current_device  # pylint: disable=protected-access
    try:
        yield result
        if pending:
            model, originals = pending.pop()
            if result.model is not model:
                raise RuntimeError("codegen outer factory returned a different model root")
            session.observe_final_forwards(model, originals)
            result.snapshot = _publish_session(session, artifact_dir, result)
    finally:
        pending.clear()
        result.model = None
        model_class._build_model = original  # pylint: disable=protected-access
        auto_model._current_device = original_device  # pylint: disable=protected-access


__all__ = ["CodegenModelBuildResult", "use_codegen_model_build_overlay"]
