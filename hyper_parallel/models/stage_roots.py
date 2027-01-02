# Copyright 2026-2027 Huawei Technologies Co., Ltd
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
"""Give each independently executed model branch its own FSDP tree."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from fnmatch import fnmatchcase
from typing import Any

from torch import nn

from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed._builder.source_shard import _get_default_source_shard_info
from hyper_parallel.distributed.fsdp_plan import prefetch_links
from hyper_parallel.lego.lego_schedule import DECODER
from hyper_parallel.lego.lego_stage import LegoAdapter
from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan
from hyper_parallel.models.registry import resolve_model_adapter


logger = logging.getLogger(__name__)


class _StageRoot(nn.Module):
    """Run one adapter call with the hooks of exactly the modules it owns.

    For example, a visual adapter can call patch embedding and projection
    separately without ever calling the vision tower's own forward.
    """

    def __init__(self, run: Callable):
        super().__init__()
        # A callable module must not register a second subtree under "_run".
        self._run = run.__call__ if isinstance(run, nn.Module) else run

    def forward(self, *args, **kwargs) -> Any:
        """Enter the original model code inside the root's forward hooks."""
        return self._run(*args, **kwargs)


def _module_owners(model, adapter):
    """Validate exclusive subtree declarations before changing any modules."""
    owners = {}
    prefixes = {""}
    names = {DECODER}
    for stage in adapter.stages:
        if not stage.name or stage.name in names:
            raise ValueError(f"Invalid or duplicate stage name: {stage.name!r}")
        names.add(stage.name)
        for path in stage.module_paths:
            if not path or path in owners:
                raise ValueError(f"Invalid or duplicate stage module path: {path!r}")
            try:
                model.get_submodule(path)
            except AttributeError as exc:
                raise ValueError(f"Unknown module path {path!r} for stage {stage.name!r}") from exc
            owners[path] = stage.name
            while "." in path:
                path = path.rpartition(".")[0]
                prefixes.add(path)
    if prefixes.intersection(owners):
        raise ValueError("Stage module paths must not contain one another")
    return owners, prefixes


def _ensure_prefix(root: nn.Module, path: str) -> nn.Module:
    """Create just the ancestors required to preserve a stage's checkpoint names."""
    if not path:
        return root
    for part in path.split("."):
        if not hasattr(root, part):
            root.add_module(part, nn.Module())
        root = root.get_submodule(part)
    return root


def _stage_roots(
    model: nn.Module, adapter: LegoAdapter, decoder_params: tuple[str, ...] = (),
) -> dict[str, _StageRoot]:
    """Keep original leaf modules and FQNs, recreating only shared path prefixes."""
    owners, prefixes = _module_owners(model, adapter)
    roots = {DECODER: _StageRoot(model)}
    roots.update({stage.name: _StageRoot(stage.forward) for stage in adapter.stages})

    for path, module in model.named_modules(remove_duplicate=False):
        if path in prefixes:
            direct = {name for name, _ in module.named_parameters(prefix=path, recurse=False, remove_duplicate=False)}
            if not direct:
                continue
            unassigned = direct.difference(decoder_params)
            if unassigned:
                logger.warning("Using one FSDP root for unassigned parameters: %s", sorted(unassigned))
                return {}
            # FSDP replaces each parameter on unshard/reshard. Share the live
            # registration table so the original forward always reads the current
            # tensor, without including the encoder children in the decoder tree.
            decoder = _ensure_prefix(roots[DECODER], path)
            decoder._parameters = module._parameters
            continue
        parent, _, name = path.rpartition(".")
        if parent in prefixes:
            root = roots[owners.get(path, DECODER)]
            _ensure_prefix(root, parent).add_module(name, module)

    seen = set()
    for root in roots.values():
        parameters = set(root.parameters())
        if not parameters.isdisjoint(seen):
            logger.warning("Using one FSDP root for parameters tied across stages")
            return {}
        seen.update(parameters)
    return roots


def _backward_plan(units, modules, config):
    """Gather frozen units on demand when gradients propagate through their inputs."""
    frozen = {unit.fqn for unit in units if not any(p.requires_grad for p in modules[unit.fqn].parameters())}
    if not frozen or not config.backward_prefetch_depth:
        return units
    # For example, gradients reach the decoder through inserted audio features,
    # but a frozen token embedding has no differentiable inputs or backward hook.
    links = prefetch_links(units, config.forward_prefetch_depth, config.backward_prefetch_depth)
    return tuple(
        replace(unit, backward_prefetch=tuple(name for name in links[unit.fqn][1] if name not in frozen))
        for unit in units
    )


def _assign_child_plans(model, spec, roots, config):
    """Project the full model plan onto the real modules under each root."""
    provider = spec.fsdp_plan or transformer_fsdp_plan
    plan = () if config.wrapper_class else provider(model)
    modules = dict(model.named_modules(remove_duplicate=False))
    remaining = {unit.fqn for unit in plan}
    for root in roots.values():
        # A synthetic parent (e.g. "thinker") never runs a forward itself.
        local = {name for name, module in root.named_modules(remove_duplicate=False) if modules.get(name) is module}
        units = tuple(unit for unit in plan if unit.fqn in local)
        units = _backward_plan(units, modules, config)
        remaining.difference_update(local)
        root._hp_model_adapter_spec = replace(spec, fsdp_plan=lambda _, selected=units: selected)
    if remaining:
        raise ValueError(f"FSDP units must belong to a single stage: {sorted(remaining)}")


def _local_selectors(root, config):
    """A class may be a wrapped unit in one tree and an ordinary child in another."""
    modules = dict(root.named_modules())
    classes = {type(module).__name__ for name, module in modules.items() if name}
    wrappers = [name for name in config.wrapper_class if name in classes]
    if not config.comm_fusion_modules:
        return wrappers, []
    if config.wrapper_class:
        candidates = {name for name, module in modules.items() if type(module).__name__ in wrappers}
    else:
        candidates = {unit.fqn for unit in root._hp_model_adapter_spec.fsdp_plan(root)}
    available = {"root"}
    for name in candidates:
        module = modules[name]
        inner = getattr(module, "_checkpoint_wrapped_module", module)
        available.update((f"fqn:{name}", type(inner).__name__))
    return wrappers, [name for name in config.comm_fusion_modules if name in available]


def _root_configs(config: FSDP2Config, roots: dict[str, _StageRoot]) -> dict[str, FSDP2Config]:
    """Scope global recipe selectors to their roots without hiding invalid names."""
    configs = {}
    for stage, root in roots.items():
        names = {name for name, _ in root.named_parameters(remove_duplicate=False)}
        wrappers, selectors = _local_selectors(root, config)
        replicated = [name for name in config.replicate_params if name in names]
        custom = {pattern: rule for pattern, rule in config.mix_precision.custom_params.items()
                  if any(fnmatchcase(name, pattern) for name in names)}
        configs[stage] = replace(
            config, wrapper_class=wrappers, comm_fusion_modules=selectors,
            comm_fusion=config.comm_fusion or stage == "audio",
            replicate_params=replicated, mix_precision=replace(config.mix_precision, custom_params=custom),
        )
    for field in ("wrapper_class", "comm_fusion_modules", "replicate_params"):
        missing = set(getattr(config, field)).difference(*(getattr(local, field) for local in configs.values()))
        if missing:
            raise ValueError(f"Unmatched FSDP {field} across model roots: {sorted(missing)}")
    missing = set(config.mix_precision.custom_params).difference(
        *(local.mix_precision.custom_params for local in configs.values())
    )
    if missing:
        raise ValueError(f"Unmatched FSDP custom_params across model roots: {sorted(missing)}")
    return configs


def _root_layouts(root, source_shard_info, manager):
    """Keep the whole-model layout for frozen towers omitted by the TP planner."""
    if source_shard_info is None:
        return None
    parameters = dict(root.named_parameters(remove_duplicate=False))
    layouts = {name: source_shard_info[name] for name in parameters if name in source_shard_info}
    if not layouts and manager.mesh_context.tp_size > 1 and not any(p.requires_grad for p in parameters.values()):
        # The full tree fills these entries when it sees a sibling's TP layout.
        # An independently wrapped, completely frozen tree has no such sibling.
        default = _get_default_source_shard_info(manager)
        return {name: (default.placements, default.mesh) for name in parameters}
    return layouts


def wrap_stage_roots(
    model: nn.Module,
    manager: FSDP2Manager,
    source_shard_info: dict | None = None,
    ignored_params: set | None = None,
    placement_factory: Callable | None = None,
) -> bool:
    """Wrap independent stages in place, returning False for a whole-model build.

    Resolve the model plan before the first wrapper changes class names. Each
    manager sees only local children, so even automatic prefetch cannot cross
    a stage boundary. The original model remains the checkpoint and optimizer
    owner. The additional roots are deliberately kept outside its module tree.
    """
    spec = resolve_model_adapter(model)
    if spec is None or spec.lego is None:
        return False
    adapter = spec.lego(model)
    if not adapter.stages or not all(stage.module_paths for stage in adapter.stages):
        return False
    roots = _stage_roots(model, adapter, spec.lego_decoder_params)
    if not roots:
        return False

    _assign_child_plans(model, spec, roots, manager.config)
    configs = _root_configs(manager.config, roots)
    if source_shard_info:
        unknown = source_shard_info.keys() - dict(model.named_parameters(remove_duplicate=False)).keys()
        if unknown:
            raise ValueError(f"Unknown source_shard_info parameters: {sorted(unknown)}")

    for stage, root in roots.items():
        layouts = _root_layouts(root, source_shard_info, manager)
        local_manager = FSDP2Manager(configs[stage], manager.mesh_context, manager.fp32_main_params)
        local_manager.parallelize(root, layouts, ignored_params, placement_factory)
        logger.info("Installed independent FSDP root for %s", stage)

    stages = tuple(replace(stage, forward=roots[stage.name]) for stage in adapter.stages)
    model._hp_lego_adapter = replace(adapter, stages=stages, decoder_forward=roots[DECODER])
    model._hp_fsdp_roots = tuple(roots.values())
    return True
