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
"""fsdp_adapter: FSDP2 construction-time adapter (05 §15.2.4).

Wrap policy, mesh/policy construction, ``fully_shard`` application and
prefetch configuration all happen at model-construction time (not in the
Trainer step runtime); ``FSDP2Manager`` / ``_instantiate_fsdp2`` and the
``parallelize`` signature are unchanged. The source-layout discovery logic
(FQN/DTensor source-shard resolution) merged into
``distributed/_builder/source_shard.py`` (05 row 406).
"""

from __future__ import annotations

import fnmatch
import logging
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import Module as ModuleClass
from torch.nn import Parameter as ParameterClass

from hyper_parallel.components.modules.module_family import collect_family_modules
import hyper_parallel.core.fully_shard.utils as fully_shard_utils
from hyper_parallel import DeviceMesh, HSDPModule, fully_shard
from hyper_parallel.core.fully_shard.hsdp_utils import get_managed_modules_parameters
from hyper_parallel.distributed._builder.source_shard import (
    SourceShardInfoByFQN,  # pylint: disable=unused-import
    SourceShardInfoByParam,  # pylint: disable=unused-import
    _build_managed_source_shard_info,
    _build_source_shard_info_by_param,
    _source_infos_for_fully_shard,
)
from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.models.registry import get_model_adapter
from hyper_parallel.tools.dryrun.simulation import is_device_runtime_simulated

if TYPE_CHECKING:
    from hyper_parallel.distributed.mesh import (
        MeshContext,
    )

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _WrapModuleInfo:
    """One FSDP child unit selected by automatic or adapter policy."""

    fqn: str
    module: ModuleClass


def _is_expert_source_mesh(mesh: DeviceMesh | None) -> bool:
    """Whether a source mesh carries the expert (EP) axis."""
    return mesh is not None and "ep" in (getattr(mesh, "mesh_dim_names", None) or ())


def _get_checkpoint_wrapped_module(module: ModuleClass) -> ModuleClass | None:
    """Return the module directly wrapped by a supported checkpoint wrapper."""
    for attr_name in ("_wrapped_module", "_checkpoint_wrapped_module"):
        wrapped_module = getattr(module, attr_name, None)
        if isinstance(wrapped_module, ModuleClass):
            return wrapped_module
    return None


def _resolve_comm_fusion_units(selectors: list[str], units: list[_WrapModuleInfo]) -> set[str]:
    """Resolve selectors against the final wrapping plan before classes change."""
    if not selectors:
        return set()
    available = {"root": {""}}
    for unit in units:
        inner = _get_checkpoint_wrapped_module(unit.module)
        class_name = type(inner if inner is not None else unit.module).__name__
        if class_name != "root":
            available.setdefault(class_name, set()).add(unit.fqn)
        available[f"fqn:{unit.fqn}"] = {unit.fqn}
    unknown = set(selectors).difference(available)
    if unknown:
        raise ValueError(
            f"comm_fusion_modules matched no FSDP unit for {sorted(unknown)}. "
            f"Available selectors: {sorted(available)}"
        )
    return set().union(*(available[selector] for selector in selectors))


def _resolve_unit_comm_kwargs(base: dict[str, Any], *, selected: bool) -> dict[str, Any]:
    """Enable fusion for a unit while preserving its zero-copy setting."""
    return dict(base, comm_fusion=base["comm_fusion"] or selected)


def _wrap_repeated_blocks(
    blocks: list[tuple[str, ModuleClass]],
    child_fqn: str,
    wrapped_module_ids: set[int],
    wrap_modules: list[_WrapModuleInfo],
) -> None:
    """Register each repeated transformer block under ``child_fqn`` as one FSDP2 unit."""
    for block_name, block in blocks:
        if id(block) in wrapped_module_ids:
            continue
        wrapped_module_ids.add(id(block))
        checkpoint_wrapped = _get_checkpoint_wrapped_module(block)
        if checkpoint_wrapped is not None:
            # The wrapper and its direct child represent one logical
            # transformer block during module-tree traversal.
            wrapped_module_ids.add(id(checkpoint_wrapped))
        wrap_modules.append(
            _WrapModuleInfo(f"{child_fqn}.{block_name}", block)
        )


def _declared_expert_unit_fqns(model, expert_parameters):
    """Find family/native execution units by identity rather than an experts path suffix."""
    expert_module_fqns = set()
    for boundary in collect_family_modules(model):
        parameters = set(boundary.module.parameters())
        if parameters and parameters <= expert_parameters:
            expert_module_fqns.add(boundary.fqns[0])
    for fqn, module in model.named_modules():
        binding = getattr(module, "_hp_parallel_binding", None)
        if binding is not None and binding.ep_context is not None:
            expert_module_fqns.add(fqn)
    expert_module_fqns.discard("")
    return expert_module_fqns


class FSDP2Manager:
    """Configure and apply nested FSDP2 wrapping for a dual-mode model."""

    def __init__(
        self,
        config: FSDP2Config,
        mesh_context: MeshContext,
        fp32_main_params: bool = False,
    ) -> None:
        """Initialize the manager from resolved YAML config and runtime mesh.

        Args:
            config: Resolved top-level ``fsdp_config``.
            mesh_context: Runtime topology containing the shared world mesh.
            fp32_main_params: Whether FSDP writes reduced gradients to
                ``main_grad`` for the fp32 main-parameter optimizer wrapper.
        """
        self.config = config
        self.mesh_context = mesh_context
        self.fp32_main_params = fp32_main_params
        self._mp_policy: fully_shard_utils.MixedPrecisionPolicy | None = None


    def _resolve_replicate_params(
        self,
        model: ModuleClass,
    ) -> set[ParameterClass] | None:
        """Resolve configured replicate-parameter FQNs on the final model."""
        if not self.config.replicate_params:
            return None

        parameters_by_fqn = dict(model.named_parameters(remove_duplicate=False))
        replicate_params = set()
        for parameter_fqn in self.config.replicate_params:
            parameter = parameters_by_fqn.get(parameter_fqn)
            if parameter is None:
                raise ValueError(
                    "replicate_params contains unknown parameter FQN: "
                    f"{parameter_fqn}"
                )
            replicate_params.add(parameter)
        return replicate_params

    def _build_expert_fsdp_mesh(self) -> DeviceMesh:
        """Select the expert FSDP child mesh."""
        expert_mesh = self.mesh_context.fsdp_moe_mesh
        if expert_mesh is None:
            raise ValueError("Expert FSDP units require MeshContext.fsdp_moe_mesh")
        if "edp_replicate" in (expert_mesh.mesh_dim_names or ()):
            return expert_mesh[("edp_replicate", "edp_shard")]
        return expert_mesh["edp_shard"]

    def _build_dense_fsdp_mesh(self) -> DeviceMesh | None:
        """Select the prebuilt dense FSDP child mesh when available."""
        dense_mesh = self.mesh_context.fsdp_non_moe_mesh
        if dense_mesh is None:
            return None
        if self.mesh_context.dp_replicate_size > 1:
            return dense_mesh[("fsdp_replicate", "fsdp_shard")]
        return dense_mesh["fsdp_shard"]

    def _build_compatibility_fsdp_mesh(self) -> DeviceMesh:
        """Build an FSDP mesh from the combined world mesh."""
        world_mesh = self.mesh_context.device_mesh
        if world_mesh is None:
            raise ValueError("FSDP2 requires MeshContext.fsdp_non_moe_mesh")
        mesh_dim_names = world_mesh.mesh_dim_names
        if mesh_dim_names is None:
            raise ValueError("FSDP2 requires named DeviceMesh dimensions")
        shard_dim_names = tuple(
            dim_name for dim_name in ("dp_shard", "cp") if dim_name in mesh_dim_names
        )
        if not shard_dim_names:
            raise ValueError("FSDP2 requires a dp_shard or cp dimension in the world mesh")
        shard_mesh = (
            world_mesh[shard_dim_names[0]]
            if len(shard_dim_names) == 1
            else world_mesh[shard_dim_names].flatten("fsdp_shard")
        )
        if "dp_replicate" not in mesh_dim_names:
            return shard_mesh
        return DeviceMesh.concatenate([world_mesh["dp_replicate"], shard_mesh])

    def _build_fsdp_actual_mesh(self, expert: bool = False) -> DeviceMesh:
        """Select the prebuilt dense or expert FSDP child mesh."""
        if expert:
            return self._build_expert_fsdp_mesh()
        dense_mesh = self._build_dense_fsdp_mesh()
        if dense_mesh is not None:
            return dense_mesh
        return self._build_compatibility_fsdp_mesh()

    def _fsdp_mesh_for_domain(self, domain: str) -> DeviceMesh:
        """Select the storage mesh for one homogeneous FSDP unit."""
        if domain == "vocab":
            mesh = getattr(self.mesh_context, "vfsdp_mesh", None)
            if mesh is None:
                raise ValueError("Vocabulary FSDP units require MeshContext.vfsdp_mesh")
            return mesh
        return self._build_fsdp_actual_mesh(domain == "expert")

    def parameter_mesh_bindings(
        self, model: ModuleClass, source_shard_info: SourceShardInfoByFQN | None,
        ignored_params: set[ParameterClass] | None = None,
    ) -> dict[ParameterClass, DeviceMesh]:
        """Resolve unit-owned parameter meshes without installing FSDP hooks.

        Args:
            model: Final model before graph capture or eager wrapping.
            source_shard_info: The planner's non-FSDP parameter placements.
            ignored_params: Parameters managed outside FSDP.

        The same managed-parameter selector runs inside-out in both paths.
        Claimed identities model the initialized inner units, including tied
        aliases; nearest-parent ownership alone would not match fully_shard.
        """
        return {
            param: mesh
            for mesh, params in self.parameter_mesh_units(model, source_shard_info, ignored_params)
            for param in params
        }

    def parameter_mesh_units(
        self, model: ModuleClass, source_shard_info: SourceShardInfoByFQN | None,
        ignored_params: set[ParameterClass] | None = None,
    ) -> Iterator[tuple[DeviceMesh, list[ParameterClass]]]:
        """Yield each fully_shard unit's mesh and ordered parameters before flattening bindings."""
        metadata = _build_source_shard_info_by_param(self, model, source_shard_info)
        units = self._find_wrap_modules(model, metadata)
        units = sorted(units, key=lambda unit: unit.fqn.count("."), reverse=True)
        claimed = set(ignored_params or ())
        for unit in [*units, _WrapModuleInfo("", model)]:
            parameters = get_managed_modules_parameters((unit.module,), claimed)
            source = _build_managed_source_shard_info(self, unit.module, metadata, claimed)
            domain = self._source_domain(unit.module, unit.fqn, source)
            mesh = self._fsdp_mesh_for_domain(domain)
            claimed.update(parameters)
            yield mesh, parameters

    def mixed_precision_bindings(
        self, model: ModuleClass, source_shard_info: SourceShardInfoByFQN | None,
    ) -> tuple[fully_shard_utils.MixedPrecisionPolicy, tuple[ModuleClass, ...]]:
        """Return the eager dtype policy and its module boundaries without installing hooks."""
        metadata = _build_source_shard_info_by_param(self, model, source_shard_info)
        units = self._find_wrap_modules(model, metadata)
        modules = tuple(dict.fromkeys([model, *(unit.module for unit in units)]))
        return self._resolve_model_precision_policy(model), modules

    def _resolve_model_precision_policy(self, model: ModuleClass) -> fully_shard_utils.MixedPrecisionPolicy:
        """Bind overrides before parameter identities can change."""
        custom = None
        if self.config.mix_precision.custom_params:
            custom = self._resolve_custom_params(dict(model.named_parameters(remove_duplicate=False)))
        return self._build_mixed_precision_policy(custom)

    def _resolve_custom_params(
        self, parameters_by_fqn: Mapping[str, ParameterClass]
    ) -> dict[ParameterClass, dict[str, Any]]:
        """Resolve configured names and patterns against the supplied parameter mapping."""
        custom_params = {}
        for parameter_fqn, custom_dtypes in self.config.mix_precision.custom_params.items():
            matched_fqns = [parameter_fqn] if parameter_fqn in parameters_by_fqn else [
                fqn for fqn in parameters_by_fqn if fnmatch.fnmatchcase(fqn, parameter_fqn)
            ]
            if not matched_fqns:
                raise ValueError(f"mix_precision.custom_params matches no parameter: {parameter_fqn}")
            for matched_fqn in matched_fqns:
                parameter = parameters_by_fqn[matched_fqn]
                if parameter in custom_params and custom_params[parameter] != custom_dtypes:
                    raise ValueError(f"mix_precision.custom_params has conflicting overrides for {matched_fqn}")
                custom_params[parameter] = dict(custom_dtypes)
        return custom_params

    def _build_mixed_precision_policy(
        self, custom_params: Mapping[ParameterClass, Mapping[str, Any]] | None = None
    ) -> fully_shard_utils.MixedPrecisionPolicy:
        """Build or reuse the shared precision policy for the current model."""
        if custom_params is None and self._mp_policy is not None:
            return self._mp_policy
        mix_precision = self.config.mix_precision
        dtype_by_name = {
            None: None,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        custom_dtype_overrides = {}
        for parameter, custom_dtypes in (custom_params or {}).items():
            resolved_dtypes = {}
            for policy_field, dtype_name in custom_dtypes.items():
                if dtype_name not in dtype_by_name:
                    raise ValueError(f"Unsupported mix_precision.custom_params dtype: {dtype_name!r}")
                resolved_dtypes[policy_field] = dtype_by_name[dtype_name]
            custom_dtype_overrides[parameter] = resolved_dtypes
        self._mp_policy = fully_shard_utils.MixedPrecisionPolicy(
            param_dtype=dtype_by_name[mix_precision.param_dtype],
            reduce_dtype=dtype_by_name[mix_precision.reduce_dtype],
            output_dtype=dtype_by_name[mix_precision.output_dtype],
            cast_forward_inputs=mix_precision.cast_forward_inputs,
            apply_grad_on_fp32_main_grad=self.fp32_main_params,
            custom_params=custom_dtype_overrides or None,
        )
        return self._mp_policy

    def _build_offload_policy(self) -> fully_shard_utils.OffloadPolicy:
        """Return CPU offload when enabled, otherwise the default no-offload policy."""
        if not self.config.enable_offload:
            return fully_shard_utils.OffloadPolicy()
        return fully_shard_utils.CPUOffloadPolicy()

    def _build_fully_shard_kwargs(
        self,
        fsdp_mesh: DeviceMesh,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build child and root kwargs with the same configured reshard policy."""
        mp_policy = self._build_mixed_precision_policy()
        offload_policy = self._build_offload_policy()

        fsdp_sublayer_kwargs = {
            "mesh": fsdp_mesh,
            "reshard_after_forward": self.config.reshard_after_forward,
            "mp_policy": mp_policy,
            "offload_policy": offload_policy,
            "comm_fusion": self.config.comm_fusion,
            "comm_fusion_zero_copy": self.config.comm_fusion_zero_copy,
        }
        fsdp_root_kwargs = fsdp_sublayer_kwargs.copy()
        return fsdp_sublayer_kwargs, fsdp_root_kwargs

    @staticmethod
    def _find_transformer_block_modules(
        model: ModuleClass,
        excluded_subtree_module_fqns: set[str] | None = None,
    ) -> tuple[list[_WrapModuleInfo], set[int]]:
        """Find transformer blocks under HF gradient-checkpointing containers.

        Args:
            model: Root model to inspect.
            excluded_subtree_module_fqns: Roots declared by a model adapter as
                non-decoder branches or self-contained FSDP units. Automatic
                decoder discovery skips these roots and their descendants.
        """
        wrap_modules = []
        wrapped_module_ids = set()
        excluded_subtree_module_fqns = excluded_subtree_module_fqns or set()

        def is_inside_declared_subtree(module_fqn: str) -> bool:
            """Whether one module is inside an automatic-discovery exclusion.

            Args:
                module_fqn: Fully qualified name of the module.
            """
            return any(
                module_fqn == declared_fqn
                or module_fqn.startswith(f"{declared_fqn}.")
                for declared_fqn in excluded_subtree_module_fqns
            )

        for container_fqn, container in model.named_modules():
            if container_fqn and is_inside_declared_subtree(container_fqn):
                continue
            if id(container) in wrapped_module_ids:
                continue
            if not hasattr(container, "gradient_checkpointing"):
                continue
            for child_name, child in container.named_children():
                child_fqn = f"{container_fqn}.{child_name}" if container_fqn else child_name
                if is_inside_declared_subtree(child_fqn):
                    continue
                blocks = list(child.named_children())
                if not blocks:
                    continue
                _wrap_repeated_blocks(
                    blocks, child_fqn, wrapped_module_ids, wrap_modules
                )
        return wrap_modules, wrapped_module_ids

    def _find_expert_wrap_modules(
        self,
        model: ModuleClass,
        metadata_by_parameter: SourceShardInfoByParam | None,
        wrapped_module_ids: set[int],
    ) -> list[_WrapModuleInfo]:
        """Find nested expert containers whose parameters use the expert mesh."""
        if metadata_by_parameter is None or self.mesh_context.fsdp_moe_mesh is None:
            return []
        expert_parameters = {
            parameter
            for parameter, source_shard_info in metadata_by_parameter.items()
            if _is_expert_source_mesh(source_shard_info.mesh)
        }
        expert_module_fqns = {
            parameter_fqn.split(".experts.", 1)[0] + ".experts"
            for parameter_fqn, parameter in model.named_parameters(remove_duplicate=False)
            if parameter in expert_parameters and ".experts." in parameter_fqn
        }
        expert_module_fqns.update(_declared_expert_unit_fqns(model, expert_parameters))
        expert_module_fqns.discard("")
        module_by_fqn = dict(model.named_modules())
        expert_wrap_modules = []
        for expert_module_fqn in sorted(expert_module_fqns):
            expert_module = module_by_fqn.get(expert_module_fqn)
            if expert_module is None or id(expert_module) in wrapped_module_ids:
                continue
            wrapped_module_ids.add(id(expert_module))
            expert_wrap_modules.append(
                _WrapModuleInfo(expert_module_fqn, expert_module)
            )
        return expert_wrap_modules

    @staticmethod
    def _get_model_adapter_spec(model: ModuleClass) -> Any | None:
        """Resolve a model adapter from the final model configuration."""
        if hasattr(model, "_hp_model_adapter_spec"):
            return model._hp_model_adapter_spec  # pylint: disable=protected-access
        config = getattr(model, "config", None)
        if config is None:
            return None
        identities = (
            getattr(config, "model_type", ""),
            *((getattr(config, "architectures", None) or [])[:1]),
        )
        for identity in identities:
            if identity:
                adapter_spec = get_model_adapter(identity)
                if adapter_spec is not None:
                    return adapter_spec
        return None

    @classmethod
    def _find_adapter_declared_wrap_modules(
        cls,
        model: ModuleClass,
    ) -> list[_WrapModuleInfo]:
        """Resolve adapter-declared FSDP units outside HF decoder containers.

        ``ModelAdapterSpec.fsdp_wrap_modules`` keeps architecture-specific
        execution boundaries on the family adapter side. It receives the
        finalized model and returns exact root-relative module FQNs.

        Args:
            model: Root model being wrapped.

        Returns:
            Additional FSDP child units selected by model declarations.

        Raises:
            ValueError: If a declaration has an invalid type, targets no
                module in the model tree, or aliases the same module twice.
        """
        adapter_spec = cls._get_model_adapter_spec(model)
        if adapter_spec is None or adapter_spec.fsdp_wrap_modules is None:
            return []

        declared_fqns = adapter_spec.fsdp_wrap_modules(model)
        if isinstance(declared_fqns, str) or not isinstance(declared_fqns, Sequence):
            raise ValueError(
                "ModelAdapterSpec.fsdp_wrap_modules must return a sequence of exact module FQNs"
            )
        module_by_fqn = dict(model.named_modules())
        declared_wrap_modules = []
        wrapped_module_ids = set()
        for module_fqn in declared_fqns:
            if not isinstance(module_fqn, str) or not module_fqn:
                raise ValueError(
                    "ModelAdapterSpec.fsdp_wrap_modules entries must be non-empty strings"
                )
            wrap_module = module_by_fqn.get(module_fqn)
            if wrap_module is None:
                raise ValueError(
                    "ModelAdapterSpec.fsdp_wrap_modules declared an unknown module: "
                    f"{module_fqn}"
                )
            if id(wrap_module) in wrapped_module_ids:
                raise ValueError(
                    "ModelAdapterSpec.fsdp_wrap_modules aliases one module more than once: "
                    f"{module_fqn}"
                )
            wrapped_module_ids.add(id(wrap_module))
            declared_wrap_modules.append(_WrapModuleInfo(module_fqn, wrap_module))
        return declared_wrap_modules

    @classmethod
    def _find_adapter_excluded_subtrees(cls, model: ModuleClass) -> set[str]:
        """Resolve model branches excluded from automatic decoder discovery."""
        adapter_spec = cls._get_model_adapter_spec(model)
        excluded_subtrees_provider = getattr(adapter_spec, "fsdp_excluded_subtrees", None)
        if excluded_subtrees_provider is None:
            return set()
        if not callable(excluded_subtrees_provider):
            raise ValueError("ModelAdapterSpec.fsdp_excluded_subtrees must be callable")
        excluded_fqns = excluded_subtrees_provider(model)  # pylint: disable=not-callable
        if isinstance(excluded_fqns, str) or not isinstance(excluded_fqns, Sequence):
            raise ValueError(
                "ModelAdapterSpec.fsdp_excluded_subtrees must return a sequence of exact module FQNs"
            )
        module_by_fqn = dict(model.named_modules())
        for module_fqn in excluded_fqns:
            if not isinstance(module_fqn, str) or not module_fqn:
                raise ValueError(
                    "ModelAdapterSpec.fsdp_excluded_subtrees entries must be non-empty strings"
                )
            if module_fqn not in module_by_fqn:
                raise ValueError(
                    "ModelAdapterSpec.fsdp_excluded_subtrees declared an unknown module: "
                    f"{module_fqn}"
                )
        return set(excluded_fqns)

    def _find_class_wrap_modules(self, model: ModuleClass) -> list[_WrapModuleInfo]:
        """Select explicit classes, retaining checkpoint wrappers as the units."""
        requested = set(self.config.wrapper_class)
        matched = set()
        selected = []
        seen = set()
        aliases = defaultdict(list)
        for name, parameter in model.named_parameters(remove_duplicate=False):
            aliases[parameter].append(name)
        for fqn, module in model.named_modules():
            if not fqn or id(module) in seen:
                continue
            underlying = _get_checkpoint_wrapped_module(module)
            candidate = underlying if underlying is not None else module
            class_name = type(candidate).__name__
            if class_name not in requested:
                continue
            matched.add(class_name)
            parameters = list(module.parameters())
            if not parameters:
                raise ValueError(f"wrapper_class selected a parameterless module: {fqn}")
            if any(not name.startswith(f"{fqn}.") for param in parameters for name in aliases[param]):
                raise ValueError(f"wrapper_class module shares parameters outside its subtree: {fqn}")
            selected.append(_WrapModuleInfo(fqn, module))
            seen.add(id(module))
            seen.add(id(candidate))
        if requested - matched:
            raise ValueError(f"wrapper_class matched no child module for: {sorted(requested - matched)}")
        return selected

    def _find_wrap_modules(
        self,
        model: ModuleClass,
        metadata_by_parameter: SourceShardInfoByParam | None = None,
    ) -> list[_WrapModuleInfo]:
        """Find automatic decoder/expert units and adapter-declared units."""
        if self.config.wrapper_class:
            wrap_modules = self._find_class_wrap_modules(model)
            wrapped_module_ids = {id(unit.module) for unit in wrap_modules}
        else:
            declared_wrap_modules = self._find_adapter_declared_wrap_modules(model)
            if declared_wrap_modules:
                logger.info(
                    "Adapter-declared FSDP child units: %s",
                    [wrap_module.fqn for wrap_module in declared_wrap_modules],
                )
            excluded_subtree_module_fqns = {
                wrap_module.fqn for wrap_module in declared_wrap_modules
            }
            excluded_subtree_module_fqns.update(
                self._find_adapter_excluded_subtrees(model)
            )
            wrap_modules, wrapped_module_ids = self._find_transformer_block_modules(
                model,
                excluded_subtree_module_fqns=excluded_subtree_module_fqns,
            )
            wrapped_module_ids.update(
                id(wrap_module.module) for wrap_module in declared_wrap_modules
            )
            wrap_modules.extend(declared_wrap_modules)
        wrap_modules.extend(
            self._find_expert_wrap_modules(
                model,
                metadata_by_parameter,
                wrapped_module_ids,
            )
        )
        if not wrap_modules:
            raise ValueError(
                "wrap_policy='transformer_block' found no decoder, expert, or "
                "adapter-declared FSDP child unit"
            )
        return wrap_modules

    @staticmethod
    def _resolve_parameter_owners(
        model: ModuleClass,
        wrap_modules: list[_WrapModuleInfo],
    ) -> dict[ParameterClass, ModuleClass]:
        """Assign each parameter to its deepest common FSDP wrap module."""
        aliases_by_parameter: dict[ParameterClass, list[str]] = defaultdict(list)
        for parameter_fqn, parameter in model.named_parameters(remove_duplicate=False):
            aliases_by_parameter[parameter].append(parameter_fqn)

        owner_by_parameter = {}
        for parameter, parameter_fqns in aliases_by_parameter.items():
            common_wrap_modules = []
            for wrap_module in wrap_modules:
                module_fqn_prefix = f"{wrap_module.fqn}."
                if all(parameter_fqn.startswith(module_fqn_prefix) for parameter_fqn in parameter_fqns):
                    common_wrap_modules.append(wrap_module)
            if common_wrap_modules:
                owner_by_parameter[parameter] = max(
                    common_wrap_modules,
                    key=lambda wrap_module: wrap_module.fqn.count("."),
                ).module
            else:
                owner_by_parameter[parameter] = model
        return owner_by_parameter


    def _source_domain(
        self, owner: ModuleClass, fqn: str, metadata: SourceShardInfoByParam | None,
    ) -> str:
        """Require one source domain for the parameters managed by an FSDP unit."""
        if not metadata:
            return "dense"
        domains = {}
        for parameter, source in metadata.items():
            axes = source.mesh.mesh_dim_names if source.mesh is not None else ()
            if "vp" in (axes or ()):
                domains[parameter] = "vocab"
            elif _is_expert_source_mesh(source.mesh):
                domains[parameter] = "expert"
            else:
                domains[parameter] = "dense"
        unique = set(domains.values())
        domain = next(iter(unique)) if len(unique) == 1 else None
        if domain == "dense" or (
                fqn and (domain == "vocab" or (domain == "expert" and self.mesh_context.fsdp_moe_mesh is not None))):
            return domain
        description = {
            f"{fqn}.{name}" if fqn else name: domains[parameter]
            for name, parameter in owner.named_parameters() if parameter in domains
        }
        if domain is None:
            raise ValueError(f"FSDP unit {fqn or '<root>'} mixes parameter source domains: {description}")
        if not fqn:
            raise ValueError(f"{domain} parameters require a dedicated nested FSDP unit: {description}")
        raise ValueError(f"Expert FSDP unit {fqn} requires MeshContext.fsdp_moe_mesh: {description}")


    @staticmethod
    def _build_managed_replicate_params(
        owner: ModuleClass,
        owner_by_parameter: Mapping[ParameterClass, ModuleClass],
        replicate_params: set[ParameterClass] | None,
        ignored_params: set[ParameterClass] | None = None,
    ) -> set[ParameterClass] | None:
        """Select configured replicate parameters owned by one FSDP module."""
        if replicate_params is None:
            return None
        ignored_params = ignored_params or set()
        return {
            parameter
            for parameter in replicate_params
            if owner_by_parameter.get(parameter) is owner and parameter not in ignored_params
        }

    def _configure_source_layout_gradient_scaling(
        self,
        hsdp_module: HSDPModule,
        managed_source_shard_info: SourceShardInfoByParam | None,
    ) -> bool:
        """Restore global-mean gradients for one source-layout FSDP unit.

        Master defaults every ``fully_shard`` unit to AVG reduction, so units
        with source-layout metadata explicitly select SUM. The token-weighted
        backward loss is scaled by the FSDP data domain (DP x CP), so a
        source-layout SUM-reduced unit must apply its inverse exactly once.
        With loss parallelism, TP ranks hold shards or partial contributions
        to one logical loss and TP is not another averaging axis. Without loss
        parallelism, logits and the loss are replicated over TP, so the SUM
        path also accumulates ``tp_size`` identical loss replicas and must
        divide by TP. EP is excluded because expert ranks own different
        parameters.

        Returns:
            Whether a gradient scaling factor was configured for the unit.
        """
        if not managed_source_shard_info:
            return False
        hsdp_module.set_reduce_op_type("sum", recurse=False)

        tp_loss_replica_size = (
            1 if self.mesh_context.loss_parallel else self.mesh_context.tp_size
        )
        source_gradient_domain_size = (
            self.mesh_context.dp_size
            * self.mesh_context.cp_size
            * tp_loss_replica_size
        )
        if source_gradient_domain_size <= 1:
            return False
        hsdp_module.set_gradient_scaling_factor(1.0 / source_gradient_domain_size)
        return True

    def _configure_prefetch(self, hsdp_modules: list[HSDPModule]) -> None:
        """Configure forward and backward prefetch targets by list depth."""
        for module_index, hsdp_module in enumerate(hsdp_modules):
            forward_end = module_index + self.config.forward_prefetch_depth + 1
            hsdp_module.set_modules_to_forward_prefetch(
                hsdp_modules[module_index + 1:forward_end]
            )

            backward_start = max(
                0, module_index - self.config.backward_prefetch_depth
            )
            hsdp_module.set_modules_to_backward_prefetch(
                list(reversed(hsdp_modules[backward_start:module_index]))
            )

    def _order_wrap_modules(
        self,
        model: ModuleClass,
        wrap_modules: list[_WrapModuleInfo],
    ) -> list[_WrapModuleInfo]:
        """Order FSDP units by adapter execution order or module traversal."""
        module_order = {
            id(module): module_index
            for module_index, (_, module) in enumerate(model.named_modules())
        }
        default_order = sorted(
            wrap_modules,
            key=lambda wrap_module: module_order.get(id(wrap_module.module), len(module_order)),
        )
        adapter_spec = self._get_model_adapter_spec(model)
        execution_order_provider = getattr(adapter_spec, "fsdp_execution_order", None)
        if execution_order_provider is None:
            return default_order
        if not callable(execution_order_provider):
            raise ValueError("ModelAdapterSpec.fsdp_execution_order must be callable")

        wrap_module_by_fqn = {
            wrap_module.fqn: wrap_module for wrap_module in wrap_modules
        }
        execution_fqns = execution_order_provider(  # pylint: disable=not-callable
            model,
            tuple(wrap_module.fqn for wrap_module in default_order),
        )
        if isinstance(execution_fqns, str) or not isinstance(execution_fqns, Sequence):
            raise ValueError(
                "ModelAdapterSpec.fsdp_execution_order must return a sequence of module FQNs"
            )
        if any(not isinstance(module_fqn, str) for module_fqn in execution_fqns):
            raise ValueError(
                "ModelAdapterSpec.fsdp_execution_order entries must be module FQN strings"
            )
        if (
            len(execution_fqns) != len(wrap_module_by_fqn)
            or len(set(execution_fqns)) != len(execution_fqns)
            or set(execution_fqns) != set(wrap_module_by_fqn)
        ):
            raise ValueError(
                "ModelAdapterSpec.fsdp_execution_order must return every selected FSDP "
                "child-unit FQN exactly once"
            )
        logger.info("Adapter-declared FSDP execution order: %s", list(execution_fqns))
        return [wrap_module_by_fqn[module_fqn] for module_fqn in execution_fqns]

    def _parallelize_child_units(
        self,
        wrap_modules: list[_WrapModuleInfo],
        owner_by_parameter,
        metadata_by_parameter,
        replicate_params,
        dense_fsdp_kwargs: dict[str, Any],
        ignored_params: set[ParameterClass] | None = None,
        placement_factory: Callable | None = None,
        fusion_units: set[str] | None = None,
    ) -> int:
        """Apply FSDP to child units and return the gradient-scaled count."""
        gradient_scaled_units = 0
        wrapping_order = sorted(
            wrap_modules, key=lambda wrap_module: wrap_module.fqn.count("."), reverse=True
        )
        for wrap_module in wrapping_order:
            managed_source_info = _build_managed_source_shard_info(
                self,
                wrap_module.module,
                metadata_by_parameter,
                ignored_params,
            )
            fsdp_sublayer_kwargs = dense_fsdp_kwargs
            domain = self._source_domain(wrap_module.module, wrap_module.fqn, managed_source_info)
            if domain != "dense":
                fsdp_sublayer_kwargs, _ = self._build_fully_shard_kwargs(self._fsdp_mesh_for_domain(domain))
            if placement_factory is not None:
                fsdp_sublayer_kwargs = dict(fsdp_sublayer_kwargs, shard_placement_fn=placement_factory(
                    wrap_module.module, fsdp_sublayer_kwargs["mesh"].size(-1),
                ))
            if fusion_units:
                fsdp_sublayer_kwargs = _resolve_unit_comm_kwargs(
                    fsdp_sublayer_kwargs, selected=wrap_module.fqn in fusion_units,
                )
            fully_shard(  # pylint: disable=unexpected-keyword-arg
                wrap_module.module,
                source_shard_infos=_source_infos_for_fully_shard(managed_source_info),
                replicate_params=self._build_managed_replicate_params(
                    wrap_module.module, owner_by_parameter, replicate_params, ignored_params
                ),
                ignored_params=ignored_params,
                **fsdp_sublayer_kwargs,
            )
            if self._configure_source_layout_gradient_scaling(wrap_module.module, managed_source_info):
                gradient_scaled_units += 1
        return gradient_scaled_units

    def _parallelize_root(
        self,
        model: ModuleClass,
        owner_by_parameter,
        metadata_by_parameter,
        replicate_params,
        dense_root_kwargs: dict[str, Any],
        ignored_params: set[ParameterClass] | None = None,
        placement_factory: Callable | None = None,
        fusion_selected: bool = False,
    ) -> int:
        """Apply root FSDP and report whether gradient scaling was configured."""
        root_source_info = _build_managed_source_shard_info(
            self,
            model,
            metadata_by_parameter,
            ignored_params,
        )
        self._source_domain(model, "", root_source_info)
        if placement_factory is not None:
            dense_root_kwargs = dict(dense_root_kwargs, shard_placement_fn=placement_factory(
                model, dense_root_kwargs["mesh"].size(-1),
            ))
        if fusion_selected:
            dense_root_kwargs = _resolve_unit_comm_kwargs(dense_root_kwargs, selected=True)
        fully_shard(  # pylint: disable=unexpected-keyword-arg
            model,
            source_shard_infos=_source_infos_for_fully_shard(root_source_info),
            replicate_params=self._build_managed_replicate_params(
                model, owner_by_parameter, replicate_params, ignored_params
            ),
            ignored_params=ignored_params,
            **dense_root_kwargs,
        )
        return int(self._configure_source_layout_gradient_scaling(model, root_source_info))

    def _log_gradient_scaling(self, gradient_scaled_units: int) -> None:
        """Log the source-layout gradient scaling applied to FSDP units."""
        if not gradient_scaled_units:
            return
        domain_size = (
            self.mesh_context.dp_size
            * self.mesh_context.cp_size
            * (1 if self.mesh_context.loss_parallel else self.mesh_context.tp_size)
        )
        logger.info(
            "Applied source-layout SUM gradient scaling: dp_size=%d, cp_size=%d, tp_size=%d, "
            "source_gradient_domain_size=%d, factor=%s, units=%d",
            self.mesh_context.dp_size,
            self.mesh_context.cp_size,
            self.mesh_context.tp_size,
            domain_size,
            1.0 / domain_size,
            gradient_scaled_units,
        )

    def parallelize(
        self,
        model: ModuleClass,
        source_shard_info: SourceShardInfoByFQN | None = None,
        ignored_params: set[ParameterClass] | None = None,
        placement_factory: Callable | None = None,
    ) -> ModuleClass:
        """Apply configured child FSDP units, root FSDP, and prefetch links.

        Args:
            model: Model to wrap in place.
            source_shard_info: FQN-keyed source-layout metadata returned by
                ``apply_sharding_plan``. The manager resolves parameter
                identities before applying nested FSDP units.
            placement_factory: Optional factory receiving each unit and its shard
                world size, returning a parameter placement callback.

        Returns:
            The model enhanced with the HyperParallel HSDPModule interface.

        Raises:
            ValueError: If TP is enabled without FQN metadata or configured
                parameter FQNs cannot be resolved.
        """
        self._mp_policy = None
        metadata_by_parameter = _build_source_shard_info_by_param(
            self,
            model,
            source_shard_info,
        )
        replicate_params = self._resolve_replicate_params(model)
        self._resolve_model_precision_policy(model)

        wrap_modules = self._find_wrap_modules(model, metadata_by_parameter)
        fusion_units = _resolve_comm_fusion_units(self.config.comm_fusion_modules, wrap_modules)
        reduce_comm_interval = self.config.reduce_comm_interval
        if (fusion_units or reduce_comm_interval is not None) and is_device_runtime_simulated():
            raise ValueError("FSDP comm_fusion_modules and reduce_comm_interval require eager device execution")
        owner_by_parameter = self._resolve_parameter_owners(model, wrap_modules)
        dense_fsdp_kwargs, dense_root_kwargs = self._build_fully_shard_kwargs(
            self._build_fsdp_actual_mesh()
        )

        gradient_scaled_units = self._parallelize_child_units(
            wrap_modules,
            owner_by_parameter,
            metadata_by_parameter,
            replicate_params,
            dense_fsdp_kwargs,
            ignored_params,
            placement_factory,
            fusion_units,
        )
        gradient_scaled_units += self._parallelize_root(
            model,
            owner_by_parameter,
            metadata_by_parameter,
            replicate_params,
            dense_root_kwargs,
            ignored_params,
            placement_factory,
            fusion_selected="" in fusion_units,
        )
        if reduce_comm_interval is not None:
            model.set_reduce_comm_interval(reduce_comm_interval)
        self._log_gradient_scaling(gradient_scaled_units)
        ordered_wrap_modules = self._order_wrap_modules(model, wrap_modules)
        self._configure_prefetch(
            [wrap_module.module for wrap_module in ordered_wrap_modules]
        )
        logger.info(
            "Applied FSDP2 to %d child units and the root module",
            len(wrap_modules),
        )
        return model


def _instantiate_fsdp2(
    *,
    config: Any,
    mesh_context: MeshContext,
    fp32_main_params: bool = False,
) -> FSDP2Manager | None:
    """Create an FSDP2 manager for the resolved strategy config."""
    if config is None:
        return None
    if isinstance(config, FSDP2Config):
        return FSDP2Manager(
            config=config,
            mesh_context=mesh_context,
            fp32_main_params=fp32_main_params,
        )
    raise ValueError(f"FSDP2Manager requires FSDP2Config, got {type(config).__name__}")


def _apply_fsdp2(
    model: ModuleClass,
    fsdp2_manager: Any,
    source_shard_info: Any,
    ignored_params: set[ParameterClass] | None = None,
    placement_factory: Callable | None = None,
) -> ModuleClass:
    """Apply FSDP2; Torch scheduler hooks remain outside Dynamo by design.

    Moved from ``_transformers/infrastructure.py`` (05 §15.2.1) so the FSDP
    application step lives with ``FSDP2Manager.parallelize``.
    """
    if fsdp2_manager is None:
        return model
    if not isinstance(fsdp2_manager, FSDP2Manager):
        logger.warning("fsdp2_manager is not an FSDP2Manager instance")
        return model
    model = fsdp2_manager.parallelize(
        model,
        source_shard_info=source_shard_info,
        ignored_params=ignored_params,
        placement_factory=placement_factory,
    )
    logger.info("FSDP2 wrap applied")
    return model
