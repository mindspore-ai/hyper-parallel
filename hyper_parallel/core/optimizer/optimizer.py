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

"""Base distributed optimizer and chain optimizer composition."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, List, Optional

import torch
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    _get_fqns,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)

from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from hyper_parallel.core.optimizer.parameter_views import OptimizerParameterViews
from hyper_parallel.core.optimizer.sharding_category import ShardAssignment, group_parameters_for_hsdp
from hyper_parallel.core.optimizer.swap_optimizer import is_swap_optimizer
from hyper_parallel.core.optimizer.swap_optimizer_base import _restore_dtensor_metadata
from hyper_parallel.core.optimizer.utils import _install_logger_methods

_install_logger_methods()


MIXED_PRECISION_OPTIMIZER_STATE_KEY = "_mixed_precision_optimizer"
FP32_MAIN_PARAM_STATE_KEY = "fp32_from_fp16_params"
LAZY_STATE_PREFIX = "_hp_lazy_state."

DEFER_REPLICA_PLANNING = ContextVar("defer_replica_planning", default=False)


@contextmanager
def defer_replica_planning() -> Iterator[None]:
    """Defer native parameter binding until the replica planner has selected local views."""
    token = DEFER_REPLICA_PLANNING.set(True)
    try:
        yield
    finally:
        DEFER_REPLICA_PLANNING.reset(token)


def _checkpoint_name(model: torch.nn.Module, param: torch.nn.Parameter) -> str:
    """Use DCP's wrapper-aware mapping without changing the optimizer's model_name."""
    # DCP has no public single-parameter resolver. Its optimizer export expects one FQN per parameter.
    names = _get_fqns(model, param.model_name)
    if len(names) != 1:
        raise ValueError(f"Expected one checkpoint name for {param.model_name}, got {names}")
    return next(iter(names))


def _empty_adamw_state_dict(model: torch.nn.Module, optimizer: AdamW, flatten: bool) -> Dict[str, Any]:
    """Export only parameter groups without DCP's zero-gradient initialization step."""
    groups = []
    flat = {}
    for group in optimizer.param_groups:
        options = {key: value for key, value in group.items() if key != "params"}
        # Restore templates always include a group step, even before the first update.
        options["step"] = options.get("step") or 0
        names = [_checkpoint_name(model, param) for param in group["params"]]
        if flatten:
            for name in names:
                flat.update({f"param_groups.{name}.{key}": value for key, value in options.items()})
        else:
            groups.append({**options, "params": names})
    return flat if flatten else {"state": {}, "param_groups": groups}


def _mark_lazy_adamw_parameters(model: torch.nn.Module, optimizer: AdamW, state_dict: Dict[str, Any]) -> None:
    """Mark uninitialized parameters without treating zero-valued moments as missing."""
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.requires_grad and not optimizer.state.get(param):
                state_dict[LAZY_STATE_PREFIX + _checkpoint_name(model, param)] = True


class ChainedOptimizer:
    """Composition wrapper that dispatches step/zero_grad to sub-optimizers."""

    def __init__(
            self,
            model: torch.nn.Module,
            optimizers: Dict[str, torch.optim.Optimizer],
            flatten: bool = False,
            stage_factories: Optional[Dict[str, Callable]] = None,
    ) -> None:
        """Compose named optimizers over registered model parameters.

        Args:
            model: Module containing the registered model parameters.
            optimizers: Leaf optimizers keyed by their configured names.
            flatten: Whether leaf optimizer state uses flattened FQN keys.
            stage_factories: Constructors for independent workers keyed by logical optimizer name.
        """
        self.parameter_views: Optional[OptimizerParameterViews] = None
        self.optimizers_dict = optimizers
        self.stage_factories = dict(stage_factories or {})
        self.chained_optimizers = list(optimizers.values())
        self.optimizers_keys = list(optimizers.keys())
        self.model = model
        # DCP must distinguish parameter-group membership on disjoint pipeline stages.
        self.flatten = flatten or getattr(model, "_hp_pipeline_partition", None) is not None
        self._is_multi_optimizer = flatten
        self.model_param_by_optimizer_param: Dict[
            torch.nn.Parameter, torch.nn.Parameter
        ] = {}
        self.optimizer_param_by_model_param: Dict[
            torch.nn.Parameter, torch.nn.Parameter
        ] = {}

        self._rebind_param_attrs()

    def defer_parameter_binding(self) -> None:
        """Defer parameter-dependent state until the physical graph shards exist."""
        if self.parameter_views is None:
            self.parameter_views = OptimizerParameterViews()

    def bind_parameter_layouts(self, layouts: Optional[dict]) -> None:
        """Provide logical layouts and valid shard extents for the optimizer.

        Args:
            layouts: Compiler layouts keyed by model parameter, or None for an unsharded graph.
        """
        if self.parameter_views is not None:
            self.parameter_views.bind(self, layouts, fp32_main_params=False)

    def __iter__(self) -> Iterator[torch.optim.Optimizer]:
        """Allow iteration over the underlying optimizers."""
        return iter(self.chained_optimizers)

    def _rebind_param_attrs(self) -> None:
        """Restore model FQNs and optimizer-family name views."""
        muon_param_ids: set = set()
        adamw_param_ids: set = set()
        self.muon_keys = []
        self.no_muon_keys = []
        for _, opt in self.optimizers_dict.items():
            is_muon = hasattr(opt, "is_muon") and opt.is_muon
            target = muon_param_ids if is_muon else adamw_param_ids
            for group in opt.param_groups:
                for p in group.get("params", []):
                    target.add(id(p))

        for param_name, param in self.model.named_parameters():
            optimizer_param = self.optimizer_param_by_model_param.get(param, param)
            setattr(param, "model_name", param_name)
            setattr(optimizer_param, "model_name", param_name)
            if id(optimizer_param) in muon_param_ids:
                self.muon_keys.append(param_name)
            elif id(optimizer_param) in adamw_param_ids:
                self.no_muon_keys.append(param_name)

    def reset_optimizer_parameters(
            self,
            model_param_by_optimizer_param: Dict[
                torch.nn.Parameter, torch.nn.Parameter
            ],
    ) -> None:
        """Register replaced optimizer params and rebuild identity-based metadata.

        Args:
            model_param_by_optimizer_param: Main-to-model parameter identity map.
        """
        self.model_param_by_optimizer_param = dict(
            model_param_by_optimizer_param
        )
        self.optimizer_param_by_model_param = {
            model_param: optimizer_param
            for optimizer_param, model_param in self.model_param_by_optimizer_param.items()
        }
        self._rebind_param_attrs()
        for optimizer in self.chained_optimizers:
            reset = getattr(optimizer, "reset_optimizer_parameters", None)
            if callable(reset):
                if is_swap_optimizer(optimizer):
                    reset(self.model_param_by_optimizer_param)
                else:
                    reset()

    @contextmanager
    def _optimizer_parameter_view(self) -> Iterator[None]:
        """Temporarily register optimizer params under their model FQNs."""
        if not self.model_param_by_optimizer_param:
            yield
            return

        registrations = []
        for module in self.model.modules():
            for parameter_name, model_param in module._parameters.items():  # pylint: disable=protected-access
                if model_param is None:
                    continue
                optimizer_param = self.optimizer_param_by_model_param.get(model_param)
                if optimizer_param is None:
                    continue
                registrations.append((module, parameter_name, model_param))
                module._parameters[parameter_name] = optimizer_param  # pylint: disable=protected-access
        try:
            yield
        finally:
            for module, parameter_name, model_param in registrations:
                module._parameters[parameter_name] = model_param  # pylint: disable=protected-access

    def __str__(self) -> str:
        """Return each named leaf optimizer's representation."""
        if not self.optimizers_dict:
            return f'{self.__class__.__name__}'

        sections = []
        for name, optimizer in self.optimizers_dict.items():
            sections.append(f'{name}: {repr(optimizer)}')
        return "\n\n".join(sections)

    __repr__ = __str__

    def step(self, closure: Any = None) -> None:
        """Call each sub-optimizer's step in order.

        Args:
            closure: Optional callable forwarded to every sub-optimizer.
        """
        if self.parameter_views is not None:
            self.parameter_views.prepare_grads()
        self.step_with_ready_grads(closure)

    def step_with_ready_grads(self, closure: Any = None) -> None:
        """Update all leaves after gradient transfer or precision conversion.

        Args:
            closure: Optional loss closure forwarded to each leaf.
        """
        for opt in self.chained_optimizers:
            opt.step(closure=closure)
        if self.parameter_views is not None:
            self.parameter_views.clear_padding()

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients for all sub-optimizers.

        Args:
            set_to_none: Whether gradients are reset to ``None``.
        """
        for opt in self.chained_optimizers:
            opt.zero_grad(set_to_none=set_to_none)
        if self.parameter_views is not None:
            self.parameter_views.clear_grads(set_to_none)

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        """Access underlying optimizer when only one optimizer included for backward compatibility."""
        if len(self.chained_optimizers) != 1:
            raise ValueError("ChainedOptimizer has more than one optimizer when accessing self.optimizer")
        return self.chained_optimizers[0]

    @property
    def defaults(self) -> Dict[str, Any]:
        """Return the defaults of the first sub-optimizer."""
        return self.chained_optimizers[0].defaults

    def state_dict(self) -> Dict[str, Any]:
        """Export the local optimizer state, taking owning copies for swap buffers."""
        if self.parameter_views is not None:
            self.parameter_views.require_bound()
        prepared = []
        try:
            # Swap optimizers must restore released device storage before the
            # wrapped HSDP implementation reads its state tensors.
            for opt in self.chained_optimizers:
                prepare = getattr(opt, "_prepare_swap_checkpoint", None)
                if callable(prepare):
                    prepared.append(opt)
                    prepare()

            for opt in prepared:
                if hasattr(opt, "_broadcast_state_fused_for_ckpt"):
                    opt._broadcast_state_fused_for_ckpt()  # pylint: disable=protected-access

            merged: Dict[str, Any] = {}
            for name, optimizer in self.optimizers_dict.items():
                native_adamw = type(optimizer) is AdamW  # pylint: disable=unidiomatic-typecheck
                with self._optimizer_parameter_view():
                    if native_adamw and not optimizer.state:
                        sd = _empty_adamw_state_dict(self.model, optimizer, self.flatten)
                    else:
                        sd = get_optimizer_state_dict(
                            self.model,
                            optimizer,
                            options=StateDictOptions(flatten_optimizer_state_dict=self.flatten)
                        )
                # Both Trainer and HostSparseOptimizerCoordinator export this payload.
                if native_adamw:
                    _mark_lazy_adamw_parameters(self.model, optimizer, sd)
                if optimizer in prepared:
                    # The swap lifecycle releases device storage once the
                    # checkpoint window closes, so the exported values must own
                    # their memory instead of aliasing the slot tensors.
                    self._localize_state_dict_tensors(sd)
                overlap = set(merged.keys()) & set(sd.keys())
                if overlap:
                    raise KeyError(
                        f"Key clash detected while merging state dict for optimizer '{name}': "
                        f"{', '.join(sorted(overlap))}"
                    )
                merged.update(sd)

            return merged
        finally:
            for opt in reversed(prepared):
                cleanup = getattr(opt, "cleanup_synced_state", None)
                if callable(cleanup):
                    cleanup()
                    continue
                finish = getattr(opt, "_finish_swap_checkpoint", None)
                if callable(finish):
                    finish()

    @staticmethod
    def _localize_state_dict_tensors(state_dict: Dict[str, Any]) -> None:
        """Replace exported tensors with owning copies that retain DTensor layouts.

        Swap-managed optimizer state lives in CPU mirrors while its device
        storage is released, so a checkpoint entry must not alias a tensor whose
        storage the swap runtime is about to free.
        """
        def localize(value: Any) -> Any:
            """Clone tensors in one nested checkpoint value.

            Args:
                value: Checkpoint value or nested container to localize.

            Returns:
                The value with owning tensor copies and unchanged DTensor metadata.
            """
            if isinstance(value, torch.Tensor):
                local_copy = to_local_if_dtensor(value).detach().cpu().clone()
                return _restore_dtensor_metadata(value, local_copy)
            if isinstance(value, dict):
                return {key: localize(item) for key, item in value.items()}
            if isinstance(value, list):
                return [localize(item) for item in value]
            if isinstance(value, tuple):
                return tuple(localize(item) for item in value)
            return value

        for key, value in list(state_dict.items()):
            if key == "param_groups":
                continue
            state_dict[key] = localize(value)

    def _get_param_groups(self) -> List[Dict[str, Any]]:
        """Get param_groups aggregated over underlying optimizers."""
        param_groups: List[Dict[str, Any]] = []
        for optimizer in self.chained_optimizers:
            param_groups += optimizer.param_groups
        return param_groups

    def _set_param_groups(self, new_param_groups: List[Dict[str, Any]]) -> None:
        """Set param_groups distributed across underlying optimizers."""
        if not isinstance(new_param_groups, list):
            raise TypeError("new_param_groups should be a list")
        if len(new_param_groups) != len(self.param_groups):
            raise ValueError("The size of new_param_groups must be equal to origin param_groups")

        start = 0
        for optimizer in self.chained_optimizers:
            group_len = len(optimizer.param_groups)
            optimizer.param_groups = new_param_groups[start: start + group_len]
            start += group_len

    param_groups = property(_get_param_groups, _set_param_groups)

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load optimizer state dicts and synchronize steps.

        Args:
            state_dict: FQN-keyed optimizer state to restore.
        """
        if self.parameter_views is not None:
            self.parameter_views.require_bound()
        lazy = {key.removeprefix(LAZY_STATE_PREFIX) for key in state_dict if key.startswith(LAZY_STATE_PREFIX)}
        if lazy:
            state_dict = {key: value for key, value in state_dict.items() if not key.startswith(LAZY_STATE_PREFIX)}
        for optimizer in self.chained_optimizers:
            load_context = getattr(optimizer, "_swap_checkpoint_load_context", None)
            context = load_context(state_dict, self.flatten) if callable(load_context) else nullcontext()
            with self._optimizer_parameter_view(), context:
                set_optimizer_state_dict(
                    self.model,
                    optimizer,
                    optim_state_dict=state_dict,
                    options=StateDictOptions(flatten_optimizer_state_dict=self.flatten),
                )

        self._synchronize_steps()
        # Release the temporary DCP slots only after restoring the real group steps.
        if not lazy:
            return
        for optimizer in self.chained_optimizers:
            for group in optimizer.param_groups:
                for param in group["params"]:
                    if hasattr(param, "model_name") and _checkpoint_name(self.model, param) in lazy:
                        optimizer.state.pop(param, None)

    def _synchronize_steps(self) -> Optional[int]:
        """Synchronize the step of all optimizers.

        Transformer Engine FusedAdam will not accumulate "step" for empty param groups,
        so we need to align the step across param groups before saving and after loading.
        """
        steps = []
        for optimizer in self.chained_optimizers:
            actual_opt = getattr(optimizer, 'optimizer', optimizer)
            for param_group in actual_opt.param_groups:
                if len(param_group['params']) > 0 and 'step' in param_group:
                    steps.append(param_group['step'])

        unique_steps = list(set(steps))
        if len(unique_steps) > 1:
            raise ValueError(f"steps should <= 1, but got {unique_steps}")

        step = unique_steps[0] if len(unique_steps) == 1 else None

        for optimizer in self.chained_optimizers:
            actual_opt = getattr(optimizer, 'optimizer', optimizer)
            for param_group in actual_opt.param_groups:
                param_group['step'] = step

        return step


class MixedPrecisionOptimizer:
    """Base composition for an optimizer that owns precision-conversion state."""

    def __init__(self, optimizer: ChainedOptimizer, model: torch.nn.Module) -> None:
        """Bind the inner optimizer and expose its scheduler-facing state.

        Args:
            optimizer: Chained leaf-optimizer composition.
            model: Module containing the computation parameters.
        """
        self.optimizer = optimizer
        self.model = model
        self.optimizers_dict: dict[str, Any] = optimizer.optimizers_dict
        self.chained_optimizers: list[Any] = optimizer.chained_optimizers
        self.param_groups: list[dict[str, Any]] = optimizer.param_groups

    def prepare_grads(self) -> None:
        """Prepare model gradients for the inner optimizer."""
        raise NotImplementedError

    def step_with_ready_grads(self, closure: Any = None) -> Any:
        """Update parameters after :meth:`prepare_grads` completed.

        Args:
            closure: Optional callable that reevaluates the model and returns loss.
        """
        raise NotImplementedError

    def reload_model_params(self) -> None:
        """Reload optimizer-owned parameters from the registered model."""
        raise NotImplementedError


class BaseDistributedOptimizer(torch.optim.Optimizer):
    """Group local parameters for shard-axis computation."""

    def __init__(
            self,
            params: Any,
            defaults: Dict[str, Any],
            is_muon: bool,
            hsdp_replica_count: Optional[int] = None,
    ) -> None:
        """Initialize topology-aware optimizer state and parameter groups.

        Args:
            params: Parameter groups optimized by this instance.
            defaults: Default hyperparameters applied to every group.
            is_muon: Whether parameters use the Muon update path.
            hsdp_replica_count: Compatibility hint for the outer sharded optimizer.
        """
        super().__init__(params, defaults)
        self.is_muon = is_muon
        self.hsdp_replica_count = hsdp_replica_count

    def _initialize_parameters(self) -> None:
        """Defer topology setup until the final parameter views are available."""
        if not DEFER_REPLICA_PLANNING.get():
            self.reset_optimizer_parameters()

    def _group_dtensor_by_mesh(self) -> None:
        """Group DTensor parameters by mesh topology and shard layout."""
        self._hsdp_grouping = {
            index: group_parameters_for_hsdp(group["params"]) for index, group in enumerate(self.param_groups)
        }

    def reset_optimizer_parameters(self) -> None:
        """Rebuild subclass metadata after optimizer parameters are replaced."""
        raise NotImplementedError

    def _build_update_assignments(self) -> None:
        """Split each shard layout into batches, preserving largest-first collective order."""
        max_batch_numel = 512 * 1024 * 1024
        self._shard_batches: Dict[int, List[ShardAssignment]] = {}
        for index, (_, groups) in self._hsdp_grouping.items():
            assignments = []
            for group in sorted(groups, key=lambda g: -sum(r.param.numel() for r in g.records)):
                batches = []
                records = []
                numel = 0
                for record in sorted(group.records, key=lambda r: -r.param.numel()):
                    records.append(record)
                    numel += record.param.numel()
                    # Keep the matrix crossing the soft limit in the current batch.
                    if numel >= max_batch_numel:
                        batches.append((numel, records))
                        records = []
                        numel = 0
                if records:
                    batches.append((numel, records))
                for _, batch in sorted(batches, key=lambda entry: -entry[0]):
                    assignments.append(ShardAssignment(
                        batch, layout_spec=group.layout_spec, shard_pgs=group.shard_pgs,
                    ))
            self._shard_batches[index] = assignments
