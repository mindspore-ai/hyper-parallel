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
"""Megatron-aligned fp32 main-parameter optimizer composition."""

__all__ = [
    "FP32_MAIN_PARAM_STATE_KEY",
    "Float16OptimizerWithFloat16Params",
    "MIXED_PRECISION_OPTIMIZER_STATE_KEY",
    "MixedPrecisionOptimizer",
]

import logging
from typing import Any, Optional

import torch
from torch import nn

from hyper_parallel.core.optimizer.dtensor_compat import (
    device_meshes_are_compatible,
    is_dtensor,
    to_local_if_dtensor,
)
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.core.optimizer.swap_optimizer_base import (
    ParameterBindingMetadata,
    ParameterSwapBinding,
    _restore_dtensor_metadata,
)
from hyper_parallel.core.fully_shard.extension import is_fsdp_local_tensor_extension


MIXED_PRECISION_OPTIMIZER_STATE_KEY = "_mixed_precision_optimizer"
FP32_MAIN_PARAM_STATE_KEY = "fp32_from_fp16_params"

logger = logging.getLogger(__name__)


def _copy_tensor(destination: torch.Tensor, source: torch.Tensor) -> None:
    """Copy one local parameter shard without invoking DTensor dispatch."""
    destination_local = to_local_if_dtensor(destination)
    source_local = to_local_if_dtensor(source)
    source_local = source_local.to(
        device=destination_local.device,
        dtype=destination_local.dtype,
    )
    destination_local.copy_(source_local)


def _gradient_for_param(
        optimizer_param: nn.Parameter,
        gradient: torch.Tensor,
) -> torch.Tensor:
    """Validate gradient layout and cast dtype on the gradient's existing device.

    DTensor optimizer parameters keep a DTensor gradient so lazily-created
    optimizer state inherits its complete global layout. FSDP ``main_grad`` is
    already detached from autograd, so the DTensor object itself is preserved.
    Plain parameters retain the detached local-tensor path used by non-FSDP and
    third-party integrations.
    """
    optimizer_is_dtensor = is_dtensor(optimizer_param)
    gradient_is_dtensor = is_dtensor(gradient)
    if optimizer_is_dtensor != gradient_is_dtensor:
        raise TypeError(
            "Optimizer parameter and gradient must both be DTensors or both be local tensors"
        )

    optimizer_local = to_local_if_dtensor(optimizer_param)
    gradient_local = to_local_if_dtensor(gradient)
    if gradient_local.device != optimizer_local.device:
        raise ValueError(
            "Optimizer gradient must already be on its parameter's device: "
            f"got {gradient_local.device} and {optimizer_local.device}"
        )
    if tuple(gradient_local.shape) != tuple(optimizer_local.shape):
        raise ValueError(
            "Optimizer gradient local shape must match its parameter shard: "
            f"got {tuple(gradient_local.shape)} and {tuple(optimizer_local.shape)}"
        )
    if optimizer_is_dtensor:
        if tuple(gradient.shape) != tuple(optimizer_param.shape):
            raise ValueError(
                "Optimizer gradient global shape must match its parameter: "
                f"got {tuple(gradient.shape)} and {tuple(optimizer_param.shape)}"
            )
        if not device_meshes_are_compatible(
                gradient.device_mesh,
                optimizer_param.device_mesh,
        ):
            raise ValueError("Optimizer gradient and parameter must use the same device mesh")
        if tuple(gradient.placements) != tuple(optimizer_param.placements):
            raise ValueError("Optimizer gradient and parameter must use the same placements")
        # FSDP main_grad is already an autograd-detached accumulation buffer.
        # Keep that DTensor object intact: detach() rebuilds an uneven empty
        # shard without its logical tensor metadata, which makes a subsequent
        # zeros_like() infer the optimizer state's global shape as zero.
        prepared_gradient = gradient
    else:
        prepared_gradient = gradient_local.detach()
    if gradient_local.dtype != optimizer_local.dtype:
        prepared_gradient = prepared_gradient.to(dtype=optimizer_local.dtype)
    return prepared_gradient


class MixedPrecisionOptimizer:
    """Base composition for an optimizer that owns precision-conversion state."""

    def __init__(self, optimizer: ChainedOptimizer, model: nn.Module) -> None:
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


class Float16OptimizerWithFloat16Params(MixedPrecisionOptimizer):
    """Update fp32 main params and copy them back to fp16/bf16 model params."""

    def __init__(self, optimizer: ChainedOptimizer, model: nn.Module) -> None:
        """Replace leaf optimizer params with fp32 main parameters.

        Args:
            optimizer: Chained AdamW/Muon optimizer over model parameters.
            model: Module containing the computation parameters.
        """
        super().__init__(optimizer, model)
        self.float16_groups: list[list[nn.Parameter]] = []
        self.fp32_from_float16_groups: list[list[nn.Parameter]] = []
        self.fp32_from_fp32_groups: list[list[nn.Parameter]] = []
        self.model_param_by_optimizer_param: dict[nn.Parameter, nn.Parameter] = {}
        self.optimizer_param_by_model_param: dict[nn.Parameter, nn.Parameter] = {}
        self._main_param_by_fqn: dict[str, nn.Parameter] = {}
        if optimizer.parameter_views is not None:
            return
        self._build_model_and_main_param_groups()
        self.optimizer_param_by_model_param = {
            model_param: optimizer_param
            for optimizer_param, model_param in self.model_param_by_optimizer_param.items()
        }
        self.optimizer.reset_optimizer_parameters(
            self.model_param_by_optimizer_param
        )
        self.param_groups = self.optimizer.param_groups

        parameter_names = {
            parameter: name for name, parameter in model.named_parameters()
        }
        self._main_param_by_fqn = {
            parameter_names[model_param]: optimizer_param
            for optimizer_param, model_param in self.model_param_by_optimizer_param.items()
        }

    def bind_parameter_layouts(self, layouts: Optional[dict]) -> None:
        """Create main weights once from final local shards, preserving scheduler groups.

        Args:
            layouts: Final logical layouts and valid local shapes from the compiler.
        """
        views = self.optimizer.parameter_views
        if views is None:
            return
        already_bound = views.bound
        views.bind(self.optimizer, layouts, fp32_main_params=True)
        if already_bound:
            return
        self.model_param_by_optimizer_param = self.optimizer.model_param_by_optimizer_param
        self.optimizer_param_by_model_param = self.optimizer.optimizer_param_by_model_param
        owned = [binding for binding in views.bindings if binding.owns_storage]
        self.float16_groups.append([binding.local_view(binding.model.detach()) for binding in owned])
        self.fp32_from_float16_groups.append([binding.optimizer for binding in owned])
        self._main_param_by_fqn = {binding.model.model_name: binding.optimizer for binding in owned}

    def parameter_bindings_by_leaf(self) -> list[list[ParameterSwapBinding]]:
        """Return all independent main-to-model bindings grouped by optimizer leaf.

        This method does not register slots or move parameter storage. Call it
        after graph parameter layouts are bound and after the swap leaves exist.
        """
        views = self.optimizer.parameter_views
        graph_bindings = {}
        if views is not None:
            views.require_bound()
            graph_bindings = {id(binding.optimizer): binding for binding in views.bindings}

        result = []
        for leaf in self.chained_optimizers:
            leaf_bindings = []
            for group in leaf.param_groups:
                for optimizer_param in group["params"]:
                    model_param = self.model_param_by_optimizer_param.get(optimizer_param)
                    if model_param is None or model_param is optimizer_param:
                        continue
                    local = to_local_if_dtensor(optimizer_param)
                    graph_binding = graph_bindings.get(id(optimizer_param))
                    valid_shape = (
                        tuple(graph_binding.local_shape)
                        if graph_binding is not None else tuple(local.shape)
                    )
                    metadata = ParameterBindingMetadata(
                        owns_storage=graph_binding.owns_storage if graph_binding is not None else True,
                        local_shape=tuple(local.shape),
                        valid_local_shape=valid_shape,
                        layout=graph_binding.layout if graph_binding is not None else None,
                        mesh=getattr(optimizer_param, "device_mesh", None),
                        placements=tuple(getattr(optimizer_param, "placements", ())),
                    )
                    leaf_bindings.append(ParameterSwapBinding(
                        optimizer_param=optimizer_param,
                        model_param=model_param,
                        metadata=metadata,
                        fqn=getattr(model_param, "model_name", None),
                    ))
            result.append(leaf_bindings)
        return result

    def register_parameter_swap_bindings(self) -> None:
        """Register main-parameter bindings on attached swap leaves.

        This is a deferred metadata-only operation. It must run after final
        graph layouts are bound and after swap wrappers are attached. Initial
        storage release remains a separate explicit call on each leaf.
        """
        bindings_by_leaf = self.parameter_bindings_by_leaf()
        if len(bindings_by_leaf) != len(self.chained_optimizers):
            raise RuntimeError("Main-parameter bindings do not match optimizer leaf count.")
        if any(not callable(getattr(leaf, "register_parameter_bindings", None))
               for leaf in self.chained_optimizers):
            raise RuntimeError("Attach optimizer swap wrappers before registering main-parameter bindings.")
        registered = []
        try:
            for leaf, bindings in zip(self.chained_optimizers, bindings_by_leaf):
                leaf.register_parameter_bindings(bindings)
                registered.append(leaf)
        except Exception:
            for leaf in registered:
                leaf.clear_parameter_bindings()
            raise

    def offload_initial_parameter_slots(self) -> None:
        """Offload every registered main-parameter slot as one wrapper transaction."""
        if any(not callable(getattr(leaf, "offload_initial_parameter_slots", None))
               for leaf in self.chained_optimizers):
            raise RuntimeError("Attach optimizer swap wrappers before offloading main parameters.")
        try:
            for leaf in self.chained_optimizers:
                leaf.offload_initial_parameter_slots()
        except BaseException as offload_error:
            rollback_errors = []
            for leaf in reversed(self.chained_optimizers):
                for slot in getattr(leaf, "parameter_slots", {}).values():
                    try:
                        if slot.residency == "host":
                            leaf.activate_parameter_slot(slot.optimizer_param)
                        if slot.residency != "device":
                            raise RuntimeError(
                                f"Parameter slot {slot.name!r} did not return to device residency."
                            ) from offload_error
                        slot.cpu_mirror = None
                    except BaseException as rollback_error:  # Preserve and report the original failure below.
                        rollback_errors.append(rollback_error)
                if not any(slot.residency != "device" for slot in getattr(leaf, "parameter_slots", {}).values()):
                    leaf.clear_parameter_bindings()
            if rollback_errors:
                raise RuntimeError(
                    "Initial main-parameter offload failed and rollback was incomplete."
                ) from offload_error
            raise

    def _build_model_and_main_param_groups(self) -> None:
        """Build Megatron-compatible model and main-parameter group views."""
        parameter_names = {
            parameter: name for name, parameter in self.model.named_parameters()
        }
        for leaf_optimizer in self.chained_optimizers:
            for optimizer_group in leaf_optimizer.param_groups:
                float16_group = []
                fp32_from_float16_group = []
                fp32_from_fp32_group = []
                for param_index, model_param in enumerate(optimizer_group["params"]):
                    model_param.main_grad = None
                    if model_param.dtype == torch.float32:
                        model_param.main_param = model_param
                        fp32_from_fp32_group.append(model_param)
                        continue
                    if model_param.dtype not in (torch.float16, torch.bfloat16):
                        raise TypeError(
                            "Float16OptimizerWithFloat16Params supports trainable "
                            "float16, bfloat16, or float32 parameters; "
                            f"{parameter_names[model_param]} has dtype {model_param.dtype}"
                        )

                    main_param = nn.Parameter(
                        model_param.detach().to(dtype=torch.float32),
                        requires_grad=model_param.requires_grad,
                    )
                    main_param.model_name = model_param.model_name
                    model_param.main_param = main_param
                    optimizer_group["params"][param_index] = main_param
                    if model_param in leaf_optimizer.state:
                        leaf_optimizer.state[main_param] = leaf_optimizer.state.pop(model_param)

                    float16_group.append(model_param)
                    fp32_from_float16_group.append(main_param)
                    self.model_param_by_optimizer_param[main_param] = model_param

                self.float16_groups.append(float16_group)
                self.fp32_from_float16_groups.append(fp32_from_float16_group)
                self.fp32_from_fp32_groups.append(fp32_from_fp32_group)

    def _copy_model_grads_to_main_grads(self) -> None:
        """Transfer model gradients to fp32 optimizer params, casting dtype only.

        The producer must supply the optimizer parameter's device and layout.
        Rebind existing ``main_grad`` buffers to the prepared gradient and clear
        model ``grad``. The local source reference is overwritten before the
        next conversion or released on return, so reference counting reclaims
        converted source buffers before the optimizer step.
        External owners of shared gradient storage remain responsible for it.
        """
        for model_group, main_group in zip(
                self.float16_groups,
                self.fp32_from_float16_groups,
        ):
            for model_param, main_param in zip(model_group, main_group):
                model_gradient = model_param.main_grad
                if model_gradient is None:
                    model_gradient = model_param.grad
                main_param.grad = (
                    _gradient_for_param(main_param, model_gradient)
                    if model_gradient is not None else None
                )
                if model_param.main_grad is not None:
                    model_param.main_grad = main_param.grad
                model_param.grad = None

        for fp32_group in self.fp32_from_fp32_groups:
            for model_param in fp32_group:
                model_gradient = model_param.main_grad
                if model_gradient is not None:
                    model_param.grad = _gradient_for_param(model_param, model_gradient)
                    model_param.main_grad = model_param.grad

    @torch.no_grad()
    def _copy_main_params_to_model_params(self) -> None:
        """Copy updated fp32 main params to fp16/bf16 model params."""
        swap_managed = self._parameter_swap_slots()
        for model_group, main_group in zip(
                self.float16_groups,
                self.fp32_from_float16_groups,
        ):
            for model_param, main_param in zip(model_group, main_group):
                if id(main_param) in swap_managed:
                    continue
                _copy_tensor(model_param, main_param)

    def _parameter_swap_slots(self) -> dict[int, tuple[Any, Any]]:
        """Index explicitly registered main-parameter slots by parameter identity."""
        slots = {}
        for leaf in self.chained_optimizers:
            for slot in getattr(leaf, "parameter_slots", {}).values():
                slots[id(slot.optimizer_param)] = (leaf, slot)
        return slots

    @torch.no_grad()
    def _copy_model_params_to_main_params(self) -> None:
        """Refresh fp32 main params from fp16/bf16 model params."""
        swap_managed = self._parameter_swap_slots()
        for model_group, main_group in zip(
                self.float16_groups,
                self.fp32_from_float16_groups,
        ):
            for model_param, main_param in zip(model_group, main_group):
                if is_fsdp_local_tensor_extension(to_local_if_dtensor(model_param)):
                    continue
                swap_entry = swap_managed.get(id(main_param))
                if swap_entry is not None and swap_entry[1].residency == "host":
                    _, slot = swap_entry
                    self._copy_model_param_to_mirror(model_param, slot)
                    continue
                _copy_tensor(main_param, model_param)

    @staticmethod
    def _copy_model_param_to_mirror(model_param: nn.Parameter, slot: Any) -> None:
        """Refresh a host-resident main-parameter mirror from model storage."""
        if slot.cpu_mirror is None:
            raise RuntimeError(f"Main-parameter slot {slot.name!r} has no CPU mirror.")
        source = to_local_if_dtensor(model_param).detach().to(
            device="cpu", dtype=slot.cpu_mirror.dtype
        )
        valid_shape = slot.binding_meta.valid_local_shape
        if source.shape == slot.cpu_mirror.shape:
            slot.cpu_mirror.copy_(source, non_blocking=False)
        else:
            valid_rows = valid_shape[0] if valid_shape else min(source.shape[0], slot.cpu_mirror.shape[0])
            slot.cpu_mirror[:valid_rows].copy_(source[:valid_rows], non_blocking=False)
        if valid_shape and slot.cpu_mirror.ndim and valid_shape[0] < slot.cpu_mirror.shape[0]:
            slot.cpu_mirror[valid_shape[0]:].zero_()

    def prepare_grads(self) -> None:
        """Make fp32 main gradients ready for AdamW/Muon."""
        if self.optimizer.parameter_views is None:
            self._copy_model_grads_to_main_grads()
        else:
            self.optimizer.parameter_views.prepare_grads()

    def step_with_ready_grads(self, closure: Any = None) -> Any:
        """Update main params, then copy them back to model params.

        Args:
            closure: Optional callable that reevaluates the model and returns loss.

        Returns:
            The inner optimizer step result.
        """
        if self.optimizer.parameter_views is None:
            loss = self.optimizer.step(closure=closure)
        else:
            loss = self.optimizer.step_with_ready_grads(closure=closure)
        self._copy_main_params_to_model_params()
        return loss

    def step(self, closure: Any = None) -> Any:
        """Prepare gradients and execute one mixed-precision optimizer step.

        Args:
            closure: Optional callable that reevaluates the model and returns loss.

        Returns:
            The inner optimizer step result.
        """
        self.prepare_grads()
        return self.step_with_ready_grads(closure=closure)

    def reload_model_params(self) -> None:
        """Initialize main params from the current model parameter values."""
        views = self.optimizer.parameter_views
        if views is not None and not views.bound:
            # Binding will create main weights from the loaded model shards.
            return
        self._copy_model_params_to_main_params()

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear inner grads plus runtime-only model grad/main_grad state.

        Args:
            set_to_none: Whether inner gradients are reset to ``None``.
        """
        self.optimizer.zero_grad(set_to_none=set_to_none)
        if self.optimizer.parameter_views is not None:
            return
        for model_param in self.optimizer_param_by_model_param:
            model_param.grad = None
            model_param.main_grad = None
            if hasattr(model_param, "grad_added_to_main_grad"):
                model_param.grad_added_to_main_grad = False
        for fp32_group in self.fp32_from_fp32_groups:
            for model_param in fp32_group:
                model_param.grad = None
                model_param.main_grad = None
                if hasattr(model_param, "grad_added_to_main_grad"):
                    model_param.grad_added_to_main_grad = False

    def state_dict(self) -> dict[str, Any]:
        """Append fp32 main weights to the existing optimizer FQN state."""
        state_dict = self.optimizer.state_dict()
        swap_slots = self._parameter_swap_slots()
        main_params = {}
        for fqn, main_param in self._main_param_by_fqn.items():
            slot_entry = swap_slots.get(id(main_param))
            if slot_entry is None or slot_entry[1].residency == "device":
                main_params[fqn] = main_param
                continue
            _, slot = slot_entry
            if slot.cpu_mirror is None:
                raise RuntimeError(f"Main-parameter slot {slot.name!r} has no checkpoint mirror.")
            main_params[fqn] = _restore_dtensor_metadata(main_param, slot.cpu_mirror.detach().clone())
        state_dict[MIXED_PRECISION_OPTIMIZER_STATE_KEY] = {
            FP32_MAIN_PARAM_STATE_KEY: main_params,
        }
        return state_dict

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore optimizer moments and explicit fp32 main weights.

        Args:
            state_dict: Optimizer state containing leaf and main-param entries.
        """
        optimizer_state = dict(state_dict)
        if MIXED_PRECISION_OPTIMIZER_STATE_KEY not in optimizer_state:
            self.optimizer.load_state_dict(optimizer_state)
            self.param_groups = self.optimizer.param_groups
            self.reload_model_params()
            logger.warning(
                "Checkpoint has no %s state; initialized fp32 main parameters "
                "from the loaded model parameters. Values not representable in "
                "the model precision cannot be recovered.",
                MIXED_PRECISION_OPTIMIZER_STATE_KEY,
            )
            return

        mixed_precision_state = optimizer_state.pop(
            MIXED_PRECISION_OPTIMIZER_STATE_KEY
        )
        if not isinstance(mixed_precision_state, dict):
            raise RuntimeError(
                "Mixed-precision optimizer checkpoint state must be a mapping"
            )
        checkpoint_main_params = mixed_precision_state.get(
            FP32_MAIN_PARAM_STATE_KEY
        )
        if not isinstance(checkpoint_main_params, dict):
            raise RuntimeError(
                "Mixed-precision optimizer checkpoint is missing "
                f"{FP32_MAIN_PARAM_STATE_KEY}"
            )
        missing_fqns = sorted(
            set(self._main_param_by_fqn) - set(checkpoint_main_params)
        )
        if missing_fqns:
            raise RuntimeError(
                "Mixed-precision optimizer checkpoint is missing fp32 main "
                f"parameters: {', '.join(missing_fqns)}"
            )

        self.optimizer.load_state_dict(optimizer_state)
        self.param_groups = self.optimizer.param_groups
        swap_slots = self._parameter_swap_slots()
        with torch.no_grad():
            for parameter_fqn, main_param in self._main_param_by_fqn.items():
                slot_entry = swap_slots.get(id(main_param))
                if slot_entry is None or slot_entry[1].residency == "device":
                    _copy_tensor(main_param, checkpoint_main_params[parameter_fqn])
                    continue
                leaf, slot = slot_entry
                leaf.runtime.activate_parameter_slot(slot)
                _copy_tensor(main_param, checkpoint_main_params[parameter_fqn])
                leaf.runtime.commit_parameter_slot(slot)
                leaf.runtime.finish_parameter_slot(slot)
        self._copy_main_params_to_model_params()
