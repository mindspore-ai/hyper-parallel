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
"""Bind optimizer-owned floating weights to persistent quantized FSDP parameters."""

from typing import Any, Callable, Optional

import torch
from torch import nn

from hyper_parallel.components.quantization.quantizers.base import WeightQuantizationContext
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import RaggedShard, Shard
from hyper_parallel.core.fully_shard.hsdp_utils import get_hsdp_state
from hyper_parallel.core.fully_shard.extension import is_fsdp_local_tensor_extension
from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor


def build_quantized_shard_placement(
    model: nn.Module, shard_world_size: int,
) -> Callable[[nn.Parameter], Optional[Shard]]:
    """Build the placement callback before FSDP replaces model parameters.

    Only a matrix sharded along its column-quantization axis needs aligned
    boundaries. Expert tensors keep complete matrices when sharded along E.

    Args:
        model: Module tree whose replacements declare quantized weights.
        shard_world_size: Number of ranks on the FSDP shard mesh axis.

    Returns:
        A shard_placement_fn returning block-aligned placements for weights,
        or None for parameters using the default FSDP partition.
    """
    # Keep identities only: the callback must not retain the original full weights.
    placements = {}
    for module in model.modules():
        provider = getattr(module, "quantized_parameter_specs", None)
        if provider is None:
            continue
        # FSDP replaces Parameters; keep only their recompute flags on the owning module.
        recompute_flags = module.__dict__.setdefault("_quantized_recompute_flags", {})
        for name, quantizer, _ in provider():
            parameter = getattr(module, name)
            recompute_flags.setdefault(name, getattr(parameter, "fsdp_full_recompute", None))
            if shard_world_size <= 1:
                continue
            local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
            block_size = quantizer.parameter_shard_block_size
            if local.ndim != 2 or block_size == 1:
                continue
            rows = local.shape[0]
            if rows % block_size:
                raise ValueError(f"Quantized weight {name}: full row count {rows} must be divisible by {block_size}")
            placements[id(parameter)] = RaggedShard(
                tuple(local.shape), shard_size=shard_world_size, block_size=block_size,
            )
    # FSDP queries each parameter: return its partition, or None to use default sharding.
    return lambda parameter: placements.get(id(parameter))


def _validate_layout(full_name: str, state: Any, owner: Any) -> None:
    """Reject layouts whose local requantization cannot preserve global scale blocks."""
    if state.comm_fusion_policy.enable_comm_fusion:
        raise ValueError(f"{full_name}: quantized parameter gathering requires comm_fusion=False for its FSDP unit")
    if owner.offload_to_cpu:
        raise ValueError("Quantized parameter gathering does not yet support parameter CPU offload")
    if owner.hsdp_placement.dim != 0:
        raise ValueError(f"{full_name}: persistent quantized currently requires Shard(0)")


def _collect_parameters(model: nn.Module) -> dict:
    """Validate all candidates before changing optimizer or model storage."""
    owners = {}
    for module in model.modules():
        state = get_hsdp_state(module)
        if state is not None:
            for parameter in state.hsdp_params:
                owners[parameter.sharded_param] = (state, parameter)
    selected = {}
    for fqn, module in model.named_modules():
        provider = getattr(module, "quantized_parameter_specs", None)
        if provider is None:
            continue
        for name, quantizer, direction in provider():
            parameter = getattr(module, name)
            full_name = f"{fqn}.{name}" if fqn else name
            if parameter not in owners:
                raise ValueError(f"{full_name}: persistent quantized requires a fully_shard-managed parameter")
            update = getattr(parameter, "main_param", None)
            if (parameter.dtype not in (torch.bfloat16, torch.float16)
                    or update is None or update is parameter or update.dtype != torch.float32):
                raise ValueError(
                    f"{full_name}: quantized weights require BF16/FP16 model parameters "
                    "and independent FP32 main parameters (fp32_main_params=true)"
                )
            state, owner = owners[parameter]
            _validate_layout(full_name, state, owner)
            context = WeightQuantizationContext(
                tuple(owner._orig_size), tuple(owner.padded_sharded_param_size),  # pylint: disable=protected-access
                owner.shard_world_size,
                getattr(owner.mesh_info, "shard_process_group", None),
            )
            quantizer.validate_parameter_layout(context)
            if parameter in selected and selected[parameter][1] is not quantizer:
                raise ValueError(f"{full_name}: shared weights must use one quantizer instance")
            recompute = module.__dict__.get("_quantized_recompute_flags", {}).get(name)
            selected[parameter] = (owner, quantizer, context, direction, recompute)
    return selected


@torch.no_grad()
def prepare_quantized_parameters(model: nn.Module) -> None:
    """Replace model-local storage after constructing independent FP32 main weights.

    Args:
        model: Materialized FSDP model with its floating update weights bound.
    """
    selected = _collect_parameters(model)
    bindings = {name: parameter for name, parameter in model.named_parameters(remove_duplicate=False)
                if parameter in selected}
    for parameter, (owner, quantizer, context, direction, recompute) in selected.items():
        update = parameter.main_param
        source = to_local_if_dtensor(update).to(dtype=torch.bfloat16)
        quantized = quantizer.quantize_parameter(source, context=context)
        quantized.weight_quantization_context = context
        quantized.fsdp_forward_direction = direction
        quantized.fsdp_full_recompute = recompute
        # Preserve the checkpoint dtype field shared with the optimizer's model parameters.
        parameter._model_init_dtype = parameter.dtype  # pylint: disable=protected-access
        previous = parameter.to_local()
        quantized.requires_grad_(previous.requires_grad)
        parameter._local_tensor = quantized  # pylint: disable=protected-access
        owner.reset_sharded_param()
        # The old local view and padded FSDP buffer share this allocation.
        previous.untyped_storage().resize_(0)

    def _save_floating_weights(unused_module: nn.Module, state_dict: dict, prefix: str, unused_metadata: dict) -> None:
        """Export the original floating model schema instead of physical quantized buffers."""
        del unused_module, unused_metadata
        for name, parameter in bindings.items():
            update = parameter.main_param
            state_dict[prefix + name] = update.detach().to(
                dtype=parameter._model_init_dtype)  # pylint: disable=protected-access

    model.register_state_dict_post_hook(_save_floating_weights)
    model.register_load_state_dict_post_hook(lambda module, _: refresh_quantized_parameters(module))


@torch.no_grad()
def refresh_quantized_parameters(model: nn.Module) -> None:
    """Refresh data and scale after all floating updates or checkpoint restoration.

    Args:
        model: Model initialized by prepare_quantized_parameters.
    """
    for parameter in model.parameters():
        local = to_local_if_dtensor(parameter)
        if is_fsdp_local_tensor_extension(local):
            local.copy_(to_local_if_dtensor(parameter.main_param))
