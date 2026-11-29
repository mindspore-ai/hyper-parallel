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
"""Bind optimizer-owned floating weights to persistent MXFP8 FSDP parameters."""

from typing import Any

import torch
from torch import nn

from hyper_parallel.components.optim.mixed_precision_optimizer import Float16OptimizerWithFloat16Params, _copy_tensor
from hyper_parallel.components.quantization.config import MX_BLOCK_SIZE_32, MX_SCALE_TILE
from hyper_parallel.components.quantization.tensor.mxfp8_tensor import MXFP8Tensor
from hyper_parallel.core.fully_shard.api import _resolve_local_tensor
from hyper_parallel.core.fully_shard.hsdp_utils import get_hsdp_state
from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor


def _validate_layout(full_name: str, state: Any, owner: Any) -> None:
    """Reject layouts whose local requantization cannot preserve global scale blocks."""
    if state.comm_fusion_policy.enable_comm_fusion:
        raise ValueError("MXFP8 parameter gathering currently requires fsdp_config.comm_fusion=false")
    if owner.offload_to_cpu:
        raise ValueError("MXFP8 parameter gathering does not yet support parameter CPU offload")
    if owner.hsdp_placement.dim != 0:
        raise ValueError(f"{full_name}: persistent MXFP8 currently requires Shard(0)")
    shape = owner._orig_size  # pylint: disable=protected-access
    if len(shape) not in (2, 3) or any(size % MX_BLOCK_SIZE_32 for size in shape[-2:]):
        raise ValueError(f"{full_name}: MXFP8 matrix dimensions must be divisible by 32")
    if len(shape) == 2 and owner.shard_world_size > 1 and owner.padded_sharded_param_size[0] % MX_SCALE_TILE:
        raise ValueError(f"{full_name}: two-dimensional MXFP8 FSDP shards must align to {MX_SCALE_TILE} rows")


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
        provider = getattr(module, "mxfp8_parameter_specs", None)
        if provider is None:
            continue
        for name, quantizer in provider():
            parameter = getattr(module, name)
            if not parameter.requires_grad:
                continue
            full_name = f"{fqn}.{name}" if fqn else name
            if parameter not in owners:
                raise ValueError(f"{full_name}: persistent MXFP8 requires a fully_shard-managed parameter")
            state, owner = owners[parameter]
            _validate_layout(full_name, state, owner)
            selected[parameter] = (owner, quantizer)
    if not selected:
        raise ValueError("mxfp8_param_gather requires at least one trainable native MXFP8 module")
    return selected


def prepare_mxfp8_optimizer(optimizer: Any, model: nn.Module, *, fp32_main_params: bool) -> Any:
    """Install persistent quantized shards and floating checkpoint adapters.

    Args:
        optimizer: Chained optimizer constructed over the floating model.
        model: Materialized FSDP model with native MXFP8 compute modules.
        fp32_main_params: Preserve the existing optimizer precision policy.

    Returns:
        Optimizer composition that updates floating weights before quantized copy-back.
    """
    if not fp32_main_params and any(param.dtype == torch.float16 for param in model.parameters()):
        raise ValueError("FP16 model parameters require fp32_main_params=true")
    selected = _collect_parameters(model)
    wrapped = Float16OptimizerWithFloat16Params(
        optimizer, model, fp32_main_params=fp32_main_params, mxfp8_parameters=selected,
    )
    bindings = {}
    for name, model_param in model.named_parameters(remove_duplicate=False):
        if model_param not in selected:
            continue
        update_param = wrapped.optimizer_param_by_model_param[model_param]
        bindings[name] = (update_param, model_param.dtype)
    for parameter, (owner, quantizer) in selected.items():
        source = to_local_if_dtensor(wrapped.optimizer_param_by_model_param[parameter])
        if source.numel():
            quantized = quantizer.quantize(source.to(dtype=torch.bfloat16), rowwise=True, colwise=True)
        else:
            shapes = MXFP8Tensor.physical_shapes(tuple(source.shape))
            buffers = [
                torch.empty(shape, dtype=quantizer.quant_dtype if index % 2 == 0 else torch.uint8, device=source.device)
                for index, shape in enumerate(shapes)
            ]
            quantized = MXFP8Tensor(
                source.shape, parameter.dtype, quantizer=quantizer,
                row_data=buffers[0], row_scale=buffers[1], col_data=buffers[2], col_scale=buffers[3],
            )
        if quantized.dtype != parameter.dtype:
            quantized = MXFP8Tensor(
                parameter.to_local().shape, parameter.dtype, quantizer=quantizer,
                row_data=quantized.row_data, row_scale=quantized.row_scale,
                col_data=quantized.col_data, col_scale=quantized.col_scale,
            )
        owner.set_local_tensor_extension(quantized)

    def _save_floating_weights(unused_module: nn.Module, state_dict: dict, prefix: str, unused_metadata: dict) -> None:
        """Export the original floating model schema instead of physical MX buffers."""
        for name, (update, dtype) in bindings.items():
            state_dict[prefix + name] = update.detach().to(dtype=dtype)

    @torch.no_grad()
    def _load_floating_weights(unused_module: nn.Module, state_dict: dict, prefix: str, *unused_args: Any) -> None:
        """Seed retained updates before model copying; exact masters load afterwards."""
        for name, (update, _) in bindings.items():
            if prefix + name in state_dict:
                source = _resolve_local_tensor(prefix + name, state_dict[prefix + name], update)
                _copy_tensor(update, source)

    model.register_state_dict_post_hook(_save_floating_weights)
    model.register_load_state_dict_pre_hook(_load_floating_weights)
    return wrapped
