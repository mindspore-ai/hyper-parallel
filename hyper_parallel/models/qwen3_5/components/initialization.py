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
"""Qwen3.5 head-vector initialization and compatibility with stock HF model owners."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import partial

import torch
from torch import nn
from transformers import initialization as init

from hyper_parallel import DTensor, distribute_tensor
from hyper_parallel.components.modules.attention.gated_delta_net import GatedDeltaNetModule
from hyper_parallel.components.modules.common.rms_norm import OffsetRMSNormModule
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsModule


def copy_head_values(parameter: nn.Parameter, values: torch.Tensor) -> None:
    """Write one dense draw to the current head layout without replacing the parameter.

    Args:
        parameter: Materialized decay vector with its current sharding.
        values: One sample per global value head.
    """
    if isinstance(parameter, DTensor):
        values = distribute_tensor(values.detach(), parameter.device_mesh, parameter.placements, src_data_rank=0)
    init.copy_(parameter, values)


def _hf_init(module: nn.Module, *, native, gdn, norm, experts) -> None:
    """Expose only the direct parameters consumed by the installed HF type checks."""
    # Even an unconverted HF GDN needs a layout-aware copy once FSDP has sharded A_log.
    if isinstance(module, GatedDeltaNetModule) or (isinstance(module, gdn) and isinstance(module.A_log, DTensor)):
        source = gdn
    elif isinstance(module, OffsetRMSNormModule):
        source = norm
    elif experts is not None and isinstance(module, GroupedExpertsModule):
        source = experts
    else:
        native(module)
        return

    # A temporary HF type view lets different Transformers releases keep their
    # own decay sampling rules. No projections or experts are constructed.
    view = source.__new__(source)
    super(source, view).__init__()  # Only initialize nn.Module bookkeeping.
    if source is gdn:
        decay = module.A_log
        view.num_v_heads = decay.numel()
        view.dt_bias = module.dt_bias
        if isinstance(decay, DTensor) and not getattr(decay, "_is_hf_initialized", False):
            view.A_log = nn.Parameter(torch.empty(decay.shape, dtype=decay.dtype, device=decay.device))
            native(view)
            copy_head_values(decay, view.A_log)
            return
        view.A_log = decay
    elif source is norm:
        view.weight = module.weight
    else:
        view.gate_up_proj = module.gate_up_proj
        view.down_proj = module.down_proj
    native(view)


@contextmanager
def hf_initialization_context(model: nn.Module) -> Iterator[None]:
    """Adapt stock Qwen initializers while HF recursively visits replacement modules.

    Args:
        model: Materialized Qwen model, including any nested pretrained models.
    """
    # Keep optional HF modeling imports out of adapter discovery and checkpoint loading.
    from transformers.models.qwen3_5 import modeling_qwen3_5 as dense  # pylint: disable=import-outside-toplevel
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe  # pylint: disable=import-outside-toplevel

    with ExitStack() as restore:
        for owner in model.modules():
            native = getattr(owner, "_init_weights", None)
            policy = getattr(native, "__func__", None)
            if policy is dense.Qwen3_5PreTrainedModel._init_weights:
                types = (dense.Qwen3_5GatedDeltaNet, dense.Qwen3_5RMSNorm, None)
            elif policy is moe.Qwen3_5MoePreTrainedModel._init_weights:
                types = (moe.Qwen3_5MoeGatedDeltaNet, moe.Qwen3_5MoeRMSNorm, moe.Qwen3_5MoeExperts)
            else:
                continue
            if "_init_weights" in vars(owner):
                restore.callback(setattr, owner, "_init_weights", native)
            else:
                restore.callback(delattr, owner, "_init_weights")
            owner._init_weights = partial(  # pylint: disable=protected-access
                _hf_init, native=native, gdn=types[0], norm=types[1], experts=types[2],
            )
        yield
