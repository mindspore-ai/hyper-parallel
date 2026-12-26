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
"""Local depthwise causal convolution with optional CP history."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from hyper_parallel.components.ops import causal_conv1d

if TYPE_CHECKING:
    from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import (
        PackedSequenceInfo,
    )


def validate_causal_convolution(convolution: nn.Conv1d, *, require_activation: bool = False) -> None:
    """Reject source convolutions whose semantics differ from the supported causal kernel.

    Args:
        convolution: Source depthwise short convolution.
        require_activation: KDA source ShortConv declares its SiLU activation.
    """
    if convolution.stride != (1,):
        raise ValueError("Linear-attention ShortConv requires stride=1")
    if convolution.groups != convolution.in_channels or convolution.out_channels != convolution.in_channels:
        raise ValueError("Linear-attention ShortConv requires depthwise equal input/output channels")
    padding = (convolution.kernel_size[0] - 1) * convolution.dilation[0]
    if convolution.padding != (padding,) or convolution.padding_mode != "zeros":
        raise ValueError("Linear-attention ShortConv requires causal zero padding")
    if require_activation and getattr(convolution, "activation", None) not in ("silu", "swish"):
        raise ValueError("KDA ShortConv requires a declared SiLU/Swish activation")


def run_causal_short_conv(
    tensor: torch.Tensor,
    convolution: nn.Conv1d,
    halo: torch.Tensor | None = None,
    sequence_info: PackedSequenceInfo | None = None,
) -> torch.Tensor:
    """Apply one local ShortConv, optionally with a preceding-rank halo.

    Args:
        tensor: Tensor to reshape or redistribute without changing token order.
        convolution: Depthwise causal convolution module providing weights and activation.
        halo: Optional predecessor tokens required by the convolution.
        sequence_info: Immutable document metadata for this local token interval.
    """
    dilation = convolution.dilation[0]
    if halo is None:
        return causal_conv1d(tensor, convolution.weight, convolution.bias, sequence_info, dilation=dilation)

    width = (convolution.kernel_size[0] - 1) * dilation
    if halo.shape != (tensor.shape[0], width, tensor.shape[2]):
        raise ValueError("Convolution halo must cover exactly the preceding receptive field")
    prefix = width
    if sequence_info is not None:
        prefix = min(width, sequence_info.preceding_sample_tokens)
        sequence_info = sequence_info.interval(sequence_info.start - prefix, sequence_info.end)
    # Keep an empty slice in the graph so every rank participates in the halo backward.
    extended = torch.cat((halo[:, width - prefix:], tensor), dim=1)
    result = causal_conv1d(extended, convolution.weight, convolution.bias, sequence_info, dilation=dilation)
    return result[:, prefix:]
