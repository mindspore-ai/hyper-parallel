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
"""Opt-in mHC coefficient and residual-stream optimizations for DeepSeek-V4.1."""

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41PipelinedHyperConnection
from hyper_parallel.models.replacement import module_replacement


def _local(value: torch.Tensor) -> torch.Tensor:
    return value.to_local() if isinstance(value, DTensor) else value


def _restore(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if isinstance(reference, DTensor):
        return DTensor.from_local(value, reference.device_mesh, reference.placements)
    return value


@module_replacement
class LuyHyperConnection(DeepseekV41PipelinedHyperConnection):
    """Reuse the decoder weights with optional local mHC optimizations."""

    def __init__(
            self,
            *,
            module: nn.Module,
            module_fqn: str,
            context: Mapping[str, Any],
            fuse_sinkhorn: bool = False,
            fold_rms: bool = False,
            fuse_collapse: bool = False,
            fuse_inverse_rms: bool = False,
    ) -> None:
        """Adopt a V4.1 coefficient module and validate its optional paths."""
        del context
        if not isinstance(module, DeepseekV41PipelinedHyperConnection):
            raise TypeError(f"{module_fqn}: expected the V4.1 reference mHC coefficient module")
        super().__init__(module)
        if fuse_inverse_rms and not fold_rms:
            raise ValueError("Fused inverse RMS requires folded RMS")
        if fold_rms and any(self.input_norm.parameters()):
            raise ValueError("Folded RMS requires an unweighted input norm")
        self.norm_eps = getattr(self.input_norm, "eps", getattr(self.input_norm, "variance_epsilon", None))
        if fold_rms and self.norm_eps is None:
            raise ValueError("Folded RMS requires the input normalization epsilon")
        self.fuse_sinkhorn = fuse_sinkhorn
        self.fold_rms = fold_rms
        self.fuse_collapse = fuse_collapse
        self.fuse_inverse_rms = fuse_inverse_rms

    def make_transforms(self) -> list:
        """Reuse the source parameter names and layouts."""
        return []

    def _project_coefficients(self, hidden_streams: torch.Tensor) -> torch.Tensor:
        if not self.fold_rms:
            return super()._project_coefficients(hidden_streams)
        flattened = hidden_streams.flatten(start_dim=2).float()
        if self.fuse_inverse_rms and flattened.device.type == "npu" and flattened.shape[-1] == 32768:
            # Triton is optional until the NPU path is selected.
            from .b77_inverse_rms import inverse_rms  # pylint: disable=import-outside-toplevel

            local = _local(flattened)
            scale = _restore(inverse_rms(local.contiguous(), self.norm_eps), flattened)
        else:
            scale = torch.rsqrt(flattened.square().mean(dim=-1, keepdim=True) + self.norm_eps)
        return F.linear(flattened, self.fn.float()) * scale  # pylint: disable=not-callable

    def _normalize_residual(self, residual: torch.Tensor) -> torch.Tensor:
        local = _local(residual)
        if (self.fuse_sinkhorn and local.device.type == "npu" and local.dtype == torch.float32
                and local.shape[-2:] == (4, 4) and self.hc_sinkhorn_iters == 20):
            # Triton is optional until the NPU path is selected.
            from .b77_stable_sinkhorn import stable_sinkhorn  # pylint: disable=import-outside-toplevel

            return _restore(stable_sinkhorn(local, self.hc_sinkhorn_iters, self.hc_eps), residual)
        return super()._normalize_residual(residual)

    def collapse_input(self, streams: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Mix the four local streams before attention or FFN normalization."""
        local, local_weights = _local(streams), _local(weights)
        if (self.fuse_collapse and local.device.type == "npu" and local.dtype == torch.bfloat16
                and local.shape[-2:] == (4, 8192) and local_weights.dtype == torch.float32
                and local_weights.shape == local.shape[:-1] and local.numel()):
            # Triton is optional until the NPU path is selected.
            from .b77_collapse_streams import collapse_streams  # pylint: disable=import-outside-toplevel

            return _restore(collapse_streams(local, local_weights), streams)
        return (weights.unsqueeze(-1) * streams.float()).sum(dim=2).to(streams.dtype)
