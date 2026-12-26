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
"""Direct Qwen4 Exp GDN construction with local and Ulysses execution.

Upstream: https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/
qwen4_exp/modeling_qwen4_exp.py
Reference Transformers: 5.24.1 (checkpoint/precision); repository compatibility: 5.19.0.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from torch import Tensor
from transformers.activations import ACT2FN
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

from hyper_parallel.components.modules.attention.gated_delta_net import (
    GatedDeltaNet,
    GatedDeltaNetModule,
)
from hyper_parallel.components.modules.attention.gated_delta_net.cp_gated_delta_net import (
    CPGatedDeltaNetModule,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import (
    PackedSequenceInfo,
)
from hyper_parallel.components.modules.module_family import (
    build_family,
    get_module_family,
    register_module_family,
)
from hyper_parallel.components.ops import rms_norm_fp32_affine
from hyper_parallel.components.ops.factory import ops


class _GatedNorm(hf.Qwen4ExpTextRMSNormGated):
    """Normalize in FP32 and preserve HF rounding before the learned scale."""

    def forward(self, hidden_states: Tensor, gate: Tensor) -> Tensor:
        """Keep the configured gate instead of assuming SiLU."""
        values = hidden_states.float()
        normalized = rms_norm_fp32_affine(values, values.new_ones(values.shape[-1]), self.variance_epsilon)
        scaled = self.weight * normalized.to(hidden_states.dtype)
        return (scaled * ACT2FN[self.activation](gate.float())).to(hidden_states.dtype)


class _Qwen4DeltaRuleMixin:
    """Preserve the model's gate activation and the HF recurrence precision."""

    def _initialize_parameters(self, config: hf.Qwen4ExpTextConfig) -> None:
        """Borrow the HF parameter owners, including the configured output gate, exactly once."""
        source = hf.Qwen4ExpTextGatedDeltaNet(config, self.layer_idx)
        source.norm = _GatedNorm(source.head_v_dim, source.layer_norm_epsilon, source.norm.activation)
        self._adopt_source(source)

    def run_local_core(self, operands: tuple, info: PackedSequenceInfo | None) -> Tensor:
        """Normalize Q/K in FP32 after head exchange, keeping communication in the input dtype.

        Args:
            operands: Query, key, value, decay and beta for this rank's heads.
            info: Sequence boundaries for packed input, if present.
        """
        if operands[0].device.type == "npu" and self.gdn_backend != "native":
            return super().run_local_core(operands, info)
        query, key, *rest = operands
        output = super().run_local_core((query.float(), key.float(), *rest), info)
        return output.to(query.dtype)


class Qwen4ExpTextGatedDeltaNet(_Qwen4DeltaRuleMixin, GatedDeltaNetModule):
    """Qwen4 Exp local training recurrence."""

    def __init__(self, *, config: hf.Qwen4ExpTextConfig, layer_idx: int) -> None:
        """Build grouped projections directly from the text configuration."""
        self.layer_idx = layer_idx
        self.gdn_backend = ops.get_backends().get("gdn", "auto")
        super().__init__(config=config)


class Qwen4ExpCPGatedDeltaNet(_Qwen4DeltaRuleMixin, CPGatedDeltaNetModule):
    """Qwen4 Exp recurrence on a full sequence of local heads."""

    def __init__(self, *, config: hf.Qwen4ExpTextConfig, layer_idx: int,
                 ulysses_degree: int | None = None) -> None:
        """Use pure Ulysses by default, before projections and communication resources are created."""
        self.layer_idx = layer_idx
        self.gdn_backend = ops.get_backends().get("gdn", "auto")
        super().__init__(config=config, ulysses_degree=ulysses_degree)


def build_gated_delta_net(
    config: hf.Qwen4ExpTextConfig, layer_idx: int, *, context: Mapping[str, Any] | None = None,
    ulysses_degree: int | None = None,
) -> GatedDeltaNetModule:
    """Construct the appropriate GDN family member and retain its layout contract.

    Args:
        config: Text architecture with logical head counts.
        layer_idx: Decoder layer index.
        context: Parallel dimensions known during model construction.
        ulysses_degree: Head exchange degree. None uses the full CP group.
    """
    return build_family(build_gated_delta_net, config=config, layer_idx=layer_idx, context=context,
                        ulysses_degree=ulysses_degree)


register_module_family(replace(
    get_module_family(GatedDeltaNet),
    name="qwen4_exp_gated_delta_net",
    baseline=build_gated_delta_net,
    variants={"local": f"{__name__}.Qwen4ExpTextGatedDeltaNet", "cp": f"{__name__}.Qwen4ExpCPGatedDeltaNet"},
))
