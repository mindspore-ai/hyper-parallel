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
"""GLM parameter layout for local and Ulysses KDA."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.glm5_next.modeling_glm5_next import l2norm

from hyper_parallel.components.functional.kimi_delta_attention import chunk_kda
from hyper_parallel.components.functional.linear_attention_convolution import (
    fused_causal_conv1d, packed_causal_conv1d, validate_causal_convolution,
)
from hyper_parallel.components.modules.attention.kimi_delta_attention.cp_kimi_delta_attention import (
    CPKimiDeltaAttentionModule,
)
from hyper_parallel.components.modules.attention.kimi_delta_attention.kimi_delta_attention import (
    KimiDeltaAttentionModule,
)
from hyper_parallel.components.modules.attention.kimi_delta_attention.kimi_delta_attention_family import (
    kda_sharding, validate_kda_family,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.layer_adapter import adopt_source_parameters
from hyper_parallel.components.modules.attention.linear_attention_utils.parallel_layout import (
    linear_attention_local_spec,
)
from hyper_parallel.components.modules.module_family import (
    ModuleFamily, VariantRule, build_family, register_module_family,
)
from hyper_parallel.models.replacement import module_replacement


class _GlmKDASource:
    """Retain the combined convolution and nested forget-gate checkpoint paths.

    GLM owns the eager precision boundaries and convolution channel views.
    Chunk recurrence, fused kernels and CP scheduling remain in the common KDA.
    """

    conv1d: nn.Conv1d
    forget_gate: nn.Module
    b_proj: nn.Linear
    backend: str
    conv_backend: str
    chunk_size: int

    def _adopt_source(self, module: nn.Module) -> None:
        """Retain original modules and expose only the attributes needed by shared KDA."""
        owners = ("q_proj", "k_proj", "v_proj", "conv1d", "forget_gate", "b_proj",
                  "g_a_proj", "g_b_proj", "o_norm", "o_proj")
        adopt_source_parameters(self, module, owners)
        self.num_heads = self.num_k_heads = self.num_v_heads = module.num_heads
        self.head_dim = self.head_k_dim = self.head_v_dim = module.head_dim
        self.key_dim = self.value_dim = self.num_heads * self.head_dim
        self.hidden_size, self.layer_idx = module.hidden_size, module.layer_idx
        self.lower_bound = self.gate_lower_bound = module.forget_gate.safe_gate_lower_bound
        self.safe_gate, self.allow_neg_eigval, self.use_short_conv = True, False, True
        self._returns_tuple = False

    @property
    def A_log(self) -> nn.Parameter:  # pylint: disable=invalid-name
        """Expose the existing gate parameter without registering a second owner."""
        return self.forget_gate.A_log

    @property
    def dt_bias(self) -> nn.Parameter:
        """Expose the original nested bias for the shared KDA kernel."""
        return self.forget_gate.dt_bias

    def _validate_local_contract(self) -> None:
        validate_causal_convolution(self.conv1d)
        if self.backend not in ("eager", "triton", "ascendc"):
            raise ValueError("KDA backend must be eager, triton or ascendc")
        if self.backend != "eager" and (self.head_dim != 128 or self.chunk_size != 64):
            raise ValueError("Fused GLM KDA requires K=V=128 and chunk_size=64")
        if self.lower_bound is None or self.lower_bound >= 0:
            raise ValueError("GLM KDA requires its lower-bounded gate")

    def project_state_gates(self, hidden_states: torch.Tensor) -> tuple:
        """Return the nested forget projection and beta before the shared state kernel.

        Args:
            hidden_states: Local token representations.
        """
        return (self.forget_gate.f_b_proj(self.forget_gate.f_a_proj(hidden_states)), self.b_proj(hidden_states))

    def run_local_core(self, operands: tuple, info: Any, a_log: torch.Tensor | None = None,
                       dt_bias: torch.Tensor | None = None) -> torch.Tensor:
        """Match GLM's eager gate and normalization precision before the shared chunk recurrence.

        Args:
            operands: Head-shaped Q, K, V and raw forget and beta logits.
            info: Packed document boundaries, if present.
            a_log: Optional local head slice of the decay parameter.
            dt_bias: Optional local head slice of the time-step bias.
        """
        if self.backend != "eager":
            return KimiDeltaAttentionModule.run_local_core(self, operands, info, a_log, dt_bias)
        query, key, value, gate, beta = operands
        # Share each FP32 cast across both normalization branches so their gradients
        # add before rounding. GLM applies sigmoid in the projection dtype.
        return chunk_kda(
            l2norm(query.float()), l2norm(key.float()), value, gate, beta.sigmoid(),
            a_log=self.A_log if a_log is None else a_log, dt_bias=self.dt_bias if dt_bias is None else dt_bias,
            use_gate_in_kernel=True, lower_bound=self.lower_bound, chunk_size=self.chunk_size,
            backend="eager", cu_seqlens=None if info is None else info.local_offsets,
        )[0]

    def _convolve_channels(self, inputs, info, weight, bias):
        conv = self.conv1d
        if self.conv_backend != "eager":
            if info is not None:
                return packed_causal_conv1d(inputs, conv, info, weight=weight, bias=bias, backend=self.conv_backend)
            return fused_causal_conv1d(inputs, weight, bias, backend=self.conv_backend, dilation=conv.dilation[0])

        # Keep Conv1d's reduction order and weight dtype for each complete document.
        # Materializing separate BF16 taps changes both SiLU inputs and Q/K/V gradients.
        offsets = (0, inputs.shape[1]) if info is None else info.local_offsets
        values = inputs.to(weight.dtype).transpose(1, 2)
        parts = []
        for start, end in zip(offsets, offsets[1:]):
            output = torch.conv1d(values[:, :, start:end], weight, bias, stride=conv.stride,
                                  padding=conv.padding, dilation=conv.dilation, groups=inputs.shape[-1])
            parts.append(F.silu(output[:, :, :end - start]))
        mixed = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
        return mixed.transpose(1, 2).to(inputs.dtype)

    def convolve_inputs(self, operands: tuple, info: Any) -> tuple:
        """Apply the source's single depthwise convolution before splitting Q/K/V.

        Args:
            operands: Query, key and value projections.
            info: Optional packed sequence boundaries.
        """
        inputs = torch.cat(operands, dim=-1)
        mixed = self._convolve_channels(inputs, info, self.conv1d.weight, self.conv1d.bias)
        return mixed.split((self.key_dim, self.key_dim, self.value_dim), dim=-1)


class GlmKimiDeltaAttentionModule(_GlmKDASource, KimiDeltaAttentionModule):
    """GLM parameter ownership and local KDA computation."""


class CPGlmKimiDeltaAttentionModule(_GlmKDASource, CPKimiDeltaAttentionModule):
    """Reuse KDA pure Ulysses; slice the GLM combined convolution by Q/K/V bank."""

    def __init__(self, *, module: nn.Module, backend: str = "eager", module_fqn: str = "",
                 context: Any = None, ulysses_degree: None = None) -> None:
        """Keep pure Ulysses explicit when the planner constructs this member directly."""
        super().__init__(module=module, backend=backend, module_fqn=module_fqn,
                         context=context, ulysses_degree=ulysses_degree)

    def _convolve_local_heads(self, operands: tuple, info: Any) -> tuple:
        query, key, value, gate, beta = operands
        convolved = []
        conv = self.conv1d
        for bank, tensor in enumerate((query, key, value)):
            channels = tensor.shape[-1]
            start = (bank * self.cp_size + self.cp_rank) * channels
            weight = conv.weight.narrow(0, start, channels)
            bias = None if conv.bias is None else conv.bias.narrow(0, start, channels)
            convolved.append(self._convolve_channels(tensor, info, weight, bias).to(tensor.dtype))
        return *convolved, gate, beta


def _validate_glm_kda_family(*, config: Any, module: nn.Module | None, context: Any, member: Any) -> None:
    """Limit this source adapter to the validated model topology."""
    if module is None or not hasattr(module, "forget_gate"):
        raise ValueError("GLM KDA replacement requires the original GLM linear-attention module")
    if member.arguments.get("ulysses_degree") is not None:
        raise ValueError("GLM KDA currently supports pure Ulysses only")
    if member.axis_sizes["tp"] != 1:
        raise ValueError("GLM KDA currently requires TP=1")
    validate_kda_family(config=config, module=module, context=context, member=member)


@module_replacement
def GlmKimiDeltaAttention(  # pylint: disable=invalid-name
    *, module: nn.Module, module_fqn: str = "", context: Any = None, mesh: Any = None, backend: str = "eager",
    ulysses_degree: None = None,
) -> nn.Module:
    """Select a GLM source adapter; reuse the common KDA family layout and CP hooks."""
    return build_family(GlmKimiDeltaAttention, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh, backend=backend, ulysses_degree=ulysses_degree)


register_module_family(ModuleFamily(
    name="glm_kimi_delta_attention", baseline=GlmKimiDeltaAttention,
    variants={"local": f"{__name__}.GlmKimiDeltaAttentionModule",
              "cp": f"{__name__}.CPGlmKimiDeltaAttentionModule"},
    default_variant="local", parallel_axis="cp", variant_rules=(VariantRule({"parallel": True}, "cp"),),
    sharding=kda_sharding, validate=_validate_glm_kda_family, parallel_spec=linear_attention_local_spec,
))
