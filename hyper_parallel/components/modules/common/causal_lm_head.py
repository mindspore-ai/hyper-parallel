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
"""Public vocabulary projection and pre-shifted chunked cross-entropy family."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components.losses.chunked_cross_entropy import ChunkedCausalLMOutput, chunked_cross_entropy
from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.models.replacement import module_replacement


class CausalLMHeadModule(nn.Linear):
    """Own the vocabulary weight while supporting logits and memory-bounded CE.

    Inheriting Linear retains HF initialization and embedding tying semantics.
    Source adoption allocates no replacement weight and changes no parameter key.
    """

    supports_chunked_cross_entropy = True

    def __init__(
        self, in_features: int, out_features: int, bias: bool = False,
        device: torch.device | str | None = None, dtype: torch.dtype | None = None,
    ) -> None:
        """Construct the bias-free vocabulary projection with the Linear interface."""
        if bias:
            raise ValueError("CausalLMHead requires a bias-free Linear")
        super().__init__(in_features, out_features, bias=False, device=device, dtype=dtype)

    def make_transforms(self) -> list:
        """Projection names and shapes are unchanged."""
        return []

    def forward(
        self,
        input: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        chunk_size: int = 1024,
        ignore_index: int = -100,
        fp32_accum: bool = False,
        skip_ignored_tokens: bool = True,
    ) -> torch.Tensor | ChunkedCausalLMOutput:
        """Project to logits or compute summed CE from already aligned targets.

        Targets are pre-shifted by the data owner; this component never shifts a
        locally sharded sequence. Chunked mode never creates full-sequence logits.

        Args:
            input: Hidden states to project.
            targets: Aligned next-token labels, or None to return logits.
            loss_mask: Optional mask selecting supervised targets.
            chunk_size: Maximum sequence rows per batch item in one projection.
            ignore_index: Target value excluded from the loss and token count.
            fp32_accum: Accumulate low-precision weight gradients across chunks in FP32.
            skip_ignored_tokens: Allow eager projection to skip rows with ignored targets.

        Returns:
            Logits without targets, otherwise the summed loss and count of supervised tokens.
        """
        if targets is None:
            if loss_mask is not None:
                raise ValueError("loss_mask requires aligned targets")
            return F.linear(input, self.weight)  # pylint: disable=not-callable
        if loss_mask is not None:
            if loss_mask.shape != targets.shape:
                raise ValueError("loss_mask and targets must have identical shapes")
            targets = targets.masked_fill(~loss_mask.bool(), ignore_index)
        loss = chunked_cross_entropy(
            input, targets, self.weight, chunk_size=chunk_size, ignore_index=ignore_index, fp32_accum=fp32_accum,
            skip_ignored_tokens=skip_ignored_tokens,
        )
        return ChunkedCausalLMOutput(loss_sum=loss, valid_token_count=(targets != ignore_index).sum())


def _build_causal_lm_head(
    member: type[CausalLMHeadModule], *, config: Any, module: nn.Module | None, context: Any,
    in_features: int | None = None, out_features: int | None = None, bias: bool = False,
    device: torch.device | str | None = None, dtype: torch.dtype | None = None,
) -> CausalLMHeadModule:
    """Build the vocabulary projection or reuse a source weight, including tied embeddings."""
    del config, context
    if module is None:
        for name, value in (("in_features", in_features), ("out_features", out_features)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        return member(in_features, out_features, bias=bias, device=device, dtype=dtype)
    if in_features is not None or out_features is not None or bias or device is not None or dtype is not None:
        raise TypeError("CausalLMHead constructor arguments are only used to construct a new layer")
    if not isinstance(module, nn.Linear) or module.bias is not None:
        raise ValueError("CausalLMHead requires a bias-free Linear source")
    result = member(module.in_features, module.out_features, device="meta")
    result.weight = module.weight
    result.training = module.training
    return result


@module_replacement
def CausalLMHead(  # pylint: disable=invalid-name
    in_features: int | None = None,
    out_features: int | None = None,
    bias: bool = False,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    *,
    module: nn.Module | None = None,
    module_fqn: str = "",
    context: Any = None,
    mesh: Any = None,
) -> nn.Module:
    """Construct the tracked vocabulary-projection and chunked-CE component."""
    return build_family(
        CausalLMHead, in_features=in_features, out_features=out_features, bias=bias, device=device, dtype=dtype,
        module=module, module_fqn=module_fqn, context=context, mesh=mesh,
    )


register_module_family(
    ModuleFamily(
        name="causal_lm_head",
        baseline=CausalLMHead,
        variants={"local": "hyper_parallel.components.modules.common.causal_lm_head.CausalLMHeadModule"},
        default_variant="local", member_builder=_build_causal_lm_head,
    )
)
