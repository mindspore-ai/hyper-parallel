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
from torch import distributed as dist, nn

from hyper_parallel.components.losses.chunked_cross_entropy import ChunkedCausalLMOutput, chunked_cross_entropy
from hyper_parallel.components.modules.linear import Linear
from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.components.quantization.tensor import QuantizedTensor
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.fully_shard.extension import FSDPGatherContext, fsdp_post_all_gather, fsdp_pre_all_gather
from hyper_parallel.models.replacement import module_replacement


@torch.no_grad()
def frozen_projection_weight(weight: torch.Tensor) -> torch.Tensor:
    """Materialize one detached vocabulary weight for all draft chunks and their recomputation.

    Args:
        weight: The head parameter after the backbone projection.
    """
    local = weight.to_local() if isinstance(weight, DTensor) else weight
    if not isinstance(local, QuantizedTensor):
        return (weight.full_tensor() if hasattr(weight, "full_tensor") else weight).detach()

    shard = local.weight_quantization_context
    if shard is None:
        # A gathered parameter can be released by the head before draft backward.
        return local.detach().clone()

    # The draft does not run the head's FSDP hooks. Keep both forward and dgrad payloads
    # in a separate snapshot instead of borrowing the head's reshardable buffers.
    context = FSDPGatherContext(
        shape=shard.shape, padded_shard_shape=shard.padded_shard_shape,
        reshard_after_forward=False, world_size=shard.world_size,
    )
    packed, metadata = fsdp_pre_all_gather(local, context)
    if shard.world_size > 1:
        gathered = packed.new_empty(shard.world_size * packed.numel())
        dist.all_gather_into_tensor(gathered, packed, group=shard.process_group)
    else:
        gathered = packed
    return fsdp_post_all_gather(local, gathered, metadata).detach()


def _validate_head_config(config: Any) -> None:
    """Check dimensions before allocating the vocabulary matrix."""
    for name in ("hidden_size", "vocab_size"):
        value = getattr(config, name, None)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")


class CausalLMHeadModule(Linear):
    """Own the vocabulary weight while supporting logits and memory-bounded CE.

    Inheriting Linear retains HF initialization and embedding tying semantics.
    Source adoption allocates no replacement weight and changes no parameter key.
    """

    supports_chunked_cross_entropy = True
    chunked_loss_error = "Chunk Loss does not support low-precision lm_head. Exclude lm_head from low_precision.linear"

    def __init__(self, in_features: int | None = None, out_features: int | None = None,
                 bias: bool = False, *, config: Any = None, module: nn.Linear | None = None, **kwargs: Any) -> None:
        """Accept the original config constructor as well as Linear Family dimensions."""
        if bias and module is None:
            raise ValueError("CausalLMHead requires a bias-free Linear")
        if config is not None:
            if module is not None:
                raise ValueError("provide exactly one of config or module")
            _validate_head_config(config)
            in_features, out_features = config.hidden_size, config.vocab_size
        if module is not None and (not isinstance(module, nn.Linear) or module.bias is not None):
            raise ValueError("CausalLMHead requires a bias-free Linear source")
        super().__init__(module=module, in_features=in_features, out_features=out_features, bias=False, **kwargs)
        self.supports_chunked_cross_entropy = self.strategy is None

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
    ) -> torch.Tensor | ChunkedCausalLMOutput:
        """Project to logits or compute summed CE from already aligned targets.

        Targets are pre-shifted by the data owner; this component never shifts a
        locally sharded sequence. Chunked mode never creates full-sequence logits.
        """
        if targets is None:
            if loss_mask is not None:
                raise ValueError("loss_mask requires aligned targets")
            return super().forward(input)
        if self.strategy is not None:
            raise ValueError(self.chunked_loss_error)
        if loss_mask is not None:
            if loss_mask.shape != targets.shape:
                raise ValueError("loss_mask and targets must have identical shapes")
            targets = targets.masked_fill(~loss_mask.bool(), ignore_index)
        loss = chunked_cross_entropy(input, targets, self.weight, chunk_size=chunk_size, ignore_index=ignore_index)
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
        return member.from_shape(in_features, out_features, bias=bias, device=device, dtype=dtype)
    if in_features is not None or out_features is not None or bias or device is not None or dtype is not None:
        raise TypeError("CausalLMHead constructor arguments are only used to construct a new layer")
    if not isinstance(module, nn.Linear) or module.bias is not None:
        raise ValueError("CausalLMHead requires a bias-free Linear source")
    return member.from_linear(module)


@module_replacement
def CausalLMHead(  # pylint: disable=invalid-name
    in_features: int | None = None,
    out_features: int | None = None,
    bias: bool = False,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    *,
    module: nn.Module | None = None,
    model_config: Any = None,
    module_fqn: str = "",
    context: Any = None,
    mesh: Any = None,
) -> nn.Module:
    """Construct the tracked vocabulary-projection and chunked-CE component."""
    if model_config is not None:
        if in_features is not None or out_features is not None or module is not None:
            raise ValueError("Provide dimensions, a model config or a source module separately")
        _validate_head_config(model_config)
        in_features, out_features = model_config.hidden_size, model_config.vocab_size
    head = build_family(
        CausalLMHead, in_features=in_features, out_features=out_features, bias=bias, device=device, dtype=dtype,
        module=module, module_fqn=module_fqn, context=context, mesh=mesh,
    )
    if getattr(model_config, "tie_word_embeddings", False) and head.strategy is not None:
        raise ValueError("Low-precision lm_head does not support tied input embeddings")
    return head


register_module_family(
    ModuleFamily(
        name="causal_lm_head",
        baseline=CausalLMHead,
        variants={"local": "hyper_parallel.components.modules.common.causal_lm_head.CausalLMHeadModule"},
        default_variant="local", member_builder=_build_causal_lm_head,
    )
)
