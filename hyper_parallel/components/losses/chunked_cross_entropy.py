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
"""Trainer integration for summed, optionally vocabulary-sharded linear cross-entropy."""

from __future__ import annotations

__all__ = [
    "ChunkedCausalLMLoss",
    "ChunkedCausalLMOutput",
    "chunked_cross_entropy",
]

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch import nn
from torch.nn import functional
from transformers.utils import ModelOutput

from hyper_parallel.components.ops import VocabParallel, chunked_cross_entropy
from hyper_parallel.components.ops.chunk_loss import validate_chunk_options
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard


def _get_output_value(model_output: Any, name: str) -> Any:
    """Read one optional value from a mapping or Transformers output."""
    if isinstance(model_output, Mapping):
        return model_output.get(name)
    return getattr(model_output, name, None)


@dataclass
class ChunkedCausalLMOutput(ModelOutput):
    """Training output produced by a model-integrated Chunk Loss adapter."""

    loss_sum: torch.Tensor | None = None
    valid_token_count: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    aux_loss_coef: float | None = None
    logits: torch.Tensor | None = None
    past_key_values: Any | None = None
    hidden_states: Any | None = None
    attentions: Any | None = None
    router_logits: Any | None = None


def _parallel_projection(
    layout: VocabParallel, head: nn.Linear, input: torch.Tensor, *, targets: torch.Tensor,
    loss_mask: torch.Tensor | None = None, chunk_size: int = 1024, ignore_index: int = -100,
) -> ChunkedCausalLMOutput:
    """Run after the head's FSDP pre-hook, before any logits redistribution."""
    if loss_mask is not None:
        if loss_mask.shape != targets.shape:
            raise ValueError("loss_mask and targets must have identical shapes")
        targets = targets.masked_fill(~loss_mask.bool(), ignore_index)
    loss = chunked_cross_entropy(input, targets, head.weight, chunk_size, ignore_index, vocab_parallel=layout)
    return ChunkedCausalLMOutput(loss_sum=loss, valid_token_count=targets.ne(ignore_index).sum())


def chunked_head_loss(
    hidden: torch.Tensor, targets: torch.Tensor, head: nn.Linear, *, chunk_size: int, ignore_index: int
) -> torch.Tensor:
    """Call a TP head through its module hooks, preserving the legacy full-weight adapter path.

    Args:
        hidden: Hidden states passed to the language modeling head.
        targets: Aligned global vocabulary labels.
        head: Output projection with optional vocabulary sharding.
        chunk_size: Maximum projection or sequence exchange window.
        ignore_index: Label excluded from the summed objective.
    """
    if getattr(head, "_hp_vocab_loss", None) is not None:
        return head(hidden, targets=targets, chunk_size=chunk_size, ignore_index=ignore_index).loss_sum
    return chunked_cross_entropy(hidden, targets, head.weight, chunk_size=chunk_size, ignore_index=ignore_index)


def _bind_vocab_head(model: nn.Module, context: Any) -> None:
    head = getattr(model, "lm_head", None)
    placement = getattr(head, "_hp_vocab_input", None)
    if not isinstance(head, nn.Linear) or head.bias is not None or placement not in (Replicate(), Shard(1)):
        raise NotImplementedError("TP chunked loss requires a production Shard(0) bias-free LM head")
    mesh = context.device_mesh["tp"]
    if mesh.size() != context.tp_size:
        raise ValueError("Output head mesh size does not match TP size")
    # With a replicated input, the decoder's row-parallel exit already sums dX
    # in backward. Match an ordinary column-parallel projection at this boundary.
    layout = VocabParallel.from_mesh(
        mesh, head.out_features, placement == Shard(1), partial_hidden_grad=placement == Replicate(),
    )
    head._hp_vocab_loss = partial(_parallel_projection, layout)


class ChunkedCausalLMLoss(nn.Module):
    """Trainer-facing model-integrated Chunk Loss objective.

    The configured model-family adapter consumes the prepared model inputs,
    calls :func:`chunked_cross_entropy` before a full LM-head output exists,
    and returns :class:`ChunkedCausalLMOutput`. This module converts the local
    summed CE to one local token mean; global DP/CP weighting remains owned by
    ``mean_global_loss``.
    """

    reads_lm_head_weight = True

    def __init__(self, chunk_size: int = 1024, ignore_index: int = -100,
                 labels_are_shifted: bool = True) -> None:
        """Initialize chunk options and the dataset target alignment.

        Args:
            chunk_size: Number of token rows evaluated per CE chunk.
            ignore_index: Target value excluded from CE and token accounting.
            labels_are_shifted: Require pre-shifted targets by default. False permits raw labels
                and shifts their mask with them; explicit shift_labels always take precedence.
        """
        super().__init__()
        validate_chunk_options(chunk_size, ignore_index)
        if not isinstance(labels_are_shifted, bool):
            raise TypeError("labels_are_shifted must be a bool")
        self.chunk_size = chunk_size
        self.ignore_index = ignore_index
        self.labels_are_shifted = labels_are_shifted
        self._model_is_bound = False

    @staticmethod
    def _parallel_size(distributed_setup: Any, name: str) -> int:
        """Read one topology size from the shared mesh context."""
        mesh = getattr(distributed_setup, "mesh_context", None)
        return int(getattr(mesh, name, 1))

    def _validate_distributed_contract(self, model: nn.Module, distributed_setup: Any) -> Any:
        """Validate Trainer topology and return the optional pipeline partition."""
        from hyper_parallel.data.constants import IGNORE_INDEX  # pylint: disable=import-outside-toplevel

        if self.ignore_index != IGNORE_INDEX:
            raise ValueError(
                "ChunkedCausalLMLoss Trainer integration requires "
                f"ignore_index={IGNORE_INDEX}, got {self.ignore_index}"
            )
        if not self.labels_are_shifted and self._parallel_size(distributed_setup, "cp_size") > 1:
            raise NotImplementedError(
                "Raw-label chunked loss requires CP1; shift global labels before CP partitioning instead"
            )
        tp_size = self._parallel_size(distributed_setup, "tp_size")
        pp_size = self._parallel_size(distributed_setup, "pp_size")
        loss_parallel = bool(getattr(getattr(distributed_setup, "mesh_context", None), "loss_parallel", False))
        partition = getattr(model, "_hp_pipeline_partition", None)
        if (tp_size > 1) != loss_parallel or (pp_size != 1 and partition is None):
            raise NotImplementedError(
                "ChunkedCausalLMLoss requires loss_parallel=true exactly when tp_size>1 "
                f"and a model-owned partition for PP. Got tp_size={tp_size}, "
                f"pp_size={pp_size}, loss_parallel={loss_parallel}"
            )
        return partition

    def bind_model(self, model: nn.Module, distributed_setup: Any = None) -> None:
        """Bind the registered model-family Chunk Loss forward adapter.

        Args:
            model: Fully constructed model whose parameter structure is fixed.
            distributed_setup: Shared Trainer distributed setup.

        Raises:
            NotImplementedError: If an unsupported TP/PP/loss-parallel mode is
                active.
            ValueError: If the model family has no Chunk Loss adapter.
        """
        # Token aggregation and the model objective must count the same labels.
        partition = self._validate_distributed_contract(model, distributed_setup)
        if partition is not None and not partition.is_last:
            return
        if self._parallel_size(distributed_setup, "tp_size") > 1:
            _bind_vocab_head(model, distributed_setup.mesh_context)
        if getattr(model, "supports_chunked_loss", False):
            head = getattr(model, "lm_head", None)
            if not getattr(head, "supports_chunked_cross_entropy", False):
                raise TypeError("native chunked models must own a compatible terminal head")
            self._model_is_bound = True
            return

        # Lazy imports keep generic loss-package import independent of concrete
        # model families and their optional backend dependencies.
        from hyper_parallel.models.registry import get_model_adapter  # pylint: disable=import-outside-toplevel

        model_type = getattr(getattr(model, "config", None), "model_type", "")
        adapter_spec = get_model_adapter(model_type)
        if adapter_spec is None:
            architectures = getattr(model.config, "architectures", None) or ()
            if architectures:
                adapter_spec = get_model_adapter(architectures[0])
        provider = None if adapter_spec is None else adapter_spec.loss
        if provider is None:
            raise ValueError(
                "ChunkedCausalLMLoss requires a registered model-family loss "
                f"adapter, but model_type={model_type!r} and its architecture provide none"
            )
        adapter = provider()
        bind_chunk_loss = getattr(adapter, "bind_chunk_loss", None)
        if not callable(bind_chunk_loss):
            raise TypeError(
                f"model_type={model_type!r} loss adapter must expose bind_chunk_loss(model)"
            )
        bind_chunk_loss(model)
        self._model_is_bound = True

    def prepare_model_inputs(
        self,
        model_inputs: Mapping[str, Any],
        loss_inputs: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Move labels to the model-family no-full-logits protocol."""
        if not self._model_is_bound:
            raise RuntimeError("ChunkedCausalLMLoss must be bound before model forward")
        targets = loss_inputs.get("shift_labels")
        loss_mask = loss_inputs.get("loss_mask")
        shift_raw = not isinstance(targets, torch.Tensor) and not self.labels_are_shifted
        if shift_raw:
            targets = loss_inputs.get("labels")
        if not isinstance(targets, torch.Tensor):
            raise ValueError("ChunkedCausalLMLoss requires aligned targets: shift_labels or configured raw labels")
        if loss_mask is not None:
            if not isinstance(loss_mask, torch.Tensor) or loss_mask.shape != targets.shape:
                raise ValueError("loss_mask must be a Tensor with the same shape as targets")
        if shift_raw:
            targets = functional.pad(targets, (0, 1), value=self.ignore_index)[..., 1:].contiguous()
            if loss_mask is not None:
                loss_mask = functional.pad(loss_mask.to(torch.bool), (0, 1), value=False)[..., 1:].contiguous()

        prepared = dict(model_inputs)
        # A legacy one-dictionary caller may leave loss-only fields in
        # model_inputs. Replace them with the adapter's explicit protocol so
        # labels and masks never leak into the decoder's generic **kwargs.
        prepared.pop("labels", None)
        prepared.pop("shift_labels", None)
        prepared.pop("loss_mask", None)
        prepared.update(
            {
                "chunk_loss_targets": targets,
                "chunk_loss_mask": loss_mask,
                "chunk_loss_chunk_size": self.chunk_size,
                "chunk_loss_ignore_index": self.ignore_index,
            }
        )
        return prepared

    def forward(  # pylint: disable=unused-argument
        self,
        *,
        model_output: Any,
        labels: torch.Tensor | None,
    ) -> torch.Tensor:
        """Normalize one adapter-produced CE sum exactly once."""
        logits = _get_output_value(model_output, "logits")
        if logits is not None:
            raise ValueError(
                "ChunkedCausalLMLoss model adapter materialized logits; expected logits=None"
            )
        loss_sum = _get_output_value(model_output, "loss_sum")
        valid_token_count = _get_output_value(model_output, "valid_token_count")
        if not isinstance(loss_sum, torch.Tensor) or loss_sum.numel() != 1:
            raise ValueError("ChunkedCausalLMLoss requires a scalar Tensor loss_sum")
        if not isinstance(valid_token_count, torch.Tensor) or valid_token_count.numel() != 1:
            raise ValueError(
                "ChunkedCausalLMLoss requires a scalar Tensor valid_token_count"
            )

        denominator = valid_token_count.clamp_min(1).to(loss_sum.dtype)
        local_loss = loss_sum / denominator
        aux_loss = _get_output_value(model_output, "aux_loss")
        if aux_loss is not None:
            if not isinstance(aux_loss, torch.Tensor) or aux_loss.numel() != 1:
                raise ValueError("ChunkedCausalLMLoss aux_loss must be a scalar Tensor")
            aux_loss_coef = _get_output_value(model_output, "aux_loss_coef")
            local_loss = local_loss + float(
                0.0 if aux_loss_coef is None else aux_loss_coef
            ) * aux_loss
        return torch.where(
            valid_token_count.ne(0),
            local_loss,
            torch.zeros_like(local_loss),
        )
