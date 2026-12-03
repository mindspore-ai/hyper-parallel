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
"""Loss evaluation over explicit model, data, loss and reduction dependencies."""
from __future__ import annotations

__all__ = ["LossEvalStep"]

import logging
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Callable, Dict, Iterable, Iterator, Mapping, Optional

import torch
import torch.distributed as dist

from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.evaluation.aggregation import accumulation_dtype
from hyper_parallel.evaluation.types import (
    EvalStepResult,
    EvaluationBatch,
    ReductionContext,
    LossStatistics,
)
from hyper_parallel.components.losses.token_count import count_loss_token
logger = logging.getLogger(__name__)

#: Normalization declarations a loss module may publish.
_NORMALIZATION_ALIASES = {
    "mean": "token_mean",
    "token_mean": "token_mean",
    "local_token_mean": "token_mean",
    "sum": "sum",
    "local_sum": "sum",
    "global_mean": "global_mean",
    "reduced": "global_mean",
}


def _statistic_name(key: str) -> str:
    """Map a loss dict key to its statistic name (``foundation_loss`` -> ``foundation``)."""
    return key.split("_loss", maxsplit=1)[0]


def _declared_normalization(loss_fn: Any, key: str) -> Optional[str]:
    """Read the loss module's declared normalization for one named loss.

    A loss adapter must state whether its value is a local token mean, a local
    sum, or already reduced across ranks: only a local mean can be turned into
    a token-weighted numerator by multiplying with the local valid-token count.
    An undeclared loss is refused rather than guessed at.

    Args:
        loss_fn: Configured loss module.
        key: Loss-dict key the module produced.

    Returns:
        ``"token_mean"``, ``"sum"``, ``"global_mean"``, or ``None`` when the
        module declares nothing for this key.
    """
    declaration = getattr(loss_fn, "loss_normalization", None)
    if declaration is None:
        return None
    if callable(declaration):
        declaration = declaration(key)
    if isinstance(declaration, Mapping):
        declaration = declaration.get(key)
    if declaration is None:
        return None
    normalized = str(declaration).lower()
    try:
        return _NORMALIZATION_ALIASES[normalized]
    except KeyError as exc:
        raise ValueError(
            f"loss module declared unknown normalization {declaration!r} for {key!r}; "
            "expected one of token_mean, sum, global_mean"
        ) from exc


def _declared_is_lm_nll(loss_fn: Any, key: str) -> Optional[bool]:
    """Read the loss module's boolean NLL declaration for one named loss.

    Same declaration shapes as ``loss_normalization``: one mapping or a
    callable of the loss-dict key. A module that folds an auxiliary objective
    into its reported foundation value declares ``False`` so perplexity is
    refused instead of contaminated.
    """
    declaration = getattr(loss_fn, "statistic_is_lm_nll", None)
    if declaration is None:
        return None
    if callable(declaration):
        declaration = declaration(key)
    if isinstance(declaration, Mapping):
        declaration = declaration.get(_statistic_name(key), declaration.get(key))
    if declaration is not None and not isinstance(declaration, bool):
        raise ValueError(
            f"loss module statistic_is_lm_nll for {key!r} must be bool, got {declaration!r}"
        )
    return declaration


class LossEvalStep:
    """Produce loss statistics without constructing or holding a Trainer.

    Args:
        model: Prepared model supporting keyword inputs and ``use_cache=False``.
        dataloader: Iterable of plain unshifted-label mappings or EvaluationBatch
            objects. A resettable iterable may expose ``reset()``.
        loss_fn: Callable accepting ``model_output`` and ``labels`` and declaring
            ``loss_normalization``. Existing model-bound losses must be bound by
            their owner before evaluation.
        device: Device for plain input batches and collective control tensors.
        context: Group of ranks contributing disjoint data; default is local.
        statistic_is_lm_nll: Optional explicit boolean overrides per statistic.
        forward_context: Factory for a fresh context manager around each forward.
    """

    def __init__(
            self, model: torch.nn.Module, dataloader: Iterable[Any], loss_fn: Any, *,
            device: torch.device, context: Optional[ReductionContext] = None,
            statistic_is_lm_nll: Optional[Mapping[str, bool]] = None,
            forward_context: Callable[[], AbstractContextManager] = nullcontext,
    ) -> None:
        """Bind already-created dependencies; no runtime or model is initialized."""
        if dataloader is None:
            raise ValueError("evaluation requires a DataLoader for the selected split")
        self.model = model
        self.dataloader = dataloader
        self.loss_fn = loss_fn
        self.device = device
        self.context = context if context is not None else ReductionContext()
        self.forward_context = forward_context
        self.statistic_is_lm_nll = dict(statistic_is_lm_nll or {})
        for name, flag in self.statistic_is_lm_nll.items():
            if not isinstance(flag, bool):
                raise ValueError(f"statistic_is_lm_nll override for {name!r} must be bool, got {flag!r}")
        self._iterator: Optional[Iterator[Any]] = None
        self._last_batch = None
        self._exhausted = False
        self._sequence_boundaries = None

    def reset(self) -> None:
        """Rewind the supplied iterable through its public reset hook, if any."""
        self._iterator = None
        self._last_batch = None
        self._exhausted = False
        self._sequence_boundaries = None
        reset = getattr(self.dataloader, "reset", None)
        if callable(reset):
            reset()

    def _prepare_batch(self, batch: Any) -> EvaluationBatch:
        """Accept ordinary model kwargs or an explicitly prepared batch."""
        if isinstance(batch, EvaluationBatch):
            return batch
        if not isinstance(batch, Mapping) or "labels" not in batch:
            raise ValueError("evaluation batches must be mappings with labels or EvaluationBatch objects")
        if any(key in batch for key in ("shift_labels", "loss_mask", "padding_flag", "cu_seq_lens")):
            raise ValueError("prepared or packed targets require EvaluationBatch with matching model/loss inputs")
        inputs = {key: value.to(self.device) if isinstance(value, torch.Tensor) else value
                  for key, value in batch.items()}
        return EvaluationBatch(model_inputs=inputs, loss_inputs={"labels": inputs["labels"]})

    def _statistic_is_lm_nll(self, key: str) -> bool:
        """Resolve whether one loss entry is a pure language-model NLL.

        The plain causal-LM objective is an NLL by construction: ``logits`` plus
        ``labels`` produce cross-entropy and nothing else. Auxiliary objectives
        (MoE router aux, MTP, regularizers) are reported under their own keys,
        so their presence does not change what ``foundation`` measures and does
        not disqualify its perplexity. Only a loss module that folds an aux term
        into the foundation value itself is ambiguous; such a module declares
        ``statistic_is_lm_nll=False`` for the affected key.
        """
        statistic = _statistic_name(key)
        declared = self.statistic_is_lm_nll.get(statistic)
        if declared is None:
            declared = _declared_is_lm_nll(self.loss_fn, key)
        if declared is None:
            return statistic == "foundation"
        return declared

    def _next_batch(self) -> Optional[tuple[dict, dict]]:
        """Align DP forwards and exclude exhausted lanes from statistics."""
        if self._iterator is None:
            self._iterator = iter(self.dataloader)
        active = False
        if not self._exhausted:
            batch = next(self._iterator, None)
            if batch is None:
                self._exhausted = True
            else:
                self._last_batch = self._prepare_batch(batch)
                active = self._last_batch.has_samples
        if self.context.distributed:
            # Check missing forward templates on every rank before anyone enters
            # an FSDP forward; otherwise one empty rank can strand its peers.
            state = torch.tensor([int(active), int(self._last_batch is None)], device=self.device, dtype=torch.int32)
            dist.all_reduce(state, op=dist.ReduceOp.MAX, group=self.context.group)
            if not bool(state[0]):
                return None
            if bool(state[1]):
                raise RuntimeError("an empty evaluation lane needs an EvaluationBatch with has_samples=False")
        elif not active:
            return None
        self._sequence_boundaries = self._last_batch.sequence_boundaries
        model_inputs = dict(self._last_batch.model_inputs)
        loss_inputs = dict(self._last_batch.loss_inputs)
        if not active:
            for values in (model_inputs, loss_inputs):
                for key in ("labels", "shift_labels"):
                    if key in values:
                        values[key] = torch.full_like(values[key], IGNORE_INDEX)
                if "loss_mask" in values:
                    values["loss_mask"] = torch.zeros_like(values["loss_mask"])
        return model_inputs, loss_inputs

    def __call__(self, round_index: int) -> Optional[EvalStepResult]:
        """Run one forward and return additive statistics.

        Args:
            round_index: Zero-based round number supplied by the evaluator.

        Returns:
            The step result, or ``None`` when the data source is exhausted.
        """
        del round_index
        batch = self._next_batch()
        if batch is None:
            return None
        model_inputs, loss_inputs = batch

        prepare_model_inputs = getattr(self.loss_fn, "prepare_model_inputs", None)
        if callable(prepare_model_inputs):
            model_inputs = prepare_model_inputs(model_inputs, loss_inputs)

        token_counts = count_loss_token(dict(loss_inputs))
        labels = loss_inputs.get("labels")

        model_inputs = {**model_inputs, "use_cache": False}
        with torch.no_grad(), self.forward_context():
            outputs = self.model(**model_inputs)
            if getattr(self.loss_fn, "accepts_valid_token_count", False):
                local_loss = self.loss_fn(
                    model_output=outputs, labels=labels, valid_token_count=token_counts["foundation_tokens"],
                )
            else:
                local_loss = self.loss_fn(model_output=outputs, labels=labels)
        # Free vocabulary-sized logits before any collective in aggregation.
        del outputs, model_inputs

        loss_items = dict(local_loss) if isinstance(local_loss, Mapping) else {
            "foundation_loss": local_loss
        }

        statistics: Dict[str, LossStatistics] = {}
        for key, value in loss_items.items():
            if value is None:
                continue
            statistic = _statistic_name(key)
            # ``count_loss_token`` always publishes ``foundation_tokens``; a
            # modality-specific statistic that has no count of its own cannot
            # be weighted, so it is skipped rather than silently given the text
            # count, which would report a loss over the wrong denominator.
            valid_count = token_counts.get(f"{statistic}_tokens")
            if valid_count is None:
                if statistic != "foundation":
                    logger.warning(
                        "Skipping loss %r: no valid-token count for statistic %r",
                        key,
                        statistic,
                    )
                    continue
                valid_count = token_counts["foundation_tokens"]
            pair = self._to_additive(
                value,
                valid_count,
                _declared_normalization(self.loss_fn, key),
                key,
            )
            if pair is None:
                continue
            numerator, denominator = pair
            statistics[statistic] = LossStatistics(
                numerator=numerator,
                denominator=denominator,
                is_lm_nll=self._statistic_is_lm_nll(key),
            )

        return EvalStepResult(
            statistics=statistics,
            sample_count=self._real_sample_count(loss_inputs, self._sequence_boundaries),
        )

    @staticmethod
    def _to_additive(
            value: torch.Tensor,
            valid_count: torch.Tensor,
            normalization: Optional[str],
            key: str,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Convert one local loss into a numerator/denominator pair.

        Args:
            value: Local loss value reported by the loss module.
            valid_count: Local valid-token count in the loss's own domain.
            normalization: Declared normalization, or ``None`` if undeclared.
            key: Loss key, for the error message.

        Returns:
            The additive numerator and matching denominator, or ``None`` when
            the value was already reduced and cannot be counted per rank.

        Raises:
            ValueError: The loss module declares no normalization.
        """
        if normalization is None:
            raise ValueError(
                f"loss {key!r} has no declared normalization, so evaluation cannot "
                "weight it. Declare `loss_normalization` on the loss module as "
                "token_mean, sum, or global_mean"
            )
        dtype = accumulation_dtype(value.device)
        denominator = valid_count.detach().to(device=value.device)
        detached = value.detach().to(dtype=dtype)
        if normalization == "global_mean":
            # Already reduced across contributors: counting it again per rank
            # would multiply the result by the group size.
            return None
        numerator = detached if normalization == "sum" else detached * denominator.to(dtype=dtype)
        # Mean CE over an all-ignored batch is NaN; zero weight contributes zero.
        numerator = torch.where(denominator > 0, numerator, torch.zeros_like(numerator))
        return numerator, denominator

    @staticmethod
    def _real_sample_count(
            loss_inputs: Mapping[str, Any], sequence_boundaries: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Count real samples in one prepared batch, excluding dummy rows.

        The count stays a device scalar: with background prefetching and many
        batches, one host synchronization per batch costs more than the whole
        reduction it feeds. The evaluator sums these scalars at the end.
        """
        labels = loss_inputs.get("labels")
        if labels is None:
            raise ValueError(
                "evaluation requires 'labels' in the prepared batch to count real "
                "samples; the configured loss recipe must publish them"
            )
        padding_flag = loss_inputs.get("padding_flag")
        if padding_flag is not None and bool(padding_flag):
            return labels.new_zeros((), dtype=torch.int64)
        targets = loss_inputs.get("shift_labels")
        loss_mask = loss_inputs.get("loss_mask")
        if targets is None:
            targets = labels[..., 1:]
            if loss_mask is not None:
                loss_mask = loss_mask[..., 1:]
        valid = targets.ne(IGNORE_INDEX)
        if loss_mask is not None:
            valid = valid & loss_mask.to(torch.bool)
        if sequence_boundaries is not None:
            if loss_inputs.get("shift_labels") is None:
                valid = torch.nn.functional.pad(valid, (1, 0), value=False)
            boundaries = sequence_boundaries.to(device=valid.device, dtype=torch.long)
            prefix = torch.cat((valid.new_zeros(1, dtype=torch.long), valid.reshape(-1).long().cumsum(0)))
            counts = prefix[boundaries[1:]] - prefix[boundaries[:-1]]
            return counts.gt(0).sum()
        # A sample counts once if any of its targets is valid; a fully masked
        # sample contributes a zero numerator and zero denominator alike.
        return valid.any(dim=-1).sum()
