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
"""Evaluate existing model and data objects without a Trainer or configuration."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager, nullcontext
from itertools import chain
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.evaluation.evaluator import EvaluationReport, Evaluator
from hyper_parallel.evaluation.loss_step import LossEvalStep
from hyper_parallel.evaluation.metrics import LossMetric, Metric, PerplexityMetric
from hyper_parallel.evaluation.types import EvaluationBatch, ReductionContext

__all__ = ["evaluate"]


def _validate_run(max_batches: int | None, context: ReductionContext | None) -> None:
    """Reject invalid limits or ambiguous multi-process ownership before forward."""
    if max_batches is not None and (
        not isinstance(max_batches, int) or isinstance(max_batches, bool) or max_batches < 1
    ):
        raise ValueError("max_batches must be a positive integer or None")
    if context is None and dist.is_initialized() and dist.get_world_size() > 1:
        raise ValueError("multi-process evaluation requires an explicit ReductionContext")


def evaluate(
    model: torch.nn.Module,
    dataloader: Iterable[dict[str, Any] | EvaluationBatch],
    loss_fn: Callable,
    *,
    metrics: Sequence[Metric] | None = None,
    max_batches: int | None = None,
    device: torch.device | str | None = None,
    context: ReductionContext | None = None,
    forward_context: Callable[[], AbstractContextManager] = nullcontext,
) -> EvaluationReport:
    """Run bounded loss evaluation using already-created dependencies.

    Args:
        model: Prepared causal-LM model accepting keyword inputs and use_cache.
            Its weights, device placement and sharding remain caller-owned.
        dataloader: Re-iterable batches with unshifted ``labels`` and model
            kwargs, or prepared EvaluationBatch objects. Plain top-level tensor
            fields are moved to device; prepared inputs must already be placed.
            Mask ignored targets with -100. One-shot iterators remain one-shot.
        loss_fn: Loss adapter accepting ``model_output`` and ``labels`` with an
            explicit ``loss_normalization`` declaration. ModelOutputLoss reads
            model-computed loss; bound adapters must already be initialized.
            Folded auxiliary objectives must declare statistic_is_lm_nll=False.
        metrics: Metric objects; defaults to fresh LossMetric and PerplexityMetric.
            Their state is reset for each run and output keys must be unique.
        max_batches: Positive per-rank forward limit, or None until exhaustion.
        device: Input/statistics device; inferred from the first model parameter
            or buffer, falling back to CPU for stateless models.
        context: Explicit disjoint-contributor group for multi-process runs.
            Evaluation neither initializes nor destroys process groups or
            shards data. Empty distributed lanes must supply a dummy
            EvaluationBatch with has_samples=False for aligned forwards.
        forward_context: Fresh forward context factory, e.g. caller-owned AMP.

    Returns:
        Token-weighted metrics and evaluation counts/timing.

    Raises:
        ValueError: Invalid limit, missing distributed context or empty metrics.
        TypeError: A supplied metric is not a Metric instance.

    Note:
        Runs with gradients disabled and restores every submodule's original
        training flag, including after failure. It does not reload weights,
        construct an optimizer or change the process-wide runtime.
    """
    _validate_run(max_batches, context)
    context = context if context is not None else ReductionContext()
    if device is None:
        tensor = next(chain(model.parameters(), model.buffers()), None)
        device = tensor.device if tensor is not None else torch.device("cpu")
    device = torch.device(device)
    metric_list = [LossMetric(), PerplexityMetric()] if metrics is None else list(metrics)
    if any(not isinstance(metric, Metric) for metric in metric_list):
        raise TypeError("metrics must contain evaluation.Metric instances")
    step = LossEvalStep(model, dataloader, loss_fn, device=device, context=context, forward_context=forward_context)
    evaluator = Evaluator(step, metric_list, context, device)
    training_states = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            return evaluator.run(max_batches)
    finally:
        for module, was_training in training_states:
            module.training = was_training
