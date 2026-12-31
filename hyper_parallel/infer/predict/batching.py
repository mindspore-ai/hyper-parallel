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
"""Static request encoding and padded-token-budget batching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import torch

from hyper_parallel.infer.predict.types import PredictionRequest


@dataclass
class EncodedRequest:
    """Request identity paired with the complete encoded prompt."""

    request: PredictionRequest
    token_ids: list[int]


def encode_requests(
        requests: list[PredictionRequest], tokenizer: Any,
        chat_template: str | None = None, chat_template_kwargs: dict[str, Any] | None = None,
) -> list[EncodedRequest]:
    """Encode plain prompts or templated histories without truncation.

    Args:
        requests: Requests containing plain prompts or message histories.
        tokenizer: Tokenizer providing ``encode`` and ``apply_chat_template``.
        chat_template: Optional Jinja template overriding the tokenizer's template.
        chat_template_kwargs: Extra template arguments excluding reserved rendering options.

    Returns:
        Requests paired with prompt token IDs in their original order.
    """
    kwargs = dict(chat_template_kwargs or {})
    reserved = {"chat_template", "tokenize", "add_generation_prompt", "return_dict", "conversation"}
    if reserved.intersection(kwargs):
        raise ValueError("chat_template_kwargs cannot override prediction rendering arguments")
    encoded = []
    for request in requests:
        if request.messages is None:
            tokens = tokenizer.encode(request.prompt, add_special_tokens=True)
        else:
            if chat_template is None and not getattr(tokenizer, "chat_template", None):
                raise ValueError("messages require a tokenizer chat_template or an explicit chat_template")
            tokens = tokenizer.apply_chat_template(
                request.messages, chat_template=chat_template, tokenize=True,
                add_generation_prompt=True, return_dict=False, **kwargs,
            )
        if not tokens:
            raise ValueError(f"request {request.input_id!r} encodes to an empty prompt")
        encoded.append(EncodedRequest(request, list(tokens)))
    return encoded


def plan_batches(
        requests: list[EncodedRequest], *, batch_size: int,
        max_batch_tokens: int | None = None, bucket_by_length: bool = False,
        require_equal_length: bool = False, alignment: int = 1,
) -> Iterator[list[EncodedRequest]]:
    """Yield batches bounded by both request count and padded prompt token count.

    Args:
        requests: Encoded requests supplied by the caller.
        batch_size: Maximum number of requests in one batch.
        max_batch_tokens: Optional maximum number of padded prompt tokens per batch.
        bucket_by_length: Whether to sort requests by ascending prompt length.
        require_equal_length: Split on width changes to keep logical prefixes unpadded.
        alignment: Physical row alignment required by the batch runtime.

    Yields:
        A batch satisfying both limits, optionally ordered by ascending prompt length.
    """
    if alignment < 1:
        raise ValueError("alignment must be positive")
    ordered = sorted(requests, key=lambda value: len(value.token_ids)) if bucket_by_length else requests
    batch = []
    width = 0
    for request in ordered:
        length = len(request.token_ids)
        aligned = length + (-length % alignment)
        if max_batch_tokens is not None and aligned > max_batch_tokens:
            raise ValueError(f"request {request.request.input_id!r} exceeds max_batch_tokens")
        new_width = max(width + (-width % alignment), aligned)
        over_budget = max_batch_tokens is not None and new_width * (len(batch) + 1) > max_batch_tokens
        if batch and (len(batch) == batch_size or over_budget or (require_equal_length and width != length)):
            yield batch
            batch, width = [], 0
        batch.append(request)
        width = max(width, length)
    if batch:
        yield batch


def pad_batch(batch: list[EncodedRequest], pad_token_id: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Create left-padded model inputs without changing the tokenizer's settings.

    Args:
        batch: Non-empty batch of encoded requests.
        pad_token_id: Token ID used to fill positions before shorter prompts.
        device: Device on which to allocate the model input tensors.

    Returns:
        Long ``input_ids`` and ``attention_mask`` tensors with a shared padded width.
    """
    width = max(len(request.token_ids) for request in batch)
    ids, masks = [], []
    for request in batch:
        padding = width - len(request.token_ids)
        ids.append([pad_token_id] * padding + request.token_ids)
        masks.append([0] * padding + [1] * len(request.token_ids))
    return {
        "input_ids": torch.tensor(ids, device=device, dtype=torch.long),
        "attention_mask": torch.tensor(masks, device=device, dtype=torch.long),
    }
