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
"""In-memory text prediction using the shared infer generation loop."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterator

import torch
from transformers import GenerationConfig

from hyper_parallel.infer import GenerationConfig as EngineGenerationConfig, generate
from hyper_parallel.infer.predict.batching import EncodedRequest, encode_requests, pad_batch, plan_batches
from hyper_parallel.infer.predict.generation import _build_engine_config, _copy_generation_config
from hyper_parallel.infer.predict.types import normalize_requests


def _validate_settings(batch_size: int, max_batch_tokens: int | None, bucket_by_length: bool) -> None:
    """Validate static batch limits before binding the model."""
    if (not isinstance(batch_size, int) or isinstance(batch_size, bool)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if max_batch_tokens is not None and (
            not isinstance(max_batch_tokens, int)
            or isinstance(max_batch_tokens, bool) or max_batch_tokens < 1):
        raise ValueError("max_batch_tokens must be a positive integer or None")
    if not isinstance(bucket_by_length, bool):
        raise ValueError("bucket_by_length must be a bool")


class Predictor:
    """Generate text for caller-supplied requests and return results in memory.

    Each instance processes only the requests passed to ``predict``. The caller
    owns any distribution of requests across processes and collection of results.

    Args:
        model: Materialized model with weights already restored by the caller.
        tokenizer: Tokenizer used for prompt encoding and completion decoding.
        generation_config: Optional HF generation defaults; otherwise copy the model's in-memory config.
        device: Input tensor device; defaults to the model's parameter device and does not move the model.
        rng: Optional random generator whose state advances across sampling calls.
        batch_size: Maximum number of requests per forward batch.
        max_batch_tokens: Optional maximum number of padded prompt tokens per batch.
        bucket_by_length: Whether to group requests by prompt length before generation.
        chat_template: Optional Jinja template overriding the tokenizer's template for messages.
        chat_template_kwargs: Template parameters, such as enable_thinking.
    """

    _full_prefix = False
    _alignment = 1

    def __init__(
            self, model: Any, tokenizer: Any, generation_config: GenerationConfig | None = None, *,
            device: torch.device | str | None = None, rng: torch.Generator | None = None, batch_size: int = 1,
            max_batch_tokens: int | None = None, bucket_by_length: bool = False,
            chat_template: str | None = None,
            chat_template_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Bind the model, tokenizer, and generation parameters without generating."""
        _validate_settings(batch_size, max_batch_tokens, bucket_by_length)
        if tokenizer is None:
            raise ValueError("prediction requires a tokenizer")
        self.model = model
        self.tokenizer = tokenizer
        self.generation_config = _copy_generation_config(model, generation_config)
        self.rng = rng
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.batch_size = batch_size
        self.max_batch_tokens = max_batch_tokens
        self.bucket_by_length = bucket_by_length
        self.chat_template = chat_template
        self.chat_template_kwargs = dict(chat_template_kwargs or {})

    def _generation_inputs(self, batch: list[EncodedRequest], config: EngineGenerationConfig) -> dict[str, Any]:
        """Pad a conventional generation batch to the longest prompt."""
        return pad_batch(batch, config.pad_token_id, self.device)

    def _records(
            self, batches: list[list[EncodedRequest]], configs: list[EngineGenerationConfig],
    ) -> Iterator[dict[str, Any]]:
        """Call the shared generator and decode only each row's completion span."""
        for batch, config in zip(batches, configs):
            inputs = self._generation_inputs(batch, config)
            result = generate(self.model, **inputs, generation_config=config, return_dict=True)
            sequences = result.sequences.cpu()
            prompts, generated = result.prompt_lengths.tolist(), result.generated_lengths.tolist()
            for row, encoded in enumerate(batch):
                start, count = prompts[row], generated[row]
                completion = sequences[row, start:start + count].tolist()
                yield {
                    "id": encoded.request.input_id, "ordinal": encoded.request.ordinal,
                    "generated_text": self.tokenizer.decode(completion, skip_special_tokens=True),
                    "prompt_tokens": start, "generated_tokens": count, "finish_reason": result.finish_reasons[row],
                }

    def predict(self, inputs: str | dict | list[str | dict], **generation_kwargs: Any) -> list[dict[str, Any]]:
        """Generate one completion per request without file I/O or communication.

        Args:
            inputs: One prompt string, a request dictionary with ``prompt`` or
                ``messages`` and an optional ``id``, or a list of these inputs.
            **generation_kwargs: HF parameters overriding this call's defaults. ``max_new_tokens`` takes
                precedence over ``max_length``; otherwise the latter includes the padded prompt width.
                If both are None, generate up to 256 new tokens. ``eos_token_id=None`` disables EOS stopping.

        Returns:
            Results in input order, each containing ``id``, ``ordinal``,
            ``generated_text``, ``prompt_tokens``, ``generated_tokens``, and
            ``finish_reason``. An empty input list returns an empty result list.
        """
        batches, configs = self._plan(inputs, generation_kwargs)
        return sorted(self._records(batches, configs), key=lambda record: record["ordinal"])

    def _plan(
            self, inputs: str | dict | list[str | dict], generation_kwargs: dict[str, Any],
    ) -> tuple[list[list[EncodedRequest]], list[EngineGenerationConfig]]:
        """Validate the whole request and resolve per-batch generation limits."""
        requests = normalize_requests(inputs)
        if not requests:
            return [], []
        config, max_length = _build_engine_config(
            self.generation_config, self.tokenizer, self.rng, generation_kwargs,
        )
        if self._full_prefix and config.use_cache:
            raise ValueError("Full-prefix prediction requires use_cache=False")
        encoded = encode_requests(requests, self.tokenizer, self.chat_template, self.chat_template_kwargs)
        batches = list(plan_batches(
            encoded, batch_size=self.batch_size, max_batch_tokens=self.max_batch_tokens,
            bucket_by_length=self.bucket_by_length, require_equal_length=self._full_prefix,
            alignment=self._alignment,
        ))
        configs = []
        for batch in batches:
            if max_length is None:
                configs.append(config)
                continue
            prompt_width = max(len(item.token_ids) for item in batch)
            if prompt_width >= max_length:
                raise ValueError("max_length must exceed every batch's padded prompt length")
            configs.append(replace(config, max_new_tokens=max_length - prompt_width))
        return batches, configs
