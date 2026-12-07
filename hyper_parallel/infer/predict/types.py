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
"""In-memory request validation for text prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PredictionRequest:
    """One uniquely identified request with stable input ordering."""

    input_id: str | int
    ordinal: int
    prompt: str | None = None
    messages: list[dict[str, Any]] | None = None


def _validate_messages(messages: Any, ordinal: int) -> None:
    """Accept text histories while preserving template-specific message fields."""
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"input record {ordinal}: messages must be a non-empty list")
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"input record {ordinal}: unsupported message role")
        content = message.get("content")
        if not isinstance(content, str) and not (
                content is None and message["role"] == "assistant" and message.get("tool_calls")):
            raise ValueError(f"input record {ordinal}: only text messages are supported")


def _request(value: Any, ordinal: int) -> PredictionRequest:
    """Validate one text or chat request and assign its input position."""
    if isinstance(value, str):
        value = {"prompt": value}
    if not isinstance(value, dict):
        raise ValueError(f"input record {ordinal} must be text or a request dictionary")
    input_id = value.get("id", ordinal)
    if type(input_id) not in (str, int) or input_id == "":
        raise ValueError(f"input record {ordinal}: id must be a non-empty string or integer")
    if ("prompt" in value) == ("messages" in value):
        raise ValueError(f"input record {ordinal}: supply exactly one of prompt or messages")
    prompt, messages = value.get("prompt"), value.get("messages")
    if "prompt" in value:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"input record {ordinal}: prompt must be non-empty text")
    else:
        _validate_messages(messages, ordinal)
    return PredictionRequest(input_id, ordinal, prompt, messages)


def normalize_requests(inputs: str | dict | list[str | dict]) -> list[PredictionRequest]:
    """Normalize caller-owned inputs and validate every request before generation.

    Args:
        inputs: One prompt or request dictionary, or a list of either. A request
            dictionary contains exactly one of ``prompt`` or ``messages`` and
            an optional unique string or integer ``id``.

    Returns:
        Validated requests with zero-based ordinals and default IDs in input order.
        An empty input list produces an empty request list.
    """
    values = inputs if isinstance(inputs, list) else [inputs]
    requests = [_request(value, ordinal) for ordinal, value in enumerate(values)]
    seen = set()
    for request in requests:
        if request.input_id in seen:
            raise ValueError(f"duplicate prediction id: {request.input_id!r}")
        seen.add(request.input_id)
    return requests
