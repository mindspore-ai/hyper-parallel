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
"""Real-token validity, independent of next-token supervision."""

from collections.abc import Mapping
from typing import Any

import torch


def sample_token_mask(sample: Mapping[str, Any]) -> torch.Tensor:
    """Return real-token validity before introducing new physical padding.

    Explicit ``token_mask`` wins; a matching 1D/2D tokenizer attention mask
    is also valid evidence. Otherwise the existing sample is treated as real.
    Never infer padding from ignored labels or the tokenizer's EOS/pad ID.
    Pre-padded providers must publish a mask to identify their existing padding.

    Args:
        sample: Encoded input IDs with optional real-token or tokenizer padding masks.

    Returns:
        A boolean tensor matching input_ids; true positions contain real input tokens.
    """
    tokens = torch.as_tensor(sample["input_ids"])
    mask = sample.get("token_mask")
    if mask is None:
        candidate = sample.get("attention_mask")
        if candidate is not None:
            candidate = torch.as_tensor(candidate)
            if candidate.shape == tokens.shape and candidate.ndim <= 2:
                mask = candidate
    if mask is None:
        return torch.ones_like(tokens, dtype=torch.bool)
    mask = torch.as_tensor(mask, device=tokens.device)
    if mask.shape != tokens.shape:
        raise ValueError("token_mask must match input_ids")
    return mask.to(torch.bool)
