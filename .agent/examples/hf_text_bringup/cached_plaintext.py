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
"""Bounded memoization of the existing deterministic plaintext transform."""
from collections import OrderedDict
from typing import Any
from hyper_parallel.data.text.text_transform import PlaintextTransform, build_text_transform


class CachedPlaintextTransform:
    """Cache identical text and return independent copies of native token tensors."""

    def __init__(self, reference: PlaintextTransform, capacity: int = 128) -> None:
        """Keep a bounded cache of deterministic native transform outputs."""
        self.reference = reference
        self.max_seq_len = reference.max_seq_len
        self.tokenizer = reference.tokenizer
        self.cache = OrderedDict()
        self.capacity = capacity

    def __call__(self, sample: Any) -> list[dict[str, Any]]:
        """Return fresh tensor copies so consumers cannot mutate cached tokens."""
        text = sample[self.reference.text_keys]
        if text not in self.cache:
            self.cache[text] = self.reference(sample)
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        self.cache.move_to_end(text)
        return [{key: value.clone() for key, value in item.items()} for item in self.cache[text]]

    def is_valid_sample(self, sample: Any) -> bool:
        """Preserve the native validity predicate and source filtering.

        Args:
            sample: Native plaintext sample supplied by the data pipeline."""
        return self.reference.is_valid_sample(sample)


def build_cached_plaintext_transform(**kwargs: Any) -> CachedPlaintextTransform:
    """Wrap only the public deterministic, single-text-field transform."""
    reference = build_text_transform(**kwargs)
    if not isinstance(reference, PlaintextTransform) or not isinstance(reference.text_keys, str):
        raise ValueError("This experiment requires native plaintext with one text key")
    return CachedPlaintextTransform(reference)
