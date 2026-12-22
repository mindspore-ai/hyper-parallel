# Copyright 2026 X-Square-Robot
# Copyright 2026 Huawei Technologies Co., Ltd (modifications)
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
# Derived from X-Square-Robot/wall-wm: wall_wm/model/vga/pipeline/prompter.py
# Modified by Huawei Technologies Co., Ltd. for HyperParallel integration.
# See ../NOTICE.txt and ../THIRD_PARTY_NOTICES.txt for provenance and third-party terms.
"""
Local UMT5 prompt encoding and optional precomputed text features
"""

from __future__ import annotations

import logging
import torch
import ftfy
import html
import string
import regex as re
from transformers import AutoTokenizer


def basic_clean(text):
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def canonicalize(text, keep_punctuation_exact_string=None):
    text = text.replace("_", " ")
    if keep_punctuation_exact_string:
        text = keep_punctuation_exact_string.join(
            part.translate(str.maketrans("", "", string.punctuation))
            for part in text.split(keep_punctuation_exact_string)
        )
    else:
        text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class HuggingfaceTokenizer:

    def __init__(self, name, seq_len=None, clean=None, **kwargs):
        assert clean in (None, "whitespace", "lower", "canonicalize")
        self.name = name
        self.seq_len = seq_len
        self.clean = clean

        # init tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
        self.vocab_size = self.tokenizer.vocab_size

    def __call__(self, sequence, **kwargs):
        return_mask = kwargs.pop("return_mask", False)

        # arguments
        _kwargs = {"return_tensors": "pt"}
        if self.seq_len is not None:
            _kwargs.update(
                {
                    "padding": "max_length",
                    "truncation": True,
                    "max_length": self.seq_len,
                }
            )
        _kwargs.update(**kwargs)

        # tokenization
        if isinstance(sequence, str):
            sequence = [sequence]
        if self.clean:
            sequence = [self._clean(u) for u in sequence]
        ids = self.tokenizer(sequence, **_kwargs)

        # output
        if return_mask:
            return ids.input_ids, ids.attention_mask
        else:
            return ids.input_ids

    def _clean(self, text):
        if self.clean == "whitespace":
            text = whitespace_clean(basic_clean(text))
        elif self.clean == "lower":
            text = whitespace_clean(basic_clean(text)).lower()
        elif self.clean == "canonicalize":
            text = canonicalize(basic_clean(text))
        return text


class WanPrompter:

    def __init__(self, tokenizer_path: str | None = None, text_len: int = 512,
                 skip_text_encoder: bool = False) -> None:
        """Use local UMT5 assets or cached text features for conditioning."""
        self.text_len = text_len
        self.text_encoder = None
        self.skip_text_encoder = skip_text_encoder
        self.tokenizer = None
        self.text_feature_cache = {}
        if not self.skip_text_encoder:
            self.fetch_tokenizer(tokenizer_path)

    def fetch_tokenizer(self, tokenizer_path: str | None = None) -> None:
        """Load the native tokenizer without changing its text-cleaning policy."""
        if tokenizer_path is not None:
            self.tokenizer = HuggingfaceTokenizer(
                name=tokenizer_path, seq_len=self.text_len, clean="whitespace"
            )

    def fetch_models(self, text_encoder: torch.nn.Module | None = None) -> None:
        """Bind the UMT5 encoder registered on the model pipeline."""
        self.text_encoder = text_encoder
        logging.info("[WanPrompter] Using T5 Text Encoder.")

    def load_text_feature_cache(self, cache_path):
        """Load pre-computed text feature cache from a .pt file.

        Args:
            cache_path: Path to the cache file (dict mapping prompt_str -> [1, seq, dim] tensor).
        """
        import os

        if not os.path.exists(cache_path):
            logging.warning("[WanPrompter] Cache file not found: %s", cache_path)
            return
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        if isinstance(cache, dict):
            self.text_feature_cache = cache
            logging.info(
                "[WanPrompter] Loaded %d cached text features from %s",
                len(cache),
                cache_path,
            )
        else:
            logging.warning("[WanPrompter] Invalid cache format in %s", cache_path)

    def _lookup_text_feature_cache(self, prompt, device):
        """Try to look up all prompts in the cache.

        Returns stacked tensor on success, None on any cache miss.
        """
        if not self.text_feature_cache:
            return None

        if isinstance(prompt, str):
            prompts = [prompt]
        else:
            prompts = prompt

        cached_embs = []
        for p in prompts:
            if p in self.text_feature_cache:
                cached_embs.append(self.text_feature_cache[p])
            else:
                return None

        return torch.cat(cached_embs, dim=0).to(device)

    def encode_prompt(
        self,
        prompt: str | list[str],
        positive: bool = True,
        device: str | torch.device = "cuda",
    ) -> torch.Tensor:
        """Encode prompts and zero padded tokens, or return cached features."""
        cached = self._lookup_text_feature_cache(prompt, device)
        if cached is not None:
            return cached
        if self.skip_text_encoder:
            prompts_list = [prompt] if isinstance(prompt, str) else list(prompt)
            missing = [p for p in prompts_list if p not in self.text_feature_cache]
            logging.error(
                "encode_prompt: text feature cache miss while skip_text_encoder=True. "
                "positive=%s missing=%d/%d examples=%r cache_size=%d",
                positive,
                len(missing),
                len(prompts_list),
                missing[:5],
                len(self.text_feature_cache),
            )
            raise RuntimeError(
                f"encode_prompt: cache miss; first missing prompt (repr): {missing[0]!r}"
            )

        ids, mask = self.tokenizer(
            prompt, return_mask=True, add_special_tokens=True
        )
        ids = ids.to(device)
        mask = mask.to(device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        prompt_emb = self.text_encoder(ids, mask)
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        return prompt_emb
