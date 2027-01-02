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
"""Qwen4 per-layer embeddings with HyperParallel causal convolution."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers, _find_nth_prime_after

from hyper_parallel.components.functional.linear_attention_convolution import run_causal_short_conv
from hyper_parallel.components.modules.common.gated_residual import _GroupedOffsetRMSNorm


class NGramEmbedding(nn.Module):
    """Hash EOS-delimited token histories into the released PLE table layout."""

    def __init__(self, config: Qwen4MoeTextConfig, index: int) -> None:
        """Allocate a padded table and persistent per-head hash metadata."""
        super().__init__()
        self.order = config.ngram_size
        self.heads = config.heads_per_ngram
        self.eos = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
        count = (self.order - 1) * self.heads
        self.sizes = [_find_nth_prime_after(config.ngram_vocab_size_base - 1, index * count + i + 1)
                      for i in range(count)]
        self.hash_args = (config.vocab_size, self.order, index, config.seed)
        self.register_buffer("layer_multipliers", torch.empty(self.order, dtype=torch.long))
        self.register_buffer("ngram_heads_vocab_sizes", torch.empty(count, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.empty(count, dtype=torch.long))
        divisor = config.make_ngram_vocab_size_divisible_by
        rows = math.ceil(sum(self.sizes) / divisor) * divisor
        self.ngram_embedding = nn.Embedding(rows, config.ple_embed_dim // count)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize persistent metadata on fresh construction and after to_empty."""
        self.layer_multipliers.copy_(_build_layer_multipliers(*self.hash_args))
        sizes = self.ngram_heads_vocab_sizes.new_tensor(self.sizes)
        self.ngram_heads_vocab_sizes.copy_(sizes)
        self.ngram_heads_offsets.copy_(sizes.cumsum(0) - sizes)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Look up all n-gram heads without crossing EOS boundaries.

        Args:
            ids: Token IDs of shape [batch, sequence].
        """
        ids = ids.long()
        mixed = ids * self.layer_multipliers[0]
        history = ids
        previous = F.pad(ids[:, :-1], (1, 0), value=self.eos)
        blocks = []
        for offset in range(1, self.order):
            history = F.pad(history[:, :-1], (1, 0), value=self.eos)
            history = history.masked_fill(previous == self.eos, self.eos)
            mixed = mixed ^ (history * self.layer_multipliers[offset])
            heads = slice((offset - 1) * self.heads, offset * self.heads)
            blocks.append(mixed.unsqueeze(-1) % self.ngram_heads_vocab_sizes[heads] + self.ngram_heads_offsets[heads])
        return self.ngram_embedding(torch.cat(blocks, dim=-1)).flatten(-2)


class PerLayerEmbedding(nn.Module):
    """Inject shared n-gram values into individually gated residual streams."""

    def __init__(self, config: Qwen4MoeTextConfig, index: int) -> None:
        """Create the stream projections and dilated depthwise short convolution."""
        super().__init__()
        self.width = config.hidden_size
        channels = config.hc_count * self.width
        self.ple_embedding = NGramEmbedding(config, index)
        self.key_proj = nn.Linear(config.ple_embed_dim, channels, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, self.width, bias=False)
        self.norm_key = _GroupedOffsetRMSNorm(channels, self.width, config.rms_norm_eps)
        self.norm_query = _GroupedOffsetRMSNorm(channels, self.width, config.rms_norm_eps)
        self.norm_conv = _GroupedOffsetRMSNorm(channels, self.width, config.rms_norm_eps)
        self.conv1d = nn.Conv1d(channels, channels, config.ple_conv_kernel_size, groups=channels,
                                dilation=config.ngram_size, bias=False)

    def forward(self, hidden: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Combine hashed lexical features and causal context.

        Args:
            hidden: Flattened hyper-connection streams.
            ids: Original input tokens.
        """
        embedding = self.ple_embedding(ids).to(self.key_proj.weight.dtype)
        keys = self.norm_key(self.key_proj(embedding))
        scores = (keys * self.norm_query(hidden)).unflatten(-1, (-1, self.width)).sum(-1, keepdim=True)
        scores = scores / math.sqrt(self.width)
        gates = (scores.sign() * scores.abs().clamp_min(1e-6).sqrt()).sigmoid()
        projected = self.value_proj(embedding)
        values = (gates.to(projected.dtype) * projected.unsqueeze(-2)).flatten(-2)
        return values + run_causal_short_conv(self.norm_conv(values), self.conv1d)
