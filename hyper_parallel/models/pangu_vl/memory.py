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
"""Four-stream hyper-connections and PanGu n-gram memory."""

from math import isqrt

import numpy as np
import torch
from torch import Tensor, nn

from hyper_parallel.components.functional.sinkhorn import sinkhorn
from hyper_parallel.components.modules.engram.engram import validate_engram_layout
from hyper_parallel.core.dtensor.dtensor import DTensor, distribute_tensor
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.vocab_parallel import VocabPartition, vocab_lookup
from hyper_parallel.models.pangu_vl.configuration_pangu_vl import PanguVLConfig


class StreamMixer(nn.Module):
    """Use only the input gates for the final four-to-one readout."""

    def __init__(self, width: int, layer: int | None = None) -> None:
        super().__init__()
        self.readout = layer is None
        self.phi = nn.Linear(4 * width, 4 if self.readout else 24, bias=False)
        self.gamma = nn.Parameter(torch.empty(4 * width))
        self.alpha = nn.Parameter(torch.empty(1 if self.readout else 3))
        self.layer = layer
        self.beta = nn.Parameter(torch.empty(self.phi.out_features))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Restore branch coefficients after empty materialization."""
        self.gamma.fill_(0.1)
        self.alpha.fill_(0.01)
        self.beta.zero_()
        if self.layer is not None:
            beta = torch.zeros(24, dtype=self.beta.dtype, device=self.beta.device)
            beta[self.layer % 4] = 1
            beta[8:].view(4, 4).fill_diagonal_(1)
            if isinstance(self.beta, DTensor):
                beta = distribute_tensor(beta, self.beta.device_mesh, self.beta.placements)
            self.beta.copy_(beta)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Reduce streams and prepare post gates and the residual mixing matrix."""
        flat = x.flatten(-2).float()
        normalized = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6) * self.gamma.float()
        logits = self.phi(normalized.to(x.dtype)).float()
        pre = torch.sigmoid(logits[..., :4] * self.alpha[0] + self.beta[:4]) + 1e-6
        reduced = (x.float() * pre.unsqueeze(-1)).sum(-2).to(x.dtype)
        if self.readout:
            return reduced, None, None
        post = 2 * torch.sigmoid(logits[..., 4:8] * self.alpha[1] + self.beta[4:8])
        mix = logits[..., 8:] * self.alpha[2] + self.beta[8:]
        return reduced, post.unsqueeze(-1), sinkhorn(mix.unflatten(-1, (4, 4)), 20, 1e-6)


def _buckets(start, count):
    primes = []
    while len(primes) < count:
        if all(start % i for i in range(2, isqrt(start) + 1)):
            primes.append(start)
        start += 1
    return primes


class NgramMemory(nn.Module):
    """Hash local document prefixes and gate a shared value into four streams."""

    def __init__(self, config: PanguVLConfig, layer: int) -> None:
        super().__init__()
        primes = _buckets(config.bucket_size, 3 * config.ngram_heads)
        rng = np.random.default_rng(42 + 10007 * layer)
        bound = np.iinfo(np.int64).max // primes[-1] // 2
        self.multipliers = tuple(int(i) * 2 + 1 for i in rng.integers(0, bound, 4, dtype=np.int64))
        self.primes = tuple(primes)
        rows = (sum(primes) + 127) // 128 * 128
        self.logical_num_embeddings = sum(primes)
        self.padded_num_embeddings = rows
        self.partition = None
        self.embed = nn.Embedding(rows, config.head_width)
        self.wkv = nn.Linear(len(primes) * config.head_width, config.hidden_size * 5, bias=False)
        self.query_scale = nn.Parameter(torch.ones(4, config.hidden_size))
        self.key_scale = nn.Parameter(torch.ones(4, config.hidden_size))

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Route only the embedding rows through the vocabulary mesh."""
        return ParallelModuleSpec("pangu_vl.memory", "mesh", {"forward": ("x", "ids", "segments", "span")},
                                  validate=validate_engram_layout,
                                  options={"parameter_axes": {"embed.weight": "vp"}})

    def bind_parallel(self, binding) -> None:
        """Borrow the stage vocabulary partition for sparse row requests."""
        mesh = binding.mesh_binding.mesh_context
        self.partition = VocabPartition.from_mesh(mesh, self.logical_num_embeddings, self.padded_num_embeddings)

    def indices(self, ids: Tensor, segments: Tensor) -> Tensor:
        """Compute distinct prime remainders and packed embedding offsets."""
        rolling = ids.long() * self.multipliers[0]
        mixes = []
        for shift in range(1, 4):
            valid = (torch.arange(ids.size(1), device=ids.device) >= shift) & (segments == segments.roll(shift, 1))
            previous = ids.long().roll(shift, 1).masked_fill(~valid, 0)
            rolling = rolling ^ (previous * self.multipliers[shift])
            mixes.append(rolling)
        primes = ids.new_tensor(self.primes, dtype=torch.long)
        offsets = primes.cumsum(0) - primes
        hashed = torch.stack(mixes, -1).unsqueeze(-1) % primes.view(3, -1)
        return hashed.flatten(-2) + offsets

    def forward(self, x: Tensor, ids: Tensor, segments: Tensor, span: slice = slice(None)) -> Tensor:
        """Return the gated update before sandwich normalization and residual addition."""
        hidden = x.size(-1)
        indices = self.indices(ids, segments)[:, span].contiguous()
        if self.partition is not None and self.partition.vp_size > 1:
            rows = vocab_lookup(indices, self.embed, partition=self.partition)
        else:
            rows = self.embed(indices)
        kv = self.wkv(rows.flatten(-2))
        key, value = kv.split((4 * hidden, hidden), -1)
        key = key.unflatten(-1, (4, hidden)).float()
        query = x.float()
        query = query * torch.rsqrt(query.square().mean(-1, keepdim=True) + 1e-5) * self.query_scale
        key = key * torch.rsqrt(key.square().mean(-1, keepdim=True) + 1e-5) * self.key_scale
        score = (query * key).sum(-1) * hidden ** -0.5
        gate = (score.sign() * score.abs().clamp_min(1e-6).sqrt()).sigmoid()
        return (gate.unsqueeze(-1) * value.unsqueeze(-2)).to(x.dtype)
