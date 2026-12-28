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
"""PanGu dense and routed decoder blocks."""

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from hyper_parallel.components.modules import GroupedExperts, MLP, RMSNorm
from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.modules.moe.router import Gate
from hyper_parallel.core.dtensor.dtensor import DTensor, distribute_tensor
from hyper_parallel.models.pangu_vl.attention import LatentAttention
from hyper_parallel.models.pangu_vl.configuration_pangu_vl import PanguVLConfig
from hyper_parallel.models.pangu_vl.memory import NgramMemory, StreamMixer


def _mlp(hidden, width, context, limit=0.0):
    config = SimpleNamespace(hidden_size=hidden, intermediate_size=width, hidden_act="silu",
                             bias=False, swiglu_limit=limit)
    return MLP(config=config, context=context)


class RoutedMLP(nn.Module):
    """Modality-specific selection offsets and unbiased before-FC2 weights."""

    def __init__(self, config: PanguVLConfig, context: Mapping | None) -> None:
        super().__init__()
        # Adopt both persistent correction vectors. PanGu uses normalized SGD,
        # so the shared gate's sign-update and sequence aux policies stay disabled.
        source = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        source.hidden_size = config.hidden_size
        source.num_experts = config.num_experts
        source.top_k = config.top_k
        source.fix_router = config.fix_router
        source.scoring_func = "sigmoid"
        source.sorted_indices = True
        source.routed_scaling_factor = 2.5
        source.initializer_range = 0.01056443
        source.bias = nn.Parameter(torch.zeros(config.num_experts, dtype=torch.float32), requires_grad=False)
        source.bias_vl = nn.Parameter(torch.zeros_like(source.bias), requires_grad=False)
        self.cp_group = None
        self.record_load = True
        self.router = Gate(module=source, context=context)
        self.register_buffer("counts", torch.zeros(2, config.num_experts, dtype=torch.float32), persistent=False)
        self.shared = _mlp(config.hidden_size, config.expert_size, context, limit=10.0)
        if config.megakernel and (context or {}).get("ep_size", 1) < 2:
            raise ValueError("PanGu MegaMoE requires EP > 1")
        self.experts = GroupedExperts(config=GroupedExpertsConfig(
            config.num_experts, config.hidden_size, config.expert_size, num_layers=config.num_hidden_layers,
            init_method_std=0.001383, top_k=config.top_k, swiglu_limit=10.0, routing_weight_mode="before_fc2",
        ), context=context, megakernel=config.megakernel)

    @torch.no_grad()
    def update_bias(self) -> None:
        """Update once after local optimizer step, including all accumulated microbatches."""
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(self.counts)
        offset = self.counts.mean(-1, keepdim=True) - self.counts
        correction = offset * torch.rsqrt(offset.square().mean(-1, keepdim=True) + 1e-8)
        for bias, update in zip((self.router.bias, self.router.bias_vl), correction):
            if isinstance(bias, DTensor):
                update = update.to(bias.to_local().device)
                update = distribute_tensor(update, bias.device_mesh, bias.placements)
            bias.add_(update, alpha=0.001)
        self.counts.zero_()

    def forward(self, x: Tensor, visual: Tensor) -> tuple[Tensor, Tensor]:
        """Return combined experts and context-wide load balancing and z losses."""
        logits, weights, ids = self.router(x, image_mask=visual)
        scores = logits.sigmoid()
        modality = visual.flatten().long()
        load = torch.zeros_like(self.counts)
        slots = (modality[:, None] * scores.size(1) + ids).flatten()
        load.view(-1).scatter_add_(0, slots, torch.ones_like(slots, dtype=load.dtype))
        if self.training and self.record_load and torch.is_grad_enabled():
            self.counts.add_(load)
        probs = scores / (scores.sum(-1, keepdim=True) + 1e-20)
        total = ids.numel()
        if self.cp_group is not None:
            torch.distributed.all_reduce(load, group=self.cp_group)
            total *= self.cp_group.size()
        balance = (probs.mean(0) * load.sum(0)).sum() * scores.size(1) / total
        # PanGu penalizes the log mean exp so zero logits have zero z-loss.
        log_count = logits.new_tensor(logits.size(-1)).log()
        aux = 0.0002 * balance + 1e-6 * (logits.logsumexp(-1) - log_count).square().mean()
        return self.shared(x) + self.experts(x, ids, weights), aux


class DecoderBlock(nn.Module):
    """Sandwich-normalized attention and FFN with optional memory and mHC."""

    def __init__(self, config: PanguVLConfig, index: int, context: Mapping | None) -> None:
        super().__init__()
        width = config.hidden_size
        layer = index + 1
        self.recompute = config.recompute_blocks
        self.multistream = layer < config.num_hidden_layers
        self.routed = index not in config.dense_indices
        # Dynamic MegaMoE dispatch can grow the shared receive buffers between
        # forward and replay. Only replay attention on these layers.
        self.recompute_attention_only = self.routed and config.megakernel and not config.fix_router
        self.self_attn = LatentAttention(config, layer, context)
        self.mlp = RoutedMLP(config, context) if self.routed else _mlp(width, config.intermediate_size, context)
        self.pre = nn.ModuleList(RMSNorm(hidden_size=width, eps=1e-5, context=context) for _ in range(2))
        self.post = nn.ModuleList(RMSNorm(hidden_size=width, eps=1e-5, context=context) for _ in range(2))
        self.post[0].pangu_init_scale = 0.04364
        self.post[1].pangu_init_scale = 0.03086
        if self.multistream:
            self.mixers = nn.ModuleList(StreamMixer(width, layer) for _ in range(2))
        self.memory = None
        if index in config.engram_indices:
            self.memory = NgramMemory(config, layer)
            self.memory_norm = RMSNorm(hidden_size=width, eps=1e-5, context=context)
            self.memory_norm.pangu_init_scale = 0.04364
        self.final = nn.Identity()
        if layer in config.post_norm_layers:
            self.final = RMSNorm(hidden_size=width * (4 if self.multistream else 1), eps=1e-5, context=context)

    def forward(self, x: Tensor, ids: Tensor, visual: Tensor, segments: Tensor, angles: Tensor,
                distance: Tensor, cache: dict) -> tuple[Tensor, Tensor, dict]:
        """Keep the MTP residual single-stream and all backbone residuals four-stream."""
        if self.recompute and not self.recompute_attention_only and self.training and torch.is_grad_enabled():
            return checkpoint(self._run_block, x, ids, visual, segments, angles, distance, cache,
                              use_reentrant=False, preserve_rng_state=False,
                              context_fn=lambda: (nullcontext(), self._replay()))
        return self._run_block(x, ids, visual, segments, angles, distance, cache)

    @contextmanager
    def _replay(self):
        """Do not count the backward replay as a second routing decision."""
        if self.routed:
            self.mlp.record_load = False
        try:
            yield
        finally:
            if self.routed:
                self.mlp.record_load = True

    def _run_block(self, x, ids, visual, segments, angles, distance, cache):
        cache = dict(cache)
        span = self.self_attn.local_span(x.size(1))
        if self.memory is not None:
            update = self.memory(x, ids.masked_fill(visual, 0), segments, span)
            x = x + self.memory_norm(update).masked_fill(visual[:, span, None, None], 0)
        aux = x.new_zeros((), dtype=torch.float32)
        for branch in range(2):
            if self.multistream:
                reduced, post, mix = self.mixers[branch](x)
            else:
                reduced = x
            hidden = self.pre[branch](reduced)
            if branch == 0:
                if self.recompute and self.recompute_attention_only and self.training and torch.is_grad_enabled():
                    result = checkpoint(self.self_attn, hidden, angles, distance, cache,
                                        use_reentrant=False, preserve_rng_state=False)
                else:
                    result = self.self_attn(hidden, angles, distance, cache)
            elif self.routed:
                result, aux = self.mlp(hidden, visual[:, span])
            else:
                result = self.mlp(hidden)
            result = self.post[branch](result)
            if self.multistream:
                x = (mix.transpose(-1, -2) @ x.float() + post * result.unsqueeze(-2)).to(x.dtype)
            else:
                x = x + result
        if self.multistream:
            return self.final(x.flatten(-2)).view_as(x), aux, cache
        return self.final(x), aux, cache
