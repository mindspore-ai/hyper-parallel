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
"""PanGu latent sharing and three-axis rotary attention."""

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from hyper_parallel.components.modules import RMSNorm
from hyper_parallel.core.utils.communication import differentiable_all_gather_concat
from hyper_parallel.models.pangu_vl.configuration_pangu_vl import PanguVLConfig


def text_angles(positions: Tensor, sections: tuple) -> Tensor:
    """Distribute T/H/W over a common frequency ladder, reserving the final pair for T."""
    counts = [sections[0] - 1, *sections[1:]]
    used = [0] * 3
    axes = []
    for _ in range(sum(counts)):
        available = [i for i in range(3) if used[i] < counts[i]]
        choices = [i for i in available if not axes or axes[-1] != i]
        axis = min(choices or available, key=lambda i: used[i] / counts[i])
        used[axis] += 1
        axes.append(axis)
    axes.append(0)
    powers = torch.arange(len(axes), device=positions.device, dtype=torch.float32) / len(axes)
    inv_freq = 1.0 / (300000.0 ** powers)
    return positions[..., axes].float() * inv_freq


def rotate(x: Tensor, angles: Tensor, interleaved: bool = False) -> Tensor:
    """Rotate either adjacent visual pairs or split-half language pairs."""
    if interleaved:
        first, second = x[..., ::2], x[..., 1::2]
    else:
        first, second = x.chunk(2, -1)
    cos, sin = angles.cos().unsqueeze(2), angles.sin().unsqueeze(2)
    if not interleaved:
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    pair = first * cos - second * sin, first * sin + second * cos
    result = torch.stack(pair, -1).flatten(-2) if interleaved else torch.cat(pair, -1)
    return result.to(x.dtype)


class LatentAttention(nn.Module):
    """Cache compressed KV per forward. Consumers own their KV expansion and local branch."""

    def __init__(self, config: PanguVLConfig, layer: int, context: Mapping | None) -> None:
        super().__init__()
        self.config = config
        self.layer = layer
        self.cp_group = None
        self.source = dict(config.cla_pairs).get(layer)
        self.save_latent = layer in dict(config.cla_pairs).values()
        self.window = dict(zip(config.swa_layers, config.windows)).get(layer)
        heads = config.num_attention_heads
        hidden = config.hidden_size
        self.rotary = sum(config.rope_sections) * 2
        self.q_down = nn.Linear(hidden, config.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(hidden_size=config.q_lora_rank, eps=1e-5, context=context)
        self.q_up = nn.Linear(config.q_lora_rank, heads * (config.nope_dim + self.rotary), bias=False)
        self.kv_down = nn.Linear(hidden, config.kv_lora_rank + self.rotary, bias=False)
        self.kv_norm = RMSNorm(hidden_size=config.kv_lora_rank, eps=1e-5, context=context)
        self.kv_up = nn.Linear(config.kv_lora_rank, heads * (config.nope_dim + config.value_dim), bias=False)
        self.sink = nn.Parameter(torch.zeros(heads))
        if self.source:
            self.local_up = nn.Linear(config.kv_lora_rank, self.kv_up.out_features, bias=False)
            self.local_sink = nn.Parameter(torch.zeros(heads))
            self.gates = nn.Linear(hidden, 2 * heads, bias=False)
        self.out = nn.Linear(heads * config.value_dim, hidden, bias=False)

    def local_span(self, size: int) -> slice:
        """Map local sequence indices into replicated packed metadata."""
        start = self.cp_group.rank() * size if self.cp_group is not None else 0
        return slice(start, start + size)

    def _attend(self, query, latent, up, sink, angles, distance, window):
        if distance.ndim == 2:
            # Single-document CP. Right-aligned causal masking expects KV to
            # end at the final local query, with only the needed left halo.
            span = self.local_span(query.size(1))
            keys = slice(max(0, span.start - window - 1) if window is not None else 0, span.stop)
            return self._attention_tile(query, tuple(t[:, keys] for t in latent), up, sink,
                                        angles[:, keys], distance, window)
        chunk = self.config.query_chunk_size
        if not chunk:
            return self._attention_tile(query, latent, up, sink, angles, distance, window)
        outputs = []
        offset = self.local_span(query.size(1)).start
        for start in range(0, query.size(1), chunk):
            end = min(start + chunk, query.size(1))
            keys = slice(max(0, offset + start - window) if window is not None else 0, offset + end)
            outputs.append(checkpoint(
                self._attention_tile, query[:, start:end], tuple(t[:, keys] for t in latent),
                up, sink, angles[:, keys], distance[:, start:end, keys], window,
                use_reentrant=False, preserve_rng_state=False,
            ))
        return torch.cat(outputs, dim=1)

    def _attention_tile(self, query, latent, up, sink, angles, distance, window):
        compressed, key_pos = latent
        kv = up(compressed).unflatten(-1, (self.config.num_attention_heads, -1))
        key, value = kv.split((self.config.nope_dim, self.config.value_dim), -1)
        key_pos = rotate(key_pos.unsqueeze(2), angles).expand(-1, -1, key.size(2), -1)
        key = torch.cat((key, key_pos), -1)
        if distance.ndim == 2:
            import torch_npu

            q, k, v = (t.flatten(0, 1).contiguous() for t in (query, key, value))
            # With unequal TND lengths, A5 windowed FA can return correct
            # outputs but incorrect dQ/dK/dV. Prefix dummy queries for the
            # left halo, then discard their outputs and gradients.
            if window is not None and k.size(0) > q.size(0):
                q = nn.functional.pad(q, (0, 0, 0, 0, k.size(0) - q.size(0), 0))
            output = torch_npu.npu_fusion_attention_v2(
                q, k, v, q.size(1), "TND", atten_mask=distance, scale=q.size(-1) ** -0.5,
                keep_prob=1.0, pre_tokens=2147483647 if window is None else window, next_tokens=0,
                sparse_mode=3 if window is None else 4, actual_seq_qlen=(q.size(0),),
                actual_seq_kvlen=(k.size(0),), softmax_layout="TND", sink=sink.float().contiguous(),
            )[0]
            return output[-query.size(1):].unsqueeze(0)
        scores = query.transpose(1, 2).float() @ key.transpose(1, 2).float().transpose(-1, -2)
        scores = scores * query.size(-1) ** -0.5
        allowed = distance >= 0
        if window is not None:
            allowed = allowed & (distance <= window)
        scores = scores.masked_fill(~allowed[:, None], -torch.inf)
        extra = sink.float()[None, :, None, None].expand(*scores.shape[:-1], 1)
        weights = torch.cat((scores, extra), -1).softmax(-1)[..., :-1]
        return (weights.to(value.dtype) @ value.transpose(1, 2)).transpose(1, 2)

    def forward(self, x: Tensor, angles: Tensor, distance: Tensor, cache: dict) -> Tensor:
        """Mix the shared global and independently projected sliding-window outputs."""
        q = self.q_up(self.q_norm(self.q_down(x))).unflatten(-1, (self.config.num_attention_heads, -1))
        plain, pos = q.split((self.config.nope_dim, self.rotary), -1)
        query = torch.cat((plain, rotate(pos, angles[:, self.local_span(x.size(1))])), -1)
        kv, key_pos = self.kv_down(x).split((self.config.kv_lora_rank, self.rotary), -1)
        latent = self.kv_norm(kv), key_pos
        if self.cp_group is not None:
            latent = tuple(differentiable_all_gather_concat(t, self.cp_group, self.cp_group.size(), 1)
                           for t in latent)
        if self.save_latent:
            cache[self.layer] = latent
        main = cache[self.source] if self.source else latent
        out = self._attend(query, main, self.kv_up, self.sink, angles, distance, self.window)
        if self.source:
            local = self._attend(query, latent, self.local_up, self.local_sink, angles, distance,
                                 self.config.local_window)
            global_gate, local_gate = self.gates(x).sigmoid().chunk(2, -1)
            out = out * global_gate.unsqueeze(-1) + local * local_gate.unsqueeze(-1)
        return self.out(out.flatten(2))


class VisionBlock(nn.Module):
    """Bidirectional UNIT attention with per-media boundaries."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ffn = nn.Sequential(nn.LayerNorm(width, eps=1e-6), nn.Linear(width, width * 4),
                                 nn.GELU(), nn.Linear(width * 4, width))

    def forward(self, x: Tensor, angles: Tensor, mask: Tensor) -> Tensor:
        """Apply 3D rotary attention and a GELU feed-forward block."""
        q, k, v = self.qkv(self.norm(x)).unflatten(-1, (3, self.heads, -1)).unbind(2)
        out = nn.functional.scaled_dot_product_attention(
            rotate(q, angles, True).transpose(1, 2), rotate(k, angles, True).transpose(1, 2),
            v.transpose(1, 2), attn_mask=mask,
        )
        x = x + self.proj(out.transpose(1, 2).flatten(2))
        return x + self.ffn(x)


class VisionTower(nn.Module):
    """Consume flattened temporal patches in spatial merge order."""

    def __init__(self, config: PanguVLConfig) -> None:
        super().__init__()
        width = config.vision_width
        self.sections = config.vision_sections
        self.patch = nn.Linear(6 * config.patch_size ** 2, width, bias=False)
        self.pre = nn.LayerNorm(width, eps=1e-6)
        self.layers = nn.ModuleList(VisionBlock(width, config.vision_heads) for _ in range(config.vision_layers))
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.projector = nn.Sequential(nn.SiLU(), nn.Linear(config.hidden_size, config.hidden_size))
        self.merger = nn.Sequential(nn.Linear(width * 4, width * 4), nn.GELU(),
                                    nn.Linear(width * 4, config.hidden_size * 2))

    def forward(self, patches: Tensor, positions: Tensor, media_ids: Tensor) -> Tensor:
        """Merge each consecutive 2x2 group into one language token."""
        if patches.size(1) % 4 or positions.shape != (*patches.shape[:2], 3) or media_ids.shape != patches.shape[:2]:
            raise ValueError("Expected complete groups of four visual patches with THW positions and media IDs")
        groups = media_ids.unflatten(1, (-1, 4))
        if not torch.all(groups == groups[..., :1]):
            raise ValueError("A patch group cannot span media")
        angles = torch.cat([
            positions[..., i:i + 1].float() * 10000.0 ** (-torch.arange(n, device=patches.device).float() / n)
            for i, n in enumerate(self.sections)
        ], -1)
        mask = media_ids[:, None, :, None] == media_ids[:, None, None, :]
        x = self.pre(self.patch(patches))
        for layer in self.layers:
            x = layer(x, angles, mask)
        value, gate = self.merger(self.norm(x).unflatten(1, (-1, 4)).flatten(2)).chunk(2, -1)
        return self.projector(value * nn.functional.silu(gate))
