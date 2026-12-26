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
"""Benchmark-only implementation of the BF16 K=V reference using its explicit bank IDs."""
import torch
from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import compressed_sparse_attention2 as csa


def _indices(ids):
    order = ids.int().sort(dim=-1).values
    valid = order >= 0
    valid[..., 1:] &= order[..., 1:] != order[..., :-1]
    return order.clamp_min(0).long(), valid


def _block(q, kv, valid, sink, scale):
    score = torch.bmm(q, kv.transpose(1, 2)) * scale
    score = score.masked_fill(~valid.unsqueeze(1), -torch.inf)
    logits = torch.cat((score, sink.view(1, -1, 1).expand(q.size(0), -1, 1)), dim=-1)
    prob = logits.softmax(dim=-1, dtype=torch.float32)
    return torch.bmm(prob[..., :-1].to(kv.dtype), kv)


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, bank, ids, sink, scale):
        if query.shape[0] != 1 or bank.shape[:2] != (1, 1):
            raise ValueError("Expected one packed example with shared KV")
        order, valid = _indices(ids[0])
        ctx.save_for_backward(query, bank, order, valid, sink)
        ctx.scale = scale
        ctx.chunk = 256
        q = query[0].transpose(0, 1)
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        for start in range(0, len(q), ctx.chunk):
            rows = slice(start, start + ctx.chunk)
            kv = bank[0, 0].index_select(0, order[rows].flatten()).view(*order[rows].shape, q.shape[-1])
            out[rows] = _block(q[rows].contiguous(), kv, valid[rows], sink, scale)
        return out.unsqueeze(0)

    @staticmethod
    def backward(ctx, dy):
        query, bank, order, valid, sink = ctx.saved_tensors
        q = query[0].transpose(0, 1)
        dx = torch.empty_like(q, memory_format=torch.contiguous_format)
        dkv = torch.zeros_like(bank[0, 0], dtype=torch.float32)
        ds = torch.zeros_like(sink, dtype=torch.float32)
        for start in range(0, len(q), ctx.chunk):
            rows = slice(start, start + ctx.chunk)
            idx = order[rows].flatten()
            kv = bank[0, 0].index_select(0, idx).view(*order[rows].shape, q.shape[-1])
            x = q[rows].contiguous().detach().requires_grad_()
            s = sink.detach().requires_grad_()
            with torch.enable_grad():
                y = _block(x, kv.requires_grad_(), valid[rows], s, ctx.scale)
            gx, gkv, gs = torch.autograd.grad(y, (x, kv, s), dy[0, rows].contiguous())
            dx[rows] = gx
            dkv.index_add_(0, idx, gkv.reshape(-1, q.shape[-1]).float())
            ds.add_(gs)
        return dx.transpose(0, 1)[None], dkv.to(bank.dtype)[None, None], None, ds.to(sink.dtype), None


def install() -> None:
    """Use the explicit CSA2 bank and existing PyTorch ops without a dense global mask."""
    csa.reference_sparse_attention = _Attention.apply
