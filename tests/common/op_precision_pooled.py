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
"""Independent precision fixtures for pooled routing, sparse attention and KL."""

import torch

from hyper_parallel.components import ops as operators
from hyper_parallel.components.functional.sparse_flash_mla import causal_prefix_plan
from tests.common.op_precision import PrecisionCase, Tolerance


def _pooled_route_sorted(query, key, *, pool_size, topk, **kwargs):
    return operators.pooled_indexer(
        query, key, pool_size=pool_size, topk=topk, **kwargs).sort(-1).values


def _monotonic_pooled_route(query, key, *, pool_size, topk):
    """For the fixture's positive monotonic scores, select the most recent blocks."""
    del key
    result = torch.full((query.shape[0], topk + pool_size - 1), -1,
                        dtype=torch.int32, device=query.device)
    for row in range(query.shape[0]):
        complete = (row + 1) // pool_size
        count = min(complete, topk // pool_size)
        result[row, :count * pool_size] = torch.arange((complete-count)*pool_size, complete*pool_size,
                                                       device=query.device, dtype=torch.int32)
        tail = torch.arange(complete*pool_size, row+1, device=query.device, dtype=torch.int32)
        result[row, topk:topk+tail.numel()] = tail
    return result.sort(-1).values


def _pooled_attention_reference(query, key, value, indices, *, block_size, scale):
    """Small dense oracle: independently materialize selected-token visibility."""
    batch, length, heads, _ = query.shape
    allowed = torch.zeros(batch, length, length, dtype=torch.bool, device=query.device)
    for row in range(length):
        for b in range(batch):
            for block in indices[b, row].tolist():
                if block >= 0:
                    allowed[b, row, block*block_size:(block+1)*block_size] = True
        allowed[:, row, ((row+1)//block_size)*block_size:row+1] = True
    grouped_key = key.float().repeat_interleave(heads // key.shape[2], dim=2)
    grouped_value = value.float().repeat_interleave(heads // value.shape[2], dim=2)
    logits = torch.einsum("bqhd,bkhd->bhqk", query.float(), grouped_key) * scale
    logits = logits.masked_fill(~allowed[:, None], float("-inf"))
    output = torch.einsum("bhqk,bkhd->bqhd", logits.softmax(-1), grouped_value).to(query.dtype)
    return output, logits.logsumexp(-1).transpose(1, 2).detach()


def _pooled_mla_reference(query, key_value, indices, *, block_size, scale):
    # Share the FP32 cast so K/V contributions accumulate before returning to BF16.
    bank = key_value.float()
    return _pooled_attention_reference(query, bank, bank, indices, block_size=block_size, scale=scale)


@torch.no_grad()
def _teacher_reference(query, key, lse, indices, *, pool_size, scale, sequence_layout):
    """Integrate each listed block independently using the supplied main-attention LSE."""
    lengths = [(query.size(1), key.size(1))] if sequence_layout is None else zip(
        sequence_layout.q_lengths, sequence_layout.k_lengths)
    result = torch.zeros_like(indices, dtype=torch.float32)
    q_start = k_start = 0
    for q_len, k_len in lengths:
        for row in range(q_len):
            pos = q_start + row
            for slot, block in enumerate(indices[0, pos].tolist()):
                if 0 <= block < (k_len - q_len + row + 1) // pool_size:
                    start = k_start + block * pool_size
                    scores = query[0, pos].double() @ key[0, start:start+pool_size, 0].double().T
                    result[0, pos, slot] = (scores * scale - lse[0, pos, :, None]).exp().sum(-1).mean()
        q_start += q_len
        k_start += k_len
    return result / result.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)


def _pooled_kl_reference(query, key, weights, indices, teacher, *, pool_size):
    """Evaluate sparse student KL independently of the fused implementation."""
    del pool_size
    logits = torch.einsum("bqhd,bkd->bqhk", query.float(), key.float()) * query.shape[-1]**-0.5
    logits = (logits.relu() * weights.float()[..., None]).sum(2)
    logits = logits.gather(-1, indices.clamp_min(0).long())
    valid = indices >= 0
    logits = logits.masked_fill(~valid, float("-inf"))
    logits = torch.where(valid.any(-1, keepdim=True), logits, torch.zeros_like(logits))
    target = teacher.detach().float()
    log_prob = logits.log_softmax(-1).masked_fill(~valid, 0)
    return (target * (target.clamp_min(1e-30).log() - log_prob)).sum()


def _teacher_cases(_tensor, mla_heads, mla_dim, pool):
    """Build both layouts with a reference LSE that includes the incomplete tail."""
    scale = 256**-0.5
    cases = []
    for name, layout in (("bsnd", None), ("packed_cp", causal_prefix_plan((3, 14), (3, 21)))):
        lengths = [(17, 17)] if layout is None else zip(layout.q_lengths, layout.k_lengths)
        queries, keys, normalizers, routes = [], [], [], []
        for q_len, k_len in lengths:
            q = _tensor((1, q_len, mla_heads, mla_dim))
            k = _tensor((1, k_len, 1, mla_dim))
            # Every complete block fits, with reversed slots, holes and an out-of-range ID.
            visible = torch.arange(k_len - q_len + 1, k_len + 1)
            ids = torch.arange(7, -1, -1, dtype=torch.int32).expand(q_len, -1).clone()
            ids[ids >= visible[:, None] // pool] = -1
            ids[:, 0] = ids[:, 4].clone()
            ids[:, 4] = 9
            dots = torch.einsum("bqhd,bkd->bqhk", q.float(), k[:, :, 0].float()) * scale
            masked = dots.masked_fill(torch.arange(k_len) >= visible[:, None, None], float("-inf"))
            queries.append(q)
            keys.append(k)
            normalizers.append(masked.logsumexp(-1))
            routes.append(ids[None])
        cases.append(PrecisionCase(
            "sparse_block_teacher", "standard", name, operators.sparse_block_teacher, _teacher_reference,
            tuple(torch.cat(parts, 1) for parts in (queries, keys, normalizers, routes)),
            {"pool_size": pool, "scale": scale, "sequence_layout": layout}, precision_dtype=torch.float32))
    return cases


def pooled_cases(dtype: torch.dtype, hardware: bool = False) -> list[PrecisionCase]:
    """Build independent fixtures for pooled routing, sparse attention, teacher and KL.

    Args:
        dtype: Floating point input type.
        hardware: Use fused-compatible dimensions for real-device checks.
    """
    generator = torch.Generator().manual_seed(493)
    pool, heads = 4, 4
    length, dim, budget = (2305, 128, 2048) if hardware else (17, 8, 8)
    query = torch.zeros(length, heads, dim, dtype=dtype)
    query[..., 0] = 1
    key = torch.zeros(length//pool, dim, dtype=dtype)
    key[:, 0] = torch.arange(1, length//pool+1).to(dtype)
    cases = [PrecisionCase("pooled_indexer", "standard", "causal_blocks_and_tail", _pooled_route_sorted,
                           _monotonic_pooled_route, (query, key),
                           {"pool_size": pool, "topk": budget}, precision_dtype=dtype)]
    length, dim = 17, (128 if hardware else 8)
    indices = torch.arange(length//pool, dtype=torch.int32)[None, None].expand(1, length, -1).clone()
    complete = torch.arange(1, length+1)//pool
    indices.masked_fill_(indices >= complete[None, :, None], -1)
    def _tensor(shape):
        return (torch.randn(shape, generator=generator)*0.3).to(dtype).requires_grad_()
    cases.append(PrecisionCase(
        "block_sparse_attention", "standard", "gqa_forced_tail", operators.block_sparse_attention,
        _pooled_attention_reference, (_tensor((1, length, heads, dim)), _tensor((1, length, 2, dim)),
                                     _tensor((1, length, 2, dim)), indices),
        {"block_size": pool, "scale": dim**-0.5}, precision_dtype=dtype))
    mla_dim, mla_heads = (512, 64) if hardware else (8, 4)
    cases.append(PrecisionCase(
        "block_sparse_mla", "standard", "shared_bank_forced_tail", operators.block_sparse_mla,
        _pooled_mla_reference, (_tensor((1, length, mla_heads, mla_dim)), _tensor((1, length, 1, mla_dim)), indices),
        {"block_size": pool, "scale": 256**-0.5}, precision_dtype=dtype,
        # 64-head accumulation can amplify absolute error at cancelled KV coordinates.
        # Keep relative L2 and all other outputs/gradients at the common limits.
        backend_gradient_tolerances={"args.1": Tolerance(0.025, 0.02, 0.01)}
        if hardware and dtype == torch.bfloat16 else (
            {"args.1": Tolerance(0.004, 0.003, 0.003)} if hardware and dtype == torch.float16 else {})))
    teacher = (indices >= 0).float()
    teacher = teacher / teacher.sum(-1, keepdim=True).clamp_min(1)
    cases.append(PrecisionCase(
        "pooled_indexer_kl", "standard", "zero_teacher_prefix", operators.pooled_indexer_kl,
        _pooled_kl_reference, (_tensor((1, length, heads, dim)), _tensor((1, length//pool, dim)),
                              torch.ones(1, length, heads, dtype=torch.float32, requires_grad=True),
                              indices, teacher.requires_grad_()),
        {"pool_size": pool}, precision_dtype=dtype))
    cases.extend(_teacher_cases(_tensor, mla_heads, mla_dim, pool))
    return cases
