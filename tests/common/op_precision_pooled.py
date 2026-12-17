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
from hyper_parallel.components.functional.sparse_flash_mla import csa_tnd_plan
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


def pooled_cases(dtype: torch.dtype, hardware: bool = False) -> list[PrecisionCase]:
    """One independent fixture per pooled-routing, sparse-core and KL contract."""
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
    return cases


@torch.no_grad()
def _teacher_reference(query, key, indices, sinks, *, scale, sequence_layout, **kwargs):
    """Dense QK before routing, with an extra sink column in each head."""
    del kwargs
    scores = query.float() @ key.float().transpose(1, 2).unsqueeze(1) * scale
    addresses = indices.long().clamp_min(0)
    if sequence_layout is not None:
        for start, end, base, _, _ in sequence_layout.segments:
            addresses[:, start:end] += base
    scores = scores.gather(-1, addresses[:, None].expand(-1, query.shape[1], -1, -1))
    scores = scores.masked_fill(indices[:, None] < 0, -torch.inf)
    sink = sinks.float().view(1, -1, 1, 1).expand(*scores.shape[:-1], 1)
    return torch.cat((scores, sink), -1).softmax(-1)[..., :-1].sum(1)


def teacher_cases(dtype: torch.dtype, hardware: bool = False) -> list[PrecisionCase]:
    """Check detached local head sums, partial prefixes and document-local routes."""
    heads, dim, width = (16, 512, 512) if hardware else (3, 8, 4)
    generator = torch.Generator().manual_seed(2038)
    cases = []
    for name, segments in (
        ("prefix", ((0, 8, 0, 7, 0),)),
        ("packed", ((0, 2, 0, 3, 0), (2, 7, 3, 5, 1), (7, 11, 5, 7, 0))),
    ):
        length, keys = segments[-1][1], segments[-1][3]
        query = torch.randn(1, heads, length, dim, generator=generator).to(dtype).requires_grad_()
        key = torch.randn(1, keys, dim, generator=generator).to(dtype).requires_grad_()
        sinks = torch.linspace(-2., 3., heads, requires_grad=True)
        ids = torch.full((1, length, width), -1, dtype=torch.int32)
        for start, end, low, high, tail in segments:
            for i in range(start, end):
                count = (2*(high-low) + tail - (end-i) + 1) // 2
                ids[0, i, :count] = torch.arange(max(0, count-width), count)
        plan = csa_tnd_plan(segments, 2) if len(segments) > 1 else None
        cases.append(PrecisionCase(
            "compressed_sparse_teacher", "standard", name, operators.compressed_sparse_teacher,
            _teacher_reference, (query, key, ids, sinks),
            {"scale": dim ** -.5, "ratio": 2, "sequence_layout": plan}, precision_dtype=dtype,
        ))
    return cases
