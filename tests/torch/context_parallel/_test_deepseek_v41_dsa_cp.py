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
"""Distributed CPU parity worker for the shared compressed DSA indexer."""

from functools import partial

import torch
import torch.distributed as dist

from hyper_parallel.components.modules.attention.compressed_sparse_attention2.indexer import (
    compressed_candidate_topk,
    compressed_causal_topk_and_candidates,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.cp_compressed_sparse_attention2 import (
    sum_head_scores,
)
from hyper_parallel.components.ops import dsa_indexer_kl


def test_deepseek_v41_indexer_tp_gloo():
    """Check the replicated CSA2 student and the lower-level sharded score reducer."""
    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        assert world_size == 2
        torch.manual_seed(37)
        index_query = torch.randn(1, 8, 4, 3)
        index_key = torch.randn(1, 4, 3)
        merge_weight = torch.randn(1, 8, 4)
        local_head_slice = slice(rank * 2, (rank + 1) * 2)
        reduce_sum = partial(sum_head_scores, group=dist.group.WORLD)

        select_topk = partial(
            compressed_causal_topk_and_candidates,
            compress_ratio=2, sparse_count=2, topk_blocks=1, block_size=2, query_chunk_size=2,
        )
        expected_topk, expected_candidates = select_topk(index_query, index_key, merge_weight)
        actual_topk, actual_candidates = select_topk(
            index_query[:, :, local_head_slice],
            index_key,
            merge_weight[:, :, local_head_slice],
            reduce_sum=reduce_sum,
        )
        torch.testing.assert_close(actual_topk, expected_topk)
        torch.testing.assert_close(actual_candidates, expected_candidates)
        select_candidates = partial(
            compressed_candidate_topk, compress_ratio=2, sparse_count=2, block_size=2, query_chunk_size=2,
        )
        actual_reindex = select_candidates(
            index_query[:, :, local_head_slice],
            index_key,
            merge_weight[:, :, local_head_slice],
            actual_candidates,
            reduce_sum=reduce_sum,
        )
        expected_reindex = select_candidates(index_query, index_key, merge_weight, expected_candidates)
        torch.testing.assert_close(actual_reindex, expected_reindex)

        full_inputs = [
            index_query.clone().requires_grad_(),
            index_key.clone().requires_grad_(),
            merge_weight.clone().requires_grad_(),
        ]
        local_inputs = [
            index_query[:, :, local_head_slice].clone().requires_grad_(),
            index_key.clone().requires_grad_(),
            merge_weight[:, :, local_head_slice].clone().requires_grad_(),
        ]
        attention_query = torch.randn(1, 4, 8, 5)
        compressed_key = torch.randn(1, 4, 5)
        sinks = torch.randn(4)
        compute_kl = partial(dsa_indexer_kl, attention_scale=5**-0.5, loss_coeff=0.1, query_chunk_size=2)
        local_query = attention_query[:, local_head_slice]
        local_sinks = sinks[local_head_slice]
        expected_loss = compute_kl(*full_inputs, attention_query, compressed_key, expected_topk, sinks)
        expected_loss.backward()

        # CSA2 has all student heads on every rank. Only detached teacher mass needs a TP sum.
        replicated = [tensor.detach().requires_grad_() for tensor in full_inputs]
        replicated_loss = compute_kl(
            *replicated, local_query, compressed_key, expected_topk, local_sinks, teacher_reduce_sum=reduce_sum,
        )
        replicated_loss.backward()
        torch.testing.assert_close(replicated_loss, expected_loss, rtol=1.0e-5, atol=1.0e-6)
        for student, reference in zip(replicated, full_inputs):
            torch.testing.assert_close(student.grad, reference.grad, rtol=1.0e-5, atol=1.0e-6)

        # The standalone operation also accepts partial student scores.
        actual_loss = compute_kl(
            *local_inputs, local_query, compressed_key, actual_topk, local_sinks, reduce_sum=reduce_sum,
        )
        actual_loss.backward()
        torch.testing.assert_close(actual_loss, expected_loss, rtol=1.0e-5, atol=1.0e-6)
        torch.testing.assert_close(
            local_inputs[0].grad,
            full_inputs[0].grad[:, :, local_head_slice],
            rtol=1.0e-5,
            atol=1.0e-6,
        )
        torch.testing.assert_close(
            local_inputs[2].grad,
            full_inputs[2].grad[:, :, local_head_slice],
            rtol=1.0e-5,
            atol=1.0e-6,
        )
        dist.all_reduce(local_inputs[1].grad)
        torch.testing.assert_close(
            local_inputs[1].grad,
            full_inputs[1].grad,
            rtol=1.0e-5,
            atol=1.0e-6,
        )
    finally:
        dist.destroy_process_group()
