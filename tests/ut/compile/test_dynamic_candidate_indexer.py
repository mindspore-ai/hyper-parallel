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
"""Joint graph replay for hierarchical candidate selection and rescoring."""

import unittest

import torch

from hyper_parallel.compile.tracer.graph_tracer import run_traced_graph, trace_model_graph
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.indexer import (
    compressed_candidate_topk,
    compressed_causal_topk_and_candidates,
)
from hyper_parallel.components.ops import dsa_indexer_kl, ops


def _candidate_loss(module, query, key, weights, teacher, bank, lower, upper):
    query = query * module.scale[0]
    key = key * module.scale[1]
    weights = weights * module.scale[2]
    options = {
        "compress_ratio": module.ratio, "sparse_count": 9, "query_chunk_size": 12,
        "block_size": 4, "minimum_key_indices": lower, "causal_upper": upper,
    }
    full, blocks = compressed_causal_topk_and_candidates(query, key, weights, topk_blocks=3, **options)
    requery = query.flip(-1)
    reindexed = compressed_candidate_topk(requery, key, weights, blocks, **options)
    loss = dsa_indexer_kl(
        requery, key, weights, teacher.transpose(1, 2), bank, reindexed, query.new_zeros(2),
        attention_scale=0.5, loss_coeff=0.01, query_chunk_size=12,
    )
    return loss, {"full": full, "blocks": blocks, "reindexed": reindexed}


class TestDynamicCandidateIndexer(unittest.TestCase):
    """Check both sides of the query chunk boundary and the partial final candidate block."""

    def test_candidate_replay(self) -> None:
        """Keep candidate ids, selections and KL gradients in sync with each pack."""
        self.addCleanup(ops.set_backends, ops.get_backends())
        ops.set_backends({"dsa_indexer_kl": "native"})
        model = torch.nn.Module()
        model.scale = torch.nn.Parameter(torch.ones(3))
        generator = torch.Generator().manual_seed(17)
        for ratio in (1, 2):
            model.ratio = ratio
            graph = None
            for length, split in ((10, 0), (22, 8), (12, 6), (26, 14), (10, 4)):
                lower = torch.zeros(1, length, dtype=torch.long)
                lower[:, split:] = split // ratio
                inputs = {
                    "query": torch.randn(1, length, 2, 4, generator=generator),
                    "key": torch.randn(1, length // ratio, 4, generator=generator),
                    "weights": torch.randn(1, length, 2, generator=generator),
                    "teacher": torch.randn(1, length, 2, 4, generator=generator),
                    "bank": torch.randn(1, length // ratio, 4, generator=generator),
                    "lower": lower, "upper": torch.arange(1, length + 1).view(1, -1) // ratio,
                }
                for tensor in inputs.values():
                    torch._dynamo.mark_dynamic(tensor, 1)
                if graph is None:
                    graph = trace_model_graph(model, _candidate_loss, inputs, dynamic=True)
                loss, grads, outputs = run_traced_graph(graph, model, inputs)
                expected, reference = _candidate_loss(model, **inputs)
                torch.testing.assert_close(outputs, reference)
                torch.testing.assert_close(loss, expected)
                torch.testing.assert_close(grads[0], torch.autograd.grad(expected, model.scale)[0])
                selected = outputs["reindexed"]
                visible = (selected >= lower.unsqueeze(-1)) & (selected < inputs["upper"].unsqueeze(-1))
                self.assertTrue(((selected == -1) | visible).all())
