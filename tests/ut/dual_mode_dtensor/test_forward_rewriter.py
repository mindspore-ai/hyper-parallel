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
"""Production vocabulary sharding must preserve embedding outputs and gradients."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from hyper_parallel.distributed._builder.forward_rewriter import _wrap_vocab_parallel_embedding


class _ScaledEmbedding(nn.Embedding):
    """Exercise subclasses that scale the output of the original lookup."""

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Scale each embedding after lookup."""
        return super().forward(input_ids) * 3


class TestVocabParallelEmbedding(unittest.TestCase):
    """Compare two local vocabulary shards with one unsharded reference."""

    def test_padding_gradient_and_subclass_forward(self) -> None:
        """Only the global padding row may lose its gradient, including when the index fits both shards."""
        ids = torch.arange(4)
        # Loaded padding rows may be nonzero. Suppress their gradient while preserving their value.
        weights = torch.arange(1, 9, dtype=torch.float32).view(4, 2)
        for embedding_cls in (nn.Embedding, _ScaledEmbedding):
            for padding_idx in (None, 0, 1, 2, 3):
                with self.subTest(module=embedding_cls.__name__, padding_idx=padding_idx):
                    reference = embedding_cls.from_pretrained(weights, freeze=False, padding_idx=padding_idx)
                    expected = reference(ids)
                    expected.sum().backward()
                    shards = []
                    for rank, weight in enumerate(weights.chunk(2)):
                        shard = embedding_cls(4, 2, padding_idx=padding_idx)
                        shard.weight = nn.Parameter(weight.clone())
                        mesh = SimpleNamespace(get_local_rank=lambda rank=rank: rank)
                        _wrap_vocab_parallel_embedding(shard, mesh)
                        shards.append(shard)
                    actual = shards[0](ids) + shards[1](ids)
                    actual.sum().backward()
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(torch.cat([s.weight.grad for s in shards]), reference.weight.grad)
