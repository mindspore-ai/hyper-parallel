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
"""Unit coverage for GLM sharded embedding padding initialization."""

import torch
from torch import nn

from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.models.glm5_next.glm5_next_spec import _mask_padding_gradient
from hyper_parallel.models.glm5_next.modeling_glm5_next import _zero_embedding_padding_row


class _FakeMesh:
    def __init__(self, rank):
        self.rank = rank

    def get_device_num_along_axis(self, axis):
        assert axis == 0
        return 2

    def get_local_rank(self, axis):
        assert axis == 0
        return self.rank


class _FakeShardedWeight:
    def __init__(self, rank):
        self.shape = (10, 4)
        self._local = torch.ones((5, 4))
        self.device_mesh = _FakeMesh(rank)
        self.placements = (Shard(0),)

    def to_local(self):
        return self._local


def test_zero_embedding_padding_row_maps_global_id_to_local_shard():
    """Global padding token id is zeroed only in the rank owning that shard row."""
    rank0 = nn.Module()
    rank0.weight = _FakeShardedWeight(0)
    rank0.num_embeddings = 10
    _zero_embedding_padding_row(rank0, 7)
    assert torch.count_nonzero(rank0.weight.to_local()).item() == 20

    rank1 = nn.Module()
    rank1.weight = _FakeShardedWeight(1)
    rank1.num_embeddings = 10
    _zero_embedding_padding_row(rank1, 7)
    assert torch.count_nonzero(rank1.weight.to_local()[2]).item() == 0
    assert torch.count_nonzero(rank1.weight.to_local()[4]).item() == 4


def test_mask_padding_gradient_preserves_original_padding_id():
    """Embedding gradient masking detaches padding output and stores the original id."""
    embedding = nn.Embedding(10, 4, padding_idx=3)
    _mask_padding_gradient(embedding)
    assert embedding.padding_idx is None
    assert embedding._hp_padding_idx == 3
    output = embedding(torch.tensor([3, 4]))
    assert output.shape == (2, 4)
