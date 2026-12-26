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
"""Dataset Reader, Planner, and Data Constructor distributed data pipeline."""

from hyper_parallel.data.distributed.api import DistributedDatasetConfig, build_distributed_dataloader
from hyper_parallel.data.distributed.balance_logging import format_balance_stats, log_balance_stats
from hyper_parallel.data.distributed.balancing_algorithm import (
    BalancingAlgorithm,
    FeasibleLPTBalancingAlgorithm,
    LPTBalancingAlgorithm,
)
from hyper_parallel.data.distributed.cost_model import (
    BackboneFlopsConfig, CausalAttentionCostModel, CostModel, DefaultCostModel, PackedCausalAttentionCostModel,
)
from hyper_parallel.data.distributed.data_constructor import default_collate_fn, default_pack_fn
from hyper_parallel.data.distributed.distributed_dataloader import DistributedDataLoader
from hyper_parallel.data.distributed.external_step import ExternalStepSource
from hyper_parallel.data.distributed.model_batch import TensorFieldSpec
from hyper_parallel.data.distributed.indexed_text import (
    collate_indexed_text_sequences,
    pack_indexed_text_samples,
    packed_causal_metadata_from_offsets,
    packed_causal_text_metadata,
    split_packed_text_sample,
)
from hyper_parallel.data.distributed.packed_balancing import LocalBalancingDataLoader, build_local_balancing_dataloader
from hyper_parallel.data.distributed.schema import (
    DistributedPackingPlan,
    PackingBinPlan,
    PackingConstraints,
    SampleKey,
    SampleMetadata,
    WorkloadCost,
)

__all__ = [
    "BackboneFlopsConfig",
    "BalancingAlgorithm",
    "CausalAttentionCostModel",
    "LPTBalancingAlgorithm",
    "CostModel",
    "DefaultCostModel",
    "DistributedDataLoader",
    "DistributedDatasetConfig",
    "DistributedPackingPlan",
    "ExternalStepSource",
    "FeasibleLPTBalancingAlgorithm",
    "LocalBalancingDataLoader",
    "PackedCausalAttentionCostModel",
    "PackingBinPlan",
    "PackingConstraints",
    "SampleKey",
    "SampleMetadata",
    "WorkloadCost",
    "TensorFieldSpec",
    "build_distributed_dataloader",
    "build_local_balancing_dataloader",
    "collate_indexed_text_sequences",
    "default_collate_fn",
    "default_pack_fn",
    "format_balance_stats",
    "log_balance_stats",
    "pack_indexed_text_samples",
    "packed_causal_metadata_from_offsets",
    "packed_causal_text_metadata",
    "split_packed_text_sample",
]
