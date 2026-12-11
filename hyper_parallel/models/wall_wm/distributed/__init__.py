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
# Sequence Parallelism and Data Parallelism Support for wall-x
from .parallel_state import (
    # SP functions
    init_sequence_parallel,
    get_sp_group,
    get_sp_world_size,
    get_sp_rank,
    is_sp_initialized,
    destroy_sp_group,
    # DP functions (new)
    get_dp_group,
    get_dp_world_size,
    get_dp_rank,
    # Utility functions
    is_parallel_initialized,
    destroy_parallel_groups,
)
from .communication_op import (
    sp_shard,
    sp_gather,
    sp_all_to_all_4d,
    sp_all_gather_4d,
    reduce_sp_partial_grads,
)
