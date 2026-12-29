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
"""CPU placement, thread affinity repair and NUMA-aware host allocation for Linux training workers."""

from .thread_affinity_repair import NativeCpuAffinityRepair, bind_worker_thread
from .cpu_numa_topology import parse_cpus

__all__ = ["NativeCpuAffinityRepair", "bind_worker_thread", "parse_cpus"]
