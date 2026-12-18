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
"""Schedule gradient reductions in backward order within one HSDP tree."""
from collections import deque
from dataclasses import dataclass, field
from typing import Iterator, Optional, Union

import torch

from hyper_parallel.core.fully_shard.hsdp_param import HSDPParamV2
from hyper_parallel.core.fully_shard.param_group import AllReduceParamGroup, GradientWriteback, HSDPParamGroup


@dataclass
class ReduceScatterBatch:
    """Per-parameter shards issued together, with or without a replica stage."""

    unit_index: int
    direct_params: list[HSDPParamV2] = field(default_factory=list)
    replica_groups: list[AllReduceParamGroup] = field(default_factory=list)

    def parameters(self) -> Iterator[HSDPParamV2]:
        """Iterate every parameter whose reduce-scatter slot is occupied."""
        for group in self.replica_groups:
            yield from group.hsdp_params
        yield from self.direct_params

    def wait(self) -> None:
        """Release inputs after their wait and retain replica shards in their shared buffer."""
        for param in self.parameters():
            param.wait_reduce_scatter()
            param.all_reduce_source_replicate_grad_inplace(
                param.reduce_scatter_comm_ctx.reduce_scatter_output, torch.distributed.ReduceOp.SUM
            )

        # Replica groups own the underlying storage. Direct shards must be
        # transferred into the accumulation slot before their views are cleared.
        for group in self.replica_groups:
            for param in group.hsdp_params:
                param.clear_reduce_scatter_output()

        writeback = GradientWriteback()
        for param in self.direct_params:
            grad = param.reduce_scatter_comm_ctx.reduce_scatter_output
            if param.reduce_partial_output is None:
                param.reduce_partial_output = grad
            else:
                param.reduce_partial_output.add_(grad)
            param.clear_reduce_scatter_output()
            # When replica synchronization is disabled, preserve the accumulated
            # shard until a later all-reduce consumes it.
            if param.replicate_world_size == 1:
                writeback.apply(param, param.reduce_partial_output)
                param.reduce_partial_output = None
        writeback.synchronize()


class HSDPReduceContext:
    """Own all in-flight reductions for one module tree.

    Fused buckets hold packed inputs for one backward unit. Per-parameter
    inputs can live longer, measured in units of either kind. Both producers
    publish all-reduces in launch order to the same queue.
    """

    def __init__(self) -> None:
        self.unit_index = 0
        self.shard_batches: deque[ReduceScatterBatch] = deque()
        self.fused_group: Optional[HSDPParamGroup] = None
        self.ready_for_all_reduce: list[AllReduceParamGroup] = []
        self.all_reduce_groups: list[Union[HSDPParamGroup, AllReduceParamGroup]] = []
        self.wait_replicas_per_unit = False
        self.writeback_per_unit = False

    def advance(self, interval: int) -> None:
        """Retire due work before the next unit can reuse communication buffers."""
        self.unit_index += 1
        self._finish_previous_unit()
        while self.shard_batches and self.unit_index - self.shard_batches[0].unit_index >= interval:
            self._finish_oldest_batch()

    def enqueue(self, batch: ReduceScatterBatch) -> None:
        """Combine units submitted together by a pipeline stage into one wait."""
        if not batch.direct_params and not batch.replica_groups:
            return
        if self.shard_batches and self.shard_batches[-1].unit_index == batch.unit_index:
            self.shard_batches[-1].direct_params.extend(batch.direct_params)
            self.shard_batches[-1].replica_groups.extend(batch.replica_groups)
        else:
            self.shard_batches.append(batch)

    def _finish_previous_unit(self) -> None:
        """Free the replica stage before a fused bucket transfers its storage to it."""
        if self.wait_replicas_per_unit:
            self.wait_all_reduce()
        if self.fused_group is None:
            return
        self.fused_group.wait_reduce_scatter_and_issue_all_reduce()
        if self.fused_group.all_reduce_buckets:
            self.all_reduce_groups.append(self.fused_group)
        self.fused_group = None

    def _finish_oldest_batch(self) -> None:
        """Keep replica groups ready until the current unit has issued its shards."""
        self.shard_batches[0].wait()
        self.ready_for_all_reduce.extend(self.shard_batches[0].replica_groups)
        self.shard_batches.popleft()

    def wait_shard_batches(self) -> None:
        """Release all shard inputs before a pipeline stage submits its next batch.

        Pipeline scheduling supports per-parameter units only. The caller
        submits replica work after issuing the new weight gradients.
        """
        while self.shard_batches:
            self._finish_oldest_batch()

    def flush_reduce_scatter(self) -> None:
        """Launch each tail all-reduce before waiting on the next shard batch."""
        self._finish_previous_unit()
        while self.shard_batches:
            self._finish_oldest_batch()
            self.issue_all_reduce()

    def issue_all_reduce(self) -> None:
        """Submit replica groups after the current reduce-scatter launches."""
        for group in self.ready_for_all_reduce:
            group.accumulate_reduce_partial_outputs()
            group.issue_async_allreduce()
            self.all_reduce_groups.append(group)
        self.ready_for_all_reduce.clear()

    def wait_all_reduce(self) -> None:
        """Wait each producer once and release mixed-tree views at this boundary."""
        for group in self.all_reduce_groups:
            group.wait_and_split_grads()
            if self.writeback_per_unit:
                writeback = GradientWriteback()
                writeback.apply_replica_gradients(group.hsdp_params)
                writeback.synchronize()
        self.all_reduce_groups.clear()

    def has_work(self) -> bool:
        """Check every stage before transferring ownership to a pipeline step."""
        return bool(self.shard_batches or self.fused_group or self.ready_for_all_reduce or self.all_reduce_groups)

    def reset(self) -> None:
        """Discard references only after completion or device-side cancellation."""
        self.unit_index = 0
        self.shard_batches.clear()
        self.fused_group = None
        self.ready_for_all_reduce.clear()
        self.all_reduce_groups.clear()
