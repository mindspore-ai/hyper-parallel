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
"""Microbatch FSDP controls for one MindSpore pipeline stage."""
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator


# A real pipeline forward may run while the backward worker replays a
# checkpoint. The process-wide root_bp_state alone cannot distinguish them.
PIPELINE_FORWARD = ContextVar("pipeline_forward", default=False)


class PipelineFSDPPolicy:
    """Coordinate nested HSDP units with a pipeline stage and its final reduction."""

    def __init__(self, root: Any, reshard: bool) -> None:
        """Cache each non-isolated scheduler once for the lifetime of the stage."""
        # Platform initialization imports the stage class before the core API.
        from hyper_parallel.core.fully_shard.api import HSDPModule  # pylint: disable=C0415

        if not isinstance(root, HSDPModule):
            raise ValueError("Pipeline microbatch FSDP requires a fully_shard stage root")
        self.reduce_units = []
        self.reshard_units = []
        self.last_micro = None
        self.shared = False
        seen = set()
        for _, module in root.cells_and_names():
            if not isinstance(module, HSDPModule):
                continue
            unit = module.hsdp_scheduler
            if unit.isolated_backward or id(unit) in seen:
                continue
            if unit.hsdp_state.comm_fusion:
                raise ValueError("Pipeline microbatch FSDP requires comm_fusion=False")
            seen.add(id(unit))
            self.reduce_units.append(unit)
            if reshard and module is not root:
                self.reshard_units.append(unit)

    def prepare(self, micro_batch_num: int) -> None:
        """Reapply the policy after the schedule resets the stage for a new run."""
        self.last_micro = micro_batch_num - 1
        for unit in self.reshard_units:
            unit.set_reshard_after_forward(True)
            unit.set_reshard_after_backward(True)
        for unit in self.reduce_units:
            unit.set_requires_grad_sync(True)
            unit.set_requires_all_reduce(False)

    @contextmanager
    def shared_weights(self) -> Iterator[None]:
        """Keep one copy live until a same-stage forward/backward pair joins."""
        self.shared = True
        try:
            for unit in self.reshard_units:
                unit.set_reshard_after_forward(False)
                unit.set_reshard_after_backward(False)
                unit.hsdp_state.unshard()
            yield
        finally:
            self.shared = False
            for unit in self.reshard_units:
                unit.set_reshard_after_forward(True)
                unit.set_reshard_after_backward(True)
                unit.hsdp_state.shard(shard_replicate=False)

    @contextmanager
    def forward(self) -> Iterator[None]:
        """Mark a real forward on its calling thread, including overlap callbacks."""
        token = PIPELINE_FORWARD.set(True)
        try:
            yield
        finally:
            PIPELINE_FORWARD.reset(token)

    def before_backward(self, micro_index: int) -> None:
        """Leave the final reduction to the pipeline's post-send action."""
        if micro_index != self.last_micro:
            return
        for unit in self.reduce_units:
            unit.set_requires_grad_sync(False)
            unit.set_requires_all_reduce(True)
        for unit in self.reshard_units:
            unit.set_reshard_after_backward(False)

    def after_backward(self, micro_index: int) -> None:
        """Finish gradients that missed an input hook before another graph reuses them."""
        if micro_index == self.last_micro:
            return

        # A detached input or an interleaved forward can leave a gradient
        # ready only after autograd returns. Never send an already reduced
        # shard through RS again.
        for unit in self.reduce_units:
            unit.hsdp_state.reduce_pending_shards()
        if self.reduce_units:
            # The MindSpore reduction queues are shared by all units.
            self.reduce_units[0].wait_for_pending_reductions()

        if not self.shared:
            for unit in self.reshard_units:
                unit.hsdp_state.shard(shard_replicate=False)

    def finish_reductions(self) -> None:
        """Handle unused parameters at the same post-send point as the regular reduction."""
        for unit in self.reduce_units:
            unit.hsdp_state.reduce_skipped_replica_grads()
