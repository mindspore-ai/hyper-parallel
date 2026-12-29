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
"""Execute disjoint parameter sets through a single logical optimizer."""

from typing import Callable, Optional

import torch


def has_step_hooks(optimizer: torch.optim.Optimizer) -> bool:
    """Check both PyTorch step hook registries before splitting a logical update."""
    return any(getattr(optimizer, name) for name in ("_optimizer_step_pre_hooks", "_optimizer_step_post_hooks"))


class OptimizerPipeline:
    """Share state and parameter groups while publishing each completed stage in order.

    The factory must return a fresh optimizer whose updates are independent across
    parameters. Persistent state must use the public state mapping or a group
    step counter that advances even on empty groups. Other options are read-only.
    Empty local groups are valid. The caller owns synchronization of submitted work.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, factory: Callable,
                 stages: list[set[torch.nn.Parameter]], prepare: Optional[Callable] = None) -> None:
        """Bind exactly one stage per parameter without creating additional state tensors."""
        self.optimizer = optimizer
        self.prepare = prepare
        self.workers = []
        remaining = {p for group in optimizer.param_groups for p in group["params"]}
        for members in stages:
            if not members <= remaining:
                raise ValueError("Stage contains an unknown or repeated optimizer parameter")
            remaining.difference_update(members)
            groups = [dict(group, params=[p for p in group["params"] if p in members])
                      for group in optimizer.param_groups]
            self.workers.append(self._make_worker(factory, groups))
        if remaining or not self.workers:
            raise ValueError("Stages must cover every optimizer parameter")

    def _make_worker(self, factory: Callable, groups: list[dict]) -> torch.optim.Optimizer:
        """Check that a fresh worker preserves parameter identity before sharing state."""
        expected = [[id(p) for p in group["params"]] for group in groups]
        worker = factory(groups)
        if type(worker) is not type(self.optimizer) or worker is self.optimizer or worker.state:
            raise ValueError("Stage factory must return a fresh optimizer of the same type with lazy state")
        if [[id(p) for p in group["params"]] for group in worker.param_groups] != expected:
            raise ValueError("Stage factory changed parameter groups")
        if has_step_hooks(worker):
            raise ValueError("Stage factories must not install per-step hooks")
        worker.state = self.optimizer.state
        return worker

    def step(self, submit: Callable[[int], None]) -> None:
        """Advance the logical groups once and publish every stage, even on empty ranks.

        Args:
            submit: Callback receiving the stage index after its native update.
        """
        for index, worker in enumerate(self.workers):
            worker.state = self.optimizer.state
            for source, target in zip(self.optimizer.param_groups, worker.param_groups):
                target.update({k: v for k, v in source.items() if k != "params"})
                if torch.is_tensor(source.get("step")):
                    # A worker may increment the group counter in place.
                    target["step"] = source["step"].clone()
            if self.prepare is not None:
                self.prepare(self.optimizer, worker)
            worker.step()
            submit(index)
        for source, target in zip(self.optimizer.param_groups, self.workers[-1].param_groups):
            if "step" in target:
                source["step"] = target["step"]
        # PyTorch LR schedulers track calls on the public optimizer only.
        self.optimizer._opt_called = True  # pylint: disable=protected-access
