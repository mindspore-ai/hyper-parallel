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
"""Worker: numeric gradient-sync parity for graph DDP/HSDP/FSDP at ``pp=1``.

Distinct per-rank data makes missing gradient reductions observable: DDP ranks
must agree on full parameters, HSDP replicas on each shard, and FSDP shards must
gather to the DDP reference trajectory.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List

import torch
import torch.distributed as dist

from tests.torch.compile._graph_pp_st_helpers import (
    _assert_consistent_within_group,
    _assert_distinct_inputs,
    _assert_states_close,
    _build_trainer_config,
    _gather_full,
    _local_state,
    _require_pipeline_example,
)
from hyper_parallel.trainer.callbacks import Callback, TrainerState
from hyper_parallel.trainer.text_trainer import TextTrainer

_STEPS = 3
_MODE_SHARD = {"fsdp": 4, "hsdp": 2, "ddp": 1}
_DDP_REFERENCE = "ddp_full.pt"


class _ParityProbe(Callback):
    """Record inputs/losses and run the gradient-sync check while groups live."""

    def __init__(self, trainer, mode: str, parity_dir: str) -> None:
        """Bind the probe to the trainer and the requested DP mode."""
        super().__init__(trainer)
        self.mode = mode
        self.parity_dir = parity_dir
        self.losses: List[float] = []
        self.input_fingerprints: List[float] = []

    def on_micro_step_begin(
        self, state: TrainerState, micro_batch: Dict[str, Any], **kwargs: Any
    ) -> None:
        """Fingerprint each micro-batch so identical per-rank data is caught.

        Args:
            state: Current trainer state.
            micro_batch: Prepared micro-batch inputs for this step.
            **kwargs: Additional hook context.
        """
        del state, kwargs
        input_ids = micro_batch.get("input_ids")
        if isinstance(input_ids, torch.Tensor):
            self.input_fingerprints.append(
                float(input_ids.detach().float().sum().item())
            )

    def on_step_end(
        self, state: TrainerState, loss: float, loss_dict: dict,
        grad_norm: float, **kwargs: Any,
    ) -> None:
        """Record the step loss and reject non-finite values.

        Args:
            state: Current trainer state.
            loss: Scalar loss reported for this step.
            loss_dict: Named loss components for this step.
            grad_norm: Gradient norm reported for this step.
            **kwargs: Additional hook context.
        """
        del state, loss_dict, grad_norm, kwargs
        value = float(loss)
        assert math.isfinite(value), f"non-finite loss: {value}"
        self.losses.append(value)

    def on_train_end(self, state: TrainerState, **kwargs: Any) -> None:
        """Run the mode-specific gradient-sync check while groups are alive.

        Args:
            state: Current trainer state.
            **kwargs: Additional hook context.
        """
        del state, kwargs
        rank = dist.get_rank()
        _assert_distinct_inputs(
            self.input_fingerprints, _STEPS * self.trainer.num_micro_batches
        )
        if self.mode == "ddp":
            cpu_state = _local_state(self.trainer.model)
            _assert_consistent_within_group(cpu_state, None, "ddp world")
            if rank == 0:
                torch.save(
                    cpu_state, os.path.join(self.parity_dir, _DDP_REFERENCE)
                )
            return
        if self.mode == "hsdp":
            replicate_group = self.trainer.mesh.fsdp_non_moe_mesh[
                "fsdp_replicate"
            ].get_group()
            _assert_consistent_within_group(
                _local_state(self.trainer.model),
                replicate_group,
                "hsdp replicate",
            )
            return
        reference_path = os.path.join(self.parity_dir, _DDP_REFERENCE)
        if not os.path.isfile(reference_path):
            raise AssertionError(
                f"missing DDP reference {reference_path}; run the ddp phase first"
            )
        shard_group = self.trainer.mesh.fsdp_non_moe_mesh[
            "fsdp_shard"
        ].get_group()
        full_state = _gather_full(self.trainer.model, shard_group)
        ddp_state = torch.load(reference_path, map_location="cpu")
        _assert_states_close(full_state, ddp_state, f"fsdp rank={rank} full-vs-ddp")


def test_capture_and_compare() -> None:
    """Run one parity mode selected by ``HP_PARITY_MODE`` / ``HP_PARITY_DIR``."""
    _require_pipeline_example()
    mode = os.environ["HP_PARITY_MODE"]
    parity_dir = os.environ["HP_PARITY_DIR"]
    if mode not in _MODE_SHARD:
        raise ValueError(f"unknown parity mode {mode!r}")
    trainer = TextTrainer(
        _build_trainer_config(dp_shard_size=_MODE_SHARD[mode], steps=_STEPS)
    )
    probe = _ParityProbe(trainer.base, mode, parity_dir)
    trainer.base._callbacks.append(probe)  # pylint: disable=protected-access
    trainer.train()
    if trainer.base.state.global_step != _STEPS:
        raise AssertionError(
            f"expected {_STEPS} steps, got {trainer.base.state.global_step}"
        )
    if len(probe.losses) != _STEPS:
        raise AssertionError(
            f"expected {_STEPS} recorded losses, got {probe.losses}"
        )


if __name__ == "__main__":
    test_capture_and_compare()
