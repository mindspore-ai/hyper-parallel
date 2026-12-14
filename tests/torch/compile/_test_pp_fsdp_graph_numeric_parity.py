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
"""Worker: numeric ``PP=2 x FSDP=2`` update parity against a ``PP=2`` DDP run.

After an optimizer step each stage's FSDP shards gather to full parameters and
must match the equivalent DDP baseline on the same stage and data lanes.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist

from tests.torch.compile._graph_pp_st_helpers import (
    _assert_consistent_within_group,
    _assert_states_close,
    _build_trainer_config,
    _gather_full,
    _local_state,
    _require_pipeline_example,
)
from hyper_parallel.trainer.callbacks import Callback, TrainerState
from hyper_parallel.trainer.text_trainer import TextTrainer

_STEPS = 2
_PP_SIZE = 2
_MODE_SHARD = {"ddp": 1, "fsdp": 2}
_DDP_STAGE = "ddp_stage_{}.pt"


class _ParityProbe(Callback):
    """Compare per-stage parameter updates against the DDP reference."""

    def __init__(self, trainer, mode: str, parity_dir: str) -> None:
        """Bind the probe to the trainer and the requested DP mode."""
        super().__init__(trainer)
        self.mode = mode
        self.parity_dir = parity_dir

    def on_train_end(self, state: TrainerState, **kwargs: Any) -> None:
        """Run the mode-specific update-parity check while groups are alive.

        Args:
            state: Current trainer state.
            **kwargs: Additional hook context.
        """
        del state, kwargs
        stage = int(self.trainer.mesh.pp_rank)
        dp_rank = int(self.trainer.mesh.dp_rank)
        if self.mode == "ddp":
            replicate_group = self.trainer.mesh.fsdp_non_moe_mesh[
                "fsdp_replicate"
            ].get_group()
            stage_state = _local_state(self.trainer.model)
            _assert_consistent_within_group(
                stage_state, replicate_group, f"ddp stage={stage}"
            )
            if dp_rank == 0:
                torch.save(
                    stage_state,
                    os.path.join(self.parity_dir, _DDP_STAGE.format(stage)),
                )
            return
        reference_path = os.path.join(
            self.parity_dir, _DDP_STAGE.format(stage)
        )
        if not os.path.isfile(reference_path):
            raise AssertionError(
                f"missing DDP reference {reference_path}; run the ddp phase first"
            )
        shard_group = self.trainer.mesh.fsdp_non_moe_mesh[
            "fsdp_shard"
        ].get_group()
        full_state = _gather_full(self.trainer.model, shard_group)
        ddp_state = torch.load(reference_path, map_location="cpu")
        _assert_states_close(
            full_state, ddp_state,
            f"fsdp stage={stage} rank={dist.get_rank()}",
        )


def test_capture_and_compare() -> None:
    """Run one parity mode selected by ``HP_PP_PARITY_MODE`` / ``HP_PP_PARITY_DIR``."""
    _require_pipeline_example()
    mode = os.environ["HP_PP_PARITY_MODE"]
    parity_dir = os.environ["HP_PP_PARITY_DIR"]
    if mode not in _MODE_SHARD:
        raise ValueError(f"unknown parity mode {mode!r}")
    trainer = TextTrainer(
        _build_trainer_config(
            dp_shard_size=_MODE_SHARD[mode], steps=_STEPS, pp_size=_PP_SIZE
        )
    )
    probe = _ParityProbe(trainer.base, mode, parity_dir)
    trainer.base._callbacks.append(probe)  # pylint: disable=protected-access
    trainer.train()
    if trainer.base.state.global_step != _STEPS:
        raise AssertionError(
            f"expected {_STEPS} steps, got {trainer.base.state.global_step}"
        )


if __name__ == "__main__":
    test_capture_and_compare()
