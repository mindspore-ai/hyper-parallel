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
"""CheckpointingConfig typed config for checkpoint save/load.

Following design doc 04_checkpoint.md.
"""

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass
class CheckpointingConfig:
    """Checkpointing typed config.

    Following design doc 04_checkpoint.md.

    ``save_hf_weights`` additionally exports a Transformers-compatible model
    under the current global-step directory. The remaining consolidated-export
    fields are declared by the design doc but are not yet consumed by
    :class:`~hyper_parallel.trainer.callbacks.checkpoint_callback.CheckpointerCallback`.
    """

    # Master switch for the *write* path only. Restoring is governed solely by
    # ``restore_from``, so ``save_ckpt=false`` with a ``restore_from`` set means
    # "start from this checkpoint but do not write any more" rather than
    # silently doing nothing.
    save_ckpt: bool = True
    checkpoint_dir: str = "./checkpoints"
    save_steps: int = 0  # save every N optimizer steps (0 = disabled)
    save_epochs: int = 1  # save every N epochs
    # Save after this many elapsed training minutes, at the next completed
    # optimizer step. A non-positive value disables time-based saving.
    save_time_interval_minutes: float = 0.0
    # Maximum number of completed ``global_step_*`` directories to retain.
    # None or a non-positive value disables checkpoint rotation.
    save_total_limit: Optional[int] = None
    is_async: bool = False
    # Async cross-rank coordination: True uses Gloo; False uses shared storage.
    use_gloo: bool = False
    # Extra replica payload and shard coverage checks; scan data on every save.
    dcp_consistency_check: bool = False
    is_peft: bool = False  # persist trainable (adapter) weights only
    save_optimizer: bool = True
    save_train_state: bool = True
    save_hf_weights: bool = False
    # Where the per-step training state (step/epoch, lr_scheduler, dataloader
    # position, RNG) is written:
    #   True  --- one torch.save file per rank under ``extra_state/``. Always
    #             correct, and the only safe choice when any of that state
    #             differs across ranks.
    #   False --- embedded in the DCP state dict. Fewer files, but DCP
    #             deduplicates entries that share an FQN across ranks, so every
    #             rank restores whichever rank's copy won. Only use this when the
    #             extra state is rank-invariant (deterministic training, uniform
    #             input shapes).
    # The load side auto-detects which layout a checkpoint used, so this flag can
    # be flipped between runs.
    save_extra_state_per_rank: bool = True

    restore_from: Optional[str] = None  # "LATEST" or specific path
    restore_optimizer: bool = True
    # Which requested checkpoint namespaces may have missing entries during restore.
    partial_load_mode: Literal["none", "model", "optimizer", "all"] = "none"
    restore_train_state: bool = True  # step/epoch, lr_scheduler, dataloader, RNG
    # Restore progress/scheduler/RNG while deliberately replaying data from the
    # loader's configured start. This is useful for a validation warm start in
    # which every topology must consume the same fixed replay, including when
    # the loader cannot reshard a saved cursor across DP world sizes. Keep this
    # enabled for ordinary K-to-K+N training continuation.
    restore_dataloader_state: bool = True

    model_save_format: str = "safetensors"
    # Whether to additionally export merged HF weights: "none" (never) |
    # "final" (only at the end of training) | "every" (on every save).
    # The disabled setting is uniformly "none" (a YAML-safe Literal value),
    # replacing the old design's "false" enum value ("false" would be parsed
    # as a bool by PyYAML; see the decision in 04_checkpoint.md section 4.2).
    save_consolidated: Literal["none", "final", "every"] = "final"
    staging_dir: Optional[str] = None
    best_metric_key: str = "default"
    # Skip Host Engram row seeding only for explicit, strict training resumes.
    fast_host_resume: bool = False

    def can_defer_host_init(self) -> bool:
        """Require a restore that fails closed if the requested checkpoint is absent."""
        return bool(
            self.fast_host_resume and self.restore_from and str(self.restore_from).upper() != "LATEST"
            and self.partial_load_mode == "none" and not self.is_peft
            and self.restore_optimizer and self.restore_train_state and self.restore_dataloader_state
        )
