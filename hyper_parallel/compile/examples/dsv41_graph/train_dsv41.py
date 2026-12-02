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
"""Train the DeepSeek V4.1 example with an optional shared initial checkpoint."""

from __future__ import annotations

import argparse
from collections import deque
import logging
import os
from pathlib import Path
from statistics import mean
import tempfile
from typing import Any

import torch.distributed as dist

from hyper_parallel.compile.checkpoint_metadata import annotate_model_state_dict
from hyper_parallel.components.checkpoint import build_checkpointer
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.runtime.random import set_seed
from hyper_parallel.trainer.text_trainer import TextTrainer


logger = logging.getLogger(__name__)
PERFORMANCE_STEPS = 20


def _save_initial_checkpoint(trainer: Any, root: Path, recipe: Path) -> None:
    """Save the initial model collectively and atomically publish its location."""
    generation = [None]
    if trainer.global_rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        generation[0] = Path(tempfile.mkdtemp(prefix="init-", dir=root)).name
    dist.broadcast_object_list(generation)
    checkpoint = root / generation[0] / "step_0"
    visibility = [None] * trainer.world_size
    dist.all_gather_object(visibility, checkpoint.parent.is_dir())
    if not all(visibility):
        raise RuntimeError("./saved_ckpt must be on shared storage visible to all training ranks")

    state_dict = trainer.model.state_dict()
    annotate_model_state_dict(trainer, state_dict)
    build_checkpointer().save(str(checkpoint), {"model": state_dict}, global_step=0)
    if trainer.global_rank == 0:
        metadata = recipe.parent / "step_0_recipe.json"
        (checkpoint / "recipe.json").write_bytes(metadata.read_bytes())
        link = checkpoint.parent / "latest-link"
        link.symlink_to(checkpoint.relative_to(root), target_is_directory=True)
        os.replace(link, root / "step_0")
        logger.info("Step 0 model checkpoint saved at %s", root / "step_0")
    dist.barrier()


class _Dsv41Trainer(TextTrainer):
    """Add step-zero checkpoint export and end-of-run performance logging."""

    def __init__(self, recipe: Path, save_path: Path | None) -> None:
        self.recipe = recipe
        self.save_path = save_path
        self.performance = deque(maxlen=PERFORMANCE_STEPS)
        super().__init__(load_training_config(recipe))

    def on_train_begin(self) -> None:
        """Restore existing weights or export the just-initialized weights."""
        restore_from = self.base.config.checkpoint.restore_from
        if restore_from is not None:
            generations = [None] * self.base.world_size
            dist.all_gather_object(generations, Path(restore_from).parent.name)
            if len(set(generations)) != 1:
                raise RuntimeError("Ranks selected different step 0 checkpoints under ./saved_ckpt")
        super().on_train_begin()
        if self.save_path is not None:
            _save_initial_checkpoint(self.base, self.save_path, self.recipe)
        if self.save_path is not None or restore_from is not None:
            training = self.base.config.training
            set_seed(training.seed, training.enable_full_determinism)

    def on_step_end(self, loss: Any = None, loss_dict: Any = None, grad_norm: Any = None) -> None:
        """Keep the same step time and throughput metrics published to the log."""
        super().on_step_end(loss, loss_dict, grad_norm)
        if self.base.global_rank == 0:
            metrics = getattr(self.base, "step_env_metrics", {})
            if metrics:
                self.performance.append((metrics["performance/step_time"], metrics["performance/tokens_per_second"]))

    def on_train_end(self) -> None:
        """Report arithmetic means for the last 20 optimizer steps on rank zero."""
        super().on_train_end()
        if self.base.global_rank != 0:
            return
        if len(self.performance) < PERFORMANCE_STEPS:
            logger.warning("Performance summary skipped after %d steps (requires %d)",
                           len(self.performance), PERFORMANCE_STEPS)
            return
        times, throughputs = zip(*self.performance)
        logger.info("Performance over last %d steps: mean step time %.3f s, mean throughput %.2f tokens/s",
                    PERFORMANCE_STEPS, mean(times), mean(throughputs))


def main() -> None:
    """Run the resolved DSV4.1 training configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--save-path", type=Path)
    args = parser.parse_args()
    _Dsv41Trainer(args.recipe, args.save_path).train()


if __name__ == "__main__":
    main()
