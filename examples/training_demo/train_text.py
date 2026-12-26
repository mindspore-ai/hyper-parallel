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
"""Run text training from a resolved Trainer YAML configuration."""

from hyper_parallel.trainer.config.parser import parse_training_args
from hyper_parallel.trainer.config import TrainerConfig


def main() -> None:
    """Build Trainer components and execute the configured training loop."""
    config: TrainerConfig = parse_training_args()
    if getattr(config, "dry_run", None) is not None:
        # A dry-run block turns this into a simulation; the same python entry
        # point serves real, level-0 and level-1 runs so scripts stay one file.
        from hyper_parallel.tools.dryrun import run_dry_run  # pylint: disable=C0415

        # The real branch below does not start the codegen sidecar, so the dry
        # run leaves it off too.
        run_dry_run(config)
        return
    # Imported after the dry-run branch: level 1 loads the trainer inside dry_run_patches().
    from hyper_parallel.trainer.text_trainer import TextTrainer  # pylint: disable=C0415

    trainer = TextTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
