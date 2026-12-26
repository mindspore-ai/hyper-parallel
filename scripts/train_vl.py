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
"""Vision-language training entry point for the AutoModel workflow."""

import sys

from hyper_parallel.codegen.train_sidecar import start_codegen_sidecar
from hyper_parallel.trainer.config import TrainerConfig
from hyper_parallel.trainer.config.parser import parse_training_args


def main() -> None:
    """Resolve configured components and execute vision-language training."""
    config: TrainerConfig = parse_training_args()
    if getattr(config, "dry_run", None) is not None:
        # Same recipe, same command as a real run; a dry_run block turns it into
        # a simulation. Dispatching here keeps one python entry point for both.
        from hyper_parallel.tools.dryrun import run_dry_run  # pylint: disable=C0415

        # The real branch below starts the codegen sidecar, so the dry run does too.
        run_dry_run(config, trainer="vlm", start_codegen_sidecar=True)
        return
    # Imported after the dry-run branch: level 1 loads the trainer inside dry_run_patches().
    from hyper_parallel.trainer.vlm_trainer import VLMTrainer  # pylint: disable=C0415

    start_codegen_sidecar(config._yaml_path, sys.argv[2:])  # pylint: disable=protected-access
    trainer = VLMTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
