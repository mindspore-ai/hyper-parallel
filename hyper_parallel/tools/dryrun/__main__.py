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
"""CLI entry point for running FakeTensor memory dry-run under ``torchrun``."""

import logging

from hyper_parallel.tools.dryrun import HyperModelsDryRunRunner
from hyper_parallel.tools.dryrun.config import resolve_dryrun_config
from hyper_parallel.tools.dryrun.runtime import DryRunRuntime
from hyper_parallel.trainer.config.parser import parse_training_args

logger = logging.getLogger(__name__)


def main() -> None:
    """Run dry-run from a resolved training YAML and optional CLI overrides."""
    config = parse_training_args()
    dry_run = resolve_dryrun_config(config.dry_run)
    config.dry_run = dry_run
    runtime = DryRunRuntime.from_torchrun_env()
    dry_run.validate(world_size=runtime.world_size)
    if runtime.rank not in dry_run.ranks:
        logger.info("Skipping dry-run rank %s; dry_run.ranks=%s", runtime.rank, dry_run.ranks)
        return
    HyperModelsDryRunRunner(config, runtime).run()


if __name__ == "__main__":
    main()
