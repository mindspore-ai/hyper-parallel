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
"""CLI entry point for running the FakeTensor memory dry-run under ``torchrun``."""

import logging

from hyper_parallel.tools.dryrun import HyperModelsDryRunRunner
from hyper_parallel.tools.dryrun.config import resolve_dryrun_config
from hyper_parallel.tools.dryrun.runtime import DryRunRuntime
from hyper_parallel.trainer.config.parser import parse_training_args

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the rank selected by ``dry_run.rank_id`` from a resolved training YAML."""
    config = parse_training_args()
    dry_run = resolve_dryrun_config(config.dry_run)
    config.dry_run = dry_run
    runtime = DryRunRuntime.from_torchrun_env()
    # Validated before the skip: a rank_id the launch cannot contain must fail
    # instead of letting every worker return 0 without writing a snapshot.
    dry_run.validate(world_size=runtime.world_size)
    if runtime.rank != dry_run.rank_id:
        if runtime.rank == 0:
            logger.warning(
                "This launch simulates dry-run rank %s only; the other %s worker(s), including "
                "this rank 0, exit after rendezvous. Their exit code says nothing about whether "
                "the snapshot was written.",
                dry_run.rank_id, runtime.world_size - 1,
            )
        return
    HyperModelsDryRunRunner(config, runtime).run()


if __name__ == "__main__":
    main()
