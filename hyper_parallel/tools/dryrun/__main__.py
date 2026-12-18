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
"""CLI entry point for running FakeTensor memory dry-run under ``torchrun``.

Also provides ``hyperdryrun`` (issue #1843): a ``torchrun``-compatible launcher
that starts only the ``dry_run.ranks`` workers instead of the whole cluster.
"""

import argparse
import logging
import os
import subprocess
import sys

from hyper_parallel.tools.dryrun import HyperModelsDryRunRunner
from hyper_parallel.tools.dryrun.config import resolve_dryrun_config
from hyper_parallel.tools.dryrun.runtime import DryRunRuntime
from hyper_parallel.trainer.config.parser import parse_training_args

logger = logging.getLogger(__name__)

# torchrun-only rendezvous options accepted for script reuse and ignored.
_IGNORED_LAUNCHER_OPTIONS = (
    "--rdzv_backend", "--rdzv_endpoint", "--rdzv_id", "--rdzv_conf",
    "--master_addr", "--master_port", "--module",
)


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


def _parse_launcher_args(argv):
    """Split ``torchrun``-style launcher options from training config tokens."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--nnodes", type=int, default=None)
    parser.add_argument("--nproc_per_node", "--nproc-per-node", dest="nproc_per_node", type=int, default=None)
    parser.add_argument("--node_rank", type=int, default=None)
    parser.add_argument("--world_size", type=int, default=None)
    parser.add_argument("--standalone", action="store_true")
    for name in _IGNORED_LAUNCHER_OPTIONS:
        parser.add_argument(name, default=None)
    return parser.parse_known_args(argv)


def _resolve_world_size(launcher, dry_run) -> int:
    """Virtual world size: CLI > YAML ``dry_run.world_size`` > env > 1."""
    if launcher.world_size is not None:
        return launcher.world_size
    if launcher.nnodes is not None and launcher.nproc_per_node is not None:
        return launcher.nnodes * launcher.nproc_per_node
    if dry_run.world_size is not None:
        return dry_run.world_size
    if os.environ.get("WORLD_SIZE") is not None:
        return int(os.environ["WORLD_SIZE"])
    return 1


def _target_ranks(dry_run, launcher, nproc: int):
    """Ranks to run on this node (all for single-node, node slice otherwise)."""
    ranks = list(dry_run.ranks)
    if launcher.node_rank is not None:
        lo = launcher.node_rank * nproc
        ranks = [rank for rank in ranks if lo <= rank < lo + nproc]
    return ranks


def hyperdryrun_main(argv=None) -> None:
    """Launch only ``dry_run.ranks`` workers without a full ``torchrun`` cluster.

    Single-node with one target rank runs in-process; otherwise one subprocess
    per target rank is spawned with ``RANK``/``WORLD_SIZE``/``LOCAL_RANK`` set,
    re-using the standard ``python -m hyper_parallel.tools.dryrun`` worker path.
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    launcher, training = _parse_launcher_args(tokens)
    config = parse_training_args(training)
    dry_run = resolve_dryrun_config(config.dry_run)
    config.dry_run = dry_run
    world_size = _resolve_world_size(launcher, dry_run)
    dry_run.validate(world_size=world_size)
    nproc = launcher.nproc_per_node or 1
    targets = _target_ranks(dry_run, launcher, nproc)
    if not targets:
        logger.info("No dry_run.ranks fall on node_rank=%s; exiting", launcher.node_rank)
        return
    if len(targets) == 1 and launcher.node_rank is None:
        rank = targets[0]
        DryRunRuntime.from_explicit(rank, world_size, rank % nproc)
        sys.argv = [sys.argv[0], *training]
        main()
        return
    workers = []
    for rank in targets:
        env = dict(os.environ)
        env["RANK"] = str(rank)
        env["WORLD_SIZE"] = str(world_size)
        env["LOCAL_RANK"] = str(rank % nproc)
        workers.append(subprocess.Popen(
            [sys.executable, "-m", "hyper_parallel.tools.dryrun", *training], env=env,
        ))
    codes = [worker.wait() for worker in workers]
    if any(codes):
        raise SystemExit(max(codes))


if __name__ == "__main__":
    main()
