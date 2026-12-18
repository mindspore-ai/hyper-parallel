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
import os
import sys
from typing import Optional

logger = logging.getLogger(__name__)


def launcher_identity() -> Optional[tuple[int, int]]:
    """Read the worker identity from the launcher environment.

    Returns:
        ``(rank, world_size)``, or ``None`` when the process was not launched by
        ``torchrun``; the caller then reports that through the full runtime path.
    """
    try:
        return int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    except (KeyError, ValueError):
        return None


def _override_rank_id(overrides: list[str]) -> tuple[bool, Optional[int]]:
    """Resolve ``dry_run.rank_id`` from CLI overrides; decided=False means fall through."""
    selected = None
    for override in overrides:
        if "=" not in override:
            continue
        path, value = override.split("=", 1)
        if path == "dry_run":
            # A whole-section override can carry any shape; let the resolver read it.
            return True, None
        if path == "dry_run.rank_id":
            selected = value
    if selected is None:
        return False, None
    try:
        return True, int(selected)
    except ValueError:
        return True, None


def _rank_id_from_recipe(path: str) -> Optional[int]:
    """Read only ``dry_run.rank_id`` from the recipe; ``None`` when it is unclear."""
    try:
        import yaml  # pylint: disable=import-outside-toplevel
    except ImportError:
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            document = yaml.safe_load(handle) or {}
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    if not isinstance(document, dict):
        return None
    dry_run = document.get("dry_run")
    if dry_run is None:
        return 0
    if not isinstance(dry_run, dict):
        return None
    rank_id = dry_run.get("rank_id", 0)
    if isinstance(rank_id, bool) or not isinstance(rank_id, int):
        return None
    return rank_id


def configured_rank_id(argv: list[str]) -> Optional[int]:
    """Read ``dry_run.rank_id`` from the recipe without importing the trainer.

    A worker that is not the simulated rank only has to learn that fact and
    stop. Loading the trainer to find it would import ``torch``, ``torch_npu``,
    and the accelerator runtime it registers in every worker of the launch,
    which is what a host with fewer devices than workers cannot afford.

    Only ``yaml`` is touched here, and only the one field. ``None`` means the
    value cannot be read cheaply and unambiguously; the caller then falls back
    to the authoritative parser, which is slower but never wrong.

    Args:
        argv: Argument tokens excluding the program name, as ``parse_training_args``
            accepts them.

    Returns:
        The configured rank, or ``None`` when it must be resolved the full way.
    """
    overrides = [token[2:] for token in argv if token.startswith("--")]
    positional = [token for token in argv if not token.startswith("--")]
    if not positional:
        return None
    decided, rank_id = _override_rank_id(overrides)
    if decided:
        return rank_id
    return _rank_id_from_recipe(positional[0])


def main() -> None:
    """Run the rank selected by ``dry_run.rank_id`` from an unread training YAML.

    The rank decision happens before anything imports the training stack: only
    the worker that simulates the configured rank loads torch, so the workers
    that are not simulated cost one short-lived process each and never touch an
    accelerator, regardless of how many devices this host actually owns.
    """
    identity = launcher_identity()
    # The rank is only meaningful under the launcher; without one the full path
    # reports that, and there is no worker to skip.
    rank_id = configured_rank_id(sys.argv[1:]) if identity is not None else None
    if identity is not None and rank_id is not None:
        rank, world_size = identity
        if rank_id < 0:
            raise ValueError("dry_run.rank_id must be a non-negative integer")
        if rank_id >= world_size:
            raise ValueError(
                f"dry_run.rank_id must be smaller than launcher world size {world_size}"
            )
        if rank != rank_id:
            logger.info(
                "Dry-run rank %s exits: this launch simulates rank %s only.", rank, rank_id
            )
            if rank == 0:
                logger.warning(
                    "This launch simulates dry-run rank %s only; the other %s worker(s), including "
                    "this rank 0, exit before the accelerator stack is loaded. Their exit code says "
                    "nothing about whether the snapshot was written.",
                    rank_id, world_size - 1,
                )
            return

    # pylint: disable=import-outside-toplevel
    from hyper_parallel.tools.dryrun import HyperModelsDryRunRunner
    from hyper_parallel.tools.dryrun.config import resolve_dryrun_config
    from hyper_parallel.tools.dryrun.runtime import DryRunRuntime
    from hyper_parallel.trainer.config.parser import parse_training_args

    config = parse_training_args()
    dry_run = resolve_dryrun_config(config.dry_run)
    config.dry_run = dry_run
    runtime = DryRunRuntime.from_torchrun_env()
    # Validated here as well: a rank_id the launch cannot contain must fail
    # instead of letting every worker return 0 without writing a snapshot.
    dry_run.validate(world_size=runtime.world_size)
    if runtime.rank != dry_run.rank_id:
        # Only reachable when the cheap pre-read could not decide the rank, for
        # example a whole-section --dry_run override; the decision itself is the
        # same one taken above.
        logger.info(
            "Dry-run rank %s exits: this launch simulates rank %s only.",
            runtime.rank, dry_run.rank_id,
        )
        if runtime.rank == 0:
            logger.warning(
                "This launch simulates dry-run rank %s only; every other worker, including this "
                "rank 0, exits without writing a snapshot. The exit code says nothing about "
                "whether one was written.",
                dry_run.rank_id,
            )
        return
    HyperModelsDryRunRunner(config, runtime).run()


if __name__ == "__main__":
    main()
