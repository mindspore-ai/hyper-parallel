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
"""Unified dry-run entry point for every simulation level.

The block's ``level`` selects the layer: level 0 is the FakeTensor logical
memory run (``HyperModelsDryRunRunner``), level 1 is fake collectives with real
compute. Both run from one python process through :func:`run_dry_run`.

A dry run is one python process that stands for a whole topology: it is
started as ``python -m <entry> <recipe>`` (or with an empty ``dry_run`` block,
which defaults to level 1, rank 0 and world size 8), builds a process group
for the simulated world by itself, and runs the real rank-``N`` code path with
the fake backend. Compute, allocator, weights and data stay real; collectives
are local no-ops. No peers are needed and one card is used.

Level 0 is the existing FakeTensor logical-memory dry run
(``HyperModelsDryRunRunner``): collectives and compute are both simulated and
it writes a memory snapshot. It is launched through the same unified block and
the same python entry as level 1. Each level installs only its own patch stack:
level 1 wraps the run in :func:`dry_run_patches`, while level 0's FakeTensor
patches stay inside its runner.

This module does not build a trainer and does not replace the training loop.
It owns three decisions a real run never makes:

* refusing a launch with peers, where every process would train the same rank
  and fight over one device;
* adopting the simulated identity;
* where the checkpoint goes, so that simulations of different ranks, started
  against the same recipe, do not write into one directory.
"""

import importlib
import logging
import os
from pathlib import Path
from typing import Any

from hyper_parallel.tools.dryrun.runtime_patches import dry_run_patches
from hyper_parallel.trainer.config.dry_run import DryRunConfig

logger = logging.getLogger(__name__)

# Entry points own the real training flow, so they name its trainer; the module
# and class are imported only after the identity and patches are in place.
_TRAINER_SPECS = {
    "text": ("hyper_parallel.trainer.text_trainer", "TextTrainer"),
    "vlm": ("hyper_parallel.trainer.vlm_trainer", "VLMTrainer"),
}


def run_dry_run(
        config: Any,
        *,
        trainer: str = "text",
        start_codegen_sidecar: bool = False,
) -> None:
    """Run one simulated rank from the resolved ``dry_run`` block.

    Args:
        config: Resolved ``TrainerConfig`` whose ``dry_run`` block is set. The
            block already selected ``training.backend="fake"`` at configuration
            time.
        trainer: Which trainer the real entry point builds, ``"text"`` or
            ``"vlm"``. Level 1 imports and instantiates that trainer inside the
            patch block; level 0 only implements ``"text"``.
        start_codegen_sidecar: Whether the real entry point this dry run
            mirrors starts the codegen sidecar. Entries whose real path starts
            it pass ``True``; entries whose real path does not keep the default
            ``False`` so a dry run never adds a side effect the real run lacks.
            Level 0 keeps its existing behavior and never starts the sidecar.

    Raises:
        ValueError: The config carries no unified ``dry_run`` block, the
            trainer is unknown, level 0 is asked for a non-text trainer, or the
            launch started more than one process.
    """
    dry_run = getattr(config, "dry_run", None)
    if not isinstance(dry_run, DryRunConfig):
        raise ValueError(
            "run_dry_run requires a resolved dry_run block (level, rank_id and world_size)")
    if trainer not in _TRAINER_SPECS:
        supported = ", ".join(sorted(_TRAINER_SPECS))
        raise ValueError(
            f"run_dry_run does not support trainer={trainer!r}; expected one of: {supported}")
    if dry_run.level == 0:
        if trainer != "text":
            raise ValueError(
                f"dry_run.level=0 only supports trainer='text' (got {trainer!r}): "
                "the level-0 FakeTensor runner only assembles TextTrainer")
        _run_level_zero(config, dry_run)
    elif dry_run.level == 1:
        _run_level_one(
            config,
            dry_run,
            trainer=trainer,
            start_codegen_sidecar=start_codegen_sidecar,
        )
    else:
        raise ValueError(
            f"run_dry_run does not implement dry_run.level={dry_run.level}")


def _run_level_one(
        config: Any,
        dry_run: DryRunConfig,
        *,
        trainer: str = "text",
        start_codegen_sidecar: bool = False,
) -> None:
    """Run one simulated rank with fake collectives and real compute."""
    rank_id = dry_run.rank_id
    _refuse_multi_process_launch()
    _adopt_identity(rank_id, dry_run.world_size)
    _scope_checkpoint_dir(config, rank_id)
    if start_codegen_sidecar:
        _start_codegen_sidecar(config)
    logger.warning(
        "DRY RUN | level: 1 | collectives: local no-ops | compute: real | this "
        "process runs the code path of global rank %s of %s | "
        "memory figures are this rank's real allocator usage; "
        "throughput and gradient values are NOT a real run's.",
        rank_id,
        dry_run.world_size,
    )

    encoder_config = getattr(getattr(config, "accelerator", None), "encoder_parallel", None)
    if getattr(encoder_config, "enabled", False):
        logger.warning(
            "Dry-run encoder activity and leader projector slots are derived from the "
            "local decoder parent group's batch; different image counts in other "
            "groups can change the real execution path and memory usage."
        )

    # Imported late: the trainer pulls in the whole parallel stack. The
    # peer-dependent steps are patched only for the duration of the run.
    with dry_run_patches():
        module_name, class_name = _TRAINER_SPECS[trainer]
        trainer_cls = getattr(importlib.import_module(module_name), class_name)
        trainer_cls(config).train()


def _run_level_zero(config: Any, dry_run: DryRunConfig) -> None:
    """Bridge the unified block to the existing FakeTensor memory dry run."""
    # Imported late: the level-0 runner pulls in torch and the fake-tensor stack.
    from hyper_parallel.tools.dryrun.config import (  # pylint: disable=C0415
        DryRunConfig as LevelZeroDryRunConfig,
    )
    from hyper_parallel.tools.dryrun.runner import (  # pylint: disable=C0415
        HyperModelsDryRunRunner,
    )
    from hyper_parallel.tools.dryrun.runtime import (  # pylint: disable=C0415
        DryRunRuntime,
        resolve_level_zero_target_device,
    )

    rank_id = dry_run.rank_id
    _refuse_multi_process_launch()
    _adopt_identity(rank_id, dry_run.world_size)
    logger.warning(
        "DRY RUN | level: 0 | collectives: fake | compute: fake (logical "
        "memory) | this process simulates global rank %s of %s on one card.",
        rank_id,
        dry_run.world_size,
    )
    # The unified block has no target_device; pick the host's accelerator so
    # CUDA hosts simulate in CUDA instead of falling back through "npu".
    legacy_config = LevelZeroDryRunConfig(
        rank_id=rank_id, target_device=resolve_level_zero_target_device())
    runtime = DryRunRuntime(rank=rank_id, world_size=dry_run.world_size, local_rank=0)
    original_dry_run = config.dry_run
    config.dry_run = legacy_config
    try:
        HyperModelsDryRunRunner(config, runtime).run()
    finally:
        config.dry_run = original_dry_run


def _refuse_multi_process_launch() -> None:
    """Refuse to run as one process of a launch that laid out several.

    A simulation builds the whole world inside one process, so the other
    processes of such a launch have nothing to do --- but nothing would stop
    them either. Each one would adopt the same simulated rank and run the same
    training step: they are not peers of each other (the fake backend has no
    peers), they are N identical copies.

    The launcher is recognised by ``RANK``, not by ``WORLD_SIZE``: torchrun
    writes both, while a plain launch may set ``WORLD_SIZE`` alone, which the
    runner overwrites with the simulated world size.

    Raises:
        ValueError: The launcher laid out more than one process, or wrote a
            ``WORLD_SIZE`` that is not an integer.
    """
    if os.environ.get("RANK") is None:
        return
    raw_world = os.environ.get("WORLD_SIZE")
    if raw_world is None:
        return
    try:
        world_size = int(raw_world)
    except ValueError as exc:
        raise ValueError(
            f"WORLD_SIZE={raw_world!r} written by the launcher is not an "
            "integer, so the process count of this launch is unknown."
        ) from exc
    if world_size <= 1:
        return
    raise ValueError(
        f"this launch started {world_size} processes, but a dry run is one "
        "process: it builds a process group for the whole simulated world by "
        "itself and needs no peers. Start it with python instead of torchrun."
    )


def _adopt_identity(rank_id: int, world_size: int) -> None:
    """Write the simulated identity into the launcher variables.

    Code throughout the tree reads ``RANK``, ``WORLD_SIZE`` and ``LOCAL_RANK``
    directly. Rather than making each of them aware of the dry-run block, the
    launch writes the identity the block describes once, here, so every reader
    keeps working unchanged and all of them agree on which rank is running.

    ``LOCAL_RANK`` is the device index, not the simulated rank: a dry run
    occupies exactly one card and is the only process on its node, so its
    local index is 0. A run that wants a different card moves it into view
    with ``ASCEND_RT_VISIBLE_DEVICES`` / ``CUDA_VISIBLE_DEVICES``, so that it
    is device 0 of this process.

    Args:
        rank_id: Global rank this process stands for.
        world_size: Rank count of the world being simulated.
    """
    os.environ["RANK"] = str(rank_id)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = "0"


def _scope_checkpoint_dir(config: Any, rank: int) -> None:
    """Append ``rank_{n}`` to ``checkpoint.checkpoint_dir``, idempotently.

    Every other artifact follows the recipe exactly as in a real run. Only the
    checkpoint directory is given a per-rank level: simulations of different
    ranks are separate launches started against the same recipe, and DCP names
    its files ``<...>_rank<N>_...`` inside step directories shared by all ranks
    of one run.
    """
    checkpoint = getattr(config, "checkpoint", None)
    if checkpoint is None:
        return
    value = getattr(checkpoint, "checkpoint_dir", None)
    if not value:
        return
    path = Path(str(value))
    if path.name == f"rank_{rank}":
        return
    checkpoint.checkpoint_dir = str(path / f"rank_{rank}")


def _start_codegen_sidecar(config: Any) -> None:
    """Start the codegen sidecar for entries whose real path starts it."""
    yaml_path = getattr(config, "_yaml_path", None)
    if not yaml_path:
        return
    from hyper_parallel.codegen.train_sidecar import start_codegen_sidecar  # pylint: disable=C0415

    start_codegen_sidecar(yaml_path, list(getattr(config, "_cli_overrides", ())))


__all__ = ["run_dry_run"]
