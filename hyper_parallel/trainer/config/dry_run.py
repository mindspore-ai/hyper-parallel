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
"""Dry-run (simulation) configuration block.

A dry run keeps the recipe and the launcher a plain python process, and
replaces the peer-dependent steps of the training path with local no-ops. The
block's presence is the switch, and its fields have defaults::

    dry_run: {}              # level 1, rank 0, world size 8
    dry_run:
      level: 1               # 0: fake collectives + fake compute (memory plan)
                             # 1: fake collectives + real compute
      rank_id: 3             # global rank this process stands for
      world_size: 8192       # rank count of the simulated world

* No block means a real run: every rank trains with the backend the recipe
  names.
* ``level`` defaults to ``1``, fake collectives with real compute on one
  process and one card. Level ``0`` is the logical-memory dry run: collectives
  and compute are both simulated with FakeTensors by
  ``hyper_parallel.tools.dryrun``.
* ``rank_id`` defaults to ``0`` and names the global rank to simulate. It must
  be a non-negative integer strictly inside ``world_size``.
* ``world_size`` defaults to ``8`` and is the rank count of the simulated
  world. It is used as-is; the launcher's ``WORLD_SIZE`` is not consulted.

Both levels are launched the same way, with python on one process, for
example::

    python examples/training_demo/train_text.py recipe.yaml

Enabling the block upgrades the recipe's real backend (``hccl`` / ``nccl`` /
``gloo``) to the fake one in place; see ``TrainerConfig.__post_init__``.
"""

from dataclasses import dataclass


@dataclass
class DryRunConfig:
    """Simulation settings for one dry-run process.

    Args:
        level: Simulation level. ``1`` runs fake collectives with real compute;
            ``0`` runs the FakeTensor logical-memory simulation. Defaults to
            ``1``.
        rank_id: Global rank this process stands for. Defaults to ``0`` and
            must lie inside ``world_size``.
        world_size: Rank count of the world being simulated. Defaults to ``8``.
    """

    level: int = 1
    rank_id: int = 0
    world_size: int = 8

    def __post_init__(self) -> None:
        """Validate the block and the simulated identity it names.

        Raises:
            ValueError: A field has the wrong type, names an unsupported
                level, or ``rank_id`` lies outside ``world_size``.
        """
        if isinstance(self.level, bool) or not isinstance(self.level, int):
            raise ValueError(
                "dry_run.level must be an integer, got "
                f"{self.level!r}. Supported levels are 0 and 1."
            )
        if self.level not in (0, 1):
            raise ValueError(
                f"dry_run.level must be 0 or 1, got {self.level!r}. "
                "Level 0 is fake collectives with fake compute "
                "(logical memory); level 1 is fake collectives with real compute."
            )

        if self.rank_id is None or isinstance(self.rank_id, bool) or not isinstance(self.rank_id, int):
            raise ValueError(
                "dry_run.rank_id must be an integer, got "
                f"{self.rank_id!r}. The block names one global rank of the "
                "simulated world, for example --dry_run.rank_id=0."
            )
        if self.rank_id < 0:
            raise ValueError(
                f"dry_run.rank_id must be non-negative, got {self.rank_id!r}."
            )

        if self.world_size is None or isinstance(self.world_size, bool) or not isinstance(self.world_size, int):
            raise ValueError(
                "dry_run.world_size must be an integer, got "
                f"{self.world_size!r}. It is the rank count of the world being "
                "simulated, for example --dry_run.world_size=8192."
            )
        if self.world_size < 1:
            raise ValueError(
                "dry_run.world_size must be at least 1, got "
                f"{self.world_size!r}."
            )
        if self.rank_id >= self.world_size:
            raise ValueError(
                f"dry_run.rank_id={self.rank_id} must be inside the simulated "
                f"world of size {self.world_size}."
            )

__all__ = ["DryRunConfig"]
