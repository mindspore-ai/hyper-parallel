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
"""Dry-run configuration for logical LLM memory analysis."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Optional


@dataclass
class DryRunSnapshotConfig:
    """Logical memory snapshot output settings.

    Args:
        path: Output root directory where ``rank_{rank}/memory.pickle`` is
            written, ``rank`` being the rank this process plays (the runner
            asserts it equals ``rank_id``), or ``None`` to keep the snapshot in
            memory only.
        stack_depth: Maximum Python call-stack depth recorded per allocation.
            Set to ``0`` to disable stack capture.
    """

    path: Optional[str] = "outputs/dry_run"
    stack_depth: int = 64

    def validate(self) -> None:
        """Validate snapshot output path and stack-depth bounds."""
        if self.path is not None and (not isinstance(self.path, str) or not self.path.strip()):
            raise ValueError("dry_run.snapshot.path must be a non-empty string or null")
        if (
                isinstance(self.stack_depth, bool)
                or not isinstance(self.stack_depth, int)
                or not 0 <= self.stack_depth <= 256
        ):
            raise ValueError("dry_run.snapshot.stack_depth must be an integer in [0, 256]")


@dataclass
class DryRunConfig:
    """Configuration for logical LLM memory analysis.

    One execution simulates exactly one rank. The launcher supplies the worker
    identity and ``WORLD_SIZE`` exactly as it does for a real run; the device
    ordinal is not configured here, and ``DryRunRuntime.torch_device()`` takes it
    from the accelerator backend's ``current_device()`` on the device path. Only
    the rank to simulate has to be named; covering several ranks means launching
    once per rank.

    Args:
        target_device: Target accelerator type to simulate (``"npu"`` or ``"cuda"``).
        rank_id: Global rank this execution simulates.
        snapshot: Snapshot persistence and stack-capture settings.
    """

    target_device: Literal["npu", "cuda"] = "npu"
    rank_id: int = 0
    snapshot: DryRunSnapshotConfig = field(default_factory=DryRunSnapshotConfig)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "DryRunConfig":
        """Build a config while normalizing nested snapshot and rank fields.

        Args:
            value: Raw mapping parsed from the recipe.

        Returns:
            Resolved :class:`DryRunConfig` instance.
        """
        raw_fields = dict(value)
        snapshot = raw_fields.get("snapshot")
        if snapshot is None and "snapshot" in raw_fields:
            raw_fields["snapshot"] = DryRunSnapshotConfig(path=None)
        elif isinstance(snapshot, Mapping):
            raw_fields["snapshot"] = DryRunSnapshotConfig(**dict(snapshot))
        return cls(**raw_fields)

    def validate(self, world_size: Optional[int] = None) -> None:
        """Validate the simulated rank identity and snapshot settings.

        Args:
            world_size: Launched world size, used to check the rank upper bound.
        """
        if not isinstance(self.snapshot, DryRunSnapshotConfig):
            raise TypeError("dry_run.snapshot must resolve to DryRunSnapshotConfig")
        self.snapshot.validate()
        if isinstance(self.rank_id, bool) or not isinstance(self.rank_id, int) or self.rank_id < 0:
            raise ValueError("dry_run.rank_id must be a non-negative integer")
        if world_size is not None:
            if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
                raise ValueError("WORLD_SIZE must be a positive integer")
            if self.rank_id >= world_size:
                raise ValueError(
                    f"dry_run.rank_id must be smaller than launcher world size {world_size}"
                )


def resolve_dryrun_config(value: object) -> DryRunConfig:
    """Normalize a raw ``TrainerConfig.dry_run`` field into :class:`DryRunConfig`.

    Args:
        value: ``None``, a raw mapping from YAML, or an existing ``DryRunConfig``.

    Returns:
        Normalized :class:`DryRunConfig`.
    """
    if isinstance(value, DryRunConfig):
        return value
    if value is None:
        return DryRunConfig()
    if isinstance(value, Mapping):
        try:
            return DryRunConfig.from_mapping(value)
        except TypeError as error:
            raise ValueError(f"Invalid dry_run configuration: {error}") from error
    raise TypeError("TrainerConfig.dry_run must resolve to a DryRunConfig, mapping, or null")


__all__ = [
    "DryRunConfig",
    "DryRunSnapshotConfig",
    "resolve_dryrun_config",
]
