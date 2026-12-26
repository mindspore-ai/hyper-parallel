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
from dataclasses import dataclass
from typing import Any, Literal, Optional


@dataclass
class DryRunConfig:
    """Configuration for logical LLM memory analysis.

    One execution simulates exactly one rank. The launcher supplies the worker
    identity and ``WORLD_SIZE`` exactly as it does for a real run; the device
    ordinal is not configured here, and ``DryRunRuntime.torch_device()`` takes it
    from the accelerator backend's ``current_device()`` on the device path. Only
    the rank to simulate has to be named; covering several ranks means launching
    once per rank.

    Snapshot persistence is controlled by the trainer-wide ``memory`` section
    (``memory.enable``, ``memory.save_path``, and ``memory.dump_ranks``), so a
    recipe configures real and dry-run memory snapshots the same way.

    Args:
        target_device: Target accelerator type to simulate (``"npu"`` or ``"cuda"``).
        rank_id: Global rank this execution simulates.
    """

    target_device: Literal["npu", "cuda"] = "npu"
    rank_id: int = 0

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "DryRunConfig":
        """Build a config from a raw mapping, rejecting the removed snapshot section.

        Args:
            value: Raw mapping parsed from the recipe.

        Returns:
            Resolved :class:`DryRunConfig` instance.
        """
        raw_fields = dict(value)
        if "snapshot" in raw_fields:
            raise ValueError(
                "dry_run.snapshot has been removed; control snapshot persistence "
                "with memory.enable, memory.save_path, and memory.dump_ranks"
            )
        return cls(**raw_fields)

    def validate(self, world_size: Optional[int] = None) -> None:
        """Validate the simulated rank identity.

        Args:
            world_size: Launched world size, used to check the rank upper bound.
        """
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
    "resolve_dryrun_config",
]
