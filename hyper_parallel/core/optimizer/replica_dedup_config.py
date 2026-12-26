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
"""Configuration for optimizer state deduplication across replicas."""

from dataclasses import asdict, dataclass, field
from typing import Optional, Union


_DEFAULT_FLAT_BUCKET_SIZE_MIB = 128
_WHOLE_BROADCAST_BYTES = 256 * 1024 ** 2


@dataclass
class ReplicaDedupSizes:
    """Count ranks sharing one copy of optimizer state within each replica domain."""

    dense: int = -1
    expert: int = -1
    vocab: int = -1

    def __post_init__(self) -> None:
        """Validate group sizes before the actual replica meshes are available."""
        for domain, size in asdict(self).items():
            if isinstance(size, bool) or not isinstance(size, int) or (size != -1 and size <= 0):
                raise ValueError(f"replica_dedup.dedup_size.{domain} must be -1 or a positive integer, got {size!r}")

    def resolve(self, domain: str, replicas: int, *, replica_limit: Optional[int] = None) -> int:
        """Resolve the requested size against the parameter's actual replica axis.

        The legacy Muon limit uses the entire axis when it has fewer replicas.
        Explicit per-domain sizes must agree with the inferred group size.
        """
        size = getattr(self, domain)
        if replica_limit is None:
            return replicas if size == -1 else size
        inferred = min(replica_limit, replicas)
        if size not in (-1, inferred):
            raise ValueError(
                f"Muon hsdp_replica_count={replica_limit} implies R={inferred} for P={replicas}, "
                f"which conflicts with replica_dedup.dedup_size.{domain}={size}"
            )
        return inferred


@dataclass
class ReplicaDedupConfig:
    """Share optimizer updates and state across replicas of existing model shards.

    The Flat bucket limit covers the gathered output per rank, including padding.
    overlap_dedup_gather lets Flat and Whole weight transfers overlap
    later independent updates within the same optimizer step.
    """

    enabled: bool = True
    dedup_size: ReplicaDedupSizes = field(default_factory=ReplicaDedupSizes)
    overlap_dedup_gather: bool = True
    bucket_size_mib: int = _DEFAULT_FLAT_BUCKET_SIZE_MIB

    def __post_init__(self) -> None:
        """Normalize per-domain sizes and validate the Flat bucket limit."""
        if not isinstance(self.enabled, bool):
            raise ValueError("replica_dedup.enabled must be a boolean")
        if isinstance(self.dedup_size, dict):
            self.dedup_size = ReplicaDedupSizes(**dict(self.dedup_size))
        elif not isinstance(self.dedup_size, ReplicaDedupSizes):
            raise ValueError("replica_dedup.dedup_size must be a mapping or ReplicaDedupSizes")
        if not isinstance(self.overlap_dedup_gather, bool):
            raise ValueError("replica_dedup.overlap_dedup_gather must be a boolean")
        size = self.bucket_size_mib
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"replica_dedup.bucket_size_mib must be a positive integer, got {size!r}")

    @classmethod
    def from_value(cls, value: Union["ReplicaDedupConfig", dict]) -> "ReplicaDedupConfig":
        """Normalize Python options for both Trainer and independent training loops."""
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(**value)
        raise TypeError("replica_dedup must be a ReplicaDedupConfig or a mapping")

    def bucket_size_bytes(self, mode: str) -> int:
        """Return the per-rank Flat gather output limit or the Whole broadcast payload limit."""
        if mode == "whole":
            return _WHOLE_BROADCAST_BYTES
        return self.bucket_size_mib * 1024 ** 2

    def to_dict(self) -> dict:
        """Serialize only the non-default settings using the public hierarchy."""
        result = {}
        if not self.enabled:
            result["enabled"] = False
        sizes = {key: size for key, size in asdict(self.dedup_size).items() if size != -1}
        if sizes:
            result["dedup_size"] = sizes
        if not self.overlap_dedup_gather:
            result["overlap_dedup_gather"] = False
        if self.bucket_size_mib != _DEFAULT_FLAT_BUCKET_SIZE_MIB:
            result["bucket_size_mib"] = self.bucket_size_mib
        return result
