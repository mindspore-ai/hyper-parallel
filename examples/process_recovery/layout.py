#!/usr/bin/env python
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
"""Validate mirrored expert ownership before launching a TP1/PP1 training job."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterable, Iterator


def _divide(total: int, parts: int, name: str) -> int:
    if total <= 0 or parts <= 0 or total % parts:
        raise ValueError(f"Invalid {name} partition: {total} over {parts}")
    return total // parts


@dataclass(frozen=True)
class Layout:
    """One expert and vocabulary shard group per independent replica."""

    world: int
    cp: int
    ep: int
    experts: int
    replicas: int
    dp: int
    vp: int
    edp_shards: int

    @classmethod
    def resolve(cls, config: dict, world: int, replicas: int) -> "Layout":
        """Derive the expected layout and reject accidental single-copy HA."""
        mesh = config["accelerator"]
        if mesh["tp_size"] != 1 or mesh["pp_size"] != 1:
            raise ValueError("The global bias reduction requires TP=PP=1")
        if config["high_availability"]["worker_recovery"]["enable"] and replicas < 2:
            raise ValueError("Worker recovery needs independent replicas")
        cp, ep = mesh["cp_size"], mesh["ep_size"]
        dp = _divide(world, cp, "context")
        vp = _divide(world, replicas, "replica")
        _divide(vp, cp, "replica context")
        edp = _divide(vp, ep, "expert")
        experts = config["model"]["num_routed_experts"]
        _divide(experts, ep, "routed experts")
        if config["fsdp_config"]["edp_shard_size"] != edp or mesh["vp_size"] != vp:
            raise ValueError(f"Expected edp_shard_size={edp}, vp_size={vp}")
        return cls(world, cp, ep, experts, replicas, dp, vp, edp)

    def aligned_assets(self, assets: dict) -> dict:
        """Pad physical rows in a private copy before model construction."""
        rows = assets["num_embeddings"]
        if not rows or any(not isinstance(n, int) or n <= 0 for n in rows):
            raise ValueError("Invalid logical vocabulary")
        padded = [((n + self.vp - 1) // self.vp) * self.vp for n in rows]
        return dict(assets, padded_num_embeddings=padded, table_pad_multiple=self.vp)

    def check_reduction(self, rank: int, groups: Iterable[Iterable[int]]) -> None:
        """Require the local DP and CP axes to cover the world orthogonally."""
        axes = [set(group) for group in groups]
        if (len(axes) != 2 or sorted(map(len, axes)) != sorted((self.dp, self.cp))
                or axes[0] & axes[1] != {rank} or not axes[0].union(axes[1]).issubset(range(self.world))):
            raise ValueError(f"Invalid DP/CP groups for rank {rank}, expected sizes {self.dp} and {self.cp}")

    def owner_sizes(self, hidden: int, intermediate: int, element_bytes: int) -> tuple[int, int]:
        """Return local gate/up and down bytes, including fractional expert shards."""
        if min(hidden, intermediate, element_bytes) <= 0:
            raise ValueError("Expected positive projection dimensions and element size")
        elements = _divide(hidden * intermediate * self.experts, self.ep * self.edp_shards, "owner")
        return 2 * elements * element_bytes, elements * element_bytes

    def owner_blocks(self, selected: list, hidden: int, intermediate: int, budget: int) -> Iterator[list]:
        """Validate all actual local tensors before allocating any paired staging blocks."""
        if not selected or len(selected) % 2:
            raise ValueError("Expected complete gate/up and down pairs")
        seen = set()
        for pos in range(0, len(selected), 2):
            pair = selected[pos:pos + 2]
            key = pair[0][0].rsplit(".", 1)[0]
            if key in seen or [row[0] for row in pair] != [key + ".gate_up_proj", key + ".down_proj"]:
                raise ValueError(f"Invalid expert projection pair at {pos}")
            seen.add(key)
            sizes = self.owner_sizes(hidden, intermediate, pair[0][2].element_size())
            for (_, handle, tensor, _), expected in zip(pair, sizes):
                if handle.shard_world_size != self.edp_shards or tensor.nbytes != expected:
                    raise ValueError(f"Unexpected local owner for {key}, expected {expected} bytes")
            if sum(sizes) > budget:
                raise ValueError(f"One owner pair requires {sum(sizes)} bytes, budget is {budget}")
        start, used = 0, 0
        for pos in range(0, len(selected), 2):
            size = selected[pos][2].nbytes + selected[pos + 1][2].nbytes
            if used + size > budget:
                yield selected[start:pos]
                start, used = pos, 0
            used += size
        yield selected[start:]


def check_launcher(parent: int, argv: list[str], proof: dict, entry: Path, expected_digest: str) -> None:
    """Verify direct TaskD parent against the independently staged launcher and receipt."""
    if (parent <= 1 or parent != proof["pid"] or len(argv) < 2 or argv[0] != proof["python"]
            or argv[1:] != proof["argv"] or Path(argv[1]).resolve() != entry.resolve(strict=True)
            or proof["invoke_run"] != "taskd.python.adaptor.patch.torch_patch.patch_invoke_run"
            or sha256(entry.read_bytes()).hexdigest() != expected_digest):
        raise ValueError("TaskD parent does not match the staged launcher")
