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
"""Run topology and owner-bound checks without allocating the model or a device."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from layout import Layout, check_launcher


def config(world: int, ep: int, cp: int, experts: int, copies: int) -> dict:
    """Build a representative PP1/TP1 recipe."""
    return dict(accelerator=dict(tp_size=1, pp_size=1, cp_size=cp, ep_size=ep, vp_size=world // copies),
                high_availability=dict(worker_recovery=dict(enable=copies > 1)),
                model=dict(num_routed_experts=experts), fsdp_config=dict(edp_shard_size=world // copies // ep))


def owners(modules: int, shards: int, sizes: tuple[int, int]) -> list:
    """Represent the parameter metadata only."""
    handle = SimpleNamespace(shard_world_size=shards)
    return [(f"experts.{i}.{name}", handle, SimpleNamespace(nbytes=size, element_size=lambda: 4), None)
            for i in range(modules) for name, size in zip(("gate_up_proj", "down_proj"), sizes)]


class LayoutChecks(unittest.TestCase):
    """Check invariants across recipes and reject mismatched inputs."""

    def test_mirrors(self):
        for world in (512, 1024):
            for replicas in (1, 2):
                recipe = config(world, 128, 8, world // 2, replicas)
                plan = Layout.resolve(recipe, world, replicas)
                plan.check_reduction(0, [range(8), range(0, world, 8)])
                self.assertEqual(plan.edp_shards, world // (128 * replicas))
                sizes = plan.owner_sizes(8192, 3072, 4)
                self.assertEqual(sum(sizes) * 78, 11777605632 * replicas)
                for count in (1, 3, 42, 77, 78):
                    tensors = owners(count, plan.edp_shards, sizes)
                    blocks = list(plan.owner_blocks(tensors, 8192, 3072, 1 << 30))
                    self.assertEqual(sum(blocks, []), tensors)
                    self.assertEqual(len(blocks[0]), 2 * min(count, 7 if replicas == 1 else 3))
                    self.assertTrue(all(sum(t.nbytes for _, _, t, _ in block) <= 1 << 30 for block in blocks))

    def test_custom_recipe(self):
        plan = Layout.resolve(config(48, 4, 3, 12, 2), 48, 2)
        plan.check_reduction(1, [range(1, 48, 3), range(3)])
        assets = {"num_embeddings": [17, 24, 31], "table_pad_multiple": 8}
        result = plan.aligned_assets(assets)
        self.assertEqual(result["padded_num_embeddings"], [24, 24, 48])
        self.assertEqual(result["num_embeddings"], assets["num_embeddings"])
        self.assertEqual(assets["table_pad_multiple"], 8)
        self.assertEqual(plan.owner_sizes(16, 10, 4), (640, 320))
        with self.assertRaises(ValueError):
            plan.check_reduction(1, [range(16), range(3)])
        with self.assertRaises(ValueError):
            plan.check_reduction(1, [range(1, 45, 3), range(3)])

    def test_bad_layout(self):
        bad = config(48, 4, 3, 12, 2)
        bad["fsdp_config"]["edp_shard_size"] *= 2
        with self.assertRaises(ValueError):
            Layout.resolve(bad, 48, 2)
        valid = config(48, 4, 3, 12, 2)
        with self.assertRaises(ValueError):
            Layout.resolve(valid, 47, 2)
        plan = Layout.resolve(valid, 48, 2)
        for tensors in (owners(1, 5, (640, 320)), owners(2, 6, (641, 320)), owners(1, 6, (640, 320))[:1]):
            with self.assertRaises(ValueError):
                list(plan.owner_blocks(tensors, 16, 10, 1024))
        with self.assertRaises(ValueError):
            list(plan.owner_blocks(owners(1, 6, (640, 320)), 16, 10, 959))

    def test_launcher(self):
        with TemporaryDirectory() as tmp:
            entry = Path(tmp, "custom.py")
            entry.write_bytes(b"entry")
            digest = hashlib.sha256(entry.read_bytes()).hexdigest()
            proof = dict(pid=42, python="/opt/python", argv=[str(entry), "--test"],
                         invoke_run="taskd.python.adaptor.patch.torch_patch.patch_invoke_run")
            argv = [proof["python"], *proof["argv"]]
            check_launcher(42, argv, proof, entry, digest)
            for pid, args in [(41, argv), (42, argv[:-1])]:
                with self.assertRaises(ValueError):
                    check_launcher(pid, args, proof, entry, digest)
            entry.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                check_launcher(42, argv, proof, entry, digest)


if __name__ == "__main__":
    unittest.main()
