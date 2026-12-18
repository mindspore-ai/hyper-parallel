# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for host-compiled physical slots, controls and splits."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

from hyper_parallel.distributed.expert_parallel.moonep.routing import host_ep8
from hyper_parallel.distributed.expert_parallel.moonep.routing.placement import plan_host_placement


@unittest.skipUnless(shutil.which("g++"), "requires a C++17 compiler")
class TestHostEp8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        directory = Path(tmp.name) / "distributed/expert_parallel/moonep/routing"
        directory.mkdir(parents=True)
        source = Path(host_ep8.__file__).parent / "csrc/host_ep8.cpp"
        subprocess.run(["g++", "-std=c++17", "-shared", "-fPIC", str(source),
                        "-o", str(directory / "libhp_moonep_host.so")], check=True)
        env = patch.dict(os.environ, HYPER_PARALLEL_NATIVE_OUTPUT_ROOT=tmp.name)
        env.start()
        cls.addClassCleanup(env.stop)
        host_ep8._compiler.cache_clear()
        cls.addClassCleanup(host_ep8._compiler.cache_clear)

    def test_capacity_and_geometry_guards(self):
        counts = torch.zeros(8, 16, dtype=torch.int64)
        for value in (counts.int(), counts[:4], counts.T.contiguous().T, counts - 1, counts + (1 << 20)):
            self.assertIsNone(host_ep8.compile_host_ep8(value, 0, 2))
        self.assertIsNone(host_ep8.compile_host_ep8(counts, 0, 1))

    def test_control_and_slot_tables(self):
        generator = torch.Generator().manual_seed(42)
        for bound in (1, 2, 3, 32, 4096):
            for _ in range(8):
                counts = torch.randint(bound, (8, 24), generator=generator)[:, :16]
                self._check_table(counts)

    def _check_table(self, counts):
        expected = plan_host_placement(counts, 2)
        allocation = expected.allocation
        ranks = torch.arange(8)
        home = torch.arange(16)[:, None] // 2 == ranks
        guests = (~home) & (allocation > 0)
        physical = 4 * ranks + torch.where(home, torch.arange(16)[:, None] % 2, 1 + guests.cumsum(0))
        src, dst = counts.cumsum(0), allocation.cumsum(1)
        overlap = (torch.minimum(src[:, :, None], dst) -
                   torch.maximum((src - counts)[:, :, None], dst - allocation)).clamp_min(0)
        table = torch.zeros(8, 32, dtype=torch.int32)
        table[:, physical[home | guests]] = overlap[:, home | guests].int()
        for rank in range(8):
            control, observed, sizes, migration = host_ep8.compile_host_ep8(counts, rank, 2)
            self.assertEqual(migration, expected.any_migration)
            torch.testing.assert_close(torch.from_numpy(observed), table)
            local = counts[rank]
            offsets = src[rank] - local.cumsum(0)
            controls = torch.column_stack((offsets, dst, physical))
            torch.testing.assert_close(torch.from_numpy(control[:272]).reshape(16, 17), controls)
            send = guests[rank * 2:rank * 2 + 2]
            self.assertEqual(control[272:].tolist(), send.T.nonzero()[:, 1].tolist())
            self.assertEqual(sizes, [overlap[rank].sum(0).tolist(), overlap[:, :, rank].sum(1).tolist(),
                                     send.sum(0).tolist(), guests[:, rank].view(8, 2).sum(1).tolist()])

    def test_traffic_and_selective_preserve_token_and_replica_contracts(self):
        from hyper_parallel.distributed.expert_parallel.moonep import megamoe_execution as managed

        counts = torch.tensor([[7, 5, 7, 3, 1, 2, 2, 4, 4, 1, 2, 1, 1, 2, 3, 2]] * 8)
        target = int(counts[0].sum())
        baseline = sum(sum(host_ep8.compile_host_ep8(counts, r, 2)[2][2]) for r in range(8))
        self.assertGreater(baseline, 0)
        for cap in (0, target + 8, 2 * target + 8):
            packets = [host_ep8.compile_host_ep8(counts, r, 2, receive_limit=cap) for r in range(8)]
            splits = torch.tensor([x[2] for x in packets])
            torch.testing.assert_close(splits[:, 0], splits[:, 1].T)
            torch.testing.assert_close(splits[:, 2], splits[:, 3].T)
            self.assertLessEqual(splits[:, 2].sum().item(), baseline)
            self.assertLessEqual(splits[:, 1].sum(1).max().item(), cap or target)
            if cap > 2 * target:
                self.assertEqual(splits[:, 2].sum().item(), 0)
            for rank, (control, table, _, migrated) in enumerate(packets):
                self.assertEqual(migrated, bool(splits[:, 2].sum()))
                ids = torch.repeat_interleave(torch.arange(16), counts[rank]).flip(0)
                order = ids.argsort(stable=True)
                compact = managed._compact_ep8_ids(ids, order, control, counts[rank])
                reference = managed._render_ids(ids, order, torch.from_numpy(control), 8, 16)
                torch.testing.assert_close(compact, reference)
                torch.testing.assert_close(torch.bincount(compact[0], minlength=32),
                                           torch.from_numpy(table[rank]).long())
