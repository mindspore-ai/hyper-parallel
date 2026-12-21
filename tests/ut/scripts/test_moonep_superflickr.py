# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check prefetch order, delivered cursors, error propagation and child teardown."""
import multiprocessing
import os
import unittest
from unittest.mock import patch

import torch

from scripts.moonep_superflickr import IsolatedSuperFlickrLoader, OmniPackingLoader


def _batches(loader):
    for n in range(loader.cursor, 3):
        loader.cursor = n + 1
        if n == loader.fail_at:
            raise ValueError("bad sample")
        yield {"input_ids": torch.tensor([os.getpid(), n])}


def _restore(loader, state):
    loader.cursor = state["cursor"]


def _state(loader):
    return {"cursor": loader.cursor}


@unittest.skipUnless("fork" in multiprocessing.get_all_start_methods(), "Linux CPU data workers")
class TestPackedWorker(unittest.TestCase):
    def setUp(self):
        self.loader = IsolatedSuperFlickrLoader.__new__(IsolatedSuperFlickrLoader)
        self.loader.cursor = 0
        self.loader.fail_at = None
        self.loader._delivered = None
        self.loader._stream = None
        self.loader.repeat = True
        self.loader._elastic_streams = None
        self.pids = {p.pid for p in multiprocessing.active_children()}
        self.enterContext(patch.object(OmniPackingLoader, "__iter__", _batches))
        self.enterContext(patch.object(OmniPackingLoader, "state_dict", _state))
        self.enterContext(patch.object(OmniPackingLoader, "load_state_dict", _restore))

    def tearDown(self):
        self.assertFalse({p.pid for p in multiprocessing.active_children()} - self.pids)

    def test_delivered_cursor(self):
        self.assertEqual(self.loader.state_dict(), {"cursor": 0})
        items = []
        for n, batch in enumerate(self.loader):
            self.assertNotEqual(batch["input_ids"][0].item(), os.getpid())
            self.assertEqual(self.loader.state_dict(), {"cursor": n + 1})
            items.append(batch)
        self.assertEqual([b["input_ids"][1].item() for b in items], [0, 1, 2])

    def test_close_early(self):
        iterator = iter(self.loader)
        next(iterator)
        self.assertIs(iter(self.loader), iterator)
        iterator.close()
        self.assertIsNone(self.loader._stream)

    def test_restore_and_reenter(self):
        iterator = iter(self.loader)
        next(iterator)
        saved = self.loader.state_dict()
        iterator.close()
        self.assertEqual([batch["input_ids"][1].item() for batch in self.loader], [1, 2])
        self.loader.load_state_dict(saved)
        self.assertEqual([batch["input_ids"][1].item() for batch in self.loader], [1, 2])

    def test_failure(self):
        self.loader.fail_at = 1
        with self.assertRaisesRegex(RuntimeError, "bad sample"):
            list(self.loader)
