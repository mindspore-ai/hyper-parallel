# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Tests for checkpoint rank coordination through shared files."""

import pickle
import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

from hyper_parallel.core.distributed_checkpoint import shared_storage_comm as comm
from hyper_parallel.core.distributed_checkpoint.planner import SavePlan


class TestFileExchange(unittest.TestCase):
    """Tests for the files ranks exchange when async save communicates through storage."""

    @staticmethod
    def _plan(fqn: str) -> SavePlan:
        """Build a payload that survives a pickle round trip and compares by value."""
        return SavePlan(items=[], planner_data=fqn)

    def test_construct_file_batches_covers_every_file_once(self):
        """
        Feature: construct_file_batches splitting.
        Description: Ten files across at most four reader threads.
        Expectation: Four batches, together holding every file id exactly once.
        """
        batches, max_workers = comm.construct_file_batches(tuple(range(10)), 4)
        self.assertEqual(max_workers, 4)
        self.assertEqual(len(batches), 4)
        self.assertEqual(sorted(f for batch in batches for f in batch), list(range(10)))

    def test_construct_file_batches_clamps_workers_to_file_count(self):
        """
        Feature: construct_file_batches worker clamping.
        Description: Two files, but room for thirty-two threads.
        Expectation: Two single-file batches and a clamped worker count.
        """
        batches, max_workers = comm.construct_file_batches((0, 1), 32)
        self.assertEqual(max_workers, 2)
        self.assertEqual(batches, [(0,), (1,)])

    def test_construct_file_batches_without_files_raises(self):
        """
        Feature: construct_file_batches input validation.
        Description: An empty file list would clamp the worker count to zero.
        Expectation: ValueError instead of a division by zero later on.
        """
        with self.assertRaises(ValueError):
            comm.construct_file_batches((), 8)

    def test_write_then_load_file_round_trip(self):
        """
        Feature: write_file / load_file round trip.
        Description: Write one rank's local plan, then read it back.
        Expectation: The loaded payload equals the written one.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            comm.write_file(tmpdir, comm.FileType.LOCAL_PLAN, 3, self._plan("rank3"))
            self.assertEqual(comm.load_file(tmpdir, comm.FileType.LOCAL_PLAN, 3), self._plan("rank3"))

    def test_write_file_publishes_a_closed_complete_temporary_file(self):
        """Readers see no final name until the complete pickle is atomically published."""
        with tempfile.TemporaryDirectory() as tmpdir:
            value = self._plan("rank0")
            final = Path(comm.assemble_file_path(tmpdir, comm.FileType.LOCAL_PLAN, 0))
            replace_file = comm.os.replace

            def publish(source, destination):
                self.assertEqual(Path(source).parent, final.parent)
                self.assertEqual(Path(destination), final)
                self.assertFalse(final.exists())
                self.assertIsNone(comm.load_file(tmpdir, comm.FileType.LOCAL_PLAN, 0))
                with open(source, "rb") as temporary:
                    self.assertEqual(pickle.load(temporary), value)
                    self.assertEqual(temporary.read(), b"")
                replace_file(source, destination)

            with patch.object(comm.os, "replace", side_effect=publish) as publish_file:
                comm.write_file(tmpdir, comm.FileType.LOCAL_PLAN, 0, value)
            publish_file.assert_called_once()
            self.assertEqual(comm.load_file(tmpdir, comm.FileType.LOCAL_PLAN, 0), value)
            self.assertFalse(list(Path(tmpdir).glob("*.tmp")))

    def test_load_file_ignores_unpublished_temporary_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "LOCAL_PLAN_1.pkl.tmp").write_bytes(b"partial")
            self.assertIsNone(comm.load_file(tmpdir, comm.FileType.LOCAL_PLAN, 1))

    def test_failed_write_preserves_the_previous_published_file(self):
        """Preserve the published file when serializing its replacement fails."""
        with tempfile.TemporaryDirectory() as tmpdir:
            value = self._plan("previous")
            comm.write_file(tmpdir, comm.FileType.LOCAL_PLAN, 0, value)

            def fail_dump(content, stream, **kwargs):
                del content, kwargs
                stream.write(b"partial")
                raise ValueError("serialization failed")

            with patch.object(comm.pickle, "dump", side_effect=fail_dump):
                with self.assertRaisesRegex(ValueError, "serialization failed"):
                    comm.write_file(tmpdir, comm.FileType.LOCAL_PLAN, 0, self._plan("new"))
            self.assertEqual(comm.load_file(tmpdir, comm.FileType.LOCAL_PLAN, 0), value)
            self.assertFalse(list(Path(tmpdir).glob("*.tmp")))

    def test_load_file_consumes_storage_data_but_keeps_local_plans(self):
        """
        Feature: load_file cleanup.
        Description: Read back one file of each type.
        Expectation: The storage data file is deleted once read; the local plan file stays,
            because every rank reads it while only the coordinator reads storage data.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            comm.write_file(tmpdir, comm.FileType.STORAGE_DATA, 0, self._plan("storage"))
            comm.write_file(tmpdir, comm.FileType.LOCAL_PLAN, 0, self._plan("plan"))
            comm.write_file(tmpdir, comm.FileType.CONSISTENCY, 0, self._plan("report"))
            comm.write_file(tmpdir, comm.FileType.CONSISTENCY_RESULT, 0, self._plan("decision"))
            comm.load_file(tmpdir, comm.FileType.STORAGE_DATA, 0)
            comm.load_file(tmpdir, comm.FileType.LOCAL_PLAN, 0)
            comm.load_file(tmpdir, comm.FileType.CONSISTENCY, 0)
            comm.load_file(tmpdir, comm.FileType.CONSISTENCY_RESULT, 0)
            self.assertFalse((Path(tmpdir) / f"{comm.FileType.STORAGE_DATA.name}_0.pkl").exists())
            self.assertTrue((Path(tmpdir) / f"{comm.FileType.LOCAL_PLAN.name}_0.pkl").exists())
            self.assertFalse((Path(tmpdir) / "CONSISTENCY_0.pkl").exists())
            self.assertTrue((Path(tmpdir) / "CONSISTENCY_RESULT_0.pkl").exists())

    def test_a_file_someone_else_deleted_still_counts_as_read(self):
        """
        Feature: load_file cleanup racing another deleter.
        Description: The file is gone by the time the delete runs, which is the state the
            delete wanted. It is not the same as the file never having been written, and
            the two used to be told apart by nothing, the delete having sat inside the
            block whose FileNotFoundError means "not written yet".
        Expectation: What was read comes back. Reporting this as not ready would send the
            caller round for a file it already holds, until its own timeout.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            comm.write_file(tmpdir, comm.FileType.STORAGE_DATA, 0, self._plan("storage"))
            with patch.object(comm.os, "remove", side_effect=FileNotFoundError(2, "gone")):
                loaded = comm.load_file(tmpdir, comm.FileType.STORAGE_DATA, 0)

            self.assertEqual(loaded, self._plan("storage"))

    def test_load_file_returns_none_for_a_file_that_does_not_exist(self):
        """
        Feature: load_file on a rank that has not written yet.
        Description: Read a file id nobody wrote.
        Expectation: None, so the reader keeps polling instead of raising.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertIsNone(comm.load_file(tmpdir, comm.FileType.LOCAL_PLAN, 7))

    def test_the_file_wait_retries_the_next_round_without_sleeping(self):
        """
        Feature: batch_read_worker waiting for the ranks still writing.
        Description: A file that is not readable on the first round and readable on the second.
        Expectation: The worker picks it up on the next round and never sleeps in between -
            the round-robin exists to read every file the moment it lands.
        """
        reads = []
        sleeps = []

        # pylint: disable=W0613
        def fake_load_file(checkpoint_id: str, file_type: Any, file_id: int) -> Optional[str]:
            """Report the file as not ready the first time it is asked for."""
            reads.append(file_id)
            return None if len(reads) == 1 else "plan"

        with patch.object(comm, "load_file", fake_load_file), \
                patch.object(comm.time, "sleep", sleeps.append):
            results = comm.batch_read_worker((0,), "ckpt", comm.FileType.LOCAL_PLAN)

        self.assertEqual(results, ["plan"])
        self.assertEqual(reads, [0, 0])
        self.assertEqual(sleeps, [])
