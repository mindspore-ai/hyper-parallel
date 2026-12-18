# Copyright 2026 Huawei Technologies Co., Ltd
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

"""Unit tests for trainer-side dataloader iteration helpers."""

import inspect
import threading
import unittest

from hyper_parallel.trainer.runtime.data_iterator import BackgroundPrefetcher, HyperIter


class _BlockingIterator:
    """Return one item after the test releases a blocked ``next`` call."""

    def __init__(self) -> None:
        """Create synchronization events for the blocking call."""
        self.next_started = threading.Event()
        self.release_next = threading.Event()

    def __iter__(self) -> "_BlockingIterator":
        """Return this object as its own iterator."""
        return self

    def __next__(self) -> object:
        """Wait for the test to release the blocked item."""
        self.next_started.set()
        self.release_next.wait()
        return object()


class _BlockingDataLoader:
    """Expose a blocking iterator and record state snapshot requests."""

    def __init__(self) -> None:
        """Create the blocking iterator and its state counter."""
        self.iterator = _BlockingIterator()
        self.state_dict_calls = 0

    def __iter__(self) -> _BlockingIterator:
        """Return the dataloader's blocking iterator."""
        return self.iterator

    def state_dict(self) -> dict[str, int]:
        """Record and return the number of state snapshots."""
        self.state_dict_calls += 1
        return {"calls": self.state_dict_calls}


class _SingleItemStatefulDataLoader:
    """Produce one item with a checkpointable iteration position."""

    def __init__(self) -> None:
        """Initialize the checkpointable item index."""
        self.index = 0

    def __iter__(self) -> "_SingleItemStatefulDataLoader":
        """Return this object as its own iterator."""
        return self

    def __next__(self) -> int:
        """Return the single item before ending iteration."""
        if self.index > 0:
            raise StopIteration
        self.index += 1
        return self.index

    def state_dict(self) -> dict[str, int]:
        """Return the current iteration position."""
        return {"index": self.index}


class _TwoItemIterator:
    """Produce two items so the second queue write waits behind the first."""

    def __init__(self) -> None:
        """Initialize the item index and second-item event."""
        self.index = 0
        self.second_item_ready = threading.Event()

    def __iter__(self) -> "_TwoItemIterator":
        """Return this object as its own iterator."""
        return self

    def __next__(self) -> int:
        """Return two items and signal when the second is ready."""
        self.index += 1
        if self.index == 2:
            self.second_item_ready.set()
        if self.index <= 2:
            return self.index
        raise StopIteration


class TestBackgroundPrefetcher(unittest.TestCase):
    """Tests for cooperative prefetch worker shutdown and reference release."""

    def test_stop_uses_finite_default_timeout(self) -> None:
        """The public stop methods should retain a bounded default wait."""
        prefetcher_timeout = inspect.signature(BackgroundPrefetcher.stop).parameters["timeout"].default
        hyper_iter_timeout = inspect.signature(HyperIter.stop).parameters["timeout"].default

        self.assertEqual(prefetcher_timeout, 5.0)
        self.assertEqual(hyper_iter_timeout, 5.0)

    def test_stop_waits_for_next_then_discards_result_and_releases_references(self) -> None:
        """The default stop should wait for ``next`` without retaining its result."""
        dataloader = _BlockingDataLoader()
        prefetcher = BackgroundPrefetcher(dataloader)
        self.addCleanup(prefetcher.stop, 1.0)
        self.addCleanup(dataloader.iterator.release_next.set)
        self.assertTrue(dataloader.iterator.next_started.wait(timeout=1.0))

        stop_result = []
        stop_thread = threading.Thread(target=lambda: stop_result.append(prefetcher.stop()))
        stop_thread.start()
        self.assertTrue(prefetcher.stop_event.wait(timeout=1.0))
        self.assertTrue(stop_thread.is_alive())

        dataloader.iterator.release_next.set()
        stop_thread.join(timeout=1.0)

        self.assertFalse(stop_thread.is_alive())
        self.assertEqual(stop_result, [True])
        self.assertFalse(prefetcher.thread.is_alive())
        self.assertTrue(prefetcher.queue.empty())
        self.assertEqual(dataloader.state_dict_calls, 0)
        self.assertIsNone(prefetcher.iterator)
        self.assertIsNone(prefetcher.dataloader)
        self.assertIsNone(prefetcher.original_state_dict)
        self.assertIsNone(prefetcher.current_state)

    def test_stop_preserves_last_consumed_state_for_checkpoint(self) -> None:
        """Stopping should retain the consumed-batch state for a final checkpoint."""
        data_iterator = HyperIter(_SingleItemStatefulDataLoader(), use_background_prefetcher=True)
        self.addCleanup(data_iterator.stop, 1.0)

        self.assertEqual(next(data_iterator), 1)
        state_before_stop = data_iterator.state_dict()
        self.assertTrue(data_iterator.stop(timeout=1.0))

        self.assertEqual(state_before_stop, {"index": 1})
        self.assertEqual(data_iterator.state_dict(), state_before_stop)

    def test_timed_out_stop_cleans_up_after_worker_exits(self) -> None:
        """A worker should release its references after a timed-out stop returns."""
        dataloader = _BlockingDataLoader()
        prefetcher = BackgroundPrefetcher(dataloader)
        self.addCleanup(prefetcher.stop, 1.0)
        self.addCleanup(dataloader.iterator.release_next.set)
        self.assertTrue(dataloader.iterator.next_started.wait(timeout=1.0))

        with self.assertLogs("hyper_parallel.trainer.runtime.data_iterator", level="WARNING"):
            stopped = prefetcher.stop(timeout=0.01)

        self.assertFalse(stopped)
        self.assertTrue(prefetcher.thread.is_alive())
        self.assertIs(prefetcher.iterator, dataloader.iterator)
        self.assertIs(prefetcher.dataloader, dataloader)

        dataloader.iterator.release_next.set()
        prefetcher.thread.join(timeout=1.0)

        self.assertFalse(prefetcher.thread.is_alive())
        self.assertTrue(prefetcher.queue.empty())
        self.assertIsNone(prefetcher.iterator)
        self.assertIsNone(prefetcher.dataloader)
        self.assertIsNone(prefetcher.original_state_dict)
        self.assertTrue(prefetcher.stop(timeout=1.0))

    def test_stop_unblocks_worker_waiting_to_write_to_full_queue(self) -> None:
        """A stop request should cancel a producer waiting on a full queue."""
        iterator = _TwoItemIterator()
        prefetcher = BackgroundPrefetcher(iterator, maxsize=1)
        self.addCleanup(prefetcher.stop, 1.0)
        self.assertTrue(iterator.second_item_ready.wait(timeout=1.0))

        self.assertTrue(prefetcher.stop())

        self.assertFalse(prefetcher.thread.is_alive())
        self.assertTrue(prefetcher.queue.empty())

    def test_hyper_iter_stop_is_successful_without_background_prefetching(self) -> None:
        """Stopping direct iteration should be an immediate successful no-op."""
        iterator = HyperIter([1, 2], use_background_prefetcher=False)

        self.assertTrue(iterator.stop())


if __name__ == "__main__":
    unittest.main()


def test_step_gc_scope_restores_caller_state_on_failure():
    """A training error must not leave cyclic GC disabled in the embedding process."""
    import gc
    from types import SimpleNamespace
    from hyper_parallel.trainer.callbacks.garbage_collection_callback import step_gc_scope

    prior = gc.isenabled()
    trainer = SimpleNamespace(config=SimpleNamespace(training=SimpleNamespace(step_only_gc=True)))

    @step_gc_scope
    def run(_trainer):
        assert not gc.isenabled()
        raise RuntimeError("intentional")

    try:
        for enabled in (False, True):
            (gc.enable if enabled else gc.disable)()
            try:
                run(trainer)
            except RuntimeError as error:
                assert str(error) == "intentional"
            assert gc.isenabled() == enabled
    finally:
        (gc.enable if prior else gc.disable)()


def test_background_depth_is_bounded_and_positive():
    """Reject Queue's implicit unlimited size and preserve the default."""
    from hyper_parallel.trainer.config.data import DataLoaderConfig

    assert DataLoaderConfig(target=None).background_prefetch_depth == 1
    for bad in (True, 0, -1, 1.5):
        try:
            DataLoaderConfig(target=None, background_prefetch_depth=bad)
        except ValueError as error:
            assert "background_prefetch_depth" in str(error)
        else:
            raise AssertionError("accepted invalid prefetch depth")


def test_prefetch_depth_restores_consumed_position():
    """Queued items must not advance a checkpoint past the consumed minibatch."""
    class Loader:
        def __init__(self, index=0):
            self.index = index

        def __iter__(self):
            while self.index < 12:
                self.index += 1
                yield self.index

        def state_dict(self):
            return {"index": self.index}

    for depth in (1, 2, 4):
        stream = HyperIter(Loader(), use_background_prefetcher=True, maxsize=depth)
        try:
            assert [next(stream) for _ in range(3)] == [1, 2, 3]
            saved = stream.state_dict()
            assert saved == {"index": 3}
        finally:
            assert stream.stop()
        resumed = HyperIter(Loader(**saved), use_background_prefetcher=True, maxsize=depth)
        try:
            assert list(resumed) == list(range(4, 13))
        finally:
            assert resumed.stop()
