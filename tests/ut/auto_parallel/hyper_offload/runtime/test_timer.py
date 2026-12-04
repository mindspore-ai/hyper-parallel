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
"""Unit tests for DeviceTimer."""

from __future__ import annotations

import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
from unittest.mock import patch, MagicMock

from hyper_parallel.auto_parallel.hyper_offload.runtime.timer import DeviceTimer


class TestDeviceTimer(unittest.TestCase):
    """DeviceTimer behaviour."""

    def test_start_no_accelerator_raises(self) -> None:
        """start() raises RuntimeError when no accelerator is available."""
        with patch("torch.accelerator.is_available", return_value=False):
            timer = DeviceTimer()
            with self.assertRaises(RuntimeError):
                timer.start()

    def test_stop_without_start_raises(self) -> None:
        """stop() raises RuntimeError when start() was never called."""
        timer = DeviceTimer()
        with self.assertRaises(RuntimeError):
            timer.stop()

    def test_stop_after_start_no_accelerator_raises(self) -> None:
        """stop() raises RuntimeError when accelerator disappears between
        start() and stop()."""
        timer = DeviceTimer()
        timer._events().append(MagicMock())

        # Accelerator now unavailable
        with patch("torch.accelerator.is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                timer.stop()


    def test_stop_waits_for_its_own_events(self) -> None:
        """Both endpoints must complete before the backend reads elapsed time."""
        start, end = MagicMock(), MagicMock()
        completed = set()
        start.synchronize.side_effect = lambda: completed.add("start")
        end.synchronize.side_effect = lambda: completed.add("end")

        def elapsed(other):
            self.assertIs(other, end)
            self.assertEqual(completed, {"start", "end"})
            return 1.25

        start.elapsed_time.side_effect = elapsed
        with patch("torch.accelerator.is_available", return_value=True), \
                patch("torch.accelerator.current_stream"), patch("torch.Event", side_effect=[start, end]):
            timer = DeviceTimer()
            timer.start()
            self.assertEqual(timer.stop(), 1.25)
            with self.assertRaisesRegex(RuntimeError, r"start\(\) was not called"):
                timer.stop()

    def test_nested_measurements_keep_matching_start_events(self) -> None:
        """Nested starts must not overwrite the enclosing measurement."""
        outer, inner, inner_end, outer_end = [MagicMock() for _ in range(4)]
        inner.elapsed_time.return_value = 2.0
        outer.elapsed_time.return_value = 4.0
        with patch("torch.accelerator.is_available", return_value=True), \
                patch("torch.accelerator.current_stream"), \
                patch("torch.Event", side_effect=[outer, inner, inner_end, outer_end]):
            timer = DeviceTimer()
            timer.start()
            timer.start()
            self.assertEqual(timer.stop(), 2.0)
            self.assertEqual(timer.stop(), 4.0)
        inner.elapsed_time.assert_called_once_with(inner_end)
        outer.elapsed_time.assert_called_once_with(outer_end)

    def test_synchronize_can_reenter_timer(self) -> None:
        """A nested measurement during synchronize must not clear outer state."""
        outer, outer_end, inner, inner_end = [MagicMock() for _ in range(4)]
        outer.elapsed_time.return_value = 4.0
        inner.elapsed_time.return_value = 2.0
        timer = DeviceTimer()

        def nested_measurement():
            timer.start()
            self.assertEqual(timer.stop(), 2.0)

        outer_end.synchronize.side_effect = nested_measurement
        with patch("torch.accelerator.is_available", return_value=True), \
                patch("torch.accelerator.current_stream"), \
                patch("torch.Event", side_effect=[outer, outer_end, inner, inner_end]):
            timer.start()
            self.assertEqual(timer.stop(), 4.0)
        outer.elapsed_time.assert_called_once_with(outer_end)
        inner.elapsed_time.assert_called_once_with(inner_end)

    def test_threads_keep_separate_measurements(self) -> None:
        """Interleaved worker starts/stops must use the same worker's events."""
        timer = DeviceTimer()
        first_started, second_started, first_stopped = Event(), Event(), Event()

        def make_event(**kwargs):
            del kwargs
            event = MagicMock()
            owner = get_ident()

            def elapsed(other):
                del other
                self.assertEqual(owner, get_ident())
                return 1.0

            event.elapsed_time.side_effect = elapsed
            return event

        def first_worker():
            timer.start()
            first_started.set()
            if not second_started.wait(5):
                raise RuntimeError("second worker did not start")
            try:
                return timer.stop()
            finally:
                first_stopped.set()

        def second_worker():
            if not first_started.wait(5):
                raise RuntimeError("first worker did not start")
            timer.start()
            second_started.set()
            if not first_stopped.wait(5):
                raise RuntimeError("first worker did not stop")
            return timer.stop()

        with patch("torch.accelerator.is_available", return_value=True), \
                patch("torch.accelerator.current_stream"), patch("torch.Event", side_effect=make_event):
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(first_worker)
                second = pool.submit(second_worker)
                self.assertEqual(first.result(timeout=10), 1.0)
                self.assertEqual(second.result(timeout=10), 1.0)
