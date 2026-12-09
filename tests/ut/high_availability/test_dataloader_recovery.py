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
"""DataLoader recovery policies without distributed initialization or accelerators."""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from hyper_parallel.high_availability.dataloader_recovery import DataLoaderRecovery
from hyper_parallel.high_availability.recovery_state import TrainState


class StatefulValue:
    """Minimal consumed-data cursor or scheduler provider."""

    def __init__(self, value: int = 0) -> None:
        """Set an initial consumed position."""
        self.value = value

    def state_dict(self) -> dict[str, int]:
        """Export an independent cursor."""
        return {"value": self.value}

    def load_state_dict(self, state: dict[str, int]) -> None:
        """Restore a cursor."""
        self.value = state["value"]


class TestDataLoaderRecovery(unittest.TestCase):
    """Source reconstruction must preserve legitimate random stream progression."""

    def test_each_successful_rollback_rearms_reconstruction_compensation(self) -> None:
        """Feature: A long-running worker may recover more than once.

        Description: Reuse one policy across two rollbacks and a rejected restore.
        Expectation: Each successful rollback protects once; a rejected restore does not rearm protection.
        """
        generator = torch.Generator().manual_seed(42)
        state = TrainState(StatefulValue(8), {}, generators={"source": generator})
        recovery = DataLoaderRecovery(state)
        saved = state.capture()
        expected = generator.get_state()
        for generation in (1, 2):
            state.restore(saved["rank_state"], saved["replica_state"])
            self.assertEqual(state.restore_generation, generation)
            state.restore_pending_rng()
            with recovery.source_iterator_reentry():
                torch.rand(3, generator=generator)
            torch.testing.assert_close(generator.get_state(), expected, rtol=0, atol=0)
            with self.assertRaisesRegex(RuntimeError, "provider schema mismatch"):
                state.restore(saved["rank_state"], {"unexpected": {}})
            self.assertEqual(state.restore_generation, generation)
            with recovery.source_iterator_reentry():
                torch.rand(3, generator=generator)
            self.assertFalse(torch.equal(generator.get_state(), expected))

    def test_binding_after_rollback_protects_the_loaded_source(self) -> None:
        """Feature: Recovery policy can bind after a snapshot has already been loaded.

        Description: Create the policy after rollback and RNG finalization.
        Expectation: Its first reconstruction still removes only the extra random draws.
        """
        generator = torch.Generator().manual_seed(42)
        state = TrainState(StatefulValue(8), {}, generators={"source": generator})
        saved = state.capture()
        state.restore(saved["rank_state"], saved["replica_state"])
        state.restore_pending_rng()
        recovery = DataLoaderRecovery(state)
        expected = generator.get_state()
        with recovery.source_iterator_reentry():
            torch.rand(3, generator=generator)
        torch.testing.assert_close(generator.get_state(), expected, rtol=0, atol=0)

    def test_ordinary_source_initialization_retains_native_random_consumption(self):
        """Feature: Reentry protection does not affect ordinary source iteration.

        Description: Construct sources without a rollback pending.
        Expectation: Native generator draws remain consumed, without recovery RNG snapshots.
        """
        generator = torch.Generator().manual_seed(42)
        reference = torch.Generator().manual_seed(42)
        state = TrainState(StatefulValue(8), {}, generators={"source": generator})
        recovery = DataLoaderRecovery(state)
        with patch.object(state, "capture_rng") as capture:
            for _ in range(2):
                with recovery.source_iterator_reentry():
                    torch.rand(3, generator=generator)
                torch.rand(3, generator=reference)
            capture.assert_not_called()
        torch.testing.assert_close(generator.get_state(), reference.get_state(), rtol=0, atol=0)

    def test_source_reentry_restores_streams_before_random_sample_processing(self):
        """Feature: Source reconstruction cannot shift the resumed sample's random streams.

        Description: Draw from every stream during source initialization and then process a sample.
        Expectation: All post-initialization draws match the committed state.
        """
        generator = torch.Generator().manual_seed(42)
        device_generator = torch.Generator().manual_seed(43)
        device = SimpleNamespace(get_rng_state=device_generator.get_state, set_rng_state=device_generator.set_state)
        state = TrainState(StatefulValue(8), {}, device, {"source": generator})
        recovery = DataLoaderRecovery(state)

        def _draw():
            return (random.random(), float(np.random.rand()), torch.rand(3).tolist(),
                    torch.rand(3, generator=generator).tolist(), torch.rand(3, generator=device_generator).tolist())

        saved = state.capture()
        expected = _draw()
        state.restore(saved["rank_state"], saved["replica_state"])
        state.restore_pending_rng()
        with recovery.source_iterator_reentry():
            _draw()
        self.assertEqual(_draw(), expected)

    def test_source_reentry_retains_buffered_batch_rng_progress(self):
        """Feature: Cached samples may advance RNG before a lazy source is reconstructed.

        Description: Consume random values after epoch restore but before source initialization.
        Expectation: Reentry preserves that advancement rather than rewinding to the old commit.
        """
        state = TrainState(StatefulValue(8), {})
        recovery = DataLoaderRecovery(state)
        saved = state.capture()
        state.restore(saved["rank_state"], saved["replica_state"])
        state.restore_pending_rng()
        torch.rand(4)
        current = torch.get_rng_state()
        expected = torch.rand(3)
        torch.set_rng_state(current)
        with recovery.source_iterator_reentry():
            torch.rand(11)
        torch.testing.assert_close(torch.rand(3), expected, rtol=0, atol=0)

    def test_failed_source_reentry_retries_without_suppressing_later_repeats(self):
        """Feature: Reentry protection applies until initialization succeeds, then only once.

        Description: Fail one source construction, retry it, then perform a normal repeat.
        Expectation: Failed/retried construction preserves RNG; a later native repeat advances it.
        """
        generator = torch.Generator().manual_seed(42)
        state = TrainState(StatefulValue(8), {}, generators={"source": generator})
        recovery = DataLoaderRecovery(state)
        saved = state.capture()
        state.restore(saved["rank_state"], saved["replica_state"])
        state.restore_pending_rng()
        expected = generator.get_state()
        with self.assertRaisesRegex(RuntimeError, "source failed"):
            with recovery.source_iterator_reentry():
                torch.rand(3, generator=generator)
                raise RuntimeError("source failed")
        torch.testing.assert_close(generator.get_state(), expected, rtol=0, atol=0)
        with recovery.source_iterator_reentry():
            torch.rand(3, generator=generator)
        torch.testing.assert_close(generator.get_state(), expected, rtol=0, atol=0)
        with recovery.source_iterator_reentry():
            torch.rand(3, generator=generator)
        self.assertFalse(torch.equal(generator.get_state(), expected))
