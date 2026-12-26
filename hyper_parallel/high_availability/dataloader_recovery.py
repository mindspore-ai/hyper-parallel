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
"""Adapt stateful DataLoader iterator construction to process recovery."""

from contextlib import contextmanager, nullcontext
from typing import Any, Iterator

from torchdata.stateful_dataloader import StatefulDataLoader

from hyper_parallel.high_availability.recovery_state import TrainState


class DataLoaderRecovery:
    """Manage source reconstruction compensation independently of training snapshots."""

    def __init__(self, state: TrainState) -> None:
        """Bind RNG services and track the current successful rollback.

        Args:
            state: Training snapshot and RNG owner.
        """
        self.state = state
        self._restore_generation = state.restore_generation
        self._source_reentry_pending = state.restore_generation > 0

    @contextmanager
    def source_iterator_creation(self, restoring: bool) -> Iterator[None]:
        """Preserve normal factory draws across epoch RNG finalization.

        Args:
            restoring: Whether this factory call consumes loaded iterator state.

        Yields:
            Control to the native iterator factory.
        """
        pending = self.state.restore_pending_rng()
        try:
            context = self.source_iterator_reentry() if restoring else nullcontext()
            with context:
                yield
        finally:
            if pending:
                # Epoch finalization must keep new-pass draws, while still
                # discarding replacement lifecycle callbacks after construction.
                self.state.stage_rng(self.state.capture_rng())

    @contextmanager
    def source_iterator_reentry(self) -> Iterator[bool]:
        """Exclude one recovery-only source iterator reconstruction from random streams.

        Epoch initialization restores committed RNG before buffered batches can be consumed.
        A lazy source may be initialized later, after those batches legitimately advance RNG.
        Preserve that current state around construction, before the source yields any samples.
        Ordinary source repeats retain their native random consumption.

        Yields:
            Whether a saved source iterator still needs to be materialized.
        """
        if self._restore_generation != self.state.restore_generation:
            self._restore_generation = self.state.restore_generation
            self._source_reentry_pending = True
        if not self._source_reentry_pending:
            yield False
            return
        rng_state = self.state.capture_rng()
        try:
            yield True
        finally:
            self.state.restore_rng(rng_state)
        self._source_reentry_pending = False


class _RecoveryIteratorFactory:
    """Isolate the torchdata private factory protocol at the recovery boundary."""

    def __init__(self, source: Any, recovery: DataLoaderRecovery) -> None:
        """Bind one loader without stacking adapters on repeated setup."""
        self.source = source
        self.recovery = recovery
        # Torchdata has no public factory hook. Keep this dependency local,
        # preserving native __iter__ decisions and never exporting checkpoint state.
        factory = getattr(source, "_get_iterator", None)
        if not callable(factory) or not hasattr(source, "next_iter_state"):
            raise RuntimeError("Unsupported torchdata iterator recovery protocol")
        self.original = factory.original if isinstance(factory, _RecoveryIteratorFactory) else factory

    def __call__(self) -> Iterator[Any]:
        """Protect loaded-state construction; retain normal new-pass draws."""
        with self.recovery.source_iterator_creation(self.source.next_iter_state is not None):
            return self.original()


class _RecoverySourceLoader:
    """Delegate a torchdata loader while isolating saved-iterator reconstruction."""

    def __init__(self, source: Any, state: TrainState) -> None:
        """Bind the native source and the owning recovery state."""
        self.source = source
        self.state = state
        # The instance-local adapter also applies when native loader methods
        # internally create a second iterator after detecting saved EOF.
        factory = _RecoveryIteratorFactory(source, DataLoaderRecovery(state))
        source._get_iterator = factory  # pylint: disable=protected-access

    def __getattr__(self, name: str) -> Any:
        """Preserve source checkpoint, epoch and generator APIs."""
        return getattr(self.source, name)

    def __len__(self) -> int:
        """Return the native source length."""
        return len(self.source)

    def __iter__(self) -> Iterator[Any]:
        """Keep native iteration and new-pass decisions unchanged."""
        return iter(self.source)


def unwrap_recovery_loader(loader: Any) -> Any:
    """Return the native loader when a recovery proxy is already installed.

    Args:
        loader: Native or recovery-adapted loader.

    Returns:
        Loader without the outer recovery proxy.
    """
    return loader.source if isinstance(loader, _RecoverySourceLoader) else loader


def get_recovery_source(loader: Any) -> Any:
    """Find the native source whose iterator and generator require protection.

    Args:
        loader: Top-level training loader, possibly containing a nested source.

    Returns:
        Unwrapped source loader, or the top-level loader when no source is nested.
    """
    loader = unwrap_recovery_loader(loader)
    return unwrap_recovery_loader(getattr(loader, "source_dataloader", loader))


def install_dataloader_recovery(loader: Any, state: TrainState) -> Any:
    """Bind iterator recovery without stacking adapters on repeated installation.

    Args:
        loader: Top-level training loader.
        state: Training state owning RNG recovery.

    Returns:
        Top-level loader with recovery installed for a supported stateful source.
    """
    loader = unwrap_recovery_loader(loader)
    source = get_recovery_source(loader)
    if isinstance(source, StatefulDataLoader):
        adapted = _RecoverySourceLoader(source, state)
        if source is loader:
            return adapted
        loader.source_dataloader = adapted
    return loader
