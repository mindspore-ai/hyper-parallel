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
"""Batch probing, value erasure (mocking), and dataloader adaptation for dry-run."""

import copy
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Optional

import torch
from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily

from hyper_parallel.data.constants import IGNORE_INDEX


@dataclass(frozen=True)
class PreparedDryRunBatch:
    """One real CPU training batch and its CPU-derived token counts."""

    model_inputs: Mapping[str, Any]
    loss_inputs: Mapping[str, Any]
    token_counts: Mapping[str, int]


@dataclass(frozen=True)
class DryRunTrainingBatch:
    """Value-free FakeTensor inputs and their CPU-derived statistics."""

    model_inputs: dict[str, Any]
    loss_inputs: dict[str, Any]
    token_counts: dict[str, int]
    valid_token_count: int
    target_tokens_per_rank: tuple[int, ...]


class DryRunBatchMocker:
    """Replace tensor leaves in a CPU batch with value-free FakeTensors."""

    def __init__(self, fake_mode: Any, device: Any) -> None:
        """Store the FakeTensor mode and logical simulation device."""
        self.fake_mode = fake_mode
        self.device = device

    def mock(self, value: Any) -> Any:
        """Recursively replace tensor leaves while preserving container structure.

        Args:
            value: Batch value whose tensor leaves are replaced.

        Returns:
            Structure-preserving copy with FakeTensor leaves.
        """
        if isinstance(value, torch.Tensor):
            with self.fake_mode:
                return torch.empty_like(
                    value,
                    device=self.device,
                    memory_format=torch.preserve_format,
                )
        if isinstance(value, Mapping):
            return self._mock_mapping(value)
        if isinstance(value, (list, tuple)):
            return self._mock_sequence(value)
        if is_dataclass(value) and not isinstance(value, type):
            return self._mock_dataclass(value)
        if hasattr(value, "__dict__") and self._contains_tensor(vars(value)):
            raise ValueError(
                "Dry-run cannot mock tensor-bearing batch carrier "
                f"{type(value).__module__}.{type(value).__qualname__}"
            )
        return value

    def _mock_mapping(self, value: Mapping[Any, Any]) -> Mapping[Any, Any]:
        """Mock mapping values while preserving the mapping carrier type."""
        mocked_items = [(key, self.mock(item)) for key, item in value.items()]
        if value.__class__ is dict:
            return dict(mocked_items)
        try:
            mocked_mapping = copy.copy(value)
            mocked_mapping.clear()
            mocked_mapping.update(mocked_items)
            return mocked_mapping
        except (AttributeError, TypeError):
            try:
                return type(value)(mocked_items)
            except TypeError as exc:
                raise ValueError(
                    "Dry-run cannot preserve batch mapping carrier "
                    f"{type(value).__module__}.{type(value).__qualname__}"
                ) from exc

    def _mock_sequence(self, value: Any) -> Any:
        """Mock list and tuple values while preserving named tuples."""
        mocked = tuple(self.mock(item) for item in value)
        if isinstance(value, list):
            return list(mocked)
        if hasattr(value, "_fields"):
            return type(value)(*mocked)
        return mocked

    def _mock_dataclass(self, value: Any) -> Any:
        """Mock initialized and post-init dataclass fields."""
        updates = {
            field.name: self.mock(getattr(value, field.name))
            for field in fields(value)
            if field.init
        }
        mocked_dataclass = replace(value, **updates)
        for field in fields(value):
            if not field.init:
                object.__setattr__(
                    mocked_dataclass,
                    field.name,
                    self.mock(getattr(value, field.name)),
                )
        return mocked_dataclass

    def _contains_tensor(self, value: Any) -> bool:
        """Return whether an unsupported object recursively owns a tensor."""
        if isinstance(value, torch.Tensor):
            return True
        if isinstance(value, Mapping):
            return any(self._contains_tensor(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return any(self._contains_tensor(item) for item in value)
        return False


def derive_tp_target_counts(
        loss_inputs: Mapping[str, Any],
        vocab_size: int,
        tp_size: int,
) -> tuple[int, tuple[int, ...]]:
    """Derive valid-label ownership using the real loss-parallel vocab split.

    Args:
        loss_inputs: Loss inputs of the real CPU batch.
        vocab_size: Model vocabulary size.
        tp_size: Tensor-parallel size the vocabulary is split across.

    Returns:
        Tuple of ``(valid_label_count, owned_counts_per_tp_rank)``.
    """
    labels = loss_inputs.get("shift_labels")
    if labels is None:
        labels = loss_inputs.get("labels")
        if labels is None:
            raise ValueError("Dry-run loss_inputs must contain labels")
        labels = labels[..., 1:]
    if not isinstance(labels, torch.Tensor):
        raise ValueError("Dry-run labels must be a torch.Tensor")
    valid_mask = labels.ne(IGNORE_INDEX)
    loss_mask = loss_inputs.get("loss_mask")
    if isinstance(loss_mask, torch.Tensor):
        if loss_mask.shape != labels.shape:
            loss_mask = loss_mask[..., -labels.shape[-1]:]
        valid_mask = valid_mask & loss_mask.reshape_as(labels).bool()
    valid_labels = labels[valid_mask]
    chunk_size = (vocab_size + tp_size - 1) // tp_size
    owned = tuple(
        int(((valid_labels >= rank * chunk_size) &
             (valid_labels < min((rank + 1) * chunk_size, vocab_size))).sum().item())
        for rank in range(tp_size)
    )
    valid_count = int(valid_labels.numel())
    if sum(owned) != valid_count:
        raise ValueError("Dry-run labels contain token IDs outside the configured vocabulary")
    return valid_count, owned


def collect_tensor_leaves(value: Any) -> tuple[torch.Tensor, ...]:
    """Recursively collect all tensor leaves from nested mappings, sequences, or dataclasses.

    Args:
        value: Arbitrary nested container value.

    Returns:
        Flat tuple of ``torch.Tensor`` instances found inside ``value``.
    """
    if isinstance(value, torch.Tensor):
        return (value,)
    if isinstance(value, Mapping):
        return tuple(
            tensor
            for item in value.values()
            for tensor in collect_tensor_leaves(item)
        )
    if isinstance(value, (list, tuple)):
        return tuple(
            tensor
            for item in value
            for tensor in collect_tensor_leaves(item)
        )
    if is_dataclass(value) and not isinstance(value, type):
        return tuple(
            tensor
            for field in fields(value)
            for tensor in collect_tensor_leaves(getattr(value, field.name))
        )
    return ()


def serialize_batch_shapes(value: Any) -> Any:
    """Serialize nested batch tensor shapes without retaining tensor values.

    Args:
        value: Nested batch structure.

    Returns:
        JSON-safe metadata structure describing tensor shapes, dtypes, and layouts.
    """
    if isinstance(value, torch.Tensor):
        return {
            "shape": [int(size) for size in value.shape],
            "dtype": str(value.dtype),
            "layout": str(value.layout),
        }
    if isinstance(value, Mapping):
        return {name: serialize_batch_shapes(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize_batch_shapes(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: serialize_batch_shapes(getattr(value, field.name))
            for field in fields(value)
        }
    return value


def mock_training_batch(
        batch: PreparedDryRunBatch,
        fake_mode: FakeTensorMode,
        device: torch.device,
        vocab_size: int,
        tp_size: int,
) -> DryRunTrainingBatch:
    """Erase CPU batch values into FakeTensors while preserving CPU label stats.

    Args:
        batch: Real CPU batch and its token counts.
        fake_mode: Active FakeTensorMode for fake tensor construction.
        device: Target logical simulation device.
        vocab_size: Model vocabulary size.
        tp_size: Tensor-parallel world size.

    Returns:
        :class:`DryRunTrainingBatch` ready for the simulated training step.
    """
    with unset_fake_temporarily():
        valid_count, owned = derive_tp_target_counts(
            batch.loss_inputs,
            vocab_size,
            tp_size,
        )
    mocker = DryRunBatchMocker(fake_mode, device)
    return DryRunTrainingBatch(
        model_inputs=mocker.mock(batch.model_inputs),
        loss_inputs=mocker.mock(batch.loss_inputs),
        token_counts=dict(batch.token_counts),
        valid_token_count=valid_count,
        target_tokens_per_rank=owned,
    )


class DryRunDataAdapter:
    """Keep the native DataLoader contract while replacing values at ``get_batch``."""

    def __init__(
            self,
            raw_get_batch: Any,
            *,
            vocab_size: int,
            tp_size: int,
            fake_mode: FakeTensorMode,
            device: torch.device,
    ) -> None:
        """Bind a real ``get_batch`` callable to FakeTensor conversion and replay state."""
        self.raw_get_batch = raw_get_batch
        self.vocab_size = int(vocab_size)
        self.tp_size = int(tp_size)
        self.fake_mode = fake_mode
        self.device = device
        self.current_batch: Optional[DryRunTrainingBatch] = None
        self.batch_count = 0
        self.last_batch_shapes: dict[str, Any] = {}
        self.last_token_counts: dict[str, int] = {}
        self.tp_replay: Any = None
        self.scalar_shim: Any = None

    @property
    def runtime_input_adapter(self) -> Any:
        """Expose the model-provided runtime adapter expected by BaseTrainer."""
        return getattr(self.raw_get_batch, "runtime_input_adapter", None)

    def current_token_counts(self) -> dict[str, int]:
        """Return the CPU-derived token counts for the most recent batch."""
        if self.current_batch is None:
            return {}
        return dict(self.current_batch.token_counts)

    def __call__(self, iterator: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read one real CPU batch, refresh value replays, and return fake inputs."""
        # Lazy import avoids pulling optional trainer/transformers deps when only
        # DryRunBatchMocker or derive_tp_target_counts is used in unit tests.
        from hyper_parallel.trainer.runtime.loss_aggregation import count_loss_token  # pylint: disable=import-outside-toplevel

        with unset_fake_temporarily():
            model_inputs, loss_inputs = self.raw_get_batch(iterator)
            if not isinstance(model_inputs, Mapping) or not isinstance(loss_inputs, Mapping):
                raise ValueError("dataloader.get_batch must return model_inputs and loss_inputs mappings")
            token_counts = {
                name: int(value.item())
                for name, value in count_loss_token(dict(loss_inputs)).items()
            }
        prepared = PreparedDryRunBatch(
            dict(model_inputs),
            dict(loss_inputs),
            token_counts,
        )
        batch = mock_training_batch(
            prepared,
            self.fake_mode,
            self.device,
            self.vocab_size,
            self.tp_size,
        )
        self.current_batch = batch
        self.batch_count += 1
        self.last_token_counts = dict(batch.token_counts)
        self.last_batch_shapes = {
            "model_inputs": serialize_batch_shapes(batch.model_inputs),
            "loss_inputs": serialize_batch_shapes(batch.loss_inputs),
        }
        if self.tp_replay is not None:
            self.tp_replay.update(batch.valid_token_count, batch.target_tokens_per_rank)
        if self.scalar_shim is not None:
            self.scalar_shim.clear()
        return batch.model_inputs, batch.loss_inputs


__all__ = [
    "DryRunBatchMocker",
    "DryRunDataAdapter",
    "DryRunTrainingBatch",
    "PreparedDryRunBatch",
    "collect_tensor_leaves",
    "derive_tp_target_counts",
    "mock_training_batch",
    "serialize_batch_shapes",
]
