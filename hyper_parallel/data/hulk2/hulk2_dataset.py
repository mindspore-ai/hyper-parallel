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
"""Adapter for offline packed-LMDB text sources.

The upstream reader owns tokenization, document packing and the causal target
alignment; this adapter only validates that contract and reshapes one packed
sample into the batch fields :class:`TextParallelBatch` consumes. It never
shifts labels and never rewrites the source loss mask.

``vocab_size`` is the **source reader's** decoding vocabulary: the id space the
pretokenized source was produced with (for example 131632). It is deliberately
independent of the model embedding row count, so a model may keep a larger or
smaller table than the reader validates against.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch

from hyper_parallel.data.constants import IGNORE_INDEX

_INTEGER_DTYPES = (
    torch.int8, torch.int16, torch.int32, torch.int64,
    torch.uint8, torch.uint16, torch.uint32, torch.uint64,
)


class Hulk2PackedDataset(torch.utils.data.Dataset):
    """Wrap a packed-reader dataset and emit canonical packed-text batches.

    Args:
        hulk_dataset: Any reader exposing ``__len__`` and ``__getitem__`` that returns a
            mapping with ``tokens``, ``labels``, ``loss_mask``, ``cu_seqlens`` and
            ``cu_seqlens_padded`` (``length``/``max_seqlen``/``position_ids`` are validated
            when present). ``labels`` must already be next-token aligned.
        vocab_size: Source-reader decoding vocabulary (the id space the pretokenized
            source was produced with, for example 131632). It is separate from the model
            embedding row count; ids outside it are rejected, never rewritten.
        pad_id: Token id appended when a sample is shorter than the physical length.
        pad_to_length: Fixed physical sequence length, or ``None`` to pad only to ``align_to``.
        align_to: Physical length multiple used when ``pad_to_length`` is ``None``.
        keep_loss_mask: Emit the source ``loss_mask`` so the runtime can keep it verbatim.
        validate: Run the contract assertions on every sample.
        reject_oov: Only strict rejection is implemented; out-of-vocabulary ids raise instead
            of being rewritten, because rewriting would silently change the source mask.

    Raises:
        ValueError: On an inconsistent option, a contract violation, or a non-strict
            ``reject_oov`` request.

    Note:
        ``cu_seqlens`` must equal ``cu_seqlens_padded``: the upstream reader packs with
        ``dynamic_context_parallel`` and this adapter does not model padded boundaries.
        A reader that pads inside a document is rejected instead of reinterpreted.

        Every batch carries ``real_query_length``, the raw row count of the pack as a scalar
        ``int64`` tensor. It is the number of physical query rows that may attend, which is
        **not** ``loss_mask.sum()``: a real row whose target is masked still attends, and
        the trailing padding appended here is not a real row. The runtime adapter owns the
        field's use; this adapter only reports it.
    """

    def __init__(
            self,
            hulk_dataset: Any,
            *,
            vocab_size: int,
            pad_id: int = 0,
            pad_to_length: int | None = None,
            align_to: int = 1,
            keep_loss_mask: bool = True,
            validate: bool = True,
            reject_oov: bool = True,
    ) -> None:
        """Validate the reader handle and the packing options."""
        if not hasattr(hulk_dataset, "__len__") or not hasattr(hulk_dataset, "__getitem__"):
            raise ValueError("hulk_dataset must implement __len__ and __getitem__")
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
            raise ValueError(f"vocab_size must be a positive integer, got {vocab_size!r}")
        if isinstance(pad_id, bool) or not isinstance(pad_id, int) or not 0 <= pad_id < vocab_size:
            raise ValueError(f"pad_id must be inside [0, {vocab_size}), got {pad_id!r}")
        if pad_to_length is not None:
            if isinstance(pad_to_length, bool) or not isinstance(pad_to_length, int) or pad_to_length <= 0:
                raise ValueError(f"pad_to_length must be a positive integer or None, got {pad_to_length!r}")
        if isinstance(align_to, bool) or not isinstance(align_to, int) or align_to <= 0:
            raise ValueError(f"align_to must be a positive integer, got {align_to!r}")
        if not reject_oov:
            raise ValueError(
                "this adapter never rewrites out-of-vocabulary ids because that would edit the "
                "source loss mask; clean the source upstream and keep reject_oov=True"
            )
        self.hulk_dataset = hulk_dataset
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.pad_to_length = pad_to_length
        self.align_to = align_to
        self.keep_loss_mask = keep_loss_mask
        self.validate = validate
        self.reject_oov = reject_oov

    def __len__(self) -> int:
        """Return the number of packed samples in the wrapped reader."""
        return len(self.hulk_dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one canonical packed batch for the DataLoader.

        Args:
            index: Sample index forwarded to the wrapped reader.

        Returns:
            Mapping with ``input_ids``, ``labels``, ``cu_seq_lens``, ``real_query_length``
            and, when ``keep_loss_mask`` is set, ``loss_mask``; sequence fields are ``[1, S]``
            and ``real_query_length`` is a scalar ``int64`` tensor.

        Raises:
            ValueError: When the reader violates the packed-text contract or a token is
                outside the configured vocabulary.
        """
        raw = self.hulk_dataset[index]
        if not isinstance(raw, Mapping):
            raise ValueError(f"packed reader must return a mapping, got {type(raw).__name__}")

        tokens = _as_1d(raw, "tokens")
        labels = _as_1d(raw, "labels")
        source_mask = _as_1d(raw, "loss_mask")
        cu_seqlens = _as_1d(raw, "cu_seqlens")
        cu_seqlens_padded = _as_1d(raw, "cu_seqlens_padded")

        # Unsigned dtypes have no CPU ordering kernels, so ids and boundaries are widened to
        # int64 before any range comparison; the cast itself must reject uint64 overflow
        # rather than wrapping a huge id into a negative (and therefore "valid") value.
        tokens = _to_int64(tokens, "tokens")
        labels = _to_int64(labels, "labels")
        cu_seqlens = _to_int64(cu_seqlens, "cu_seqlens")
        cu_seqlens_padded = _to_int64(cu_seqlens_padded, "cu_seqlens_padded")
        # The binary check must precede the integer cast: a fractional source mask would
        # otherwise truncate to 0 and silently drop supervision.
        _require_binary_mask(source_mask)

        length = int(tokens.numel())
        if labels.numel() != length:
            raise ValueError(f"labels length {labels.numel()} does not match tokens length {length}")
        if source_mask.numel() != length:
            raise ValueError(f"loss_mask length {source_mask.numel()} does not match tokens length {length}")
        if length < 2:
            raise ValueError(f"packed sample {index} must carry at least two tokens, got {length}")

        self._check_fields(raw, length, cu_seqlens_padded)
        if self.validate:
            self._check_boundaries(cu_seqlens, cu_seqlens_padded, length, index)
            self._check_position_ids(raw, cu_seqlens, length, index)
            self._check_shifted(tokens, labels, index)
        self._check_ranges(tokens, labels, index)
        if bool((labels.eq(IGNORE_INDEX) & source_mask.ne(0)).any()):
            raise ValueError("reader loss_mask must be zero where labels are IGNORE_INDEX")

        target = self._target_length(length)
        pad = target - length
        loss_mask = source_mask.to(torch.int64)
        batch: dict[str, Any] = {
            "input_ids": _pad(tokens, pad, self.pad_id).to(torch.int64).unsqueeze(0),
            "labels": _pad(labels, pad, IGNORE_INDEX).to(torch.int64).unsqueeze(0),
            "cu_seq_lens": _extend_boundaries(cu_seqlens, target),
        }
        if self.keep_loss_mask:
            batch["loss_mask"] = _pad(loss_mask, pad, 0).unsqueeze(0)
        # Raw physical prefix, before this adapter's padding and independent of the mask: the
        # runtime adapter distinguishes real query rows from the synthetic suffix with it.
        batch["real_query_length"] = torch.tensor(length, dtype=torch.int64)
        return batch

    def _check_fields(self, raw: Mapping[str, Any], length: int, cu_seqlens_padded: torch.Tensor) -> None:
        """Validate the optional reader fields that restate the packed geometry."""
        if "length" in raw:
            declared = _scalar_int(raw, "length")
            if declared != length:
                raise ValueError(f"reader length {declared} does not match packed tokens {length}")
        if "max_seqlen" in raw:
            declared = _scalar_int(raw, "max_seqlen")
            spans = (cu_seqlens_padded[1:] - cu_seqlens_padded[:-1]).to(torch.int64)
            if spans.numel() == 0 or declared != int(spans.max()):
                raise ValueError(f"reader max_seqlen {declared} does not match padded boundaries {spans.tolist()}")

    @staticmethod
    def _check_boundaries(
            cu_seqlens: torch.Tensor,
            cu_seqlens_padded: torch.Tensor,
            length: int,
            index: int,
    ) -> None:
        """Require unpadded, zero-based and strictly increasing document boundaries."""
        if not torch.equal(cu_seqlens, cu_seqlens_padded):
            raise ValueError(
                "cu_seqlens differs from cu_seqlens_padded; this reader relies on "
                "dynamic_context_parallel packing and padded boundaries are unsupported"
            )
        if cu_seqlens.numel() < 2:
            raise ValueError(f"packed sample {index} needs at least one document boundary pair")
        if int(cu_seqlens[0]) != 0:
            raise ValueError(f"cu_seqlens must start at zero, got {int(cu_seqlens[0])}")
        if int(cu_seqlens[-1]) != length:
            raise ValueError(f"cu_seqlens[-1]={int(cu_seqlens[-1])} must equal the packed length {length}")
        if not bool(torch.all(cu_seqlens[1:] > cu_seqlens[:-1])):
            raise ValueError("cu_seqlens must be strictly increasing")

    @staticmethod
    def _check_position_ids(
            raw: Mapping[str, Any],
            cu_seqlens: torch.Tensor,
            length: int,
            index: int,
    ) -> None:
        """Require ``position_ids`` to restart at zero inside every packed document.

        The packed reader resets positions per document, and ``TextParallelBatch`` rebuilds
        the field it actually feeds the model. A reader that hands over one global
        ``arange`` would therefore disagree with both; it is rejected instead of silently
        dropped, so the mismatch cannot hide behind the runtime rebuild.
        """
        if "position_ids" not in raw:
            return
        positions = _to_int64(_as_1d(raw, "position_ids"), "position_ids")
        if positions.numel() != length:
            raise ValueError(f"position_ids length {positions.numel()} does not match tokens length {length}")
        starts = cu_seqlens[:-1].tolist()
        ends = cu_seqlens[1:].tolist()
        expected = torch.cat([torch.arange(end - start, dtype=torch.int64) for start, end in zip(starts, ends)])
        if expected.numel() != length or not torch.equal(positions, expected):
            raise ValueError(
                f"packed sample {index} position_ids must restart at 0 in every document "
                f"(cu_seqlens={cu_seqlens.tolist()}); a single global arange is not accepted"
            )

    @staticmethod
    def _check_shifted(tokens: torch.Tensor, labels: torch.Tensor, index: int) -> None:
        """Reject labels that are not already right-shifted, ignoring masked targets."""
        keep = labels[:-1].ne(IGNORE_INDEX)
        if not bool(keep.any()):
            raise ValueError(f"packed sample {index} has no usable target; labels are all IGNORE_INDEX")
        if not torch.equal(labels[:-1][keep], tokens[1:][keep]):
            raise ValueError(
                "reader labels must already be right-shifted (labels[:-1] == tokens[1:] outside "
                "IGNORE_INDEX); do not shift again in the adapter"
            )

    def _check_ranges(self, tokens: torch.Tensor, labels: torch.Tensor, index: int) -> None:
        """Reject negative or out-of-vocabulary ids instead of rewriting them."""
        if bool((tokens < 0).any()):
            raise ValueError(f"packed sample {index} contains negative token ids")
        if bool((tokens >= self.vocab_size).any()):
            bad = int((tokens >= self.vocab_size).sum())
            raise ValueError(
                f"packed sample {index} has {bad} token ids outside [0, {self.vocab_size}); "
                "clean the source vocabulary upstream, this adapter does not rewrite ids"
            )
        masked = labels.eq(IGNORE_INDEX)
        valid = labels[~masked]
        if valid.numel():
            if bool((valid < 0).any()):
                raise ValueError(f"packed sample {index} contains negative label ids")
            if bool((valid >= self.vocab_size).any()):
                bad = int((valid >= self.vocab_size).sum())
                raise ValueError(
                    f"packed sample {index} has {bad} label ids outside [0, {self.vocab_size}); "
                    "clean the source vocabulary upstream, this adapter does not rewrite ids"
                )

    def _target_length(self, length: int) -> int:
        """Return the physical length this sample is padded to."""
        if self.pad_to_length is not None:
            if length > self.pad_to_length:
                raise ValueError(
                    f"packed sample length {length} exceeds pad_to_length {self.pad_to_length}; "
                    "raise pad_to_length instead of truncating a packed sequence"
                )
            return self.pad_to_length
        remainder = length % self.align_to
        return length if remainder == 0 else length + (self.align_to - remainder)


def _scalar_int(raw: Mapping[str, Any], field: str) -> int:
    """Read one integer scalar without truncating floats or ignoring extra entries."""
    tensor = _to_int64(_as_1d(raw, field), field)
    if tensor.numel() != 1:
        raise ValueError(f"reader {field} must be a scalar, got {tensor.numel()} values")
    return int(tensor.item())


def _as_1d(raw: Mapping[str, Any], field: str) -> torch.Tensor:
    """Read one required reader field as a flat CPU tensor.

    A packed sample has to carry real CPU storage: padding concatenates onto the sample, so a
    meta or accelerator tensor is rejected rather than causing an implicit device transfer
    or failing later during padding and collation.
    """
    try:
        value = raw[field]
    except KeyError as exc:
        raise ValueError(f"packed reader must provide the {field!r} field") from exc
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if tensor.is_meta:
        raise ValueError(f"{field} is a meta tensor; packed samples must carry real CPU storage")
    if tensor.device.type != "cpu":
        raise ValueError(f"{field} must carry CPU storage, got device {tensor.device}")
    return tensor.reshape(-1)


def _to_int64(tensor: torch.Tensor, field: str) -> torch.Tensor:
    """Widen one integer field to int64, rejecting uint64 values that would wrap.

    Args:
        tensor: Integer tensor holding ids, labels or document boundaries.
        field: Field name used in error messages.

    Returns:
        The same values as an ``int64`` tensor.
    """
    if tensor.dtype not in _INTEGER_DTYPES:
        raise ValueError(f"{field} must use an integer dtype, got {tensor.dtype}")
    if tensor.dtype == torch.uint64:
        # No CPU comparison kernel exists for uint64; reinterpreting the bits as int64 turns
        # every value >= 2**63 negative, which is exactly the wrap condition to reject.
        if bool((tensor.view(torch.int64) < 0).any()):
            raise ValueError(
                f"{field} contains values above int64 max; refusing to cast them into "
                "negative ids that would look valid"
            )
    return tensor.to(torch.int64)


def _require_binary_mask(mask: torch.Tensor) -> None:
    """Require a 0/1 mask before any integer cast can truncate fractions."""
    if mask.dtype.is_complex:
        raise ValueError(f"reader loss_mask must be real-valued, got {mask.dtype}")
    if mask.is_floating_point() and not bool(torch.all((mask == 0) | (mask == 1))):
        raise ValueError("reader loss_mask must contain only 0 and 1; refusing to cast a fractional mask")
    if not bool(torch.all((mask == 0) | (mask == 1))):
        raise ValueError("reader loss_mask must contain only 0 and 1")


def _pad(tensor: torch.Tensor, pad: int, value: int) -> torch.Tensor:
    """Append ``pad`` constant entries to a flat tensor."""
    if pad <= 0:
        return tensor
    return torch.cat((tensor, torch.full((pad,), value, dtype=tensor.dtype)))


def _extend_boundaries(cu_seqlens: torch.Tensor, target: int) -> torch.Tensor:
    """Close the boundary vector at the physical length.

    The appended suffix carries ``IGNORE_INDEX`` labels and a zero loss mask, so it becomes a
    document with no supervision while still covering the padded token count.
    """
    if int(cu_seqlens[-1]) == target:
        return cu_seqlens
    tail = torch.tensor([target], dtype=cu_seqlens.dtype)
    return torch.cat((cu_seqlens, tail))


__all__ = ["Hulk2PackedDataset", "IGNORE_INDEX"]
