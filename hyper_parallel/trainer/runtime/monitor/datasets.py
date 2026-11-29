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
"""Bounded CPU batch statistics and packing-metadata diagnostics."""

from __future__ import annotations

from collections import Counter
from typing import Any

import torch

from hyper_parallel.data.constants import IGNORE_INDEX


def _cpu_tensor(value: Any, size: int | None = None) -> bool:
    """Check a borrowed CPU tensor before inspecting its contents."""
    return (
        isinstance(value, torch.Tensor) and value.device.type == "cpu"
        and (size is None or value.numel() == size)
    )


class DatasetStatsRecorder:
    """Accumulate every microbatch of one sampled optimizer step."""

    def __init__(self, config: Any) -> None:
        """Initialize bounded CPU counters for the configured dataset diagnostics."""
        self.config = config
        self.reset()

    def reset(self) -> None:
        """Clear owned CPU counts, never retaining input batches."""
        self.lengths, self.supervised, self.segments = Counter(), Counter(), Counter()
        self.tokens = Counter()
        self.totals = Counter()
        self.failures = []
        self.unavailable = set()
        self.top_complete = True

    def _failure(self, name: str) -> None:
        self.totals["packing_failures"] += 1
        if len(self.failures) < 16:
            self.failures.append(name)

    def record(self, batch: dict) -> None:
        """Consume CPU input geometry, leaving device tensors untouched."""
        ids = batch.get("input_ids")
        if not isinstance(ids, torch.Tensor) or ids.device.type != "cpu":
            self.unavailable.add("cpu_input_ids")
            return
        if ids.ndim == 0:
            self.unavailable.add("input_shape")
            return
        ids = ids.unsqueeze(0) if ids.ndim == 1 else ids.flatten(0, -2)
        mask = batch.get("attention_mask")
        if isinstance(mask, torch.Tensor) and mask.device.type == "cpu" and mask.shape == ids.shape:
            valid = mask.bool()
        else:
            valid = torch.ones_like(ids, dtype=torch.bool)
            self.unavailable.add("padding_mask")
        self.totals["rows"] += ids.shape[0]
        self.totals["slots"] += ids.numel()
        self.totals["input_tokens"] += int(valid.sum())
        self.lengths.update(valid.sum(-1).tolist())
        labels = batch.get("shift_labels")
        loss_mask = batch.get("loss_mask")
        if labels is None:
            labels = batch.get("labels")
            if labels is not None:
                labels = labels[..., 1:]
                if loss_mask is not None:
                    loss_mask = loss_mask[..., 1:]
        if (
            isinstance(labels, torch.Tensor)
            and labels.device.type == "cpu"
            and labels.ndim > 0
            and labels.numel() == ids.shape[0] * labels.shape[-1]
        ):
            supervised = labels != IGNORE_INDEX
            if isinstance(loss_mask, torch.Tensor) and loss_mask.device.type == "cpu":
                if loss_mask.shape != labels.shape:
                    self._failure("loss_mask_shape")
                else:
                    supervised &= loss_mask.bool()
            self.supervised.update(supervised.reshape(ids.shape[0], labels.shape[-1]).sum(-1).tolist())
            self.totals["valid_tokens"] += int(supervised.sum())
            self.totals["target_slots"] += labels.numel()
        else:
            self.unavailable.add("supervision")
        if self.config.top_n_tokens and self.top_complete:
            unique, counts = torch.unique(ids[valid], return_counts=True)
            if len(self.tokens) + unique.numel() > 1048576:
                self.top_complete = False
                self.tokens.clear()
                self.unavailable.add("top_n_capacity")
            else:
                self.tokens.update(dict(zip(unique.tolist(), counts.tolist())))
        if self.config.packing_stats or self.config.packing_boundary_check:
            self._packing(batch, ids)

    def _packing(self, batch: dict, ids: torch.Tensor) -> None:
        boundaries = batch.get("cu_seq_lens")
        if boundaries is None:
            self.unavailable.add("packing_metadata")
            return
        if not isinstance(boundaries, torch.Tensor) or boundaries.device.type != "cpu":
            self.unavailable.add("cpu_packing_metadata")
            return
        values = boundaries.reshape(-1).tolist()
        self.totals["packing_checks"] += 1
        if any((not isinstance(value, int) or isinstance(value, bool)) for value in values):
            if self.config.packing_boundary_check:
                self._failure("offset_dtype")
            return
        if len(values) < 2 or values[0] != 0 or any(b <= a for a, b in zip(values, values[1:])):
            if self.config.packing_boundary_check:
                self._failure("offset_order")
            return
        if values[-1] != ids.numel():
            if self.config.packing_boundary_check:
                self._failure("offset_coverage")
            return
        if any(start // ids.shape[-1] != (end - 1) // ids.shape[-1] for start, end in zip(values, values[1:])):
            if self.config.packing_boundary_check:
                self._failure("segment_crosses_row")
        lengths = [b - a for a, b in zip(values, values[1:])]
        self.segments.update(lengths)
        self.totals["segments"] += len(lengths)
        policy = batch.get("packing_policy")
        if policy not in ("isolated", "concatenated"):
            self.unavailable.add("packing_attention_policy")
            return
        positions = batch.get("position_ids")
        if self.config.packing_boundary_check and policy == "isolated":
            if (
                batch.get("reset_position_ids", True)
                and positions is not None
                and positions.device.type == "cpu"
                and positions.numel() == ids.numel()
            ):
                flat = positions.reshape(-1)
                for start, end in zip(values, values[1:]):
                    if not torch.equal(flat[start:end], torch.arange(end - start, dtype=flat.dtype)):
                        self._failure("position_reset")
            else:
                self.unavailable.add("packing_positions")
            self._packing_targets(batch, values, ids.numel())
        self.unavailable.add("attention_kernel_validation")

    def _packing_targets(self, batch: dict, boundaries: list[int], size: int) -> None:
        """Compare pre-shifted document tails with their source labels, not a masking assumption."""
        targets = batch.get("shift_labels")
        if not _cpu_tensor(targets, size):
            self.unavailable.add("packing_shifted_labels")
            return
        metadata = batch.get("packing_metadata")
        if not isinstance(metadata, dict):
            self.unavailable.add("packing_target_provenance")
            return
        ends = metadata.get("document_ends")
        expected = metadata.get("document_end_labels")
        if any(not _cpu_tensor(value) for value in (ends, expected)):
            self.unavailable.add("packing_target_provenance")
            return
        if (
            ends.ndim != 1 or ends.shape != expected.shape
            or ends.dtype not in (torch.int32, torch.int64) or not ends.numel()
        ):
            self._failure("packing_source_metadata")
            return
        offsets = ends.tolist()
        padding = metadata.get("padding_spans")
        if padding is not None:
            if (not _cpu_tensor(padding) or padding.ndim != 2 or padding.shape[1] != 2
                    or padding.dtype not in (torch.int32, torch.int64)):
                self._failure("packing_source_metadata")
                return
            spans = padding.tolist()
            segments = set(zip(boundaries, boundaries[1:]))
            if any(tuple(span) not in segments for span in spans):
                self._failure("packing_document_boundaries")
                return
            padding_ends = {end for _, end in spans}
            expected_offsets = [end for end in boundaries[1:] if end not in padding_ends]
            valid_offsets = offsets == expected_offsets
        else:
            spans = [(offsets[-1], size)]
            valid_offsets = offsets in (boundaries[1:], boundaries[1:-1])
        if not valid_offsets:
            self._failure("packing_document_boundaries")
            return
        flat = targets.reshape(-1)
        for end, target in zip(offsets, expected.tolist()):
            if flat[end - 1] != target:
                self._failure("boundary_target_mismatch")
        loss_mask = batch.get("loss_mask")
        for start, end in spans:
            supervised = flat[start:end] != IGNORE_INDEX
            if _cpu_tensor(loss_mask, size):
                supervised &= loss_mask.reshape(-1)[start:end].bool()
            if supervised.any():
                self._failure("padding_target")
                break

    @staticmethod
    def distribution(counts: Counter) -> dict:
        """Return exact length quantiles without retaining per-sample arrays."""
        size = sum(counts.values())
        if not size:
            return {}
        ordered = sorted(counts.items())
        result = {
            "min": ordered[0][0],
            "max": ordered[-1][0],
            "mean": sum(k * v for k, v in ordered) / size,
            "histogram": ordered,
        }
        for q in (50, 90, 99):
            cumulative = 0
            for length, count in ordered:
                cumulative += count
                if cumulative >= max(1, (size * q + 99) // 100):
                    result[f"p{q}"] = length
                    break
        return result

    def snapshot(self) -> dict:
        """Build a CPU-only record with explicit unavailable coverage."""
        result = {"counts": dict(self.totals), "unavailable": sorted(self.unavailable)}
        if self.config.token_distribution:
            result["input_lengths"] = self.distribution(self.lengths)
            result["supervised_lengths"] = self.distribution(self.supervised)
        if self.config.top_n_tokens and self.top_complete:
            denominator = self.totals["input_tokens"]
            result["top_tokens"] = [
                {"token_id": k, "count": v, "fraction": v / denominator if denominator else 0}
                for k, v in sorted(self.tokens.items(), key=lambda item: (-item[1], item[0]))[
                    : self.config.top_n_tokens
                ]
            ]
        if self.config.packing_stats:
            slots = self.totals["slots"]
            result["padding_fraction"] = (
                1 - self.totals["input_tokens"] / slots if slots and "padding_mask" not in self.unavailable else None
            )
            rows = self.totals["rows"]
            result["segments_per_row"] = self.totals["segments"] / rows if rows else None
            result["segment_lengths"] = self.distribution(self.segments)
        if self.config.packing_boundary_check:
            result["packing_failures"] = list(self.failures)
        return result
