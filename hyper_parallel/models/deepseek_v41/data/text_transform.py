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
"""Model-owned plaintext transform aligning V4.1 text documents to DSA blocks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from math import lcm
from typing import Any

import torch

from hyper_parallel.data.batching.packing import sample_valid_mask
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.data.dataset_logging import get_dataset_logger
from hyper_parallel.data.text.text_transform import PlaintextTransform

logger = get_dataset_logger(__name__)


class DeepseekV41TextTransform(PlaintextTransform):
    """Tokenize plaintext with per-document alignment for DSA compression.

    The V4.1 DSA compressor divides each document into fixed-size blocks; a
    document whose length is not a multiple of the active compress ratios
    would make block shapes, and with them the captured static graph, depend
    on the data. Mirroring the Omni/VLM transform contract, every packed
    document is padded to a ``sample_alignment_size`` multiple here, at the
    transform boundary and before packing selection, so the loader token
    budget and eager/static-graph attention share one compact shape contract.
    """

    # Router statistics and Indexer KL need physical validity independently of labels.
    requires_token_valid_mask = True

    def __init__(
            self,
            tokenizer: Any,
            max_seq_len: int,
            text_keys: str | Sequence[str] = "text",
            drop_ragged_tail: bool = False,
            sample_alignment_size: int | None = None,
            *,
            model_config: Any = None,
    ) -> None:
        """Bind the plaintext encoding policy to the alignment contract.

        Args:
            tokenizer: Tokenizer encoding raw plaintext records.
            max_seq_len: Maximum model sequence length per emitted sample.
            text_keys: Source field(s) of the plaintext record.
            drop_ragged_tail: Drop trailing partial plaintext windows.
            sample_alignment_size: Document alignment. Omit to infer it from the
                active compression ratios, or set 1 for natural lengths.
            model_config: Resolved model configuration used for inference.
        """
        super().__init__(tokenizer, max_seq_len, text_keys, drop_ragged_tail)
        self._explicit_alignment = sample_alignment_size is not None
        if sample_alignment_size is None:
            ratios = getattr(model_config, "v41_compress_ratios", ())
            sample_alignment_size = lcm(*(ratio for ratio in ratios if ratio > 1))
        if (isinstance(sample_alignment_size, bool)
                or not isinstance(sample_alignment_size, int)
                or sample_alignment_size <= 0):
            raise ValueError(f"sample_alignment_size must be a positive integer, got {sample_alignment_size!r}")
        self.sample_alignment_size = sample_alignment_size
        if not self._window_size:
            raise ValueError(
                f"max_seq_len={max_seq_len} cannot fit one aligned block of {sample_alignment_size} tokens. "
                f"Set dataset.data_config.max_seq_len: {sample_alignment_size} or a larger multiple."
            )
        if self.drop_ragged_tail and self._window_size != max_seq_len:
            logger.warning(
                "Document alignment reduces the window from %d to %d. With drop_ragged_tail=true, "
                "a partial final window including EOS can be discarded. Set drop_ragged_tail=false "
                "to keep all supervision.",
                max_seq_len, self._window_size,
            )

    @property
    def _window_size(self) -> int:
        """Reserve padding space before splitting, preserving the loader's original row budget."""
        return self.max_seq_len - self.max_seq_len % self.sample_alignment_size

    @property
    def index_replay_policy(self) -> dict[str, Any]:
        """Identify the window numbering used by indexed loader checkpoints."""
        return {
            "version": "deepseek_v41_aligned_windows_v1",
            "max_seq_len": self.max_seq_len,
            "sample_alignment_size": self.sample_alignment_size,
            "window_size": self._window_size,
            "drop_ragged_tail": self.drop_ragged_tail,
            "text_keys": self.text_keys,
        }

    def validate_index_replay(self, saved_policy: Mapping[str, Any] | None, has_buffer: bool) -> None:
        """Reject ambiguous legacy window numbers before re-tokenizing any source record."""
        if saved_policy is None:
            # Legacy readers used max_seq_len as their stride. If that stride
            # needed padding, they could drop full windows and renumber the tail.
            if has_buffer and (not self._explicit_alignment or self._window_size != self.max_seq_len):
                raise ValueError(
                    "Legacy V4.1 indexed checkpoint has no window policy. Keep the original max_seq_len "
                    "and tail settings, and explicitly set the original alignment "
                    "(dataset.data_transform.sample_alignment_size: 1 only for natural lengths). "
                    "If the original alignment is unknown or does not divide the original max_seq_len, "
                    "resume with the original version or restart at a boundary with no pending windows."
                )
        elif saved_policy != self.index_replay_policy:
            raise ValueError(
                f"V4.1 window policy changed from {saved_policy} to {self.index_replay_policy}. "
                "Restore the original text transform settings before resuming."
            )

    def index_replay_span(self, window_index: int, sample: Mapping[str, Any]) -> tuple[int, int]:
        """Return the half-open source interval before document padding."""
        start = window_index * self._window_size
        mask = sample.get("token_valid_mask")
        length = sample["input_ids"].numel() if mask is None else int(mask.sum())
        return start, start + length

    def __call__(self, sample: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Tokenize, chunk, and align one plaintext record."""
        return [self._align_sample(window) for window in super().__call__(sample)]

    def _align_sample(self, model_sample: dict[str, Any]) -> dict[str, Any]:
        """Pad one encoded sample to a complete-block multiple for DSA compression.

        Padding appends ignored tokens at the document end: ``labels`` receive
        ``IGNORE_INDEX`` so the loss skips them, later documents keep causal
        isolation, and real tokens keep their relative positions. The window
        stride ensures that even a padded tail fits the row budget.

        Args:
            model_sample: One encoded sample with ``input_ids`` and ``labels``.

        Returns:
            The same sample or a padded copy.
        """
        if self.sample_alignment_size <= 1:
            return model_sample

        sequence_length = model_sample["input_ids"].numel()
        pad_length = (-sequence_length) % self.sample_alignment_size
        if not pad_length:
            return model_sample

        pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("Sample alignment requires a tokenizer pad_token_id or eos_token_id")

        padded = dict(model_sample)
        padded["token_valid_mask"] = torch.nn.functional.pad(
            sample_valid_mask(model_sample), (0, pad_length), value=False,
        )
        padded["input_ids"] = torch.nn.functional.pad(
            model_sample["input_ids"], (0, pad_length), value=pad_token_id,
        )
        if "labels" in model_sample:
            padded["labels"] = torch.nn.functional.pad(
                model_sample["labels"], (0, pad_length), value=IGNORE_INDEX,
            )
        return padded


def build_deepseek_v41_text_transform(
        data_type: str,
        *,
        tokenizer: Any = None,
        max_seq_len: int,
        text_keys: str | Sequence[str] | None = None,
        drop_ragged_tail: bool = False,
        sample_alignment_size: int | None = None,
        model_config: Any = None,
) -> Callable[[Any], Any]:
    """Build the model-owned V4.1 text transform.

    Args:
        data_type: Text dataset format; plaintext pretraining data is
            supported first, conversation formats raise for now.
        tokenizer: Tokenizer built by the LLM Trainer from model assets.
        max_seq_len: Maximum model sequence length.
        text_keys: Source field(s); defaults to text.
        drop_ragged_tail: Drop trailing partial plaintext windows.
        sample_alignment_size: Document multiple. Omit to infer the least common
            multiple of active compression ratios, or set 1 to preserve natural lengths.
        model_config: Resolved model configuration supplied by the text trainer.

    Returns:
        The configured V4.1 text sample transform.

    Raises:
        ValueError: If ``data_type`` is not plaintext or the configuration is
            invalid.
    """
    if text_keys is None:
        text_keys = "text"
    if data_type != "plaintext":
        raise ValueError(
            f"DeepSeek-V4.1 text transform currently supports plaintext pretraining data, got {data_type!r}"
        )

    data_transform = DeepseekV41TextTransform(
        tokenizer, max_seq_len, text_keys, drop_ragged_tail,
        sample_alignment_size=sample_alignment_size, model_config=model_config,
    )
    logger.debug(
        "Built DeepSeek-V4.1 text transform: alignment=%d", data_transform.sample_alignment_size,
    )
    return data_transform
