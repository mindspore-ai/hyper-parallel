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
"""Adapt an external Hulk2 offline packed-LMDB reader to HP's text data pipeline.

The reader owns tokenization, document packing and next-token labels. HP validates its
contract, preserves the source binary loss mask, and optionally pads one pack to a fixed
physical length. No model implementation or training loop is required to use the adapter.

See ``examples/data/hulk2_packed.yaml`` for a Dataset/DataLoader configuration fragment.
The essential source-mask options are::

    dataset:
      _target_: hyper_parallel.data.hulk2.build_dataset.build_hulk2_packed_dataset
      data_transform: null
      data_config:
        data_root: /path/to/packed_dataset
        split: bsz_1_seq_65536_global_shuf
        seq_length: 65536
        pad_to_length: 65536
        # Reader decoding vocabulary: the id space the pretokenized source was built with.
        # It is separate from the model embedding row count and must match the source.
        vocab_size: 131632
        pad_id: 0
        labels_are_shifted: true
        keep_loss_mask: true
        loss_mask_from_source: true
        create_attention_mask_in_dataloader: true
        loader_kwargs:
          # Reader-specific masking; shared geometry stays in data_config below.
          masked_label_ids: [0, 2, 26, 27, 28, 29]
          masked_token_ids: []

The standalone reader fixes ``PAD=0`` and ``EOD=2`` internally (EOD is not an adapter
option), so the reader's own padding and end-of-document rules stay authoritative.

Use ``Hulk2PackedCollator`` with micro-batch size 1 and the existing
``TextParallelBatch(source_type="packed_text")``. For compressed attention, supply
``PackedAttentionRuntime`` or a boundary-aware model-owned runtime adapter. The attention
implementation must consume global document boundaries. The standard runtime rebuilds
positions starting at zero in each document; supplied reader positions are checked against
that convention. Dense attention is also available through the standard runtime, but can
allocate a quadratic mask for long packs.

The external reader is optional and is not vendored. Configure ``loader_target`` as
``module.Reader`` or ``module:Reader``; the default is
``offline_dataset.OfflinePretrainDataset``. Install that reader and its dependencies
(including lmdb/omegaconf for the standalone reader), or place its source on ``PYTHONPATH``.
This module does not edit ``sys.path`` or add package dependencies during import.

Required reader fields are integer ``tokens``/``labels``/``cu_seqlens``/
``cu_seqlens_padded`` and binary ``loss_mask``. Labels are already next-token aligned;
HP never shifts them again. ``cu_seqlens`` and ``cu_seqlens_padded`` must be equal,
leading-zero, strictly increasing and end at the raw token count. Optional scalar
``length``/``max_seqlen`` and per-document ``position_ids`` are cross-checked. Source
arrays stay unchanged; invalid vocabulary IDs are rejected rather than rewritten.

``vocab_size`` describes the **reader's** decoding vocabulary, not the model embedding
table: the two are configured independently, and ids outside the reader vocabulary are
rejected rather than rewritten. Every batch also carries ``real_query_length`` (raw physical
rows of the pack) for the runtime adapter; it is not the loss-mask total.

``loader_kwargs`` forwards reader-specific options, not shared ``seq_length``/
``vocab_size``/``pad_id``/``source_root`` settings. Put shared settings in ``data_config``
so reader and adapter cannot silently use different token/mask conventions. Physical
length is ``pad_to_length`` or the raw length rounded up to ``align_to``. Padding becomes
an independent trailing segment with ignored labels and zero loss mask; truncation is
never performed. Use ``keep_loss_mask=True`` and ``loss_mask_from_source=True`` together;
without the runtime opt-in, existing text datasets retain their legacy derived masks.

CPU unit tests run without the external reader. Opt-in real-reader integration uses
``HP_HULK2_TEST_DATA_ROOT`` and ``HP_HULK2_TEST_SOURCE_ROOT`` (when remapping sources).
It checks the reader, DataLoader, HP's DP sampler and CP1/2/8 batch slicing without model
construction, distributed initialization, NPU/GPU allocation or model training.
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any, Mapping

from hyper_parallel.data.hulk2.hulk2_dataset import Hulk2PackedDataset

logger = logging.getLogger(__name__)

DEFAULT_LOADER_TARGET = "offline_dataset.OfflinePretrainDataset"
REQUIRED_OPTIONS = ("data_root", "split", "seq_length", "vocab_size")

__all__ = [
    "DEFAULT_LOADER_TARGET",
    "Hulk2PackedCollator",
    "build_hulk2_packed_dataset",
    "collate_hulk2_packed",
]


def build_hulk2_packed_dataset(
        *,
        data_config: Mapping[str, Any] | None = None,
        data_path: Any = None,
        transform: Any = None,
        tokenizer: Any = None,
        mesh_context: Any = None,
        training_config: Any = None,
        sampler_type: str = "single",
        dataloader_context: Any = None,
        **overrides: Any,
) -> Hulk2PackedDataset:
    """Build the packed-text dataset over an external offline reader.

    Args:
        data_config: Dataset options; the Trainer passes the ``dataset.data_config`` mapping.
        data_path: Overrides ``data_config["data_root"]`` when given.
        transform: Must stay ``None``. A packed source is already tokenized, so a configured
            Omni transform means the recipe is mis-wired and is rejected instead of ignored.
        tokenizer: Accepted for the Trainer builder signature; unused by a packed source.
        mesh_context: Accepted for the Trainer builder signature; unused while building.
        training_config: Accepted for the Trainer builder signature; unused.
        sampler_type: Accepted for the Trainer builder signature; stale sampler choices are
            rejected by the Trainer, not here.
        dataloader_context: Accepted for the Trainer builder signature; the DataLoader owns it.
        **overrides: Recipe keys passed directly (``seq_length``/``split``/``source_root``…),
            merged over ``data_config``.

    Returns:
        A :class:`Hulk2PackedDataset` over the selected split.

    Raises:
        ValueError: When a required option is missing, the transform is not ``None``, the
            configured split/manifest does not exist, or the external reader cannot be
            imported or built.
    """
    del tokenizer, mesh_context, training_config, sampler_type, dataloader_context
    if transform is not None:
        raise ValueError(
            "build_hulk2_packed_dataset does not accept a data transform: the packed source is "
            f"already tokenized, got transform={type(transform).__name__}"
        )

    config = dict(data_config or {})
    config.update(overrides)
    root = _resolve_root(config, data_path)
    for option in REQUIRED_OPTIONS[1:]:
        if option not in config or config[option] is None:
            raise ValueError(f"packed dataset requires dataset.data_config.{option}")

    split = str(config["split"])
    seq_length = _positive_int(config["seq_length"], "seq_length")
    vocab_size = _positive_int(config["vocab_size"], "vocab_size")
    manifest = root / str(config.get("manifest_name", "train.json"))
    batches_dir = root / split
    if not manifest.is_file():
        raise ValueError(f"packed manifest not found: {manifest}")
    if not batches_dir.is_dir():
        raise ValueError(f"packed split directory not found: {batches_dir}")

    loader_target = str(config.get("loader_target", DEFAULT_LOADER_TARGET))
    loader_cls = _resolve_loader(loader_target)
    loader_kwargs = dict(config.get("loader_kwargs") or {})
    reserved = {"seq_length", "vocab_size", "pad_id", "source_root"}.intersection(loader_kwargs)
    if reserved:
        raise ValueError(
            f"loader_kwargs cannot override {sorted(reserved)}; configure these fields in "
            "dataset.data_config so the reader and adapter agree"
        )
    loader_kwargs.update(
        seq_length=seq_length, vocab_size=vocab_size,
        pad_id=_non_negative_int(config.get("pad_id", 0), "pad_id"),
    )
    source_root = config.get("source_root")
    if source_root is not None:
        loader_kwargs.setdefault("source_root", str(source_root))
    try:
        reader = loader_cls(str(manifest), str(batches_dir), **loader_kwargs)
    except TypeError as exc:
        raise ValueError(
            f"cannot build {loader_target} with {sorted(loader_kwargs)}; "
            "pass the reader-specific arguments through dataset.data_config.loader_kwargs"
        ) from exc

    pad_to_length = config.get("pad_to_length")
    if pad_to_length is not None:
        pad_to_length = _positive_int(pad_to_length, "pad_to_length")
        if pad_to_length < seq_length:
            raise ValueError(
                f"pad_to_length {pad_to_length} must be >= seq_length {seq_length}; a packed "
                "sequence cannot be truncated"
            )
    dataset = Hulk2PackedDataset(
        reader,
        vocab_size=vocab_size,
        pad_id=_non_negative_int(config.get("pad_id", 0), "pad_id"),
        pad_to_length=pad_to_length,
        align_to=_positive_int(config.get("align_to", 1), "align_to"),
        keep_loss_mask=bool(config.get("keep_loss_mask", True)),
        validate=bool(config.get("validate", True)),
        reject_oov=bool(config.get("reject_oov", True)),
    )
    logger.info(
        "[hulk2] packed dataset ready root=%s split=%s samples=%d seq=%d pad_to=%s vocab=%d loader=%s",
        root, split, len(dataset), seq_length, pad_to_length, vocab_size, loader_target,
    )
    return dataset


def _resolve_root(config: Mapping[str, Any], data_path: Any) -> Path:
    """Return the dataset root from the explicit argument or the recipe option."""
    value = data_path if data_path is not None else config.get("data_root")
    if value is None:
        raise ValueError("packed dataset requires dataset.data_config.data_root (or data_path)")
    root = Path(str(value))
    if not root.is_dir():
        raise ValueError(f"packed dataset root not found: {root}")
    return root


def _resolve_loader(loader_target: str) -> Any:
    """Import the external reader class named by ``loader_target``.

    Args:
        loader_target: ``module.Attribute`` (or ``module:Attribute``) of the reader class.

    Returns:
        The reader class.

    Raises:
        ValueError: When the target is malformed, its module (or its third-party dependency)
            cannot be imported, or the attribute is missing.
    """
    module_name, separator, attribute = loader_target.partition(":")
    if not separator:
        module_name, _, attribute = loader_target.rpartition(".")
    if not module_name or not attribute:
        raise ValueError(f"loader_target must look like 'module.Reader' or 'module:Reader', got {loader_target!r}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        missing = getattr(exc, "name", None) or module_name
        raise ValueError(
            f"cannot import packed reader module {module_name!r} (missing {missing!r}). "
            "Install the reader (and its lmdb/omegaconf dependencies) or add its source "
            "directory to PYTHONPATH; this builder does not modify sys.path"
        ) from exc
    reader = getattr(module, attribute, None)
    if reader is None:
        raise ValueError(f"module {module_name!r} does not define {attribute!r} (loader_target={loader_target!r})")
    return reader


def _positive_int(value: Any, name: str) -> int:
    """Return ``value`` as a strictly positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    """Return ``value`` as a non-negative integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def collate_hulk2_packed(samples: list[Any]) -> Any:
    """Return the single packed sample unchanged.

    Args:
        samples: One-element list produced by the DataLoader for a packed source.

    Returns:
        The packed batch mapping.

    Raises:
        ValueError: When the micro-batch holds more than one packed sample.
    """
    if len(samples) != 1:
        raise ValueError(f"packed hulk2 source requires micro-batch 1 per pack, got {len(samples)} samples")
    return samples[0]


class Hulk2PackedCollator:
    """Collate callable resolved by the Trainer without construction arguments."""

    def __call__(self, samples: list[Any]) -> Any:
        """Forward one already-packed sample to the batch runtime."""
        return collate_hulk2_packed(samples)
