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
"""Encode V4.1 samples and prepare packed text and image inputs for eager and graph execution."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import lcm
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch._dynamo import mark_dynamic
from transformers import AutoTokenizer

from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressed_sparse_attention2 import (
    CompressedSparseAttention2Module,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    GraphPackedSequence,
    SharedCompressedPackedSequence,
)
from hyper_parallel.components.ops import ops
from hyper_parallel.components.ops.impl.dsa.indexer import DSA_INDEXER
from hyper_parallel.components.ops.impl.dsa.indexer_kl import DSA_INDEXER_KL
from hyper_parallel.components.ops.impl.dsa.sparse_attention import DSA_COMPRESSED_BANKS
from hyper_parallel.components.ops.registry import builtin_registry
from hyper_parallel.data.batching.packing import sample_valid_mask
from hyper_parallel.data.batching.runtime_input import (
    IndexedBoundaryResolver,
    RuntimeInputAdapter,
    RuntimeInputContext,
)
from hyper_parallel.data.constants import IGNORE_INDEX, ONLINE_SOURCE_PATH_KEY
from hyper_parallel.data.dataset_logging import get_dataset_logger
from hyper_parallel.data.omni.omni_transform import OmniDataTransform, build_labels_from_supervised_start
from hyper_parallel.data.online.format import (
    convert_interleaved_to_content,
    convert_sharegpt_to_messages,
    normalize_chat_media_fields,
    resolve_media_path,
)
from hyper_parallel.models.deepseek_v41.data.encoding import encode_messages
from hyper_parallel.models.deepseek_v41.data.image_processor import (
    IMAGE,
    IMAGE_FIELDS,
    IMAGE_NEW_LINE,
    TEXT,
    ImageInput,
    build_image_layout,
    prepare_image_input,
    prepare_vl_inputs as prepare_native_vl_inputs,
)

if TYPE_CHECKING:
    from hyper_parallel.models.build_options import CompileConfig

logger = get_dataset_logger("hyper_parallel.data.deepseek_v41")


@dataclass(frozen=True)
class DeepseekV41Processor:
    """Expose model arguments and the official DeepSeek preprocessing APIs."""

    chat_template = staticmethod(encode_messages)
    image_processor = staticmethod(prepare_native_vl_inputs)

    tokenizer: Any
    vision_n_layers: int
    vision_patch_size: int
    vision_max_wh_ratio: int | None
    vision_min_pixels: int
    vision_downsample_ratio: int
    vision_max_n_token: int
    image_token_id: int

    @property
    def vision_enabled(self) -> bool:
        """Return whether the official DeepSeek configuration enables vision."""
        vision_enabled = self.vision_n_layers > 0
        return vision_enabled


def build_deepseek_v41_processor(
        *,
        config_path: str | None = None,
        pretrained_model_name_or_path: str | None = None,
) -> DeepseekV41Processor:
    """Build native tokenizer, chat template, and image-processing settings.

    Args:
        config_path: Local DeepSeek-V4.1 model directory containing the
            official ``inference/config.json``.
        pretrained_model_name_or_path: Alias for ``config_path`` used by
            generic model-asset configurations.

    Returns:
        Processor consumed by ``DeepseekV41OmniTransform``.

    Raises:
        ValueError: If the model path or its DeepSeek-V4.1 configuration is invalid.
    """
    configured_path = config_path or pretrained_model_name_or_path
    if configured_path is None:
        raise ValueError(
            "build_deepseek_v41_processor requires config_path or "
            "pretrained_model_name_or_path"
        )

    model_path = Path(configured_path).expanduser().resolve()
    config_file = model_path / "inference" / "config.json"
    if not config_file.is_file():
        raise ValueError(f"DeepSeek-V4.1 inference config is missing: {config_file}")

    inference_config = json.loads(config_file.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    processor = DeepseekV41Processor(
        tokenizer=tokenizer,
        vision_n_layers=int(inference_config["vision_n_layers"]),
        vision_patch_size=int(inference_config["vision_patch_size"]),
        vision_max_wh_ratio=inference_config.get("vision_max_wh_ratio"),
        vision_min_pixels=int(inference_config["vision_min_pixels"]),
        vision_downsample_ratio=int(inference_config["vision_downsample_ratio"]),
        vision_max_n_token=int(inference_config["vision_max_n_token"]),
        image_token_id=int(inference_config["image_token_id"]),
    )
    return processor


class _DeepseekV41OmniTransformBase(OmniDataTransform):
    """Share native image metadata and sample assembly across training modes."""

    def __init__(
            self,
            processor: DeepseekV41Processor,
            *,
            max_seq_len: int,
            training_mode: str = "sft",
            sample_alignment_size: int = 1,
    ) -> None:
        """Bind the native processor to the generic Omni lifecycle."""

        if not isinstance(processor, DeepseekV41Processor):
            raise TypeError("DeepSeek-V4.1 transforms require DeepseekV41Processor")

        if (isinstance(sample_alignment_size, bool) or not isinstance(sample_alignment_size, int)
                or sample_alignment_size <= 0):
            raise ValueError("sample_alignment_size must be a positive integer")

        self.sample_alignment_size = sample_alignment_size
        super().__init__(
            max_seq_len=max_seq_len,
            processor=processor,
            training_mode=training_mode,
        )

    def _align_sample(self, sample: dict[str, Any]) -> dict[str, Any] | None:
        """Align samples before selection so packing costs and image offsets include padding."""
        sequence_length = sample["input_ids"].numel()
        pad_length = (-sequence_length) % self.sample_alignment_size
        if not pad_length:
            return sample

        if sequence_length + pad_length > self.max_seq_len:
            logger.warning(
                "Skipping DeepSeek-V4.1 sample: aligned_length=%d exceeds max_seq_len=%d",
                sequence_length + pad_length, self.max_seq_len,
            )
            return None

        pad_token_id = getattr(self.processor.tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = self.processor.tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("Sample alignment requires a tokenizer pad_token_id or eos_token_id")

        sample["token_valid_mask"] = torch.nn.functional.pad(sample_valid_mask(sample), (0, pad_length), value=False)
        for field, pad_value in (("input_ids", pad_token_id), ("labels", IGNORE_INDEX), ("token_types", TEXT)):
            sample[field] = torch.nn.functional.pad(sample[field], (0, pad_length), value=pad_value)
        return sample

    def encode_batch(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Convert packing metadata into the V4.1 model batch contract.

        Args:
            batch: Packed token fields and optional image metadata.
        """
        encoded_batch = dict(batch)

        if "pixel_values" not in encoded_batch:
            return encoded_batch

        required_fields = (
            "image_patch_lengths",
            "image_vit_grid_hw",
            "image_llm_grid_hw",
            "image_token_starts",
        )
        missing_fields = []
        for field in required_fields:
            if field not in encoded_batch:
                missing_fields.append(field)

        if missing_fields:
            raise ValueError(
                "DeepSeek-V4.1 image batch is missing fields: "
                + ", ".join(missing_fields)
            )

        patch_lengths = encoded_batch.pop("image_patch_lengths")

        # [images] belongs to one packed row; [batch, images] retains its row ownership.
        if patch_lengths.ndim == 1:
            image_batch_indices = encoded_batch.get("image_batch_indices")

            if image_batch_indices is None:
                image_batch_indices = patch_lengths.new_zeros(patch_lengths.numel())
        elif patch_lengths.ndim == 2:
            batch_size, images_per_batch = patch_lengths.shape
            image_batch_indices = torch.arange(
                batch_size, dtype=patch_lengths.dtype, device=patch_lengths.device,
            ).repeat_interleave(images_per_batch)
        else:
            raise ValueError("image_patch_lengths must have shape [images] or [batch, images]")

        flat_patch_lengths = patch_lengths.reshape(-1)
        zero = flat_patch_lengths.new_zeros(1)
        encoded_batch["image_patch_offsets"] = torch.cat(
            (zero, flat_patch_lengths.cumsum(dim=0))
        )
        encoded_batch["image_batch_indices"] = image_batch_indices
        encoded_batch["image_vit_grid_hw"] = encoded_batch["image_vit_grid_hw"].reshape(-1, 2)
        encoded_batch["image_llm_grid_hw"] = encoded_batch["image_llm_grid_hw"].reshape(-1, 2)
        encoded_batch["image_token_starts"] = encoded_batch["image_token_starts"].reshape(-1)

        if logger.isEnabledFor(logging.DEBUG) and encoded_batch["input_ids"].device.type == "cpu":
            starts = encoded_batch["image_token_starts"].tolist()
            grids = encoded_batch["image_llm_grid_hw"].tolist()
            # Native image spans contain start/end tokens and one newline per grid row.
            ends = [start + height * (width + 1) + 2 for start, (height, width) in zip(starts, grids)]
            rows = image_batch_indices.tolist()
            sequence_length = encoded_batch["input_ids"].shape[-1]
            offsets = encoded_batch["image_patch_offsets"].tolist()
            valid_spans = (len(starts) == len(grids) == len(rows)
                           and all(0 <= start < end <= sequence_length for start, end in zip(starts, ends))
                           and all(0 <= row < encoded_batch["input_ids"].shape[0] for row in rows))
            valid_patches = (all(length > 0 for length in flat_patch_lengths.tolist())
                             and offsets[-1] == encoded_batch["pixel_values"].shape[0])
            logger.debug(
                "DeepSeek image batch: rows=%s token_starts=%s token_ends=%s llm_grids=%s "
                "patch_offsets=%s pixel_shape=%s valid_spans=%s valid_patches=%s",
                rows, starts, ends, grids, offsets, tuple(encoded_batch["pixel_values"].shape),
                valid_spans, valid_patches, enabled=True,
            )

            if not valid_spans or not valid_patches:
                logger.warning("DeepSeek image batch has inconsistent token spans or patch metadata")

        return encoded_batch

    @staticmethod
    def _build_image_fields(
            image_inputs: Sequence[ImageInput],
    ) -> dict[str, torch.Tensor]:
        """Flatten official ImageInput objects into packing-ready tensors."""
        if not image_inputs:
            image_fields = {}
            return image_fields

        patches = []
        patch_lengths = []
        vit_grid_hw = []
        llm_grid_hw = []
        token_starts = []
        for image_input in image_inputs:
            if not isinstance(image_input, ImageInput):
                raise TypeError("DeepSeek-V4.1 image_processor must return ImageInput objects")

            patches.append(image_input.patches)
            patch_lengths.append(image_input.patches.shape[0])
            vit_grid_hw.append((image_input.n_vit_h, image_input.n_vit_w))
            grid_height = int((image_input.types == IMAGE_NEW_LINE).sum())
            image_token_count = int((image_input.types == IMAGE).sum())
            if grid_height <= 0 or image_token_count % grid_height != 0:
                raise ValueError("DeepSeek-V4.1 image token types do not describe a rectangular grid")

            grid_width = image_token_count // grid_height
            llm_grid_hw.append((grid_height, grid_width))
            token_starts.append(image_input.start)

        image_fields = {
            "pixel_values": torch.cat(patches, dim=0),
            "image_patch_lengths": torch.tensor(patch_lengths, dtype=torch.long),
            "image_vit_grid_hw": torch.tensor(vit_grid_hw, dtype=torch.long),
            "image_llm_grid_hw": torch.tensor(llm_grid_hw, dtype=torch.long),
            "image_token_starts": torch.tensor(token_starts, dtype=torch.long),
        }
        return image_fields


class DeepseekV41SFTTransform(_DeepseekV41OmniTransformBase):
    """Encode OpenAI-style image conversations for DeepSeek-V4.1 SFT."""

    def __init__(
            self,
            processor: DeepseekV41Processor,
            *,
            max_seq_len: int,
            thinking_mode: str = "chat",
            drop_thinking: bool = True,
            sample_format: str = "messages",
            sample_alignment_size: int = 1,
    ) -> None:
        """Bind the existing SFT template and supervision policy."""
        super().__init__(processor, max_seq_len=max_seq_len, sample_alignment_size=sample_alignment_size)
        self.thinking_mode = thinking_mode
        self.drop_thinking = drop_thinking

        if sample_format not in ("messages", "openai", "hf", "sharegpt"):
            raise ValueError(f"Unsupported DeepSeek-V4.1 SFT sample format: {sample_format!r}")

        self.sample_format = sample_format

    def is_valid_sample(self, sample: Mapping[str, Any]) -> bool:
        """Filter the configured messages or ShareGPT conversations column.

        Args:
            sample: Raw conversation record in the configured format.
        """
        message_key = "conversations" if self.sample_format == "sharegpt" else "messages"
        messages = sample.get(message_key)
        if not isinstance(messages, list):
            raise ValueError(f"DeepSeek-V4.1 {self.sample_format} sample requires a {message_key} list")

        valid_sample = bool(messages)
        return valid_sample

    def encode_sample(self, sample: dict[str, Any]) -> dict[str, Any] | None:
        """Encode native image conversations and supervise the final assistant reply.

        Args:
            sample: Raw conversation record, optionally containing images.

        Example:
            Input: {"messages": [{"role": "user", "content": "Hi"},
                                 {"role": "assistant", "content": "Hello"}]}
            Output: native input_ids, token_types, labels, and optional image fields.
            Labels mask the prompt/media and supervise the final reply and ending.
        """
        if self.sample_format == "sharegpt":
            messages = convert_sharegpt_to_messages(sample)
        else:
            messages = normalize_chat_media_fields(sample)
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            raise ValueError("DeepSeek-V4.1 SFT sample must end with a final assistant message")

        prompt, media = self.processor.chat_template(
            messages, thinking_mode=self.thinking_mode, drop_thinking=self.drop_thinking,
            return_multi_modal_data=True,
        )
        input_ids, token_types, image_inputs = self.processor.image_processor(
            prompt, media["images"], self.processor.tokenizer, self.processor,
        )
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        token_types = torch.tensor(token_types, dtype=torch.long)
        if input_ids.numel() > self.max_seq_len:
            logger.warning(
                "Skipping overlong DeepSeek-V4.1 SFT sample: expanded_length=%d exceeds max_seq_len=%d",
                input_ids.numel(), self.max_seq_len,
            )
            return None

        image_fields = self._build_image_fields([] if image_inputs is None else image_inputs)
        prompt, _ = self.processor.chat_template(
            list(messages[:-1]),
            thinking_mode=self.thinking_mode,
            drop_thinking=self.drop_thinking,
            return_multi_modal_data=True,
        )
        prompt_tokens = self.processor.tokenizer.encode(prompt)
        placeholder_count = sum(token == self.processor.image_token_id for token in prompt_tokens)
        image_grids = image_fields.get("image_llm_grid_hw", ())
        if placeholder_count > len(image_grids):
            raise ValueError("Assistant prefix contains more images than the encoded sample")

        assistant_start = len(prompt_tokens)
        # One image placeholder expands to BOS + h * (w patches + newline) + EOS.
        # A 2x2 grid occupies 8 tokens, so the reply starts 7 positions later.
        for height, width in image_grids[:placeholder_count]:
            assistant_start += int(height) * (int(width) + 1) + 1
        if not 0 <= assistant_start < input_ids.numel():
            raise ValueError("DeepSeek-V4.1 assistant response must contain at least one token")

        labels = build_labels_from_supervised_start(
            input_ids, assistant_start, media_mask=token_types != TEXT,
        )
        encoded_sample = {
            "input_ids": input_ids,
            "token_types": token_types,
            "labels": labels,
            **image_fields,
        }
        aligned_sample = self._align_sample(encoded_sample)
        return aligned_sample


class DeepseekV41PretrainTransform(_DeepseekV41OmniTransformBase):
    """Encode image-caption pairs or ordered interleaved text/images with native image spans."""

    def __init__(
            self, processor: DeepseekV41Processor, *, max_seq_len: int,
            sample_format: str = "image_caption",
            sample_alignment_size: int = 1,
    ) -> None:
        """Select native image-caption or interleaved pretraining explicitly."""
        super().__init__(
            processor, max_seq_len=max_seq_len, training_mode="pretrain", sample_alignment_size=sample_alignment_size,
        )

        if sample_format not in ("image_caption", "interleaved"):
            raise ValueError(f"Unsupported DeepSeek-V4.1 pretrain sample format: {sample_format!r}")

        self.sample_format = sample_format

    def is_valid_sample(self, sample: Mapping[str, Any]) -> bool:
        """Filter the explicitly selected image-caption or interleaved record schema.

        Args:
            sample: Raw image-caption or interleaved record.
        """
        if self.sample_format == "interleaved":
            texts, images = sample.get("texts"), sample.get("images")
            if not isinstance(texts, list) or not isinstance(images, list):
                raise ValueError("Interleaved pretraining requires texts/images lists")

            valid_sample = bool(texts and images)
            return valid_sample

        image, caption = sample.get("image"), sample.get("caption")
        if not isinstance(image, str) or not isinstance(caption, str):
            raise ValueError("Image-caption sample requires image and caption strings")

        valid_sample = bool(image.strip() and caption.strip())
        return valid_sample

    def encode_sample(self, sample: dict[str, Any]) -> dict[str, Any] | None:
        """Encode image-caption or interleaved pretraining without adding chat roles.

        Args:
            sample: Raw image-caption or interleaved record.

        Example:
            image-caption input: {"image": "cat.jpg", "caption": "A cat."}
            Interleaved input: {"texts": ["Look: ", None, "A cat."],
                                "images": [None, "cat.jpg", None]}
            Output: input_ids = [BOS, text/image spans in source order, EOS].
            Labels mask BOS and images, and supervise text plus EOS.
            Optional image-caption url can recover an unreadable local image.
        """
        if self.sample_format == "interleaved":
            blocks = convert_interleaved_to_content(sample)
        else:
            image, caption = sample.get("image"), sample.get("caption")
            if not isinstance(image, str) or not isinstance(caption, str):
                raise ValueError("Image-caption sample requires image and caption strings")

            if not image.strip() or not caption.strip():
                raise ValueError("Image-caption image and caption must be nonempty")

            source_path = sample.get(ONLINE_SOURCE_PATH_KEY)
            source_directory = os.path.dirname(os.path.abspath(source_path)) if source_path else os.getcwd()
            image_path = resolve_media_path(image, source_directory)
            blocks = [{"type": "image", "url": image_path}, {"type": "text", "text": caption}]
        tokenizer = self.processor.tokenizer
        bos_id, eos_id = tokenizer.bos_token_id, tokenizer.eos_token_id
        if bos_id is None or eos_id is None:
            raise ValueError("DeepSeek-V4.1 pretrain tokenizer requires BOS and EOS token IDs")

        # Validate text before image IO, including captions that tokenize to nothing.
        text_tokens = [tokenizer.encode(block["text"], add_special_tokens=False)
                       if block["type"] == "text" else [] for block in blocks]
        if not any(text_tokens):
            raise ValueError("DeepSeek-V4.1 pretrain caption/text must encode to at least one token")

        token_ids, token_type_ids = [bos_id], [TEXT]
        image_inputs = []
        for block, text_ids in zip(blocks, text_tokens):
            if block["type"] == "text":
                token_ids.extend(text_ids)
                token_type_ids.extend([TEXT] * len(text_ids))
                continue
            image_reference = block["url"]
            try:
                image_input = prepare_image_input({"url": image_reference}, self.processor, start=len(token_ids))
            except OSError as exc:
                original_url = sample.get("url") if self.sample_format == "image_caption" else None
                if not isinstance(original_url, str) or not original_url.startswith(("http://", "https://")):
                    raise

                logger.warning("Cannot load offline image %s; falling back to %s: %s",
                               image_reference, original_url, exc)
                image_input = prepare_image_input({"url": original_url}, self.processor, start=len(token_ids))
            image_inputs.append(image_input)
            token_ids.extend([self.processor.image_token_id] * image_input.types.numel())
            token_type_ids.extend(image_input.types.tolist())
        token_ids.append(eos_id)
        token_type_ids.append(TEXT)
        input_ids = torch.tensor(token_ids, dtype=torch.long)
        token_types = torch.tensor(token_type_ids, dtype=torch.long)
        if input_ids.numel() > self.max_seq_len:
            logger.warning(
                "Skipping overlong DeepSeek-V4.1 pretrain sample: expanded_length=%d exceeds max_seq_len=%d",
                input_ids.numel(), self.max_seq_len,
            )
            return None

        labels = build_labels_from_supervised_start(input_ids, 1, media_mask=token_types != TEXT)
        encoded_sample = {
            "input_ids": input_ids,
            "token_types": token_types,
            "labels": labels,
            **self._build_image_fields(image_inputs),
        }
        aligned_sample = self._align_sample(encoded_sample)
        return aligned_sample


def build_deepseek_v41_omni_transform(
        *,
        processor: DeepseekV41Processor,
        training_mode: str,
        max_seq_len: int,
        thinking_mode: str = "chat",
        drop_thinking: bool = True,
        sample_format: str | None = None,
        sample_alignment_size: int = 1,
) -> OmniDataTransform:
    """Select the native transform using the explicitly configured dataset.training_mode.

    Args:
        processor: Model-owned tokenizer and native image processor settings.
        training_mode: Required ``sft`` for conversations or ``pretrain`` for raw text/images.
        max_seq_len: Required maximum expanded sample length. Longer samples emit a warning
            and are skipped without truncating image spans.
        thinking_mode: SFT chat-template reasoning mode.
        drop_thinking: Whether the SFT template drops reasoning content.
        sample_format: messages/openai/hf/sharegpt for SFT, image_caption/interleaved for pretrain.
            None retains the existing messages (SFT) or image_caption (pretrain) default.
        sample_alignment_size: Pad each sample before packing to this multiple, with ignored labels.
            Defaults to 1: ordinary TopK supports natural document lengths without sample padding.
            Explicit candidate-pool configurations still require compression-aligned samples.
            Samples exceeding max_seq_len after padding are skipped.

    Returns:
        SFTTransform for final-reply supervision or PretrainTransform for image-caption/interleaved
        text supervision. Both produce unshifted labels for the existing Omni model loss.

    Raises:
        ValueError: If training_mode is neither ``sft`` nor ``pretrain``.
    """

    if training_mode == "pretrain":
        data_transform = DeepseekV41PretrainTransform(
            processor,
            max_seq_len=max_seq_len,
            sample_format="image_caption" if sample_format is None else sample_format,
            sample_alignment_size=sample_alignment_size,
        )
    elif training_mode == "sft":
        data_transform = DeepseekV41SFTTransform(
            processor,
            max_seq_len=max_seq_len,
            thinking_mode=thinking_mode,
            drop_thinking=drop_thinking,
            sample_format="messages" if sample_format is None else sample_format,
            sample_alignment_size=sample_alignment_size,
        )
    else:
        raise ValueError(f"Unsupported DeepSeek-V4.1 dataset training mode: {training_mode!r}")

    return data_transform


class DeepseekV41Runtime(RuntimeInputAdapter):
    """Build V4.1 packed attention and local image insertion inputs."""

    requires_flattened_packed_batch = True

    def __init__(
            self,
            *,
            include_position_ids: bool = True,
            include_image_sequence_start: bool = True,
            compress_ratios: "list[int] | None" = None,
    ) -> None:
        """Configure fields already supplied by the selected batch runtime.

        Args:
            include_position_ids: Build CP-global position IDs. Omni batches
                require this; ``TextParallelBatch`` already owns them.
            include_image_sequence_start: Build the local decoder image insertion
                offset. Text-only batches do not need this field.
            compress_ratios: Every active model compression ratio (for example
                ``[1, 2]``). The graph boundary prepares per-ratio compressed-key
                metadata and validates document alignment from this list; eager
                never reads it. The set must cover every nonzero
                ``v41_compress_ratios`` entry of the model configuration.
        """
        self.include_position_ids = include_position_ids
        self.include_image_sequence_start = include_image_sequence_start
        for ratio in compress_ratios or ():
            if isinstance(ratio, bool) or not isinstance(ratio, int):
                raise ValueError(f"compress_ratios entries must be ints, got {ratio!r}")
            if ratio < 0:
                raise ValueError(f"compress_ratios entries must be nonnegative, got {ratio}")
        self.compress_ratios = tuple(int(ratio) for ratio in compress_ratios or ())
        self._graph_document_block_ratios: tuple[int, ...] = ()
        self._kl_chunk_size = 0

    def prepare_packed_batch(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Translate row-local image coordinates into one global token stream."""
        prepared = dict(batch)
        indices = batch.get("image_batch_indices")
        starts = batch.get("image_token_starts")
        if indices is None and starts is None:
            return prepared
        if (not isinstance(indices, torch.Tensor) or not isinstance(starts, torch.Tensor)
                or indices.ndim != 1 or starts.shape != indices.shape
                or indices.dtype not in (torch.int32, torch.int64)
                or starts.dtype not in (torch.int32, torch.int64)):
            raise ValueError("image_batch_indices and image_token_starts must be matching 1D integer tensors")
        batch_size, sequence_length = batch["input_ids"].shape
        if torch.any((indices < 0) | (indices >= batch_size) | (starts < 0) | (starts >= sequence_length)):
            raise ValueError("Image coordinates must lie inside their original packed row")
        grid = batch.get("image_llm_grid_hw")
        if grid is not None:
            if grid.shape != (indices.numel(), 2):
                raise ValueError("image_llm_grid_hw must have one height/width pair per image")
            ends = starts + grid[:, 0] * (grid[:, 1] + 1) + 2
            if torch.any(ends > sequence_length):
                raise ValueError("An image token interval cannot cross its original packed row")
        prepared["image_token_starts"] = starts + indices * sequence_length
        prepared["image_batch_indices"] = torch.zeros_like(indices)
        return prepared

    def configure_graph_inputs(
            self,
            compile_config: CompileConfig,
            *,
            model: torch.nn.Module | None = None,
            batch_runtime: Any = None,
    ) -> None:
        """Select document blocks before capture, even when the first batch is aligned."""
        ratios = {ratio for ratio in self.compress_ratios if ratio > 1}
        supported = self._indexed_graph_block_ratios(model, batch_runtime) if compile_config.dynamic else set()
        self._graph_document_block_ratios = tuple(sorted(ratios & supported))
        self._kl_chunk_size = 0
        if compile_config.dynamic and model is not None:
            sizes = {m.indexer.query_chunk_size for m in model.modules()
                     if isinstance(m, CompressedSparseAttention2Module)
                     and getattr(m, "indexer", None) is not None and m.indexer.loss_coeff}
            if len(sizes) == 1:
                self._kl_chunk_size = sizes.pop()

    @staticmethod
    def _indexed_graph_block_ratios(model: torch.nn.Module | None, batch_runtime: Any) -> set[int]:
        """Find ratios whose active attention layers all support unaligned Indexed documents."""
        if model is None or not isinstance(getattr(batch_runtime, "boundary_resolver", None), IndexedBoundaryResolver):
            return set()
        if batch_runtime.parallel_context.cp_world_size != 1:
            return set()
        members = tuple(module for module in model.modules() if isinstance(module, CompressedSparseAttention2Module))
        # Dynamic document blocks require the native CSA2 path. Resolve auto without recording a kernel call.
        selections = ops.get_backends()
        unsupported = {module.compress_ratio for module in members if module.candidate_source_layer_idx is not None}
        for device in {module.sinks.device for module in members}:
            for spec in (DSA_COMPRESSED_BANKS, DSA_INDEXER, DSA_INDEXER_KL):
                backend = selections.get(spec.config_key, "auto")
                if backend == "auto":
                    backend, _ = builtin_registry.resolve(spec, backend, device)
                if backend != "native":
                    unsupported.update(module.compress_ratio for module in members if module.sinks.device == device)
                    break
        return {module.compress_ratio for module in members} - unsupported

    def prepare_graph_inputs(self, model_inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Build an isolated packing representation with compressed-key metadata.

        This seam is the graph-mode twin of eager's in-forward preparation: the
        per-ratio compressed-key minima are rebuilt from every batch's real
        boundaries here, outside capture, and enter the graph as pytree tensors
        that the in-graph attention consumes exactly like eager does.

        Eager FSDP also rebuilds pytrees, so its inputs must retain real document
        boundaries. Only the compiler receives this prepared metadata copy.
        """
        inputs = dict(model_inputs)
        if inputs.get("encoder_parallel_plan") is not None:
            raise ValueError("Graph images do not support encoder parallelism")
        if inputs.get("pixel_values") is not None:
            if inputs.get("image_layout") is None:
                raise ValueError("Graph images require a complete decoder sequence and prepared image layout")
            for key in IMAGE_FIELDS:
                inputs.pop(key, None)
        packed = self._prepare_graph_packing(inputs)
        tokens = inputs["input_ids"]
        dims = getattr(tokens, "_dynamo_dynamic_indices", ())
        dynamic_sequence = 1 in dims or 1 - tokens.ndim in dims
        packed.prepare_graph_packing_geometry(
            tokens.device, document_block_ratios=self._graph_document_block_ratios, dynamic_sequence=dynamic_sequence,
        )
        if dynamic_sequence:
            # Model-side targets and auxiliary masks share the local sequence length with input_ids.
            for name in (
                "position_ids", "labels", "shift_labels", "chunk_loss_targets", "chunk_loss_mask",
                "kl_token_valid_mask", "router_token_mask",
            ):
                tensor = inputs.get(name)
                if isinstance(tensor, torch.Tensor) and tensor.ndim == 2:
                    mark_dynamic(tensor, 1)
        inputs["packed_seq_params"] = packed
        if self._kl_chunk_size and "kl_token_valid_mask" in inputs:
            inputs["kl_query_indices"] = self._kl_query_indices(inputs["kl_token_valid_mask"][0])
        return inputs

    def _prepare_graph_packing(self, inputs: Mapping[str, Any]) -> GraphPackedSequence:
        """Prepare document boundaries for the graph without touching the eager representation."""
        source = inputs["packed_seq_params"]
        device = inputs["input_ids"].device
        packed = GraphPackedSequence(
            source.cu_seq_lens, source.local_query_start,
            source.local_query_length, source.global_sequence_length,
        )
        ratios = tuple(sorted({ratio for ratio in self.compress_ratios if ratio > 0}))
        packed = packed.prepare(device, ratios)
        aligned_ratios = tuple(ratio for ratio in ratios if ratio not in self._graph_document_block_ratios)
        alignment = lcm(*aligned_ratios) if aligned_ratios else 0
        if alignment > 1:
            boundaries = packed.document_boundaries()
            misaligned = [boundary for boundary in boundaries if boundary % alignment]
            if misaligned:
                # A multiple of the block size across all rows can hide an odd fixed row.
                row_length = source.global_sequence_length // source.logical_batch_size
                hint = "For online text"
                if row_length % alignment:
                    compatible = row_length + (-row_length) % alignment
                    hint = (
                        f"The packed row length {row_length} is incompatible with alignment {alignment}."
                        f" For fixed padding set dataset.data_config.max_seq_len: {compatible}."
                        " For document alignment"
                    )
                raise ValueError(
                    "graph-mode DSA compression requires every packed document boundary "
                    f"to be a multiple of {alignment} (lcm of compress ratios {list(aligned_ratios)}); "
                    f"misaligned boundaries: {misaligned[:8]}. {hint} set "
                    f"dataset.data_transform.sample_alignment_size: {alignment} in YAML "
                    "to align each document before packing."
                )
        object.__setattr__(packed, "_packing_alignment", alignment)  # pylint: disable=protected-access
        return packed

    def _kl_query_indices(self, mask: torch.Tensor) -> torch.Tensor:
        """Pack valid Indexer rows before tracing, keeping the captured number of KL chunks."""
        rows = mask.nonzero().flatten()
        # Each KL chunk is unrolled in FX. Retain just enough masked rows on
        # short packs to keep the final chunk present and its size symbolic.
        size = mask.numel()
        minimum = min(size, (size - 1) // self._kl_chunk_size * self._kl_chunk_size + 2)
        if rows.numel() < minimum:
            padding = (~mask).nonzero().flatten()[:minimum - rows.numel()]
            rows = torch.cat((rows, padding))
        mark_dynamic(rows, 0)
        return rows

    @staticmethod
    def _image_start(context, cp_start, local_sequence_length):
        """Locate the local image interval after independent CP and sequence-parallel splits."""
        if not context.options.get("sequence_parallel", False):
            return cp_start
        tp_size = context.parallel_sizes.get("tp", 1)
        if local_sequence_length % tp_size:
            raise ValueError("CP-local image sequence must divide evenly across sequence-parallel TP ranks")
        return cp_start + context.parallel_ranks.get("tp", 0) * (local_sequence_length // tp_size)

    @staticmethod
    def _auxiliary_masks(batch, local_input_shape):
        """Share the physical mask across both auxiliary losses independently of CE supervision."""
        if "token_valid_mask" not in batch:
            return {}
        mask = batch["token_valid_mask"]
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != tuple(local_input_shape):
            raise ValueError("token_valid_mask must be a bool tensor matching the CP-local input_ids")
        return {"kl_token_valid_mask": mask, "router_token_mask": mask}

    def runtime_input_fields(self) -> tuple[str, ...]:
        """Declare the stable set of model inputs produced by this instance."""
        fields = ["packed_seq_params", "image_layout", "kl_token_valid_mask", "router_token_mask"]
        if self.include_position_ids:
            fields.append("position_ids")
        if self.include_image_sequence_start:
            fields.append("image_sequence_start")
        return tuple(fields)

    def build_runtime_inputs(
            self,
            *,
            batch: Mapping[str, Any],
            context: RuntimeInputContext,
    ) -> Mapping[str, Any]:
        """Build packed attention metadata and Omni image coordinates."""
        local_input_shape = context.local_input_shape
        if len(local_input_shape) != 2 or int(local_input_shape[0]) != 1:
            raise ValueError(
                "DeepSeek-V4.1 compact packing requires local input shape [1, sequence], "
                f"got {tuple(local_input_shape)}"
            )
        if "cu_seq_lens" not in batch:
            raise ValueError("DeepSeek-V4.1 batching requires packed cu_seq_lens")

        local_sequence_length = int(local_input_shape[1])
        cp_rank = context.parallel_ranks.get("cp", 0)
        cp_size = context.parallel_sizes.get("cp", 1)
        runtime_inputs = {
            "packed_seq_params": SharedCompressedPackedSequence(
                cu_seq_lens=batch["cu_seq_lens"],
                local_query_start=cp_rank * local_sequence_length,
                local_query_length=local_sequence_length,
                global_sequence_length=cp_size * local_sequence_length,
                logical_batch_size=batch.get("logical_batch_size", 1),
            )
        }
        runtime_inputs.update(self._auxiliary_masks(batch, local_input_shape))
        cp_start = runtime_inputs["packed_seq_params"].local_query_start
        if self.include_position_ids:
            input_ids = batch["input_ids"]
            position_ids = torch.arange(
                cp_start,
                cp_start + local_sequence_length,
                device=input_ids.device,
                dtype=torch.long,
            ).unsqueeze(0)
            logical_batch_size = batch.get("logical_batch_size", 1)
            if logical_batch_size > 1:
                global_length = cp_size * local_sequence_length
                if global_length % logical_batch_size:
                    raise ValueError("Flattened input must retain equal original row lengths")
                position_ids = position_ids.remainder(global_length // logical_batch_size)
            runtime_inputs["position_ids"] = position_ids
        if self.include_image_sequence_start:
            runtime_inputs["image_sequence_start"] = self._image_start(context, cp_start, local_sequence_length)
        # Sharded decoder intervals and routed features acquire their local
        # coordinates at the merge boundary. MPipe still consumes the raw fields.
        sequence_sharded = context.options.get("sequence_parallel", False) and context.parallel_sizes.get("tp", 1) > 1
        pixels = batch.get("pixel_values")
        if pixels is not None and cp_size == 1 and not sequence_sharded:
            types = batch.get("token_types")
            if types is None or types.shape != batch["input_ids"].shape:
                raise ValueError("Image token_types must match the batched input_ids")
            runtime_inputs["image_layout"] = build_image_layout(
                types, pixels, *(batch.get(key) for key in IMAGE_FIELDS)
            )
        return runtime_inputs


__all__ = [
    "DeepseekV41Processor",
    "DeepseekV41Runtime",
    "DeepseekV41SFTTransform",
    "DeepseekV41PretrainTransform",
    "build_deepseek_v41_processor",
    "build_deepseek_v41_omni_transform",
]
