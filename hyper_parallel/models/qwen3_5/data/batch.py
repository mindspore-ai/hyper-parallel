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
"""Text and image-text batches for Qwen context-parallel training."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd, lcm
from typing import Any, Callable, Mapping, Sequence, cast

# This adapter implements the Torch-only Qwen Transformers training contract.
import torch
from torch.nn import functional

from hyper_parallel.data.batching.build_collate_fn import TextPackingCollator
from hyper_parallel.data.batching.get_batch import OmniParallelBatch, TextParallelBatch
from hyper_parallel.data.batching.runtime_input import RuntimeInputAdapter, RuntimeInputContext
from hyper_parallel.distributed.context_parallel.wrappers import (
    inner_wrapper,
    sdpa_hf_hybrid_cp_wrapper,
    sdpa_hf_ulysses_cp_wrapper,
)
from hyper_parallel.distributed.encoder_parallel.planning import DecoderSequenceLayout


@inner_wrapper
def qwen_hf_sdpa_cp_wrapper(
    target_module: Any, mesh: Any, tp_mesh: Any, cp_mesh: Any, ep_mesh: Any,
) -> Callable[..., Any]:
    """Wrap the HF full-attention forward for CP, honouring the two KV heads.

    Pure Ulysses needs the CP degree to divide every head count. Qwen3.5 keeps two
    KV heads, so CP=4 and above use Hybrid CP with the largest degree that still
    divides the KV heads.

    Args:
        target_module: HF attention module owning the intercepted SDPA call.
        mesh: Full device mesh.
        tp_mesh: Tensor-parallel mesh.
        cp_mesh: Context-parallel mesh.
        ep_mesh: Expert-parallel mesh.

    Returns:
        The replacement forward.
    """
    cp_size = cp_mesh.size()
    degree = gcd(cp_size, target_module.config.num_key_value_heads)
    if degree == cp_size:
        return sdpa_hf_ulysses_cp_wrapper(target_module, mesh, tp_mesh, cp_mesh, ep_mesh)
    return sdpa_hf_hybrid_cp_wrapper(target_module, mesh, tp_mesh, cp_mesh, ep_mesh, degree)


def tail_alignment(sequence_alignment: int, cp_size: int) -> int:
    """Return the global tail alignment for one CP size.

    Every CP rank must own whole 64-token GDN chunks, so the alignment is raised to
    ``64 * cp_size`` when the configured value is smaller.

    Args:
        sequence_alignment: Tail alignment requested by the recipe.
        cp_size: Context-parallel degree.

    Returns:
        The alignment to pad every conversation to.
    """
    if isinstance(sequence_alignment, bool) or not isinstance(sequence_alignment, int) or sequence_alignment <= 0:
        raise ValueError("sequence_alignment must be a positive integer")
    alignment = max(sequence_alignment, 64 * cp_size)
    if alignment % (64 * cp_size):
        raise ValueError("sequence_alignment must be divisible by 64 * cp_size")
    return alignment


class GDNCPDataCollator:
    """Right-pad independent conversations to whole GDN chunks on every CP rank.

    Each row is a separate causal stream with its own GDN state and convolution
    history. Right padding has ignored labels and follows all supervised tokens.
    """

    def __init__(self, mesh_context: Any | None = None, chunk_size: int = 64) -> None:
        """Configure global alignment from the CP degree and kernel chunk size."""
        cp_size = int(getattr(mesh_context, "cp_size", 1))
        tp_size = int(getattr(mesh_context, "tp_size", 1))
        if cp_size < 1 or chunk_size < 1:
            raise ValueError("cp_size and chunk_size must be positive")
        sp_size = tp_size if getattr(mesh_context, "sequence_parallel", False) else 1
        self.collator = TextPackingCollator(alignment_size=cp_size * lcm(chunk_size, sp_size))

    def __call__(self, model_samples: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
        """Keep each conversation in its own batch row with ignored tail labels."""
        rows = []
        for sample in model_samples:
            input_ids = sample["input_ids"]
            if input_ids.ndim != 1 or input_ids.numel() == 0:
                raise ValueError("GDN P2P requires nonempty one-dimensional input_ids")
            if sample["labels"].shape != input_ids.shape:
                raise ValueError("GDN P2P requires aligned input_ids and pre-shifted labels")
            boundaries = sample.get("cu_seq_lens")
            if boundaries is None:
                boundaries = input_ids.new_tensor([0, input_ids.numel()], dtype=torch.int32)
            if boundaries.numel() != 2:
                raise ValueError("GDN P2P requires one conversation per batch row")
            rows.append({**sample, "cu_seq_lens": boundaries})

        batch = dict(self.collator(rows))
        batch_size, row_length = batch["input_ids"].shape
        # Each padded row is one causal stream. Its tail has no supervised tokens.
        batch["cu_seq_lens"] = batch["cu_seq_lens"].new_tensor(range(0, (batch_size + 1) * row_length, row_length))
        return batch


class GDNCPParallelBatch(TextParallelBatch):
    """Use contiguous token shards and delegate causal masking to the CP wrapper.

    This pairs with GDNCPDataCollator. A mask dictionary bypasses HF's
    local-length mask construction so CP attention can apply global causality.
    Each right-padded row has its own GDN state.
    """

    def _build_runtime_inputs(self, parallel_batch: Mapping[str, Any]) -> dict[str, Any]:
        """Build the two HF Qwen3.5 layer-mask entries for independent rows."""
        if self.attention_runtime.mode != "dense" or not self.causal or self.sliding_window is not None:
            raise ValueError("GDN P2P batches require dense full causal attention without sliding_window")
        if parallel_batch["cu_seq_lens"].numel() != parallel_batch["input_ids"].shape[0] + 1:
            raise ValueError("GDN P2P batches require one conversation per row; use GDNCPDataCollator")
        if parallel_batch["input_ids"].shape[1] % 64:
            raise ValueError("GDN Triton CP requires local sequence length divisible by 64")
        return {"attention_mask": {"full_attention": None, "linear_attention": None}}


class QwenVLMDataCollator:
    """Collate independent processor outputs without packing images across rows."""

    def __init__(self, mesh_context: Any = None, max_seq_len: int | None = None, **kwargs: Any) -> None:
        """Store the maximum unpadded length accepted by the training recipe."""
        del mesh_context, kwargs
        self.max_seq_len = max_seq_len

    def __call__(self, samples: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        """Right-pad token fields and concatenate image data in sample order."""
        if not samples:
            raise ValueError("Expected at least one conversation")
        fields = {"input_ids": 0, "labels": -100, "attention_mask": 0}
        if any(sample.get("mm_token_type_ids") is not None for sample in samples):
            fields["mm_token_type_ids"] = 0
        rows = {key: [] for key in fields}
        pixels, grids = [], []
        for sample in samples:
            ids = self._sample_ids(sample)
            patches, grid = self._image_inputs(sample)
            if patches is not None:
                pixels.append(patches)
                grids.append(grid)
            for field in fields:
                rows[field].append(self._token_field(sample, field, ids, patches))
        batch = {key: torch.nn.utils.rnn.pad_sequence(values, batch_first=True, padding_value=fields[key])
                 for key, values in rows.items()}
        if pixels:
            batch.update(pixel_values=torch.cat(pixels), image_grid_thw=torch.cat(grids))
        return batch

    def _sample_ids(self, sample: Mapping[str, Any]) -> torch.Tensor:
        """Validate one conversation's IDs and video restrictions."""
        ids = sample["input_ids"]
        if ids.ndim not in (1, 2) or ids.numel() == 0 or ids.shape[-1] != ids.numel():
            raise ValueError("Each sample must contain one nonempty conversation")
        if self.max_seq_len is not None and ids.numel() > self.max_seq_len:
            raise ValueError("Conversation exceeds max_seq_len, refusing to truncate image spans")
        validate_row_boundaries(sample, ids.reshape(1, -1))
        if sample.get("pixel_values_videos") is not None or sample.get("video_grid_thw") is not None:
            raise NotImplementedError("Qwen VLM batches currently support images only")
        return ids

    @staticmethod
    def _image_inputs(sample: Mapping[str, Any]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Validate that image patches and their grids are supplied together."""
        patches, grid = sample.get("pixel_values"), sample.get("image_grid_thw")
        if (patches is None) != (grid is None):
            raise ValueError("Image patches and grids must be supplied together")
        return patches, grid

    @staticmethod
    def _token_field(sample: Mapping[str, Any], field: str, ids: torch.Tensor,
                     patches: torch.Tensor | None) -> torch.Tensor:
        """Resolve defaults for one token field and flatten it for padding."""
        value = sample.get(field)
        if value is None and field == "attention_mask":
            value = torch.ones_like(ids)
        if value is None and field == "mm_token_type_ids" and patches is None:
            value = torch.zeros_like(ids)
        if value is None or value.numel() != ids.numel():
            raise ValueError(f"Missing or misaligned token field: {field}")
        return value.reshape(-1)


def validate_row_boundaries(batch: Mapping[str, Any], ids: torch.Tensor) -> None:
    """Accept only one unbroken conversation per padded row."""
    boundaries = batch.get("cu_seq_lens")
    if boundaries is None:
        return
    offsets = boundaries.reshape(-1).tolist()
    if len(offsets) != ids.shape[0] + 1 or offsets[0] != 0:
        raise NotImplementedError("Qwen VLM does not support packed conversations")
    if any(offsets[i] != i * ids.shape[1] for i in range(1, ids.shape[0])) or not (
            (ids.shape[0] - 1) * ids.shape[1] < offsets[-1] <= ids.numel()):
        raise NotImplementedError("Qwen VLM requires independent conversation rows")


@dataclass(frozen=True)
class QwenVLMCPInputs:
    """Global sequence fields and the local next-token interval, independent of a model."""

    start: int
    stop: int
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    token_type_ids: torch.Tensor | None
    targets: torch.Tensor
    cp_size: int
    layout: DecoderSequenceLayout | None = None


class QwenVLMParallelBatch(OmniParallelBatch, RuntimeInputAdapter):
    """Retain global sequence metadata while slicing unpacked rows over CP.

    Each batch row is an independent right-padded conversation.
    Decoder attention/GDN may use Ulysses or KV all-gather/P2P respectively.
    CP=1 without SP retains native image insertion for the FSDP baseline.
    """

    def __init__(self, *, mesh_context: Any, device: Any, sequence_alignment: int = 128,
                 runtime_input_adapter: Any = None, **kwargs: Any) -> None:
        """Use the same global tail alignment for the baseline and CP comparisons."""
        if isinstance(sequence_alignment, bool) or not isinstance(sequence_alignment, int) or sequence_alignment <= 0:
            raise ValueError("sequence_alignment must be a positive integer")
        if sequence_alignment % (64 * mesh_context.cp_size):
            raise ValueError("sequence_alignment must be divisible by 64 * cp_size")
        self.mesh_context = mesh_context
        parts = mesh_context.tp_size if mesh_context.sequence_parallel else 1
        self.sequence_alignment = lcm(sequence_alignment, mesh_context.cp_size * parts)
        super().__init__(mesh_context=mesh_context, device=device,
                         runtime_input_adapter=runtime_input_adapter or self, **kwargs)

    def runtime_input_fields(self) -> tuple[str, ...]:
        """The batch prepares its geometry after the shared runtime hook."""
        return ()

    def build_runtime_inputs(self, *, batch: Mapping[str, Any], context: RuntimeInputContext) -> dict[str, Any]:
        """Keep the model-specific geometry owned by the batch adapter."""
        return {}

    def _pad(self, source: Mapping[str, Any]) -> dict[str, Any]:
        """Right-pad token fields together without truncating any image span."""
        batch = dict(source)
        ids = batch["input_ids"]
        if ids.ndim != 2 or not ids.numel() or batch["labels"].shape != ids.shape:
            raise ValueError("Qwen VLM requires nonempty [batch, sequence] IDs and aligned labels")
        validate_row_boundaries(batch, ids)
        if batch.get("mm_token_type_ids") is not None and batch["mm_token_type_ids"].shape != ids.shape:
            raise ValueError("Qwen VLM token types must match input_ids")
        mask = batch.get("attention_mask", torch.ones_like(ids))
        if mask.shape != ids.shape or not bool(mask[:, 0].all()):
            raise ValueError("Qwen VLM CP requires a nonempty conversation without left padding")
        valid = mask.bool()
        if bool((valid[:, 1:] & ~valid[:, :-1]).any()):
            raise ValueError("Qwen VLM CP does not support interior padding")
        if bool((batch["labels"][~valid] != -100).any()):
            raise ValueError("Qwen VLM CP padding must not contain supervised labels")
        batch["attention_mask"] = mask
        pad = (-ids.shape[1]) % self.sequence_alignment
        for field, value in tuple(batch.items()):
            if torch.is_tensor(value) and value.shape == ids.shape and field not in ("pixel_values", "image_grid_thw"):
                batch[field] = functional.pad(value, (0, pad), value=-100 if field == "labels" else 0)
        if batch.get("cu_seq_lens") is not None:
            width = batch["input_ids"].shape[1]
            batch["cu_seq_lens"] = batch["cu_seq_lens"].new_tensor(range(0, (ids.shape[0] + 1) * width, width))
        batch["loss_mask"] = batch["labels"].ne(-100)
        return batch

    def _prepare_decoder(self, source: Mapping[str, Any]) -> dict[str, Any]:
        """Expose local decoder length while retaining global image coordinates."""
        batch = self._pad(self._normalize_source_batch(source))
        ids = batch["input_ids"]
        length = ids.shape[1] // self.parallel_context.cp_world_size
        start = self.parallel_context.cp_rank * length
        batch["vlm_global_input_ids"] = ids
        batch["input_ids"] = ids[:, start:start + length].contiguous()
        return batch

    def _transport(self, source: Mapping[str, Any] | None, cp_size: int) -> tuple[dict[str, Any], dict[str, Any]]:
        """Route CPU patches using local decoder lengths and full image spans."""
        if self.batch_transport is None:
            batch = self._pad(self._normalize_source_batch(source)) if source is not None else None
            return self.tp_broadcaster.broadcast(batch, broadcast_all_fields=True), {}
        if source is not None:
            try:
                source = self._prepare_decoder(source)
            except (
                ValueError, TypeError, KeyError, NotImplementedError, IndexError, RuntimeError, AttributeError
            ) as exc:
                # Let the bridge report the error through transport's collective validation.
                source = {"_qwen_decoder_error": str(exc)}
        transport = cast(Callable[..., Any], self.batch_transport)
        batch, inputs = transport(source, self.tp_broadcaster)  # pylint: disable=not-callable
        batch["input_ids"] = batch.pop("vlm_global_input_ids")
        # The transport removes image tensors. Rebuild only the small, ordered
        # grid needed to compute global MRoPE before slicing local positions.
        if cp_size > 1 or self.sequence_parallel:
            plan = inputs["encoder_parallel_plan"]
            items = sorted((item for bucket in plan.buckets for item in bucket),
                           key=lambda item: (item.batch_index, item.decoder_token_start))
            if items:
                batch["image_grid_thw"] = batch["input_ids"].new_tensor([item.metadata["grid"] for item in items])
        return batch, inputs

    def __call__(self, data_iterator: Any, *, external_batch: Mapping[str, Any] | None = None
                 ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Shift targets globally and retain model-independent metadata for the adapter."""
        source = None
        if self.parallel_context.build_on_rank():
            source = external_batch if external_batch is not None else next(data_iterator)
        cp_size = self.parallel_context.cp_world_size
        batch, transport_inputs = self._transport(source, cp_size)
        global_ids = batch["input_ids"]
        length = global_ids.shape[1] // cp_size
        start = self.parallel_context.cp_rank * length
        stop = start + length
        targets = functional.pad(batch["labels"], (0, 1), value=-100)[:, 1:][:, start:stop].contiguous()
        layout = DecoderSequenceLayout.build(
            mesh_context=self.mesh_context, cp_local_length=length,
            cp_rank=self.parallel_context.cp_rank, tp_rank=self.parallel_context.tp_rank,
        )
        geometry = QwenVLMCPInputs(
            start, stop, global_ids, batch["attention_mask"], batch.get("mm_token_type_ids"), targets, cp_size, layout,
        )
        if cp_size == 1 and not self.sequence_parallel:
            runtime_inputs = self._build_runtime_inputs(batch)
            model_inputs, loss_inputs = self._split_model_and_loss_inputs(batch)
            model_inputs.update(runtime_inputs)
            if transport_inputs:
                model_inputs.update(transport_inputs)
            else:
                model_inputs["vlm_cp_inputs"] = geometry
            self._add_chunk_targets(loss_inputs, targets)
            return model_inputs, loss_inputs
        for field, value in tuple(batch.items()):
            if (torch.is_tensor(value) and value.shape == global_ids.shape
                    and field not in ("pixel_values", "image_grid_thw")):
                batch[field] = value[:, start:stop].contiguous()
        # The native trainer counts labels[..., 1:]. This sentinel preserves that
        # contract while the forward bridge uses the already globally shifted targets.
        batch["labels"] = functional.pad(targets, (1, 0), value=-100)
        batch["loss_mask"] = batch["labels"].ne(-100)
        batch["vlm_global_input_ids"] = global_ids
        runtime_inputs = self._build_runtime_inputs(batch)
        batch.pop("vlm_global_input_ids")
        model_inputs, loss_inputs = self._split_model_and_loss_inputs(batch)
        model_inputs.update(runtime_inputs)
        model_inputs.update(transport_inputs)
        model_inputs["vlm_cp_inputs"] = geometry
        self._add_chunk_targets(loss_inputs, targets)
        return model_inputs, loss_inputs

    @staticmethod
    def _add_chunk_targets(loss_inputs: dict[str, Any], targets: torch.Tensor) -> None:
        """Provide shifted targets without depending on the selected model loss adapter."""
        loss_inputs["shift_labels"] = targets
        loss_inputs["loss_mask"] = targets.ne(-100)


class QwenHFVLMParallelBatch(QwenVLMParallelBatch):
    """Adapt single-conversation HF batches to the shared Qwen decoder layout."""

    def __init__(self, *, mesh_context: Any, device: Any, sequence_alignment: int = 128, **kwargs: Any) -> None:
        """Keep whole GDN chunks on each CP rank."""
        if mesh_context.sequence_parallel:
            raise NotImplementedError("Qwen HF VLM CP requires SP=false")
        super().__init__(mesh_context=mesh_context, device=device,
                         sequence_alignment=tail_alignment(sequence_alignment, mesh_context.cp_size), **kwargs)

    def _pad(self, source: Mapping[str, Any]) -> dict[str, Any]:
        """Collapse EOD turn boundaries before the shared row validation and padding."""
        ids = source["input_ids"]
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
            raise ValueError("Qwen VLM CP requires one nonempty conversation")
        boundaries = source.get("cu_seq_lens")
        if boundaries is not None:
            source = dict(source, cu_seq_lens=boundaries.new_tensor([0, ids.shape[1]]))
        return super()._pad(source)
