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
"""Resolve sequence metadata and model-owned runtime inputs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any

import torch

from hyper_parallel.distributed.context_parallel.packed_layout import PackedCPLayout, build_packed_cp_layout

if TYPE_CHECKING:
    from hyper_parallel.models.build_options import CompileConfig


class OnlineBoundaryResolver:
    """Read global cumulative sequence boundaries emitted by Online packing."""

    @staticmethod
    def resolve(canonical_batch: Mapping[str, Any]) -> Any:
        """Read leading-zero ``cu_seq_lens`` from an Online batch."""
        raw_cu_seq_lens = canonical_batch["cu_seq_lens"]
        cu_seq_lens = raw_cu_seq_lens.to(torch.int32)
        return cu_seq_lens


class IndexedBoundaryResolver:
    """Resolve global cumulative sequence boundaries for Indexed batches."""

    def __init__(self, eod_token_id: int | None) -> None:
        """Store the token separating packed Indexed sequences."""
        self.eod_token_id = eod_token_id

    def resolve(self, canonical_batch: Mapping[str, Any]) -> torch.Tensor:
        """Read explicit boundaries or recover them from EOD tokens."""
        input_ids = canonical_batch["input_ids"]
        batch_size, seq_len = input_ids.shape

        if "cu_seq_lens" in canonical_batch:
            cu_seq_lens = self._merge_cu_seqlens_across_micro_batch(
                canonical_batch["cu_seq_lens"], batch_size, seq_len
            )
            return cu_seq_lens

        # A CPU mask already encodes the EOD positions. Keep the original indexing
        # path for subclasses with custom dispatch and for accelerator inputs.
        input_type = type(input_ids)
        use_mask_positions = (
            self.eod_token_id is not None
            and input_type is torch.Tensor
            and input_ids.dtype == torch.int64
            and input_ids.device.type == "cpu"
        )
        token_indices = None if use_mask_positions else torch.arange(
            seq_len, dtype=input_ids.dtype, device=input_ids.device
        )
        seq_ends = []

        for batch_idx in range(batch_size):
            if token_indices is None:
                eod_indices = torch.nonzero(input_ids[batch_idx] == self.eod_token_id, as_tuple=True)[0]
            elif self.eod_token_id is None:
                eod_indices = token_indices[:0]
            else:
                eod_indices = token_indices[input_ids[batch_idx] == self.eod_token_id]

            for eod_idx in eod_indices:
                seq_end = batch_idx * seq_len + int(eod_idx.item()) + 1
                seq_ends.append(seq_end)

            row_end = (batch_idx + 1) * seq_len
            if not seq_ends or seq_ends[-1] != row_end:
                seq_ends.append(row_end)

        cu_seq_lens = torch.tensor([0, *seq_ends], dtype=torch.int32)

        return cu_seq_lens

    @staticmethod
    def _merge_cu_seqlens_across_micro_batch(
            cu_seqlens: Sequence[Any] | torch.Tensor, micro_batch_size: int, seq_length: int
    ) -> torch.Tensor:
        """Merge per-sample boundaries into offsets over the entire batch.

        Adapted from Megatron-LM's megatron/core/utils.py. See MEGATRON_LICENSE.txt.
        """
        if isinstance(cu_seqlens, torch.Tensor) and cu_seqlens.ndim == 1:
            merged_cu_seqlens = cu_seqlens.to(torch.int32)

            return merged_cu_seqlens

        if len(cu_seqlens) != micro_batch_size:
            raise ValueError("cu_seq_lens must have one boundary array per batch row")

        if micro_batch_size == 0:
            merged_cu_seqlens = torch.zeros(1, dtype=torch.int32, device="cpu")

            return merged_cu_seqlens

        def _strip_padding(row: torch.Tensor) -> torch.Tensor:
            """Return the valid prefix ending at the first occurrence of seq_length."""
            hits = (row == seq_length).nonzero(as_tuple=True)[0]

            if hits.numel() > 0:
                valid = row[:hits[0].item() + 1]

                return valid

            return row

        def _prepare_row(row: Any) -> torch.Tensor:
            """Validate the sample boundaries and remove terminal padding."""
            row = torch.as_tensor(row, device="cpu")

            if row.ndim != 1 or row.dtype not in (torch.int32, torch.int64) or row.numel() < 2:
                raise ValueError("Each cu_seq_lens row must be a 1D integer array with at least two entries")

            if row[0] != 0 or row[-1] != seq_length:
                raise ValueError("Each cu_seq_lens row must start at zero and end at the sequence length")

            valid = _strip_padding(row)

            if torch.any(valid[1:] <= valid[:-1]) or torch.any(row[valid.numel():] != seq_length):
                raise ValueError("cu_seq_lens must strictly increase before terminal padding")

            return valid

        if micro_batch_size == 1:
            merged_cu_seqlens = _prepare_row(cu_seqlens[0]).to(dtype=torch.int32, copy=True)
            return merged_cu_seqlens

        parts = [_prepare_row(cu_seqlens[0])]
        for i in range(1, micro_batch_size):
            offset = i * seq_length
            valid = _prepare_row(cu_seqlens[i])
            parts.append(valid[1:] + offset)

        merged_cu_seqlens = torch.cat(parts).to(torch.int32)

        return merged_cu_seqlens


@dataclass(frozen=True)
class RuntimeInputContext:
    """Framework execution facts available to a model runtime adapter.

    ``options`` deliberately carries feature-specific policy. The framework
    owns batch movement and parallel coordinates, while a model adapter may
    translate those facts into attention metadata, modality routing inputs,
    cache descriptors, or another forward-only contract.
    """

    local_input_shape: Sequence[int]
    parallel_ranks: Mapping[str, int]
    parallel_sizes: Mapping[str, int]
    options: Mapping[str, Any]

    @classmethod
    def from_batch(
            cls,
            *,
            batch: Mapping[str, Any],
            parallel_context: Any,
            options: Mapping[str, Any] | None = None,
    ) -> RuntimeInputContext:
        """Build runtime context from one parallel-local batch."""
        runtime_context = cls(
            local_input_shape=batch["input_ids"].shape,
            parallel_ranks={
                "tp": parallel_context.tp_rank,
                "cp": parallel_context.cp_rank,
            },
            parallel_sizes={
                "tp": parallel_context.tp_world_size,
                "cp": parallel_context.cp_world_size,
            },
            options={} if options is None else options,
        )
        return runtime_context


class RuntimeInputAdapter(ABC):
    """Extend a generic batch with model-owned forward inputs.

    Runtimes requesting ``requires_flattened_packed_batch`` receive one
    contiguous token stream per CP rank. Logical batch size and sampling stay
    unchanged; document boundaries remain global offsets over the batch.
    """

    requires_flattened_packed_batch: bool = False

    def prepare_packed_batch(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Map model-owned media coordinates before the framework flattens tokens.

        Args:
            batch: Global batch on the data owner, before CP slicing and transport.
                Token fields still have their original ``[B, S]`` shape.

        Returns:
            A new mapping preserving token fields and media order. Adapters may
            translate media coordinates into the flattened token stream, without
            changing sample selection, document boundaries or image payloads.
        """
        return dict(batch)

    def build(
            self,
            *,
            batch: Mapping[str, Any],
            parallel_context: Any,
            options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build runtime context and produce one runtime's model inputs."""
        runtime_context = RuntimeInputContext.from_batch(
            batch=batch,
            parallel_context=parallel_context,
            options=options,
        )
        runtime_inputs = self.build_runtime_inputs(
            batch=batch,
            context=runtime_context,
        )
        if not isinstance(runtime_inputs, Mapping):
            raise TypeError(
                "RuntimeInputAdapter.build_runtime_inputs must return a mapping, "
                f"got {type(runtime_inputs).__name__}"
            )
        return dict(runtime_inputs)

    def configure_graph_inputs(
            self,
            compile_config: CompileConfig,
            *,
            model: torch.nn.Module | None = None,
            batch_runtime: Any = None,
    ) -> None:
        """Set up model-owned graph inputs once. Treat the trainer configuration as read-only.

        Adapters can mark dynamic dimensions on the final tensors in prepare_graph_inputs.
        """
        del compile_config, model, batch_runtime

    def prepare_graph_inputs(self, model_inputs: dict[str, Any]) -> dict[str, Any]:
        """Return inputs unchanged unless the model needs graph-only metadata.

        Args:
            model_inputs: Real model inputs immediately before graph execution.

        Returns:
            Inputs used for both graph capture and replay. Eager never calls this hook.
        """
        return model_inputs

    def runtime_input_fields(self) -> tuple[str, ...]:
        """Return the forward fields exclusively owned by this adapter.

        Dynamic values may vary by batch, but field ownership must be stable so
        diagnostics can reject collisions before interpreting precision runs.
        """
        return ()

    @abstractmethod
    def build_runtime_inputs(
            self,
            *,
            batch: Mapping[str, Any],
            context: RuntimeInputContext,
    ) -> Mapping[str, Any]:
        """Build additional model inputs without mutating ``batch``.

        Args:
            batch: Device-resident, parallel-local batch. Global metadata such
                as ``cu_seq_lens`` remains available when required.
            context: Local geometry, parallel coordinates, and feature-specific
                recipe options.

        Returns:
            Mapping merged into the model forward inputs. Keys must not replace
            fields already owned by the generic batch path.
        """
        raise NotImplementedError


def _positive_size(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


class PackedAttentionRuntime(RuntimeInputAdapter):
    """Share global document boundaries across attention layers without a dense mask.

    The selected attention implementation must consume cumulative lengths and
    bypass model-side dense mask construction. Position IDs and loss ownership
    remain with TextParallelBatch; this adapter does not shard document bounds.
    """

    def __init__(
            self, *, cp_load_balance: str = "none", block_size: int | None = None,
            zigzag_min_length: int | None = None, ulysses_cp_size: int = 1,
    ) -> None:
        """Configure packed input ownership for GQA with KV AllGather and/or Ulysses.

        Args:
            cp_load_balance: Keep contiguous shards or select zigzag, greedy, hybrid or adaptive.
            block_size: Initial greedy, hybrid or adaptive block width in real rows, default 2048.
            zigzag_min_length: Hybrid cutoff, default two blocks per logical query group.
            ulysses_cp_size: Inner head exchange degree matching the GQA layers.
        """
        if cp_load_balance not in ("none", "zigzag", "greedy", "hybrid", "adaptive"):
            raise ValueError("cp_load_balance must be none, zigzag, greedy, hybrid or adaptive")
        if block_size is not None and (cp_load_balance not in ("greedy", "hybrid", "adaptive")
                                       or not _positive_size(block_size)):
            raise ValueError("block_size must be a positive integer for greedy, hybrid or adaptive")
        if zigzag_min_length is not None and (cp_load_balance != "hybrid"
                                              or not _positive_size(zigzag_min_length)):
            raise ValueError("zigzag_min_length must be a positive integer for hybrid")
        if not _positive_size(ulysses_cp_size):
            raise ValueError("ulysses_cp_size must be a positive integer")
        self.ulysses_cp_size = ulysses_cp_size
        self.cp_load_balance = cp_load_balance
        self.block_size = block_size
        self.zigzag_min_length = zigzag_min_length

    def validate_model(self, model: torch.nn.Module, parallel_context: Any) -> None:
        """Check every decoder layer before changing token ownership.

        Args:
            model: Built decoder with one self-attention module per layer.
            parallel_context: Physical CP rank and size used by the input sharder.

        Raises:
            ValueError: If a decoder layer cannot consume the shared layout.
        """
        if self.cp_load_balance == "none":
            return
        layers = getattr(getattr(model, "model", model), "layers", None)
        config = getattr(model, "config", None)
        expected = getattr(config, "num_hidden_layers", None)
        types = getattr(config, "layer_types", None)
        if (not layers or len(layers) != expected
                or (types is not None and (len(types) != expected or any(t != "full_attention" for t in types)))):
            raise ValueError("Packed CP input balancing requires a full-attention decoder stack. "
                             "Set cp_load_balance='none' to keep contiguous inputs.")
        for index, layer in enumerate(layers):
            attention = getattr(layer, "self_attn", None)
            supports = getattr(attention, "supports_packed_cp_layout", None)
            if not callable(supports) or not supports(
                    rank=parallel_context.cp_rank, size=parallel_context.cp_world_size, ulysses=self.ulysses_cp_size,
            ):
                raise ValueError(
                    f"Decoder layer {index} cannot consume the packed CP input layout. "
                    "Use matching full-causal CP GQA layers with zero dropout or set cp_load_balance='none'."
                )

    def build_cp_layout(
            self, boundaries: tuple[int, ...], parallel_context: Any, device: torch.device | str,
    ) -> PackedCPLayout:
        """Compile one layout before the aligned input fields are sharded.

        Args:
            boundaries: Global document offsets starting at zero.
            parallel_context: Input owner with the CP rank and degree.
            device: Destination for the reusable KV indices.

        Returns:
            The local layout shared by the layers processing this pack.
        """
        return build_packed_cp_layout(
            boundaries, parallel_context.cp_world_size, parallel_context.cp_rank, device=device,
            mode=self.cp_load_balance, block_size=self.block_size, zigzag_min_length=self.zigzag_min_length,
            ulysses_cp_size=self.ulysses_cp_size,
        )

    def runtime_input_fields(self) -> tuple[str, ...]:
        """Declare global FA boundaries and optional per-batch GQA layout."""
        fields = ("cu_seq_lens_q", "cu_seq_lens_k")
        return fields if self.cp_load_balance == "none" else (*fields, "packed_cp_layout")

    def build_runtime_inputs(self, *, batch: Mapping[str, Any], context: RuntimeInputContext) -> Mapping[str, Any]:
        """Read boundaries once per batch and preserve their global batch-major coordinates.

        Args:
            batch: Prepared text fields, optionally with a shared layout.
            context: Model input shape and parallel sizes for this batch.

        Returns:
            Global boundaries and the optional packed CP layout.
        """
        if context.options.get("attention_mode") != "compressed":
            raise ValueError("PackedAttentionRuntime requires attention_mode='compressed'")
        shape = context.local_input_shape
        if len(shape) != 2:
            raise ValueError("Packed attention requires input_ids with shape [batch, local_sequence]")
        if self.cp_load_balance != "none":
            layout = batch.get("packed_cp_layout")
            if not isinstance(layout, PackedCPLayout):
                raise ValueError("Packed CP requires a layout from TextParallelBatch")
            return {"cu_seq_lens_q": layout.cu_seq_lens, "cu_seq_lens_k": layout.cu_seq_lens,
                    "packed_cp_layout": layout}
        tokens = shape[0] * shape[1] * context.parallel_sizes["cp"]
        boundaries = self._global_boundaries(batch.get("cu_seq_lens"), tokens)
        return {"cu_seq_lens_q": boundaries, "cu_seq_lens_k": boundaries}

    @staticmethod
    def _global_boundaries(boundaries: Any, tokens: int) -> tuple[int, ...]:
        """Check global offsets for the original contiguous layout."""
        if isinstance(boundaries, torch.Tensor):
            if boundaries.ndim != 1:
                raise ValueError("Packed attention requires one-dimensional global cu_seq_lens")
            boundaries = boundaries.tolist()
        if boundaries is None or any(isinstance(value, bool) or not isinstance(value, Integral)
                                     for value in boundaries):
            raise ValueError("Packed attention requires integer global cu_seq_lens")
        boundaries = tuple(int(value) for value in boundaries)
        if len(boundaries) < 2 or boundaries[0] != 0:
            raise ValueError("Packed attention cu_seq_lens must start with zero and contain a document")
        if any(end <= start for start, end in zip(boundaries, boundaries[1:])):
            raise ValueError("Packed attention cu_seq_lens must be strictly increasing")
        if boundaries[-1] != tokens:
            raise ValueError("Packed attention cu_seq_lens must cover the global batch token count")
        return boundaries


class AttentionRuntime(RuntimeInputAdapter):
    """Build dense attention fields from common runtime context."""

    def __init__(
            self,
            *,
            mode: str,
            create_mask: bool,
            reset_mask: bool,
            sliding_window: int | None,
    ) -> None:
        """Store the attention representation and mask policy."""
        self.mode = mode
        self.create_mask = create_mask
        self.reset_mask = reset_mask
        self.sliding_window = sliding_window

    def build_runtime_inputs(
            self,
            *,
            batch: Mapping[str, Any],
            context: RuntimeInputContext,
    ) -> Mapping[str, Any]:
        """Build attention fields without owning model-specific packed metadata."""
        attention_inputs = {"attention_mask": None}
        if not self.create_mask or self.mode == "compressed":
            return attention_inputs

        micro_batch_size, local_sequence_length = batch["input_ids"].shape
        cp_size = context.parallel_sizes["cp"]
        global_sequence_length = local_sequence_length * cp_size
        attention_mask, sliding_window_mask = self._build_dense_attention_masks(
            cu_seq_lens=batch["cu_seq_lens"],
            micro_batch_size=micro_batch_size,
            seq_length=global_sequence_length,
            device=batch["input_ids"].device,
        )
        attention_inputs["attention_mask"] = attention_mask
        if sliding_window_mask is not None:
            attention_inputs["swa_mask"] = sliding_window_mask

        return attention_inputs

    def _build_dense_attention_masks(
            self,
            *,
            cu_seq_lens: Any,
            micro_batch_size: int,
            seq_length: int,
            device: Any,
    ) -> tuple[Any, Any | None]:
        """Build global dense attention and optional sliding-window masks."""
        boundaries = [int(boundary) for boundary in cu_seq_lens.tolist()]
        if len(boundaries) < 2 or boundaries[0] != 0:
            raise ValueError("cu_seq_lens must contain a leading zero and at least one sequence")

        if any(end <= start for start, end in zip(boundaries[:-1], boundaries[1:])):
            raise ValueError("cu_seq_lens must be strictly increasing")

        physical_sequence_length = micro_batch_size * seq_length
        if boundaries[-1] != physical_sequence_length:
            raise ValueError(
                "cu_seq_lens must cover the physical batch length "
                f"({physical_sequence_length}), but got {boundaries[-1]}"
            )

        attention_batch_size = micro_batch_size if self.reset_mask else 1
        attention_mask = torch.ones(
            (attention_batch_size, seq_length, seq_length),
            dtype=torch.bool,
            device=device,
        ).tril_()
        attention_mask = attention_mask.view(attention_batch_size, 1, seq_length, seq_length)

        if self.reset_mask:
            for sequence_start in boundaries[:-1]:
                batch_index, row_sequence_start = divmod(sequence_start, seq_length)
                attention_mask[batch_index, 0, row_sequence_start:, :row_sequence_start] = False

        sliding_window_mask = None
        if self.sliding_window is not None:
            sliding_window_mask = attention_mask.clone().triu_(diagonal=-self.sliding_window)

        return attention_mask, sliding_window_mask


__all__ = [
    "AttentionRuntime",
    "IndexedBoundaryResolver",
    "OnlineBoundaryResolver",
    "PackedAttentionRuntime",
    "RuntimeInputAdapter",
    "RuntimeInputContext",
]
