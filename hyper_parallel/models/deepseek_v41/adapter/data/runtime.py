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
"""Build DeepSeek-V4.1 model inputs from generic runtime batches."""

from __future__ import annotations

from collections.abc import Mapping
from math import lcm
from typing import Any

import torch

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
from hyper_parallel.data.batching.runtime_input import (
    IndexedBoundaryResolver,
    RuntimeInputAdapter,
    RuntimeInputContext,
)
from hyper_parallel.models.deepseek_v41.adapter.data.image_layout import IMAGE_FIELDS, build_image_layout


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
            dynamic_arg_dims: dict[str, list[int]] | None,
            *,
            dynamic: bool = False,
            model: torch.nn.Module | None = None,
            batch_runtime: Any = None,
    ) -> dict[str, list[int]] | None:
        """Register document-local block counts for Indexed dynamic graphs.

        Capture and replay need the same input tree, so these leaves are
        supplied even when the first batch has only aligned documents.
        """
        automatic = self._indexed_graph_block_ratios(model, batch_runtime) if dynamic else set()
        ratios = {ratio for ratio in self.compress_ratios if ratio > 1}
        if dynamic_arg_dims is None:
            self._graph_document_block_ratios = tuple(sorted(ratios & automatic))
            return None

        dims_by_path = dict(dynamic_arg_dims)
        document_block_ratios = []
        for ratio in sorted(ratios):
            path = f"model_inputs.packed_seq_params.graph_block_starts.{ratio}"
            if ratio in automatic:
                dims_by_path.setdefault(path, [0])
            if {0, -1}.intersection(dims_by_path.get(path, ())):
                document_block_ratios.append(ratio)
        self._graph_document_block_ratios = tuple(document_block_ratios)
        return dims_by_path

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
            misaligned = [boundary for boundary in packed.document_boundaries() if boundary % alignment]
            if misaligned:
                raise ValueError(
                    "graph-mode DSA compression requires every packed document boundary "
                    f"to be a multiple of {alignment} (lcm of compress ratios {list(aligned_ratios)}); "
                    f"misaligned boundaries: {misaligned[:8]}. Pad documents at the packing "
                    "boundary (per-doc alignment) so eager and the graph share one shape policy"
                )
        object.__setattr__(packed, "_packing_alignment", alignment)  # pylint: disable=protected-access
        packed.prepare_graph_packing_geometry(device, document_block_ratios=self._graph_document_block_ratios)
        inputs["packed_seq_params"] = packed
        return inputs

    def runtime_input_fields(self) -> tuple[str, ...]:
        """Declare the stable set of model inputs produced by this instance."""
        fields = ["packed_seq_params", "image_layout"]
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
            )
        }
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
            tp_size = context.parallel_sizes.get("tp", 1)
            if context.options.get("sequence_parallel", False):
                if local_sequence_length % tp_size:
                    raise ValueError("CP-local image sequence must divide evenly across sequence-parallel TP ranks")
                tp_rank = context.parallel_ranks.get("tp", 0)
                runtime_inputs["image_sequence_start"] = (
                    cp_start + tp_rank * (local_sequence_length // tp_size)
                )
            else:
                runtime_inputs["image_sequence_start"] = cp_start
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


__all__ = ["DeepseekV41Runtime"]
