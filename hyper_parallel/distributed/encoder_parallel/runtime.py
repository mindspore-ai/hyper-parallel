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
"""Per-batch multimodal dispatch and visual encoder planning."""

from __future__ import annotations

import fnmatch
import hashlib
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.core.dtensor._utils import differentiable_variable_all_gather
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.distributed.encoder_parallel.audio import AudioParallel
from hyper_parallel.distributed.encoder_parallel.attention import (
    EncoderAttentionContext,
    activate_encoder_attention,
)
from hyper_parallel.distributed.encoder_parallel.config import EncoderParallelConfig
from hyper_parallel.distributed.encoder_parallel.contracts import (
    EncoderFeature,
    EncoderLocalInputs,
    EncoderParallelAdapterSpec,
    EncoderSegment,
    EncoderWorkItem,
    RoutedVision,
)
from hyper_parallel.distributed.encoder_parallel.exchange import (
    FeatureExchangeMode,
    route_features,
    select_feature_exchange,
    unpack_records,
)
from hyper_parallel.distributed.encoder_parallel.integrated_vision import encode_local_group
from hyper_parallel.distributed.encoder_parallel.mesh import derive_reshaped_submesh
from hyper_parallel.distributed.encoder_parallel.planning import (
    DecoderSequenceLayout,
    assign_lpt,
    build_destinations,
    build_segments,
)
from hyper_parallel.distributed.encoder_parallel.projector_dispatch import (
    EncoderProjectorPlan,
    build_projector_plan,
    project_spatial_blocks,
    route_projected_rows,
)


def _invalid_head_count(count: Any) -> bool:
    """Reject booleans, nonintegers, and zero-sized QKV head axes."""
    return isinstance(count, bool) or not isinstance(count, int) or count < 1


def validate_ulysses_head_divisibility(*, encoder_cp_size: int, head_counts: Mapping[str, int],
                                       attention_pattern: str, model: nn.Module) -> None:
    """Check every Q/K/V head count before deriving any Encoder-CP group."""
    required = ("query", "key", "value")
    missing = [name for name in required if name not in head_counts]
    invalid = {name: head_counts[name] for name in required if name in head_counts
               and _invalid_head_count(head_counts[name])}
    non_divisible = {name: head_counts[name] for name in required if name in head_counts
                     and name not in invalid and head_counts[name] % encoder_cp_size}
    if missing or invalid or non_divisible:
        matched = sorted(name for name, _ in model.named_modules()
                         if fnmatch.fnmatchcase(name, attention_pattern))
        raise ValueError(
            "Encoder-CP/Ulysses head divisibility check failed; "
            "constraint=head_count % encoder_cp_size == 0 for every Q/K/V; "
            "config_path=accelerator.encoder_parallel.encoder_cp_size; "
            f"encoder_cp_size={encoder_cp_size}; head_counts={dict(head_counts)}; "
            f"missing={missing}; invalid_values={invalid}; non_divisible={non_divisible}; "
            f"attention_pattern={attention_pattern!r}; matched_modules={matched}"
        )


def _direct_attention_at(module: nn.Module, name: str) -> bool:
    """Require the same path used for the per-batch execution audit."""
    info = get_family_build_info(module)
    return info is not None and info.origin == "direct" and getattr(module, "module_fqn", None) == name


def validate_attention_replacement(model: nn.Module, spec: EncoderParallelAdapterSpec) -> frozenset[str]:
    """Verify every visual attention was replaced or built directly at its declared path.

    Args:
        model: Final model after module replacements.
        spec: Model-owned attention matching and replacement contract.
    """
    expected = frozenset(name for name, _ in model.named_modules()
                         if fnmatch.fnmatchcase(name, spec.attention_pattern))
    recorded = set(getattr(model, "_hp_replaced_module_fqns", ()) or ())
    recorded_visual = {name for name in recorded if fnmatch.fnmatchcase(name, spec.attention_pattern)}
    missing = sorted(name for name in expected - recorded_visual
                     if not _direct_attention_at(model.get_submodule(name), name))
    unexpected = sorted(recorded_visual - expected)
    wrong_type = sorted(name for name in expected
                        if not isinstance(model.get_submodule(name), spec.replacement_attention_type))
    if not expected or missing or unexpected or wrong_type:
        raise RuntimeError(
            "incomplete vision attention replacement: "
            f"expected={len(expected)}; missing={missing}; unexpected={unexpected}; wrong_type={wrong_type}"
        )
    return expected


def validate_encoder_execution_options(options: Mapping[str, Any], bridge: Any) -> None:
    """Reject unsupported execution modes before creating Encoder groups.

    Args:
        options: Trainer microbatch, compile, and placement settings.
        bridge: Model-bound validator for vision-specific restrictions.
    """
    bridge.validate_training(options)
    if options.get("compile_enabled"):
        raise NotImplementedError("v1 requires compile.enabled=false")
    if options.get("validate_placement"):
        raise NotImplementedError("v1 requires model.validate_placement=false")


@dataclass
class EncoderParallelPlan:
    """One microbatch of derived visual work and feature routing."""

    runtime: "EncoderParallelRuntime"
    active: bool
    decoder_layout: DecoderSequenceLayout
    buckets: tuple[tuple[EncoderWorkItem, ...], ...]
    destinations: dict[int, tuple[int, ...]]
    local_segments: tuple[EncoderSegment, ...]
    k_fsdp_max: int
    projector_plan: EncoderProjectorPlan | None = None
    decoder_layouts: dict[int, DecoderSequenceLayout] | None = None

    def _gather_features(self, hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """All-gather each local segment and trim dummy padding."""
        if self.runtime.config.packed_attention:
            full = differentiable_variable_all_gather(
                hidden, output_splits=[hidden.shape[0]] * self.runtime.config.encoder_cp_size,
                group=self.runtime.encoder_cp_mesh.get_group(),
            ) if self.runtime.config.encoder_cp_size > 1 else hidden
            lengths = tuple(item.sequence_length for item in self.buckets[self.runtime.encoder_dp_rank])
            return tuple(full[:sum(lengths)].split(lengths)) if lengths else (full,)
        gathered = []
        offset = 0
        for segment in self.local_segments:
            local = hidden[offset:offset + segment.local_padded_length]
            offset += segment.local_padded_length
            full = differentiable_variable_all_gather(
                local, output_splits=[segment.local_padded_length] * self.runtime.config.encoder_cp_size,
                group=self.runtime.encoder_cp_mesh.get_group(),
            ) if self.runtime.config.encoder_cp_size > 1 else local
            gathered.append(full if segment.is_dummy else full[:segment.item.sequence_length])
        return tuple(gathered)

    def encode_local_shard(self, image_inputs: Mapping[str, Any] | EncoderLocalInputs) -> torch.Tensor:
        """Run one local ViT pass with its matching sequence plan."""
        bridge = self.runtime.bridge
        context = EncoderAttentionContext(
            self.local_segments,
            self.runtime.encoder_cp_mesh,
            bridge.head_counts,
            self.runtime.expected,
            packed_sequence_lengths=(
                tuple(item.sequence_length for item in self.buckets[self.runtime.encoder_dp_rank])
                or (self.runtime.config.encoder_cp_size,)
            ) if self.runtime.config.packed_attention else None,
            overlap=self.runtime.config.overlap,
        )
        with activate_encoder_attention(context):
            hidden = bridge.encode_local(image_inputs, self.local_segments)
        context.assert_exactly_once()
        return hidden

    def _project_on_leader(self, hidden: torch.Tensor
                           ) -> tuple[tuple[EncoderFeature, ...], torch.Tensor, torch.Tensor]:
        """Gather encoded shards and project on the CP leader."""
        bridge = self.runtime.bridge
        full_features = self._gather_features(hidden)
        records = []
        anchors = [feature.sum() * 0.0 for feature in full_features]
        prototype = None
        items = self.buckets[self.runtime.encoder_dp_rank]
        for slot in range(self.k_fsdp_max):
            item = items[slot] if slot < len(items) else None
            real = item is not None and self.runtime.encoder_cp_rank == 0
            if real:
                feature = bridge.project(full_features[slot], item)
                if feature.ndim != 2 or feature.shape[0] != item.output_rows:
                    raise ValueError(
                        "aligner output does not match planned rows; "
                        f"item_id={item.item_id}; actual_shape={tuple(feature.shape)}; "
                        f"expected_rows={item.output_rows}"
                    )
                records.append((item, feature))
            else:
                feature = bridge.project(hidden, None)
                anchors.append(feature.sum() * 0.0)
            prototype = feature
        if prototype is None:
            raise RuntimeError("active plan must have an aligner slot")
        anchor = torch.stack(anchors).sum() if anchors else prototype.sum() * 0.0
        return tuple(records), prototype, anchor

    def _execute_sharded_projector(self, hidden: torch.Tensor
                                   ) -> tuple[list[EncoderFeature], torch.Tensor]:
        """Project independently owned spatial blocks, then route only needed rows."""
        if self.projector_plan is None or self.decoder_layouts is None:
            raise RuntimeError("sharded projector requires a complete input and output plan")
        runtime = self.runtime
        blocks = self.projector_plan.dispatch_blocks(hidden, runtime.encoder_cp_mesh)
        projected, anchor = project_spatial_blocks(self.projector_plan, blocks, hidden, runtime.bridge)
        records, route_anchor = route_projected_rows(
            projected, buckets=self.buckets, layouts=self.decoder_layouts,
            parent_rank=runtime.parent_rank, encoder_cp_size=runtime.config.encoder_cp_size,
            mesh=runtime.parent_mesh, bridge=runtime.bridge,
        )
        return records, anchor + route_anchor

    def route_projected(self, local_rows: torch.Tensor) -> tuple[list[EncoderFeature], torch.Tensor]:
        """Restore projected rows on every rank that splices before decoder sharding.

        Args:
            local_rows: One row per local merge group, including padding.
        """
        runtime = self.runtime
        gathered = self._gather_features(local_rows)
        items = self.buckets[runtime.encoder_dp_rank]
        records = list(zip(items, gathered)) if runtime.encoder_cp_rank == 0 else []
        # Even a nonleader must participate in both collective backwards.
        # Empty reductions preserve a zero gradient edge without overflowing in FP16.
        anchor = sum(feature[:0].sum() for feature in gathered)
        mode = (FeatureExchangeMode.LOCAL if runtime.parent_mesh.size() == 1
                else FeatureExchangeMode.TP_VARIABLE_ALL_GATHER)
        rows, received = route_features(
            mode=mode,
            producer_records=records, prototype=local_rows, parent_rank=runtime.parent_rank,
            destinations=self.destinations, buckets=self.buckets, encoder_cp_size=runtime.config.encoder_cp_size,
            exchange_mesh=runtime.parent_mesh,
        )
        return list(unpack_records(rows, received)), anchor + rows[:0].sum()

    def encode_and_route(self, image_inputs: Mapping[str, Any] | EncoderLocalInputs | RoutedVision
                         ) -> tuple[list[EncoderFeature], torch.Tensor | None]:
        """Run packed ViT and route aligned features to this decoder owner.

        Args:
            image_inputs: Prepared local patches, or a native image bundle for direct callers.

        Returns:
            Routed image records and a zero-valued gradient anchor, or no work.
        """
        if not self.active:
            return [], None
        if isinstance(image_inputs, RoutedVision):
            return image_inputs.records, image_inputs.anchor
        if self.runtime.spec.integrated_projection:
            return encode_local_group([self], [image_inputs])[0]
        return self.project_and_route(self.encode_local_shard(image_inputs))

    def project_and_route(self, hidden: torch.Tensor) -> tuple[list[EncoderFeature], torch.Tensor]:
        """Project one microbatch's slice of a possibly shared local ViT forward."""
        if self.runtime.config.projector_mode != "leader":
            return self._execute_sharded_projector(hidden)
        records, prototype, local_anchor = self._project_on_leader(hidden)
        mode = self.runtime.feature_exchange_mode
        exchange_mesh = self.runtime.tp_mesh if mode in (
            FeatureExchangeMode.TP_VARIABLE_ALL_GATHER, FeatureExchangeMode.TP_VARIABLE_A2A
        ) else self.runtime.parent_mesh
        rows, received_items = route_features(
            mode=mode, producer_records=records, prototype=prototype,
            parent_rank=self.runtime.parent_rank, destinations=self.destinations,
            buckets=self.buckets, encoder_cp_size=self.runtime.config.encoder_cp_size, exchange_mesh=exchange_mesh,
        )
        unpacked = unpack_records(rows, received_items)
        return list(unpacked), local_anchor + rows.sum() * 0.0


def _encoder_meshes(context: Any, encoder_cp_size: int) -> tuple[DeviceMesh, DeviceMesh, DeviceMesh]:
    """Create groups in the same order on all ranks, using only the local PP tile."""
    parent_size = context.cp_size * context.tp_size
    if parent_size % encoder_cp_size:
        raise ValueError("encoder_cp_size must divide cp_size*tp_size")
    parent = context.device_mesh[("cp", "tp")].flatten("encoder_parent")
    encoder = derive_reshaped_submesh(
        context.device_mesh, source_dims=("cp", "tp"),
        target_sizes=(parent_size // encoder_cp_size, encoder_cp_size),
        target_names=("encoder_dp", "encoder_cp"),
    )
    return parent, encoder["encoder_cp"], context.device_mesh.flatten("encoder_global")


class EncoderParallelRuntime:
    """Own static topology and create one plan per Omni microbatch."""

    def __init__(self, *, config: EncoderParallelConfig, mesh_context: Any,
                 model: nn.Module, spec: EncoderParallelAdapterSpec,
                 execution_options: Mapping[str, Any], mpipe: bool = False) -> None:
        """Validate the static contract and derive Encoder-CP groups."""
        if mpipe:
            if not spec.supports_mpipe:
                raise NotImplementedError("This model does not support encoder parallelism with MPipe")
            model = model.build_mpipe_preprocess()
        elif mesh_context.pp_size > 1 and (not spec.supports_pipeline or mesh_context.pp_rank != 0):
            raise NotImplementedError("Encoder execution requires a supported input stage")
        self.config = config
        self.vision_enabled = config.vision_enabled
        self.mesh_context = mesh_context
        self.model = model
        self.spec = spec
        self.bridge = spec.bind(model)
        self._validate_bridge(config)
        validate_encoder_execution_options(
            {
                **execution_options,
                "decoder_cp_size": mesh_context.cp_size,
                "sequence_parallel": mesh_context.sequence_parallel,
                "loss_parallel": mesh_context.loss_parallel,
                "overlap": config.overlap,
            },
            self.bridge,
        )
        parent_size = mesh_context.cp_size * mesh_context.tp_size
        if spec.integrated_projection:
            # Native layers exchange K/V without sharding attention heads.
            self.expected = frozenset()
        else:
            validate_ulysses_head_divisibility(encoder_cp_size=config.encoder_cp_size,
                                               head_counts=self.bridge.head_counts,
                                               attention_pattern=spec.attention_pattern, model=model)
            self.expected = validate_attention_replacement(model, spec)
        self.parent_rank = mesh_context.cp_rank * mesh_context.tp_size + mesh_context.tp_rank
        self.encoder_cp_rank = self.parent_rank % config.encoder_cp_size
        self.encoder_dp_rank = self.parent_rank // config.encoder_cp_size
        self.encoder_dp_size = parent_size // config.encoder_cp_size
        self.parent_mesh, self.encoder_cp_mesh, self.global_mesh = _encoder_meshes(
            mesh_context, config.encoder_cp_size,
        )
        self.tp_mesh = mesh_context.device_mesh["tp"]
        self.audio = None
        if config.audio is not None and config.audio.enabled and spec.bind_audio is None:
            raise ValueError("This model does not provide an audio encoder")
        enable_audio = config.audio.enabled if config.audio is not None else config.vision is None
        if spec.bind_audio is not None and enable_audio:
            if mesh_context.cp_size != 1:
                raise ValueError("Audio transport currently requires replicated decoder CP inputs")
            audio_cp = config.audio.encoder_cp_size if config.audio else 1
            self.audio = AudioParallel(spec.bind_audio(model), audio_cp, self.parent_mesh)
        self.feature_exchange_mode = select_feature_exchange(mesh_context)

    def _validate_bridge(self, config):
        required = []
        if self.spec.integrated_projection:
            if config.overlap or config.projector_mode != "leader":
                raise ValueError("Integrated towers require overlap=false and projector_mode=leader")
            if getattr(self.bridge, "whole_media", False):
                if config.encoder_cp_size != 1:
                    raise ValueError("Whole-media Encoder DP requires vision.encoder_cp_size=1")
                required.extend(("encode_group", "restore_features"))
            else:
                required.extend(("encode_vision", "restore_features"))
        if config.projector_mode != "leader":
            required.extend(("projector_patch_count", "projector_input_indices", "project_blocks", "feature_interval"))
        if config.balance_cost == "encoder_flops":
            required.append("estimate_work_cost")
        missing = [name for name in required if not hasattr(self.bridge, name)]
        if missing:
            raise ValueError(f"encoder bridge does not support requested execution options: missing={missing}")

    def preflight_batch(self, batch: Mapping[str, Any]
                        ) -> tuple[tuple[EncoderWorkItem, ...], DecoderSequenceLayout]:
        """Validate local metadata and SP geometry before control collectives.

        Args:
            batch: Device batch with decoder tokens and optional image fields.
        """
        layout = DecoderSequenceLayout.build(
            mesh_context=self.mesh_context, cp_local_length=int(batch["input_ids"].shape[1])
        )
        present = [batch.get(name) is not None for name in self.bridge.input_fields]
        if any(present) and not all(present) and not getattr(self.bridge, "independent_inputs", False):
            missing = [name for name in self.bridge.input_fields if batch.get(name) is None]
            raise ValueError(f"incomplete image metadata bundle: missing={missing}")
        return tuple(self.bridge.parse_images(batch)), layout

    def finalize_plan(self, items: tuple[EncoderWorkItem, ...],
                      layout: DecoderSequenceLayout) -> EncoderParallelPlan:
        """Agree on active mode, then assign images and exact decoder owners.

        Args:
            items: Locally validated image jobs.
            layout: Locally validated decoder token ownership.
        """
        marker = torch.tensor(int(bool(items)), device=self.model.device if hasattr(self.model, "device")
                              else next(self.model.parameters()).device)
        if dist.is_initialized() and self.parent_mesh.size() > 1:
            signature = tuple(
                (item.item_id, item.batch_index, item.sequence_length, item.output_rows,
                 item.decoder_token_start, item.decoder_token_length, item.payload_start, item.payload_stop,
                 tuple(sorted(item.metadata.items())))
                for item in items
            )
            digest = hashlib.sha256(repr((layout.cp_local_length, signature)).encode()).digest()
            digest_value = int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)
            local_digest = torch.tensor(digest_value, dtype=torch.int64, device=marker.device)
            peer_digests = [torch.empty_like(local_digest) for _ in range(self.parent_mesh.size())]
            dist.all_gather(peer_digests, local_digest, group=self.parent_mesh.get_group())
            if any(int(peer.item()) != digest_value for peer in peer_digests):
                raise ValueError("image metadata differs across decoder parent ranks")
        if dist.is_initialized() and self.global_mesh.size() > 1:
            dist.all_reduce(marker, op=dist.ReduceOp.MAX, group=self.global_mesh.get_group())
        active = bool(marker.item())
        costs = (self.bridge.estimate_work_cost(items, self.config.encoder_cp_size)
                 if self.config.balance_cost == "encoder_flops" else None)
        buckets = assign_lpt(items, self.encoder_dp_size, self.config.encoder_cp_size, costs=costs)
        layouts = {rank: DecoderSequenceLayout.build(mesh_context=self.mesh_context,
                                                     cp_local_length=layout.cp_local_length,
                                                     cp_rank=rank // self.mesh_context.tp_size,
                                                     tp_rank=rank % self.mesh_context.tp_size)
                   for rank in range(self.mesh_context.cp_size * self.mesh_context.tp_size)}
        destinations = ({item.item_id: tuple(layouts) for item in items} if self.spec.integrated_projection
                        else build_destinations(items, layouts))
        segments = build_segments(buckets[self.encoder_dp_rank], self.encoder_cp_rank,
                                  self.config.encoder_cp_size, packed=self.config.packed_attention)
        k_fsdp_max = 1 if self.spec.integrated_projection else self._projector_call_count(buckets, marker.device)
        projector_plan = build_projector_plan(
            buckets[self.encoder_dp_rank], self.encoder_cp_rank, self.config.encoder_cp_size,
            packed=self.config.packed_attention, bridge=self.bridge,
        ) if self.config.projector_mode != "leader" else None
        return EncoderParallelPlan(
            runtime=self,
            active=active, decoder_layout=layout, buckets=buckets,
            destinations=destinations, local_segments=segments,
            k_fsdp_max=k_fsdp_max,
            projector_plan=projector_plan, decoder_layouts=layouts,
        )

    def _projector_call_count(self, buckets: tuple[tuple[EncoderWorkItem, ...], ...],
                              device: torch.device) -> int:
        """Align leader-mode projector calls across the FSDP domain."""
        if self.config.projector_mode != "leader":
            return 1
        slot_count = torch.tensor(len(buckets[self.encoder_dp_rank]), device=device)
        if dist.is_initialized() and self.global_mesh.size() > 1:
            dist.all_reduce(slot_count, op=dist.ReduceOp.MAX, group=self.global_mesh.get_group())
        return max(1, int(slot_count.item()))


def build_encoder_parallel_runtime(*, config: EncoderParallelConfig, mesh_context: Any,
                                   model: nn.Module | None, model_adapter_spec: Any,
                                   execution_options: Mapping[str, Any] | None) -> EncoderParallelRuntime | None:
    """Create the model-neutral runtime only when the feature is enabled."""
    if not config.enabled:
        return None
    if model is None or model_adapter_spec is None or model_adapter_spec.encoder_parallel is None:
        raise ValueError("enabled encoder parallel requires a model adapter provider")
    spec = model_adapter_spec.encoder_parallel()
    if not isinstance(spec, EncoderParallelAdapterSpec):
        raise TypeError("encoder_parallel provider returned an invalid spec")
    mpipe = False
    if mesh_context.pp_size > 1:
        partition = getattr(model, "_hp_pipeline_partition", None)
        if not spec.supports_pipeline or partition is None:
            raise NotImplementedError("Encoder parallel requires a supported eager pipeline")
        mpipe = partition.mpipe
        if not mpipe and mesh_context.pp_rank != 0:
            # No vision modules or batch transport on downstream physical stages.
            _encoder_meshes(mesh_context, config.encoder_cp_size)
            return None
    return EncoderParallelRuntime(config=config, mesh_context=mesh_context, model=model,
                                  spec=spec, execution_options=execution_options or {}, mpipe=mpipe)
