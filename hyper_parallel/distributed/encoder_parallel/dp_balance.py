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
"""Cross-DP image-level load balancing (Encoder-DP rebalance) for pure-FSDP VLMs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn

from hyper_parallel.core.utils.communication import (
    differentiable_all_to_all_single,
    ensure_contiguous,
)
from hyper_parallel.distributed.encoder_parallel.config import EncoderParallelConfig
from hyper_parallel.distributed.encoder_parallel.contracts import DPEncoderBalanceAdapterSpec
from hyper_parallel.distributed.encoder_parallel.mesh import derive_reshaped_submesh


_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float32: 1,
    torch.float16: 2,
    torch.bfloat16: 3,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {code: dtype for dtype, code in _DTYPE_TO_CODE.items()}


@dataclass(frozen=True)
class DPImageRecord:
    """One image owned by a DP rank and scheduled across the balance group."""

    item_id: int
    owner_rank: int
    local_idx: int
    grid_h: int
    grid_w: int
    num_patches: int
    out_rows: int
    cost: float


def assign_dp_balance_buckets(
    records: Sequence[DPImageRecord],
    group_size: int,
) -> tuple[tuple[tuple[DPImageRecord, ...], ...], bool]:
    """Assign whole images to DP worker ranks via locality-preserving LPT scheduling.

    Each resulting bucket is sorted by ``(owner_rank, local_idx)`` so dispatched patches
    and returned projected features are contiguous per peer rank with zero extra copy.

    Args:
        records: Global image descriptors across the DP balance subgroup.
        group_size: Number of DP ranks in the balance subgroup.

    Returns:
        Tuple ``(buckets, is_identity_route)`` where ``is_identity_route`` is True when
        every image remains on its original ``owner_rank`` (allowing all-to-all bypass).
    """
    if group_size < 1:
        raise ValueError(f"group_size must be positive, got {group_size}")
    buckets: list[list[DPImageRecord]] = [[] for _ in range(group_size)]
    loads = [0.0] * group_size

    for record in records:
        if not isfinite(record.cost) or record.cost <= 0.0:
            raise ValueError(f"image work cost must be finite and positive, got {record.cost}")

    ordered = sorted(records, key=lambda rec: (-rec.cost, rec.owner_rank, rec.local_idx))
    for record in ordered:
        min_load = min(loads)
        if loads[record.owner_rank] == min_load:
            worker = record.owner_rank
        else:
            worker = min(range(group_size), key=lambda rank: (loads[rank], rank))
        buckets[worker].append(record)
        loads[worker] += record.cost

    sorted_buckets = tuple(
        tuple(sorted(bucket, key=lambda rec: (rec.owner_rank, rec.local_idx)))
        for bucket in buckets
    )
    is_identity = all(
        rec.owner_rank == worker
        for worker, bucket in enumerate(sorted_buckets)
        for rec in bucket
    )
    return sorted_buckets, is_identity


def _resolve_dp_dim_names(device_mesh: Any) -> tuple[str, ...]:
    """Extract the DP axis names from a HyperParallel DeviceMesh."""
    dim_names = tuple(getattr(device_mesh, "mesh_dim_names", None) or ())
    if "dp" in dim_names:
        return ("dp",)
    dp_dims = tuple(name for name in ("dp_replicate", "dp_shard") if name in dim_names)
    if dp_dims:
        return dp_dims
    if dim_names:
        return dim_names
    raise ValueError("cannot derive DP balance group from DeviceMesh without mesh_dim_names")


def _extract_local_grids(
    pixel_values: Tensor | None,
    image_grid_hw: Tensor | Sequence[Sequence[int]] | None,
    *,
    num_channels: int,
    patch_size: int,
) -> tuple[list[tuple[int, int]], int, str | None]:
    """Validate local image tensors on this rank without raising before cross-rank error sync."""
    has_pixels = pixel_values is not None and pixel_values.numel() > 0
    has_grids = image_grid_hw is not None and (
        image_grid_hw.numel() > 0 if isinstance(image_grid_hw, Tensor) else len(image_grid_hw) > 0
    )
    if has_pixels != has_grids:
        return [], 0, "pixel_values and image_grid_hw must both be provided or both be empty/None"
    if not has_pixels:
        return [], 0, None

    if isinstance(image_grid_hw, Tensor):
        if image_grid_hw.ndim != 2 or image_grid_hw.shape[1] != 2:
            return [], 0, f"image_grid_hw must have shape [N, 2], got {tuple(image_grid_hw.shape)}"
        raw_rows = image_grid_hw.detach().cpu().tolist()
    else:
        raw_rows = list(image_grid_hw)

    grids: list[tuple[int, int]] = []
    total_patches = 0
    for idx, pair in enumerate(raw_rows):
        if len(pair) != 2:
            return [], 0, f"image_grid_hw[{idx}] must have 2 elements"
        height, width = int(pair[0]), int(pair[1])
        if height <= 0 or width <= 0:
            return [], 0, f"image_grid_hw[{idx}] must be positive, got ({height}, {width})"
        grids.append((height, width))
        total_patches += height * width

    expected_shape = (total_patches, num_channels, patch_size, patch_size)
    if tuple(pixel_values.shape) != expected_shape:
        return [], 0, f"pixel_values must have shape {expected_shape}, got {tuple(pixel_values.shape)}"
    dtype_code = _DTYPE_TO_CODE.get(pixel_values.dtype, 0)
    if dtype_code == 0:
        return [], 0, f"unsupported pixel_values dtype for dp_balance: {pixel_values.dtype}"
    return grids, dtype_code, None


def _build_local_patch_offsets(grids: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return ``(start, stop)`` patch row ranges for each local image."""
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for height, width in grids:
        length = height * width
        offsets.append((cursor, cursor + length))
        cursor += length
    return offsets


def _safe_all_to_all_single(
    input_tensor: Tensor,
    input_splits: list[int],
    output_splits: list[int],
    group: Any,
    *,
    differentiable: bool,
) -> Tensor:
    """Run variable-split all-to-all with contiguous inputs and optional autograd."""
    contiguous = ensure_contiguous(input_tensor)
    if differentiable:
        return differentiable_all_to_all_single(
            contiguous,
            input_splits=input_splits,
            output_splits=output_splits,
            group=group,
        )
    out_total = sum(output_splits)
    output = torch.empty(
        (out_total, *contiguous.shape[1:]),
        dtype=contiguous.dtype,
        device=contiguous.device,
    )
    dist.all_to_all_single(
        output,
        contiguous,
        output_split_sizes=output_splits,
        input_split_sizes=input_splits,
        group=group,
    )
    return output


class DPEncoderBalancePlan:
    """Deferred per-microbatch executor bound to one :class:`DPEncoderBalanceRuntime`."""

    def __init__(self, runtime: "DPEncoderBalanceRuntime") -> None:
        """Bind the static topology and bridge owned by ``runtime``."""
        self.runtime = runtime
        self.last_is_identity_route: bool | None = None
        self.last_buckets: tuple[tuple[DPImageRecord, ...], ...] = ()

    def _gather_group_metadata(
        self,
        local_grids: Sequence[tuple[int, int]],
        dtype_code: int,
        local_error: str | None,
        device: torch.device,
    ) -> tuple[list[int], torch.dtype, bool, list[list[tuple[int, int]]]]:
        """Exchange image counts, dtype, validation status, and grids as pure int64 tensors."""
        runtime = self.runtime
        group_size = runtime.group_size
        local_count = len(local_grids)

        meta = torch.tensor(
            [local_count, dtype_code, int(local_error is not None)],
            dtype=torch.int64,
            device=device,
        )
        if dist.is_initialized() and group_size > 1:
            gathered_meta = [torch.empty_like(meta) for _ in range(group_size)]
            dist.all_gather(gathered_meta, meta, group=runtime.balance_group)
        else:
            gathered_meta = [meta]

        counts = [int(entry[0].item()) for entry in gathered_meta]
        dtype_codes = [int(entry[1].item()) for entry in gathered_meta if int(entry[1].item()) != 0]
        group_error = any(int(entry[2].item()) != 0 for entry in gathered_meta)
        group_has_images = sum(counts) > 0

        global_active = group_has_images
        global_error = group_error
        if dist.is_initialized() and runtime.global_group is not None and runtime.global_size > group_size:
            global_flags = torch.tensor(
                [int(group_has_images), int(group_error)],
                dtype=torch.int64,
                device=device,
            )
            dist.all_reduce(global_flags, op=dist.ReduceOp.MAX, group=runtime.global_group)
            global_active = bool(global_flags[0].item())
            global_error = bool(global_flags[1].item())

        if global_error:
            raise ValueError(
                f"invalid dp_balance image input: {local_error or 'another DP rank rejected its image batch'}"
            )
        if len(set(dtype_codes)) > 1:
            raise ValueError(f"inconsistent pixel_values dtypes across DP balance group: {dtype_codes}")

        first_param = next(runtime.bridge.vision_module.parameters(), None)
        default_dtype = first_param.dtype if first_param is not None else torch.float32
        pixel_dtype = _CODE_TO_DTYPE[dtype_codes[0]] if dtype_codes else default_dtype

        if not group_has_images:
            return counts, pixel_dtype, global_active, [[] for _ in range(group_size)]

        max_count = max(counts)
        padded_grid = torch.zeros((max_count, 2), dtype=torch.int64, device=device)
        if local_count > 0:
            padded_grid[:local_count] = torch.tensor(local_grids, dtype=torch.int64, device=device)

        if dist.is_initialized() and group_size > 1:
            gathered_grids = [torch.empty_like(padded_grid) for _ in range(group_size)]
            dist.all_gather(gathered_grids, padded_grid, group=runtime.balance_group)
        else:
            gathered_grids = [padded_grid]

        all_grids: list[list[tuple[int, int]]] = []
        for rank_idx, (count, grid_tensor) in enumerate(zip(counts, gathered_grids)):
            del rank_idx
            rows = grid_tensor[:count].cpu().tolist() if count > 0 else []
            all_grids.append([(int(pair[0]), int(pair[1])) for pair in rows])
        return counts, pixel_dtype, global_active, all_grids

    def _build_global_records(
        self,
        all_grids: Sequence[Sequence[tuple[int, int]]],
    ) -> tuple[DPImageRecord, ...]:
        """Build deterministic per-image work items across the balance group."""
        bridge = self.runtime.bridge
        use_flops = self.runtime.config.balance_cost == "encoder_flops"
        records: list[DPImageRecord] = []
        item_id = 0
        for owner_rank, grids in enumerate(all_grids):
            for local_idx, (height, width) in enumerate(grids):
                num_patches = height * width
                out_rows = int(bridge.compute_output_rows(height, width))
                cost = (
                    float(bridge.estimate_work_cost(height, width))
                    if use_flops
                    else float(num_patches * num_patches)
                )
                records.append(
                    DPImageRecord(
                        item_id=item_id,
                        owner_rank=owner_rank,
                        local_idx=local_idx,
                        grid_h=height,
                        grid_w=width,
                        num_patches=num_patches,
                        out_rows=out_rows,
                        cost=cost,
                    )
                )
                item_id += 1
        return tuple(records)

    def _run_identity_local(
        self,
        vision_module: Any,
        pixel_values: Tensor | None,
        local_grids: Sequence[tuple[int, int]],
        pixel_dtype: torch.dtype,
        device: torch.device,
    ) -> Any:
        """Execute purely local encoding/projection without any all-to-all communication."""
        bridge = self.runtime.bridge
        out_width = vision_module.output_hidden_size
        if not local_grids:
            dummy_pixels, dummy_hw = vision_module.make_dummy_inputs(device, pixel_dtype)
            dummy_feats, _ = vision_module.forward_local(dummy_pixels, dummy_hw)
            anchor = dummy_feats.sum() * 0.0 if dummy_feats.requires_grad else None
            return bridge.make_output(
                features=dummy_feats.new_empty((0, out_width)),
                image_token_counts=(),
                merged_grid_hw=(),
                grad_anchor=anchor,
            )

        features, merged_grids = vision_module.forward_local(pixel_values, local_grids)
        token_counts = tuple(
            bridge.compute_output_rows(height, width) for height, width in local_grids
        )
        return bridge.make_output(
            features=features,
            image_token_counts=token_counts,
            merged_grid_hw=merged_grids,
            grad_anchor=None,
        )

    def execute(
        self,
        vision_module: Any,
        pixel_values: Tensor | None,
        image_grid_hw: Tensor | Sequence[Sequence[int]] | None,
        *,
        force_dummy_on_empty: bool = False,
    ) -> Any:
        """Run the 6-step cross-DP image rebalance, local encode/project, and feature return."""
        runtime = self.runtime
        bridge = runtime.bridge
        group_size = runtime.group_size
        g_rank = runtime.group_rank
        out_width = vision_module.output_hidden_size

        local_grids, dtype_code, local_error = _extract_local_grids(
            pixel_values,
            image_grid_hw,
            num_channels=vision_module.num_channels,
            patch_size=vision_module.patch_size,
        )
        first_param = next(vision_module.parameters(), None)
        device = (
            pixel_values.device
            if pixel_values is not None and pixel_values.numel() > 0
            else (first_param.device if first_param is not None else torch.device("cpu"))
        )

        counts, pixel_dtype, global_active, all_grids = self._gather_group_metadata(
            local_grids, dtype_code, local_error, device
        )
        if not global_active and not force_dummy_on_empty:
            self.last_is_identity_route = True
            self.last_buckets = tuple(() for _ in range(group_size))
            return bridge.make_output(
                features=torch.empty((0, out_width), dtype=pixel_dtype, device=device),
                image_token_counts=(),
                merged_grid_hw=(),
                grad_anchor=None,
            )

        if sum(counts) == 0:
            self.last_is_identity_route = True
            self.last_buckets = tuple(() for _ in range(group_size))
            return self._run_identity_local(vision_module, None, (), pixel_dtype, device)

        records = self._build_global_records(all_grids)
        buckets, is_identity = assign_dp_balance_buckets(records, group_size)
        self.last_is_identity_route = is_identity
        self.last_buckets = buckets

        if is_identity or group_size == 1 or not dist.is_initialized():
            return self._run_identity_local(vision_module, pixel_values, local_grids, pixel_dtype, device)

        # Step 3: Non-differentiable patch dispatch ordered by (worker_rank, local_idx).
        local_offsets = _build_local_patch_offsets(local_grids)
        send_chunks: list[Tensor] = []
        send_patch_splits: list[int] = []
        for worker in range(group_size):
            worker_items = [rec for rec in buckets[worker] if rec.owner_rank == g_rank]
            split_patches = 0
            for rec in worker_items:
                start, stop = local_offsets[rec.local_idx]
                send_chunks.append(pixel_values[start:stop])
                split_patches += rec.num_patches
            send_patch_splits.append(split_patches)

        if send_chunks:
            send_pixels = torch.cat(send_chunks, dim=0)
        else:
            send_pixels = torch.empty(
                (0, vision_module.num_channels, vision_module.patch_size, vision_module.patch_size),
                dtype=pixel_dtype,
                device=device,
            )

        my_bucket = buckets[g_rank]
        recv_patch_splits = [
            sum(rec.num_patches for rec in my_bucket if rec.owner_rank == owner)
            for owner in range(group_size)
        ]
        with torch.no_grad():
            recv_pixels = _safe_all_to_all_single(
                send_pixels,
                send_patch_splits,
                recv_patch_splits,
                runtime.balance_group,
                differentiable=False,
            )
        del send_pixels, send_chunks

        # Step 4: Local packed ViT + PerceptionConvProjector (with dummy pass for empty buckets).
        if my_bucket:
            assigned_hw = tuple((rec.grid_h, rec.grid_w) for rec in my_bucket)
            local_out, _ = vision_module.forward_local(recv_pixels, assigned_hw)
            local_requires_grad = local_out.requires_grad
            local_anchor = local_out.sum() * 0.0 if local_requires_grad else None
        else:
            dummy_pixels, dummy_hw = vision_module.make_dummy_inputs(device, pixel_dtype)
            dummy_feats, _ = vision_module.forward_local(dummy_pixels, dummy_hw)
            local_requires_grad = dummy_feats.requires_grad
            local_out = (
                dummy_feats.sum().reshape(1, 1).expand(0, out_width)
                if local_requires_grad
                else dummy_feats.new_empty((0, out_width))
            )
            local_anchor = dummy_feats.sum() * 0.0 if local_requires_grad else None

        # Step 5: Return projected visual features to original owner ranks.
        # my_bucket is already sorted by (owner_rank, local_idx), so local_out is contiguous per destination.
        send_feat_splits = [
            sum(rec.out_rows for rec in my_bucket if rec.owner_rank == owner)
            for owner in range(group_size)
        ]
        received_records: list[DPImageRecord] = []
        recv_feat_splits: list[int] = []
        for worker in range(group_size):
            from_worker = [rec for rec in buckets[worker] if rec.owner_rank == g_rank]
            received_records.extend(from_worker)
            recv_feat_splits.append(sum(rec.out_rows for rec in from_worker))

        returned = _safe_all_to_all_single(
            local_out,
            send_feat_splits,
            recv_feat_splits,
            runtime.balance_group,
            differentiable=local_requires_grad,
        )

        # Step 6: Unpack returned slices back into this rank's original local_idx order.
        if received_records:
            row_splits = [rec.out_rows for rec in received_records]
            chunks = returned.split(row_splits, dim=0)
            ordered_chunks: list[Tensor | None] = [None] * len(local_grids)
            for rec, chunk in zip(received_records, chunks):
                ordered_chunks[rec.local_idx] = chunk
            final_features = torch.cat(ordered_chunks, dim=0)
        else:
            final_features = returned.new_empty((0, out_width))

        # Keep returned attached on empty-owner ranks so backward always triggers reverse all_to_all_single.
        grad_anchor: Tensor | None = None
        if local_requires_grad:
            grad_anchor = returned.sum() * 0.0
            if local_anchor is not None:
                grad_anchor = grad_anchor + local_anchor

        token_counts = tuple(
            bridge.compute_output_rows(height, width) for height, width in local_grids
        )
        merged_grids = tuple(
            bridge.compute_merged_grid(height, width) for height, width in local_grids
        )
        return bridge.make_output(
            features=final_features,
            image_token_counts=token_counts,
            merged_grid_hw=merged_grids,
            grad_anchor=grad_anchor,
        )


class DPEncoderBalanceBatchTransport:
    """Attach a deferred :class:`DPEncoderBalancePlan` to Omni microbatches for pure-DP/FSDP."""

    def __init__(self, *, runtime: "DPEncoderBalanceRuntime") -> None:
        """Bind the DP balance runtime."""
        self.runtime = runtime

    def __call__(
        self,
        batch: Mapping[str, Any] | None,
        broadcaster: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Move the local batch to device and attach a fresh deferred rebalance plan."""
        device_batch = broadcaster.broadcast(batch, broadcast_all_fields=True)
        return device_batch, {"encoder_parallel_plan": self.runtime.create_deferred_plan()}


class DPEncoderBalanceRuntime:
    """Own DP subgroup topology for cross-DP image-level load balancing under pure FSDP."""

    def __init__(
        self,
        *,
        config: EncoderParallelConfig,
        mesh_context: Any,
        model: nn.Module,
        spec: DPEncoderBalanceAdapterSpec,
        execution_options: Mapping[str, Any],
    ) -> None:
        """Validate pure-DP/FSDP topology and derive the DP balance process group."""
        if config.mode != "dp_balance":
            raise ValueError(f"DPEncoderBalanceRuntime requires mode='dp_balance', got {config.mode!r}")
        if execution_options.get("compile_enabled"):
            raise NotImplementedError("dp_balance currently requires compile.enabled=false")
        if execution_options.get("validate_placement"):
            raise NotImplementedError("dp_balance currently requires model.validate_placement=false")

        unsupported = {
            name: getattr(mesh_context, f"{name}_size", 1)
            for name in ("tp", "cp", "ep", "pp")
            if getattr(mesh_context, f"{name}_size", 1) != 1
        }
        if unsupported:
            raise ValueError(
                "encoder_parallel.mode='dp_balance' requires pure DP/FSDP (tp=cp=ep=pp=1); "
                f"got {unsupported}"
            )

        dp_size = int(getattr(mesh_context, "dp_size", 1))
        if dp_size < 1:
            raise ValueError(f"mesh_context.dp_size must be positive, got {dp_size}")
        group_size = dp_size if config.dp_group_size is None else int(config.dp_group_size)
        if group_size > dp_size or dp_size % group_size != 0:
            raise ValueError(
                f"encoder_parallel.dp_group_size ({group_size}) must divide dp_size ({dp_size})"
            )

        self.config = config
        self.mesh_context = mesh_context
        self.model = model
        self.spec = spec
        self.bridge = spec.bind(model)
        self.global_size = dp_size
        self.group_size = group_size

        device_mesh = getattr(mesh_context, "device_mesh", None)
        if device_mesh is not None:
            dp_dims = _resolve_dp_dim_names(device_mesh)
            if len(dp_dims) == 1:
                dim_names = tuple(getattr(device_mesh, "mesh_dim_names", None) or ())
                dp_flat = device_mesh if len(dim_names) == 1 else device_mesh[dp_dims[0]]
            else:
                dp_flat = device_mesh[dp_dims].flatten("encoder_dp_global")
            self.global_mesh = dp_flat
            self.global_group = dp_flat.get_group()
            if group_size == dp_size:
                self.balance_mesh = dp_flat
            else:
                reshaped = derive_reshaped_submesh(
                    device_mesh,
                    source_dims=dp_dims,
                    target_sizes=(dp_size // group_size, group_size),
                    target_names=("encoder_dp_outer", "encoder_dp_balance"),
                )
                self.balance_mesh = reshaped["encoder_dp_balance"]
            self.balance_group = self.balance_mesh.get_group()
            self.group_rank = int(self.balance_mesh.get_local_rank())
        else:
            self.global_mesh = None
            self.global_group = None
            self.balance_mesh = None
            self.balance_group = None
            self.group_rank = int(getattr(mesh_context, "dp_rank", 0)) % group_size

    def create_deferred_plan(self) -> DPEncoderBalancePlan:
        """Create one per-microbatch rebalance plan executed inside vision forward."""
        return DPEncoderBalancePlan(self)

    def create_batch_transport(self) -> DPEncoderBalanceBatchTransport:
        """Return the batch transport hooked into :class:`OmniParallelBatch`."""
        return DPEncoderBalanceBatchTransport(runtime=self)


__all__ = [
    "DPEncoderBalanceBatchTransport",
    "DPEncoderBalancePlan",
    "DPEncoderBalanceRuntime",
    "DPImageRecord",
    "assign_dp_balance_buckets",
]
