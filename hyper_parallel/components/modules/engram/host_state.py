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
"""Host Engram table ownership across materialization, optimization and checkpoint lifecycle."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
import logging
import os
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.core.utils.clip_grad import (
    build_norm_shard_plan,
    dense_grad_norm_sq_and_refs,
    scale_grad_refs_,
)
from hyper_parallel.components.modules.engram.parallel_engram import (
    sparse_sum_same_ep,
    stage_check,
    stage_reduce_scalar,
)
from hyper_parallel.models.external_state import (
    CheckpointRuntime,
    CheckpointTensorShard,
    ExternalBuildContext,
    ExternalLoadContext,
    ExternalMaterializationResult,
    GradientPreparation,
)
from hyper_parallel.components.modules.engram.host_checkpoint import (
    HostSidecarLoadPlan,
    after_checkpoint_load,
    after_weights_only_load,
    before_checkpoint_load,
    before_checkpoint_save,
)
from hyper_parallel.components.modules.engram.host_source import materialize_owner_rows
from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.components.modules.engram.host_optimizer import (
    HostSparseOptimizerCoordinator,
)

logger = logging.getLogger(__name__)

_BYTES_PER_GIB = 1 << 30
_HOST_WEIGHT_WARNING_GIB = 500


class HostEngramState:
    """Own final CPU table parameters for this pipeline stage."""

    supports_async_checkpoint = False

    def __init__(self, model: nn.Module, tables: Mapping[str, HostEngramTable], mesh_context: Any) -> None:
        """Record final local table identities and the stage mesh."""
        self.model = model
        self.tables = dict(sorted(tables.items()))
        self.mesh_context = mesh_context
        self.global_sharding = False
        for table in self.tables.values():
            table.mesh_context = mesh_context
        self.parameters = {f"{fqn}.weight": table.weight for fqn, table in self.tables.items()}
        self.optimizer = None
        self.sparse_optimizer = None
        self.norm_shard_plan = None

    def check_identities(self) -> None:
        """Reject FSDP, loading or dtype conversion that replaced a Host parameter."""
        named = dict(self.model.named_parameters(remove_duplicate=False))
        for fqn, parameter in self.parameters.items():
            table = self.tables[fqn.removesuffix(".weight")]
            if (named.get(fqn) is not parameter or parameter.device.type != "cpu"
                    or parameter.dtype != torch.float32
                    or tuple(parameter.shape) != (table.rows_per_owner, table.width)):
                raise RuntimeError(f"Host Engram parameter identity or device changed: {fqn}")

    def weight_digests(self) -> dict[str, str]:
        """Fingerprint owner-local row bytes around ordinary model initialization."""
        self.check_identities()
        return {
            fqn: hashlib.sha256(memoryview(parameter.detach().contiguous().numpy()).cast("B")).hexdigest()
            for fqn, parameter in self.parameters.items()
        }

    def checkpoint_tensor_shards(self) -> dict[str, CheckpointTensorShard]:
        """Expose owner-local rows and padding to checkpoint verification tools."""
        self.check_identities()
        return {
            f"{fqn}.weight": CheckpointTensorShard(
                tensor=table.weight,
                global_shape=(table.physical_rows, table.width),
                offsets=(table.global_row_start, 0),
                logical_shape=(table.logical_rows, table.width),
            )
            for fqn, table in self.tables.items()
        }

    def materialize(self, context: ExternalLoadContext) -> ExternalMaterializationResult:
        """Install owner-local CPU rows, optionally slicing safetensors by row.

        The weight-size warning estimates node usage assuming equally sized shards across local workers.

        Args:
            context: Build or load lifecycle context.
        """
        if os.environ.get("LOCAL_RANK", "0") == "0":
            local_workers = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
            shard_bytes = sum(weight.numel() * weight.element_size() for weight in self.parameters.values())
            estimated_bytes = shard_bytes * local_workers
            if estimated_bytes >= _HOST_WEIGHT_WARNING_GIB * _BYTES_PER_GIB:
                logger.warning(
                    "Host Engram weights are estimated at %d bytes across %d local workers "
                    "(warning threshold %d GiB). These large tables may cause a host OOM and crash the node.",
                    estimated_bytes, local_workers, _HOST_WEIGHT_WARNING_GIB,
                )
        source_keys = materialize_owner_rows(self.model, self.tables, context)
        self.check_identities()
        return ExternalMaterializationResult(frozenset(self.parameters), source_keys)

    def materialize_for_recovery(self) -> None:
        """Allocate owner-local CPU receive storage without reading or initializing weights."""
        for table in self.tables.values():
            if table.weight.is_meta:
                rows = torch.empty_like(table.weight, device="cpu")
                torch.utils.swap_tensors(table.weight, nn.Parameter(rows, requires_grad=table.weight.requires_grad))
        self.check_identities()

    def recovery_replica_ranks(self, rank: int) -> set[int]:
        """Derive same-owner replicas from the mesh used to synchronize sparse gradients."""
        if self.global_sharding:
            return {rank}
        mesh = self.mesh_context
        if mesh is None or mesh.device_mesh is None:
            return {rank}
        moe = mesh.fsdp_moe_mesh
        if moe is None:
            return set(mesh.device_mesh.rank_list)
        ranks = tuple(moe.rank_list)
        own = np.unravel_index(ranks.index(rank), moe.mesh_shape)
        return {
            peer for peer, coordinate in zip(ranks, np.ndindex(moe.mesh_shape))
            if all(name in ("edp_shard", "edp_replicate") or coordinate[axis] == own[axis]
                   for axis, name in enumerate(moe.mesh_dim_names))
        }

    def recovery_schema(self) -> tuple:
        """Describe CPU table row ownership without copying table or moment values."""
        return tuple(
            (fqn, table.global_row_start, table.rows_per_owner, table.logical_rows,
             table.physical_rows, table.width, table.ep_size)
            for fqn, table in self.tables.items()
        )

    def reset_after_recovery(self) -> None:
        """Discard sparse iteration state after the surviving worker has stopped."""
        for table in self.tables.values():
            table.clear_step()
        if self.optimizer is not None:
            self.optimizer.state = "ACCUMULATING"
        self.norm_shard_plan = None

    def build_optimizer(self, optimizer_config: Any, *, wrap_dense: Callable[[Any], Any]) -> Any:
        """Build dense optimizer once, then combine it with CPU SparseAdam.

        Args:
            optimizer_config: Dense optimizer configuration.
        """
        host_ids = {id(parameter) for parameter in self.parameters.values()}
        dense_raw = optimizer_config.target.build(
            model=self.model, excluded_param_ids=host_ids,
        ).get_optimizer()
        dense_ids = {id(param) for group in dense_raw.param_groups for param in group["params"]}
        all_ids = {id(param) for param in self.model.parameters() if param.requires_grad}
        if dense_ids & host_ids or dense_ids | host_ids != all_ids:
            raise ValueError("Dense and Host optimizers do not partition trainable parameters")
        dense = wrap_dense(dense_raw)
        hparams = getattr(getattr(self.model, "config", None), "engram_sparse_adam_config", None)
        if hparams is None:
            hparams = {"lr": 1.0e-3}
        sparse = torch.optim.SparseAdam(list(self.parameters.values()), **hparams) if self.parameters else None
        self.optimizer = HostSparseOptimizerCoordinator(dense, sparse, self.tables)
        self.sparse_optimizer = sparse
        return self.optimizer

    def optimizer_for_dcp(self) -> Any:
        """Return the dense optimizer that owns the DCP state."""
        return self.optimizer.optimizer_for_dcp()

    def before_checkpoint_save(self, runtime: CheckpointRuntime) -> None:
        """Write and verify CPU owner sidecars before dense DCP save.

        Args:
            runtime: Checkpoint runtime and topology context.
        """
        before_checkpoint_save(self, runtime)

    def before_checkpoint_load(self, runtime: CheckpointRuntime) -> HostSidecarLoadPlan:
        """Validate all Host files before dense DCP state is read.

        Args:
            runtime: Checkpoint runtime and topology context.
        """
        return before_checkpoint_load(self, runtime)

    def after_checkpoint_load(self, runtime: CheckpointRuntime, load_plan: HostSidecarLoadPlan) -> None:
        """Restore this rank's owner rows and optional sparse moments.

        Args:
            runtime: Checkpoint runtime and topology context.
            load_plan: Validated sidecar schema from this restore attempt.
        """
        after_checkpoint_load(self, runtime, load_plan)

    def after_weights_only_load(self) -> None:
        """Reset sparse moments after a weights-only restore."""
        after_weights_only_load(self)

    def is_sparse_norm_representative(self) -> bool:
        """Count each owner's synchronized row gradient on one edp replica."""
        if self.global_sharding:
            return True
        mesh = self.mesh_context
        if mesh is None or mesh.device_mesh is None or not dist.is_initialized():
            return True
        moe = mesh.fsdp_moe_mesh
        if moe is None:
            return dist.get_rank() == min(mesh.device_mesh.rank_list)
        return all(moe.get_local_rank(name) == 0 for name in
                   ("edp_shard", "edp_replicate") if name in (moe.mesh_dim_names or ()))

    def _prepare_sparse_rows(self, gradient_divisor: float = 1.0) -> None:
        """Coalesce and synchronize each table before the shared failure gate."""
        mesh = self.mesh_context
        failed = False
        denominator = 1 if mesh is None else (
            mesh.dp_size * mesh.cp_size * (1 if mesh.loss_parallel else mesh.tp_size)
        )
        for table in self.tables.values():
            try:
                started = time.perf_counter()
                local = table.coalesce_pending()
                table.coalesce_seconds += time.perf_counter() - started
                local_bad = False
            except (ValueError, IndexError) as exc:
                logger.error("Host sparse local row validation failed: %s", exc)
                local = None
                local_bad = True
            if stage_check(local_bad, mesh):
                failed = True
                break
            # World routing has already delivered every contribution to its sole owner.
            synced = local.coalesce() if self.global_sharding else sparse_sum_same_ep(local, mesh, table.width)
            synced_nnz = synced._nnz()  # pylint: disable=protected-access
            table.max_synced_nnz = max(table.max_synced_nnz, synced_nnz)
            if stage_check(synced_nnz > table.max_sparse_rows_per_step or
                           not bool(torch.isfinite(synced.values()).all()), mesh):
                failed = True
                break
            table.pending = torch.sparse_coo_tensor(
                synced.indices(), synced.values() / (denominator * gradient_divisor), synced.shape,
            ).coalesce()
        if mesh is not None and mesh.pp_size > 1:
            device_type = mesh.device_mesh.device_type
            failure_flag = torch.tensor(int(failed), device=torch.device(device_type))
            dist.all_reduce(failure_flag, op=dist.ReduceOp.MAX)
            failed = bool(failure_flag.item())
        if failed:
            raise RuntimeError("Host sparse gradient validation failed")

    def _combined_gradient_norm(self) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Count each dense shard and synchronized sparse owner exactly once."""
        mesh = self.mesh_context
        if self.norm_shard_plan is None:
            self.norm_shard_plan = build_norm_shard_plan(
                self.model, self.parameters.values(), mesh,
            )
        dense_sq, dense_refs = dense_grad_norm_sq_and_refs(
            self.model, self.parameters.values(), self.norm_shard_plan, mesh,
        )
        sparse_sq = torch.zeros_like(dense_sq)
        if self.is_sparse_norm_representative():
            for table in self.tables.values():
                sparse_sq.add_(table.pending.values().square().sum().to(dense_sq.device))
        stage_reduce_scalar(sparse_sq, mesh)
        global_sq = dense_sq + sparse_sq
        if mesh is not None and mesh.pp_size > 1:
            dist.all_reduce(global_sq, op=dist.ReduceOp.SUM)
            global_sq.div_(mesh.dp_size * mesh.cp_size * mesh.tp_size)
        if not bool(torch.isfinite(global_sq)):
            raise RuntimeError("Non-finite combined Engram gradient norm")
        global_norm = global_sq.sqrt()
        if mesh is not None and dist.is_initialized() and dist.get_world_size() > 1:
            # Replica owners need bitwise-identical clipping even if floating-point
            # reductions on different mesh groups round differently.
            dist.broadcast(global_norm, src=0)
        return global_norm, dense_refs

    def prepare_optimizer_step(self, *, max_norm: float, gradient_divisor: float = 1.0) -> GradientPreparation:
        """Normalize owned sparse gradients, then clip jointly with dense gradients.

        Args:
            max_norm: Joint clipping threshold; nonpositive disables clipping.
            gradient_divisor: Step divisor for sparse gradients only; Trainer has
                already normalized dense gradients. Defaults to no normalization.
        """
        if self.optimizer is None or self.optimizer.state != "ACCUMULATING":
            raise RuntimeError("Host gradient preparation requires ACCUMULATING state")
        self._prepare_sparse_rows(gradient_divisor)
        norm, dense_refs = self._combined_gradient_norm()
        coefficient = (torch.clamp(max_norm / (norm + 1.0e-6), max=1.0)
                       if max_norm > 0 else torch.ones_like(norm))
        scale_grad_refs_(dense_refs, coefficient)
        cpu_coefficient = coefficient.cpu()
        for table in self.tables.values():
            sparse = table.pending
            table.pending = torch.sparse_coo_tensor(
                sparse.indices(), sparse.values() * cpu_coefficient, sparse.shape,
            ).coalesce()
        self.optimizer.state = "PREPARED"
        return GradientPreparation(norm, coefficient, norm * coefficient)


def _validate_host_source_layout(target: str, layout: Any, ep_size: int) -> None:
    """Require the planner's sole EP row shard and reject any second shard."""
    if ep_size == 1:
        if layout is not None and any(isinstance(place, Shard) for place in layout[0]):
            raise ValueError(f"EP1 Host Engram cannot be sharded: {target}")
        return
    if layout is None:
        raise ValueError(f"Missing EP source layout for {target}")
    placements, source_mesh = layout
    dim_names = source_mesh.mesh_dim_names or ()
    if len(placements) != len(dim_names) or sum(
            name == "ep" and isinstance(place, Shard) and place.dim == 0
            for name, place in zip(dim_names, placements)) != 1:
        raise ValueError(f"Host Engram requires exactly one EP Shard(0): {target}")
    if any(isinstance(place, Shard) and name != "ep" for name, place in zip(dim_names, placements)):
        raise ValueError(f"Host Engram has an unexpected second shard: {target}")


def _validate_host_model_mode(model: nn.Module, tables: Mapping[str, HostEngramTable],
                              context: ExternalBuildContext) -> bool:
    """Reject mixed device/Host replacements and unsupported build settings."""
    backend = getattr(getattr(model, "config", None), "engram_storage_backend", "device")
    if backend not in ("device", "host"):
        raise ValueError("engram_storage_backend must be 'device' or 'host'")
    if not tables and backend != "host":
        return False
    if backend != "host":
        raise ValueError("HostEngramModule requires engram_storage_backend='host'")
    from hyper_parallel.components.modules.engram import EngramModule  # pylint: disable=C0415
    if any(isinstance(module, EngramModule)
           and not isinstance(module.embed, HostEngramTable)
           for module in model.modules()):
        raise ValueError("Host Engram configuration still contains a device replacement")
    if (context.validate_placement or context.init_device is None
            or context.model_init_dtype not in (torch.float32, torch.bfloat16)):
        raise ValueError("Host Engram requires meta production build with model_init_dtype=float32 or bfloat16")
    return True


def _bind_global_tables(model, tables, context, ep_size: int) -> None:
    """Repartition meta rows before materialization, preserving planner parameter identities."""
    mesh = context.mesh_context
    if mesh is None or not dist.is_initialized():
        raise ValueError("Global Host Engram requires an initialized distributed mesh")
    world = dist.get_world_size()
    if mesh.pp_size != 1 or mesh.tp_size != 1 or mesh.dp_size * mesh.cp_size != world:
        raise ValueError("Global Host Engram requires PP1, TP1 and DP * CP equal to world size")
    for fqn, table in tables.items():
        weight = table.weight
        if (not weight.is_meta or weight.dtype != torch.float32 or weight.ndim != 2
                or weight.size(0) * ep_size != table.physical_rows or weight.size(1) != table.width):
            raise ValueError(f"Expected an EP-sharded FP32 meta table for {fqn}")
    for fqn, table in tables.items():
        rows = (table.logical_rows + world - 1) // world
        shard = nn.Parameter(table.weight.new_empty((rows, table.width)), requires_grad=table.weight.requires_grad)
        torch.utils.swap_tensors(table.weight, shard)
        table.physical_rows = rows * world
        parent = model.get_submodule(fqn.rpartition(".")[0])
        if hasattr(parent, "padded_num_embeddings"):
            parent.padded_num_embeddings = table.physical_rows
        table.bind_planned_shard(ep_rank=dist.get_rank(), ep_size=world, ep_group=dist.group.WORLD,
                                 compute_dtype=context.model_init_dtype)


def build_engram_external_state(model: nn.Module,
                                     context: ExternalBuildContext) -> HostEngramState | None:
    """Bind every Host table to the EP row interval selected by the planner.

    Args:
        model: Model being built or inspected.
        context: Build or load lifecycle context.
    """
    tables = {
        fqn: module for fqn, module in model.named_modules()
        if isinstance(module, HostEngramTable)
    }
    global_sharding = getattr(getattr(model, "config", None), "engram_global_sharding", False)
    if not isinstance(global_sharding, bool):
        raise ValueError("engram_global_sharding must be a boolean")
    if not _validate_host_model_mode(model, tables, context):
        if global_sharding:
            raise ValueError("Global Host Engram requires engram_storage_backend='host'")
        return None
    mesh = context.mesh_context
    ep_size = mesh.ep_size if mesh is not None else 1
    for fqn in tables:
        target = f"{fqn}.weight"
        layout = (context.source_shard_info or {}).get(target)
        _validate_host_source_layout(target, layout, ep_size)
    if global_sharding:
        _bind_global_tables(model, tables, context, ep_size)
        state = HostEngramState(model, tables, mesh)
        state.global_sharding = True
        return state
    ep_rank = mesh.ep_rank if mesh is not None else 0
    ep_mesh = mesh.fsdp_moe_mesh["ep"] if ep_size > 1 else None
    if ep_mesh is not None:
        ep_rank = ep_mesh.get_local_rank()
    for table in tables.values():
        table.bind_planned_shard(
            ep_rank=ep_rank, ep_size=ep_size,
            ep_group=ep_mesh.get_group() if ep_mesh is not None else None,
            compute_dtype=context.model_init_dtype,
        )
    return HostEngramState(model, tables, mesh)
