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
"""Engram parameter ownership, device lookup and local fusion."""
from __future__ import annotations

import logging
from collections.abc import Mapping
from math import isfinite
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components.ops import engram_gate, ops
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed.module_binding import ParallelBinding, ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.distributed.vocab_parallel import VocabPartition, vocab_lookup

from .host_engram_table import HostEngramTable
from .ngram_hash_mapping import NgramHashMapping
from .parallel_engram import aligned_hash_ids, local_token_mask

logger = logging.getLogger(__name__)


def engram_sharding(*, module: nn.Module, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """Own replicated fusion weights and VP rows without splitting the fusion projection."""
    del module_fqn, member
    replicated = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    params = {name: dict(replicated) for name, _ in module.named_parameters()}
    if context.axis_sizes.get("vp", 1) > 1:
        params["embed.weight"]["vp"] = Shard(0)
    return ModuleShardingSpec(params=params, in_src={}, in_dst={}, is_boundary=False)


def validate_engram_layout(*, module: nn.Module, sharding: Any, context: Any) -> None:
    """Reject unsupported row partitions and fusion layouts before binding communication."""
    expected = engram_sharding(module=module, module_fqn="", member=None, context=context)
    target = getattr(context, "module_fqn", "") or type(module).__name__
    if not isinstance(getattr(context, "sequence_parallel", False), bool):
        raise ValueError(f"{target}: Engram requires a boolean sequence_parallel setting")
    if set(sharding.params) != set(expected.params):
        raise ValueError(f"{target}: Engram parameters {set(sharding.params)} must match {set(expected.params)}")
    for name, required in expected.params.items():
        actual = sharding.params[name]
        if any(actual.get(axis, Replicate()) != required.get(axis, Replicate())
               for axis in set(actual) | set(required)):
            raise ValueError(f"{target}.{name}: Engram layout {actual!r} must match {required!r}")
    rows, logical = module.padded_num_embeddings, module.logical_num_embeddings
    vp_size = context.axis_sizes.get("vp", 1)
    if not 0 < logical <= rows or rows % vp_size:
        raise ValueError(f"{target}: Engram requires 0 < logical rows ({logical}) <= physical rows ({rows}) "
                         f"and physical rows divisible by vp_size={vp_size}")


class _LocalRowEmbedding(nn.Embedding):
    """Consume owner-local row indices while preserving ordinary child/FSDP hooks."""

    @classmethod

    def adopt(cls, source: nn.Embedding) -> "_LocalRowEmbedding":
        """Preserve the source Parameter identity without initializing or copying weights."""
        if source.padding_idx is not None or source.max_norm is not None or source.scale_grad_by_freq or source.sparse:
            raise ValueError("Engram requires an unpadded dense embedding without in-place row normalization")
        if isinstance(source, cls):
            return source
        result = cls(source.num_embeddings, source.embedding_dim, _weight=source.weight,
                     _freeze=not source.weight.requires_grad)
        result.weight = source.weight
        result.training = source.training
        return result

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # pylint: disable=redefined-builtin
        """Look up already-routed local rows without a second global-vocabulary redistribution."""
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        return F.embedding(input, weight)


class _ReplicatedProjection(nn.Linear):
    """Consume local lookup results while retaining the projection's FSDP hooks."""

    @classmethod
    def adopt(cls, source: nn.Module) -> nn.Module:
        """Preserve existing projection parameters without allocating a second weight."""
        # Preserve custom Linear subclasses with their own forward implementations.
        # pylint: disable-next=unidiomatic-typecheck
        if type(source) is not nn.Linear:
            return source
        result = cls(
            source.in_features, source.out_features, bias=source.bias is not None,
            dtype=source.weight.dtype, device="meta",
        )
        result.weight = source.weight
        result.bias = source.bias
        result.train(source.training)
        return result

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # pylint: disable=redefined-builtin
        """Use the restored replicated parameter after the child pre-forward hook."""
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        bias = self.bias.to_local() if isinstance(self.bias, DTensor) else self.bias
        return F.linear(input, weight, bias)  # pylint: disable=not-callable


class EngramModule(nn.Module):
    """Own Engram hash alignment, embedding lookup and residual fusion."""

    _sparse_lookup = staticmethod(vocab_lookup)

    def __init__(
        self,
        *,
        module: nn.Module | None = None,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
        config: Any = None,
    ) -> None:
        """Reuse a source Engram module's parameters and hash mapping."""
        super().__init__()
        del module_fqn, context
        if (module is None) == (config is None):
            raise ValueError("provide exactly one of config or module")
        if config is not None:
            self._init_from_config(config)
            return
        required = ("hash_mapping", "embed", "wkv", "q_weight", "k_weight")
        missing = [name for name in required if not hasattr(module, name)]
        if missing:
            raise TypeError(f"Engram source is missing required attributes: {missing}")
        self.hash_mapping = module.hash_mapping
        self.embed = _LocalRowEmbedding.adopt(module.embed) if isinstance(module.embed, nn.Embedding) else module.embed
        self.wkv = _ReplicatedProjection.adopt(module.wkv)
        self.q_weight = module.q_weight
        self.k_weight = module.k_weight
        self.layer_id = int(module.layer_id)
        self.hidden_size = int(module.hidden_size)
        self.hc_mult = int(module.hc_mult)
        self.eps = float(module.eps)
        self.clamp_value = float(module.clamp_value)
        self.logical_num_embeddings = int(module.logical_num_embeddings)
        self.padded_num_embeddings = int(module.padded_num_embeddings)
        self.train(module.training)

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Borrow existing job groups; Engram owns its sparse row transport and hash halo."""
        return ParallelModuleSpec(
            "engram.rows",
            "mesh",
            {"forward": ("hidden_states", "input_ids", "segment_starts", "token_mask")},
            options={"parameter_axes": {"embed.weight": "vp"}},
            validate=validate_engram_layout,
        )

    def bind_parallel(self, binding: ParallelBinding) -> None:
        """Record job-owned VP/CP/TP resources without constructing additional groups."""
        mesh = binding.mesh_binding.mesh_context
        partition = VocabPartition.from_mesh(mesh, self.logical_num_embeddings, self.padded_num_embeddings)
        cp_size = int(getattr(mesh, "cp_size", 1))
        cp_mesh = binding.mesh_binding.axis_mesh("cp") if cp_size > 1 else None
        self._parallel_state = {
            "partition": partition,
            "cp_size": cp_size,
            "cp_rank": cp_mesh.get_local_rank() if cp_mesh is not None else 0,
            "cp_group": cp_mesh.get_group() if cp_mesh is not None else None,
            "tp_size": int(getattr(mesh, "tp_size", 1)) if getattr(mesh, "sequence_parallel", False) else 1,
            "tp_rank": int(getattr(mesh, "tp_rank", 0)),
        }
        self._log_table_layout(mesh, partition)

    def _log_table_layout(self, mesh: Any, partition: VocabPartition) -> None:
        """Report physical rows and owner-local storage before materialization."""
        if not logger.isEnabledFor(logging.INFO) or partition.vp_rank != 0:
            return
        host = isinstance(self.embed, HostEngramTable)
        shard_size = getattr(mesh, "vdp_shard_size", 1)
        storage_shards = 1 if host else (
            shard_size if getattr(mesh, "fsdp_vocab_mesh", None) is not None else getattr(mesh, "dp_shard_size", 1)
        )
        owner_rows = partition.rows_per_owner
        storage_rows = (owner_rows + storage_shards - 1) // storage_shards
        upper_bytes = storage_rows * self.embed.weight.shape[1] * self.embed.weight.dtype.itemsize
        logger.info(
            "Engram layer=%d logical_rows=%d physical_rows=%d owner_rows=%d VP=%d VDP_shard=%d "
            "VDP_replicate=%d backend=%s max_parameter_bytes_per_rank=%d",
            self.layer_id, self.logical_num_embeddings, self.padded_num_embeddings,
            owner_rows, partition.vp_size, shard_size, getattr(mesh, "vdp_replicate_size", 1),
            "host" if host else "device", upper_bytes,
        )

    def _init_from_config(self, config: Any) -> None:
        """Validate hash assets and allocate local fusion parameters for direct construction."""
        for name in ("hidden_size", "hc_mult", "embedding_dim"):
            value = getattr(config, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(config.layer_id, bool) or not isinstance(config.layer_id, int):
            raise ValueError("layer_id must be an integer")
        for name in ("eps", "clamp_value"):
            value = getattr(config, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.layer_id, self.hidden_size, self.hc_mult = config.layer_id, config.hidden_size, config.hc_mult
        self.eps, self.clamp_value = config.eps, config.clamp_value
        self._init_table_from_config(config)

    def _init_table_from_config(self, config: Any) -> None:
        """Validate the physical row budget before allocating the table and fusion projections."""
        self.hash_mapping = NgramHashMapping(config.assets, config.layer_id)
        self.logical_num_embeddings = self.hash_mapping.logical_num_embeddings
        rows = config.padded_num_embeddings
        if rows is None:
            rows = self.logical_num_embeddings
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < self.logical_num_embeddings:
            raise ValueError("padded_num_embeddings must cover all logical hash rows")
        self.padded_num_embeddings = rows
        columns = (self.hash_mapping.max_ngram_size - 1) * self.hash_mapping.num_heads
        self.embed = self._create_embedding(self.padded_num_embeddings, config.embedding_dim)
        self.wkv = _ReplicatedProjection(
            columns * config.embedding_dim, (config.hc_mult + 1) * config.hidden_size, bias=False,
        )
        self.q_weight = nn.Parameter(torch.ones(config.hc_mult, config.hidden_size))
        self.k_weight = nn.Parameter(torch.ones(config.hc_mult, config.hidden_size))

    def _create_embedding(self, rows: int, width: int) -> nn.Embedding:
        """Allocate the device-table representation for direct construction."""
        return _LocalRowEmbedding(rows, width)

    def reset_parameters(self) -> None:
        """Initialize owned query/key scales after materialization."""
        nn.init.ones_(self.q_weight)
        nn.init.ones_(self.k_weight)

    def make_transforms(self) -> list:
        """Keep source parameter names and layouts unchanged."""
        return []

    def checkpoint_logical_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return the logical embedding shape for checkpoint loading and checking."""
        return {"embed.weight": (self.logical_num_embeddings, int(self.embed.weight.shape[1]))}

    def _fuse(self, hidden_states: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        """Apply the exact V4.1 WKV projection and signed-root gate."""
        key_value = self.wkv(embeddings.flatten(start_dim=-2))
        if ops.get_backends().get("engram") == "tile_kernels":
            return engram_gate(
                hidden_states, key_value, self.q_weight, self.k_weight, self.clamp_value, self.eps,
            )
        key, value = key_value.split(
            [self.hc_mult * self.hidden_size, self.hidden_size], dim=-1
        )
        key = key.float().unflatten(-1, (self.hc_mult, self.hidden_size))
        hidden_fp32 = hidden_states.float()
        query_weight = self.q_weight.to_local() if isinstance(self.q_weight, DTensor) else self.q_weight
        key_weight = self.k_weight.to_local() if isinstance(self.k_weight, DTensor) else self.k_weight
        weight = query_weight.float() * key_weight.float()
        reciprocal_std = torch.rsqrt(hidden_fp32.square().mean(-1) + self.eps)
        reciprocal_std = reciprocal_std * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (hidden_fp32 * weight * key).sum(-1)
        dot = dot * reciprocal_std * self.hidden_size**-0.5
        root = dot.abs().clamp_min(self.clamp_value).sqrt()
        signed_root = torch.where(dot < 0, -root, root)
        gate = torch.sigmoid(signed_root)
        return (
            hidden_fp32 + gate.unsqueeze(-1) * value.float().unsqueeze(-2)
        ).to(hidden_states.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        segment_starts: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run owned hash alignment, sparse table lookup and residual fusion.

        Args:
            hidden_states: Current decoder hidden rows.
            input_ids: Local token IDs for hash lookup.
            segment_starts: Optional packed sequence boundaries.
            token_mask: Optional mask selecting Engram updates.
        """
        return self._forward_with_mesh(
            hidden_states, input_ids, segment_starts, token_mask, **getattr(self, "_parallel_state", {}),
        )

    def parallel_forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        segment_starts: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
        *,
        vp_group: Any,
        vp_rank: int,
        vp_size: int,
        cp_group: Any = None,
        cp_rank: int = 0,
        cp_size: int = 1,
        tp_rank: int = 0,
        tp_size: int = 1,
        vp_mesh_context: Any = None,
    ) -> torch.Tensor:
        """Run CP/TP sequence alignment and sparse VP lookup.

        Args:
            hidden_states: Current decoder hidden rows.
            input_ids: CP-local token IDs for hash construction.
            segment_starts: Optional packed sequence boundaries.
            token_mask: CP-local mask selecting Engram updates.
            vp_group: Vocabulary-parallel process group.
            vp_rank: Local vocabulary-parallel rank.
            vp_size: Vocabulary-parallel degree.
            cp_group: Context-parallel process group.
            cp_rank: Local context-parallel rank.
            cp_size: Context-parallel degree.
            tp_rank: Local tensor-parallel rank.
            tp_size: Tensor-parallel degree.
            vp_mesh_context: Borrowed stage views for synchronized row validation.
        """
        partition = VocabPartition(
            self.logical_num_embeddings, self.padded_num_embeddings, vp_size, vp_rank, vp_group, vp_mesh_context,
        )
        if isinstance(self.embed, HostEngramTable):
            bound = self.embed.partition
            if (bound is None or bound.vp_rank != vp_rank or bound.vp_size != vp_size or bound.vp_group is not vp_group
                    or bound.physical_rows != partition.physical_rows or bound.logical_rows != partition.logical_rows):
                raise ValueError("Host lookup must match the table's planned row partition")
        return self._forward_with_mesh(
            hidden_states, input_ids, segment_starts, token_mask, partition=partition,
            cp_group=cp_group, cp_rank=cp_rank, cp_size=cp_size, tp_rank=tp_rank, tp_size=tp_size,
        )

    def _forward_with_mesh(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        segment_starts: torch.Tensor | None,
        token_mask: torch.Tensor | None,
        *,
        partition: VocabPartition | None = None,
        cp_group: Any = None,
        cp_rank: int = 0,
        cp_size: int = 1,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> torch.Tensor:
        """Align and fuse tokens once for local, device VP and Host lookup."""
        hash_ids = aligned_hash_ids(
            self.hash_mapping, hidden_states, input_ids, segment_starts, token_mask,
            cp_group=cp_group, cp_rank=cp_rank, cp_size=cp_size, tp_rank=tp_rank, tp_size=tp_size,
        )
        if isinstance(self.embed, HostEngramTable) or partition is None or partition.vp_size == 1:
            embeddings = self.embed(hash_ids)
        else:
            # Use the child forward to trigger the table's FSDP hooks.
            embeddings = self._sparse_lookup(hash_ids, self.embed, partition=partition)
        fused = self._fuse(hidden_states, embeddings)
        token_mask = local_token_mask(token_mask, hidden_states, tp_rank=tp_rank, tp_size=tp_size)
        if token_mask is None:
            return fused
        return torch.where(token_mask.to(torch.bool).unsqueeze(-1).unsqueeze(-1), fused, hidden_states)
