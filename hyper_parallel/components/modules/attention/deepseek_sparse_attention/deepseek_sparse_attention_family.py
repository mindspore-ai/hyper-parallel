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
"""DeepSeek sparse-attention families, parameter layouts and parallel initialization."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import nn

from hyper_parallel.components.modules.module_family import (
    ModuleFamily, VariantRule, build_family, register_module_family,
)
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.distributed._builder.family_layout import validate_tp_boundary
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.replacement import module_replacement


def _validate_sparse_cp_options(options: Mapping[str, Any], tp_size: int) -> None:
    """Validate advanced transport/selection independently of parameter sharding."""
    advanced = (options.get("indexer_load_balance", "none") != "none"
                or options.get("main_kv_comm", "all_gather") != "all_gather"
                or options.get("index_k_comm", "all_gather") != "all_gather")
    if advanced and tp_size > 1:
        raise ValueError("DSA advanced CP options currently require TP1")
    if advanced and options.get("kv_cp_size", 1) == 1:
        raise ValueError("DSA advanced CP options currently require CP > 1")


def validate_sparse_attention_family(*, config: Any, module: nn.Module | None, context: Any, member: Any) -> None:
    """Check logical topology before allocating native or replacement parameters."""
    # Local/meta construction can retain a CP request before the job topology exists.
    cp_size = context.get("cp_size")
    if cp_size is not None and member.arguments.get("kv_cp_size", 1) != cp_size:
        raise ValueError("kv_cp_size must equal the job cp_size")
    _validate_sparse_cp_options(member.arguments, member.axis_sizes["tp"])
    config = config if module is None else module.config
    if member.axis_sizes["pp"] > 1:
        raise ValueError("DeepSeek sparse attention does not support pipeline parallelism")
    heads = getattr(module, "num_heads", getattr(config, "num_attention_heads", None))
    if heads % member.axis_sizes["tp"]:
        raise ValueError("Sparse-attention heads must be divisible by TP degree")


def sparse_attention_sharding(*, module: nn.Module, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """Declare every owned parameter and external token port without name fallbacks."""
    del module_fqn, member
    placements = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    column_names = ("q_b_proj", "kv_b_proj")
    replica_names = (
        "linear_qkv", "q_a_layernorm", "kv_a_layernorm",
        "indexer.wq_b", "indexer.wk", "indexer.k_norm", "indexer.weights_proj",
    )
    columns = {f"{name}.{suffix}" for name in column_names for suffix in ("weight", "bias")}
    replicas = {
        f"{name}.{suffix}"
        for name in replica_names
        for suffix in ("weight", "bias")
    }
    roles = {
        **dict.fromkeys(columns, Shard(0)), **dict.fromkeys(replicas, Replicate()),
        "o_proj.weight": Shard(1), "o_proj.bias": Replicate(),
    }
    params = {}
    for name, _ in module.named_parameters(remove_duplicate=False):
        if name not in roles:
            raise ValueError(f"Sparse-attention parameter {name!r} has no declared sharding role")
        params[name] = dict(placements)
        if context.axis_sizes["tp"] > 1:
            params[name]["tp"] = roles[name]
    tokens = dict(placements)
    if context.axis_sizes["cp"] > 1:
        tokens["cp"] = Shard(1)
    if context.axis_sizes["tp"] > 1 and context.sequence_parallel:
        tokens["tp"] = Shard(1)
    compute_input, output = dict(tokens), dict(tokens)
    if context.axis_sizes["tp"] > 1:
        compute_input["tp"] = Replicate()
        output["tp"] = Partial()
    return ModuleShardingSpec(
        params=params, in_src={"hidden_states": dict(tokens)}, in_dst={"hidden_states": compute_input},
        out_src={"output": output}, out_dst={"output": dict(tokens)},
        out_names=("output", "attention_weights"), is_boundary=True,
    )


def validate_sparse_attention_layout(*, module: nn.Module, sharding: Any, context: Any) -> None:
    """Validate the declared token and projection layouts after recipe overrides."""
    expected = sparse_attention_sharding(module=module, module_fqn="", member=None, context=context)
    validate_tp_boundary(sharding, expected, name="DeepSeek sparse attention")
    if tuple(sharding.out_names or ()) != tuple(expected.out_names):
        raise ValueError("Sparse-attention output names must preserve the declared return contract")


def sparse_attention_parallel_spec(*, module: nn.Module, member: Any) -> ParallelModuleSpec:
    """Declare shared algorithm stages and validate layouts outside local computation."""
    del module, member
    return ParallelModuleSpec(
        "attention.deepseek_sparse_attention.local", binding_kind="mesh",
        stages={
            "preflight_attention": (
                "hidden_states", "attention_mask", "past_key_values", "position_ids",
                "actual_seq_len", "kwargs", "use_dense",
            ),
            "prepare_attention_inputs": ("hidden_states", "position_embeddings", "metadata", "use_dense"),
            "exchange_attention": ("inputs",),
            "run_attention": (
                "index_states", "attention_states", "sequence_lengths", "use_dense", "topk", "aux_loss_coefficient",
                "host_lengths",
            ),
            "project_output": ("output",),
        },
        validate=validate_sparse_attention_layout,
    )


@module_replacement
def DeepseekSparseAttention(  # pylint: disable=invalid-name
    *, config: Any = None, module: nn.Module | None = None, layer_idx: int | None = None,
    module_fqn: str = "",
    context: Any = None, mesh: Any = None,
    kv_cp_size: int = 1, kv_cp_strategy: str = "allgather",
    cp_comm_overlap: bool = False, dense_warmup: bool | None = None,
    main_kv_comm: str = "all_gather", index_k_comm: str = "all_gather",
    indexer_load_balance: str = "none", indexer_balance_block_size: int | None = None,
    indexer_zigzag_min_length: int | None = None, exclude_indexer_recompute: bool = False,
    cp_staged_overlap: bool = False,
) -> nn.Module:
    """Build a local or CP member while retaining V3.2 source and checkpoint contracts.

    Args:
        config: Native attention dimensions and options; mutually exclusive with module.
        module: HF attention source or an already loaded unbound local member.
        layer_idx: Zero-based global layer index for direct construction; defaults to config.layer_idx if omitted.
            Conversion and promotion retain the source module's layer index.
        module_fqn: Source path supplied by the replacement executor.
        context: Logical job topology used for family selection.
        mesh: Optional existing MeshContext for shared layout planning and binding.
        kv_cp_size: KV domain size; must equal the job CP size for this implementation.
        kv_cp_strategy: Legacy allgather compatibility value; bank options choose actual transport.
        cp_comm_overlap: Allow worker projection/selection to overlap bank transfers; defaults to False.
        dense_warmup: None follows the mutable model stage; bool pins the stage.
        main_kv_comm: all_gather or document-prefix all_to_all_v for main banks.
        index_k_comm: Independent Index K all_gather or all_to_all_v.
        indexer_load_balance: Sparse selection allocation: none, zigzag, greedy or hybrid.
        indexer_balance_block_size: Greedy/hybrid block length, default 2048.
        indexer_zigzag_min_length: Hybrid long-document threshold.
        cp_staged_overlap: Stage sparse CP projections and overlap both inverse exchanges in backward.
        exclude_indexer_recompute: Reuse sparse TopK IDs or dense student statistics during HP checkpoint replay.

    Returns:
        Concrete member retaining the requested family and parameter layout.
    """
    return build_family(
        DeepseekSparseAttention, config=config, module=module, layer_idx=layer_idx,
        module_fqn=module_fqn, context=context,
        mesh=mesh, kv_cp_size=kv_cp_size, kv_cp_strategy=kv_cp_strategy,
        cp_comm_overlap=cp_comm_overlap, dense_warmup=dense_warmup,
        main_kv_comm=main_kv_comm, index_k_comm=index_k_comm,
        indexer_load_balance=indexer_load_balance,
        indexer_balance_block_size=indexer_balance_block_size,
        indexer_zigzag_min_length=indexer_zigzag_min_length, exclude_indexer_recompute=exclude_indexer_recompute,
        cp_staged_overlap=cp_staged_overlap,
    )


register_module_family(ModuleFamily(
    name="deepseek_sparse_attention", baseline=DeepseekSparseAttention,
    variants={
        "local": (
            "hyper_parallel.components.modules.attention.deepseek_sparse_attention."
            "deepseek_sparse_attention.DeepseekSparseAttentionModule"
        ),
        "cp": (
            "hyper_parallel.components.modules.attention.deepseek_sparse_attention."
            "cp_deepseek_sparse_attention.CPDeepseekSparseAttentionModule"
        ),
    },
    default_variant="local", parallel_axis="cp",
    variant_rules=(VariantRule({"parallel": True}, "cp"),),
    sharding=sparse_attention_sharding, validate=validate_sparse_attention_family,
    parallel_spec=sparse_attention_parallel_spec,
))
