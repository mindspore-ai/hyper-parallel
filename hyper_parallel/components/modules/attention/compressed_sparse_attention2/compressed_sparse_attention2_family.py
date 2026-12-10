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
"""Public CSA2 factory and its complete local/CP implementation allowlist."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import nn

from hyper_parallel.components.modules.linear.linear_family import replace_linear_with_policy
from hyper_parallel.components.modules.module_family import (
    ModuleFamily, SelectorSpec, VariantRule, build_family, register_module_family,
)
from hyper_parallel.components.quantization.config import LowPrecisionConfig, LowPrecisionDtypeScheme
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.distributed._builder.family_layout import validate_tp_boundary
from hyper_parallel.distributed.context_parallel.indexer_balance import (
    resolve_indexer_balance_block_size, validate_indexer_hybrid_threshold,
)
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.replacement import module_replacement
from .compressed_sparse_attention2 import CompressedSparseAttention2Module
from .cp_compressed_sparse_attention2 import CPCompressedSparseAttention2, _TPCompressedSparseAttention2
from .quantized_compressed_sparse_attention2 import QuantizedCompressedSparseAttention2Module


def _sharding(*, module: nn.Module, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """Declare parameter roles and let the framework execute the TP/SP boundary."""
    del module_fqn, member
    axes = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    columns = ("q_b_proj", "indexer.q_b_proj", "indexer.weights_proj", "o_a_proj")
    replicated = ("q_a_proj", "q_a_norm", "kv_proj", "kv_norm", "compressor.wkv", "compressor.wgate",
                  "compressor.norm", "indexer.wk", "indexer.k_norm")
    roles = {f"{name}.{suffix}": Shard(0) for name in columns for suffix in ("weight", "bias")}
    roles.update({f"{name}.{suffix}": Replicate() for name in replicated for suffix in ("weight", "bias")})
    roles.update({"sinks": Shard(0), "o_b_proj.weight": Shard(1), "o_b_proj.bias": Replicate()})
    params = {}
    for name, _ in module.named_parameters():
        if name not in roles:
            raise ValueError(f"CSA2 parameter {name!r} has no declared sharding role")
        params[name] = dict(axes)
        if context.axis_sizes["tp"] > 1:
            params[name]["tp"] = roles[name]
    tokens = dict(axes)
    if context.axis_sizes["cp"] > 1:
        tokens["cp"] = Shard(1)
    if context.axis_sizes["tp"] > 1 and context.sequence_parallel:
        tokens["tp"] = Shard(1)
    compute_input, compute_output = dict(tokens), dict(tokens)
    if context.axis_sizes["tp"] > 1:
        compute_input["tp"], compute_output["tp"] = Replicate(), Partial()
    return ModuleShardingSpec(
        params=params, in_src={"hidden_states": dict(tokens)}, in_dst={"hidden_states": compute_input},
        out_src={"output": compute_output}, out_dst={"output": dict(tokens)},
        out_names=("output", "attention_weights"), is_boundary=True,
    )


def _validate_layout(*, module: nn.Module, sharding: Any, context: Any) -> None:
    """Reject overrides that split heads/groups or bypass the declared TP boundary."""
    expected = _sharding(module=module, module_fqn="", member=None, context=context)
    validate_tp_boundary(sharding, expected, name="CSA2")
    tp_size = context.axis_sizes["tp"]
    if (module.config.o_groups % tp_size or module.num_heads % tp_size
            or (module.is_index_source and module.indexer.global_num_heads % tp_size)):
        raise ValueError("CSA2 main heads, Indexer heads and output groups must be divisible by TP")


def _parallel_spec(*, module: nn.Module, member: Any) -> ParallelModuleSpec:
    """Bind resources only to parallel members; standalone math has no mesh dependency."""
    del member
    if isinstance(module, CPCompressedSparseAttention2):
        return ParallelModuleSpec(
            "attention.csa2.cp", "cp",
            {"query_partition": ("sequence_length", "position_ids"),
             "prepare_attention_inputs": ("hidden_states", "embeddings", "shared_state", "document"),
             "exchange_attention": ("prepared", "shared_state"),
             "launch_bank": ("tensor", "sequence_dim")}, validate=_validate_layout,
        )
    if isinstance(module, _TPCompressedSparseAttention2):
        return ParallelModuleSpec(
            "attention.csa2.tp", "mesh", {"head_reducer": (),
                                          "query_partition": ("sequence_length", "position_ids")},
            validate=_validate_layout,
        )
    return ParallelModuleSpec("attention.csa2.local", validate=_validate_layout)


def _validate_quantization(*, member: Any) -> None:
    """Require an explicit Linear target list when a format is selected."""
    linear_format = member.selectors["linear_format"]
    linears = member.arguments.get("quantized_linears")
    if linears is not None or linear_format:
        _linear_names(linears)
    if linears is not None and not linear_format:
        raise ValueError("CSA2 quantized_linears requires linear_format")


def _validate(*, config: Any, module: nn.Module | None, context: Any, member: Any) -> None:
    """Validate the source contract and supported fusion, balance and communication options."""
    del context
    if not isinstance(member.arguments.get("use_fused_ops", False), bool):
        raise TypeError("CSA2 use_fused_ops must be a bool")
    _validate_quantization(member=member)
    if module is not None and not isinstance(module, CompressedSparseAttention2Module):
        raise TypeError("CSA2 source conversion requires the shared V4.1 attention parameter contract")
    if module is None:
        required = ("v41_compress_ratios", "v41_kv_source_layer_ids", "v41_index_source_layer_ids")
        if any(not hasattr(config, name) for name in required):
            raise ValueError("CSA2 config must include compression ratios and Full/Reindex source layers")
    arguments = member.arguments
    mode = arguments.get("indexer_load_balance", "none")
    resolve_indexer_balance_block_size(mode, arguments.get("indexer_balance_block_size"))
    validate_indexer_hybrid_threshold(mode, arguments.get("indexer_zigzag_min_length"))
    if arguments.get("main_kv_comm", "all_gather") not in ("all_gather", "all_to_all_v"):
        raise ValueError("main_kv_comm must be 'all_gather' or 'all_to_all_v'")
    if arguments.get("index_k_comm", "all_gather") not in ("all_gather", "all_to_all_v"):
        raise ValueError("index_k_comm must be 'all_gather' or 'all_to_all_v'")
    paged = arguments.get("indexer_paged_k", False)
    if not isinstance(paged, bool):
        raise ValueError("indexer_paged_k must be a bool")
    if paged and not member.arguments.get("use_fused_ops", False):
        raise ValueError("indexer_paged_k requires use_fused_ops=True")
    if member.axis_sizes["tp"] > 1 and (member.arguments.get("use_fused_ops", False) or mode != "none"):
        raise NotImplementedError("CSA2 fusion and Indexer load balancing currently require TP=1")


def _build_local(*, config: Any = None, module: nn.Module | None = None, layer_idx: int = 0,
                 module_fqn: str = "", context: Any = None, use_fused_ops: bool = False,
                 indexer_load_balance: str = "none", main_kv_comm: str = "all_gather",
                 indexer_balance_block_size: int | None = None,
                 indexer_zigzag_min_length: int | None = None, index_k_comm: str = "all_gather",
                 indexer_paged_k: bool = False) -> nn.Module:
    """Retain CP options in family provenance without adding them to local math."""
    del module_fqn, indexer_load_balance, main_kv_comm, index_k_comm
    del indexer_balance_block_size, indexer_zigzag_min_length
    implementation = (_TPCompressedSparseAttention2 if context is not None and context.get("tp_size", 1) > 1
                      else QuantizedCompressedSparseAttention2Module)
    return implementation(module, config=config, layer_idx=layer_idx, use_fused_ops=use_fused_ops,
                          low_precision=_active_quantization_config(context), indexer_paged_k=indexer_paged_k)


def _build_cp(*, config: Any = None, module: nn.Module | None = None, layer_idx: int = 0,
              module_fqn: str = "", context: Any = None, use_fused_ops: bool = False,
              indexer_load_balance: str = "none", main_kv_comm: str = "all_gather",
              indexer_balance_block_size: int | None = None,
              indexer_zigzag_min_length: int | None = None, index_k_comm: str = "all_gather",
              indexer_paged_k: bool = False) -> nn.Module:
    """Build the CP variant with the active cache quantization policy."""
    del module_fqn
    return CPCompressedSparseAttention2(
        module, config=config, layer_idx=layer_idx, use_fused_ops=use_fused_ops,
        indexer_load_balance=indexer_load_balance, main_kv_comm=main_kv_comm,
        indexer_balance_block_size=indexer_balance_block_size,
        indexer_zigzag_min_length=indexer_zigzag_min_length,
        low_precision=_active_quantization_config(context),
        index_k_comm=index_k_comm, indexer_paged_k=indexer_paged_k,
    )


def _active_quantization_config(context: Any) -> LowPrecisionConfig | None:
    """Return the enabled cache quantization policy from the build context."""
    policy = context.get("low_precision") if isinstance(context, Mapping) else None
    return policy if isinstance(policy, LowPrecisionConfig) and policy.enabled else None


def _linear_names(linears: tuple[str, ...] | None) -> tuple[str, ...]:
    """Validate relative Linear module paths and freeze the selected names."""
    if linears is None:
        raise ValueError("CSA2 quantized_linears must be explicitly configured for quantized Linear modules")
    if not isinstance(linears, (list, tuple)) or not linears or any(
            not isinstance(name, str) or not name.strip() for name in linears):
        raise ValueError("CSA2 quantized_linears must be a non-empty list of Linear module paths")
    if len(set(linears)) != len(linears):
        raise ValueError("CSA2 quantized_linears must not contain duplicate names")
    if "o_a_proj" in linears:
        raise NotImplementedError(
            "CSA2 o_a_proj uses its weight directly in grouped BMM; "
            "Quantized Linear replacement cannot change that computation"
        )
    return tuple(linears)


def _quantize_linears(module: nn.Module, *, context: Any, module_fqn: str,
                      linears: tuple[str, ...], scheme: LowPrecisionDtypeScheme) -> nn.Module:
    """Prepare all Linear replacements before installing any of them."""
    replacements = []
    for name in linears:
        if name == "indexer.q_b_proj" and not module.is_index_source:
            continue
        target_fqn = f"{module_fqn}.{name}" if module_fqn else name
        try:
            source = module.get_submodule(name)
        except AttributeError as error:
            raise ValueError(f"CSA2 quantized Linear target {target_fqn!r} does not exist") from error
        replacement = replace_linear_with_policy(
            module=source, module_fqn=target_fqn,
            context=context or {}, scheme=scheme,
        )
        replacements.append((name, replacement))
    for name, replacement in replacements:
        module.set_submodule(name, replacement)
    return module


def _build_quantized_module(*, linear_format: str, config: Any = None,
                            module: nn.Module | None = None, layer_idx: int = 0,
                            module_fqn: str = "", context: Any = None, use_fused_ops: bool = False,
                            quantized_linears: tuple[str, ...] | None = None,
                            indexer_load_balance: str = "none", main_kv_comm: str = "all_gather",
                            indexer_balance_block_size: int | None = None,
                            indexer_zigzag_min_length: int | None = None, index_k_comm: str = "all_gather",
                            indexer_paged_k: bool = False) -> nn.Module:
    """Convert Linear modules only after local/CP child adaptation is complete."""
    scheme = LowPrecisionDtypeScheme(weight_format=linear_format, act_format=linear_format)
    options = {"config": config, "module": module, "layer_idx": layer_idx, "use_fused_ops": use_fused_ops,
               "indexer_load_balance": indexer_load_balance,
               "main_kv_comm": main_kv_comm, "indexer_balance_block_size": indexer_balance_block_size,
               "indexer_zigzag_min_length": indexer_zigzag_min_length,
               "index_k_comm": index_k_comm, "indexer_paged_k": indexer_paged_k}
    if (context or {}).get("cp_size", 1) > 1:
        result = _build_cp(**options, context=context, module_fqn=module_fqn)
    else:
        result = _build_local(**options, context=context, module_fqn=module_fqn)
    return _quantize_linears(
        result, context=context, module_fqn=module_fqn,
        linears=_linear_names(quantized_linears), scheme=scheme,
    )


@module_replacement
def CompressedSparseAttention2(  # pylint: disable=invalid-name
        *, config: Any = None, module: nn.Module | None = None, layer_idx: int = 0,
        module_fqn: str = "", context: Any = None, mesh: Any = None,
        use_fused_ops: bool = False,
        linear_format: str = "",
        quantized_linears: tuple[str, ...] | None = None,
        indexer_load_balance: str = "none",
        main_kv_comm: str = "all_gather", indexer_balance_block_size: int | None = None,
        indexer_zigzag_min_length: int | None = None, index_k_comm: str = "all_gather",
        indexer_paged_k: bool = False,
) -> nn.Module:
    """Build complete CSA2, choosing CP automatically from the job's existing mesh.

    Args:
        config: V4.1 architecture config for direct parameter construction.
        module: Compatible source module whose parameters and buffers are retained.
        layer_idx: Layer whose source relationships are read during direct construction.
        module_fqn: Model path supplied by the generic replacement executor.
        context: Job topology and construction facts.
        mesh: Optional prebuilt mesh for direct construction and layout binding.
        use_fused_ops: Select all three native entries; unsupported calls raise explicitly.
        linear_format: Native weight/activation format, mxfp8 or hif8; empty disables Linear replacement.
        quantized_linears: Relative paths of native Linear modules; o_a_proj is unsupported.
            A non-empty explicit list is required when linear_format is selected.
            No linears are selected by default.
        indexer_load_balance: none, zigzag, greedy or hybrid; only selection tasks move.
        main_kv_comm: all_gather or document-prefix all_to_all_v.
        index_k_comm: Independent Index K all_gather or document-prefix all_to_all_v.
        indexer_paged_k: Use shared LI V2 physical pages for logical prefixes; requires fusion.
        indexer_balance_block_size: Greedy/hybrid task size, defaulting to 2048.
        indexer_zigzag_min_length: Hybrid-only long-document threshold in raw tokens.
    """
    return build_family(
        CompressedSparseAttention2, config=config, module=module, layer_idx=layer_idx,
        module_fqn=module_fqn, context=context, mesh=mesh, use_fused_ops=use_fused_ops,
        linear_format=linear_format,
        quantized_linears=quantized_linears,
        indexer_load_balance=indexer_load_balance, main_kv_comm=main_kv_comm,
        indexer_balance_block_size=indexer_balance_block_size,
        indexer_zigzag_min_length=indexer_zigzag_min_length,
        index_k_comm=index_k_comm, indexer_paged_k=indexer_paged_k,
    )

# Declare direct cache formats separately from W/A quantization.
CompressedSparseAttention2.low_precision_formats = frozenset(("indexer_qk", "main_kv", "swa_kv"))

_PATH = __name__
_VARIANTS = {
    "local": f"{QuantizedCompressedSparseAttention2Module.__module__}.QuantizedCompressedSparseAttention2Module",
    "tp": f"{_TPCompressedSparseAttention2.__module__}._TPCompressedSparseAttention2",
    "cp": f"{CPCompressedSparseAttention2.__module__}.CPCompressedSparseAttention2",
    "quantized": f"{_PATH}._build_quantized_module",
}
_VARIANT_RULES = tuple(
    VariantRule({"parallel": cp, "tp": tp, "linear_format": fmt},
                "quantized" if fmt else "cp" if cp else "tp")
    for fmt in ("", "mxfp8", "hif8") for cp in (False, True) for tp in (False, True)
    if fmt or cp or tp
)
register_module_family(ModuleFamily(
    name="compressed_sparse_attention2", baseline=CompressedSparseAttention2,
    variants=_VARIANTS,
    selector_specs={"linear_format": SelectorSpec(str, "")},
    variant_rules=_VARIANT_RULES,
    default_variant="local", parallel_axis="cp", topology_axes=("tp",), sharding=_sharding, validate=_validate,
    parallel_spec=_parallel_spec,
))
