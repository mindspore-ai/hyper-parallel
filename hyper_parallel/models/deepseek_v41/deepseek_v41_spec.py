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
"""Register the DeepSeek-V4.1 model and adapter providers."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from types import MethodType, SimpleNamespace
from typing import Any

import torch

from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import CompressedSparseAttention2
from hyper_parallel.components.modules.engram import Engram, EngramModule
from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.components.modules.engram.host_state import HostEngramState as DeepseekV41HostState
from hyper_parallel.components.modules.engram.host_state import build_engram_external_state
from hyper_parallel.components.modules.mlp import swiglu_activation
from hyper_parallel.components.modules.moe.moe_utils import local_router_metadata
from hyper_parallel.components.modules.moe.router import balanced_expert_indices
from hyper_parallel.components.ops import grouped_matmul
from hyper_parallel.core.activation_memory.wrapper import CheckpointExcludeWrapper, CheckpointWrapper
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.distributed.encoder_parallel.attention import encoder_attention_checkpoint_contexts
from hyper_parallel.distributed.expert_parallel.experts import (
    bind_local_expert_forward, ep_routed_forward, require_attrs,
)
from hyper_parallel.distributed.recipe_spec import local_compute
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.deepseek_v41.checkpoint_mapping import register_deepseek_v41_checkpoint_mapping
from hyper_parallel.models.external_state import ExternalBuildContext
from hyper_parallel.models.registry import register_custom_model
from hyper_parallel.models.replacement import ModuleReplacementRequest


def build_parameter_sharding_rules() -> list[tuple[list[str] | str, Any]]:
    """Return V4.1 parameter-role overrides."""
    from hyper_parallel.distributed.tensor_parallel.param_role import (  # pylint: disable=C0415
        ParamRole,
    )

    return [
        # Image rows are projected before insertion into CP-local decoder shards.
        (["aligner.w1", "aligner.w2"], ParamRole.REPLICATED),
        (["indexer.q_b_proj", "indexer.weights_proj"], ParamRole.COLWISE),
        (
            ["q_a_proj", "kv_proj", "compressor", "indexer.wk", "indexer.k_norm"],
            ParamRole.REPLICATED,
        ),
        (["engram", "attn_hc", "ffn_hc"], ParamRole.REPLICATED),
        (["dspark"], ParamRole.REPLICATED),
        (["q_b_proj", "o_a_proj", "sinks"], ParamRole.COLWISE),
        ("o_b_proj", ParamRole.ROWWISE),
    ]


def _visual_units(names: dict[str, Any]) -> tuple[str, ...]:
    """Bound FSDP unshard size by running one ViT block at a time."""
    blocks = tuple(name for name in names if name.startswith("model.vision.blocks.") and name.count(".") == 3)
    aligner = ("model.aligner",) if "model.aligner" in names else ()
    if not blocks:
        return aligner
    return ("model.vision.patch_embed", *blocks, "model.vision.norm", *aligner)


def get_fsdp_wrap_modules(model: Any) -> tuple[str, ...]:
    """Wrap the visual encoder, device embeddings, fusion projections and draft stages.

    Args:
        model: V4.1 model before FSDP wrapping.
    """
    modules = dict(model.named_modules())
    engram = tuple(name for name, module in modules.items()
                   if name.endswith(".engram.wkv")
                   or (name.endswith(".engram.embed") and not isinstance(module, HostEngramTable)))
    stages = tuple(name for name in modules if name.startswith("dspark.stages.") and name.count(".") == 2)
    return _visual_units(modules) + engram + stages


def get_fsdp_excluded_subtrees(model: Any) -> tuple[str, ...]:
    """Exclude the visual tower from decoder-container discovery.

    Args:
        model: V4.1 model before FSDP wrapping.
    """
    return ("model.vision",) if "model.vision" in dict(model.named_modules()) else ()


def get_fsdp_execution_order(model: Any, module_fqns: tuple[str, ...]) -> tuple[str, ...]:
    """Prefetch the vision tower first and each decoder's children in forward order.

    Args:
        model: V4.1 model before FSDP wrapping.
        module_fqns: Selected execution units in the default traversal order.
    """
    selected = set(module_fqns)
    order = [name for name in _visual_units(dict(model.named_modules())) if name in selected]
    for layer in module_fqns:
        if layer.startswith("model.layers.") and layer.count(".") == 2:
            order.append(layer)
            for suffix in ("engram.embed", "engram.wkv", "mlp.experts"):
                child = f"{layer}.{suffix}"
                if child in selected:
                    order.append(child)
    seen = set(order)
    return (*order, *(name for name in module_fqns if name not in seen))


def _enable_indexer_selection_exclude(module: Any, configured: set[int]) -> None:
    """Pin indexer selection in one replayed subtree, pruning excluded regions."""
    if isinstance(module, CheckpointExcludeWrapper):
        return
    if getattr(module, "is_index_source", False):
        indexer = getattr(module, "indexer", None)
        enable = getattr(indexer, "enable_selection_exclude", None)
        if callable(enable) and id(indexer) not in configured:
            if getattr(indexer, "_selection_region", None) is None:
                enable()
            configured.add(id(indexer))
    for child in module.children():
        _enable_indexer_selection_exclude(child, configured)


def configure_indexer_replay(model: Any) -> None:
    """Keep Full/Reindex discrete selection stable during decoder replay.

    Args:
        model: Model with activation checkpoint wrappers already installed.
    """
    configured: set[int] = set()
    for module in model.modules():
        if isinstance(module, CheckpointWrapper):
            _enable_indexer_selection_exclude(module._wrapped_module, configured)  # pylint: disable=protected-access


def configure_deepseek_v41_activation_checkpointing(model: Any) -> None:
    """Install decoder and vision replay rules after generic wrappers are applied.

    Args:
        model: V4.1 model with activation checkpoint wrappers installed.
    """
    # Registration loads this policy before the model class is available.
    from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41VisionTower  # pylint: disable=C0415

    configure_indexer_replay(model)
    for module in model.modules():
        if not isinstance(module, DeepseekV41VisionTower):
            continue
        for block in module.blocks:
            if isinstance(block, CheckpointWrapper):
                block.checkpoint_kwargs.update(
                    context_fn=encoder_attention_checkpoint_contexts,
                    # All ranks must replay every Ulysses/FSDP collective.
                    early_stop=False,
                )


def _deepseek_v41_unclamped_gate(gate_up: torch.Tensor) -> torch.Tensor:
    """Keep nonpositive clamp limits on the FP32 activation path."""
    gate, up = gate_up.chunk(2, dim=-1)
    return swiglu_activation(gate, up, limit=0.0, activation_dtype="float32").to(gate_up.dtype)


def _deepseek_v41_grouped_expert_forward(
        experts: torch.nn.Module, hidden_states: torch.Tensor, tokens_per_expert: torch.Tensor,
) -> torch.Tensor:
    """Apply FP32 clamped SwiGLU to expert-major rows dispatched by the graph EP plan."""
    ends = tokens_per_expert.to(device=hidden_states.device, dtype=torch.int64).cumsum(dim=0)
    gate_up = grouped_matmul(hidden_states, experts.gate_up_proj.transpose(1, 2), group_list=ends)
    gate, up = gate_up.chunk(2, dim=-1)
    intermediate = swiglu_activation(gate, up, limit=experts.limit, activation_dtype="float32")
    return grouped_matmul(intermediate.to(hidden_states.dtype), experts.down_proj.transpose(1, 2), group_list=ends)


def _configure_router_statistics(gate: Any, mesh: Any, tp_mesh: Any, cp_mesh: Any) -> tuple[Any, ...]:
    """Configure bias-update groups and return the router's token-partition groups."""
    sequence_groups = tuple(
        axis.get_group() for axis in (cp_mesh, tp_mesh)
        if axis is not None and axis.size() > 1
    )
    # A local compute region can receive a TP submesh. Bias counts cover the
    # entire data batch, so recover its DP axes from the job mesh.
    statistics_mesh = mesh
    if isinstance(mesh, DeviceMesh) and mesh.root_mesh is not None:
        statistics_mesh = mesh.root_mesh
    mesh_axes = statistics_mesh.mesh_dim_names or () if statistics_mesh is not None else ()
    dp_groups = tuple(
        statistics_mesh[name].get_group() for name in mesh_axes
        if name in ("dp", "dp_replicate", "dp_shard") and statistics_mesh[name].size() > 1
    )
    gate.expert_bias_update_groups = dp_groups + sequence_groups
    return sequence_groups


def _routed_and_shared_forward(
        module: Any, hidden_states: torch.Tensor, image_mask: torch.Tensor | None, ep_group: Any,
        *, ep_size: int, fix_router: bool, router_token_mask: torch.Tensor | None = None,
        router_sequence_ids: torch.Tensor | None = None, router_num_sequences: int | None = None,
        sequence_partition_groups: tuple[Any, ...] = (),
) -> torch.Tensor:
    """Keep Graph and DryRun dispatch outside the gate, after learned load accounting."""
    def route(target: Any, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply benchmark destinations after recording learned routes.

        Args:
            target: MoE layer passed by the EP dispatcher.
            states: Local token activations.
        """
        _, weights, indices = target.gate(
            states, image_mask=image_mask, token_mask=router_token_mask,
            sequence_ids=router_sequence_ids, num_sequences=router_num_sequences,
            sequence_partition_groups=sequence_partition_groups,
        )
        if fix_router:
            indices = balanced_expert_indices(indices, target.gate.num_experts, ep_size)
        return indices, weights

    routed = ep_routed_forward(module, hidden_states, router_fn=route, ep_group=ep_group)
    return routed + module.shared_experts(hidden_states)


@local_compute
def deepseek_v41_ep_compute_fn(
        *,
        module: Any,
        mesh: Any,
        tp_mesh: Any,
        cp_mesh: Any,
        ep_mesh: Any,
        use_grouped_gemm: bool = False,
        fix_router: bool = False,
) -> Callable:
    """Build V4.1 routed/shared computation with training-aware routing.

    Sequence statistics reduce CP/TP token partitions; bias updates also reduce
    DP axes. Fixed routing changes dispatch indices after the gate, so enabled
    auxiliary statistics still describe learned decisions. Pure throughput runs
    can disable both router coefficients.

    Args:
        module: V4.1 MoE block exposing gate, experts, and shared_experts.
        mesh: Region mesh whose root supplies data-parallel bias statistics groups.
        tp_mesh: Tensor-parallel mesh used to align router metadata and statistics.
        cp_mesh: Context-parallel mesh supplying token-partition statistics groups.
        ep_mesh: Expert-parallel mesh owning the routed experts.
        use_grouped_gemm: Use the existing V4.1 clamped grouped-GEMM expert path.
        fix_router: Enable benchmark-only balanced destinations while retaining
            learned Top-K weights and their gradients. Normal training and
            correctness runs keep this disabled.

    Returns:
        The source-compatible local compute callable.
    """
    require_attrs(module, "gate", "experts", "shared_experts", owner="DeepSeek-V4.1 EP")
    if ep_mesh is None:
        raise ValueError("DeepSeek-V4.1 EP forward requires an active ep_mesh")
    if module.is_hash:
        raise ValueError("DeepSeek-V4.1 validation layers must use learned routing")
    if not isinstance(fix_router, bool):
        raise ValueError("fix_router must be a boolean")
    sequence_groups = _configure_router_statistics(module.gate, mesh, tp_mesh, cp_mesh)
    ep_group = ep_mesh.get_group("ep")
    ep_size = ep_mesh["ep"].size()
    apply_gate = (
        module.experts._apply_gate  # pylint: disable=protected-access
        if module.experts.limit > 0 else _deepseek_v41_unclamped_gate
    )
    if use_grouped_gemm:
        module.experts.forward_expert_major = MethodType(
            _deepseek_v41_grouped_expert_forward, module.experts,
        )
    bind_local_expert_forward(
        module, ep_size, use_grouped_gemm=use_grouped_gemm,
        apply_gate=None if use_grouped_gemm else apply_gate,
    )

    def compute(
            module: Any, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None,
            image_mask: torch.Tensor | None = None, router_token_mask: torch.Tensor | None = None,
            router_sequence_ids: torch.Tensor | None = None, router_num_sequences: int | None = None,
    ) -> torch.Tensor:
        """Slice the packed metadata to the same TP interval as the local tokens.

        Args:
            module: MoE layer owning the experts.
            hidden_states: Local token activations.
            input_ids: Unused for learned routing.
            image_mask: Tokens using the image bias.
            router_token_mask: Tokens counted for balancing.
            router_sequence_ids: Logical sample index for each token.
            router_num_sequences: Sample count before partitioning.
        """
        del input_ids
        return _routed_and_shared_forward(
            module, hidden_states, local_router_metadata(image_mask, hidden_states, tp_mesh), ep_group,
            router_token_mask=local_router_metadata(router_token_mask, hidden_states, tp_mesh),
            router_sequence_ids=local_router_metadata(router_sequence_ids, hidden_states, tp_mesh),
            router_num_sequences=router_num_sequences, sequence_partition_groups=sequence_groups,
            ep_size=ep_size, fix_router=fix_router,
        )

    # The regional forward validator requires exact argument names for shorter source signatures.
    def text_compute(module: Any, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Retain the text-only source signature.

        Args:
            module: Text MoE layer.
            hidden_states: Local token activations.
            input_ids: Unused for learned routing.
        """
        del input_ids
        return _routed_and_shared_forward(module, hidden_states, None, ep_group, ep_size=ep_size, fix_router=fix_router)

    def vision_compute(
            module: Any, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None,
            image_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Retain the visual source signature without packed metadata.

        Args:
            module: Multimodal MoE layer.
            hidden_states: Local token activations.
            input_ids: Unused for learned routing.
            image_mask: Tokens using the image bias.
        """
        del input_ids
        mask = local_router_metadata(image_mask, hidden_states, tp_mesh)
        return _routed_and_shared_forward(module, hidden_states, mask, ep_group, ep_size=ep_size, fix_router=fix_router)

    parameters = inspect.signature(module.forward).parameters
    if "router_token_mask" in parameters:
        return compute
    return vision_compute if "image_mask" in parameters else text_compute


def _load_expert_parallel() -> SimpleNamespace:
    """Expose the EP compute factory for graph and dry-run plans."""
    return SimpleNamespace(deepseek_v41_ep_compute_fn=deepseek_v41_ep_compute_fn)


def build_deepseek_v41_external_state(
        model: torch.nn.Module, context: ExternalBuildContext,
) -> DeepseekV41HostState | None:
    """Reject device tables before binding shared Host state.

    Args:
        model: Constructed V4.1 model after component selection.
        context: Distributed owner and external parameter metadata.

    Returns:
        The shared Host Engram state when the model has host-backed tables.
    """
    if getattr(getattr(model, "config", None), "engram_storage_backend", "device") == "host":
        if any(isinstance(module, EngramModule) and not isinstance(module.embed, HostEngramTable)
               for module in model.modules()):
            raise ValueError("Host Engram configuration still contains a device replacement")
    return build_engram_external_state(model, context)


def _load_encoder_parallel_spec():
    """Load DeepSeek construction rules and its model-bound bridge factory lazily."""
    from hyper_parallel.models.deepseek_v41.components.vision_attention import (  # pylint: disable=C0415
        get_deepseek_v41_encoder_parallel_spec,
    )

    return get_deepseek_v41_encoder_parallel_spec()


def _load_pipeline():
    """Load the model-owned stage protocol without importing the model eagerly."""
    from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import get_pipeline_spec  # pylint: disable=C0415

    return get_pipeline_spec()


def _replacements(model, context):
    """Provide CSA2 and requested Engram layouts unless overridden by the recipe."""
    # Resolve the canonical class after model construction to avoid a spec/model import cycle.
    from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import (  # pylint: disable=import-outside-toplevel
        DeepseekV41Attention,
        DeepseekV41Engram,
    )

    requests = []
    if any(isinstance(module, DeepseekV41Attention) for module in model.modules()):
        requests.append(ModuleReplacementRequest(
            match=("model.layers.*.self_attn",), target=CompressedSparseAttention2,
            module_type=DeepseekV41Attention,
        ))
    backend = getattr(getattr(model, "config", None), "engram_storage_backend", "device")
    needs_engram_binding = (
        context.get("vp") or context.get("cp")
        or (context.get("tp") and context.get("sequence_parallel")) or backend == "host"
    )
    if needs_engram_binding and any(isinstance(module, DeepseekV41Engram) for module in model.modules()):
        requests.append(ModuleReplacementRequest(
            match=("model.layers.*.engram",), target=Engram, module_type=DeepseekV41Engram,
            kwargs={"engram_storage_backend": backend},
        ))
    return tuple(requests)


MODEL_SPEC = ModelAdapterSpec(
    architecture="DeepseekV41ForCausalLM",
    model_type="deepseek_v41",
    replacements=_replacements,
    expert_parallel=_load_expert_parallel,
    external_state=build_deepseek_v41_external_state,
    sharding_rules=build_parameter_sharding_rules,
    fsdp_wrap_modules=get_fsdp_wrap_modules,
    fsdp_excluded_subtrees=get_fsdp_excluded_subtrees,
    fsdp_execution_order=get_fsdp_execution_order,
    activation_checkpointing=configure_deepseek_v41_activation_checkpointing,
    encoder_parallel=_load_encoder_parallel_spec,
    pipeline_parallel=_load_pipeline,
    microbatch_sum_metrics=("dspark_supervised_tokens",),
)

register_custom_model(
    "DeepseekV41ForCausalLM",
    "hyper_parallel.models.deepseek_v41.modeling_deepseek_v41",
    "DeepseekV41ForCausalLM",
)
register_deepseek_v41_checkpoint_mapping()

__all__ = ["MODEL_SPEC"]
