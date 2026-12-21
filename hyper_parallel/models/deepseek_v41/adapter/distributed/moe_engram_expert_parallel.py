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
"""Dispatch DeepSeek-V4.1 MoE experts and Engram lookups over EP."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from functools import partial
import inspect
from types import MethodType
from typing import Any, Callable

import torch
import torch.distributed as dist

from hyper_parallel.components.modules.engram import local_token_mask
from hyper_parallel.core.activation_memory.recompute_state import get_recompute_state
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.distributed.expert_parallel.experts import (
    bind_local_expert_forward,
    ep_routed_forward,
    require_attrs,
)
from hyper_parallel.distributed.recipe_spec import local_compute
from hyper_parallel.models.deepseek_v41.adapter.distributed.megamoe import (
    DeepseekV41MegaMoeExperts, _swiglu_limit,
)
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import deepseek_v41_swiglu
from hyper_parallel.models.replacement import module_replacement


def _deepseek_v41_unclamped_gate(gate_up: torch.Tensor) -> torch.Tensor:
    """Apply native FP32 SwiGLU when a nonpositive limit disables clamping."""
    gate, up = gate_up.float().chunk(2, dim=-1)
    return deepseek_v41_swiglu(gate, up, 0.0).to(gate_up.dtype)


def _deepseek_v41_grouped_expert_forward(
        experts: torch.nn.Module,
        hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
) -> torch.Tensor:
    """Run FP32 clamped SwiGLU between two grouped GEMMs.

    The generic EP path has already sorted ``hidden_states`` into expert-major
    order. Routed and shared experts reuse the native FP32 clamp and SwiGLU
    implementation. Nonpositive limits disable clamping; the down projection
    still receives the original hidden-state dtype.
    """
    # The shared primitive imports optional torch_npu; keep CPU/GPU imports lazy.
    from hyper_parallel.components.functional import grouped_matmul  # pylint: disable=C0415

    group_list = torch.cumsum(
        tokens_per_expert.to(device=hidden_states.device, dtype=torch.int64),
        dim=0,
    )
    gate_up = grouped_matmul(  # pylint: disable=not-callable
        hidden_states,
        experts.gate_up_proj.transpose(1, 2),
        bias=None,
        group_list=group_list,
        group_type=0,
        group_list_type=0,
    )
    # Cast the packed projections once; the shared helper's casts are then no-ops.
    gate, up = gate_up.float().chunk(2, dim=-1)
    intermediate = deepseek_v41_swiglu(gate, up, experts.limit)
    return grouped_matmul(  # pylint: disable=not-callable
        intermediate.to(hidden_states.dtype),
        experts.down_proj.transpose(1, 2),
        bias=None,
        group_list=group_list,
        group_type=0,
        group_list_type=0,
    )


def _local_router_metadata(tensor: torch.Tensor | None, states: torch.Tensor, tp_mesh: Any) -> torch.Tensor | None:
    """Slice CP-local metadata when an EP router keeps the TP sequence shard."""
    if tensor is None or tensor.shape == states.shape[:-1]:
        return tensor
    local_length = states.shape[-2]
    if tp_mesh is None or tensor.shape[-1] != local_length * tp_mesh.size():
        raise ValueError("router metadata must match the local or TP-gathered token dimensions")
    return tensor.narrow(-1, tp_mesh.get_local_rank() * local_length, local_length)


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


@module_replacement
def replace_deepseek_v41_grouped_experts(
        *, module: torch.nn.Module, module_fqn: str, context: Mapping[str, Any],
        moonep: bool = False, moonep_replica_capacity: int | None = None,
) -> torch.nn.Module:
    """Adopt the packed V4.1 projections with native FP32 clamped SwiGLU.

    Args:
        module: Original routed experts with the packed Transformers layout.
        module_fqn: Path of the routed experts in the model.
        context: Builder context for selecting the local or EP member.
        moonep: Use collective MoonEP while preserving the model-owned activation policy.
        moonep_replica_capacity: Maximum distinct remote experts per execution rank.

    Returns:
        GroupedExperts family member preserving the source parameters.

    Note:
        The source uses the Transformers 5.11+ packed expert contract. Only
        the activation differs: clamp and SwiGLU use the model's FP32 helper.
        Parameter packing, router decisions and shared experts are unchanged.
    """
    # Load the optional grouped-expert kernels only when this replacement is selected.
    from hyper_parallel.components.modules import GroupedExperts  # pylint: disable=C0415
    from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (  # pylint: disable=C0415
        GroupedExpertsModule,
    )

    source = GroupedExpertsModule(
        module=module, module_fqn=module_fqn, context=context,
        activation=partial(deepseek_v41_swiglu, limit=module.limit),
    )
    experts = GroupedExperts(module=source, module_fqn=module_fqn, context=context,
                             moonep=moonep, moonep_replica_capacity=moonep_replica_capacity)
    return experts


def _router(
        module: Any,
        hidden_states: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        router_token_mask: torch.Tensor | None = None,
        router_sequence_ids: torch.Tensor | None = None,
        router_num_sequences: int | None = None,
        sequence_partition_groups: tuple[Any, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the V4.1 learned router's selected experts and weights."""
    output = module.gate(
        hidden_states, image_mask=image_mask, token_mask=router_token_mask,
        sequence_ids=router_sequence_ids, num_sequences=router_num_sequences,
        sequence_partition_groups=sequence_partition_groups,
    )
    if not isinstance(output, (tuple, list)) or len(output) != 3:
        raise TypeError("DeepSeek-V4.1 gate must return logits, weights, and indices")
    _, weights, indices = output
    return indices, weights


def _routed_and_shared_forward(
        module: Any,
        hidden_states: torch.Tensor,
        image_mask: torch.Tensor | None,
        ep_group: Any,
        router_token_mask: torch.Tensor | None = None,
        router_sequence_ids: torch.Tensor | None = None,
        router_num_sequences: int | None = None,
        sequence_partition_groups: tuple[Any, ...] = (),
        *,
        ep_size: int,
        fix_router: bool = False,
) -> torch.Tensor:
    """Dispatch routed experts and add the V4.1 shared expert branch."""
    def router_fn(target: Any, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Route with statistics over the current token partitions.

        Args:
            target: MoE block exposing the learned router.
            states: Token activations on the current partition.

        Returns:
            Selected expert indices and differentiable routing weights.
        """
        return _router(
            target, states, image_mask, router_token_mask, router_sequence_ids,
            router_num_sequences, sequence_partition_groups=sequence_partition_groups,
        )

    routed = ep_routed_forward(
        module, hidden_states,
        router_fn=_resolve_router(router_fn, ep_size=ep_size, fix_router=fix_router), ep_group=ep_group,
    )
    return routed + module.shared_experts(hidden_states)


def _resolve_router(router_fn: Callable, ep_size: int, fix_router: bool = False) -> Callable:
    """Keep learned gate work and optionally balance destinations for benchmarks.

    Only dispatch indices change; weights keep their original autograd graph.
    Fixed assignments ignore gate scores and must only be used for performance tests.
    Both native EP and MegaMoe supply the size of their expert-parallel mesh.
    """
    if not fix_router:
        return router_fn

    def balanced_router(module: Any, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Spread slots across destination ranks before cycling their experts.

        Args:
            module: MoE block exposing the learned gate.
            hidden_states: Local token activations passed to the learned router.

        Returns:
            Balanced expert indices and unchanged learned routing weights.
        """
        indices, weights = router_fn(module, hidden_states)
        expert_count = module.gate.num_experts
        if expert_count <= 0 or ep_size <= 0 or expert_count % ep_size != 0:
            raise ValueError("The positive global expert count must be divisible by the positive EP size")
        local_count = expert_count // ep_size
        slots = torch.arange(indices.numel(), device=indices.device, dtype=torch.long)
        balanced = (slots % ep_size) * local_count + (slots // ep_size) % local_count
        return balanced.view_as(indices).to(indices.dtype), weights

    return balanced_router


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
    tp_size = 1 if tp_mesh is None else tp_mesh.size()
    tp_rank = 0 if tp_mesh is None else tp_mesh.get_local_rank()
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

    def auxiliary_compute_fn(
            module: Any,
            hidden_states: torch.Tensor,
            input_ids: torch.Tensor | None = None,
            image_mask: torch.Tensor | None = None,
            router_token_mask: torch.Tensor | None = None,
            router_sequence_ids: torch.Tensor | None = None,
            router_num_sequences: int | None = None,
    ) -> torch.Tensor:
        """Run text and image routing through the same dispatch/combine path.

        Args:
            module: MLP owning routed and shared experts.
            hidden_states: Token activations before expert dispatch.
            input_ids: Unused by learned routing.
            image_mask: Optional image-token mask.
            router_token_mask: Optional valid-token mask.
            router_sequence_ids: Optional packed logical sample IDs.
            router_num_sequences: Global sample count within this microbatch.
        """
        del input_ids
        return _routed_and_shared_forward(
            module, hidden_states, _local_router_metadata(image_mask, hidden_states, tp_mesh), ep_group,
            router_token_mask=_local_router_metadata(router_token_mask, hidden_states, tp_mesh),
            router_sequence_ids=_local_router_metadata(router_sequence_ids, hidden_states, tp_mesh),
            router_num_sequences=router_num_sequences, sequence_partition_groups=sequence_groups,
            ep_size=ep_size, fix_router=fix_router,
        )

    if "router_token_mask" in inspect.signature(module.forward).parameters:
        return auxiliary_compute_fn

    if "image_mask" not in inspect.signature(module.forward).parameters:
        def text_compute_fn(
                module: Any,
                hidden_states: torch.Tensor,
                input_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            """Run the text-only source contract without visual routing state.

            Args:
                module: Routed and shared expert module.
                hidden_states: Current decoder hidden rows.
                input_ids: Unused token IDs from the local compute contract.
            """
            del input_ids
            return _routed_and_shared_forward(
                module, hidden_states, None, ep_group, ep_size=ep_size, fix_router=fix_router,
            )

        return text_compute_fn

    def multimodal_compute_fn(
            module: Any,
            hidden_states: torch.Tensor,
            input_ids: torch.Tensor | None = None,
            image_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the multimodal source contract with optional visual routing state.

        Args:
            module: Routed and shared expert module.
            hidden_states: TP-local decoder hidden rows.
            input_ids: Unused token IDs from the local compute contract.
            image_mask: CP-local mask identifying image tokens.
        """
        del input_ids
        local_image_mask = local_token_mask(
            image_mask, hidden_states, tp_rank=tp_rank, tp_size=tp_size,
        )
        return _routed_and_shared_forward(
            module, hidden_states, local_image_mask, ep_group, ep_size=ep_size, fix_router=fix_router,
        )

    return multimodal_compute_fn


_MERGED_OUTPUT_RECORDS = object()


def _load_merged_output(experts: DeepseekV41MegaMoeExperts) -> Any:
    """Resolve the optional backend at binding time, before any expert collectives."""
    if experts.dispatch_mode != "push" or not experts.apply_probs_before_fc2:
        raise ValueError("Selective expert recompute requires push and apply_probs_before_fc2=True")
    try:
        # The selective backend is optional for ordinary MegaMoe configurations.
        from hyper_multicore.modules.mega_moe.backends.bf16.selective import MergedOutput  # pylint: disable=C0415
    except ImportError as exc:
        raise RuntimeError("Selective expert recompute requires HyperMulticore BF16 MergedOutput support") from exc
    return MergedOutput


def _merge_checkpoint_experts(module: Any, hidden: torch.Tensor, indices: torch.Tensor,
                              weights: torch.Tensor, backend: Any) -> torch.Tensor:
    """Pair learned destinations and a merged output with exactly one checkpoint invocation."""
    state = get_recompute_state()
    if state is None:
        return module.experts(hidden, indices, weights) + module.shared_experts(hidden)
    if not torch.is_grad_enabled() or not state.preserve_rng_state:
        raise RuntimeError("Selective expert recompute requires non-reentrant checkpointing with RNG preservation")
    records = state.get_resource(_MERGED_OUTPUT_RECORDS, deque)
    if not state.is_recomputing:
        result = module.experts(hidden, indices, weights) + module.shared_experts(hidden)
        records.append((id(module), backend.record(result), indices.detach(), indices._version, result.requires_grad))
        return result

    if not records:
        raise RuntimeError("Missing expert output for this checkpoint invocation")
    owner, record, destinations, version, needs_grad = records.popleft()
    if (owner != id(module) or destinations._version != version or destinations.shape != indices.shape
            or destinations.dtype != indices.dtype or destinations.device != indices.device):
        raise RuntimeError("Expert destinations do not match the checkpoint invocation")
    # The backend rebuilds the routed activations needed by backward. The gate
    # still computes differentiable weights and the shared expert runs normally.
    output = record.replay(lambda: module.experts(hidden, destinations, weights),
                           lambda: module.shared_experts(hidden))
    # A detached alias would suppress saved tensors of downstream ops such as
    # square(). Only the original forward graph participates in backward.
    return output.detach().requires_grad_(needs_grad)


@local_compute
def deepseek_v41_megamoe_compute_fn(
        *, module: Any, mesh: Any, tp_mesh: Any, cp_mesh: Any, ep_mesh: Any,
        fix_router: bool = False,
        selective_expert_recompute: bool = False,
        chunk_moe_pieces: int = 0,
) -> Callable:
    """Bind a declaratively replaced expert module to the full EP mesh.

    Router statistics reduce CP/TP token partitions; bias updates also reduce
    DP axes. Parameter sharding and FSDP remain framework-owned.

    Args:
        module: V4.1 MoE block with the MegaMoe expert replacement.
        mesh: Region mesh whose root supplies data-parallel bias statistics groups.
        tp_mesh: Tensor-parallel mesh used to align router metadata and statistics.
        cp_mesh: Context-parallel mesh supplying token-partition statistics groups.
        ep_mesh: Expert-parallel mesh owning the routed experts, or None for EP=1.
        fix_router: Enable benchmark-only balanced destinations while preserving
            learned weights and gradients. Keep false for normal training.
            Enabled auxiliary statistics still describe learned gate decisions;
            pure throughput runs can disable both router coefficients.
        selective_expert_recompute: Use the optional BF16 activation-only
            backend during non-reentrant replay. Requires reproducible routing.
        chunk_moe_pieces: Benchmark-only equal-size AllToAll pipeline for the balanced
            router. Zero keeps the original MegaMoE executor.

    Returns:
        The local compute callable matching the source forward signature.
    """
    require_attrs(module, "gate", "experts", "shared_experts", owner="DeepSeek-V4.1 MegaMoe")
    if module.is_hash:
        raise ValueError("DeepSeek-V4.1 MegaMoe requires learned routing")
    if not isinstance(fix_router, bool):
        raise ValueError("fix_router must be a boolean")
    if not isinstance(module.experts, DeepseekV41MegaMoeExperts):
        raise TypeError("MegaMoe compute requires the DeepseekV41MegaMoeExperts module replacement")
    if not isinstance(selective_expert_recompute, bool):
        raise TypeError("selective_expert_recompute must be a bool")
    if (isinstance(chunk_moe_pieces, bool) or not isinstance(chunk_moe_pieces, int)
            or chunk_moe_pieces not in (0, 1, 2, 4, 8)):
        raise ValueError("chunk_moe_pieces must be 0, 1, 2, 4 or 8")
    if chunk_moe_pieces and (not fix_router or selective_expert_recompute):
        raise ValueError("Chunk MoE requires fix_router=True and selective_expert_recompute=False")
    replay_backend = _load_merged_output(module.experts) if selective_expert_recompute else None
    if _swiglu_limit(module.shared_experts.limit) != module.experts.swiglu_limit:
        raise ValueError("Routed and shared experts must have the same swiglu_limit")
    ep_group = None if ep_mesh is None else ep_mesh.get_group("ep")
    ep_size = 1 if ep_mesh is None else ep_mesh["ep"].size()
    tp_size = 1 if tp_mesh is None else tp_mesh.size()
    if tp_size > 1:
        if ep_size <= 1:
            raise ValueError("DSV4.1 MegaMoe with TP>1 requires EP>1")
        if not module.experts.sequence_parallel:
            raise ValueError("DSV4.1 MegaMoe with TP>1 requires sequence_parallel=true")
    tp_rank = 0 if tp_mesh is None else tp_mesh.get_local_rank()
    if dist.is_initialized() and dist.get_world_size(ep_group) != ep_size:
        raise ValueError("MegaMoe EP mesh and process group sizes must match")
    sequence_groups = _configure_router_statistics(module.gate, mesh, tp_mesh, cp_mesh)
    if chunk_moe_pieces:
        if ep_size != 128 or tp_size != 1 or module.gate.num_experts != module.experts.global_experts:
            raise ValueError("Chunk MoE requires EP128, TP1 and matching gate and expert counts")
        module.experts.configure(ep_group, module.gate.top_k, chunk_moe_pieces=chunk_moe_pieces)
    else:
        module.experts.configure(ep_group, module.gate.top_k)

    def compute_fn(
            module: Any, hidden_states: torch.Tensor,
            input_ids: torch.Tensor | None = None, image_mask: torch.Tensor | None = None,
            router_token_mask: torch.Tensor | None = None,
            router_sequence_ids: torch.Tensor | None = None,
            router_num_sequences: int | None = None,
    ) -> torch.Tensor:
        """Run training-aware routing and shared experts around the MegaMoe call.

        Args:
            module: MLP owning the router and experts.
            hidden_states: Token activations before expert dispatch.
            input_ids: Unused by learned routing.
            image_mask: Optional CP-local image-token mask.
            router_token_mask: Optional CP-local valid-token mask.
            router_sequence_ids: Optional CP-local packed sample IDs.
            router_num_sequences: Total logical sample count in the microbatch.
        """
        del input_ids
        local_image_mask = local_token_mask(
            image_mask, hidden_states, tp_rank=tp_rank, tp_size=tp_size,
        )
        if local_image_mask is not None:
            # Slicing multiple batch rows leaves gaps, which native MegaGate rejects.
            local_image_mask = local_image_mask.contiguous()

        def router_fn(target: Any, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Keep training metadata attached to the learned gate before balancing.

            Args:
                target: MoE block exposing the learned router.
                states: Token activations on the current partition.

            Returns:
                Selected expert indices and differentiable routing weights.
            """
            return _router(
                target, states, local_image_mask,
                router_token_mask=_local_router_metadata(router_token_mask, states, tp_mesh),
                router_sequence_ids=_local_router_metadata(router_sequence_ids, states, tp_mesh),
                router_num_sequences=router_num_sequences, sequence_partition_groups=sequence_groups,
            )

        if chunk_moe_pieces:
            # The permutation encodes exactly the balanced destinations from _resolve_router.
            # Run the real gate once to preserve auxiliary losses and differentiable scores.
            _, weights = router_fn(module, hidden_states)
            return module.experts(hidden_states, None, weights) + module.shared_experts(hidden_states)
        indices, weights = _resolve_router(router_fn, fix_router=fix_router, ep_size=ep_size)(module, hidden_states)
        if replay_backend is not None:
            return _merge_checkpoint_experts(module, hidden_states, indices, weights, replay_backend)
        return module.experts(hidden_states, indices, weights) + module.shared_experts(hidden_states)

    if "image_mask" in inspect.signature(module.forward).parameters:
        return compute_fn

    def text_compute_fn(
            module: Any,
            hidden_states: torch.Tensor,
            input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Match the text-only source forward without visual routing arguments.

        Args:
            module: Routed and shared expert module.
            hidden_states: Current decoder hidden rows.
            input_ids: Unused token IDs from the local compute contract.
        """
        return compute_fn(module, hidden_states, input_ids)

    return text_compute_fn


__all__ = ["deepseek_v41_ep_compute_fn", "deepseek_v41_megamoe_compute_fn"]
