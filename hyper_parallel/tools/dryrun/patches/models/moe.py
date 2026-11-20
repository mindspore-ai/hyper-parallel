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
"""Network patch for routed-expert (MoE) value-dependent dispatch and compute."""

import sys
from dataclasses import dataclass
from types import MethodType, SimpleNamespace
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist
from torch.nn import functional

from hyper_parallel.core.context_parallel.utils import all_to_all_single
from hyper_parallel.core.utils.communication import differentiable_all_to_all_single
from hyper_parallel.distributed.expert_parallel import experts as ep_experts
from hyper_parallel.distributed.expert_parallel.experts import _aggregate_ep_outputs

_MOE_REPLAY_MODES = ("balanced", "hotspot", "explicit")


@dataclass(frozen=True)
class _DryRunMoERoutingPlan:
    """Aggregate routed-token load for one MoE dry-run invocation."""

    source_expert_loads: tuple[tuple[int, ...], ...]
    local_expert_loads: tuple[int, ...]
    received_expert_loads: tuple[int, ...]
    input_split_sizes: tuple[int, ...]
    output_split_sizes: tuple[int, ...]
    outgoing_tokens: int


@dataclass(frozen=True)
class _DryRunMoEDispatchContext:
    """Shape-only state retained between dry-run dispatch and combine."""

    rank_major_shape: tuple[int, ...]
    permuted_indices: Any
    input_split_sizes: tuple[int, ...]
    output_split_sizes: tuple[int, ...]


def _is_supported_moe_module(module: Any) -> bool:
    """Return whether a module exposes a supported routed-expert layout."""
    experts = getattr(module, "experts", None)
    if experts is None or (
            getattr(module, "gate", None) is None
            and getattr(module, "router", None) is None
    ):
        return False
    layouts = (
        ("w1", "w2", "w3"),
        ("gate_up_proj", "down_proj"),
        ("gate_proj", "up_proj", "down_proj"),
    )
    return any(all(hasattr(experts, name) for name in layout) for layout in layouts)


class _MoERoutingPlans:
    """Routed-expert replay mode and the load plans derived during the step."""

    def __init__(
            self,
            mode: str = "balanced",
            source_expert_loads: Optional[list] = None,
            hotspot_expert: int = 0,
    ) -> None:
        """Validate the replay mode once for the whole process."""
        if mode not in _MOE_REPLAY_MODES:
            raise ValueError(f"MoE replay mode must be one of {_MOE_REPLAY_MODES}, got {mode!r}")
        if mode == "explicit" and not isinstance(source_expert_loads, list):
            raise ValueError("MoE explicit replay requires source_expert_loads")
        if mode == "hotspot" and (
                not isinstance(hotspot_expert, int)
                or isinstance(hotspot_expert, bool)
                or hotspot_expert < 0
        ):
            raise ValueError("MoE hotspot replay requires a non-negative hotspot_expert")
        self.mode = mode
        self._source_expert_loads = source_expert_loads
        self._hotspot_expert = hotspot_expert
        self._resolved_moe_plans: Dict[str, Dict[str, Any]] = {}

    def metadata(self) -> Dict[str, Any]:
        """Return a JSON-safe replay summary for the memory report."""
        return {"mode": self.mode, "resolved_layers": self._resolved_moe_plans}

    def _moe_routing_matrix(
            self,
            ep_size: int,
            num_experts: int,
            expected: int,
            module_name: str,
    ) -> tuple[tuple[int, ...], ...]:
        """Build the configured or synthetic source-to-expert load matrix."""
        if self.mode == "explicit":
            return self._explicit_moe_matrix(
                self._source_expert_loads,
                ep_size,
                num_experts,
                expected,
                module_name,
            )

        hotspot = int(self._hotspot_expert)
        if self.mode == "hotspot" and not 0 <= hotspot < num_experts:
            raise ValueError(f"MoE hotspot_expert for {module_name!r} must be in [0, {num_experts})")
        if self.mode == "hotspot":
            row = tuple(expected if index == hotspot else 0 for index in range(num_experts))
        else:
            base, remainder = divmod(expected, num_experts)
            row = tuple(base + int(index < remainder) for index in range(num_experts))
        return tuple(row for _ in range(ep_size))

    @staticmethod
    def _local_expert_start(
            module_name: str,
            ep_size: int,
            ep_rank: int,
            num_experts: int,
            local_expert_count: int,
    ) -> int:
        """Validate the expert layout and return this rank's first expert."""
        if local_expert_count < 1:
            raise ValueError(f"MoE {module_name!r} has no local experts")
        if local_expert_count == num_experts:
            return 0
        if num_experts % ep_size or local_expert_count != num_experts // ep_size:
            raise ValueError(f"MoE {module_name!r} local expert layout is incompatible with EP={ep_size}")
        return ep_rank * local_expert_count

    @staticmethod
    def _expert_ranges(
            ep_size: int,
            num_experts: int,
            local_expert_count: int,
    ) -> tuple[tuple[int, int], ...]:
        """Return the global expert range owned by each destination rank."""
        if local_expert_count == num_experts:
            return ((0, num_experts),)
        return tuple(
            (rank * local_expert_count, (rank + 1) * local_expert_count)
            for rank in range(ep_size)
        )

    def moe_routing_plan(
            self,
            module_name: str,
            module: Any,
            ep_size: int,
            ep_rank: int,
            local_tokens: int,
            local_expert_count: int,
    ) -> _DryRunMoERoutingPlan:
        """Build aggregate EP source-to-expert load for one MoE layer."""
        num_experts = int(module.num_experts)
        expected = local_tokens * int(module.top_k)
        matrix = self._moe_routing_matrix(ep_size, num_experts, expected, module_name)
        start = self._local_expert_start(
            module_name, ep_size, ep_rank, num_experts, local_expert_count,
        )
        local_loads = tuple(
            sum(row[index] for row in matrix)
            for index in range(start, start + local_expert_count)
        )
        received_loads = tuple(
            matrix[source_rank][expert_index]
            for source_rank in range(ep_size)
            for expert_index in range(start, start + local_expert_count)
        )
        expert_ranges = self._expert_ranges(ep_size, num_experts, local_expert_count)
        input_splits = tuple(
            sum(matrix[ep_rank][start_index:end_index])
            for start_index, end_index in expert_ranges
        )
        output_splits = tuple(
            sum(matrix[source_rank][start:start + local_expert_count])
            for source_rank in range(ep_size)
        )
        plan = _DryRunMoERoutingPlan(
            matrix,
            local_loads,
            received_loads,
            input_splits,
            output_splits,
            sum(matrix[ep_rank]),
        )
        self._resolved_moe_plans[module_name] = {
            "source_expert_loads": [list(row) for row in plan.source_expert_loads],
            "local_expert_loads": list(plan.local_expert_loads),
            "received_expert_loads": list(plan.received_expert_loads),
            "input_split_sizes": list(plan.input_split_sizes),
            "output_split_sizes": list(plan.output_split_sizes),
            "outgoing_tokens": plan.outgoing_tokens,
        }
        return plan

    @staticmethod
    def _explicit_moe_matrix(
            source_loads: Any,
            ep_size: int,
            num_experts: int,
            expected: int,
            module_name: str,
    ) -> tuple[tuple[int, ...], ...]:
        """Validate the configured aggregate EP traffic matrix."""
        if not isinstance(source_loads, list) or len(source_loads) != ep_size:
            raise ValueError(f"MoE explicit source_expert_loads for {module_name!r} must have {ep_size} rows")
        matrix = []
        for source_rank, row in enumerate(source_loads):
            if not isinstance(row, list) or len(row) != num_experts:
                raise ValueError(
                    f"MoE explicit source_expert_loads row {source_rank} for {module_name!r} "
                    f"must have {num_experts} entries"
                )
            if any(
                    not isinstance(count, int) or isinstance(count, bool) or count < 0
                    for count in row
            ):
                raise ValueError("MoE explicit source_expert_loads entries must be non-negative integers")
            if sum(row) != expected:
                raise ValueError(
                    f"MoE explicit source_expert_loads row {source_rank} for {module_name!r} must sum to "
                    f"local_tokens * top_k ({expected}), got {sum(row)}"
                )
            matrix.append(tuple(row))
        return tuple(matrix)


class _MoERoutingRuntime:
    """Shape and memory replay for routed-expert modules."""

    def __init__(self, plans: _MoERoutingPlans, model: Any, mesh: Any) -> None:
        """Bind the replay mode to one parallelized model and mesh."""
        self._plans = plans
        self._model = model
        self._mesh = mesh
        self._moe_module_names: Dict[int, str] = {}
        self._original_ep_compute: Any = None

    def install(self) -> "_MoERoutingRuntime":
        """Patch every supported routed-expert module for the rest of the process."""
        self._patch_moe()
        return self

    def _patch_moe(self) -> None:
        """Patch supported MoE execution modules without changing their classes."""
        module_names = set()
        for module_name, module in self._model.named_modules():
            if module_name and self._is_supported_moe_module(module):
                module_names.add(module_name)
                self._moe_module_names[id(module)] = module_name
                if self._mesh.ep_size > 1:
                    continue

                def dry_run_forward(
                        current_module: Any,
                        x: Any,
                        *args: Any,
                        name: str = module_name,
                        **kwargs: Any,
                ) -> Any:
                    """Execute the configured value-independent MoE path."""
                    del args, kwargs
                    return self._run_moe_forward(name, current_module, x)

                module.forward = MethodType(dry_run_forward, module)
        if self._mesh.ep_size > 1 and module_names:
            self._original_ep_compute = ep_experts.ep_routed_forward

            def dry_run_ep_compute(
                    module: Any,
                    hidden_states: Any,
                    *,
                    router_fn: Any,
                    ep_group: Any,
            ) -> Any:
                """Execute configured EP shapes inside the existing local region."""
                return self._run_hf_native_ep_compute(
                    module,
                    hidden_states,
                    router_fn=router_fn,
                    ep_group=ep_group,
                )

            # Patch every module namespace that re-exported ep_routed_forward.
            # Inspect __dict__ directly so PEP 562 lazy-import hooks are not triggered.
            for loaded_module in list(sys.modules.values()):
                if loaded_module is None:
                    continue
                if loaded_module.__dict__.get("ep_routed_forward") is self._original_ep_compute:
                    loaded_module.ep_routed_forward = dry_run_ep_compute

    @staticmethod
    def _is_supported_moe_module(module: Any) -> bool:
        """Return whether a module exposes one of the supported expert layouts."""
        return _is_supported_moe_module(module)

    @staticmethod
    def _moe_dimensions(module: Any) -> tuple[int, int]:
        """Return global expert count and top-k for a supported MoE module."""
        experts = module.experts
        config = getattr(module, "config", None)
        num_experts = (
            getattr(experts, "num_experts", None)
            or getattr(module, "num_experts", None)
            or getattr(config, "num_experts", None)
            or getattr(config, "n_routed_experts", None)
        )
        top_k = (
            getattr(module, "top_k", None)
            or getattr(getattr(module, "gate", None), "top_k", None)
            or getattr(config, "num_experts_per_tok", None)
            or getattr(config, "top_k", None)
        )
        if num_experts is None or top_k is None:
            raise ValueError(f"Cannot resolve expert count/top-k for {type(module).__name__}")
        return int(num_experts), int(top_k)

    @staticmethod
    def _local_weight(weight: Any) -> Any:
        """Return a local expert-weight shard while preserving FakeTensor state."""
        return weight.to_local() if hasattr(weight, "to_local") else weight

    def _expert_weight_layout(self, module: Any) -> tuple[str, tuple[Any, ...]]:
        """Extract local expert weights from a supported MoE module."""
        experts = module.experts
        if all(hasattr(experts, name) for name in ("w1", "w2", "w3")):
            return "three_projection", tuple(
                self._local_weight(getattr(experts, name)) for name in ("w1", "w2", "w3")
            )
        if all(hasattr(experts, name) for name in ("gate_up_proj", "down_proj")):
            return "packed_gate_up", (
                self._local_weight(experts.gate_up_proj),
                self._local_weight(experts.down_proj),
            )
        if all(hasattr(experts, name) for name in ("gate_proj", "up_proj", "down_proj")):
            return "three_projection", (
                self._local_weight(experts.gate_proj),
                self._local_weight(experts.down_proj),
                self._local_weight(experts.up_proj),
            )
        raise ValueError(
            f"MoE module {type(module).__name__!r} does not expose a supported expert-weight layout"
        )

    def _run_moe_forward(self, module_name: str, module: Any, x: Any) -> Any:
        """Run a value-independent analogue of the real routed MoE path."""
        batch_size, sequence_length, hidden_size = x.shape
        ep_size, ep_rank = self._ep_group_identity()
        layout, weights = self._expert_weight_layout(module)
        num_experts, top_k = self._moe_dimensions(module)
        routing_module = SimpleNamespace(num_experts=num_experts, top_k=top_k)
        plan = self._plans.moe_routing_plan(
            module_name, routing_module, ep_size, ep_rank,
            int(batch_size * sequence_length), int(weights[0].shape[0]),
        )
        x_flat = x.view(-1, hidden_size)
        shared_output = None
        if getattr(module, "shared_expert", None) is not None:
            shared_output = module.shared_expert(x_flat)
        routed_input, top_weights, permutation, inverse_permutation, token_counts = self._dry_run_route(
            module_name, module, x_flat, plan, num_experts, top_k,
        )
        expert_input, dispatch_context = self._dry_run_dispatch(
            routed_input, token_counts, plan, ep_size, int(weights[0].shape[0]),
        )
        expert_output = self._run_grouped_experts(
            layout, weights, expert_input, plan.local_expert_loads,
        )
        combined = self._dry_run_combine(expert_output, dispatch_context)
        routed_output = self._dry_run_weight_and_unpermute(
            module, x_flat, combined, top_weights, permutation, inverse_permutation, top_k,
        )
        output = routed_output
        if shared_output is not None:
            shared_gate = torch.sigmoid(module.shared_expert_gate(x_flat))
            output = output + shared_gate * shared_output
        if hasattr(module, "last_aux_loss"):
            module.last_aux_loss = None
        return output.view(batch_size, sequence_length, hidden_size)

    def _run_hf_native_ep_compute(
            self,
            module: Any,
            hidden_states: Any,
            *,
            router_fn: Any,
            ep_group: Any,
    ) -> Any:
        """Replay the Trainer's EP lifecycle with configured split sizes."""
        module_name = self._moe_module_names.get(id(module))
        if module_name is None:
            raise ValueError(
                f"Dry-run EP compute received an unregistered {type(module).__name__}"
            )
        ep_size = int(ep_group.size())
        ep_rank = int(dist.get_rank(group=ep_group))
        num_experts, top_k = self._moe_dimensions(module)
        local_expert_count = int(module.experts.local_expert_count)
        batch_size, sequence_length, hidden_size = hidden_states.shape
        local_tokens = int(batch_size * sequence_length)
        routing_module = SimpleNamespace(num_experts=num_experts, top_k=top_k)
        plan = self._plans.moe_routing_plan(
            module_name, routing_module, ep_size, ep_rank, local_tokens, local_expert_count,
        )

        flattened_states = hidden_states.reshape(-1, hidden_size)
        topk_indices, topk_weights = router_fn(module, hidden_states)
        flattened_weights = topk_weights.reshape(-1).to(flattened_states.dtype)
        source_indices = torch.arange(
            local_tokens, device=flattened_states.device,
        ).repeat_interleave(top_k)
        dispatch_order = topk_indices.reshape(-1).argsort()
        dispatched_states = flattened_states[source_indices[dispatch_order]].contiguous()
        received_states = self._differentiable_all_to_all(
            dispatched_states, plan.input_split_sizes, plan.output_split_sizes,
        )
        received_expert_indices = torch.empty(
            (sum(plan.output_split_sizes),), dtype=torch.int64, device=hidden_states.device,
        )

        experts = module.experts
        had_forward = "forward" in experts.__dict__
        original_forward = experts.__dict__.get("forward")

        def grouped_forward(current_experts: Any, dispatched: Any, local_indices: Any) -> Any:
            """Execute grouped or eager local experts with the planned loads."""
            del local_indices
            layout, weights = self._expert_weight_layout(SimpleNamespace(experts=current_experts))
            if not getattr(current_experts, "_ep_use_grouped_gemm", False):
                return self._run_eager_experts(
                    current_experts, layout, weights, dispatched, plan.local_expert_loads,
                )
            return self._run_grouped_experts(
                layout, weights, dispatched, plan.local_expert_loads,
            )

        experts.forward = MethodType(grouped_forward, experts)
        try:
            local_outputs = experts(received_states, received_expert_indices)
        finally:
            if had_forward:
                experts.forward = original_forward
            else:
                del experts.forward

        combined = self._differentiable_all_to_all(
            local_outputs.contiguous(), plan.output_split_sizes, plan.input_split_sizes,
        )
        return _aggregate_ep_outputs(
            combined,
            flattened_weights,
            source_indices,
            dispatch_order,
            (batch_size, sequence_length, hidden_size),
        )

    @staticmethod
    def _dry_run_route(
            module_name: str,
            module: Any,
            x_flat: Any,
            plan: _DryRunMoERoutingPlan,
            num_experts: int,
            top_k: int,
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Replay value-independent router, sort, and histogram operators."""
        gate = getattr(module, "gate", None)
        gate_weight = getattr(gate, "weight", None)
        if gate_weight is None:
            raise ValueError(
                f"MoE module {module_name!r} must expose gate.weight for configured dry-run routing"
            )
        router_logits = x_flat @ gate_weight.transpose(0, 1)
        router_probs = functional.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_weights, top_indices = torch.topk(router_probs, top_k, dim=-1)
        top_weights = (top_weights / top_weights.sum(dim=-1, keepdim=True)).to(x_flat.dtype)
        module.router_logits = router_logits

        token_indices = torch.arange(
            x_flat.shape[0], device=x_flat.device,
        ).unsqueeze(1).expand(-1, top_k).reshape(-1)
        expert_indices = top_indices.reshape(-1)
        permutation = torch.argsort(expert_indices, stable=True)
        inverse_permutation = torch.empty_like(permutation)
        inverse_permutation[permutation] = torch.arange(plan.outgoing_tokens, device=x_flat.device)
        routed_input = x_flat[token_indices[permutation]]
        histc_input = expert_indices.float() if x_flat.device.type == "cpu" else expert_indices.int()
        token_counts = torch.histc(
            histc_input, bins=num_experts, min=0, max=num_experts - 1,
        ).to(torch.int64)
        return routed_input, top_weights, permutation, inverse_permutation, token_counts

    def _dry_run_dispatch(
            self,
            routed_input: Any,
            token_counts: Any,
            plan: _DryRunMoERoutingPlan,
            ep_size: int,
            local_expert_count: int,
    ) -> tuple[Any, _DryRunMoEDispatchContext]:
        """Replay counts exchange, token dispatch, and expert permutation."""
        counts_output = self._dry_run_exchange_counts(token_counts, ep_size)
        dispatched = self._differentiable_all_to_all(
            routed_input, plan.input_split_sizes, plan.output_split_sizes,
        )
        rank_major_shape = tuple(dispatched.shape)
        permutation = self._dry_run_rank_to_expert_indices(
            counts_output, sum(plan.output_split_sizes), ep_size, local_expert_count,
        )
        expert_input = dispatched[permutation]
        context = _DryRunMoEDispatchContext(
            rank_major_shape=rank_major_shape,
            permuted_indices=permutation,
            input_split_sizes=plan.input_split_sizes,
            output_split_sizes=plan.output_split_sizes,
        )
        return expert_input, context

    def _dry_run_combine(
            self,
            expert_output: Any,
            context: _DryRunMoEDispatchContext,
    ) -> Any:
        """Replay expert unpermutation and reverse token all-to-all."""
        rank_major_output = expert_output.new_zeros(*context.rank_major_shape)
        rank_major_output[context.permuted_indices] = expert_output
        return self._differentiable_all_to_all(
            rank_major_output, context.output_split_sizes, context.input_split_sizes,
        )

    @staticmethod
    def _dry_run_weight_and_unpermute(
            module: Any,
            x_flat: Any,
            combined: Any,
            top_weights: Any,
            permutation: Any,
            inverse_permutation: Any,
            top_k: int,
    ) -> Any:
        """Apply routing weights and restore the original token order."""
        sorted_weights = top_weights.reshape(-1)[permutation]
        use_fp32_combine = (
            getattr(module, "_hp_moe_tp_enabled", False)
            or getattr(module, "_hp_moe_ep_fp32_routing", False)
        )
        if use_fp32_combine:
            weighted = (
                combined.to(torch.float32) * sorted_weights.to(torch.float32).unsqueeze(-1)
            ).to(combined.dtype)
            unsorted = weighted[inverse_permutation]
            return unsorted.view(
                x_flat.shape[0], top_k, x_flat.shape[-1],
            ).sum(dim=1, dtype=torch.float32).to(x_flat.dtype)
        weighted = combined * sorted_weights.unsqueeze(-1)
        unsorted = weighted[inverse_permutation]
        return unsorted.view(x_flat.shape[0], top_k, x_flat.shape[-1]).sum(dim=1).to(x_flat.dtype)

    def _dry_run_exchange_counts(self, counts_input: Any, ep_size: int) -> Any:
        """Replay the non-differentiable count all-to-all at a fixed shape."""
        if ep_size == 1:
            return counts_input.clone()
        try:
            ep_group = self._ep_mesh().get_group()
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            raise ValueError("Configured MoE dry-run requires an accessible EP process group") from error
        counts_output, handle = all_to_all_single(
            counts_input,
            output_shape=[counts_input.shape[0]],
            group=ep_group,
            async_op=True,
        )
        if handle is not None:
            handle.wait()
        return counts_output

    @staticmethod
    def _dry_run_rank_to_expert_indices(
            counts: Any,
            total_tokens: int,
            ep_size: int,
            local_expert_count: int,
    ) -> Any:
        """Replay rank-major to expert-major index construction at fixed shape."""
        counts_2d = counts.view(ep_size, local_expert_count)
        source_offsets = counts.cumsum(0) - counts
        expert_major_offsets = source_offsets.view(
            ep_size, local_expert_count,
        ).transpose(0, 1).contiguous().view(-1)
        expert_major_counts = counts_2d.transpose(0, 1).contiguous().view(-1)
        block_source_starts = torch.repeat_interleave(
            expert_major_offsets, expert_major_counts, output_size=total_tokens,
        )
        destination_offsets = expert_major_counts.cumsum(0) - expert_major_counts
        destination_starts = torch.repeat_interleave(
            destination_offsets, expert_major_counts, output_size=total_tokens,
        )
        intra_block_offsets = torch.arange(total_tokens, device=counts.device) - destination_starts
        return (block_source_starts + intra_block_offsets).long()

    @staticmethod
    def _dry_run_grouped_matmul(
            input_tensor: Any,
            weight: Any,
            expert_loads: tuple[int, ...],
    ) -> Any:
        """Replay grouped matmul events with one output and one weight gradient."""
        class _DryRunGroupedMatmul(torch.autograd.Function):
            """Grouped matmul analogue with preallocated forward/backward buffers."""

            @staticmethod
            def forward(ctx: Any, value: Any, grouped_weight: Any, loads: tuple[int, ...]) -> Any:
                """Compute packed expert outputs into one logical allocation."""
                ctx.save_for_backward(value, grouped_weight)
                ctx.expert_loads = loads
                output = torch.zeros(
                    value.shape[0], grouped_weight.shape[-1],
                    dtype=value.dtype, device=value.device,
                )
                start = 0
                for expert_index, load in enumerate(loads):
                    end = start + load
                    if load:
                        torch.mm(value[start:end], grouped_weight[expert_index], out=output[start:end])
                    start = end
                return output

            @staticmethod
            def backward(ctx: Any, grad_output: Any) -> tuple[Any, Any, None]:
                """Compute packed input and expert-weight gradients."""
                value, grouped_weight = ctx.saved_tensors
                grad_input = torch.zeros_like(value)
                grad_weight = torch.zeros_like(grouped_weight)
                start = 0
                for expert_index, load in enumerate(ctx.expert_loads):
                    end = start + load
                    if load:
                        torch.mm(
                            grad_output[start:end], grouped_weight[expert_index].transpose(0, 1),
                            out=grad_input[start:end],
                        )
                        torch.mm(
                            value[start:end].transpose(0, 1), grad_output[start:end],
                            out=grad_weight[expert_index],
                        )
                    start = end
                return grad_input, grad_weight, None

        if len(expert_loads) != int(weight.shape[0]):
            raise ValueError("MoE dry-run expert load count must match the local expert weight count")
        if sum(expert_loads) != int(input_tensor.shape[0]):
            raise ValueError("MoE dry-run local expert loads must sum to the dispatched token count")
        return _DryRunGroupedMatmul.apply(input_tensor, weight, expert_loads)

    def _run_grouped_experts(
            self,
            layout: str,
            weights: tuple[Any, ...],
            expert_input: Any,
            expert_loads: tuple[int, ...],
    ) -> Any:
        """Execute the supported expert layout without per-expert slicing."""
        if layout == "three_projection":
            w1, w2, w3 = weights
            gate = self._dry_run_grouped_matmul(expert_input, w1.transpose(-2, -1), expert_loads)
            up = self._dry_run_grouped_matmul(expert_input, w3.transpose(-2, -1), expert_loads)
            hidden = functional.silu(gate) * up
            return self._dry_run_grouped_matmul(hidden, w2.transpose(-2, -1), expert_loads)
        gate_up, down = weights
        gate_up_output = self._dry_run_grouped_matmul(
            expert_input, gate_up.transpose(-2, -1), expert_loads,
        )
        gate, up = gate_up_output.chunk(2, dim=-1)
        hidden = functional.silu(gate) * up
        return self._dry_run_grouped_matmul(hidden, down.transpose(-2, -1), expert_loads)

    @staticmethod
    def _run_eager_experts(
            experts: Any,
            layout: str,
            weights: tuple[Any, ...],
            expert_input: Any,
            expert_loads: tuple[int, ...],
    ) -> Any:
        """Replay the real per-expert eager path and its saved activations."""
        outputs = []
        start = 0
        for expert_index, load in enumerate(expert_loads):
            end = start + load
            states = expert_input[start:end]
            if layout == "three_projection":
                w1, w2, w3 = weights
                gate = functional.linear(states, w1[expert_index])  # pylint: disable=not-callable
                up = functional.linear(states, w3[expert_index])  # pylint: disable=not-callable
                hidden = functional.silu(gate) * up
                output = functional.linear(hidden, w2[expert_index])  # pylint: disable=not-callable
            else:
                gate_up, down = weights
                gate_up_states = functional.linear(states, gate_up[expert_index])  # pylint: disable=not-callable
                apply_gate = getattr(experts, "_ep_apply_gate", None)
                if apply_gate is None:
                    gate, up = gate_up_states.chunk(2, dim=-1)
                    hidden = functional.silu(gate) * up
                else:
                    hidden = apply_gate(gate_up_states)
                output = functional.linear(hidden, down[expert_index])  # pylint: disable=not-callable
            outputs.append(output)
            start = end
        return torch.cat(outputs, dim=0)

    def _differentiable_all_to_all(
            self,
            input_tensor: Any,
            input_splits: tuple[int, ...],
            output_splits: tuple[int, ...],
    ) -> Any:
        """Execute the real differentiable EP collective with configured splits."""
        try:
            ep_group = self._ep_mesh().get_group()
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            if len(input_splits) == 1 and input_splits == output_splits:
                return input_tensor.clone()
            raise ValueError(
                "Configured MoE dry-run requires an accessible EP process group"
            ) from error
        return differentiable_all_to_all_single(
            input_tensor, list(input_splits), list(output_splits), group=ep_group,
        )

    def _ep_group_identity(self) -> tuple[int, int]:
        """Return EP group size/rank, falling back to the configured topology."""
        try:
            ep_mesh = self._ep_mesh()
            return int(ep_mesh.size()), int(ep_mesh.get_local_rank())
        except (KeyError, TypeError, AttributeError, ValueError):
            return int(self._mesh.ep_size), int(self._mesh.ep_rank)

    def _ep_mesh(self) -> Any:
        """Return the expert-parallel child mesh from the HyperModels mesh context."""
        expert_mesh = getattr(self._mesh, "fsdp_moe_mesh", None)
        if expert_mesh is None:
            raise ValueError("Configured MoE dry-run requires an expert mesh")
        return expert_mesh["ep"]


def install_moe_replay(
        model: Any,
        mesh: Any,
        mode: str = "balanced",
        *,
        source_expert_loads: Optional[list] = None,
        hotspot_expert: int = 0,
) -> _MoERoutingRuntime:
    """Patch routed-expert modules of ``model`` for the rest of the process.

    Args:
        model: Parallelized model whose routed-expert modules are replayed.
        mesh: HyperModels mesh context providing the expert-parallel topology.
        mode: ``"balanced"``, ``"hotspot"`` or ``"explicit"``.
        source_expert_loads: EP traffic matrix required by ``"explicit"``.
        hotspot_expert: Expert index required by ``"hotspot"``.

    Returns:
        The installed runtime, kept alive for the process lifetime.
    """
    plans = _MoERoutingPlans(mode, source_expert_loads, hotspot_expert)
    return _MoERoutingRuntime(plans, model, mesh).install()


__all__ = [
    "_DryRunMoEDispatchContext",
    "_DryRunMoERoutingPlan",
    "_MoERoutingPlans",
    "_MoERoutingRuntime",
    "_is_supported_moe_module",
    "install_moe_replay",
]
