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
"""Chunked AllToAll for the balanced DeepSeek-V4.1 throughput benchmark."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from importlib import import_module
from typing import Any

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable


def _ascend_kernels():
    """Load the optional Ascend extensions only for this explicit benchmark."""
    return import_module("torch_npu"), import_module("hyper_multicore.torch.ops")


def _slot_mapping(slots, peers, local_experts, pieces, device):
    """Map each Top-K slot into contiguous [expert, part, peer, row] storage."""
    if pieces % local_experts or slots % (pieces * peers):
        raise ValueError("Chunk MoE requires whole expert chunks and equal rows per peer")
    index = torch.arange(slots, device=device, dtype=torch.int32)
    row = index // peers
    parts = pieces // local_experts
    lane = (row % local_experts) * parts + (row // local_experts) % parts
    return lane * (slots // pieces) + (index % peers) * (slots // (pieces * peers)) + row // pieces


class _Workspace:
    """Two reusable BF16 buffers, never saved in the autograd graph."""

    def __init__(self):
        self.stream = None
        self.buffers = None

    def get(self, tokens: torch.Tensor, runtime: ChunkMoE) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reuse only on the original ordered compute stream."""
        stream = torch.npu.current_stream(tokens.device)
        if self.buffers is None:
            slots = tokens.size(0) * runtime.top_k
            shape = (slots, tokens.size(1))
            mapping = _slot_mapping(slots, runtime.peers, runtime.local_experts, runtime.pieces, tokens.device)
            self.buffers = (mapping, tokens.new_empty(shape), tokens.new_empty(shape))
            self.stream = stream
        elif self.stream != stream or self.buffers[0].device != tokens.device:
            raise RuntimeError("Chunk MoE workspace must stay on its original device and compute stream")
        return self.buffers


class ChunkMoE:
    """Execute a balanced, equal-size EP benchmark with explicit communication adjoints."""

    def __init__(self, group: Any, top_k: int, experts: int, hidden: int, intermediate: int, pieces: int) -> None:
        """Bind a complete B77 EP group without allocating a second native executor."""
        if group is None or dist.get_world_size(group) != 128 or experts not in (128, 256, 512):
            raise ValueError("Chunk MoE requires an explicit EP128 group with 128, 256 or 512 experts")
        if (hidden, intermediate, top_k) != (8192, 3072, 13):
            raise ValueError("Chunk MoE requires hidden size 8192, intermediate size 3072 and Top-K 13")
        self.peers = 128
        self.local_experts = experts // self.peers
        if (isinstance(pieces, bool) or not isinstance(pieces, int)
                or pieces not in (1, 2, 4, 8) or pieces % self.local_experts):
            raise ValueError("Chunk MoE pieces must be 1, 2, 4 or 8 and divisible by the local expert count")
        self.group = group
        self.pieces = pieces
        self.top_k = top_k
        self.workspace = None
        self.npu, self.ops = _ascend_kernels()

    @staticmethod
    def share_workspace(executors: list[ChunkMoE]) -> None:
        """Share staging buffers across serial layers with the same transport layout."""
        workspaces = {}
        for executor in executors:
            key = (id(executor.group), executor.local_experts, executor.pieces)
            executor.workspace = workspaces.setdefault(key, _Workspace())

    def close(self) -> None:
        """Drop this layer's reference after the last backward."""
        self.workspace = None

    def buffers(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Use temporary buffers when a standalone layer has no runtime group."""
        return (self.workspace or _Workspace()).get(tokens, self)

    def __call__(self, hidden: torch.Tensor, scores: torch.Tensor,
                 gate_up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
        """Run local expert projections on the FSDP-unsharded expert views."""
        if hidden.device.type != "npu" or any(t.device != hidden.device for t in (scores, gate_up, down)):
            raise ValueError("Chunk MoE requires all inputs and expert weights on the same NPU")
        if hidden.shape[-1] != 8192 or hidden.numel() != 8192 * 8192:
            raise ValueError("Chunk MoE requires 8192 local tokens of width 8192")
        if scores.shape[-1] != self.top_k or scores.numel() != 8192 * self.top_k or not scores.is_floating_point():
            raise ValueError("Chunk MoE requires 13 floating-point scores per token")
        if gate_up.shape != (self.local_experts, 8192, 6144) or down.shape != (self.local_experts, 3072, 8192):
            raise ValueError("Chunk MoE requires complete EP-local expert matrices")
        if any(t.dtype != torch.bfloat16 for t in (hidden, gate_up, down)):
            raise ValueError("Chunk MoE requires BF16 activations and expert weights")
        output = _ChunkExperts.apply(hidden.reshape(-1, 8192), scores.reshape(-1, self.top_k), gate_up, down, self)
        return output.view_as(hidden)


@contextmanager
def _transfers(group):
    """Wait for every outstanding operation before reusing the shared workspace."""
    pending = {}

    def send(dst: torch.Tensor, src: torch.Tensor) -> Callable[[], None]:
        """Enqueue one contiguous peer exchange and return its readiness barrier."""
        work = dist.all_to_all_single(dst, src, group=group, async_op=True)
        pending[id(work)] = work

        def wait() -> None:
            """Join the work once before consuming its slice."""
            pending.pop(id(work)).wait()

        return wait

    try:
        yield send
    finally:
        for work in pending.values():
            work.wait()


def _dispatch(send, target, source, pieces):
    """Queue all slices before waiting for the first one."""
    return [send(dst, src) for dst, src in zip(target.chunk(pieces), source.chunk(pieces))]


def _scale_rows(values, weights):
    """Bound FP32 temporaries while retaining the BF16 rounding boundary before FC2."""
    result = torch.empty_like(values)
    for start in range(0, values.size(0), 8192):
        rows = slice(start, start + 8192)
        result[rows].copy_(values[rows].float() * weights[rows, None])
    return result


def _weight_grad(inputs, grads, count):
    """Use one full reduction per expert to avoid adding rounded partial weight gradients."""
    result = inputs.new_empty((count, inputs.size(1), grads.size(1)))
    for values, grad, target in zip(inputs.chunk(count), grads.chunk(count), result.unbind()):
        torch.mm(values.T, grad, out=target)
    return result


def _project_and_return(runtime, packed, packed_scores, output, gate_up, down):
    """Overlap dispatch, local MatMul and return traffic on disjoint slices."""
    pieces = runtime.pieces
    parts = pieces // runtime.local_experts
    inputs = torch.empty_like(packed)
    weights = torch.empty_like(packed_scores)
    gates = packed.new_empty((packed.size(0), gate_up.size(-1)))
    activations = packed.new_empty((packed.size(0), down.size(1)))
    chunks = [t.chunk(pieces) for t in (inputs, gates, activations, weights, output, packed)]
    with _transfers(runtime.group) as send:
        scores_ready = _dispatch(send, weights, packed_scores, pieces)
        inputs_ready = _dispatch(send, inputs, packed, pieces)
        for i, (values, gate, act, score, result, restored) in enumerate(zip(*chunks)):
            scores_ready[i]()
            inputs_ready[i]()
            expert = i // parts
            torch.mm(values, gate_up[expert], out=gate)
            act.copy_(runtime.npu.npu_swiglu(gate, dim=-1))
            torch.mm(_scale_rows(act, score), down[expert], out=result)
            # Only this slice of the dispatch source is free for the reverse exchange.
            send(restored, result)
    return inputs, gates, activations, weights


def _down_backward(runtime, packed, received, act, weights, down):
    """Rebuild FC2 inputs during dY dispatch and use each slice as soon as it arrives."""
    pieces = runtime.pieces
    parts = pieces // runtime.local_experts
    with _transfers(runtime.group) as send:
        ready = _dispatch(send, received, packed, pieces)
        weighted = _scale_rows(act, weights)
        grad_act = torch.empty_like(act)
        for i, (src, dst) in enumerate(zip(received.chunk(pieces), grad_act.chunk(pieces))):
            ready[i]()
            torch.mm(src, down[i // parts].T, out=dst)
    return grad_act, _weight_grad(weighted, received, runtime.local_experts)


def _score_grad(act, grad_act):
    """Bound temporary FP32 products when reducing over the intermediate dimension."""
    grad_scores = act.new_empty(act.size(0), dtype=torch.float32)
    for start in range(0, act.size(0), 8192):
        rows = slice(start, start + 8192)
        torch.sum(grad_act[rows].float() * act[rows].float(), dim=-1, out=grad_scores[rows])
    return grad_scores


class _ChunkExperts(torch.autograd.Function):
    """Manually reverse every equal-size exchange, including the learned probability path."""

    @staticmethod
    def forward(ctx: Any, tokens: torch.Tensor, scores: torch.Tensor, gate_up: torch.Tensor,
                down: torch.Tensor, runtime: ChunkMoE) -> torch.Tensor:
        """Save expert-local values only, never the two shared communication buffers."""
        ctx.runtime = runtime
        ctx.score_dtype = scores.dtype
        mapping, packed, output = runtime.buffers(tokens)
        probs = scores.float().contiguous()
        packed_scores = probs.new_empty(mapping.shape)
        runtime.ops.moe_token_permute_from_mapping_out(tokens.contiguous(), mapping, probs, packed, packed_scores)
        saved = _project_and_return(runtime, packed, packed_scores, output, gate_up, down)
        ctx.save_for_backward(*saved, gate_up, down, probs)
        return runtime.ops.moe_token_permute_grad(packed, mapping, tokens.size(0), runtime.top_k)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        """Overlap returning dX with the full GateUp weight reduction."""
        runtime = ctx.runtime
        inputs, gates, act, weights, gate_up, down, probs = ctx.saved_tensors
        ctx.maybe_clear_saved_tensors()
        mapping, packed, received = runtime.buffers(grad)
        runtime.ops.moe_token_permute_from_mapping_out(
            grad.contiguous(), mapping, probs, packed, probs.new_empty(mapping.shape)
        )
        grad_act, grad_down = _down_backward(runtime, packed, received, act, weights, down)
        local_scores = _score_grad(act, grad_act)
        del act
        grad_swiglu = _scale_rows(grad_act, weights)
        del grad_act, weights
        grad_gate = runtime.npu.npu_swiglu_backward(grad_swiglu, gates, -1)
        del gates, grad_swiglu
        restored = torch.empty_like(local_scores)
        with _transfers(runtime.group) as send:
            _dispatch(send, restored, local_scores, runtime.pieces)
        grad_scores = restored.index_select(0, mapping).view_as(probs).to(ctx.score_dtype)
        count = runtime.local_experts
        for value, weight, dst in zip(grad_gate.chunk(count), gate_up.unbind(), received.chunk(count)):
            torch.mm(value, weight.T, out=dst)
        with _transfers(runtime.group) as send:
            _dispatch(send, packed, received, runtime.pieces)
            grad_gate_up = _weight_grad(inputs, grad_gate, count)
        grad_tokens = runtime.ops.moe_token_permute_grad(packed, mapping, grad.size(0), runtime.top_k)
        return grad_tokens, grad_scores, grad_gate_up, grad_down, None
