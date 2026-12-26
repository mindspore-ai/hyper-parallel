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
"""Opt-in, single-microbatch B77 example for expert master-weight staging."""
# pylint: disable=protected-access
import re
from contextlib import contextmanager

import torch

from hyper_parallel.core.fully_shard.hsdp_param import ShardedState


_EXPERT = re.compile(r"(?:^|\.)(layers\.(\d+)|mtp_decoder)\.mlp\.experts\.(gate_up_proj|down_proj)$")


def _select_experts(model, tail_layers):
    """Select whole expert modules in numeric layer order, counting MTP last."""
    if tail_layers is None:
        return [(name, param) for name, param in model.named_parameters() if _EXPERT.search(name)]
    if isinstance(tail_layers, bool) or not isinstance(tail_layers, int) or tail_layers < 1:
        raise ValueError("tail_layers must be a positive integer or None")
    modules = {}
    for name, param in model.named_parameters():
        match = _EXPERT.search(name)
        if match is None:
            continue
        _, index, projection = match.groups()
        key = int(index) if index is not None else float("inf")
        pair = modules.setdefault(key, {})
        if projection in pair:
            raise ValueError(f"Ambiguous expert projection for {name}")
        pair[projection] = (name, param)
    if tail_layers > len(modules):
        raise ValueError("tail_layers exceeds the available expert modules")
    selected = []
    for key in sorted(modules)[-tail_layers:]:
        if len(modules[key]) != 2:
            raise ValueError("Each selected expert module must contain both GateUp and Down")
        selected.extend(modules[key].values())
    return selected


def _validate(owner, tensor):
    """Reject aliases into flat storage, CPU offload and unsupported mixed precision."""
    owner._assert_in_states(ShardedState.SHARDED)
    if (owner.shard_world_size <= 1 or owner.offload_to_cpu or owner.param_dtype != torch.bfloat16
            or owner._bf16_gather_shadow is not None or owner._sharded_param_data is not tensor
            or tensor.dtype != torch.float32 or not tensor.is_contiguous() or tensor.storage_offset()
            or tensor.numel() == 0 or tensor.nbytes != tensor.untyped_storage().nbytes()
            or tensor.data_ptr() != owner.sharded_param._local_tensor.data_ptr()):
        raise ValueError("Expected a dedicated, sharded FP32 expert owner with BF16 gather inputs")


class ExpertMasterOffload:
    """Use only around forward/backward, after FSDP construction and before optimizer updates.

    All selected weights must be exclusively owned. Checkpointing, recovery, weight
    inspection and optimizer updates must stay outside the staging context.
    """

    def __init__(self, model, stages, *, micro_batches: int, pp_size: int, tail_layers: int | None = None,
                 release_after_backward_gather: bool = False):
        if micro_batches != 1 or pp_size != 1:
            raise ValueError("Expert master staging requires MBN1 and PP1")
        if not isinstance(release_after_backward_gather, bool):
            raise TypeError("release_after_backward_gather must be a bool")
        self._release_after_backward_gather = release_after_backward_gather
        owners = {id(p.sharded_param): p for stage in stages for p in stage.hsdp_params}
        selected = []
        pointers = set()
        for name, param in _select_experts(model, tail_layers):
            owner = owners.get(id(param))
            if owner is None:
                raise ValueError(f"Missing HSDP owner for {name}")
            tensor = owner._sharded_param_data
            _validate(owner, tensor)
            if tensor.device.type != "npu" or tensor.data_ptr() in pointers:
                raise ValueError(f"Expected unique NPU storage for {name}")
            pointers.add(tensor.data_ptr())
            selected.append((owner, tensor))
        if not selected:
            raise ValueError("No B77 expert shards found")
        self._buffers = [(owner, tensor, torch.empty_like(tensor, device="cpu", pin_memory=True))
                         for owner, tensor in selected]
        self._verified = False

    @torch.no_grad()
    def _park(self, active):
        for owner, tensor, _ in self._buffers:
            _validate(owner, tensor)
        torch.npu.synchronize()
        for start in range(0, len(self._buffers), 4):
            batch = self._buffers[start:start + 4]
            shadows = [tensor.to(torch.bfloat16) for _, tensor, _ in batch]
            for _, tensor, host in batch:
                host.copy_(tensor, non_blocking=True)
            torch.npu.current_stream().synchronize()
            for (owner, tensor, host), shadow in zip(batch, shadows):
                active.append((owner, tensor, host))
                owner._bf16_gather_shadow = shadow
                owner._shadow_gathers_left = 2 if self._release_after_backward_gather else None
                tensor.untyped_storage().resize_(0)

    @torch.no_grad()
    def _restore(self, active):
        torch.npu.synchronize()
        for owner, _, _ in active:
            owner._bf16_gather_shadow = None
            owner._shadow_gathers_left = None
        for _, tensor, host in active:
            tensor.untyped_storage().resize_(host.nbytes)
            tensor.copy_(host, non_blocking=True)
        torch.npu.synchronize()
        if not self._verified and len(active) == len(self._buffers):
            for _, tensor, host in active:
                if not torch.equal(tensor.cpu().view(torch.uint8), host.view(torch.uint8)):
                    raise RuntimeError("Expert master round trip changed FP32 storage")
            self._verified = True

    @contextmanager
    def forward_backward(self):
        """Restore parked storage on normal exit and on partial staging or training failures."""
        active = []
        try:
            self._park(active)
            yield
        finally:
            if active:
                self._restore(active)
