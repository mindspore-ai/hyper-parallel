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
"""Observe reduce-scatter lifetime without retaining tensors or storages."""
import weakref
from typing import NamedTuple, Optional
from unittest.mock import patch

from torch import Tensor, UntypedStorage, dtype, nn
from torch.multiprocessing.reductions import StorageWeakRef

from hyper_parallel.core.fully_shard import param_group
from hyper_parallel.core.fully_shard.hsdp_utils import FSDPSchedulerState


class _PendingGradient(NamedTuple):
    """Weak references and byte counts for one in-flight gradient."""

    hsdp_param: weakref.ReferenceType
    grad_name: str
    accumulated_grad: Optional[weakref.ReferenceType]
    output: weakref.ReferenceType
    output_storage: StorageWeakRef
    output_nbytes: int
    output_dtype: dtype

    def retains_output(self, comm_fusion: bool) -> bool:
        """Check whether the gradient or its parked view retains the RS output.

        Args:
            comm_fusion: Whether one bucket may contain multiple parameter views.

        Returns:
            Whether the output storage is still needed.
        """
        param = self.hsdp_param()
        assert param is not None
        assert param.reduce_scatter_comm_ctx.reduce_scatter_handle is None
        assert param._grad is None  # pylint: disable=protected-access
        grad = getattr(param.sharded_param, self.grad_name, None)
        parked = param.reduce_scatter_comm_ctx.reduce_scatter_output
        if self.accumulated_grad is not None:
            assert grad is not None and grad is self.accumulated_grad()
            assert parked is None
            return False
        if grad is None:
            assert parked is not None and StorageWeakRef(parked.untyped_storage()) == self.output_storage
            assert comm_fusion or parked is self.output()
            return True
        assert parked is None
        local = grad.to_local()
        shares_output = StorageWeakRef(local.untyped_storage()) == self.output_storage
        if local.dtype == self.output_dtype and not param.offload_to_cpu:
            assert shares_output
        return shares_output


def observe_fused_sources(layers):
    """Observe the source gradient storages before packing clears the bucket's references."""
    owners = {param: layer for layer in layers if layer.comm_fusion
              for param in layer.module.hsdp_scheduler.hsdp_state.hsdp_params}
    copy_in = param_group.reduce_scatter_copy_in

    def capture(params, gradients, packed, world_size):
        for param, grad in zip(params, gradients):
            if param in owners:
                owners[param].record_source(grad)
        copy_in(params, gradients, packed, world_size)

    # A Mock would retain all the tensors through its call history.
    return patch.object(param_group, "reduce_scatter_copy_in", new=capture)


class MemTrackerWrapper(nn.Module):
    """Check the previous layer's communication after this layer's backward hook."""

    def __init__(self, module: nn.Module, enabled: bool = True, *, comm_fusion: bool = False) -> None:
        super().__init__()
        self.module = module
        self.enabled = enabled
        self.comm_fusion = comm_fusion
        self._next_layer = None
        self._pending = []
        self._source_storages = {}
        self._packed_storages = {}
        self.release_history = []
        self.checked_count = 0
        self.output_hook_count = 0

    def set_next_layer(self, next_layer: "MemTrackerWrapper") -> None:
        """Observe the layer whose backward precedes this layer's backward.

        Args:
            next_layer: Next layer in forward order.
        """
        self._next_layer = weakref.ref(next_layer)

    def forward(self, inputs: Tensor) -> Tensor:
        """Register observation hooks around the wrapped layer.

        Args:
            inputs: Input to the wrapped layer.

        Returns:
            The wrapped layer's output.
        """
        if self.enabled and inputs.requires_grad:
            inputs.register_hook(self._after_input_backward)
        outputs = self.module(inputs)
        if self.enabled and outputs.requires_grad:
            outputs.register_hook(self._after_output_backward)
        return outputs

    def _after_output_backward(self, grad: Tensor) -> Tensor:
        assert self.module.hsdp_scheduler.scheduler_state == FSDPSchedulerState.PRE_BACKWARD
        self.output_hook_count += 1
        return grad

    def _after_input_backward(self, grad: Tensor) -> Tensor:
        assert self.module.hsdp_scheduler.scheduler_state == FSDPSchedulerState.BACKWARD
        if self._next_layer is not None:
            next_layer = self._next_layer()
            assert next_layer is not None
            next_layer.check_pending()
        self._capture_pending()
        return grad

    def _capture_pending(self) -> None:
        """Record weak references and actual storage sizes before the next wait."""
        assert not self._pending
        state = self.module.hsdp_scheduler.hsdp_state
        if self.comm_fusion:
            # Standalone groups keep their own buckets. Scheduled backward owns
            # them per submission so a reused layer cannot overwrite an earlier wait.
            buckets = state.param_group.reduce_scatter_buckets
            if not buckets:
                queue = state.scheduler_ctx.pre_all_reduce_groups
                assert queue, f"Expected a pending fused reduction, got {len(queue)} submissions"
                reductions = queue[-1]
                assert len(reductions) == 1, f"Expected one layer reduction, got {len(reductions)}"
                reduction = reductions[0]
                assert isinstance(reduction, param_group.FusedGradientReduction), (
                    f"Expected FusedGradientReduction, got {type(reduction)}"
                )
                assert reduction.group is state.param_group, (
                    f"Expected group {id(state.param_group)}, got {id(reduction.group)}"
                )
                buckets = reduction.shard_buckets
            assert buckets, f"Expected non-empty reduce-scatter buckets for group {id(state.param_group)}"
            for bucket in buckets:
                if bucket.uses_collective:
                    storage = bucket.reduce_scatter_input.untyped_storage()
                    self._packed_storages[StorageWeakRef(storage)] = storage.nbytes()
                for param in bucket.hsdp_params:
                    self._record(param, bucket.reduce_scatter_output)
        else:
            for param in state.hsdp_params:
                output = param.reduce_scatter_comm_ctx.reduce_scatter_output
                if output is not None:
                    source_grad = param._grad  # pylint: disable=protected-access
                    if source_grad is not None:
                        self.record_source(source_grad)
                    self._record(param, output)

    def record_source(self, gradient: Tensor) -> None:
        """Record the allocation once even when several gradients are views of it."""
        storage = gradient.untyped_storage()
        self._source_storages[StorageWeakRef(storage)] = storage.nbytes()

    def _record(self, hsdp_param, output: Tensor) -> None:
        param = hsdp_param.sharded_param
        grad_name = "main_grad" if hsdp_param.apply_grad_on_fp32_main_grad else "grad"
        grad = getattr(param, grad_name, None)
        output_storage = output.untyped_storage()
        self._pending.append(_PendingGradient(
            hsdp_param=weakref.ref(hsdp_param),
            grad_name=grad_name,
            accumulated_grad=weakref.ref(grad) if grad is not None else None,
            output=weakref.ref(output),
            output_storage=StorageWeakRef(output_storage),
            output_nbytes=output_storage.nbytes(),
            output_dtype=output.dtype,
        ))

    @staticmethod
    def _remaining_storage_bytes(reference: StorageWeakRef) -> int:
        if reference.expired():
            return 0
        # An input storage may survive through an autograd view after resize_(0).
        # Recreate only its Python wrapper to inspect size; no device buffer is allocated.
        storage = UntypedStorage._new_with_weak_ptr(reference.cdata)  # pylint: disable=protected-access
        return storage.nbytes() if storage is not None else 0

    def check_pending(self) -> None:
        """Record storage bytes released or adopted by each backward wait."""
        if not self._pending:
            return
        input_released = sum(size - self._remaining_storage_bytes(ref) for ref, size in self._source_storages.items())
        packed_remaining = sum(self._remaining_storage_bytes(ref) for ref in self._packed_storages)
        assert packed_remaining == 0, f"RS packed input still retains {packed_remaining} bytes"
        output_sizes = {}
        retained = set()
        for pending in self._pending:
            storage = pending.output_storage
            assert self.comm_fusion or storage not in output_sizes
            output_sizes[storage] = pending.output_nbytes
            if pending.retains_output(self.comm_fusion):
                retained.add(storage)
            if pending.accumulated_grad is not None:
                self.checked_count += 1
        # A sibling's first gradient may still own the same bucket as an accumulated gradient.
        released = output_sizes.keys() - retained
        assert all(storage.expired() for storage in released)
        output_retained = sum(output_sizes[storage] for storage in retained)
        output_released = sum(output_sizes[storage] for storage in released)
        self.release_history.append((input_released, output_released, output_retained))
        self._pending.clear()
        self._source_storages.clear()
        self._packed_storages.clear()
