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
"""Unit tests for fully_shard state helpers (no NPU required).

Covers _to_dtype_if_needed from hyper_parallel.core.fully_shard.hsdp_state:
dtype no-op vs cast, and invalid input handling. All tests run on CPU.
"""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

# Force torch platform before any hyper_parallel imports

# pylint: disable=C0413
import torch

from hyper_parallel.core.fully_shard.hsdp_scheduler import HSDPSchedulerContext, HSDPSchedulerV2
from hyper_parallel.core.fully_shard.hsdp_utils import GroupInfo
from hyper_parallel.core.fully_shard.utils import CPUOffloadPolicy, DDPMeshInfo, HSDPMeshInfo, MixedPrecisionPolicy
from hyper_parallel.core.fully_shard.api import HSDPModule, _extend_module_with_hsdp_interface
from hyper_parallel.core.fully_shard import hsdp_state as state_mod
from hyper_parallel.core.fully_shard.hsdp_param import HSDPParamV2
from hyper_parallel.core.fully_shard.param_group import AllReduceParamGroup
from hyper_parallel.core.fully_shard.reduction import ReduceScatterBatch
from hyper_parallel.core.fully_shard.hsdp_state import HSDPStateV2, _to_dtype_if_needed


class _FakeGroup:
    """Small process group double with only size() implemented."""

    def __init__(self, size=2):
        self._size = size

    def size(self):
        """Return fake process group size."""
        return self._size


class _FakeHSDPParam:
    """Small HSDP parameter double for state-machine branch coverage."""

    def __init__(
        self,
        *,
        requires_grad=True,
        is_sharded=True,
        shard_size=2,
        dp_size=2,
        grad=None,
        unsharded_grad=None,
        accumulated_grad=None,
        device=None,
    ):
        self.is_sharded = is_sharded
        self.shard_size = shard_size
        self.shard_world_size = shard_size
        self.dp_size = dp_size
        self.replicate_world_size = dp_size
        self.is_replicate_param = shard_size == 1
        mesh_info_type = DDPMeshInfo if self.is_replicate_param else HSDPMeshInfo
        self.mesh_info = object.__new__(mesh_info_type)
        self.mesh_info.replicate_process_group = _FakeGroup(dp_size)
        self._param_fqn = "module.weight"
        self.sharded_size = torch.Size((2,))
        self.padded_sharded_param_size = self.sharded_size
        self.sharded_param = SimpleNamespace(
            requires_grad=requires_grad,
            grad=grad,
            device=device or torch.device("cpu"),
            _local_tensor=torch.ones(2, device=device or torch.device("cpu")),
        )
        self._unsharded_param = SimpleNamespace(grad=unsharded_grad)
        self.unsharded_accumulated_grad = accumulated_grad
        self.unsharded_accumulated_grad_data = accumulated_grad
        self.unsharded_grad_data = unsharded_grad
        self.unsharded_group_info = GroupInfo("dp", _FakeGroup(dp_size), dp_size)
        self.orig_dtype = torch.float32
        self.reduce_dtype = torch.float32
        self.gradient_scaling_factor = None
        self.init_dtype_attrs = MagicMock()
        self.reset_sharded_param = MagicMock()
        self.accumulate_unsharded_grad_if_needed = MagicMock()
        self.to_accumulated_grad_if_needed = MagicMock()
        self.to_sharded = MagicMock()
        self.reduce_scatter_grad = MagicMock(side_effect=self._issue_reduce_scatter)
        self.all_reduce_grad = MagicMock()
        self.wait_reduce_scatter = MagicMock()
        self.all_reduce_output = MagicMock(return_value=torch.ones(2))
        self.clear_reduce_scatter_output = MagicMock(side_effect=self._clear_reduce_scatter_output)
        self.clear_all_reduce_output = MagicMock(side_effect=self._clear_all_reduce_output)
        self.offload_to_cpu = False
        self.apply_reduced_grad = MagicMock()
        self.all_reduce_source_replicate_grad_inplace = MagicMock()
        self.allgather_comm_ctx = SimpleNamespace(
            allgather_output=None,
            allgather_handle=None,
        )
        self.reduce_scatter_comm_ctx = SimpleNamespace(
            reduce_scatter_output=None,
            reduce_scatter_handle=None,
        )
        self.all_reduce_comm_ctx = SimpleNamespace(
            all_reduce_output=None,
            all_reduce_handle=None,
        )
        self.reduce_partial_output = None
        self.unsharded_param_buffers = (
            [torch.empty(0)]
            if unsharded_grad is not None or accumulated_grad is not None
            else []
        )
        self._grad = None

    def reduce_comm_dtype(self, grad=None) -> torch.dtype:
        """Return the effective reduction dtype for this parameter double."""
        if self.reduce_dtype is not None:
            return self.reduce_dtype
        if grad is not None:
            return grad.dtype
        if self.unsharded_accumulated_grad is not None:
            return self.unsharded_accumulated_grad_data.dtype
        return self.unsharded_grad_data.dtype

    def _issue_reduce_scatter(self, *, reduce_op, output_buffer=None) -> None:
        """Populate the same output slot consumed by the real wait path."""
        self.reduce_scatter_comm_ctx.reduce_scatter_output = (
            torch.ones(2) if output_buffer is None else output_buffer.fill_(1)
        )

    def _clear_reduce_scatter_output(self) -> None:
        """Clear the fake reduce-scatter output like the production parameter."""
        self.reduce_scatter_comm_ctx.reduce_scatter_output = None

    def _clear_all_reduce_output(self) -> None:
        """Clear the fake all-reduce output like the production parameter."""
        self.all_reduce_comm_ctx.all_reduce_output = None

    @property
    def unsharded_param(self):
        return self._unsharded_param


def _new_state(hsdp_params=None, replicate_params=None, *, comm_fusion=False, offload_policy=None):
    """Create an uninitialized HSDPStateV2 with direct state fields set."""
    state = object.__new__(HSDPStateV2)
    state.modules = ()
    state.hsdp_params = list(hsdp_params or [])
    state.replicate_params = list(replicate_params or [])
    state.comm_fusion_policy = SimpleNamespace(
        enable_comm_fusion=comm_fusion,
        comm_fusion_zero_copy=False,
    )
    state.platform = SimpleNamespace()
    state.scheduler_ctx = HSDPSchedulerContext()
    state.device = torch.device("cpu")
    state.mp_policy = None
    state.offload_policy = offload_policy
    state.reduce_grads = True
    state.reshard_after_backward = True
    state.requires_all_reduce = True
    state._user_reduce_op_type = None
    state.reduce_op_type = torch.distributed.ReduceOp.AVG
    state.comm_fusion = comm_fusion
    state.param_group = None
    state._reset_sharded_params = False
    state.is_shard = False
    return state


def _new_root_scheduler(state):
    """Create a root scheduler double that finalizes one state."""
    scheduler = object.__new__(HSDPSchedulerV2)
    scheduler.hsdp_state = state
    scheduler.scheduler_ctx = state.scheduler_ctx
    scheduler._backup_forward_fetch = None
    scheduler.scheduler_ctx.all_hsdp_schedulers = [scheduler]
    return scheduler


class TestToDtypeIfNeeded(unittest.TestCase):
    """Unit tests for _to_dtype_if_needed (tensor dtype cast or no-op)."""

    def setUp(self):
        """Set up test fixtures before each test method."""
        self.device = torch.device("cpu")

    def test_to_dtype_if_needed_parameterized(self):
        """Parameterized test: same dtype/no-op and None dtype (no cast).

        description: Call _to_dtype_if_needed with same dtype or None.
        expectation: Returns the same tensor object; dtype unchanged for None target.
        feature: fully_shard state _to_dtype_if_needed.
        """
        test_cases = [
            (torch.float32, torch.float32, "same dtype no-op"),
            (torch.float32, None, "None dtype no-op"),
        ]
        for tensor_dtype, target_dtype, desc in test_cases:
            with self.subTest(tensor_dtype=tensor_dtype, target_dtype=target_dtype, desc=desc):
                t = torch.randn(2, 2, dtype=tensor_dtype, device=self.device)
                result = _to_dtype_if_needed(t, target_dtype)
                self.assertIs(result, t)
                if target_dtype is not None:
                    self.assertEqual(result.dtype, target_dtype)
                else:
                    self.assertEqual(result.dtype, tensor_dtype)

    def test_to_dtype_converts_local_tensor(self):
        """Cast path: _to_dtype_if_needed converts local tensor when target dtype differs.

        description: Call _to_dtype_if_needed with float16/bfloat16 targets.
        expectation: New tensor with requested dtype (not same object as input).
        feature: fully_shard state _to_dtype_if_needed.
        """
        test_cases = [
            (torch.float32, torch.float16, "cast to float16"),
            (torch.float32, torch.bfloat16, "cast to bfloat16"),
        ]
        for tensor_dtype, target_dtype, desc in test_cases:
            with self.subTest(tensor_dtype=tensor_dtype, target_dtype=target_dtype, desc=desc):
                t = torch.randn(2, 2, dtype=tensor_dtype, device=self.device)
                result = _to_dtype_if_needed(t, target_dtype)
                self.assertIsNot(result, t)
                self.assertEqual(result.dtype, target_dtype)

    def test_invalid_tensor_raises(self):
        """_to_dtype_if_needed raises when first arg is not a tensor.

        description: Call _to_dtype_if_needed(None, torch.float32).
        expectation: AttributeError (None has no .dtype).
        feature: fully_shard state _to_dtype_if_needed input validation.
        """
        # Act & Assert (None has no .dtype attribute)
        with self.assertRaises(AttributeError):
            _to_dtype_if_needed(None, torch.float32)

class TestUnifiedParamTransitionState(unittest.TestCase):
    """Minimal state-machine coverage for unified managed parameters."""

    def test_prefetch_unshards_all_managed_params(self):
        """Prefetch should launch unshard for every parameter in hsdp_params."""
        state = object.__new__(HSDPStateV2)
        state.is_shard = True
        state.comm_fusion_policy = SimpleNamespace(enable_comm_fusion=False)
        state.param_group = None
        state.hsdp_params = [MagicMock(), MagicMock()]

        state.prefetch()

        for hsdp_param in state.hsdp_params:
            hsdp_param.unshard.assert_called_once_with(True)

    def test_reshard_and_unshard_use_one_state_for_all_managed_params(self):
        """All managed parameters should transition through the same state."""
        state = object.__new__(HSDPStateV2)
        state.is_shard = False
        state.comm_fusion_policy = SimpleNamespace(enable_comm_fusion=False)
        state.param_group = None
        state.hsdp_params = [MagicMock(), MagicMock()]

        state.shard()
        state.unshard()

        for hsdp_param in state.hsdp_params:
            hsdp_param.to_sharded.assert_called_once_with()
            hsdp_param.unshard.assert_called_once_with(False)
            hsdp_param.wait_for_unshard.assert_called_once_with()
        self.assertFalse(state.is_shard)

    def test_comm_fusion_without_param_group_falls_back_to_per_param_path(self):
        """States without a fused group should not dereference param_group under comm_fusion."""
        state = object.__new__(HSDPStateV2)
        state.is_shard = True
        state.comm_fusion_policy = SimpleNamespace(enable_comm_fusion=True)
        state.param_group = None
        hsdp_param = MagicMock()
        state.hsdp_params = [hsdp_param]

        state.unshard()

        hsdp_param.unshard.assert_called_once_with(False)
        hsdp_param.wait_for_unshard.assert_called_once_with()

    def test_comm_fusion_transitions_all_params_through_param_group(self):
        """The parameter group owns sharded and replicate-only parameter transitions."""
        state = object.__new__(HSDPStateV2)
        state.is_shard = True
        state.comm_fusion_policy = SimpleNamespace(enable_comm_fusion=True)
        state.param_group = MagicMock()
        fused_param = MagicMock()
        replicate_param = MagicMock()
        state.hsdp_params = [fused_param, replicate_param]

        state.unshard()

        state.param_group.unshard.assert_called_once_with(False)
        state.param_group.wait_for_unshard.assert_called_once_with()
        fused_param.unshard.assert_not_called()
        fused_param.wait_for_unshard.assert_not_called()
        replicate_param.unshard.assert_not_called()
        replicate_param.wait_for_unshard.assert_not_called()
        self.assertFalse(state.is_shard)

    def test_comm_fusion_scaling_is_owned_by_param_group(self):
        """The parameter group applies scaling for every parameter it owns."""
        state = object.__new__(HSDPStateV2)
        state.param_group = SimpleNamespace(gradient_scaling_factor=None)
        replicate_param = SimpleNamespace(gradient_scaling_factor=None)
        state.hsdp_params = [replicate_param]

        state.set_gradient_scaling_factor(2.0)

        self.assertEqual(state.param_group.gradient_scaling_factor, 2.0)
        self.assertIsNone(replicate_param.gradient_scaling_factor)


class TestHSDPStateV2(unittest.TestCase):
    """Unit tests for HSDPStateV2 branch helpers."""

    def test_init_param_group_skips_when_disabled_and_constructs_when_enabled(self):
        """Param-group init should include sharded and replicate-only parameters."""
        disabled = _new_state([_FakeHSDPParam()], comm_fusion=False)
        HSDPStateV2._init_param_group(disabled)
        self.assertIsNone(disabled.param_group)

        sharded = _FakeHSDPParam()
        replicated = _FakeHSDPParam(shard_size=1)
        supported = _new_state([sharded, replicated], comm_fusion=True)
        with patch.object(state_mod, "HSDPParamGroup", return_value="group") as param_group:
            HSDPStateV2._init_param_group(supported)

        param_group.assert_called_once()
        self.assertEqual(param_group.call_args.args[0], [sharded, replicated])
        self.assertEqual(supported.param_group, "group")

    def test_set_requires_all_reduce_propagates_to_param_group(self):
        """The state switch should update both state and active parameter group."""
        state = _new_state(comm_fusion=True)
        state.param_group = SimpleNamespace(requires_all_reduce=True)

        state.set_requires_all_reduce(False)

        self.assertFalse(state.requires_all_reduce)
        self.assertFalse(state.param_group.requires_all_reduce)

    def test_init_mp_dtypes_initializes_each_param_independently(self) -> None:
        """Feature: Shared precision policy initialization.
        Description: Initialize two parameters independently from their state's policy.
        Expectation: Each parameter receives the state policy without state-wide dtype constraints.
        """
        first = _FakeHSDPParam()
        second = _FakeHSDPParam()
        state = _new_state([first, second])
        state.mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

        HSDPStateV2._init_mp_dtypes(state)

        first.init_dtype_attrs.assert_called_once_with(state.mp_policy)
        second.init_dtype_attrs.assert_called_once_with(state.mp_policy)
        self.assertFalse(hasattr(state, "_orig_dtype"))
        self.assertFalse(hasattr(state, "_reduce_dtype"))

        second.orig_dtype = torch.float16
        second.reduce_dtype = torch.float16
        HSDPStateV2._init_mp_dtypes(state)

    def test_validation_helpers_cover_meta_and_cpu_offload(self):
        """Validation helpers should reject meta params and invalid CPU offload params."""
        meta_param = _FakeHSDPParam(device=torch.device("meta"))
        state = _new_state([meta_param])
        with self.assertRaisesRegex(RuntimeError, "meta device"):
            HSDPStateV2._validate_no_meta_params(state)

        cpu_offload_state = _new_state([_FakeHSDPParam()], offload_policy=CPUOffloadPolicy())
        HSDPStateV2._validate_cpu_offload_params(cpu_offload_state)

        non_cpu_param = _FakeHSDPParam()
        non_cpu_param.sharded_param.device = torch.device("meta")
        non_cpu_state = _new_state([non_cpu_param], offload_policy=CPUOffloadPolicy())
        with self.assertRaisesRegex(RuntimeError, "CPU offloading"):
            HSDPStateV2._validate_cpu_offload_params(non_cpu_state)

    def test_lazy_init_resets_sharded_params_once_and_initializes_dtypes(self):
        """Lazy init should reset sharded params once and initialize dtype state."""
        param = _FakeHSDPParam()
        state = _new_state([param])
        state.is_shard = True

        HSDPStateV2.lazy_init(state)
        HSDPStateV2.lazy_init(state)

        param.reset_sharded_param.assert_called_once()
        self.assertTrue(state._reset_sharded_params)

    def test_no_sync_reduce_scatter_accumulates_fp32_partial_without_applying(self):
        """No-sync micro-steps should accumulate RS outputs without touching parameter grads."""
        sharded_grad = torch.tensor([100.0, 100.0], dtype=torch.bfloat16)
        param = _FakeHSDPParam(dp_size=2, grad=sharded_grad.clone())
        outputs = [
            torch.tensor([1.0, 2.0], dtype=torch.float32),
            torch.tensor([3.0, 4.0], dtype=torch.float32),
        ]
        state = _new_state([param])
        state.requires_all_reduce = False

        for output in outputs:
            param.reduce_scatter_comm_ctx.reduce_scatter_output = output
            state.scheduler_ctx.reduce_ctx.enqueue(ReduceScatterBatch(0, [param]))
            state.scheduler_ctx.reduce_ctx.wait_shard_batches()

        torch.testing.assert_close(
            param.reduce_partial_output,
            torch.tensor([4.0, 6.0], dtype=torch.float32),
        )
        self.assertEqual(param.reduce_partial_output.dtype, torch.float32)
        torch.testing.assert_close(param.sharded_param.grad, sharded_grad)
        param.apply_reduced_grad.assert_not_called()

    def test_final_size_one_mesh_merges_partial_and_applies_after_wait(self):
        """Both (1,) and (1, 1) meshes should finalize through the same local path."""
        for mesh_shape in ((1,), (1, 1)):
            with self.subTest(mesh_shape=mesh_shape):
                current_output = torch.tensor([3.0, 4.0], dtype=torch.float32)
                param = _FakeHSDPParam(dp_size=1)
                partial_output = torch.tensor([1.0, 2.0], dtype=torch.float32)
                param.reduce_partial_output = partial_output
                param.reduce_scatter_comm_ctx.reduce_scatter_output = current_output
                state = _new_state([param])

                state.scheduler_ctx.reduce_ctx.enqueue(ReduceScatterBatch(0, [param]))
                state.scheduler_ctx.reduce_ctx.wait_shard_batches()

                self.assertIsNone(param.reduce_partial_output)
                torch.testing.assert_close(partial_output, torch.tensor([4.0, 6.0]))
                torch.testing.assert_close(current_output, torch.tensor([3.0, 4.0]))
                scheduler = _new_root_scheduler(state)
                scheduler._finalize_gradients()

                param.all_reduce_source_replicate_grad_inplace.assert_called_once_with(
                    current_output,
                    torch.distributed.ReduceOp.SUM,
                )
                param.apply_reduced_grad.assert_called_once_with(partial_output)

    def test_shared_queue_uses_replica_routing_without_sync_snapshots(self):
        """Queue membership identifies which replica reductions were skipped.

        Feature: Shared reduce-scatter queue.
        Description: A module issues RS and another module with the opposite sync flag waits for it.
        Expectation: Multi-replica outputs stay partial and single-replica outputs apply immediately.
        """
        for replica_size, requires_all_reduce in ((1, False), (1, True), (2, False), (2, True)):
            with self.subTest(replica_size=replica_size, requires_all_reduce=requires_all_reduce):
                param = _FakeHSDPParam(dp_size=replica_size, unsharded_grad=torch.ones(2))
                producer = _new_state([param])
                producer.requires_all_reduce = requires_all_reduce
                consumer = _new_state([])
                consumer.requires_all_reduce = not requires_all_reduce
                consumer.scheduler_ctx = producer.scheduler_ctx

                producer.post_backward()
                output = param.reduce_scatter_comm_ctx.reduce_scatter_output
                consumer.scheduler_ctx.reduce_ctx.wait_shard_batches()

                if replica_size > 1 and requires_all_reduce:
                    self.assertEqual(len(producer.scheduler_ctx.reduce_ctx.ready_for_all_reduce), 1)
                    param.wait_reduce_scatter.assert_called_once()
                    param.apply_reduced_grad.assert_not_called()
                    continue
                param.reduce_scatter_grad.assert_called_once_with(reduce_op=torch.distributed.ReduceOp.AVG)
                param.all_reduce_source_replicate_grad_inplace.assert_called_once_with(
                    output, torch.distributed.ReduceOp.SUM
                )
                if replica_size == 1:
                    param.apply_reduced_grad.assert_called_once_with(output)
                    self.assertIsNone(param.reduce_partial_output)
                else:
                    param.apply_reduced_grad.assert_not_called()
                    self.assertIs(param.reduce_partial_output, output)

    def test_all_reduce_group_consumes_partial_output_in_reduce_dtype(self):
        """The final HSDP AR buffer should consume partial RS output, not parameter grad."""
        param = _FakeHSDPParam(dp_size=2)
        param.reduce_partial_output = torch.tensor([1.0, 2.0], dtype=torch.float32)
        param.sharded_param.grad = torch.tensor([100.0, 100.0], dtype=torch.bfloat16)
        group = AllReduceParamGroup(
            replicate_group=param.mesh_info.replicate_process_group,
            hsdp_params=[param],
            reduce_op=torch.distributed.ReduceOp.AVG,
        )
        group.allocate_fused_buffer(torch.device("cpu"))
        group.get_param_buffer_view(0).copy_(torch.tensor([3.0, 4.0]))

        group.accumulate_reduce_partial_outputs()

        torch.testing.assert_close(group.get_param_buffer_view(0), torch.tensor([4.0, 6.0]))
        self.assertIsNone(param.reduce_partial_output)
        torch.testing.assert_close(
            param.sharded_param.grad,
            torch.tensor([100.0, 100.0], dtype=torch.bfloat16),
        )

    def test_root_finalization_applies_reduced_grad_only_once(self):
        """Repeated root finalization should not accumulate the same reduced gradient twice."""
        current_output = torch.tensor([3.0, 4.0])
        param = _FakeHSDPParam(dp_size=1, grad=torch.tensor([10.0, 10.0]))
        partial_output = torch.tensor([1.0, 2.0])
        param.reduce_partial_output = partial_output
        param.reduce_scatter_comm_ctx.reduce_scatter_output = current_output

        def apply_reduced_grad(grad):
            self.assertIs(grad, param.reduce_partial_output)
            self.assertIsNone(param.reduce_scatter_comm_ctx.reduce_scatter_output)
            param.sharded_param.grad.add_(grad)

        param.apply_reduced_grad.side_effect = apply_reduced_grad
        state = _new_state([param])

        state.scheduler_ctx.reduce_ctx.enqueue(ReduceScatterBatch(0, [param]))
        state.scheduler_ctx.reduce_ctx.wait_shard_batches()
        scheduler = _new_root_scheduler(state)
        for _ in range(2):
            scheduler._finalize_gradients()

        torch.testing.assert_close(param.sharded_param.grad, torch.tensor([14.0, 16.0]))
        param.apply_reduced_grad.assert_called_once_with(partial_output)
        self.assertIsNone(param.reduce_partial_output)

        for output, expected in (([5.0, 6.0], [19.0, 22.0]), ([7.0, 8.0], [26.0, 30.0])):
            next_output = torch.tensor(output)
            param.reduce_scatter_comm_ctx.reduce_scatter_output = next_output
            state.scheduler_ctx.reduce_ctx.enqueue(ReduceScatterBatch(0, [param]))
            state.scheduler_ctx.reduce_ctx.wait_shard_batches()
            for _ in range(2):
                scheduler.apply_reduced_gradients()
            torch.testing.assert_close(param.sharded_param.grad, torch.tensor(expected))
            self.assertIsNone(param.reduce_partial_output)
        self.assertEqual(param.apply_reduced_grad.call_count, 3)

    def test_post_backward_no_reduce_accumulates_and_reshards(self):
        """Post-backward without reduction should accumulate grads and reshard."""
        param = _FakeHSDPParam()
        uninitialized = object.__new__(HSDPParamV2)
        uninitialized.unsharded_accumulated_grad = torch.ones(2)
        state = _new_state([param, uninitialized])
        state.reduce_grads = False
        state.shard = MagicMock()

        HSDPStateV2.post_backward(state)

        param.accumulate_unsharded_grad_if_needed.assert_called_once()
        param.to_accumulated_grad_if_needed.assert_called_once()
        torch.testing.assert_close(uninitialized.unsharded_accumulated_grad, torch.ones(2))
        state.shard.assert_called_once()

    def test_post_backward_groups_sharded_and_replicated_params_by_process_group(self):
        """Post-backward should route sharded and replicated params through the unified pipeline."""
        uninitialized = _FakeHSDPParam()
        del uninitialized._unsharded_param
        uninitialized.unsharded_param_buffers = [torch.empty(4)]
        uninitialized.allgather_comm_ctx.allgather_handle = MagicMock()
        sharded = _FakeHSDPParam(unsharded_grad=torch.ones(2), shard_size=2)
        replicated = _FakeHSDPParam(unsharded_grad=torch.ones(2), shard_size=1)
        accumulated = _FakeHSDPParam(accumulated_grad=torch.full((2,), 2.0))
        accumulated.mesh_info.replicate_process_group = sharded.mesh_info.replicate_process_group
        state = _new_state([uninitialized, sharded, replicated, accumulated])
        state.shard = MagicMock()

        HSDPStateV2.post_backward(state)

        uninitialized.accumulate_unsharded_grad_if_needed.assert_called_once()
        uninitialized.reduce_scatter_grad.assert_not_called()
        sharded.reduce_scatter_grad.assert_called_once()
        replicated.reduce_scatter_grad.assert_called_once()
        accumulated.reduce_scatter_grad.assert_called_once()
        self.assertEqual(len(state.scheduler_ctx.reduce_ctx.shard_batches[0].replica_groups), 2)
        self.assertIsNotNone(uninitialized.allgather_comm_ctx.allgather_handle)
        state.shard.assert_called_once()

    def test_reduce_interval_counts_empty_units_and_drains_in_order(self):
        """Delay RS/TP by module distance, then finish replica AR before delivery."""
        for interval in (1, 2, 1024):
            for replicas in (1, 2):
                with self.subTest(interval=interval, replicas=replicas):
                    ctx = HSDPSchedulerContext()
                    ctx.reduce_interval = interval
                    states = []
                    params = []
                    for unit in range(4):
                        unit_params = []
                        if unit != 1:
                            param = _FakeHSDPParam(dp_size=replicas, unsharded_grad=torch.ones(2))
                            output = torch.full((2,), float(unit + 1))

                            def issue_rs(*, reduce_op, output_buffer=None, param=param, output=output):
                                self.assertEqual(reduce_op, torch.distributed.ReduceOp.SUM)
                                if output_buffer is not None:
                                    output_buffer.copy_(output)
                                    output = output_buffer
                                param.reduce_scatter_comm_ctx.reduce_scatter_output = output

                            param.reduce_scatter_grad.side_effect = issue_rs
                            param.all_reduce_source_replicate_grad_inplace.side_effect = (
                                lambda grad, op: grad.mul_(3)
                            )
                            unit_params.append(param)
                            params.append((unit, param))
                        state = _new_state(unit_params)
                        state.scheduler_ctx = ctx
                        state.reduce_op_type = torch.distributed.ReduceOp.SUM
                        states.append(state)

                    def all_reduce(buffer, replicas=replicas, **_kwargs):
                        buffer.mul_(replicas)
                        return MagicMock()

                    with patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce", all_reduce):
                        for index, state in enumerate(states):
                            state.post_backward()
                            for unit, param in params:
                                self.assertEqual(param.wait_reduce_scatter.call_count, int(unit <= index - interval))
                            self.assertEqual(
                                [batch.unit_index for batch in ctx.reduce_ctx.shard_batches],
                                [unit + 1 for unit, _ in params if index - interval < unit <= index],
                            )
                        scheduler = _new_root_scheduler(states[0])
                        ctx.all_hsdp_schedulers.extend(SimpleNamespace(hsdp_state=state) for state in states[1:])
                        scheduler._finalize_gradients()
                        scheduler.apply_reduced_gradients()

                    self.assertFalse(ctx.reduce_ctx.has_work())
                    for unit, param in params:
                        param.apply_reduced_grad.assert_called_once()
                        param.all_reduce_source_replicate_grad_inplace.assert_called_once_with(
                            ANY, torch.distributed.ReduceOp.SUM
                        )
                        torch.testing.assert_close(
                            param.apply_reduced_grad.call_args.args[0], torch.full((2,), (unit + 1) * 3.0 * replicas)
                        )
                        self.assertIsNone(param.reduce_partial_output)

    def test_fused_backward_drains_context_and_launches_param_group(self) -> None:
        """Feature: Fused reduction overlap.
        Description: Run a fused unit with both pipeline stages occupied.
        Expectation: Prior work completes before this unit submits its buckets.
        """
        replicate = _FakeHSDPParam(unsharded_grad=torch.ones(2), shard_size=1)
        param_group = SimpleNamespace(foreach_reducescatter=MagicMock(), reduce_scatter_buckets=[object()])
        state = _new_state([replicate], comm_fusion=True)
        state.param_group = param_group
        previous_all_reduce = SimpleNamespace(wait_and_split_grads=MagicMock())
        previous_reduce_scatter = SimpleNamespace(
            wait_reduce_scatter_and_issue_all_reduce=MagicMock(), all_reduce_buckets=[]
        )
        state.scheduler_ctx.reduce_ctx.wait_replicas_per_unit = True
        state.scheduler_ctx.reduce_ctx.all_reduce_groups.append(previous_all_reduce)
        state.scheduler_ctx.reduce_ctx.fused_group = previous_reduce_scatter

        state.post_backward()

        previous_all_reduce.wait_and_split_grads.assert_called_once()
        previous_reduce_scatter.wait_reduce_scatter_and_issue_all_reduce.assert_called_once()
        param_group.foreach_reducescatter.assert_called_once_with(
            reduce_scatter_reduce_op=torch.distributed.ReduceOp.AVG
        )
        replicate.reduce_scatter_grad.assert_not_called()
        replicate.all_reduce_grad.assert_not_called()
        self.assertFalse(state.scheduler_ctx.reduce_ctx.all_reduce_groups)
        self.assertIs(state.scheduler_ctx.reduce_ctx.fused_group, param_group)

    def test_fused_units_advance_the_per_param_window(self) -> None:
        """Feature: Mixed reduction intervals.
        Description: Follow a per-parameter reduction with a run of empty fused units.
        Expectation: The first input is released exactly at the configured distance.
        """
        for interval in (1, 2, 3):
            with self.subTest(interval=interval):
                param = _FakeHSDPParam(dp_size=1, unsharded_grad=torch.ones(2))
                producer = _new_state([param])
                context = producer.scheduler_ctx
                context.reduce_interval = interval
                consumer = _new_state(comm_fusion=True)
                consumer.scheduler_ctx = context

                producer.post_backward()
                output = param.reduce_scatter_comm_ctx.reduce_scatter_output
                for _ in range(interval - 1):
                    consumer.post_backward()
                    param.wait_reduce_scatter.assert_not_called()
                consumer.post_backward()

                param.wait_reduce_scatter.assert_called_once()
                param.apply_reduced_grad.assert_called_once_with(output)
                _new_root_scheduler(producer)._finalize_gradients()
                param.apply_reduced_grad.assert_called_once()
                self.assertFalse(context.reduce_ctx.has_work())

    def test_mixed_hsdp_completes_each_replica_stage_once(self) -> None:
        """Feature: Mixed HSDP replica reductions.
        Description: Cross both fusion boundaries with pending replica work.
        Expectation: Both results are written back once before the root callback.
        """
        param = _FakeHSDPParam(dp_size=2, unsharded_grad=torch.ones(2))
        producer = _new_state([param])
        context = producer.scheduler_ctx
        context.reduce_ctx.wait_replicas_per_unit = True
        context.reduce_ctx.writeback_per_unit = True
        replica = _FakeHSDPParam(dp_size=2)
        group = MagicMock(hsdp_params=[replica])
        result = torch.tensor([2.0, 4.0])

        def finish_fused_all_reduce() -> None:
            """Expose the replica gradient only after its wait."""
            replica.all_reduce_comm_ctx.all_reduce_output = result

        group.wait_and_split_grads.side_effect = finish_fused_all_reduce
        context.reduce_ctx.all_reduce_groups.append(group)
        previous = MagicMock(all_reduce_buckets=[])
        context.reduce_ctx.fused_group = previous
        consumer = _new_state(comm_fusion=True)
        consumer.scheduler_ctx = context
        with patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce") as all_reduce:
            producer.post_backward()
            group.wait_and_split_grads.assert_called_once()
            replica.apply_reduced_grad.assert_called_once_with(result)
            self.assertIsNone(replica.all_reduce_comm_ctx.all_reduce_output)
            previous.wait_reduce_scatter_and_issue_all_reduce.assert_called_once()

            consumer.post_backward()
            param.wait_reduce_scatter.assert_called_once()
            all_reduce.assert_called_once()
            all_reduce.return_value.wait.assert_not_called()
            consumer.post_backward()
            param.apply_reduced_grad.assert_called_once()
            self.assertIsNone(param.all_reduce_comm_ctx.all_reduce_output)
            self.assertFalse(context.reduce_ctx.has_work())

            _new_root_scheduler(producer)._finalize_gradients()
            all_reduce.return_value.wait.assert_called_once()
            param.apply_reduced_grad.assert_called_once()
            group.wait_and_split_grads.assert_called_once()

    def test_two_replica_producers_become_ready_at_the_same_boundary(self) -> None:
        """A delayed per-parameter batch and the preceding fused unit can finish together."""
        param = _FakeHSDPParam(unsharded_grad=torch.ones(2))
        producer = _new_state([param])
        context = producer.scheduler_ctx
        context.reduce_interval = 2
        context.reduce_ctx.wait_replicas_per_unit = True
        context.reduce_ctx.writeback_per_unit = True
        fused_param = _FakeHSDPParam()
        fused = _new_state([fused_param], comm_fusion=True)
        fused.scheduler_ctx = context
        fused.param_group = MagicMock(
            hsdp_params=[fused_param], reduce_scatter_buckets=[object()], all_reduce_buckets=[object()]
        )
        consumer = _new_state()
        consumer.scheduler_ctx = context

        def publish_fused_gradient() -> None:
            fused_param.all_reduce_comm_ctx.all_reduce_output = torch.full((2,), 3.0)

        fused.param_group.wait_and_split_grads.side_effect = publish_fused_gradient
        with patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce") as all_reduce:
            producer.post_backward()
            fused.post_backward()
            param.wait_reduce_scatter.assert_not_called()
            consumer.post_backward()
            param.wait_reduce_scatter.assert_called_once()
            fused.param_group.wait_reduce_scatter_and_issue_all_reduce.assert_called_once()
            all_reduce.return_value.wait.assert_not_called()
            fused.param_group.wait_and_split_grads.assert_not_called()

            consumer.post_backward()
            fused.param_group.wait_and_split_grads.assert_called_once()
            all_reduce.return_value.wait.assert_called_once()
            param.apply_reduced_grad.assert_called_once()
            fused_param.apply_reduced_grad.assert_called_once()
            torch.testing.assert_close(fused_param.apply_reduced_grad.call_args.args[0], torch.full((2,), 3.0))
            self.assertFalse(context.reduce_ctx.has_work())

    def test_tail_launches_each_replica_group_before_waiting_for_the_next_batch(self) -> None:
        """A long interval must preserve all-reduce overlap during root finalization."""
        events = []
        state = _new_state()
        for unit in (1, 2):
            group = MagicMock()
            group.issue_async_allreduce.side_effect = lambda unit=unit: events.append(("issue", unit))
            batch = MagicMock(unit_index=unit, replica_groups=[group])
            batch.wait.side_effect = lambda unit=unit: events.append(("wait", unit))
            state.scheduler_ctx.reduce_ctx.enqueue(batch)

        _new_root_scheduler(state)._finalize_gradients()

        self.assertEqual(events, [("wait", 1), ("issue", 1), ("wait", 2), ("issue", 2)])
        self.assertFalse(state.scheduler_ctx.reduce_ctx.has_work())

    def test_offloaded_replica_gradients_share_one_stream_wait(self) -> None:
        """Fence all host copies in the unit before a later backward can accumulate."""
        params = [_FakeHSDPParam(), _FakeHSDPParam()]
        for param in params:
            param.offload_to_cpu = True
            param.all_reduce_comm_ctx.all_reduce_output = torch.ones(2)
        state = _new_state(params)
        with patch.object(torch, "get_device_module") as backend:
            state.apply_reduced_gradients()
            state.apply_reduced_gradients()
            backend.return_value.current_stream.return_value.synchronize.assert_called_once()
        for param in params:
            param.apply_reduced_grad.assert_called_once()
            self.assertIsNone(param.all_reduce_comm_ctx.all_reduce_output)

    def test_root_comm_fusion_drain_finalizes_last_replicate_param(self):
        """Root backward should apply the replicate result saved by the parameter group."""
        reduced_grad = torch.ones(2)
        param = _FakeHSDPParam(shard_size=1)
        param.all_reduce_comm_ctx.all_reduce_output = reduced_grad
        state = _new_state([param], comm_fusion=True)
        scheduler = _new_root_scheduler(state)
        scheduler._finalize_gradients()

        param.all_reduce_source_replicate_grad_inplace.assert_not_called()
        param.apply_reduced_grad.assert_called_once_with(reduced_grad)

    def test_per_param_root_uses_fresh_reduced_grad_instead_of_existing_grad(self):
        """The per-parameter root path must not TP-reduce an optimizer gradient again."""
        existing_grad = torch.full((2,), 10.0)
        reduced_grad = torch.tensor([1.0, 2.0])
        param = _FakeHSDPParam(grad=existing_grad)
        param.all_reduce_comm_ctx.all_reduce_output = reduced_grad
        state = _new_state([param], comm_fusion=False)
        scheduler = _new_root_scheduler(state)
        scheduler._finalize_gradients()

        param.all_reduce_source_replicate_grad_inplace.assert_not_called()
        param.apply_reduced_grad.assert_called_once_with(reduced_grad)
        torch.testing.assert_close(param.sharded_param.grad, existing_grad)

    def test_apply_gradients_preserves_queued_reduce_scatter(self):
        """Applying a completed AR result leaves the same parameter's next RS queued."""
        completed_gradient = torch.tensor([1.0, 2.0])
        queued_gradient = torch.tensor([3.0, 4.0])
        param = _FakeHSDPParam()
        param.all_reduce_comm_ctx.all_reduce_output = completed_gradient
        param.reduce_scatter_comm_ctx.reduce_scatter_output = queued_gradient
        state = _new_state([param])
        state.scheduler_ctx.reduce_ctx.enqueue(ReduceScatterBatch(0, [param]))
        scheduler = _new_root_scheduler(state)

        scheduler.apply_reduced_gradients()
        scheduler.apply_reduced_gradients()

        param.apply_reduced_grad.assert_called_once_with(completed_gradient)
        param.clear_reduce_scatter_output.assert_not_called()
        self.assertIs(param.reduce_scatter_comm_ctx.reduce_scatter_output, queued_gradient)

    def test_blocked_gradients_include_replica_groups(self):
        """A queued HSDP group can identify blocked work even with no direct RS parameters."""
        param = _FakeHSDPParam(dp_size=2, unsharded_grad=torch.ones(2))
        state = _new_state([param])
        scheduler = _new_root_scheduler(state)
        completed_group = MagicMock(spec=AllReduceParamGroup)
        completed_group.hsdp_params = [param]
        context = state.scheduler_ctx
        context.reduce_ctx.enqueue(ReduceScatterBatch(0, replica_groups=[completed_group]))

        scheduler.launch_blocked_gradients()

        completed_group.issue_async_allreduce.assert_called_once_with()
        param.reduce_scatter_grad.assert_called_once()
        batch, = context.reduce_ctx.shard_batches
        self.assertFalse(batch.direct_params)
        self.assertEqual([group.hsdp_params for group in batch.replica_groups], [[param]])

    def test_mixed_comm_fusion_root_waits_non_fused_reduce_scatter_before_apply(self):
        """A fused root must drain a non-fused child's RS before applying its output."""
        reduced_grad = torch.tensor([1.0, 2.0])
        source_grad = torch.tensor([3.0, 4.0])
        handle = MagicMock()
        events = []
        param = _FakeHSDPParam(dp_size=1)
        param._grad = source_grad
        param.reduce_scatter_comm_ctx.reduce_scatter_output = reduced_grad
        param.reduce_scatter_comm_ctx.reduce_scatter_handle = handle

        def wait_reduce_scatter():
            self.assertIs(param._grad, source_grad)
            events.append("wait_rs")
            handle.wait()
            param.reduce_scatter_comm_ctx.reduce_scatter_handle = None
            param._grad = None

        def launch_tp_reduce(grad, reduce_op):
            self.assertIs(grad, reduced_grad)
            self.assertEqual(reduce_op, torch.distributed.ReduceOp.SUM)
            events.append("tp_reduce")

        def apply_reduced_grad(grad):
            self.assertIsNone(param.reduce_scatter_comm_ctx.reduce_scatter_handle)
            self.assertIs(grad, reduced_grad)
            events.append("apply")

        param.wait_reduce_scatter.side_effect = wait_reduce_scatter
        param.all_reduce_source_replicate_grad_inplace.side_effect = launch_tp_reduce
        param.apply_reduced_grad.side_effect = apply_reduced_grad
        non_fused_state = _new_state([param], comm_fusion=False)
        fused_root_state = _new_state([], comm_fusion=True)
        non_fused_state.scheduler_ctx = fused_root_state.scheduler_ctx
        fused_root_state.module_name = "root"
        scheduler = _new_root_scheduler(fused_root_state)
        scheduler._is_root = True
        scheduler._backward_hook = MagicMock()

        def launch_child_reduce_scatter():
            events.append("launch_rs")
            fused_root_state.scheduler_ctx.reduce_ctx.enqueue(ReduceScatterBatch(0, [param]))

        child_backward_hook = MagicMock(side_effect=launch_child_reduce_scatter)
        child_scheduler = object.__new__(HSDPSchedulerV2)
        child_scheduler.hsdp_state = non_fused_state
        child_scheduler._backup_forward_fetch = None
        child_scheduler.scheduler_ctx = scheduler.scheduler_ctx
        child_scheduler._backward_hook = child_backward_hook
        scheduler.scheduler_ctx.all_hsdp_schedulers.append(child_scheduler)
        scheduler._root_backward_hook()

        self.assertEqual(events, ["launch_rs", "wait_rs", "tp_reduce", "apply"])
        child_backward_hook.assert_called_once_with()
        handle.wait.assert_called_once_with()
        self.assertIsNone(param._grad)

    def test_state_reset_releases_iteration_state_and_preserves_optimizer_grads(self):
        """State reset should release communication storage but preserve optimizer gradients."""
        grad = torch.tensor([3.0, 4.0])
        main_grad = torch.tensor([5.0, 6.0])
        param = _FakeHSDPParam(
            grad=grad,
            unsharded_grad=torch.ones(2),
            accumulated_grad=torch.ones(2),
        )
        param.sharded_param.main_grad = main_grad
        param.unsharded_param_buffers = [torch.ones(2)]
        param.allgather_comm_ctx.allgather_output = torch.ones(2)
        param.allgather_comm_ctx.allgather_handle = MagicMock()
        param.reduce_scatter_comm_ctx.reduce_scatter_output = torch.ones(2)
        param.reduce_scatter_comm_ctx.reduce_scatter_handle = MagicMock()
        param.all_reduce_comm_ctx.all_reduce_output = torch.ones(2)
        param.all_reduce_comm_ctx.all_reduce_handle = MagicMock()
        param.reduce_partial_output = torch.ones(2)
        param._grad = torch.ones(2)
        state = _new_state([param], comm_fusion=True)
        state.param_group = MagicMock()

        state.scheduler_ctx.reduce_ctx.enqueue(ReduceScatterBatch(0, [param], [MagicMock()]))
        state.scheduler_ctx.reduce_ctx.fused_group = state.param_group
        state.scheduler_ctx.reduce_ctx.ready_for_all_reduce.append(MagicMock())
        state.scheduler_ctx.reduce_ctx.all_reduce_groups.append(MagicMock())

        state.reset_iter_state()

        state.param_group.reset_iter_state.assert_called_once_with()
        self.assertFalse(state.scheduler_ctx.reduce_ctx.has_work())
        self.assertIsNone(param.allgather_comm_ctx.allgather_output)
        self.assertIsNone(param.allgather_comm_ctx.allgather_handle)
        self.assertIsNone(param.reduce_scatter_comm_ctx.reduce_scatter_output)
        self.assertIsNone(param.reduce_scatter_comm_ctx.reduce_scatter_handle)
        self.assertIsNone(param.all_reduce_comm_ctx.all_reduce_output)
        self.assertIsNone(param.all_reduce_comm_ctx.all_reduce_handle)
        self.assertIsNone(param.reduce_partial_output)
        self.assertIsNone(param.unsharded_accumulated_grad)
        self.assertIsNone(param.unsharded_param.grad)
        self.assertIs(param.sharded_param.grad, grad)
        self.assertIs(param.sharded_param.main_grad, main_grad)

    def test_state_reset_skips_unmaterialized_prefetched_parameter(self):
        """An unused prefetch may allocate buffers without creating the parameter."""
        param = _FakeHSDPParam()
        param.unsharded_param_buffers = [torch.empty(0)]
        del param._unsharded_param

        _new_state([param]).reset_iter_state()

        self.assertFalse(hasattr(param, "_unsharded_param"))

    def test_state_reset_clears_shared_queues_without_touching_another_state(self):
        """State reset should clear shared queues and only release its own parameter contexts."""
        current_param = _FakeHSDPParam(unsharded_grad=torch.ones(2))
        other_param = _FakeHSDPParam(unsharded_grad=torch.ones(2))
        current_param.reduce_scatter_comm_ctx.reduce_scatter_output = torch.ones(2)
        other_reduce_scatter_output = torch.full((2,), 2.0)
        other_all_reduce_output = torch.full((2,), 3.0)
        other_param.reduce_scatter_comm_ctx.reduce_scatter_output = other_reduce_scatter_output
        other_param.all_reduce_comm_ctx.all_reduce_output = other_all_reduce_output
        other_param.reduce_partial_output = torch.full((2,), 4.0)
        current_state = _new_state([current_param])
        other_state = _new_state([other_param])
        other_state.param_group = MagicMock()

        current_state.scheduler_ctx.reduce_ctx.enqueue(ReduceScatterBatch(0, [current_param]))
        other_state.scheduler_ctx.reduce_ctx.enqueue(ReduceScatterBatch(0, [other_param]))

        current_state.reset_iter_state()

        self.assertFalse(current_state.scheduler_ctx.reduce_ctx.has_work())
        other_batch, = other_state.scheduler_ctx.reduce_ctx.shard_batches
        self.assertEqual(other_batch.direct_params, [other_param])
        self.assertIsNone(current_param.reduce_scatter_comm_ctx.reduce_scatter_output)
        self.assertIs(other_param.reduce_scatter_comm_ctx.reduce_scatter_output, other_reduce_scatter_output)
        self.assertIs(other_param.all_reduce_comm_ctx.all_reduce_output, other_all_reduce_output)
        torch.testing.assert_close(other_param.reduce_partial_output, torch.full((2,), 4.0))
        other_state.param_group.reset_iter_state.assert_not_called()

    def test_scheduler_reset_clears_pipeline_and_recompute_state(self):
        """Feature: Scheduler iteration reset.
        Description: Reset communication, callback, and recompute bookkeeping.
        Expectation: Pending state is cleared and prefetch configuration is restored.
        """
        scheduler = object.__new__(HSDPSchedulerV2)
        scheduler.scheduler_state = object()
        scheduler._fsdp_group_post_pending = {object()}
        scheduler._backup_forward_fetch = ["prefetch"]
        scheduler.forward_prefetch_cells = []
        scheduler.hsdp_state = MagicMock()
        scheduler.scheduler_ctx = HSDPSchedulerContext()
        scheduler.scheduler_ctx.root_bp_state = True
        scheduler.scheduler_ctx.post_backward_final_callback_queued = True

        scheduler.reset_iter_state()

        self.assertFalse(scheduler.scheduler_ctx.root_bp_state)
        self.assertFalse(scheduler.scheduler_ctx.post_backward_final_callback_queued)
        self.assertIsNone(scheduler.scheduler_state)
        self.assertEqual(scheduler._fsdp_group_post_pending, set())
        self.assertEqual(scheduler.forward_prefetch_cells, ["prefetch"])
        self.assertIsNone(scheduler._backup_forward_fetch)
        scheduler.hsdp_state.reset_iter_state.assert_called_once_with()

    def test_module_reset_iter_state_respects_recursive_scope(self):
        """The public reset API should support current-module and recursive scopes."""
        child = torch.nn.Linear(2, 2)
        model = torch.nn.Sequential(child)
        _extend_module_with_hsdp_interface(child)
        _extend_module_with_hsdp_interface(model)
        self.assertIsInstance(model, HSDPModule)
        self.assertIsInstance(child, HSDPModule)
        model.hsdp_scheduler = MagicMock()
        child.hsdp_scheduler = MagicMock()

        model.reset_iter_state(recursive=False)

        model.hsdp_scheduler.reset_iter_state.assert_called_once_with()
        child.hsdp_scheduler.reset_iter_state.assert_not_called()

        model.hsdp_scheduler.reset_iter_state.reset_mock()
        model.reset_iter_state(recursive=True)

        model.hsdp_scheduler.reset_iter_state.assert_called_once_with()
        child.hsdp_scheduler.reset_iter_state.assert_called_once_with()

    def test_reduce_op_setter_accepts_known_values_and_rejects_unknown(self):
        """Reduce-op setter should accept known reductions and reject unknown names."""
        state = _new_state()

        HSDPStateV2.set_requires_grad_sync(state, False)
        self.assertFalse(state.reduce_grads)
        HSDPStateV2.set_reduce_op_type(state, "sum")
        self.assertEqual(state.reduce_op_type, torch.distributed.ReduceOp.SUM)

        with self.assertRaises(ValueError):
            HSDPStateV2.set_reduce_op_type(state, "mean")


    def test_reduce_scatter_issues_for_params_without_grad(self):
        """A missing grad still reduces exact zeros so buckets stay rank-invariant."""
        param = _FakeHSDPParam(dp_size=2)
        param.unsharded_param_buffers = [torch.empty(0)]
        param.reduce_partial_output = torch.tensor([3.0, 4.0])
        state = _new_state([param])

        state.issue_reduce_scatter()

        param.reduce_scatter_grad.assert_called_once_with(
            reduce_op=state.reduce_op_type,
            output_buffer=ANY,
        )
        batch, = state.scheduler_ctx.reduce_ctx.shard_batches
        self.assertFalse(batch.direct_params)
        group, = batch.replica_groups
        self.assertIs(group.hsdp_params[0], param)


if __name__ == "__main__":
    unittest.main()
