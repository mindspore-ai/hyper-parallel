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
import unittest
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import torch

from hyper_parallel.core.fully_shard.hsdp_scheduler import HSDPSchedulerContext, HSDPSchedulerV2
from hyper_parallel.core.fully_shard.hsdp_utils import GroupInfo
from hyper_parallel.core.fully_shard.utils import CPUOffloadPolicy, DDPMeshInfo, HSDPMeshInfo, MixedPrecisionPolicy
from hyper_parallel.core.fully_shard.api import HSDPModule, _extend_module_with_hsdp_interface
from hyper_parallel.core.fully_shard import hsdp_state as state_mod
from hyper_parallel.core.fully_shard.hsdp_param import HSDPParamV2
from hyper_parallel.core.fully_shard.param_group import AllReduceParamGroup, DeferredReplicaAllReduce, HSDPParamGroup
from hyper_parallel.core.dtensor.placement_types import Shard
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
        self.reduce_scatter_grad = MagicMock()
        self.all_reduce_grad = MagicMock()
        self.reduce_scatter_output = MagicMock(return_value=torch.ones(2))
        self.all_reduce_output = MagicMock(return_value=torch.ones(2))
        self.clear_reduce_scatter_output = MagicMock(side_effect=self._clear_reduce_scatter_output)
        self.clear_all_reduce_output = MagicMock(side_effect=self._clear_all_reduce_output)
        self.apply_reduced_grad = MagicMock(return_value=False)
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
    state.reset_backward_tracking()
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
    state._deferred_replica_groups = {}
    state._root_replica_buckets = {}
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
        param.reduce_scatter_output.side_effect = [
            torch.tensor([1.0, 2.0], dtype=torch.float32),
            torch.tensor([3.0, 4.0], dtype=torch.float32),
        ]
        state = _new_state([param])
        state.requires_all_reduce = False

        for _ in range(2):
            state.scheduler_ctx.pre_reduce_scatter_params.append([param])
            state._wait_prev_reduce_scatter_without_all_reduce()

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
                param.reduce_scatter_output.return_value = current_output
                param.reduce_scatter_comm_ctx.reduce_scatter_output = current_output
                state = _new_state([param])

                state.scheduler_ctx.pre_reduce_scatter_params.append([param])
                state._wait_prev_reduce_scatter_without_all_reduce()

                self.assertIsNone(param.reduce_partial_output)
                torch.testing.assert_close(partial_output, torch.tensor([4.0, 6.0]))
                torch.testing.assert_close(current_output, torch.tensor([3.0, 4.0]))
                scheduler = _new_root_scheduler(state)
                scheduler._finalize_comm_fusion_reductions()
                scheduler.apply_reduced_gradients()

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
                consumer._wait_prev_reduce_scatter_without_all_reduce()

                if replica_size > 1 and requires_all_reduce:
                    self.assertEqual(len(producer.scheduler_ctx.pre_all_reduce_groups), 1)
                    param.reduce_scatter_output.assert_not_called()
                    param.apply_reduced_grad.assert_not_called()
                    continue
                param.reduce_scatter_grad.assert_called_once_with(reduce_op=torch.distributed.ReduceOp.AVG)
                param.all_reduce_source_replicate_grad_inplace.assert_called_once_with(
                    param.reduce_scatter_output.return_value, torch.distributed.ReduceOp.SUM
                )
                if replica_size == 1:
                    param.apply_reduced_grad.assert_called_once_with(param.reduce_scatter_output.return_value)
                    self.assertIsNone(param.reduce_partial_output)
                else:
                    param.apply_reduced_grad.assert_not_called()
                    self.assertIs(param.reduce_partial_output, param.reduce_scatter_output.return_value)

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
        param.reduce_scatter_output.return_value = current_output
        param.reduce_scatter_comm_ctx.reduce_scatter_output = current_output

        def apply_reduced_grad(grad):
            self.assertIs(grad, param.reduce_partial_output)
            self.assertIsNone(param.reduce_scatter_comm_ctx.reduce_scatter_output)
            param.sharded_param.grad.add_(grad)
            return False

        param.apply_reduced_grad.side_effect = apply_reduced_grad
        state = _new_state([param])

        state.scheduler_ctx.pre_reduce_scatter_params.append([param])
        state._wait_prev_reduce_scatter_without_all_reduce()
        scheduler = _new_root_scheduler(state)
        for _ in range(2):
            scheduler._finalize_comm_fusion_reductions()
            scheduler.apply_reduced_gradients()

        torch.testing.assert_close(param.sharded_param.grad, torch.tensor([14.0, 16.0]))
        param.apply_reduced_grad.assert_called_once_with(partial_output)
        self.assertIsNone(param.reduce_partial_output)

        for output, expected in (([5.0, 6.0], [19.0, 22.0]), ([7.0, 8.0], [26.0, 30.0])):
            next_output = torch.tensor(output)
            param.reduce_scatter_output.return_value = next_output
            param.reduce_scatter_comm_ctx.reduce_scatter_output = next_output
            state.scheduler_ctx.pre_reduce_scatter_params.append([param])
            state._wait_prev_reduce_scatter_without_all_reduce()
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
        self.assertEqual(len(state.scheduler_ctx.pre_all_reduce_groups[0]), 2)
        self.assertIsNotNone(uninitialized.allgather_comm_ctx.allgather_handle)
        state.shard.assert_called_once()

    def _replica_states(self, op):
        """Create three units with an independent Indexer group on the same replica mesh."""
        root = _new_state()
        scheduler = _new_root_scheduler(root)
        ctx = root.scheduler_ctx
        ctx.root_module = SimpleNamespace(hsdp_scheduler=scheduler)
        replica_group = _FakeGroup()
        states = []
        for index in range(3):
            param = _FakeHSDPParam(unsharded_grad=torch.ones(2))
            param.mesh_info.replicate_process_group = replica_group
            module = torch.nn.Module()
            module.deferred_replica_parameters = MagicMock(return_value=(param.sharded_param,))
            state = _new_state([param])
            state.modules = (module,)
            state.scheduler_ctx = ctx
            state.reduce_op_type = op
            state.remaining_backward_calls = 1
            state._register_deferred_replica_groups()
            ctx.all_hsdp_schedulers.append(SimpleNamespace(hsdp_state=state))
            states.append(state)

            def _issue(
                *, output_buffer: torch.Tensor, reduce_op: torch.distributed.ReduceOp,
                current: _FakeHSDPParam = param, value: int = index + 1,
            ) -> None:
                """Write a distinct value into each simulated ReduceScatter output."""
                self.assertEqual(reduce_op, op)
                output_buffer.fill_(value)
                current.reduce_scatter_output.return_value = output_buffer

            param.reduce_scatter_grad.side_effect = _issue
        return scheduler, states, replica_group

    def test_reused_replica_unit_preserves_gradient_accumulation(self) -> None:
        """
        Feature: Repeated sharded units
        Description: Reuse one unit, optionally skip an output, then run a single-use step.
        Expectation: Both contributions accumulate and the next step resumes merging.
        """
        for visits in (2, 3):
            with self.subTest(visits=visits):
                scheduler, states, _ = self._replica_states(torch.distributed.ReduceOp.SUM)
                states[1].remaining_backward_calls = visits
                with patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce") as collective:
                    for state in (states[2], states[1], states[0], states[1]):
                        state.post_backward()
                    scheduler._finalize_gradients()
                    self.assertEqual(collective.call_count, 3)
                    self.assertFalse(scheduler.scheduler_ctx.deferred_all_reduces)
                    for state, value in zip(states, (1.0, 4.0, 3.0)):
                        apply = state.hsdp_params[0].apply_reduced_grad
                        apply.assert_called_once()
                        torch.testing.assert_close(apply.call_args.args[0], torch.full((2,), value))

                    # The fallback is local to this backward. A regular step still uses a single collective.
                    for state in states:
                        state.remaining_backward_calls = 1
                    for state in states:
                        state.post_backward()
                    scheduler._finalize_gradients()
                    self.assertEqual(collective.call_count, 4)

    def test_deferred_replica_all_reduce_uses_one_buffer(self) -> None:
        """
        Feature: Shared replica reduction buffer
        Description: Complete units in reverse order with previous microbatch contributions.
        Expectation: One collective uses the shared storage and exposes gradients only after the wait.
        """
        for op in (torch.distributed.ReduceOp.SUM, torch.distributed.ReduceOp.AVG):
            with self.subTest(op=op):
                scheduler, states, replica_group = self._replica_states(op)
                with patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce") as collective:
                    for step in (1, 2):
                        for state in states:
                            state.remaining_backward_calls = 1
                        for state in reversed(states):
                            state.hsdp_params[0].reduce_partial_output = torch.full((2,), float(step))
                            state.post_backward()
                        self.assertEqual(collective.call_count, step - 1)
                        scheduler.flush_reduce_scatter()
                        self.assertEqual(collective.call_count, step)
                        self.assertIs(collective.call_args.kwargs["group"], replica_group)
                        self.assertTrue(collective.call_args.kwargs["async_op"])
                        buffer = collective.call_args.args[0]
                        ordered = torch.arange(1, 4, dtype=buffer.dtype).repeat_interleave(2) + step
                        torch.testing.assert_close(buffer[:6], ordered)
                        for state in states:
                            param = state.hsdp_params[0]
                            self.assertIsNone(param.all_reduce_comm_ctx.all_reduce_output)
                            view = param.reduce_scatter_grad.call_args.kwargs["output_buffer"]
                            self.assertEqual(view.untyped_storage().data_ptr(), buffer.untyped_storage().data_ptr())
                        collective.return_value.wait.side_effect = lambda target=buffer: target.mul_(2)
                        scheduler.wait_all_reduce()
                        self.assertEqual(collective.return_value.wait.call_count, step)
                        scheduler.apply_reduced_gradients()
                        factor = 2 if op == torch.distributed.ReduceOp.SUM else 1
                        for index, state in enumerate(states):
                            param = state.hsdp_params[0]
                            self.assertIsNone(param.reduce_partial_output)
                            self.assertEqual(param.apply_reduced_grad.call_count, step)
                            expected = torch.full((2,), float((index + 1 + step) * factor))
                            torch.testing.assert_close(param.apply_reduced_grad.call_args.args[0], expected)

    def test_deferred_replica_registration_preserves_mixed_groups(self) -> None:
        """
        Feature: Dedicated replica group registration
        Description: Vary parameter ownership, placement, reduction dtype and communication policy.
        Expectation: Only compatible, fully opted-in groups share a buffer.
        """
        root = _new_state()
        scheduler = _new_root_scheduler(root)
        root.scheduler_ctx.root_module = SimpleNamespace(hsdp_scheduler=scheduler)
        common = _FakeGroup()
        cases = (
            "mixed", "plain", "single", "replicated", "fused", "offload", "pp", "frozen", "dedicated", "other", "bf16",
        )
        for tag in cases:
            with self.subTest(tag=tag):
                indexer = _FakeHSDPParam(
                    shard_size=1 if tag == "replicated" else 2, dp_size=1 if tag == "single" else 2,
                    requires_grad=tag != "frozen",
                )
                if tag not in ("other", "single"):
                    indexer.mesh_info.replicate_process_group = common
                trunk = _FakeHSDPParam()
                trunk.mesh_info.replicate_process_group = common
                if tag != "mixed":
                    trunk.reduce_dtype = torch.float16
                if tag == "bf16":
                    indexer.reduce_dtype = torch.bfloat16
                module = torch.nn.Module()
                if tag != "plain":
                    module.deferred_replica_parameters = MagicMock(return_value=(indexer.sharded_param,))
                state = _new_state([indexer, trunk], comm_fusion=tag == "fused")
                if tag == "offload":
                    state.offload_policy = CPUOffloadPolicy()
                state.modules = (module,)
                state.scheduler_ctx = root.scheduler_ctx
                state.scheduler_ctx.defer_grad_finalize = tag == "pp"
                state._register_deferred_replica_groups()
                self.assertEqual(len(state._deferred_replica_groups), int(tag in ("dedicated", "other", "bf16")))
        self.assertEqual(len(root._root_replica_buckets), 3)

    def test_deferred_replica_rejects_incomplete_or_repeated_shards(self) -> None:
        """
        Feature: Deferred replica readiness
        Description: Register or complete a shard twice, then finish with a missing shard.
        Expectation: Each invalid transition fails before a partial result can be published.
        """
        bucket = DeferredReplicaAllReduce()
        first, second = _FakeHSDPParam(), _FakeHSDPParam()
        bucket.register([first], lambda: True)
        single = AllReduceParamGroup(_FakeGroup(), [first], torch.distributed.ReduceOp.SUM)
        bucket.reserve(single, torch.device("cpu"))
        self.assertIsNone(single.deferred_bucket)
        self.assertIsNotNone(single.fused_buffer)
        bucket.finish_backward()
        with self.assertRaisesRegex(ValueError, "distinct"):
            bucket.register([first], lambda: True)
        bucket.register([second], lambda: True)
        group = AllReduceParamGroup(_FakeGroup(), [first], torch.distributed.ReduceOp.SUM)
        bucket.reserve(group, torch.device("cpu"))
        with self.assertRaisesRegex(RuntimeError, "repeated"):
            bucket.reserve(group, torch.device("cpu"))
        self.assertIsNone(bucket.mark_ready(group))
        with self.assertRaisesRegex(RuntimeError, "repeated completion"):
            bucket.mark_ready(group)
        with self.assertRaisesRegex(RuntimeError, "1/2"):
            bucket.finish_backward()
        bucket.reset()
        bucket.finish_backward()

    def test_reduce_interval_preserves_fifo_empty_slots_and_root_drain(self):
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
                                param.reduce_scatter_output.return_value = output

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
                                self.assertEqual(param.reduce_scatter_output.call_count, int(unit <= index - interval))
                            self.assertEqual(len(ctx.pre_reduce_scatter_params), min(index + 1, interval))
                            self.assertEqual(len(ctx.pre_all_reduce_groups), min(index + 1, interval))
                        scheduler = _new_root_scheduler(states[0])
                        ctx.all_hsdp_schedulers.extend(SimpleNamespace(hsdp_state=state) for state in states[1:])
                        scheduler._finalize_per_param_reductions()
                        scheduler.apply_reduced_gradients()
                        scheduler.apply_reduced_gradients()

                    self.assertFalse(ctx.pre_reduce_scatter_params)
                    self.assertFalse(ctx.pre_all_reduce_groups)
                    self.assertFalse(ctx.pending_all_reduce_groups)
                    for unit, param in params:
                        param.apply_reduced_grad.assert_called_once()
                        param.all_reduce_source_replicate_grad_inplace.assert_called_once_with(
                            param.reduce_scatter_output.return_value, torch.distributed.ReduceOp.SUM
                        )
                        torch.testing.assert_close(
                            param.apply_reduced_grad.call_args.args[0], torch.full((2,), (unit + 1) * 3.0 * replicas)
                        )
                        self.assertIsNone(param.reduce_partial_output)

    def test_mixed_tree_reductions_share_unit_order(self):
        """Feature: Selective FSDP communication fusion.

        Description: Run instrumented reductions for fused, per-parameter, and mixed trees.
        Expectation: Each wait depth preserves the corresponding FIFO completion order.
        """
        expected = {
            0: ["r0", "w0", "a0", "r1", "w1", "a1", "r2", "w2", "a2"],
            1: ["r0", "w0", "r1", "a0", "w1", "r2", "a1", "w2", "a2"],
            2: ["r0", "r1", "w0", "r2", "a0", "w1", "a1", "w2", "a2"],
            8: ["r0", "r1", "r2", "w0", "a0", "w1", "a1", "w2", "a2"],
        }
        for fusion in ((False, False, False), (True, True, True), (True, False, True), (False, True, False)):
            for depth, events in expected.items():
                with self.subTest(fusion=fusion, depth=depth):
                    self._assert_reduction_order(fusion, depth, events)

    def test_reused_unit_waits_only_through_its_fifo_position(self):
        """Wait through unit 1, keeping all replica reductions asynchronous until root finalization."""
        for fusion in ((False, True, False), (True, False, True)):
            for depth in (0, 1, 3):
                with self.subTest(fusion=fusion, depth=depth):
                    self._assert_reduction_order(fusion, depth, None, visits=2)

    def test_unused_forward_finalizes_deferred_all_reduce(self):
        """Two contributions from three forward visits must still reduce once at root."""
        for fusion in ((False, True, False), (True, False, True)):
            with self.subTest(fusion=fusion):
                self._assert_reduction_order(fusion, 3, None, visits=3)

    def test_reused_unit_consumes_direct_rs_once(self):
        """A completed direct RS must never cause later units to be drained."""
        for depth in (1, 3):
            ctx = HSDPSchedulerContext()
            ctx.reduce_interval = depth
            first, second = [
                _new_state([_FakeHSDPParam(dp_size=1, unsharded_grad=torch.ones(4))]) for _ in range(2)
            ]
            for state in (first, second):
                state.scheduler_ctx = ctx
                state.post_backward()
            first.finish_pending_reduce_scatter()
            first.finish_pending_reduce_scatter()
            first.hsdp_params[0].apply_reduced_grad.assert_called_once()
            second.hsdp_params[0].reduce_scatter_output.assert_not_called()
            self.assertEqual(len(ctx.pre_reduce_scatter_params), 1)

    def test_reused_empty_unit_does_not_drain_unrelated_work(self):
        """An empty entry counts toward depth without creating any reuse dependency."""
        active = _new_state([_FakeHSDPParam(dp_size=1, unsharded_grad=torch.ones(4))])
        empty = _new_state([_FakeHSDPParam(requires_grad=False)])
        empty.scheduler_ctx = active.scheduler_ctx
        active.scheduler_ctx.reduce_interval = 3
        active.post_backward()
        empty.post_backward()
        empty.finish_pending_reduce_scatter()
        self.assertEqual(len(active.scheduler_ctx.pre_reduce_scatter_params), 2)
        active.hsdp_params[0].reduce_scatter_output.assert_not_called()
        self.assertIsNone(empty.pending_rs_entry)
        self.assertIs(active.pending_rs_entry, active.scheduler_ctx.pre_reduce_scatter_params[0])
        active.remaining_backward_calls = 1
        active.reset_iter_state()
        self.assertIsNone(active.pending_rs_entry)
        self.assertEqual(active.remaining_backward_calls, 0)

    def test_reused_unit_finishes_before_backward_unshard(self):
        """The previous contribution must be applied before the new backward starts."""
        state = _new_state([_FakeHSDPParam(dp_size=1, unsharded_grad=torch.ones(4))])
        state.module_name = "shared"
        scheduler = _new_root_scheduler(state)
        scheduler.backward_prefetch_cells = []
        scheduler.reshard_after_forward = True
        state.set_all_gather_phase = MagicMock()
        events = []
        state.unshard = lambda: events.append("unshard")
        state.hsdp_params[0].apply_reduced_grad.side_effect = lambda grad: events.append("apply")
        state.post_backward()
        scheduler._hsdp_backward_pre_hook(None, None)
        self.assertEqual(events, ["apply", "unshard"])
        self.assertIsNone(state.pending_rs_entry)

    def test_gradient_handoff_accepts_completed_direct_rs(self):
        """A previous submission with a released slot cannot conflict with a new gradient."""
        param = _FakeHSDPParam(dp_size=1, unsharded_grad=torch.ones(4))
        state = _new_state([param])
        state.scheduler_ctx.reduce_interval = 0
        state.post_backward()
        state.post_backward()
        self.assertEqual(param.apply_reduced_grad.call_count, 2)

    def test_gradient_handoff_rejects_an_unconsumed_submission(self):
        """A missing pre-hook must fail before consuming fresh gradients."""
        param = _FakeHSDPParam(dp_size=1, unsharded_grad=torch.ones(4))
        state = _new_state([param])
        state.module_name = "reused"
        state.post_backward()
        param.reduce_scatter_comm_ctx.reduce_scatter_output = torch.ones(2)
        param.unsharded_param.grad = torch.ones(4)
        with self.assertRaisesRegex(RuntimeError, "previous reduction"):
            state.post_backward()
        param.accumulate_unsharded_grad_if_needed.assert_called_once()
        param.reduce_scatter_output.assert_not_called()

    def _record_forward_visits(self, state, visits):
        """Count the real forward calls and exclude activation replay."""
        context = state.scheduler_ctx
        shared = object.__new__(HSDPSchedulerV2)
        shared.scheduler_ctx = context
        shared.hsdp_state = state
        shared.scheduler_state = None
        shared.lazy_init = MagicMock()
        shared.reshard_after_forward = True
        shared.forward_prefetch_cells = []
        shared.mp_policy = SimpleNamespace(cast_forward_inputs=False)
        state.module_name = "shared"
        state.set_all_gather_phase = MagicMock()
        state.unshard = MagicMock()
        for _ in range(visits):
            shared._hsdp_forward_pre_hook(None, (), {})
        with patch("hyper_parallel.core.fully_shard.hsdp_scheduler.is_recomputing", return_value=True):
            shared._hsdp_forward_pre_hook(None, (), {})
        self.assertEqual(state.remaining_backward_calls, visits)

    def _assert_reduction_order(self, fusion, depth, expected, visits=1):
        """Feed real fused and per-parameter adapters with instrumented collectives."""
        timeline = []
        context = HSDPSchedulerContext()
        context.reduce_interval = depth
        states = []
        for index, fused in enumerate(fusion):
            param = _FakeHSDPParam(unsharded_grad=torch.ones(4))
            param.mesh_info.shard_process_group = _FakeGroup()
            param.mesh_info.shard_process_group.unit = index
            param.mesh_info.replicate_process_group.unit = index
            param.hsdp_placement = Shard(0)
            param.get_source_replicate_process_group = lambda: None

            def _issue_rs(*, reduce_op, output_buffer, unit=index, current=param):
                self.assertEqual(reduce_op, torch.distributed.ReduceOp.SUM)
                timeline.append(f"r{unit}")
                output_buffer.fill_(1)

                def _wait():
                    timeline.append(f"w{unit}")
                    return output_buffer

                current.reduce_scatter_output.side_effect = _wait

            param.reduce_scatter_grad.side_effect = _issue_rs
            param.apply_reduced_grad.side_effect = lambda grad, unit=index: timeline.append(f"p{unit}")
            state = _new_state([param], comm_fusion=fused)
            state.reduce_op_type = torch.distributed.ReduceOp.SUM
            state.scheduler_ctx = context
            if fused:
                state.param_group = HSDPParamGroup([param])
            states.append(state)

        def _reduce_scatter(*, output, group, **kwargs):
            self.assertTrue(kwargs["async_op"])
            timeline.append(f"r{group.unit}")

            def _complete():
                output.fill_(1)
                timeline.append(f"w{group.unit}")

            return SimpleNamespace(wait=_complete)

        def _all_reduce(output, *, group, **kwargs):
            self.assertTrue(kwargs["async_op"])
            torch.testing.assert_close(output[:2], torch.ones(2) * (2 if visits > 1 and group.unit == 1 else 1))
            timeline.append(f"a{group.unit}")
            return SimpleNamespace(wait=lambda: timeline.append(f"v{group.unit}"))

        scheduler = _new_root_scheduler(states[0])
        context.all_hsdp_schedulers.extend(SimpleNamespace(hsdp_state=state) for state in states[1:])
        with patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor", _reduce_scatter), \
                patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce", _all_reduce):
            if visits > 1:
                self._record_forward_visits(states[1], visits)
            for state in states:
                state.post_backward()
            if visits > 1:
                self.assertEqual(states[1].remaining_backward_calls, visits - 1)
                self.assertIsNotNone(states[1].pending_rs_entry)
                states[1].finish_pending_reduce_scatter()
                self.assertIsNone(states[1].pending_rs_entry)
                self.assertFalse([e for e in timeline if e[0] in "vp"])
                self.assertEqual([e for e in timeline if e[0] == "w"],
                                 ["w0", "w1"] if depth else ["w0", "w1", "w2"])
                self.assertEqual(len(context.pre_reduce_scatter_params), int(depth > 0))
                # Submit a second contribution before any replica reduction is waited.
                reused = states[1].hsdp_params[0]
                reused.unsharded_param.grad = torch.ones(4)
                reused.unsharded_grad_data = reused.unsharded_param.grad
                states[1].post_backward()
                self.assertFalse([e for e in timeline if e[0] in "vp"])
                if visits == 2 and depth == 0:
                    self.assertIn("a1", timeline)
                self.assertEqual(timeline.count("r1"), 2)
                scheduler._finalize_gradients()
                self.assertEqual([e for e in timeline if e.startswith("a")], ["a0", "a2", "a1"])
                self.assertEqual(timeline[-6:], ["v0", "v2", "v1", "p0", "p1", "p2"])
                for state in states:
                    self.assertEqual(state.remaining_backward_calls, 0)
                    self.assertIsNone(state.pending_rs_entry)
                self.assertFalse(context.deferred_all_reduces)
                reused.apply_reduced_grad.assert_called_once()
                torch.testing.assert_close(reused.apply_reduced_grad.call_args.args[0], torch.full((2,), 2.0))
                self.assertFalse(context.pending_all_reduce_groups)
                return
            scheduler._finalize_gradients()

        self.assertEqual(timeline, expected + ["v0", "v1", "v2", "p0", "p1", "p2"])
        self.assertFalse(context.pre_reduce_scatter_params)
        self.assertFalse(context.pending_all_reduce_groups)

    def test_post_backward_for_comm_fusion_drains_context_and_launches_param_group(self):
        """Comm-fusion post-backward should drain prior groups before launching this group."""
        replicate = _FakeHSDPParam(unsharded_grad=torch.ones(2), shard_size=1)
        param_group = SimpleNamespace(foreach_reducescatter=MagicMock())
        state = _new_state([replicate], comm_fusion=True)
        state.param_group = param_group
        previous_all_reduce = SimpleNamespace(wait_all_reduce_and_save_grad=MagicMock())
        previous_reduce_scatter = SimpleNamespace(wait_reduce_scatter_and_issue_all_reduce=MagicMock())
        comm_ctx = SimpleNamespace(
            all_reduce_param_group=previous_all_reduce,
            pre_param_group=previous_reduce_scatter,
        )
        state.scheduler_ctx.param_group_comm_ctx = comm_ctx

        HSDPStateV2.post_backward_for_comm_fusion(state)

        previous_all_reduce.wait_all_reduce_and_save_grad.assert_called_once()
        previous_reduce_scatter.wait_reduce_scatter_and_issue_all_reduce.assert_called_once()
        param_group.foreach_reducescatter.assert_called_once_with(
            reduce_scatter_reduce_op=torch.distributed.ReduceOp.AVG
        )
        replicate.reduce_scatter_grad.assert_not_called()
        replicate.all_reduce_grad.assert_not_called()
        self.assertIsNone(comm_ctx.all_reduce_param_group)
        self.assertIsNone(comm_ctx.pre_param_group)

    def test_root_comm_fusion_drain_finalizes_last_replicate_param(self):
        """Root backward should apply the replicate result saved by the parameter group."""
        reduced_grad = torch.ones(2)
        param = _FakeHSDPParam(shard_size=1)
        param.all_reduce_comm_ctx.all_reduce_output = reduced_grad
        state = _new_state([param], comm_fusion=True)
        scheduler = _new_root_scheduler(state)
        scheduler._finalize_comm_fusion_reductions()
        scheduler.apply_reduced_gradients()

        param.all_reduce_source_replicate_grad_inplace.assert_not_called()
        param.apply_reduced_grad.assert_called_once_with(reduced_grad)

    def test_per_param_root_uses_fresh_reduced_grad_instead_of_existing_grad(self):
        """The per-parameter root path must not TP-reduce an optimizer gradient again."""
        existing_grad = torch.full((2,), 10.0)
        reduced_grad = torch.tensor([1.0, 2.0])
        param = _FakeHSDPParam(grad=existing_grad)
        param.all_reduce_comm_ctx.all_reduce_output = reduced_grad
        state = _new_state([param], comm_fusion=False)
        state._wait_prev_reduce_scatter = MagicMock(return_value=[])
        state._wait_prev_reduce_scatter_without_all_reduce = MagicMock()
        state.issue_prev_fused_all_reduce = MagicMock()
        scheduler = _new_root_scheduler(state)

        with patch.object(state, "wait_and_split_all_reduce_work_groups"):
            scheduler._finalize_per_param_reductions()
            scheduler.apply_reduced_gradients()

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
        state.scheduler_ctx.pre_reduce_scatter_params.append([param])
        state.scheduler_ctx.pre_all_reduce_groups.append([])
        scheduler = _new_root_scheduler(state)

        scheduler.apply_reduced_gradients()
        scheduler.apply_reduced_gradients()

        param.apply_reduced_grad.assert_called_once_with(completed_gradient)
        param.clear_reduce_scatter_output.assert_not_called()
        self.assertIs(param.reduce_scatter_comm_ctx.reduce_scatter_output, queued_gradient)

    def test_pending_launch_reuses_replica_reduce_scatter_queue(self):
        """
        Feature: Pending replica reduction
        Description: Launch a queued group with no direct ReduceScatter parameters.
        Expectation: The completed group launches once and the next group remains queued.
        """
        param = _FakeHSDPParam(dp_size=2, unsharded_grad=torch.ones(2))
        state = _new_state([param])
        scheduler = _new_root_scheduler(state)
        completed_group = MagicMock(spec=AllReduceParamGroup)
        completed_group.defer_all_reduce = False
        completed_group.deferred_bucket = None
        completed_group.hsdp_params = [param]
        context = state.scheduler_ctx
        context.pre_reduce_scatter_params.append([])
        context.pre_all_reduce_groups.append([completed_group])

        scheduler.launch_pending_reduce_scatter()

        completed_group.issue_async_allreduce.assert_called_once_with()
        param.reduce_scatter_grad.assert_called_once()
        self.assertEqual(list(context.pre_reduce_scatter_params), [[]])
        self.assertEqual(len(context.pre_all_reduce_groups), 1)
        self.assertEqual([group.hsdp_params for group in context.pre_all_reduce_groups[0]], [[param]])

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
            return reduced_grad

        def launch_tp_reduce(grad, reduce_op):
            self.assertIs(grad, reduced_grad)
            self.assertEqual(reduce_op, torch.distributed.ReduceOp.SUM)
            events.append("tp_reduce")

        def apply_reduced_grad(grad):
            self.assertIsNone(param.reduce_scatter_comm_ctx.reduce_scatter_handle)
            self.assertIs(grad, reduced_grad)
            events.append("apply")
            return False

        param.reduce_scatter_output.side_effect = wait_reduce_scatter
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
            fused_root_state.scheduler_ctx.pre_reduce_scatter_params.append([param])
            fused_root_state.scheduler_ctx.pre_all_reduce_groups.append([])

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

        pre_group = SimpleNamespace()
        work_group = SimpleNamespace()
        state.scheduler_ctx.pre_reduce_scatter_params.append([param])
        state.scheduler_ctx.pre_all_reduce_params.append(param)
        state.scheduler_ctx.pre_all_reduce_groups.append([pre_group])
        state.scheduler_ctx.pending_all_reduce_groups.append(work_group)

        state.reset_iter_state()

        state.param_group.reset_iter_state.assert_called_once_with()
        self.assertFalse(state.scheduler_ctx.pre_reduce_scatter_params)
        self.assertEqual(state.scheduler_ctx.pre_all_reduce_params, [])
        self.assertFalse(state.scheduler_ctx.pre_all_reduce_groups)
        self.assertEqual(state.scheduler_ctx.pending_all_reduce_groups, [])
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

        current_state.scheduler_ctx.pre_reduce_scatter_params.append([current_param])
        current_state.scheduler_ctx.pre_all_reduce_params.append(current_param)
        other_state.scheduler_ctx.pre_reduce_scatter_params.append([other_param])
        other_state.scheduler_ctx.pre_all_reduce_params.append(other_param)

        current_state.reset_iter_state()

        self.assertFalse(current_state.scheduler_ctx.pre_reduce_scatter_params)
        self.assertEqual(current_state.scheduler_ctx.pre_all_reduce_params, [])
        self.assertEqual(list(other_state.scheduler_ctx.pre_reduce_scatter_params), [[other_param]])
        self.assertEqual(other_state.scheduler_ctx.pre_all_reduce_params, [other_param])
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
        comm_ctx = scheduler.scheduler_ctx.param_group_comm_ctx
        comm_ctx.pre_param_group = object()
        comm_ctx.all_reduce_param_group = object()
        comm_ctx.comm_handle = object()
        scheduler.scheduler_ctx.root_bp_state = True
        scheduler.scheduler_ctx.post_backward_final_callback_queued = True

        scheduler.reset_iter_state()

        self.assertFalse(scheduler.scheduler_ctx.root_bp_state)
        self.assertFalse(scheduler.scheduler_ctx.post_backward_final_callback_queued)
        self.assertIsNone(scheduler.scheduler_state)
        self.assertEqual(scheduler._fsdp_group_post_pending, set())
        self.assertEqual(scheduler.forward_prefetch_cells, ["prefetch"])
        self.assertIsNone(scheduler._backup_forward_fetch)
        self.assertIsNone(comm_ctx.pre_param_group)
        self.assertIsNone(comm_ctx.all_reduce_param_group)
        self.assertIsNone(comm_ctx.comm_handle)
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

        state.issue_reduce_scatter_for_current_module()

        param.reduce_scatter_grad.assert_called_once_with(
            reduce_op=state.reduce_op_type,
            output_buffer=ANY,
        )
        self.assertEqual(list(state.scheduler_ctx.pre_reduce_scatter_params), [[]])
        (group,) = list(state.scheduler_ctx.pre_all_reduce_groups)[0]
        self.assertIs(group.hsdp_params[0], param)


if __name__ == "__main__":
    unittest.main()
