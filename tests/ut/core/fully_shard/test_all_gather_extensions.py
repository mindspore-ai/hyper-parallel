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
"""Real payload/storage lifecycles with CPU tensors and mocked collectives."""
import gc
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from hyper_parallel.components.modules.moe.grouped_experts.ep.moonep_grouped_experts import MoonEPGroupedExperts
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.core.fully_shard._fsdp_collectives import (
    copy_out_all_gather,
    launch_all_gather,
    wait_all_gather,
)
from hyper_parallel.core.fully_shard.hsdp_param import AllGatherCommCtx, HSDPParamV2, ParameterHookMigrator
from hyper_parallel.core.fully_shard.hsdp_scheduler import HSDPSchedulerV2, _resolve_module_hook
from hyper_parallel.core.fully_shard.hsdp_state import HSDPStateV2
from hyper_parallel.core.fully_shard.hsdp_utils import ParamModuleInfo, ShardedState
from hyper_parallel.core.fully_shard.param_group import AllGatherBucket, HSDPParamGroup
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy, FSDPMeshInfo


from tests.common.mark_utils import arg_mark

class _PayloadTensor(torch.Tensor):
    """A small format with odd byte offsets, opaque metadata and dynamic payload count."""

    payload_count = 2
    calls = []
    post_outputs = ()

    @staticmethod
    def __new__(cls, value):
        return torch.Tensor._make_subclass(cls, value, False)

    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        metadata = object()
        type(self).calls.append(('pre', self, metadata, tuple(outer_size), module))
        data = self.as_subclass(torch.Tensor).to(torch.uint8)
        scale = torch.tensor([[float('nan'), -0.0]], dtype=torch.float32)
        payloads = (data, scale)
        if self.payload_count == 4:
            payloads += (data + 1, scale.clone())
        return payloads, metadata

    def fsdp_post_all_gather(self, outputs, metadata, param_dtype, *, out=None):
        type(self).calls.append(('post', self, metadata, out))
        type(self).post_outputs = tuple(value.clone() for value in outputs)
        value = outputs[0].to(param_dtype)
        if out is None:
            return value, (value, *outputs)
        with torch.no_grad(), torch.autograd._unsafe_preserve_version_counter(out):
            out.copy_(value)
        # Torch ignores this result; it must not become a new Parameter or inner registration.
        return object()


def _parameter(local=None, *, world=2, module=None):
    """Supply real parameter storage while isolating mesh/group initialization."""
    local = _PayloadTensor(torch.tensor([[1.0, 2.0, 3.0]])) if local is None else local
    module = torch.nn.Module() if module is None else module
    module.weight = torch.nn.Parameter(local)
    param = HSDPParamV2.__new__(HSDPParamV2)
    param._module_info = ParamModuleInfo(module, 'weight')
    param._orig_size = torch.Size((world, 3))
    param._contiguous_orig_stride = (3, 1)
    param._sharded_local_tensor = module.weight
    param._sharded_param_data = local.as_subclass(torch.Tensor).reshape(-1)
    param._mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    param._src_parameter_id = id(module.weight)
    param._param_fqn = None
    param.device = torch.device('cpu')
    param.shard_world_size, param.shard_rank = world, 0
    param.hsdp_placement = Shard(0)
    param.sharded_size = param.padded_sharded_param_size = torch.Size((1, 3))
    param.sharded_param = module.weight
    param.sharded_state = ShardedState.SHARDED
    param.source_shard_info = None
    param._parameter_hook_migrator = ParameterHookMigrator()
    param.orig_dtype = param.param_dtype = param.reduce_dtype = None
    param.offload_to_cpu = param.pin_memory = False
    param.unsharded_param_buffers = []
    param._unsharded_inner_tensors = []
    param._extension_inputs = param._extension_local = param._extension_packet = None
    param.allgather_comm_ctx = AllGatherCommCtx()
    group = SimpleNamespace(size=lambda: world, rank=lambda: 0)
    param.mesh_info = SimpleNamespace(mesh=SimpleNamespace(ndim=1), shard_mesh_dim=0, shard_process_group=group)
    param._init_extensions(param._sharded_local_tensor)
    return module, param


def _gather(output, local, *, group=None, async_op=False):
    world = output.numel() // local.numel()
    for row in output.view(world, -1):
        row.copy_(local)
    return Mock(wait=Mock()) if async_op else None


def real_parameter(local=None):
    """Use real shard/DTensor/Parameter construction and an uninitialized CPU mesh."""
    module = torch.nn.Module()
    local = _PayloadTensor(torch.arange(6.0).view(2, 3)) if local is None else local
    module.weight = torch.nn.Parameter(local)
    info = object.__new__(FSDPMeshInfo)
    with patch('hyper_parallel.core.dtensor.device_mesh.dist.get_rank', return_value=0):
        info.mesh = DeviceMesh('cpu', [0], mesh_dim_names=('fsdp',), _init_backend=False)
    info.shard_mesh_dim, info.replicate_mesh_dim = 0, None
    info.shard_mesh_rank, info.shard_mesh_size, info.shard_process_group = 0, 1, None
    param = HSDPParamV2(
        module.weight,
        ParamModuleInfo(module, 'weight', [], []),
        info,
        mp_policy=MixedPrecisionPolicy(),
        device=torch.device('cpu'),
    )
    return module, param


def bound_state(module, param):
    """Install only real state request methods; scheduler is a weakref-able owner."""
    state = HSDPStateV2.__new__(HSDPStateV2)
    state.hsdp_params, state.param_group = [param], None
    state.is_shard, state._all_gather_started, state._prefetch_pending = True, False, False
    state._unshard_event, state.all_gather_extension = None, None
    state._module_post_unshard_hook = None
    state.comm_fusion_policy = SimpleNamespace(enable_comm_fusion=False)
    state.module_name, state.cell, state.device = None, module, torch.device('cpu')

    class Owner:
        pass

    owner = Owner()
    owner.hsdp_state, owner.reshard_after_forward = state, True
    param._owning_scheduler_ref = state._owning_scheduler_ref = weakref.ref(owner)
    return owner, state


class TestAllGatherExtensions(unittest.TestCase):
    """Verify representation bytes, first/reuse post, ownership and error boundaries."""

    def setUp(self):
        _PayloadTensor.calls = []
        _PayloadTensor.payload_count = 2

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_plain_parameter_rebase_releases_original_shard_storage(self):
        """Feature: Optional parameter all-gather extensions.
        Description: Zero-copy fusion rebinds an ordinary parameter to the fused shard.
        Expectation: No extension cache retains its obsolete storage; values stay exact.
        """
        _, param = real_parameter(torch.arange(6.0).view(2, 3))
        previous_storage = StorageWeakRef(param._sharded_param_data.untyped_storage())
        bucket = AllGatherBucket([param], None, 0, 1, torch.float32, None)
        bucket.init_flat_param_buffer(torch.device("cpu"))
        gc.collect()
        self.assertTrue(previous_storage.expired())
        self.assertTrue(torch.equal(param.sharded_param._local_tensor, torch.arange(6.0).view(2, 3)))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_module_pre_gather_honors_custom_no_cast_over_global_policy(self):
        """Feature: Module all-gather dtype facts.
        Description: Override a global BF16 policy with FP32 or no cast for an FP32 shard.
        Expectation: Physical payloads and reconstructed values retain their original FP32 precision.
        """
        class DenseProvider(torch.nn.Module):
            fsdp_all_gather_hook_params = ("weight",)
            fsdp_pre_all_gather = MoonEPGroupedExperts.fsdp_pre_all_gather
            fsdp_post_all_gather = MoonEPGroupedExperts.fsdp_post_all_gather

        for override in (torch.float32, None):
            with self.subTest(param_dtype=override):
                values = torch.tensor([[1.001, 2.003, 3.007]])
                module, param = _parameter(values, module=DenseProvider())
                param._mp_policy = MixedPrecisionPolicy(
                    param_dtype=torch.bfloat16,
                    custom_params={module.weight: {"param_dtype": override}},
                )
                with patch(
                    "hyper_parallel.core.fully_shard._fsdp_collectives.dist.all_gather_into_tensor",
                    side_effect=_gather,
                ):
                    param.unshard()
                    self.assertEqual(param._extension_inputs[0].dtype, torch.float32)
                    param.wait_for_unshard()
                self.assertEqual(module.weight.dtype, torch.float32)
                self.assertTrue(torch.equal(module.weight, values.expand(2, 3)))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_real_constructor_reset_refreshes_dtype_and_same_storage_receiver(self):
        """Feature: FSDP all-gather hook lifecycle.
        Description: Reset uses the actual N-D Tensor even when a replacement shares its storage.
        Expectation: The asserted numerical, ordering, ownership and admission contracts hold.
        """
        module, param = real_parameter()
        # Manual reset before first forward refreshes static dtype facts.
        module.to(dtype=torch.float64)
        param.reset_sharded_param()
        self.assertEqual(param.orig_dtype, torch.float64)
        param.unshard()
        param.wait_for_unshard()
        self.assertEqual(module.weight.dtype, torch.float64)
        param.to_sharded()
        module.to(dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, 'dtype requires rebuilding'):
            param.reset_sharded_param()
        # Stable representation dtype may remain unchanged across local storage resets.
        module, param = real_parameter()

        class Replacement(_PayloadTensor):
            pass

        old = param._sharded_local_tensor
        module.weight = torch.nn.Parameter(old.as_subclass(Replacement))
        self.assertEqual(old.untyped_storage().data_ptr(), module.weight.untyped_storage().data_ptr())
        param.reset_sharded_param()
        self.assertIsInstance(param._sharded_local_tensor, Replacement)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_reset_retires_the_whole_owned_request_and_allows_another(self):
        """Feature: FSDP all-gather hook lifecycle.
        Description: Reset cannot leave the unit's started flag pointing at discarded metadata.
        Expectation: The asserted numerical, ordering, ownership and admission contracts hold.
        """
        module, param = real_parameter()
        owner, state = bound_state(module, param)
        state.unshard(async_op=True)
        param.reset_sharded_param()
        self.assertFalse(state._all_gather_started)
        self.assertIsNone(param._extension_packet)
        state.unshard()
        self.assertFalse(state.is_shard)
        self.assertIs(owner.hsdp_state, state)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_duplicate_submission_and_failed_unit_wait_preserve_ownership(self):
        """Feature: FSDP all-gather hook lifecycle.
        Description: An in-flight parameter request is idempotent; a failed wait remains pending.
        Expectation: The asserted numerical, ordering, ownership and admission contracts hold.
        """
        module, param = _parameter()
        with patch(
            'hyper_parallel.core.fully_shard._fsdp_collectives.dist.all_gather_into_tensor', side_effect=_gather
        ) as gather:
            param.unshard(async_op=True)
            packet = param._extension_packet
            param.unshard(async_op=True)
            self.assertEqual(gather.call_count, 1)
            self.assertIs(param._extension_packet, packet)
            owner, state = bound_state(module, param)
            state._all_gather_started = state._prefetch_pending = True
            packet.handle.wait.side_effect = RuntimeError('wait failed')
            with self.assertRaisesRegex(RuntimeError, 'wait failed'):
                state.wait_for_unshard()
            self.assertTrue(state._all_gather_started)
            self.assertTrue(state._prefetch_pending)
            self.assertIs(param._extension_packet, packet)
            packet.handle.wait.side_effect = None
            state.wait_for_unshard()
            self.assertFalse(state._prefetch_pending)
            self.assertIs(owner.hsdp_state, state)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_forward_only_prefetch_is_discarded_before_backward_phase(self):
        """Feature: FSDP all-gather hook lifecycle.
        Description: Both in-flight and completed unconsumed F requests refresh their B metadata.
        Expectation: The asserted numerical, ordering, ownership and admission contracts hold.
        """
        for complete in (False, True):
            with self.subTest(complete=complete):
                _PayloadTensor.calls = []
                module, param = real_parameter()
                owner, state = bound_state(module, param)
                state.unshard(async_op=True, phase='forward')
                if complete:
                    state.wait_for_unshard()
                state.unshard(phase='backward')
                self.assertFalse(state.is_shard)
                self.assertEqual(param._representation_phase, 'backward')
                self.assertEqual(sum(call[0] == 'pre' for call in _PayloadTensor.calls), 2)
                self.assertEqual(sum(call[0] == 'post' for call in _PayloadTensor.calls), 2 if complete else 1)
                self.assertIs(owner.hsdp_state, state)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_first_request_abort_drops_references_without_waiting_or_posting(self):
        """Feature: FSDP all-gather hook lifecycle.
        Description: The device-abort cleanup also works before any stable parameter exists.
        Expectation: The asserted numerical, ordering, ownership and admission contracts hold.
        """
        module, param = real_parameter()
        owner, state = bound_state(module, param)
        state.scheduler_ctx = SimpleNamespace(
            pre_reduce_scatter_params=[],
            pre_all_reduce_params=[],
            pre_all_reduce_groups=[],
            pending_all_reduce_groups=[],
        )
        state.unshard(async_op=True)
        packet = param._extension_packet
        failed = Mock(wait=Mock(side_effect=RuntimeError('aborted collective')))
        packet.handle = failed
        self.assertFalse(hasattr(param, '_unsharded_param'))
        state.reset_iter_state()
        failed.wait.assert_not_called()
        self.assertIsNone(param._extension_packet)
        self.assertIsNone(param._extension_inputs)
        self.assertIsNone(param._extensions_data.all_gather_metadata)
        self.assertFalse(state._all_gather_started)
        self.assertFalse(state._prefetch_pending)
        self.assertFalse(any(call[0] == 'post' for call in _PayloadTensor.calls))
        self.assertIs(owner.hsdp_state, state)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_selected_module_pair_overrides_tensor_pair_and_preserves_out_version(self):
        """Feature: FSDP all-gather hook lifecycle.
        Description: The selected module receives the actual local; core never calls a second Tensor pair.
        Expectation: The asserted numerical, ordering, ownership and admission contracts hold.
        """
        class UnexpectedTensor(_PayloadTensor):
            def fsdp_pre_all_gather(self, mesh):
                raise AssertionError('Tensor pair must not run')

            def fsdp_post_all_gather(self, outputs, metadata, param_dtype, *, out=None):
                raise AssertionError('Tensor pair must not run')

        class Provider(MoonEPGroupedExperts):
            fsdp_all_gather_hook_params = ('weight',)

            def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy, *,
                                   param_name, local_tensor, gather_info):
                self.calls.append((local_tensor, gather_info.phase))
                value = local_tensor.as_subclass(torch.Tensor).to(gather_info.param_dtype)
                return (value,), ('dense', (), tuple(outer_size))

        module = Provider.__new__(Provider)
        torch.nn.Module.__init__(module)
        module.calls = []
        _, param = _parameter(UnexpectedTensor(torch.ones(1, 3)), module=module)
        with patch('hyper_parallel.core.fully_shard._fsdp_collectives.dist.all_gather_into_tensor',
                   side_effect=_gather):
            param.unshard()
            param.wait_for_unshard()
            stable = param.unsharded_param
            stable.grad = torch.ones_like(stable)
            gradient = stable.grad
            version = stable._version
            param.to_sharded()
            param.unshard()
            param.wait_for_unshard()
        self.assertIs(param.unsharded_param, stable)
        self.assertIs(stable.grad, gradient)
        self.assertEqual(stable._version, version)
        self.assertEqual(len(module.calls), 2)
        self.assertTrue(all(value is param._sharded_local_tensor for value, _ in module.calls))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_invalid_module_declarations_and_incomplete_tensor_pairs_fail(self):
        """Feature: All-gather hook admission.
        Description: Supply duplicate or unknown module selections and incomplete Tensor pairs.
        Expectation: Each invalid declaration raises ValueError before a gather starts.
        """
        for names in (('weight', 'weight'), ('unknown',), 'weight'):
            module = torch.nn.Module()
            module.fsdp_all_gather_hook_params = names
            with self.subTest(names=names):
                with self.assertRaisesRegex(ValueError, 'selections'):
                    _parameter(module=module)
        class Incomplete(_PayloadTensor):
            fsdp_post_all_gather = None
        with self.assertRaisesRegex(ValueError, 'both fsdp_pre_all_gather'):
            _parameter(Incomplete(torch.ones(1, 3)))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_single_param_dynamic_payloads_keep_parameter_grad_and_nd_receiver(self):
        """Feature: Tensor all-gather extensions.
        Description: Gather changing physical payloads and reuse the reconstructed parameter.
        Expectation: Parameter, gradient and version identities remain stable; pre receives the ND shard.
        """
        owner, param = _parameter()
        local = param._sharded_local_tensor
        local_bytes = local.untyped_storage().nbytes()
        stable = None
        with patch(
            'hyper_parallel.core.fully_shard._fsdp_collectives.dist.all_gather_into_tensor', side_effect=_gather
        ):
            for count in (2, 4, 2):
                _PayloadTensor.payload_count = count
                param.unshard(async_op=True)
                inputs = param.all_gather_inputs
                self.assertEqual(len(inputs), count)
                self.assertEqual(
                    sum(call[0] == 'pre' for call in _PayloadTensor.calls),
                    sum(call[0] == 'post' for call in _PayloadTensor.calls) + 1,
                )
                param.wait_for_unshard()
                if stable is None:
                    stable = owner.weight
                    stable.grad = torch.ones_like(stable)
                self.assertIs(owner.weight, stable)
                self.assertEqual(len(param.unsharded_param_buffers), count)
                torch.testing.assert_close(
                    owner.weight, torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=torch.bfloat16)
                )
                self.assertTrue(torch.equal(owner.weight.grad, torch.ones_like(stable)))
                pre, post = _PayloadTensor.calls[-2:]
                self.assertIs(pre[1], local)
                self.assertEqual(pre[1].ndim, 2)
                self.assertIs(pre[2], post[2])
                self.assertIsNone(param._extensions_data.all_gather_metadata)
                self.assertFalse(param._extensions_data.all_gather_input_sizes)
                scale = _PayloadTensor.post_outputs[1]
                expected = torch.tensor([[float('nan'), -0.0]]).repeat(2, 1)
                self.assertTrue(torch.equal(scale.view(torch.int32), expected.view(torch.int32)))
                param.to_sharded()
                self.assertEqual(local.untyped_storage().nbytes(), local_bytes)
                self.assertTrue(all(value.untyped_storage().nbytes() == 0 for value in param.unsharded_param_buffers))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_fused_mixed_payloads_use_one_pre_post_per_parameter(self):
        """Feature: Fused extension gathers.
        Description: Pack physical payloads from multiple parameters into one collective.
        Expectation: Each parameter runs pre and post once and reconstructs the expected values.
        """
        owners, params = zip(*[_parameter() for _ in range(2)])
        group = object()
        for param in params:
            param.mesh_info.shard_process_group = group
        fused = HSDPParamGroup(list(params), device=torch.device('cpu'), enable_zero_copy=True)
        with patch(
            'hyper_parallel.core.fully_shard._fsdp_collectives.dist.all_gather_into_tensor', side_effect=_gather
        ) as gather:
            fused.unshard(async_op=True)
            self.assertEqual(gather.call_count, 1)
            self.assertEqual(gather.call_args.args[0].dtype, torch.uint8)
            self.assertEqual(sum(call[0] == 'pre' for call in _PayloadTensor.calls), 2)
            self.assertFalse(fused.all_gather_buckets)
            fused.wait_for_unshard()
        self.assertEqual(sum(call[0] == 'post' for call in _PayloadTensor.calls), 2)
        self.assertFalse(fused._extension_gathers)
        self.assertTrue(all(param.sharded_state == ShardedState.UNSHARDED for param in params))
        self.assertTrue(all(owner.weight.shape == (2, 3) for owner in owners))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_efs1_outputs_do_not_alias_or_free_persistent_shard(self):
        """Feature: Single-rank extension gathers.
        Description: Reconstruct and free an unsharded representation without remote communication.
        Expectation: Output cleanup leaves the persistent local shard allocated and unchanged.
        """
        owner, param = _parameter(world=1)
        local = param._sharded_local_tensor
        expected = local.as_subclass(torch.Tensor).clone()
        with patch('hyper_parallel.core.fully_shard._fsdp_collectives.dist.all_gather_into_tensor') as gather:
            param.unshard()
            param.wait_for_unshard()
        gather.assert_not_called()
        self.assertNotEqual(
            param.unsharded_param_buffers[0].untyped_storage().data_ptr(), local.untyped_storage().data_ptr()
        )
        param.to_sharded()
        torch.testing.assert_close(local.as_subclass(torch.Tensor), expected)
        self.assertIs(owner.weight, param.sharded_param)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_failed_wait_keeps_packet_local_metadata_and_payloads(self):
        """Feature: In-flight gather ownership.
        Description: Inject a collective wait failure while a representation request is pending.
        Expectation: The packet, local receiver, metadata and physical inputs remain owned.
        """
        _, param = _parameter()
        work = Mock()
        work.wait.side_effect = RuntimeError('transport')
        with patch('hyper_parallel.core.fully_shard._fsdp_collectives.dist.all_gather_into_tensor', return_value=work):
            param.unshard(async_op=True)
        packet, inputs, local = param._extension_packet, param._extension_inputs, param._extension_local
        metadata = param._extensions_data.all_gather_metadata
        with self.assertRaisesRegex(RuntimeError, 'transport'):
            param.discard_extension_request()
        self.assertIs(param._extension_packet, packet)
        self.assertIs(param._extension_inputs, inputs)
        self.assertIs(param._extension_local, local)
        self.assertIs(param._extensions_data.all_gather_metadata, metadata)
        work.wait.side_effect = None
        param.discard_extension_request()
        self.assertIsNone(param._extension_packet)
        self.assertEqual([call[0] for call in _PayloadTensor.calls], ['pre'])

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_first_post_must_return_pair_and_failure_retains_metadata(self):
        """Feature: Torch post-all-gather contract.
        Description: Return an invalid value from the first post call.
        Expectation: Validation rejects it and retains request metadata for failure handling.
        """
        _, param = _parameter(world=1)
        param.unshard()
        metadata = param._extensions_data.all_gather_metadata
        with patch.object(_PayloadTensor, 'fsdp_post_all_gather', return_value=torch.ones(1, 3)):
            with self.assertRaisesRegex(ValueError, 'must return'):
                param.wait_for_unshard()
        self.assertIs(param._extensions_data.all_gather_metadata, metadata)
        self.assertIsNotNone(param._extension_packet)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_mixed_byte_copy_handles_three_byte_prefix_and_two_ranks(self):
        """Feature: Mixed-dtype gather packing.
        Description: Put a wider payload after a three-byte prefix in a two-rank wire buffer.
        Expectation: Copy-out preserves data bits without reinterpreting an unaligned byte offset.
        """
        inputs = (torch.tensor([1, 255, 2], dtype=torch.uint8), torch.tensor([float('nan'), -0.0]))
        with patch(
            'hyper_parallel.core.fully_shard._fsdp_collectives.dist.all_gather_into_tensor', side_effect=_gather
        ):
            packet = launch_all_gather(inputs, 2, 0, object(), async_op=True)
            wait_all_gather(packet)
        outputs = [torch.empty(value.numel() * 2, dtype=value.dtype) for value in inputs]
        copy_out_all_gather(packet, outputs)
        self.assertTrue(torch.equal(outputs[0], inputs[0].repeat(2)))
        self.assertTrue(torch.equal(outputs[1].view(torch.int32), inputs[1].repeat(2).view(torch.int32)))


class _ObservedModule(torch.nn.Module):
    fsdp_lifecycle_hooks_enabled = True

    def __init__(self):
        super().__init__()
        self.events = []

    def fsdp_pre_forward(self, state, args, kwargs):
        self.events.append('inputs')

    def fsdp_post_unshard(self, state):
        self.events.append('ready')

    def fsdp_pre_reduce(self, state):
        self.events.append('delivery')


class TestModuleHookDiscovery(unittest.TestCase):
    def _scheduler(self, root, owner=None):
        scheduler = HSDPSchedulerV2.__new__(HSDPSchedulerV2)
        scheduler.modules, scheduler.cell = (root,), root
        param = SimpleNamespace(_module_info=ParamModuleInfo(owner or root, 'weight'))
        scheduler.hsdp_state = SimpleNamespace(hsdp_params=[param], all_gather_extension=None)
        scheduler._module_pre_forward_hook = scheduler._module_pre_reduce_hook = None
        scheduler._pre_reduce_hook = None
        scheduler._discover_module_hooks()
        return scheduler

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_enabled_root_is_discovered_without_application_registration(self):
        """Feature: Module-owned lifecycle hooks.
        Description: Discover an enabled FSDP root provider without explicit application registration.
        Expectation: The scheduler selects the root's hooks and completion provider.
        """
        owner = _ObservedModule()
        scheduler = self._scheduler(owner)
        state = scheduler.hsdp_state
        _resolve_module_hook(scheduler._module_pre_forward_hook)(state, (), {})
        state.is_shard, state._all_gather_started = True, True
        state.wait_for_unshard = lambda: owner.events.append('installed')
        HSDPStateV2.complete_unshard(state)
        self.assertEqual(owner.events, ['inputs', 'installed', 'ready'])
        with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
            scheduler.register_pre_reduce_hook(lambda _: None)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_enabled_child_cannot_be_silently_absorbed_by_parent_unit(self):
        """Feature: Module hook unit ownership.
        Description: Include an enabled child provider in a parent's FSDP unit.
        Expectation: Discovery rejects the ambiguous lifecycle owner.
        """
        with self.assertRaisesRegex(ValueError, 'independent'):
            self._scheduler(torch.nn.Module(), owner=_ObservedModule())
