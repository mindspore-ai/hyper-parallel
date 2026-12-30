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
# ==========================================================================
"""Unit tests for Torch HSDP fused communication buckets."""
# pylint: disable=protected-access
import os
import unittest
from functools import partial
from itertools import product
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch


# pylint: disable=wrong-import-position
import torch
import torch.distributed as dist

from hyper_parallel.core.dtensor.placement_types import RaggedShard, Shard
from hyper_parallel.core.fully_shard.hsdp_param import HSDPParamV2
from hyper_parallel.core.fully_shard.utils import DDPMeshInfo, FSDPMeshInfo, HSDPMeshInfo
from hyper_parallel.core.fully_shard.param_group import (
    AllGatherMetadata,
    AllGatherResult,
    AllReduceParamGroup,
    HSDPParamGroup,
    all_gather_copy_in,
    get_all_gather_metadata,
    reduce_scatter_copy_in,
)
import hyper_parallel as hp
from tests.common.mark_utils import arg_mark
from tests.common.fsdp_mem_tracker import MemTrackerWrapper, observe_fused_sources


class _FakeGroup:
    def __init__(self, size=2, rank=0):
        self._size = size
        self._rank = rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


def _mesh_info(mesh_cls=FSDPMeshInfo, *, shard_group=None, replicate_group=None):
    """Create mesh metadata without constructing a hp.DeviceMesh."""
    shard_group = shard_group or _FakeGroup()
    replicate_group = replicate_group or _FakeGroup(size=1)
    mesh_info = object.__new__(mesh_cls)
    mesh_info.shard_mesh_rank = shard_group.rank()
    mesh_info.shard_mesh_size = shard_group.size()
    mesh_info.shard_process_group = shard_group
    mesh_info.replicate_mesh_rank = replicate_group.rank()
    mesh_info.replicate_mesh_size = replicate_group.size()
    mesh_info.replicate_process_group = replicate_group
    return mesh_info


def _local_param(local_tensor, requires_grad=True):
    """Create the local parameter view consumed by parameter-group tests."""
    sharded_param = SimpleNamespace(
        _local_tensor=local_tensor,
        data=local_tensor,
        grad=None,
        main_grad=None,
        requires_grad=requires_grad,
        device=local_tensor.device,
    )
    sharded_param.requires_grad_ = lambda value=True: setattr(
        sharded_param,
        "requires_grad",
        value,
    )
    return sharded_param


def _fake_param(
    values,
    *,
    dtype=torch.float32,
    param_dtype=None,
    mesh_info=None,
    shard_dim=0,
    requires_grad=True,
):
    """Create the parameter facts consumed by HSDPParamGroup."""
    local_tensor = torch.tensor(values, dtype=dtype)
    communication_tensor = local_tensor.to(param_dtype) if param_dtype is not None else local_tensor.clone()
    sharded_param = _local_param(local_tensor.clone(), requires_grad)
    hsdp_param = MagicMock()
    hsdp_param.mesh_info = mesh_info or _mesh_info()
    hsdp_param.shard_world_size = (
        hsdp_param.mesh_info.shard_mesh_size
        if isinstance(hsdp_param.mesh_info, FSDPMeshInfo)
        else 1
    )
    hsdp_param.replicate_world_size = hsdp_param.mesh_info.replicate_mesh_size
    hsdp_param.all_gather_inputs = [communication_tensor]
    hsdp_param.orig_dtype = dtype
    hsdp_param.param_dtype = param_dtype
    hsdp_param.reduce_dtype = None
    hsdp_param.get_source_replicate_process_group.return_value = None
    hsdp_param.reduce_comm_dtype.side_effect = lambda grad=None: hsdp_param.reduce_dtype or (
        grad.dtype if grad is not None else dtype
    )
    hsdp_param.offload_to_cpu = False
    hsdp_param.uses_fsdp_extension = False
    hsdp_param.apply_grad_on_fp32_main_grad = False
    hsdp_param.sharded_param = sharded_param
    hsdp_param._sharded_param_data = sharded_param._local_tensor.view(-1)
    hsdp_param.sharded_size = sharded_param._local_tensor.size()
    hsdp_param.padded_sharded_param_size = hsdp_param.sharded_size
    hsdp_param.contiguous_sharded_stride = sharded_param._local_tensor.stride()
    hsdp_param.hsdp_placement = Shard(shard_dim)
    hsdp_param._orig_size = torch.Size(sharded_param._local_tensor.shape)
    hsdp_param.unsharded_param_buffers = []

    def init_unsharded_param_buffers(numels, dtypes, world_size, device):
        if not hsdp_param.unsharded_param_buffers:
            hsdp_param.unsharded_param_buffers = [
                torch.empty(numel * world_size, dtype=input_dtype, device=device)
                for numel, input_dtype in zip(numels, dtypes)
            ]

    hsdp_param.init_unsharded_param_buffers.side_effect = init_unsharded_param_buffers
    hsdp_param.alloc_unsharded_param_buffers = MagicMock()
    hsdp_param.init_unsharded_param = MagicMock()
    hsdp_param.to_unsharded = MagicMock()
    hsdp_param.unshard = MagicMock()
    hsdp_param.wait_for_unshard = MagicMock()
    hsdp_param.unsharded_accumulated_grad = None
    hsdp_param.unsharded_accumulated_grad_data = None
    hsdp_param._unsharded_param = SimpleNamespace(grad=None)
    hsdp_param.unsharded_param = hsdp_param._unsharded_param
    hsdp_param.unsharded_grad_data = None
    hsdp_param.reduce_partial_output = None
    hsdp_param.reduce_scatter_comm_ctx = SimpleNamespace(
        reduce_scatter_output=None,
        reduce_scatter_handle=None,
    )
    hsdp_param.all_reduce_comm_ctx = SimpleNamespace(
        all_reduce_output=None,
        all_reduce_handle=None,
    )
    return hsdp_param


def _set_unsharded_grad(hsdp_param, grad):
    hsdp_param.unsharded_param.grad = grad
    hsdp_param.unsharded_grad_data = grad


class TestParamGroupHelpers(unittest.TestCase):
    """Cover copy helpers and metadata validation."""

    def test_memory_observer_distinguishes_source_and_padded_cast_bucket(self):
        """Free the FP32 bucket in both cases and deliberately keep the BF16 source in one."""
        for keep_source in (False, True):
            with self.subTest(keep_source=keep_source):
                param = _fake_param([0, 0])
                param.sharded_param = torch.nn.Parameter(torch.empty(2))
                param._grad = None
                source = torch.ones(3, dtype=torch.bfloat16)
                packed = torch.empty(4, dtype=torch.float32)
                output = torch.empty(2, dtype=torch.float32)
                bucket = SimpleNamespace(hsdp_params=[param], uses_collective=True,
                                         reduce_scatter_input=packed, reduce_scatter_output=output)
                state = SimpleNamespace(hsdp_params=[param],
                                        param_group=SimpleNamespace(reduce_scatter_buckets=[bucket]))
                module = torch.nn.Module()
                module.hsdp_scheduler = SimpleNamespace(hsdp_state=state)
                tracker = MemTrackerWrapper(module, comm_fusion=True)
                with observe_fused_sources([tracker]) as copy_in:
                    copy_in([param], [source], packed, 2)
                tracker._capture_pending()
                param.reduce_scatter_comm_ctx.reduce_scatter_output = output
                bucket.reduce_scatter_input = None
                del packed
                if not keep_source:
                    del source
                tracker.check_pending()
                self.assertEqual(tracker.release_history, [(0 if keep_source else 6, 0, 8)])

    def test_memory_observer_count_shared_outputs_after_all_views(self):
        """A first gradient can retain a bucket shared with a sibling accumulating into an old grad."""
        with patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0):
            mesh = hp.DeviceMesh("cpu", [0], mesh_dim_names=("fsdp",), _init_backend=False)
        for reverse in (False, True):
            for cast_first in (False, True):
                with self.subTest(reverse=reverse, cast_first=cast_first):
                    tracker = MemTrackerWrapper(torch.nn.Module(), comm_fusion=True)
                    params = [_fake_param([0]), _fake_param([0])]
                    new_dtype = torch.bfloat16 if cast_first else torch.float32
                    for param, dtype in zip(params, (torch.float32, new_dtype)):
                        local = torch.ones(1, dtype=dtype)
                        param.sharded_param = torch.nn.Parameter(hp.DTensor.from_local(local, mesh, (hp.Replicate(),)))
                        param._grad = None
                    params[0].apply_grad_on_fp32_main_grad = True
                    params[0].sharded_param.main_grad = hp.DTensor.from_local(torch.ones(1), mesh, (hp.Replicate(),))
                    output = torch.empty(2)
                    for param in reversed(params) if reverse else params:
                        tracker._record(param, output)
                    if cast_first:
                        # A dtype conversion gives the first grad its own storage.
                        params[1].sharded_param.grad = hp.DTensor.from_local(
                            output[1:].bfloat16(), mesh, (hp.Replicate(),)
                        )
                    else:
                        params[1].reduce_scatter_comm_ctx.reduce_scatter_output = output[1:]
                    del output
                    tracker.check_pending()
                    self.assertEqual(tracker.release_history, [(0, 8, 0) if cast_first else (0, 0, 8)])

    def test_get_all_gather_metadata(self):
        param_a = _fake_param([1.0, 2.0])
        param_b = _fake_param([3.0, 4.0, 5.0])

        metadata = get_all_gather_metadata([param_a, param_b])

        self.assertEqual(metadata.inp_split_sizes, [2, 3])
        self.assertEqual(metadata.total_input_numel, 5)
        self.assertEqual(metadata.aligned_input_numel, 128)
        self.assertEqual(metadata.dtype, torch.float32)

    def test_get_all_gather_metadata_rejects_mixed_dtype(self):
        with self.assertRaisesRegex(ValueError, "same dtype"):
            get_all_gather_metadata([
                _fake_param([1.0], dtype=torch.float32),
                _fake_param([1.0], dtype=torch.float16),
            ])

    def test_all_gather_copy_in(self):
        output = torch.empty(8)
        inputs = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]

        local_input, full_output = all_gather_copy_in(inputs, output, [2, 2], 4, rank=1)

        torch.testing.assert_close(local_input, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        self.assertIs(full_output, output)

    def test_reduce_scatter_respects_quantization_block_boundaries(self):
        """Six rows in blocks of two are partitioned as four and two, not three and three."""
        param = SimpleNamespace(hsdp_placement=RaggedShard((6, 2), 2, 2),
                                padded_sharded_param_size=torch.Size((4, 2)))
        grad = torch.arange(12, dtype=torch.bfloat16).reshape(6, 2)
        output = torch.empty(16)
        reduce_scatter_copy_in([param], [grad], output, 2)
        torch.testing.assert_close(output, torch.cat([grad.float().flatten(), torch.zeros(4)]))

    def test_reduce_scatter_batches_padded_dim_zero_gradients(self):
        """A whole-bucket pack widens BF16 gradients and zero-pads each rank row."""
        grads = [torch.arange(10, dtype=torch.bfloat16).reshape(5, 2),
                 torch.arange(3, dtype=torch.bfloat16)]
        params = [SimpleNamespace(hsdp_placement=Shard(0), padded_sharded_param_size=size)
                  for size in (torch.Size((3, 2)), torch.Size((2,)))]
        output = torch.full((256,), float("nan"), dtype=torch.float32)
        with patch.object(torch, "_chunk_cat", wraps=torch._chunk_cat) as chunk_cat:
            reduce_scatter_copy_in(params, grads, output, 2)
        chunk_cat.assert_called_once()
        expected = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1],
                                 [6, 7, 8, 9, 0, 0, 2, 0]], dtype=torch.float32)
        rows = output.view(2, 128)
        torch.testing.assert_close(rows[:, :8], expected)
        torch.testing.assert_close(rows[:, 8:], torch.zeros_like(rows[:, 8:]))

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_reduce_scatter_pack_source_dtypes_and_strides(self) -> None:
        """Feature: Reduce-scatter packing for heterogeneous gradients.
        Description: Pack a strided input and vary the source dtype.
        Expectation: Both fallback cases produce the same padded rank rows.
        """
        first = torch.arange(8, dtype=torch.bfloat16).view(2, 4).t()
        params = [SimpleNamespace(hsdp_placement=Shard(0), padded_sharded_param_size=torch.Size((2, 2))),
                  SimpleNamespace(hsdp_placement=Shard(0), padded_sharded_param_size=torch.Size((2,)))]
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                second = torch.tensor([10, 11, 12], dtype=dtype)
                output = torch.empty(12, dtype=torch.float32)
                with patch.object(torch, "_chunk_cat", wraps=torch._chunk_cat) as chunk_cat:
                    source = first if dtype == first.dtype else first.contiguous()
                    reduce_scatter_copy_in(params, [source, second], output, 2)
                self.assertEqual(chunk_cat.call_count, 2)
                expected = torch.tensor([[0, 4, 1, 5, 10, 11], [2, 6, 3, 7, 12, 0]], dtype=output.dtype)
                torch.testing.assert_close(output.view(2, 6), expected)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_reduce_scatter_rejects_wrong_output_width(self) -> None:
        """Feature: Fused reduce-scatter buffer validation.
        Description: Supply an output smaller than the bucket layout.
        Expectation: Reject the input before ChunkCat can resize its view.
        """
        params = [_fake_param([0, 0]), _fake_param([0, 0])]
        with self.assertRaisesRegex(AssertionError, "expected 4 elements per rank"):
            reduce_scatter_copy_in(params, [torch.ones(4), torch.ones(4)], torch.empty(6), 2)

    def test_reduce_scatter_copy_in_supports_mixed_placements(self):
        """Reduce-scatter packing should support mixed shard dimensions."""
        dim0_grad = torch.arange(8, dtype=torch.float32).view(4, 2)
        dim1_grad = torch.arange(16, dtype=torch.float32).view(4, 4)
        reduce_scatter_input = torch.full((256,), float("nan"))
        params = [
            SimpleNamespace(
                hsdp_placement=Shard(0),
                padded_sharded_param_size=torch.Size((2, 2)),
            ),
            SimpleNamespace(
                hsdp_placement=Shard(1),
                padded_sharded_param_size=torch.Size((4, 2)),
            ),
        ]

        reduce_scatter_copy_in(
            params,
            [dim0_grad, dim1_grad],
            reduce_scatter_input,
            world_size=2,
        )

        packed_rows = reduce_scatter_input.view(2, -1)
        torch.testing.assert_close(packed_rows[:, :4], dim0_grad.view(2, 4))
        expected_dim1 = torch.cat(torch.chunk(dim1_grad, 2, dim=1), dim=0).view(2, 8)
        torch.testing.assert_close(packed_rows[:, 4:12], expected_dim1)
        torch.testing.assert_close(packed_rows[:, 12:], torch.zeros_like(packed_rows[:, 12:]))


class TestAllGatherBuckets(unittest.TestCase):
    """Cover ordered dtype buckets and all-gather buffer ownership."""

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_gather_into_tensor")
    def test_packed_extension_gather_tracks_phase_and_preserves_rank_order(self, gather):
        """Pack bytes separately from dense weights and refresh lengths on each gather."""
        mesh = _mesh_info()
        dense, first, second = [_fake_param([1., 2.], mesh_info=mesh) for _ in range(3)]
        first.uses_fsdp_extension = second.uses_fsdp_extension = True
        group = HSDPParamGroup([first, dense, second], device=torch.device("cpu"), enable_zero_copy=True)

        def collect(output, local, **unused):
            rows = output.view(2, -1)
            rows[0].copy_(local)
            rows[1].copy_(local + 10)
            return MagicMock()

        gather.side_effect = collect
        for phase, size in enumerate((3, 6), start=1):
            first.all_gather_inputs = [torch.arange(size, dtype=torch.uint8)]
            second.all_gather_inputs = [torch.tensor([7, 8], dtype=torch.uint8)]
            # The fake parameter has no extension-aware buffer resize.
            first.unsharded_param_buffers = []
            group.unshard(async_op=True)
            group.unshard(async_op=True)
            self.assertEqual(gather.call_count, 2 * phase)
            group.wait_for_unshard()
            self.assertIsNone(group.all_gather_buckets[0].flat_param_buffer)
            for param in (first, second):
                local = param.all_gather_inputs[0]
                torch.testing.assert_close(param.unsharded_param_buffers[0], torch.cat([local, local + 10]))

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_gather_into_tensor")
    def test_extension_buckets_follow_hook_dtype_and_layout(self, gather):
        """Regroup changing hook inputs once per gather and preserve dense zero-copy storage."""
        mesh = _mesh_info()
        dense = _fake_param([1., 2.], mesh_info=mesh)
        first = _fake_param([[1., 2.], [3., 4.]], mesh_info=mesh, shard_dim=1)
        second = _fake_param([5., 6.], mesh_info=mesh)
        first.uses_fsdp_extension = second.uses_fsdp_extension = True
        group = HSDPParamGroup([first, dense, second], device=torch.device("cpu"), enable_zero_copy=True)

        def collect(output, local, **unused):
            self.assertEqual(local.numel() * local.element_size(), 512)
            rows = output.view(2, -1)
            rows[0].copy_(local)
            rows[1].copy_(local + 10)
            return MagicMock()

        gather.side_effect = collect
        payloads = [(torch.arange(3, dtype=torch.float32), torch.ones(2)),
                    (torch.arange(5, dtype=torch.float16), torch.ones(2, dtype=torch.bfloat16))]
        dense_flat = None
        for phase, (left, right) in enumerate(payloads):
            for param in (first, second):
                param.unsharded_param_buffers = []
            with patch.object(type(first), "all_gather_inputs", new_callable=PropertyMock,
                              create=True, return_value=[left]) as left_hook, \
                    patch.object(type(second), "all_gather_inputs", new_callable=PropertyMock,
                                 create=True, return_value=[right]) as right_hook:
                group.unshard(async_op=True)
                group.unshard(async_op=True)
                group.wait_for_unshard()
                left_hook.assert_called_once_with()
                right_hook.assert_called_once_with()
            self.assertEqual(len(group.all_gather_buckets), 2 + phase)
            self.assertEqual(gather.call_count, 2 + phase)
            gather.reset_mock()
            dense_bucket = next(b for b in group.all_gather_buckets if b.hsdp_params[0] is dense)
            self.assertIsNotNone(dense_bucket.flat_param_buffer)
            if dense_flat is not None:
                self.assertIs(dense_bucket.flat_param_buffer, dense_flat)
            dense_flat = dense_bucket.flat_param_buffer
            for param, local in ((first, left), (second, right)):
                torch.testing.assert_close(param.unsharded_param_buffers[0], torch.cat([local, local + 10]))

    def test_init_all_gather_buckets_groups_by_process_group_and_dtype(self):
        """All-gather buckets should group parameters by process group and dtype."""
        shard_group_a = _FakeGroup()
        shard_group_b = _FakeGroup()
        mesh_info_a = _mesh_info(shard_group=shard_group_a)
        mesh_info_b = _mesh_info(shard_group=shard_group_b)
        param_fp32_a = _fake_param([1.0, 2.0], mesh_info=mesh_info_a)
        param_fp32_b = _fake_param([3.0, 4.0], mesh_info=mesh_info_b)
        param_fp16_a = _fake_param([5.0, 6.0], dtype=torch.float16, mesh_info=mesh_info_a)
        cast_fp32 = _fake_param(
            [7.0, 8.0],
            dtype=torch.float32,
            param_dtype=torch.float16,
            mesh_info=mesh_info_a,
        )
        param_group = HSDPParamGroup(
            [param_fp32_a, param_fp32_b, param_fp16_a, cast_fp32],
            device=torch.device("cpu"),
            enable_zero_copy=True,
        )

        param_group._init_all_gather_buckets()

        self.assertEqual([bucket.dtype for bucket in param_group.all_gather_buckets], [
            torch.float32,
            torch.float32,
            torch.float16,
        ])
        self.assertEqual(
            [bucket.shard_group for bucket in param_group.all_gather_buckets],
            [shard_group_a, shard_group_b, shard_group_a],
        )
        self.assertEqual(param_group.all_gather_buckets[2].hsdp_params, [param_fp16_a, cast_fp32])
        param_group.all_gather_buckets[2].init_flat_param_buffer(param_group.device)
        self.assertIsNone(param_group.all_gather_buckets[2].flat_param_buffer)

    def test_shard_size_one_stays_in_param_group_without_all_gather_bucket(self):
        """Shard-size-one parameters should unshard without an all-gather bucket."""
        replicate_group = _FakeGroup(size=2)
        hsdp_param = _fake_param(
            [1.0, 2.0],
            mesh_info=_mesh_info(DDPMeshInfo, replicate_group=replicate_group),
        )
        param_group = HSDPParamGroup([hsdp_param], device=torch.device("cpu"))

        param_group.foreach_all_gather(async_op=True)
        param_group.wait_for_unshard()

        self.assertEqual(param_group.all_gather_buckets, [])
        hsdp_param.unshard.assert_called_once_with(True)
        hsdp_param.wait_for_unshard.assert_called_once_with()

    def test_flat_param_buffer_rebases_homogeneous_storage(self):
        """Zero-copy all-gather should rebase homogeneous parameter storage."""
        mesh_info = _mesh_info()
        param_a = _fake_param([1.0, 2.0], mesh_info=mesh_info, param_dtype=torch.bfloat16)
        param_b = _fake_param([3.0, 4.0], mesh_info=mesh_info, param_dtype=torch.bfloat16)
        param_group = HSDPParamGroup(
            [param_a, param_b],
            device=torch.device("cpu"),
            enable_zero_copy=True,
        )
        param_group._init_all_gather_buckets()
        all_gather_bucket = param_group.all_gather_buckets[0]

        all_gather_bucket.init_flat_param_buffer(param_group.device)

        self.assertTrue(all_gather_bucket.is_flat_buffer_valid())
        self.assertEqual(all_gather_bucket.flat_param_buffer.numel(), 256)
        torch.testing.assert_close(all_gather_bucket.flat_param_buffer[4:], torch.zeros(252))
        flat_storage_ptr = all_gather_bucket.flat_param_buffer.untyped_storage().data_ptr()
        self.assertEqual(param_a._sharded_param_data.untyped_storage().data_ptr(), flat_storage_ptr)
        self.assertEqual(param_b._sharded_param_data.untyped_storage().data_ptr(), flat_storage_ptr)

    def test_flat_param_buffer_preserves_uneven_shard_local_shape(self):
        """Zero-copy rebasing should preserve the N-D uneven local shard shape."""
        hsdp_param = _fake_param([[1.0, 2.0], [3.0, 4.0]])
        hsdp_param._spmd_placements = (Shard(0, uneven_shard=True),)
        param_group = HSDPParamGroup(
            [hsdp_param],
            device=torch.device("cpu"),
            enable_zero_copy=True,
        )
        param_group._init_all_gather_buckets()

        param_group.all_gather_buckets[0].init_flat_param_buffer(param_group.device)

        self.assertEqual(hsdp_param.sharded_param._local_tensor.shape, torch.Size((2, 2)))
        self.assertEqual(hsdp_param.sharded_param.data.shape, torch.Size((2, 2)))

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_gather_into_tensor")
    def test_all_gather_result_releases_temporary_references(self, mock_all_gather):
        """Keep AG rows aligned through copy-in, zero-copy, and dtype conversion."""
        for zero_copy, storage_dtype in product((False, True), (torch.bfloat16, torch.float32)):
            with self.subTest(zero_copy=zero_copy, storage_dtype=storage_dtype):
                hsdp_param = _fake_param([1.0, 2.0], dtype=storage_dtype, param_dtype=torch.bfloat16)
                param_group = HSDPParamGroup([hsdp_param], device=torch.device("cpu"), enable_zero_copy=zero_copy)
                handle = MagicMock()

                def all_gather(output, input_tensor, work=handle, **_unused):
                    self.assertEqual(input_tensor.dtype, torch.bfloat16)
                    self.assertEqual(input_tensor.numel() * input_tensor.element_size(), 512)
                    torch.testing.assert_close(input_tensor[2:], torch.zeros(254, dtype=torch.bfloat16))
                    output.view(2, 256)[0].copy_(input_tensor)
                    output.view(2, 256)[1].copy_(input_tensor + 2)
                    return work

                mock_all_gather.side_effect = all_gather

                param_group.foreach_all_gather(async_op=True)
                bucket = param_group.all_gather_buckets[0]
                if zero_copy and storage_dtype == torch.bfloat16:
                    self.assertIs(bucket.all_gather_result.all_gather_input, bucket.flat_param_buffer)
                param_group.wait_for_unshard()

                handle.wait.assert_called_once_with()
                hsdp_param.wait_for_unshard.assert_called_once_with()
                self.assertIsNone(bucket.all_gather_result)
                torch.testing.assert_close(
                    hsdp_param.unsharded_param_buffers[0],
                    torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16),
                )

    def test_copy_out_refreshes_replaced_buffers(self):
        """Cached views must not write into a previous unsharded buffer."""
        param = _fake_param([1.0, 2.0])
        group = HSDPParamGroup([param], device=torch.device("cpu"), enable_zero_copy=True)
        group.coalesce_grad_casts = True
        group._init_all_gather_buckets()
        bucket = group.all_gather_buckets[0]
        self.assertTrue(bucket.batch_copy)
        bucket.init_flat_param_buffer(group.device)
        self.assertIsNotNone(bucket.flat_param_buffer)
        old = None
        for fill in (1.0, 2.0, 3.0):
            packed = torch.full((2, 128), fill)
            if fill == 3.0:
                old = param.unsharded_param_buffers[0]
                param.unsharded_param_buffers = []
            bucket.all_gather_result = AllGatherResult(packed[0], packed.flatten(), None)
            bucket.copy_out()
            torch.testing.assert_close(param.unsharded_param_buffers[0], torch.full((4,), fill))
        torch.testing.assert_close(old, torch.full((4,), 2.0))

    def test_copy_out_preserves_stable_buffer_version(self):
        """All-gather copy-out should preserve the persistent buffer version."""
        hsdp_param = _fake_param([1.0, 2.0])
        param_group = HSDPParamGroup(
            [hsdp_param],
            device=torch.device("cpu"),
            enable_zero_copy=False,
        )
        param_group._init_all_gather_buckets()
        all_gather_bucket = param_group.all_gather_buckets[0]
        hsdp_param.init_unsharded_param_buffers(
            [2],
            [torch.float32],
            2,
            torch.device("cpu"),
        )
        output_buffer = hsdp_param.unsharded_param_buffers[0]
        initial_version = output_buffer._version
        packed = torch.full((2, 128), float("nan"))
        packed[:, :2] = torch.arange(4, dtype=torch.float32).view(2, 2)
        all_gather_bucket.all_gather_result = AllGatherResult(
            all_gather_input=packed[0],
            all_gather_output=packed.flatten(),
            handle=None,
        )

        all_gather_bucket.copy_out()

        self.assertEqual(output_buffer._version, initial_version)
        torch.testing.assert_close(output_buffer, torch.arange(4, dtype=torch.float32))

    def test_copy_out_restores_mixed_shard_dimensions(self):
        """All-gather copy-out should restore parameters sharded on mixed dimensions."""
        mesh_info = _mesh_info()
        dim0_param = _fake_param(
            [[0.0, 1.0], [2.0, 3.0]],
            mesh_info=mesh_info,
            shard_dim=0,
        )
        dim0_param._orig_size = torch.Size((4, 2))
        dim1_param = _fake_param(
            [[0.0, 1.0], [4.0, 5.0], [8.0, 9.0], [12.0, 13.0]],
            mesh_info=mesh_info,
            shard_dim=1,
        )
        dim1_param._orig_size = torch.Size((4, 4))
        param_group = HSDPParamGroup(
            [dim0_param, dim1_param],
            device=torch.device("cpu"),
            enable_zero_copy=False,
        )
        param_group._init_all_gather_buckets()
        all_gather_bucket = param_group.all_gather_buckets[0]
        rank0_input = torch.tensor([
            0.0, 1.0, 2.0, 3.0,
            0.0, 1.0, 4.0, 5.0, 8.0, 9.0, 12.0, 13.0,
        ])
        rank1_input = torch.tensor([
            4.0, 5.0, 6.0, 7.0,
            2.0, 3.0, 6.0, 7.0, 10.0, 11.0, 14.0, 15.0,
        ])
        gathered_rows = torch.full((2, 128), float("nan"))
        gathered_rows[:, :12] = torch.stack((rank0_input, rank1_input))
        all_gather_bucket.all_gather_result = AllGatherResult(
            all_gather_input=gathered_rows[0],
            all_gather_output=gathered_rows.flatten(),
            handle=None,
        )

        all_gather_bucket.copy_out()

        torch.testing.assert_close(
            dim0_param.unsharded_param_buffers[0].view(4, 2),
            torch.arange(8, dtype=torch.float32).view(4, 2),
        )
        torch.testing.assert_close(
            dim1_param.unsharded_param_buffers[0].view(4, 4),
            torch.arange(16, dtype=torch.float32).view(4, 4),
        )
        self.assertIsNone(all_gather_bucket.all_gather_result)


class TestReduceBuckets(unittest.TestCase):
    """Cover mixed dtype RS buckets and delayed all-reduce behavior."""

    @patch("hyper_parallel.core.fully_shard.param_group.apply_gradient_scaling_factor")
    @patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor")
    def test_reduce_scatter_bucket_builder_has_no_execution_side_effects(
        self,
        mock_reduce_scatter,
        mock_apply_scaling,
    ):
        """Building reduce-scatter buckets should not launch communication."""
        mesh_info = _mesh_info()
        hsdp_param = _fake_param([1.0, 2.0], mesh_info=mesh_info)
        unsharded_grad = torch.arange(4, dtype=torch.float32)
        _set_unsharded_grad(hsdp_param, unsharded_grad)
        uninitialized = _fake_param([3.0, 4.0], mesh_info=mesh_info)
        del uninitialized._unsharded_param
        del uninitialized.unsharded_param
        uninitialized.unsharded_param_buffers = [torch.empty(4)]
        accumulated = _fake_param([5.0, 6.0], mesh_info=mesh_info)
        accumulated_grad = torch.ones(4)
        accumulated.unsharded_accumulated_grad = accumulated_grad
        accumulated.unsharded_accumulated_grad_data = accumulated_grad
        param_group = HSDPParamGroup([uninitialized, hsdp_param, accumulated], device=torch.device("cpu"))

        reduce_scatter_buckets = param_group._build_reduce_scatter_buckets(dist.ReduceOp.SUM)

        self.assertEqual(len(reduce_scatter_buckets), 1)
        reduce_scatter_bucket = reduce_scatter_buckets[0]
        self.assertIsNone(reduce_scatter_bucket.reduce_scatter_input)
        self.assertIsNone(reduce_scatter_bucket.reduce_scatter_output)
        self.assertIsNone(reduce_scatter_bucket.handle)
        self.assertIs(hsdp_param.unsharded_param.grad, unsharded_grad)
        self.assertEqual(reduce_scatter_bucket.hsdp_params, [hsdp_param, accumulated])
        self.assertIs(reduce_scatter_bucket.unsharded_grads[0], unsharded_grad)
        self.assertIs(reduce_scatter_bucket.unsharded_grads[1], accumulated_grad)
        mock_apply_scaling.assert_not_called()
        mock_reduce_scatter.assert_not_called()

    @patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor")
    def test_reduce_scatter_buckets_group_by_process_group_and_dtype(self, mock_reduce_scatter):
        """Reduce-scatter buckets should group by process group and dtype."""
        shard_group_a = _FakeGroup()
        shard_group_b = _FakeGroup()
        mesh_info_a = _mesh_info(shard_group=shard_group_a)
        mesh_info_b = _mesh_info(shard_group=shard_group_b)
        param_fp32_a = _fake_param([1.0, 2.0], mesh_info=mesh_info_a)
        param_fp32_b = _fake_param([1.0, 2.0], mesh_info=mesh_info_b)
        param_fp16_a = _fake_param([1.0, 2.0], dtype=torch.float16, mesh_info=mesh_info_a)
        _set_unsharded_grad(param_fp32_a, torch.arange(4, dtype=torch.float32))
        _set_unsharded_grad(param_fp32_b, torch.arange(4, dtype=torch.float32))
        _set_unsharded_grad(param_fp16_a, torch.arange(4, dtype=torch.float16))
        param_group = HSDPParamGroup(
            [param_fp32_a, param_fp32_b, param_fp16_a],
            device=torch.device("cpu"),
        )

        def reduce_scatter(**collective_args):
            output = collective_args["output"]
            reduce_scatter_input = collective_args["input"]
            output.copy_(reduce_scatter_input.view(2, -1).sum(dim=0))
            return MagicMock()

        mock_reduce_scatter.side_effect = reduce_scatter

        param_group.foreach_reducescatter(dist.ReduceOp.SUM)

        self.assertEqual(
            [bucket.dtype for bucket in param_group.reduce_scatter_buckets],
            [torch.float32, torch.float32, torch.float16],
        )
        self.assertEqual(
            [bucket.shard_group for bucket in param_group.reduce_scatter_buckets],
            [shard_group_a, shard_group_b, shard_group_a],
        )
        self.assertIs(param_group.comm_ctx.pre_param_group, param_group)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_final_bucket_binds_and_accumulates_gradients(self) -> None:
        """Feature: Final FSDP gradient assignment and accumulation.
        Description: Run two backwards with ordinary or FP32 main gradients and optional CPU offload.
        Expectation: Keep the first gradient object and fence each offloaded bucket once.
        """
        mesh = _mesh_info(shard_group=_FakeGroup(size=1))
        for offload, main_grad in product((False, True), repeat=2):
            with self.subTest(offload=offload, main_grad=main_grad):
                params = [_fake_param([0, 0], dtype=torch.bfloat16, mesh_info=mesh) for _ in range(2)]
                for param in params:
                    param.source_shard_info = None
                    param.offload_to_cpu = offload
                    param.pin_memory = True
                    param.reduce_dtype = torch.float32
                    param.apply_grad_on_fp32_main_grad = main_grad
                    param.apply_reduced_grad = partial(HSDPParamV2.apply_reduced_grad, param)
                    param.to_sharded_dtensor.side_effect = _local_param
                group = HSDPParamGroup(params, device=torch.device("cpu"))
                field = "main_grad" if main_grad else "grad"
                previous = []
                with patch.object(torch, "get_device_module") as backend:
                    for step in (1, 2):
                        for index, param in enumerate(params):
                            _set_unsharded_grad(param, torch.full((2,), index + 1.5, dtype=torch.bfloat16))
                        group.foreach_reducescatter(dist.ReduceOp.SUM, async_op=False)
                        for index, param in enumerate(params):
                            grad = getattr(param.sharded_param, field)
                            expected_dtype = torch.float32 if main_grad else torch.bfloat16
                            expected = torch.full((2,), step * (index + 1.5), dtype=expected_dtype)
                            torch.testing.assert_close(grad._local_tensor, expected)
                            if step == 1:
                                previous.append(grad)
                            else:
                                self.assertIs(grad, previous[index])
                            if main_grad:
                                self.assertIsNone(param.sharded_param.grad)
                            self.assertIsNone(param.reduce_scatter_comm_ctx.reduce_scatter_output)
                        self.assertEqual(backend.return_value.current_stream.return_value.synchronize.call_count,
                                         step if offload else 0)

    @patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor")
    def test_requires_all_reduce_accumulates_fresh_reduce_outputs(self, mock_reduce_scatter):
        """Deferred all-reduce should accumulate fresh reduce-scatter outputs."""
        mesh = _mesh_info(HSDPMeshInfo, shard_group=_FakeGroup(), replicate_group=_FakeGroup())
        hsdp_param = _fake_param([1.0, 2.0], mesh_info=mesh)
        param_group = HSDPParamGroup([hsdp_param], device=torch.device("cpu"))

        def reduce_scatter(**collective_args):
            output = collective_args["output"]
            reduce_scatter_input = collective_args["input"]
            output.copy_(reduce_scatter_input.view(2, -1).sum(dim=0))
            return MagicMock()

        mock_reduce_scatter.side_effect = reduce_scatter
        param_group.requires_all_reduce = False
        no_all_reduce_steps = (
            (
                torch.tensor([1.0, 2.0, 3.0, 4.0]),
                torch.tensor([4.0, 6.0]),
            ),
            (torch.ones(4), torch.tensor([6.0, 8.0])),
        )
        parked_output = None
        for unsharded_grad, expected_partial in no_all_reduce_steps:
            _set_unsharded_grad(hsdp_param, unsharded_grad)
            param_group.foreach_reducescatter(dist.ReduceOp.SUM)
            reduce_scatter_bucket = param_group.reduce_scatter_buckets[0]
            bucket_key = reduce_scatter_bucket.bucket_key
            param_group.wait_reduce_scatter_and_issue_all_reduce()
            partial_result = param_group.reduce_partial_outputs[bucket_key]
            self.assertEqual(partial_result.numel(), 128)
            torch.testing.assert_close(partial_result[:2], expected_partial)
            torch.testing.assert_close(partial_result[2:], torch.zeros(126))
            if parked_output is None:
                parked_output = param_group.reduce_partial_outputs[bucket_key]
            self.assertIsNone(hsdp_param.reduce_scatter_comm_ctx.reduce_scatter_output)
            self.assertIsNone(reduce_scatter_bucket.reduce_scatter_input)
            self.assertIsNone(reduce_scatter_bucket.handle)
        # Accumulation reuses the first parked buffer: later micro-steps add into
        # it and release their own reduce-scatter output.
        self.assertIs(param_group.reduce_partial_outputs[bucket_key], parked_output)
        # The whole reduce-scatter output is parked once per bucket, not once per
        # parameter: accumulation must not fall back to per-parameter views.
        self.assertEqual(len(param_group.reduce_partial_outputs), 1)
        self.assertIsNone(hsdp_param.reduce_partial_output)
        hsdp_param.all_reduce_source_replicate_grad_inplace.assert_not_called()

        param_group.requires_all_reduce = True
        _set_unsharded_grad(hsdp_param, torch.ones(4))
        param_group.foreach_reducescatter(dist.ReduceOp.SUM)
        with patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce") as all_reduce:
            param_group.wait_reduce_scatter_and_issue_all_reduce()
            all_reduce.assert_called_once()
            param_group.wait_all_reduce_and_save_grad()

        torch.testing.assert_close(
            hsdp_param.all_reduce_comm_ctx.all_reduce_output,
            torch.tensor([8.0, 10.0]),
        )
        self.assertIsNone(hsdp_param.reduce_scatter_comm_ctx.reduce_scatter_output)
        self.assertEqual(param_group.reduce_partial_outputs, {})

    @patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor")
    def test_gradient_scaling_is_applied_to_packed_reduce_scatter_input(self, mock_reduce_scatter):
        """Gradient scaling should apply to the packed reduce-scatter input."""
        hsdp_param = _fake_param([1.0, 2.0])
        _set_unsharded_grad(hsdp_param, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        param_group = HSDPParamGroup([hsdp_param], device=torch.device("cpu"))
        param_group.gradient_scaling_factor = 0.5

        def reduce_scatter(**collective_args):
            packed_rows = collective_args["input"].view(2, 128)
            torch.testing.assert_close(
                packed_rows[:, :2],
                torch.tensor([[0.5, 1.0], [1.5, 2.0]]),
            )
            torch.testing.assert_close(packed_rows[:, 2:], torch.zeros_like(packed_rows[:, 2:]))
            collective_args["output"].copy_(packed_rows.sum(dim=0))
            return MagicMock()

        mock_reduce_scatter.side_effect = reduce_scatter

        param_group.foreach_reducescatter(dist.ReduceOp.SUM)
        param_group.wait_reduce_scatter_and_issue_all_reduce()

        torch.testing.assert_close(
            hsdp_param.reduce_scatter_comm_ctx.reduce_scatter_output,
            torch.tensor([2.0, 3.0]),
        )

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce")
    @patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor")
    def test_hsdp_all_reduce_saves_per_param_context(
        self,
        mock_reduce_scatter,
        mock_all_reduce,
    ):
        """HSDP all-reduce should save its output in each parameter context."""
        replicate_group = _FakeGroup(size=2)
        mesh_info = _mesh_info(
            HSDPMeshInfo,
            shard_group=_FakeGroup(size=2),
            replicate_group=replicate_group,
        )
        hsdp_param = _fake_param([1.0, 2.0], mesh_info=mesh_info)
        _set_unsharded_grad(hsdp_param, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        param_group = HSDPParamGroup([hsdp_param], device=torch.device("cpu"))

        def reduce_scatter(**collective_args):
            output = collective_args["output"]
            reduce_scatter_input = collective_args["input"]
            output.copy_(reduce_scatter_input.view(2, -1).sum(dim=0))
            return MagicMock()

        mock_reduce_scatter.side_effect = reduce_scatter
        mock_all_reduce.return_value = MagicMock()

        param_group.foreach_reducescatter(dist.ReduceOp.SUM)
        rs_output = param_group.reduce_scatter_buckets[0].reduce_scatter_output
        param_group.wait_reduce_scatter_and_issue_all_reduce()
        all_reduce_bucket = param_group.all_reduce_buckets[0]
        ar_buffer = mock_all_reduce.call_args.args[0]
        self.assertIs(ar_buffer, rs_output)
        self.assertEqual(ar_buffer.numel() * ar_buffer.element_size(), 512)
        torch.testing.assert_close(ar_buffer[2:], torch.zeros(126))
        param_group.wait_all_reduce_and_save_grad()

        torch.testing.assert_close(
            hsdp_param.all_reduce_comm_ctx.all_reduce_output,
            torch.tensor([4.0, 6.0]),
        )
        self.assertEqual(param_group.reduce_scatter_buckets, [])
        self.assertEqual(param_group.all_reduce_buckets, [])
        self.assertIsNone(all_reduce_bucket.all_reduce_output)
        self.assertIsNone(all_reduce_bucket.handle)

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce")
    @patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor")
    def test_all_reduce_buckets_group_by_process_group_and_dtype(
        self,
        mock_reduce_scatter,
        mock_all_reduce,
    ):
        """All-reduce buckets should group by replicate process group and dtype."""
        shard_group_a = _FakeGroup(size=2)
        shard_group_b = _FakeGroup(size=2)
        replicate_group_a = _FakeGroup(size=2)
        replicate_group_b = _FakeGroup(size=4)
        param_a = _fake_param(
            [1.0, 2.0],
            mesh_info=_mesh_info(
                HSDPMeshInfo,
                shard_group=shard_group_a,
                replicate_group=replicate_group_a,
            ),
        )
        param_b = _fake_param(
            [3.0, 4.0],
            mesh_info=_mesh_info(
                HSDPMeshInfo,
                shard_group=shard_group_b,
                replicate_group=replicate_group_b,
            ),
        )
        param_c = _fake_param(
            [5.0, 6.0],
            dtype=torch.float16,
            mesh_info=_mesh_info(
                HSDPMeshInfo,
                shard_group=shard_group_a,
                replicate_group=replicate_group_a,
            ),
        )
        _set_unsharded_grad(param_a, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        _set_unsharded_grad(param_b, torch.tensor([5.0, 6.0, 7.0, 8.0]))
        _set_unsharded_grad(param_c, torch.tensor([9.0, 10.0, 11.0, 12.0], dtype=torch.float16))
        param_group = HSDPParamGroup([param_a, param_b, param_c], device=torch.device("cpu"))

        def reduce_scatter(**collective_args):
            output = collective_args["output"]
            reduce_scatter_input = collective_args["input"]
            output.copy_(reduce_scatter_input.view(2, -1).sum(dim=0))
            return MagicMock()

        mock_reduce_scatter.side_effect = reduce_scatter
        mock_all_reduce.return_value = MagicMock()

        param_group.foreach_reducescatter(dist.ReduceOp.SUM)
        param_group.wait_reduce_scatter_and_issue_all_reduce()

        self.assertEqual(
            [bucket.replicate_group for bucket in param_group.all_reduce_buckets],
            [replicate_group_a, replicate_group_b, replicate_group_a],
        )
        self.assertEqual(
            [bucket.dtype for bucket in param_group.all_reduce_buckets],
            [torch.float32, torch.float32, torch.float16],
        )
        self.assertEqual(
            [bucket.hsdp_params for bucket in param_group.all_reduce_buckets],
            [[param_a], [param_b], [param_c]],
        )
        self.assertEqual(mock_all_reduce.call_count, 3)
        param_group.wait_all_reduce_and_save_grad()

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce")
    @patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor")
    def test_all_reduce_reuses_reduce_scatter_output_when_buckets_align(
        self,
        mock_reduce_scatter,
        mock_all_reduce,
    ):
        """A whole RS bucket feeding one AR bucket should be all-reduced in place."""
        shard_group = _FakeGroup(size=2)
        replicate_group = _FakeGroup(size=2)
        mesh_info = _mesh_info(
            HSDPMeshInfo,
            shard_group=shard_group,
            replicate_group=replicate_group,
        )
        param_a = _fake_param([1.0, 2.0], mesh_info=mesh_info)
        param_b = _fake_param([3.0, 4.0], mesh_info=mesh_info)
        _set_unsharded_grad(param_a, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        _set_unsharded_grad(param_b, torch.tensor([5.0, 6.0, 7.0, 8.0]))
        param_group = HSDPParamGroup([param_a, param_b], device=torch.device("cpu"))

        def reduce_scatter(**collective_args):
            output = collective_args["output"]
            output.copy_(collective_args["input"].view(2, -1).sum(dim=0))
            return MagicMock()

        mock_reduce_scatter.side_effect = reduce_scatter
        mock_all_reduce.return_value = MagicMock()

        param_group.foreach_reducescatter(dist.ReduceOp.SUM)
        reduce_scatter_output = param_group.reduce_scatter_buckets[0].reduce_scatter_output
        param_group.wait_reduce_scatter_and_issue_all_reduce()

        self.assertEqual(len(param_group.all_reduce_buckets), 1)
        self.assertIs(
            param_group.all_reduce_buckets[0].all_reduce_output,
            reduce_scatter_output,
        )
        self.assertIs(mock_all_reduce.call_args.args[0], reduce_scatter_output)
        self.assertIsNone(param_a.reduce_scatter_comm_ctx.reduce_scatter_output)
        self.assertIsNone(param_b.reduce_scatter_comm_ctx.reduce_scatter_output)
        self.assertIsNone(param_a.all_reduce_comm_ctx.all_reduce_output)
        self.assertIsNone(param_b.all_reduce_comm_ctx.all_reduce_output)

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce")
    @patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor")
    def test_reduce_scatter_splits_different_replica_routes(
        self,
        mock_reduce_scatter,
        mock_all_reduce,
    ):
        """Feature: Selective FSDP communication fusion.

        Description: Pack gradients from parameters with different replica groups.
        Expectation: ReduceScatter buffers and replica AllReduce calls remain independent.
        """
        shard_group = _FakeGroup(size=2)
        replicate_group_a = _FakeGroup(size=2)
        replicate_group_b = _FakeGroup(size=4)
        param_a = _fake_param(
            [1.0, 2.0],
            mesh_info=_mesh_info(
                HSDPMeshInfo,
                shard_group=shard_group,
                replicate_group=replicate_group_a,
            ),
        )
        param_b = _fake_param(
            [3.0, 4.0],
            mesh_info=_mesh_info(
                HSDPMeshInfo,
                shard_group=shard_group,
                replicate_group=replicate_group_b,
            ),
        )
        _set_unsharded_grad(param_a, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        _set_unsharded_grad(param_b, torch.tensor([5.0, 6.0, 7.0, 8.0]))
        param_group = HSDPParamGroup([param_a, param_b], device=torch.device("cpu"))

        def reduce_scatter(**collective_args):
            output = collective_args["output"]
            output.copy_(collective_args["input"].view(2, -1).sum(dim=0))
            return MagicMock()

        mock_reduce_scatter.side_effect = reduce_scatter
        mock_all_reduce.return_value = MagicMock()

        param_group.foreach_reducescatter(dist.ReduceOp.SUM)
        param_group.wait_reduce_scatter_and_issue_all_reduce()
        self.assertEqual(mock_reduce_scatter.call_count, 2)
        self.assertEqual(
            [call.kwargs["group"] for call in mock_all_reduce.call_args_list],
            [replicate_group_a, replicate_group_b],
        )
        for rs, ar in zip(mock_reduce_scatter.call_args_list, mock_all_reduce.call_args_list):
            self.assertIs(rs.kwargs["output"], ar.args[0])

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce")
    @patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor")
    def test_replicate_param_uses_local_reduce_scatter_and_bucketed_all_reduce(
        self,
        mock_reduce_scatter,
        mock_all_reduce,
    ):
        """Replicated parameters should bypass reduce-scatter and use all-reduce."""
        replicate_group = _FakeGroup(size=2)
        hsdp_param = _fake_param(
            [1.0, 2.0],
            mesh_info=_mesh_info(DDPMeshInfo, replicate_group=replicate_group),
        )
        _set_unsharded_grad(hsdp_param, torch.tensor([1.0, 2.0]))
        param_group = HSDPParamGroup([hsdp_param], device=torch.device("cpu"))
        mock_all_reduce.return_value = MagicMock()

        param_group.foreach_reducescatter(dist.ReduceOp.SUM)
        param_group.wait_reduce_scatter_and_issue_all_reduce()
        param_group.wait_all_reduce_and_save_grad()

        mock_reduce_scatter.assert_not_called()
        mock_all_reduce.assert_called_once()
        self.assertIs(mock_all_reduce.call_args.kwargs["group"], replicate_group)
        torch.testing.assert_close(
            hsdp_param.all_reduce_comm_ctx.all_reduce_output,
            torch.tensor([1.0, 2.0]),
        )
        self.assertIsNone(hsdp_param.reduce_scatter_comm_ctx.reduce_scatter_output)

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce")
    @patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor")
    def test_replicate_params_share_local_reduce_scatter_and_fused_all_reduce(
        self,
        mock_reduce_scatter,
        mock_all_reduce,
    ):
        """Replicated parameters should share local packing and fused all-reduce."""
        replicate_group = _FakeGroup(size=2)
        mesh_info = _mesh_info(DDPMeshInfo, replicate_group=replicate_group)
        param_a = _fake_param([1.0, 2.0], mesh_info=mesh_info)
        param_b = _fake_param([3.0, 4.0], mesh_info=mesh_info)
        _set_unsharded_grad(param_a, torch.tensor([1.0, 2.0]))
        _set_unsharded_grad(param_b, torch.tensor([3.0, 4.0]))
        param_group = HSDPParamGroup([param_a, param_b], device=torch.device("cpu"))
        mock_all_reduce.return_value = MagicMock()

        param_group.foreach_reducescatter(dist.ReduceOp.SUM)
        self.assertEqual(len(param_group.reduce_scatter_buckets), 1)
        reduce_scatter_bucket = param_group.reduce_scatter_buckets[0]
        self.assertIs(
            reduce_scatter_bucket.reduce_scatter_output,
            reduce_scatter_bucket.reduce_scatter_input,
        )
        reduce_scatter_output = reduce_scatter_bucket.reduce_scatter_output
        param_group.wait_reduce_scatter_and_issue_all_reduce()

        self.assertEqual(len(param_group.all_reduce_buckets), 1)
        self.assertIs(param_group.all_reduce_buckets[0].all_reduce_output, reduce_scatter_output)
        self.assertIs(mock_all_reduce.call_args.args[0], reduce_scatter_output)
        mock_reduce_scatter.assert_not_called()
        mock_all_reduce.assert_called_once()

        param_group.wait_all_reduce_and_save_grad()
        torch.testing.assert_close(param_a.all_reduce_comm_ctx.all_reduce_output, torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(param_b.all_reduce_comm_ctx.all_reduce_output, torch.tensor([3.0, 4.0]))

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce")
    @patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor")
    def test_hsdp_and_replicate_params_use_independent_reduce_scatter_buckets(
        self,
        mock_reduce_scatter,
        mock_all_reduce,
    ):
        """Sharded and replicated parameters should use independent reduce buckets."""
        shard_group = _FakeGroup(size=2)
        hsdp_replicate_group = _FakeGroup(size=2)
        flattened_replicate_group = _FakeGroup(size=4)
        sharded_param = _fake_param(
            [1.0, 2.0],
            mesh_info=_mesh_info(
                HSDPMeshInfo,
                shard_group=shard_group,
                replicate_group=hsdp_replicate_group,
            ),
        )
        replicate_param = _fake_param(
            [3.0, 4.0],
            mesh_info=_mesh_info(
                DDPMeshInfo,
                replicate_group=flattened_replicate_group,
            ),
        )
        _set_unsharded_grad(sharded_param, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        _set_unsharded_grad(replicate_param, torch.tensor([5.0, 6.0]))
        param_group = HSDPParamGroup(
            [sharded_param, replicate_param],
            device=torch.device("cpu"),
        )

        def reduce_scatter(**collective_args):
            collective_args["output"].copy_(
                collective_args["input"].view(2, -1).sum(dim=0)
            )
            return MagicMock()

        mock_reduce_scatter.side_effect = reduce_scatter
        mock_all_reduce.return_value = MagicMock()

        param_group.foreach_reducescatter(dist.ReduceOp.SUM)

        self.assertEqual(len(param_group.reduce_scatter_buckets), 2)
        self.assertEqual(
            [bucket.shard_group for bucket in param_group.reduce_scatter_buckets],
            [shard_group, None],
        )
        param_group.wait_reduce_scatter_and_issue_all_reduce()
        self.assertEqual(
            [bucket.replicate_group for bucket in param_group.all_reduce_buckets],
            [hsdp_replicate_group, flattened_replicate_group],
        )
        mock_reduce_scatter.assert_called_once()
        self.assertEqual(mock_all_reduce.call_count, 2)

        param_group.wait_all_reduce_and_save_grad()
        torch.testing.assert_close(
            sharded_param.all_reduce_comm_ctx.all_reduce_output,
            torch.tensor([4.0, 6.0]),
        )
        torch.testing.assert_close(
            replicate_param.all_reduce_comm_ctx.all_reduce_output,
            torch.tensor([5.0, 6.0]),
        )

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce")
    @patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor")
    def test_hsdp_replicate_group_size_one_finishes_without_all_reduce(
        self,
        mock_reduce_scatter,
        mock_all_reduce,
    ):
        """Feature: Selective FSDP communication fusion.

        Description: Finish a fused shard reduction whose replicate group has size one.
        Expectation: The result is published without a replica collective.
        """
        mesh_info = _mesh_info(
            HSDPMeshInfo,
            shard_group=_FakeGroup(size=2),
            replicate_group=_FakeGroup(size=1),
        )
        hsdp_param = _fake_param([1.0, 2.0], mesh_info=mesh_info)
        _set_unsharded_grad(hsdp_param, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        param_group = HSDPParamGroup([hsdp_param], device=torch.device("cpu"))

        def reduce_scatter(**collective_args):
            output = collective_args["output"]
            output.copy_(collective_args["input"].view(2, -1).sum(dim=0))
            return MagicMock()

        mock_reduce_scatter.side_effect = reduce_scatter

        param_group.foreach_reducescatter(dist.ReduceOp.SUM)
        param_group.wait_reduce_scatter_and_issue_all_reduce()

        self.assertFalse(param_group.all_reduce_buckets)
        mock_all_reduce.assert_not_called()
        param_group.wait_all_reduce_and_save_grad()
        torch.testing.assert_close(
            hsdp_param.reduce_scatter_comm_ctx.reduce_scatter_output,
            torch.tensor([4.0, 6.0]),
        )

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce")
    @patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor")
    def test_fused_tp_sum_runs_between_shard_and_replica_reductions(self, mock_rs, mock_ar):
        """TP-replicated gradients use a fused SUM even with AVG for HSDP."""
        shard_group = _FakeGroup()
        replica_group = _FakeGroup()
        tp_group = _FakeGroup()
        mesh = _mesh_info(HSDPMeshInfo, shard_group=shard_group, replicate_group=replica_group)
        params = [_fake_param([0.0, 0.0], mesh_info=mesh) for _ in range(3)]
        for param in params:
            _set_unsharded_grad(param, torch.ones(4))
        for param in params[:2]:
            param.get_source_replicate_process_group.return_value = tp_group
        events = []

        def reduce_scatter(**kwargs):
            kwargs["output"].copy_(kwargs["input"].view(2, -1).sum(dim=0))
            return MagicMock(wait=lambda: events.append("rs_wait"))

        def all_reduce(gradient, *, group, op, async_op):
            self.assertEqual(op, dist.ReduceOp.SUM)
            if group is tp_group:
                self.assertFalse(async_op)
                self.assertEqual(gradient.numel(), 128)
                torch.testing.assert_close(gradient[4:], torch.zeros(124))
                events.append("tp_sum")
            else:
                self.assertIs(group, replica_group)
                self.assertTrue(async_op)
                events.append("replica_sum")
            gradient.mul_(group.size())
            return MagicMock() if async_op else None

        mock_rs.side_effect = reduce_scatter
        mock_ar.side_effect = all_reduce
        group = HSDPParamGroup(params, device=torch.device("cpu"))
        group.foreach_reducescatter(dist.ReduceOp.AVG)
        group.wait_reduce_scatter_and_issue_all_reduce()
        group.wait_all_reduce_and_save_grad()

        self.assertEqual(events, ["rs_wait", "rs_wait", "tp_sum", "replica_sum", "replica_sum"])
        for param, expected in zip(params, (2.0, 2.0, 1.0)):
            torch.testing.assert_close(param.all_reduce_comm_ctx.all_reduce_output, torch.full((2,), expected))

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_reduce")
    @patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor")
    def test_avg_and_sum_scaling_cover_shard_and_replicate_groups(
        self,
        mock_reduce_scatter,
        mock_all_reduce,
    ):
        """AVG and SUM should scale across both shard and replicate groups."""
        def reduce_scatter(**collective_args):
            output = collective_args["output"]
            reduce_scatter_input = collective_args["input"]
            output.copy_(reduce_scatter_input.view(2, -1).sum(dim=0))
            return MagicMock()

        def all_reduce(output, **unused):
            output.mul_(2)
            return MagicMock()

        mock_reduce_scatter.side_effect = reduce_scatter
        mock_all_reduce.side_effect = all_reduce

        for reduce_op, expected in (
            (dist.ReduceOp.AVG, torch.tensor([2.0, 3.0])),
            (dist.ReduceOp.SUM, torch.tensor([8.0, 12.0])),
        ):
            with self.subTest(reduce_op=reduce_op):
                mesh_info = _mesh_info(
                    HSDPMeshInfo,
                    shard_group=_FakeGroup(size=2),
                    replicate_group=_FakeGroup(size=2),
                )
                hsdp_param = _fake_param([1.0, 2.0], mesh_info=mesh_info)
                _set_unsharded_grad(
                    hsdp_param,
                    torch.tensor([1.0, 2.0, 3.0, 4.0]),
                )
                param_group = HSDPParamGroup([hsdp_param], device=torch.device("cpu"))

                param_group.foreach_reducescatter(reduce_op)
                param_group.wait_reduce_scatter_and_issue_all_reduce()
                param_group.wait_all_reduce_and_save_grad()

                torch.testing.assert_close(
                    hsdp_param.all_reduce_comm_ctx.all_reduce_output,
                    expected,
                )


class TestAllReduceParamGroup(unittest.TestCase):
    """Keep non-fusion fused all-reduce behavior covered."""

    def test_wait_and_split_grads_releases_fused_buffer(self):
        """Waiting and splitting gradients should release the fused buffer."""
        hsdp_param = _fake_param([1.0, 2.0])
        group = AllReduceParamGroup(_FakeGroup(size=2), [hsdp_param], dist.ReduceOp.AVG)
        group.allocate_fused_buffer(torch.device("cpu"))
        group.get_param_buffer_view(0).copy_(torch.tensor([2.0, 4.0]))

        group.wait_and_split_grads()

        torch.testing.assert_close(
            hsdp_param.all_reduce_comm_ctx.all_reduce_output,
            torch.tensor([1.0, 2.0]),
        )
        self.assertIsNone(group.fused_buffer)


class TestParamGroupReset(unittest.TestCase):
    """Cover iteration reset ownership and persistent AllGather storage."""

    def test_reset_releases_temporary_communication_state(self):
        """Reset should release temporary communication state and buffers."""
        hsdp_param = _fake_param([1.0, 2.0])
        param_group = HSDPParamGroup([hsdp_param], device=torch.device("cpu"))
        param_group._init_all_gather_buckets()
        all_gather_bucket = param_group.all_gather_buckets[0]
        flat_param_buffer = torch.ones(2)
        all_gather_bucket.flat_param_buffer = flat_param_buffer
        all_gather_result = SimpleNamespace(
            all_gather_input=torch.ones(2),
            all_gather_output=torch.ones(4),
            handle=MagicMock(),
        )
        all_gather_bucket.all_gather_result = all_gather_result
        reduce_scatter_bucket = SimpleNamespace(
            reduce_scatter_input=torch.ones(4),
            reduce_scatter_output=torch.ones(2),
            handle=MagicMock(),
        )
        all_reduce_bucket = SimpleNamespace(
            all_reduce_output=torch.ones(2),
            handle=MagicMock(),
        )
        param_group.reduce_scatter_buckets = [reduce_scatter_bucket]
        param_group.all_reduce_buckets = [all_reduce_bucket]
        param_group.comm_ctx.pre_param_group = param_group
        param_group.comm_ctx.all_reduce_param_group = param_group

        param_group.reset_iter_state()

        self.assertIsNone(all_gather_result.all_gather_input)
        self.assertIsNone(all_gather_result.all_gather_output)
        self.assertIsNone(all_gather_result.handle)
        self.assertIsNone(all_gather_bucket.all_gather_result)
        self.assertIs(all_gather_bucket.flat_param_buffer, flat_param_buffer)
        self.assertIsNone(reduce_scatter_bucket.reduce_scatter_input)
        self.assertIsNone(reduce_scatter_bucket.reduce_scatter_output)
        self.assertIsNone(reduce_scatter_bucket.handle)
        self.assertIsNone(all_reduce_bucket.all_reduce_output)
        self.assertIsNone(all_reduce_bucket.handle)
        self.assertEqual(param_group.reduce_scatter_buckets, [])
        self.assertEqual(param_group.all_reduce_buckets, [])
        self.assertIsNone(param_group.comm_ctx.pre_param_group)
        self.assertIsNone(param_group.comm_ctx.all_reduce_param_group)
