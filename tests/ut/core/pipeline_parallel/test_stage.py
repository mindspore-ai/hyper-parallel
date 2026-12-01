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
"""Unit tests for pipeline-stage topology and P2P buffer lifecycle."""
# pylint: disable=protected-access

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from torch.distributed.device_mesh import DeviceMesh as TorchDeviceMesh

import hyper_parallel.core.pipeline_parallel.stage as stage_module
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh, clear_device_mesh_cache
from hyper_parallel.core.pipeline_parallel.stage import PipelineStage


class TestPipelineStageMesh(TestCase):
    """Exercise the PipelineStage mesh boundary without starting process groups."""

    def setUp(self) -> None:
        """Use an isolated group cache and a mocked global rank."""
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)
        for name, value in (("get_rank", 5), ("is_initialized", True)):
            patcher = patch.object(stage_module.dist, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_torch_pp_mesh_preserves_groups_and_root_topology(self) -> None:
        """
        Feature: PipelineStage mesh conversion.
        Description: Pass a Torch PP slice with an irregular rank layout.
        Expectation: Stage uses HyperParallel rank mappings and the original PP group.
        """
        pp_group, tp_group = object(), object()
        root = Mock(spec=TorchDeviceMesh, device_type="cpu", mesh_dim_names=("pp", "tp"))
        root.mesh = torch.tensor([[0, 1, 3, 4], [2, 5, 6, 7]])
        root.get_all_groups.return_value = [pp_group, tp_group]
        native_mesh = Mock(spec=TorchDeviceMesh, ndim=1, device_type="cpu", mesh_dim_names=("pp",))
        native_mesh.get_group.return_value = pp_group
        native_mesh.get_coordinate.return_value = (1,)
        native_mesh._get_root_mesh = Mock(return_value=root)
        group_ranks = {pp_group: [1, 5], tp_group: [2, 5, 6, 7]}

        with patch.object(stage_module.dist, "get_process_group_ranks", side_effect=group_ranks.__getitem__):
            stage = PipelineStage(torch.nn.Identity(), 1, 2, device="cpu", mesh=native_mesh)
            stage.init(1)
            sender_layout = SimpleNamespace(alias_name=("tp",), rank_list=(0, 1, 3, 4))
            receive_ranks = stage._get_layout_rank_list(sender_layout, sender_rank=1)

        self.assertIsInstance(stage.mesh, DeviceMesh)
        self.assertIsInstance(stage.mesh.root_mesh, DeviceMesh)
        self.assertIs(stage.pp_group, pp_group)
        self.assertEqual(stage._global_rank(0), 1)
        self.assertEqual(receive_ranks, (2, 5, 6, 7))

    def test_torch_pp_mesh_excluding_this_rank_fails_before_group_lookup(self) -> None:
        """
        Feature: PipelineStage mesh membership.
        Description: Construct a stage outside a Torch mesh.
        Expectation: Report the missing rank before querying its process group.
        """
        mesh = Mock(spec=TorchDeviceMesh, ndim=1)
        mesh.get_coordinate.return_value = None

        with self.assertRaisesRegex(ValueError, "does not include the current rank 5"):
            PipelineStage(torch.nn.Identity(), 0, 2, device="cpu", mesh=mesh)

        mesh.get_group.assert_not_called()

    def test_hyper_pp_mesh_keeps_identity_and_counts_virtual_chunks(self) -> None:
        """
        Feature: PipelineStage virtual chunks.
        Description: Initialize four virtual stages on a HyperParallel mesh of two ranks.
        Expectation: The stage keeps its mesh and checks the local chunk count before P2P.
        """
        mesh = DeviceMesh("cpu", [1, 5], mesh_dim_names=("pp",), _init_backend=False)
        stage = PipelineStage(torch.nn.Identity(), 3, 4, device="cpu", mesh=mesh)

        with patch.object(mesh, "get_group") as get_group:
            with self.assertRaisesRegex(ValueError, "mesh size 2 with 1 local chunks must match stage_num=4"):
                stage.init(1)
            get_group.assert_not_called()
            stage.init(2)

        self.assertIs(stage.mesh, mesh)
        self.assertEqual(stage._global_rank(2), 1)
        self.assertEqual(stage._global_rank(3), 5)


class _FakeTensor:
    """Tensor metadata used without allocating framework tensors."""

    def __init__(self, shape: tuple[int, ...], dtype: str, requires_grad: bool) -> None:
        """Store the metadata consumed by pipeline P2P setup."""
        self.shape = shape
        self.dtype = dtype
        self.requires_grad = requires_grad


class _FakeDTensor(_FakeTensor):
    """DTensor metadata with a distinct local communication shape."""

    def __init__(self, shape: tuple[int, ...], local_shape: tuple[int, ...], dtype: str) -> None:
        """Store global and local shapes used by pipeline metadata extraction."""
        super().__init__(shape, dtype, requires_grad=True)
        self.local_shape = local_shape
        self.layout = object()
        self.local_tensor = _FakeTensor(local_shape, dtype, requires_grad=True)

    def to_local(self) -> _FakeTensor:
        """Expose the local tensor used by native P2P operations."""
        return self.local_tensor


def _make_stage(outputs: tuple[_FakeTensor, ...], micro_index: int = 0) -> PipelineStage:
    """Create a device-free stage with cached forward outputs."""
    stage = object.__new__(PipelineStage)
    stage.stage_index = 0
    stage.stage_num = 2
    stage.dst_stage = 1
    stage.device = "test_device"
    stage._has_backward = True
    stage._virtual_chunk_num = 1
    stage.grad_recv_info = {}
    stage._fwd_output_meta = {}
    stage.fwd_outputs_cache = {}
    stage.fwd_outputs_cache[micro_index] = outputs
    return stage


def test_backward_recv_buffer_is_allocated_when_recv_is_posted() -> None:
    """Reserve gradient slots at forward-send time and allocate them at backward-recv time."""
    detached_output = _FakeTensor((2,), "float32", requires_grad=False)
    grad_output = _FakeTensor((3, 4), "float64", requires_grad=True)
    recv_buffer = object()
    stage = _make_stage((detached_output, grad_output))

    with patch.object(stage, "_global_rank", return_value=1), \
            patch.object(stage, "_communicate_meta"), \
            patch.object(stage_module.torch, "empty", return_value=recv_buffer) as empty_mock:
        send_specs = stage.fwd_send_specs(0)

        assert empty_mock.call_count == 0, (
            f"FWD_SEND must not allocate a backward recv buffer: expected=0, got={empty_mock.call_count}"
        )
        assert len(send_specs) == 2, f"Expected two forward-send specs, got={len(send_specs)}"
        recv_infos = stage.grad_recv_info[0]
        assert len(recv_infos) == 1, f"Expected one gradient recv slot, got={len(recv_infos)}"
        assert recv_infos[0].buffer is None, f"Expected an unallocated recv slot, got={recv_infos[0].buffer}"

        recv_specs = stage.bwd_recv_specs(0)
        assert empty_mock.call_count == 1, (
            f"First BWD_RECV must allocate one buffer: expected=1, got={empty_mock.call_count}"
        )
        empty_mock.assert_called_once_with(grad_output.shape, dtype=grad_output.dtype, device=stage.device)
        assert len(recv_specs) == 1, f"Expected one backward-recv spec, got={len(recv_specs)}"
        op_type, tensor, peer = recv_specs[0]
        assert op_type == "irecv", f"Expected op_type=irecv, got={op_type}"
        assert tensor is recv_buffer, f"Expected recv_buffer={recv_buffer}, got={tensor}"
        assert peer == 1, f"Expected peer=1, got={peer}"

        repeated_specs = stage.bwd_recv_specs(0)
        assert empty_mock.call_count == 1, (
            f"Repeated specs construction must reuse the buffer: expected=1, got={empty_mock.call_count}"
        )
        assert repeated_specs[0][1] is recv_buffer, (
            f"Expected repeated spec to reuse recv_buffer={recv_buffer}, got={repeated_specs[0][1]}"
        )


def test_reused_micro_index_allocates_from_latest_output_meta() -> None:
    """Use the latest shape and dtype when a cleared micro-batch slot is reused next step."""
    first_output = _FakeTensor((2, 3), "float32", requires_grad=True)
    second_output = _FakeDTensor((10, 7), (5, 7), "float64")
    first_buffer = object()
    second_buffer = object()
    stage = _make_stage((first_output,))

    with patch.object(stage, "_global_rank", return_value=1), \
            patch.object(stage, "_communicate_meta"), \
            patch.object(stage_module, "DTensor", _FakeDTensor), \
            patch.object(stage_module.torch, "empty", side_effect=[first_buffer, second_buffer]) as empty_mock:
        stage.fwd_send_specs(0)
        first_specs = stage.bwd_recv_specs(0)
        stage._clear_recv_buffer(stage.grad_recv_info, 0)

        stage.fwd_outputs_cache[0] = (second_output,)
        stage.fwd_send_specs(0)
        assert empty_mock.call_count == 1, (
            f"Reused FWD_SEND must leave the recv slot empty: expected=1, got={empty_mock.call_count}"
        )
        second_specs = stage.bwd_recv_specs(0)

    assert first_specs[0][1] is first_buffer, (
        f"Expected first recv buffer={first_buffer}, got={first_specs[0][1]}"
    )
    assert second_specs[0][1] is second_buffer, (
        f"Expected second recv buffer={second_buffer}, got={second_specs[0][1]}"
    )
    second_call = empty_mock.call_args_list[1]
    assert second_call.args == (second_output.local_shape,), (
        f"Expected latest local-shape args={(second_output.local_shape,)}, got={second_call.args}"
    )
    assert second_call.kwargs == {"dtype": second_output.dtype, "device": stage.device}, (
        f"Expected latest dtype/device={{'dtype': {second_output.dtype}, 'device': {stage.device}}}, "
        f"got={second_call.kwargs}"
    )


def test_forward_specs_transport_local_dtensor_and_keep_layout_metadata() -> None:
    """Native c10d receives a local tensor while the stage retains its DTensor."""
    output = _FakeDTensor((8, 4), (4, 4), "float32")
    sender = _make_stage((output,))
    receiver = _make_stage(())
    receiver.src_stage = 0
    receiver.args_recv_info = {}
    recv_info = SimpleNamespace(buffer=output)

    with patch.object(stage_module, "DTensor", _FakeDTensor), \
            patch.object(sender, "_global_rank", return_value=1), \
            patch.object(sender, "_communicate_meta") as send_meta, \
            patch.object(receiver, "_global_rank", return_value=0), \
            patch.object(receiver, "_communicate_meta", return_value=[["tensor_meta"]]), \
            patch.object(receiver, "_construct_forward_recv_info", return_value=recv_info):
        send_specs = sender.fwd_send_specs(0)
        recv_specs = receiver.fwd_recv_specs(0)

    assert send_specs == [("isend", output.local_tensor, 1)]
    assert recv_specs == [("irecv", output.local_tensor, 0)]
    assert receiver.args_recv_info[0][0].buffer is output
    send_meta.assert_called_once_with(1, [[output.local_shape, output.dtype, output.layout, True]])
