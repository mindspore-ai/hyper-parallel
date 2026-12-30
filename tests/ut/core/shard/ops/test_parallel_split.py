# Copyright 2025-2026 Huawei Technologies Co., Ltd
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
"""parallel_split test"""
import os
import unittest
from unittest.mock import patch, MagicMock
import numpy as np

import torch

from tests.common.shard_signature import check_torch_signature
from hyper_parallel.core.dtensor.dtensor import DTensor, _build_layout, _LAYOUT_CACHE
from hyper_parallel.core.dtensor.placement_types import Partial, Shard, Replicate
from hyper_parallel.core.shard._op_dispatch import LayoutCacheManager
from hyper_parallel.core.shard.ops.parallel_split import (
    ChunkDistributedOp,
    SplitDistributedOp,
    SplitWithSizeDistributedOp,
    SplitTensorDistributedOp,
    TensorSplitDistributedOp,
)
from hyper_parallel.core.dtensor.device_mesh import (
    init_device_mesh,
    _DEVICE_MESH_MAP
)
from hyper_parallel.core.utils.communication import EXISTING_COMM_GROUPS


class TestParallelSplit(unittest.TestCase):
    """Unit tests for SplitDistributedOp, SplitWithSizeDistributedOp, and SplitTensorDistributedOp."""
    def setUp(self) -> None:
        """Set up test fixtures before each test method.

        Clears global caches to ensure test isolation and initializes
        the platform for testing.
        """
        EXISTING_COMM_GROUPS.clear()
        _DEVICE_MESH_MAP.clear()
        _LAYOUT_CACHE.clear()
        self.split_op = SplitDistributedOp("split")
        self.torch_split_op = SplitDistributedOp("split")
        self.split_with_size_op = SplitWithSizeDistributedOp("split_with_size")
        self.split_tensor_op = SplitTensorDistributedOp("split_tensor")
        self._utils_patcher = patch(
            "hyper_parallel.core.dtensor.device_mesh._utils"
        )
        self._mock_utils = self._utils_patcher.start()
        self._mock_utils.get_created_group.return_value = MagicMock()
        self.addCleanup(self._utils_patcher.stop)

    def tearDown(self) -> None:
        """Clean up after each test method."""
        EXISTING_COMM_GROUPS.clear()
        _DEVICE_MESH_MAP.clear()
        _LAYOUT_CACHE.clear()

    def _setup_mock_platform(self, mock_platform, world_size=8):
        """Configure common mock-platform attributes used across tests.

            Args:
                mock_platform: The MagicMock object injected by @patch.
                world_size: Value returned by mock_platform.get_world_size().
        """
        mock_platform.get_rank.return_value = 0
        mock_platform.get_world_size.return_value = world_size

    def _make_2x2x2_mesh(self, mock_platform):
        """Set up mock and return a standard 2x2x2 (dp, mp, cp) mesh via init_device_mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(
            device_type="npu",
            mesh_shape=(2, 2, 2),
            mesh_dim_names=("dp", "mp", "cp"),
            init_backend=False
        )

    def test_chunk_public_signatures(self) -> None:
        """Check the method, function and keyword forms on repeated dispatch."""
        data = torch.arange(20).reshape(4, 5)
        check_torch_signature(lambda x: x.chunk(2, dim=-1), data)
        check_torch_signature(lambda x: torch.chunk(input=x, chunks=3, dim=0), data)
        check_torch_signature(lambda x: x.chunk(3), data)
        check_torch_signature(lambda x: x.chunk(2, dim=1), torch.empty(4, 0))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_chunk_backward(self, mock_platform) -> None:
        """Check that both output views contribute to the correct input slice."""
        self._setup_mock_platform(mock_platform, world_size=2)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",), init_backend=False)
        local = torch.ones(2, 5, requires_grad=True)
        tensor = DTensor.from_local(local, mesh, (Shard(0),))
        left, right = tensor.chunk(2, dim=-1)
        (left.to_local().sum() - 2 * right.to_local().sum()).backward()
        torch.testing.assert_close(local.grad, torch.tensor([[1., 1., 1., -2., -2.]] * 2))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_chunk_explicit_metadata(self, mock_platform) -> None:
        """Keep view strides and update both output shapes without changing the input."""
        self._setup_mock_platform(mock_platform, world_size=2)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",), init_backend=False)
        for width, chunks in ((5, 2), (4, 3), (0, 3)):
            full = torch.empty(4, width)
            tensor = DTensor.from_local(full[:2], mesh, (Shard(0),), shape=full.shape, stride=full.stride())
            parts = tensor.chunk(chunks, dim=-1)
            expected = full.chunk(chunks, dim=-1)
            self.assertEqual(len(parts), len(expected))
            for part, ref in zip(parts, expected):
                self.assertEqual(part.shape, ref.shape)
                self.assertEqual(part.layout.tensor_shape, ref.shape)
                self.assertEqual(part.layout.tensor_stride, ref.stride())
                self.assertEqual(part.layout.tensor_dtype, ref.dtype)
            self.assertEqual(tensor.layout.tensor_shape, full.shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_chunk_shape_only_cache(self, mock_platform) -> None:
        """The same local rows and split width can belong to different global shapes."""
        self._setup_mock_platform(mock_platform, world_size=2)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",), init_backend=False)
        placement = (Shard(0, uneven_shard=True),)
        local = torch.arange(15).reshape(3, 5)
        for rows in (5, 6, 5):
            tensor = DTensor.from_local(local, mesh, placement, shape=(rows, 5))
            left, right = tensor.chunk(2, dim=1)
            self.assertEqual(left.shape, (rows, 3))
            self.assertEqual(right.shape, (rows, 2))
            self.assertEqual(left.placements, placement)
            self.assertEqual(right.placements, placement)
            torch.testing.assert_close(left.to_local(), local[:, :3])
            torch.testing.assert_close(right.to_local(), local[:, 3:])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_chunk_negative_shard_cold_cache(self, mock_platform) -> None:
        """A positive placement must not prime the cache for a negative one."""
        self._setup_mock_platform(mock_platform, world_size=2)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",), init_backend=False)
        cache = LayoutCacheManager.get_instance()
        self.addCleanup(cache.clear_cache)
        full = torch.arange(16).reshape(4, 4)
        replicated = DTensor.from_local(full, mesh, (Replicate(),))
        for dim in (-1, 1):
            _LAYOUT_CACHE.clear()
            cache.clear_cache()
            for axis in (-1, 1, -1):
                tensor = DTensor.from_local(full[:, :2], mesh, (Shard(axis),))
                with patch.object(DTensor, "redistribute", return_value=replicated) as gather:
                    left, right = tensor.chunk(2, dim=dim)
                gather.assert_called_once_with(mesh, (Replicate(),))
                self.assertEqual(left.placements, (Replicate(),))
                self.assertEqual(right.placements, (Replicate(),))
                torch.testing.assert_close(left.to_local(), full[:, :2])
                torch.testing.assert_close(right.to_local(), full[:, 2:])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_chunk_layouts(self, mock_platform) -> None:
        """Check chunk count, negative dimensions and layout independence against torch.chunk."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        op = ChunkDistributedOp("chunk")
        for placements in ((Shard(0), Replicate(), Replicate()), (Replicate(),) * 3):
            layout = _build_layout(mesh, placements, 2)
            for width, chunks in ((4, 2), (5, 2), (4, 3), (3, 5), (0, 3), (4, 1)):
                with self.subTest(width=width, chunks=chunks, placements=placements):
                    local = torch.empty(2, width)
                    tensor = MagicMock(layout=layout, shape=(4, width))
                    tensor.to_local.return_value = local
                    args, kwargs, cache = op.preprocess((), {"input": tensor, "chunks": chunks, "dim": -1})
                    self.assertIs(args[0], local)
                    self.assertEqual(args[1:], (chunks, -1))
                    self.assertEqual(kwargs, {})
                    result = op.infer_layout(cache)
                    self.assertEqual(len(result[0]), len(torch.chunk(local, chunks, dim=-1)))
                    for out in result[0]:
                        self.assertEqual(tuple(out.layout.placements), placements)
                        self.assertIsNot(out.layout, layout)
                    # The output axis is local, so no collective is required.
                    self.assertIsNone(op.get_expand_impl(torch.chunk, result, cache))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_chunk_preserves_unrelated_mesh_axes(self, mock_platform) -> None:
        """Gather only the mesh axis partitioning the split dimension."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        op = ChunkDistributedOp("chunk")
        layout = _build_layout(mesh, (Shard(0), Shard(1), Replicate()), 2)
        cache = [layout, -1, 3, (4, 4)]
        result = op.infer_layout(cache)
        self.assertEqual(len(result[0]), 2)
        for out in result[0]:
            self.assertEqual(tuple(out.layout.placements), (Shard(0), Replicate(), Replicate()))
            self.assertEqual(out.shape, (4, 2))
        self.assertEqual(tuple(layout.placements), (Shard(0), Shard(1), Replicate()))
        self.assertTrue(callable(op.get_expand_impl(torch.chunk, result, cache)))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_chunk_rejects_invalid_inputs(self, mock_platform) -> None:
        """Reject invalid requests before communication or native execution."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        op = ChunkDistributedOp("chunk")
        layout = _build_layout(mesh, (Replicate(),) * 3, 2)
        for dim in (-3, 2):
            with self.assertRaisesRegex(ValueError, "dimension should be in range"):
                op.infer_layout([layout, dim, 2, (4, 4)])
        for chunks in (0, -1):
            with self.assertRaisesRegex(ValueError, "chunks should be positive"):
                op.infer_layout([layout, 0, chunks, (4, 4)])
        partial = _build_layout(mesh, (Partial(), Replicate(), Replicate()), 2)
        with self.assertRaisesRegex(ValueError, "has Partial status"):
            op.infer_layout([partial, 0, 2, (4, 4)])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_infer_layout_normal(self, mock_platform):
        """
        Feature: Split operator layout inference under normal conditions
        Description: Test normal split where axis is not sharded
        Expectation: Output layouts are correctly generated with same tensor_map
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        input_layout = _build_layout(mesh, (Replicate(), Shard(0), Shard(2)), 3)
        axis = 1
        # split_size=2, input_shape=(12, 16, 20), output_num = ceil(16/2) = 8
        cache_values = [input_layout, axis, 8]

        infer_result = self.split_op.infer_layout(cache_values)
        output_layouts = infer_result[0]
        assert len(output_layouts) == 8, (
            f"Expected 8 output layouts, got {len(output_layouts)}"
        )
        assert all(layout.tensor_map == input_layout.tensor_map for layout in output_layouts), (
            f"Output tensor_map should match "
            f"input_tensor_map={input_layout.tensor_map}, "
            f"got {[l.tensor_map for l in output_layouts]}"
        )

        # Since `get_expand_impl` is not overridden, it returns None by default.
        # The same applies to other test classes, so it is unnecessary to test its return value.
        assert self.split_op.get_expand_impl(None, infer_result, cache_values) is None, (
            f"get_expand_impl should return None, "
            f"got {self.split_op.get_expand_impl(None, infer_result, cache_values)}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_infer_layout_invalid_axis(self, mock_platform):
        """
        Feature: Split operator layout inference with invalid axis
        Description: Test when trying to split a sharded axis (which is not allowed)
        Expectation: ValueError is raised
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        input_layout = _build_layout(mesh, (Replicate(), Shard(0), Shard(1)), 3)
        axis = 0
        cache_values = [input_layout, axis, 8]

        with self.assertRaisesRegex(ValueError, "can not split tensor at sharded axis"):
            self.split_op.infer_layout(cache_values)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_infer_layout_axis_out_of_range(self, mock_platform):
        """
        Feature: Test axis out of range
        Description: Test axis out of range
        Expectation: ValueError is raised
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        input_layout = _build_layout(mesh, (Replicate(), Replicate()), 2)
        axis = 5
        cache_values = [input_layout, axis, 2]

        with self.assertRaisesRegex(ValueError, "dimension should be in range"):
            self.split_op.infer_layout(cache_values)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_infer_layout_default_dim(self, mock_platform):
        """
        Feature: Split operator layout inference with default dim
        Description: When dim is not explicitly provided, it defaults to 0
        Expectation: Split works correctly on dim=0
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        input_layout = _build_layout(mesh, (Replicate(), Replicate()), 2)
        axis = 0
        cache_values = [input_layout, axis, 6]

        infer_result = self.split_op.infer_layout(cache_values)
        output_layouts = infer_result[0]
        assert len(output_layouts) == 6, (
            f"Expected 6 output layouts, got {len(output_layouts)}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_infer_layout_with_size(self, mock_platform):
        """
        Feature: Split operator layout inference with sections list
        Description: Test split using a list of section sizes
        Expectation: Output number matches the length of sections list
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        input_layout = _build_layout(mesh, (Replicate(), Shard(1), Replicate()), 3)
        axis = 2
        split_sections = [2, 3, 3]
        cache_values = [input_layout, axis, len(split_sections)]

        infer_result = self.split_with_size_op.infer_layout(cache_values)
        output_layouts = infer_result[0]

        assert len(output_layouts) == len(split_sections), (
            f"Expected {len(split_sections)} output layouts, got {len(output_layouts)}"
        )
        assert all(layout.tensor_map == input_layout.tensor_map for layout in output_layouts), (
            f"Output tensor_map should match "
            f"input_tensor_map={input_layout.tensor_map}, "
            f"got {[l.tensor_map for l in output_layouts]}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_infer_layout_with_size_invalid_axis(self, mock_platform):
        """
        Feature: Split operator layout inference with invalid axis
        Description: Test when trying to split a sharded axis (which is not allowed)
        Expectation: ValueError is raised
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        input_layout = _build_layout(mesh, (Replicate(), Shard(1), Replicate()), 3)
        axis = 1
        cache_values = [input_layout, axis, 3]

        with self.assertRaisesRegex(ValueError, "can not split tensor at sharded axis"):
            self.split_with_size_op.infer_layout(cache_values)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_split_tensor_infer_layout_with_remainder(self, mock_platform):
        """
        Feature: Split operator layout inference with non-divisible size
        Description: Test split when input shape is not divisible by split size
        Expectation: Output count includes an extra tensor for the remainder
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        input_layout = _build_layout(mesh, (Replicate(), Replicate(), Shard(2)), 3)
        axis = 1
        # split_size=3, input_shape[1]=7, output_num = 7//3 + 1 = 3
        cache_values = [input_layout, axis, 3]

        infer_result = self.split_tensor_op.infer_layout(cache_values)
        output_layouts = infer_result[0]

        assert len(output_layouts) == 3, (
            f"Expected 3 output layouts, got {len(output_layouts)}"
        )
        assert all(layout.tensor_map == input_layout.tensor_map for layout in output_layouts), (
            f"Output tensor_map should match "
            f"input_tensor_map={input_layout.tensor_map}, "
            f"got {[l.tensor_map for l in output_layouts]}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_split_tensor_infer_layout_with_remainder_invalid_axis(self, mock_platform):
        """
        Feature: Split operator layout inference with invalid axis
        Description: Test when trying to split a sharded axis (which is not allowed)
        Expectation: ValueError is raised
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        input_layout = _build_layout(mesh, (Replicate(), Replicate(), Shard(2)), 3)
        axis = 2
        cache_values = [input_layout, axis, 3]

        with self.assertRaisesRegex(ValueError, "can not split tensor at sharded axis"):
            self.split_tensor_op.infer_layout(cache_values)

    def test_torch_keyword_signatures(self) -> None:
        """Functional and method keywords retain Torch values, shapes and dtypes."""
        inputs = (
            torch.arange(6, dtype=torch.float32).reshape(2, 3),
        )
        calls = (
            lambda x: torch.split(tensor=x, split_size_or_sections=[1, 2], dim=1),
            lambda x: x.split(split_size=1, dim=1),
            lambda x: torch.tensor_split(input=x, sections=2, dim=1),
            lambda x: torch.tensor_split(input=x, indices=(1, 2), dim=1),
            lambda x: torch.tensor_split(input=x, tensor_indices_or_sections=torch.tensor([1]), dim=1),
            lambda x: torch.tensor_split(input=x, tensor_indices_or_sections=torch.tensor(2), dim=1),
            lambda x: x.tensor_split(sections=2, dim=1),
        )
        for index, call in enumerate(calls):
            with self.subTest(call=index):
                check_torch_signature(call, *inputs)




tensor_split_op = TensorSplitDistributedOp("tensor_split")


class TestParallelTensorSplit(unittest.TestCase):
    """Unit tests for TensorSplitDistributedOp."""

    def setUp(self):
        """Set up test fixtures before each test method."""
        EXISTING_COMM_GROUPS.clear()
        _DEVICE_MESH_MAP.clear()
        _LAYOUT_CACHE.clear()
        self._utils_patcher = patch(
            "hyper_parallel.core.dtensor.device_mesh._utils"
        )
        self._mock_utils = self._utils_patcher.start()
        self._mock_utils.get_created_group.return_value = MagicMock()
        self.addCleanup(self._utils_patcher.stop)

    def tearDown(self):
        """Clean up after each test method."""
        EXISTING_COMM_GROUPS.clear()
        _DEVICE_MESH_MAP.clear()
        _LAYOUT_CACHE.clear()

    def _setup_mock_platform(self, mock_platform, world_size=8):
        """Configure common mock-platform attributes used across tests."""
        mock_platform.get_rank.return_value = 0
        mock_platform.get_world_size.return_value = world_size

    def _make_2x4_mesh(self, mock_platform):
        """Set up mock and return a standard 2x4 (dp, mp) mesh via init_device_mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(device_type="npu", mesh_shape=(2, 4), mesh_dim_names=("dp", "mp"))

    def _make_2x2_mesh(self, mock_platform):
        """Set up mock and return a standard 2x2 (dp, mp) mesh via init_device_mesh."""
        self._setup_mock_platform(mock_platform, world_size=4)
        return init_device_mesh(device_type="npu", mesh_shape=(2, 2), mesh_dim_names=("dp", "mp"))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_tensor_split_integer_default_dim(self, mock_platform):
        """
        Feature: Basic tensor_split with integer sections
        Description: Split tensor into 3 sections with default dim=0.
        Expectation: Output contains 3 identical layouts, dim 0 must be unsharded.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Replicate(), Shard(1))
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, 0, 3]
        infer_result = tensor_split_op.infer_layout(cache_values)
        output_layouts = infer_result[0]

        assert len(output_layouts) == 3, (
            f"Expected 3 output layouts, got {len(output_layouts)}"
        )
        for out_layout in output_layouts:
            expected_tm = x_layout.to_dict()["tensor_map"]
            actual_tm = out_layout.to_dict()["tensor_map"]
            assert actual_tm == expected_tm, (
                f"Output layout should be identical to the input layout, "
                f"expected={expected_tm}, got={actual_tm}"
            )

        # Since `get_expand_impl` is not overridden, it returns None by default.
        # The same applies to other test classes, so it is unnecessary to test its return value.
        assert tensor_split_op.get_expand_impl(None, infer_result, cache_values) is None, (
            f"get_expand_impl should return None, "
            f"got {tensor_split_op.get_expand_impl(None, infer_result, cache_values)}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_tensor_split_tuple_specific_dim(self, mock_platform):
        """
        Feature: tensor_split with tuple/list indices and specific dim
        Description: Split tensor using list indices [1, 3] on dim=1.
        Expectation: Output contains len(indices) + 1 = 3 identical layouts.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, 1, 3]
        infer_result = tensor_split_op.infer_layout(cache_values)
        output_layouts = infer_result[0]

        assert len(output_layouts) == 3, (
            f"Expected 3 output layouts, got {len(output_layouts)}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_tensor_split_negative_dim(self, mock_platform):
        """
        Feature: tensor_split with negative dimension
        Description: Split tensor using negative dim (-1) which resolves to the last dimension.
        Expectation: Operator accurately calculates the true dimension and infers correctly.
        """
        mesh = self._make_2x2_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, -1, 2]
        infer_result = tensor_split_op.infer_layout(cache_values)
        output_layouts = infer_result[0]

        assert len(output_layouts) == 2, (
            f"Expected 2 output layouts, got {len(output_layouts)}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_tensor_split_1d_tensor(self, mock_platform):
        """
        Feature: tensor_split with 1D tensor as indices
        Description: Split tensor using a 1D tensor (mocked) for indices_or_sections.
        Expectation: Output contains shape[0] + 1 identical layouts.
        """
        mesh = self._make_2x2_mesh(mock_platform)
        x_placements = (Replicate(), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, 0, 5]
        infer_result = tensor_split_op.infer_layout(cache_values)
        output_layouts = infer_result[0]

        assert len(output_layouts) == 5, (
            f"Expected 5 output layouts, got {len(output_layouts)}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_tensor_split_sharded_dim_error(self, mock_platform):
        """
        Feature: Error handling for splitting on a sharded dimension
        Description: Attempt to split along an axis that is actively sharded across the device mesh.
        Expectation: ValueError is raised.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, 0, 2]
        with self.assertRaisesRegex(ValueError, r"can not split tensor at sharded axis\[0\]"):
            tensor_split_op.infer_layout(cache_values)

    def test_tensor_split_invalid_type_error(self):
        """
        Feature: Error handling for invalid indices_or_sections type
        Description: Pass a string type as indices_or_sections.
        Expectation: TypeError is raised from preprocess.
        """
        mock_input = MagicMock()
        mock_input.to_local.return_value = "local_tensor"
        mock_input.layout = MagicMock()

        error_msg = "indices_or_sections must be an integer"
        with self.assertRaisesRegex(TypeError, error_msg):
            tensor_split_op.preprocess((mock_input, "invalid_string"), {})

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_tensor_split_out_of_bounds_dim(self, mock_platform):
        """
        Feature: Error handling for out of bounds dimension
        Description: Pass a dimension index that exceeds the tensor's rank.
        Expectation: ValueError is raised.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Replicate(), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, 2, 2]
        with self.assertRaisesRegex(ValueError, r"dimension should be in range \[0, 2\), but got 2."):
            tensor_split_op.infer_layout(cache_values)


if __name__ == "__main__":
    unittest.main()
