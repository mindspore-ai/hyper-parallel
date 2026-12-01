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
"""parallel_unbind test"""
import unittest
from unittest.mock import MagicMock, patch

import torch

from tests.common.shard_signature import check_torch_signature
from hyper_parallel.core.dtensor.device_mesh import (
    _DEVICE_MESH_MAP,
    init_device_mesh,
)
from hyper_parallel.core.dtensor.dtensor import _LAYOUT_CACHE, _build_layout
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.core.shard.ops.parallel_unbind import UnbindDistributedOp
from hyper_parallel.core.utils.communication import EXISTING_COMM_GROUPS

op = UnbindDistributedOp("unbind")


class TestParallelUnbind(unittest.TestCase):
    """Unit tests for UnbindDistributedOp."""

    def setUp(self) -> None:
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

    def tearDown(self) -> None:
        """Clean up after each test method."""
        EXISTING_COMM_GROUPS.clear()
        _DEVICE_MESH_MAP.clear()
        _LAYOUT_CACHE.clear()

    @staticmethod
    def _setup_mock_platform(mock_platform, world_size=8):
        """Configure common mock-platform attributes used across tests."""
        mock_platform.get_rank.return_value = 0
        mock_platform.get_world_size.return_value = world_size

    def _make_2x4_mesh(self, mock_platform):
        """Set up mock and return a standard 2x4 (dp, mp) mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(device_type="npu", mesh_shape=(2, 4), mesh_dim_names=("dp", "mp"))

    def _make_2x2x2_mesh(self, mock_platform, mesh_dim_names=("dp", "tp", "mp")):
        """Set up mock and return a standard 2x2x2 mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(device_type="npu", mesh_shape=(2, 2, 2), mesh_dim_names=mesh_dim_names)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_unbind_layout_inference_dim0(self, mock_platform):
        """
        Feature: Unbind on unsharded dimension 0.
        Description: Unbind input (3, 8) on dim 0. Dim 0 is unsharded, Dim 1 is sharded.
        Expectation: Return tuple of layouts, size equals dim 0 size. Remaining dimension preserves sharding.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Replicate(), Shard(1)), 2)
        input_shape = (3, 8)

        cache_values = [x_layout, input_shape, 0]
        output_layouts, _ = op.infer_layout(cache_values)

        self.assertIsInstance(output_layouts, tuple)
        self.assertEqual(len(output_layouts), 3)

        expected_map = (0,)
        for layout in output_layouts:
            self.assertEqual(layout.to_dict()["tensor_map"], expected_map)

        self.assertIsNone(op.get_expand_impl(None, (output_layouts, None), cache_values))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_unbind_layout_inference_dim1(self, mock_platform):
        """
        Feature: Unbind on unsharded dimension 1.
        Description: Unbind input (4, 4) on dim 1. Dim 0 is sharded, Dim 1 is unsharded.
        Expectation: Return tuple of layouts. Dim 0 preserves sharding.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate()), 2)
        input_shape = (4, 4)

        cache_values = [x_layout, input_shape, 1]
        output_layouts, _ = op.infer_layout(cache_values)

        self.assertEqual(len(output_layouts), 4)

        expected_map = (1,)
        for layout in output_layouts:
            self.assertEqual(layout.to_dict()["tensor_map"], expected_map)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_unbind_layout_inference_negative_dim(self, mock_platform):
        """
        Feature: Unbind with negative dimension.
        Description: Unbind input (2, 4, 8) on dim -1. Only last dim is unsharded.
        Expectation: Correctly resolves negative index and infers layout.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Shard(1), Replicate()), 3)
        input_shape = (2, 4, 8)

        cache_values = [x_layout, input_shape, -1]
        output_layouts, _ = op.infer_layout(cache_values)

        self.assertEqual(len(output_layouts), 8)

        expected_map = (2, 1)
        for layout in output_layouts:
            self.assertEqual(layout.to_dict()["tensor_map"], expected_map)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_unbind_layout_sharded_dim_error(self, mock_platform):
        """
        Feature: Unbind sharded dimension error.
        Description: Attempt to unbind a dimension that is currently sharded.
        Expectation: ValueError raised.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate()), 2)
        input_shape = (4, 4)

        cache_values = [x_layout, input_shape, 0]
        with self.assertRaisesRegex(ValueError, "Unbinding a sharded dimension is not supported"):
            op.infer_layout(cache_values)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_unbind_layout_dim_out_of_range(self, mock_platform):
        """
        Feature: Unbind dimension out of range.
        Description: Attempt to unbind a dimension index larger than rank.
        Expectation: ValueError raised.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Replicate(), Replicate()), 2)
        input_shape = (4, 4)

        cache_values = [x_layout, input_shape, 2]
        with self.assertRaisesRegex(ValueError, "dimension out of range"):
            op.infer_layout(cache_values)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_unbind_preprocess(self, mock_platform):
        """
        Feature: Unbind preprocess.
        Description: Verify preprocess extracts layout, shape, dim and local tensor.
        Expectation: local_args contains local tensors, cache_values has [layout, shape, dim].
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Replicate(), Shard(1)), 2)

        mock_tensor = MagicMock()
        mock_tensor.layout = x_layout
        mock_tensor.shape = (3, 8)
        mock_local = MagicMock()
        mock_tensor.to_local.return_value = mock_local

        local_args, local_kwargs, cache_values = op.preprocess((mock_tensor, 0), {})

        self.assertIs(local_args[0], mock_local)
        self.assertEqual(local_args[1], 0)
        self.assertFalse(local_kwargs)
        self.assertIs(cache_values[0], x_layout)
        self.assertEqual(cache_values[1], (3, 8))
        self.assertEqual(cache_values[2], 0)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_unbind_preprocess_default_dim(self, mock_platform):
        """
        Feature: Unbind preprocess with default dim.
        Description: Verify preprocess defaults dim to 0 when not provided.
        Expectation: cache_values[2] defaults to 0.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Replicate(), Shard(1)), 2)

        mock_tensor = MagicMock()
        mock_tensor.layout = x_layout
        mock_tensor.shape = (3, 8)
        mock_local = MagicMock()
        mock_tensor.to_local.return_value = mock_local

        local_args, local_kwargs, cache_values = op.preprocess((mock_tensor,), {})

        self.assertIs(local_args[0], mock_local)
        self.assertFalse(local_kwargs)
        self.assertEqual(cache_values[2], 0)

    def test_torch_keyword_signatures(self) -> None:
        """Functional and method keywords retain Torch values, shapes and dtypes."""
        inputs = (
            torch.arange(6, dtype=torch.float32).reshape(2, 3),
        )
        calls = (
            lambda x: torch.unbind(input=x, dim=1),
            lambda x: x.unbind(dim=1),
        )
        for index, call in enumerate(calls):
            with self.subTest(call=index):
                check_torch_signature(call, *inputs)


if __name__ == "__main__":
    unittest.main()
