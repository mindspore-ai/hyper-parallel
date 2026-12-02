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
"""parallel_squeeze test"""
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

import torch

from tests.common.shard_signature import check_torch_signature
from hyper_parallel.core.dtensor.dtensor import _build_layout, _LAYOUT_CACHE
from hyper_parallel.core.dtensor.placement_types import Shard, Replicate
from hyper_parallel.core.shard.ops.parallel_squeeze import SqueezeDistributedOp
from hyper_parallel.core.dtensor.device_mesh import (
    init_device_mesh,
    _DEVICE_MESH_MAP
)
from hyper_parallel.core.utils.communication import EXISTING_COMM_GROUPS


class TestParallelSqueeze(unittest.TestCase):
    """Unit tests for SqueezeDistributedOp."""
    def setUp(self):
        """Set up test fixtures before each test method.

        Clears global caches to ensure test isolation and initializes
        the platform for testing.
        """
        EXISTING_COMM_GROUPS.clear()
        _DEVICE_MESH_MAP.clear()
        _LAYOUT_CACHE.clear()
        self.op = SqueezeDistributedOp("Squeeze")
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
        """Configure common mock-platform attributes used across tests.

            Args:
                mock_platform: The MagicMock object injected by @patch.
                world_size: Value returned by mock_platform.get_world_size().
        """
        mock_platform.get_rank.return_value = 0
        mock_platform.get_world_size.return_value = world_size

    def _make_2x2x2_mesh(self, mock_platform):
        """Set up mock and return a standard 2x2x2 (dp, cp, mp) mesh via init_device_mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(
            device_type="npu",
            mesh_shape=(2, 2, 2),
            mesh_dim_names=("dp", "cp", "mp"),
            init_backend=False
        )

    def _run_scenario(self, x_layout, expected_map, axis, input_shape):
        """Infer layout of Squeeze operator"""
        cache_values = [x_layout, axis, input_shape]
        output_layouts, extra_info = self.op.infer_layout(cache_values)
        output_layout = output_layouts[0]
        actual_map = output_layout.tensor_map
        assert actual_map == expected_map, (
            f"Squeeze failed. Expected {expected_map}, got {actual_map}"
        )

        # Since `get_expand_impl` is not overridden, it returns None by default.
        # The same applies to other test classes, so it is unnecessary to test its return value.
        infer_result = (output_layouts, extra_info)
        assert self.op.get_expand_impl(None, infer_result, cache_values) is None, (
            f"get_expand_impl test failed. Expected None, "
            f"got {self.op.get_expand_impl(None, infer_result, cache_values)}"
        )

    def test_squeeze_preprocess(self):
        """
        Feature: preprocess.
        Description: convert DTensor inputs to local args and collect layout, axis, and shape cache.
        Expectation: local args are positional and kwargs are empty.
        """
        x_layout = MagicMock()
        local_tensor = MagicMock()
        input_tensor = MagicMock()
        input_tensor.layout = x_layout
        input_tensor.shape = (8, 1, 4)
        input_tensor.to_local.return_value = local_tensor

        local_args, local_kwargs, cache_values = self.op.preprocess((input_tensor,), {})
        assert local_args == (local_tensor,)
        assert not local_kwargs
        assert cache_values == [x_layout, None, (8, 1, 4)]

        local_args, local_kwargs, cache_values = self.op.preprocess((input_tensor, 1), {})
        assert local_args == (local_tensor, 1)
        assert not local_kwargs
        assert cache_values == [x_layout, 1, (8, 1, 4)]

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_data_parallel_1(self, mock_platform):
        """
        Feature: Data parallel.
        Description: remove singleton dimension at position 1, axis=1.
        Expectation: singleton dimension removed, DP dimension at position 0 remains.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)
        input_shape = [8, 1, 4]

        self._run_scenario(x_layout, expected_map=(2, -1), axis=1, input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_model_parallel_2(self, mock_platform):
        """
        Feature: Model parallel.
        Description: remove singleton dimension before mp axis, axis=0.
        Expectation: singleton dimension removed, MP dimension at position 0.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Replicate(), Replicate(), Shard(2)), 3)
        input_shape = [1, 1, 8]

        self._run_scenario(x_layout, expected_map=(-1, 0), axis=0, input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_hybrid_parallel_3(self, mock_platform):
        """
        Feature: Hybrid parallel.
        Description: remove singleton dimension in middle, axis=1.
        Expectation: singleton dimension removed, DP at position 0, CP at position 1, MP at position 2.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Shard(2), Shard(3)), 4)
        input_shape = [8, 1, 4, 2]

        self._run_scenario(x_layout, expected_map=(2, 1, 0), axis=1, input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_remove_at_end_4(self, mock_platform):
        """
        Feature: Remove singleton at end.
        Description: remove singleton dimension at the end, axis=-1.
        Expectation: last singleton dimension removed.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Shard(1), Shard(2), Replicate()), 4)
        input_shape = [8, 4, 2, 1]

        self._run_scenario(x_layout, expected_map=(2, 1, 0), axis=-1, input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_negative_axis_5(self, mock_platform):
        """
        Feature: Negative axis indexing.
        Description: axis=-2 for rank-3 input with singleton at position 1, equivalent to axis=1.
        Expectation: singleton dimension at position 1 removed.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Shard(2)), 3)
        input_shape = [8, 1, 2]

        self._run_scenario(x_layout, expected_map=(2, 0), axis=-2, input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_all_singletons_6(self, mock_platform):
        """
        Feature: Remove all singleton dimensions.
        Description: no axis specified, squeeze all singleton dimensions.
        Expectation: all shape=1 dimensions removed.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(1), Shard(3), Shard(5)), 7)
        input_shape = [1, 8, 1, 4, 1, 2, 1]

        self._run_scenario(x_layout, expected_map=(2, 1, 0), axis=None, input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_multiple_axes_7(self, mock_platform):
        """
        Feature: Remove multiple singleton dimensions.
        Description: specify multiple axes to squeeze.
        Expectation: specified singleton dimensions removed.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(1), Shard(3), Shard(5)), 6)
        input_shape = [1, 8, 1, 4, 1, 2]

        self._run_scenario(x_layout, expected_map=(2, 1, 0), axis=[0, 2, 4], input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_no_singletons_8(self, mock_platform):
        """
        Feature: No singleton dimensions to remove.
        Description: try to squeeze distributed dimensions.
        Expectation: ValueError should be raised.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Shard(1), Shard(2)), 3)
        input_shape = [8, 4, 2]

        with self.assertRaises(ValueError):
            self._run_scenario(x_layout, expected_map=(), axis=1, input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_scalar_9(self, mock_platform):
        """
        Feature: Squeeze scalar.
        Description: squeeze all dimensions from scalar (rank-0).
        Expectation: scalar remains scalar (empty tensor map).
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (), 0)
        input_shape = []

        self._run_scenario(x_layout, expected_map=(), axis=None, input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_invalid_axis_10(self, mock_platform):
        """
        Feature: Invalid axis.
        Description: axis out of valid range.
        Expectation: raise ValueError.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Shard(2)), 3)
        input_shape = [8, 1, 2]

        with self.assertRaises(ValueError):
            self._run_scenario(x_layout, expected_map=(), axis=5, input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_negative_axes_list_11(self, mock_platform):
        """
        Feature: Multiple negative axes.
        Description: specify multiple negative axes to squeeze.
        Expectation: specified singleton dimensions removed.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(1), Shard(3), Shard(5)), 6)
        input_shape = [1, 8, 1, 4, 1, 2]

        self._run_scenario(x_layout, expected_map=(2, 1, 0), axis=[-6, -4, -2], input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_mixed_axes_12(self, mock_platform):
        """
        Feature: Mixed positive and negative axes.
        Description: specify mixed positive and negative axes.
        Expectation: specified singleton dimensions removed.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(1), Shard(3), Shard(5)), 6)
        input_shape = [1, 8, 1, 4, 1, 2]

        self._run_scenario(x_layout, expected_map=(2, 1, 0), axis=[0, -4, 4], input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_partial_axes_13(self, mock_platform):
        """
        Feature: Partial axes removal.
        Description: squeeze only some singleton dimensions.
        Expectation: only specified singleton dimensions removed.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(1), Shard(3), Shard(5)), 7)
        input_shape = [1, 8, 1, 4, 1, 2, 1]

        self._run_scenario(x_layout, expected_map=(2, 1, 0, -1), axis=[0, 2, 4], input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_shape_not_one_14(self, mock_platform):
        """
        Feature: Try to squeeze dimension with shape not equal to 1.
        Description: axis specified but shape is not 1.
        Expectation: ValueError should be raised.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Shard(1), Shard(2)), 3)
        input_shape = [8, 4, 2]

        with self.assertRaises(ValueError):
            self._run_scenario(x_layout, expected_map=(), axis=0, input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_distributed_dimension_15(self, mock_platform):
        """
        Feature: Try to squeeze distributed dimension.
        Description: axis specified for a dimension that is distributed.
        Expectation: ValueError should be raised.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Shard(1), Shard(2)), 3)
        input_shape = [8, 1, 2]

        with self.assertRaises(ValueError):
            self._run_scenario(x_layout, expected_map=(), axis=1, input_shape=input_shape)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_no_input_shapes_16(self, mock_platform):
        """
        Feature: No input_shapes provided.
        Description: extra_args doesn't contain input_shapes.
        Expectation: ValueError should be raised.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Shard(1), Shard(2)), 3)

        with self.assertRaises(ValueError):
            self.op.infer_layout([])

        with self.assertRaises(ValueError):
            self.op.infer_layout([x_layout, 1])

        with self.assertRaises(ValueError):
            self.op.infer_layout([x_layout, None, None])

        with self.assertRaises(ValueError):
            self.op.infer_layout([x_layout, None, 1])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_squeeze_scalar_with_axis_17(self, mock_platform):
        """
        Feature: Try to specify axis for scalar.
        Description: axis specified for scalar input.
        Expectation: ValueError should be raised.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (), 0)
        input_shape = []

        with self.assertRaises(ValueError):
            self.op.infer_layout([x_layout, 0, input_shape])

    def test_torch_keyword_signatures(self) -> None:
        """Functional and method keywords retain Torch values, shapes and dtypes."""
        inputs = (
            torch.ones(2, 1, 3, 1),
        )
        calls = (
            lambda x: torch.squeeze(input=x, dim=1),
            lambda x: x.squeeze(dim=(1, 3)),
        )
        for index, call in enumerate(calls):
            with self.subTest(call=index):
                check_torch_signature(call, *inputs)


if __name__ == "__main__":
    unittest.main()
