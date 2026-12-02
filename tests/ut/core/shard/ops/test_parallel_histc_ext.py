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
"""
Unit tests for HistcExtDistributedOp.
"""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import torch

from tests.common.shard_signature import check_torch_signature
from hyper_parallel.core.dtensor.dtensor import _LAYOUT_CACHE, _build_layout
from hyper_parallel.core.dtensor.placement_types import Shard, Replicate
from hyper_parallel.core.shard.ops.parallel_histc_ext import HistcExtDistributedOp
from hyper_parallel.core.dtensor.device_mesh import (
    init_device_mesh,
    _DEVICE_MESH_MAP,
)
from hyper_parallel.core.utils.communication import EXISTING_COMM_GROUPS

op = HistcExtDistributedOp("HistcExt")


class TestHistcExt(unittest.TestCase):
    """Unit tests for HistcExtDistributedOp."""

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

    def _setup_mock_platform(self, mock_platform, world_size=8):
        """Configure common mock-platform attributes used across tests."""
        mock_platform.get_rank.return_value = 0
        mock_platform.get_world_size.return_value = world_size

    def _make_2x4_mesh(self, mock_platform):
        """Set up mock and return a standard 2x4 (dp, mp) mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(
            device_type="npu",
            mesh_shape=(2, 4),
            mesh_dim_names=("dp", "mp"),
            init_backend=False,
        )

    def _make_8_mesh(self, mock_platform, mesh_dim_name="dp"):
        """Set up mock and return a standard 8-element mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(
            device_type="npu",
            mesh_shape=(8,),
            mesh_dim_names=(mesh_dim_name,),
            init_backend=False,
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_histc_ext_data_parallel_success(self, mock_platform):
        """Test HistcExt with data parallel sharding."""
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, 100, 0, 3]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert output_layout.tensor_map == (-1,), (
            f"Data Parallel test failed. Expected (-1,), "
            f"got {output_layout.tensor_map}"
        )

        assert output_layout.is_partial(), (
            "Output should have partial state when input is sharded"
        )
        assert output_layout.partial == ["sum", None], (
            f"Partial state mismatch. Expected ['sum', None], "
            f"got {output_layout.partial}"
        )

        # Since get_expand_impl is not overridden, it returns None by default.
        # The same applies to other test methods, so it is unnecessary to test its return value elsewhere.
        assert op.get_expand_impl(None, (output_layouts, None), cache_values) is None, (
            f"get_expand_impl should return None for HistcExt, "
            f"but got {op.get_expand_impl(None, (output_layouts, None), cache_values)}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_histc_ext_model_parallel_success(self, mock_platform):
        """Test HistcExt with model parallel sharding."""
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Replicate(), Shard(1))
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, 50, 0, 10]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert output_layout.tensor_map == (-1,), (
            f"Model Parallel test failed. Expected (-1,), "
            f"got {output_layout.tensor_map}"
        )

        assert output_layout.is_partial(), (
            "Output should have partial state when input is sharded"
        )
        assert output_layout.partial == [None, "sum"], (
            f"Partial state mismatch. Expected [None, 'sum'], "
            f"got {output_layout.partial}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_histc_ext_hybrid_parallel_success(self, mock_platform):
        """Test HistcExt with hybrid parallel sharding."""
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Shard(1))
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, 200, -5, 5]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert output_layout.tensor_map == (-1,), (
            f"Hybrid Parallel test failed. Expected (-1,), "
            f"got {output_layout.tensor_map}"
        )

        assert output_layout.is_partial(), (
            "Output should have partial state when input is sharded"
        )
        assert output_layout.partial == ["sum", "sum"], (
            f"Partial state mismatch. Expected ['sum', 'sum'], "
            f"got {output_layout.partial}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_histc_ext_all_replicated(self, mock_platform):
        """Test HistcExt with all replicated input."""
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Replicate(), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, 100, 0, 3]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert output_layout.tensor_map == (-1,), (
            f"All Replicated test failed. Expected (-1,), "
            f"got {output_layout.tensor_map}"
        )

        assert not output_layout.is_partial(), (
            "Output should not have partial state when input is replicated"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_histc_ext_3d_tensor(self, mock_platform):
        """Test HistcExt with 3D tensor input."""
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Shard(2))
        x_layout = _build_layout(mesh, x_placements, 3)

        cache_values = [x_layout, 100, 0, 3]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert output_layout.tensor_map == (-1,), (
            f"3D tensor test failed. Expected (-1,), "
            f"got {output_layout.tensor_map}"
        )

        assert output_layout.is_partial(), (
            "Output should have partial state for 3D sharded input"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_histc_ext_single_mesh_dim(self, mock_platform):
        """Test HistcExt with single mesh dimension."""
        mesh = self._make_8_mesh(mock_platform, "dp")
        x_placements = (Shard(0),)
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, 100, 0, 3]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert output_layout.tensor_map == (-1,), (
            f"Single mesh dimension test failed. Expected (-1,), "
            f"got {output_layout.tensor_map}"
        )

        assert output_layout.is_partial(), (
            "Output should have partial state for sharded input"
        )
        assert output_layout.partial == ["sum"], (
            f"Partial state mismatch. Expected ['sum'], "
            f"got {output_layout.partial}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_histc_ext_partial_input_raises_error(self, mock_platform):
        """Test error when input has Partial status."""
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Replicate(), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)
        x_layout.set_partial_by_dev_axis("dp", "sum")
        cache_values = [x_layout, 100, 0, 3]

        with self.assertRaisesRegex(ValueError, "Partial status"):
            op.infer_layout(cache_values)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_histc_ext_default_parameters(self, mock_platform):
        """Test HistcExt with default parameters (bins=100, min=0, max=0)."""
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, 100, 0, 0]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert output_layout.tensor_map == (-1,), (
            f"Default parameters test failed. Expected (-1,), "
            f"got {output_layout.tensor_map}"
        )

        assert output_layout.is_partial(), (
            "Output should have partial state with default parameters"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_histc_ext_partial_bins_parameter(self, mock_platform):
        """Test HistcExt with custom bins and default min/max."""
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, 50, 0, 0]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert output_layout.tensor_map == (-1,), (
            f"Partial bins parameter test failed. Expected (-1,), "
            f"got {output_layout.tensor_map}"
        )

        assert output_layout.is_partial(), (
            "Output should have partial state with partial parameters"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_histc_ext_invalid_input_layout_failure(self, mock_platform):
        """Test error when input layout is None."""
        self._setup_mock_platform(mock_platform, world_size=8)

        with self.assertRaisesRegex(ValueError, "input layout should not be None"):
            op.infer_layout([None, 100, 0, 3])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_histc_ext_invalid_bins_type_failure(self, mock_platform):
        """Test error when bins is not an integer."""
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        with self.assertRaisesRegex(ValueError, "bins should be an integer"):
            op.infer_layout([x_layout, "100", 0, 3])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_histc_ext_invalid_bins_value_failure(self, mock_platform):
        """Test error when bins is not positive."""
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        with self.assertRaisesRegex(ValueError, "bins should be a positive integer"):
            op.infer_layout([x_layout, 0, 0, 3])

        with self.assertRaisesRegex(ValueError, "bins should be a positive integer"):
            op.infer_layout([x_layout, -10, 0, 3])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_histc_ext_invalid_min_max_failure(self, mock_platform):
        """Test error when min > max."""
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        with self.assertRaisesRegex(ValueError, "min should be less than or equal to max"):
            op.infer_layout([x_layout, 100, 5, 3])

    def test_torch_keyword_signatures(self) -> None:
        """Functional and method keywords retain Torch values, shapes and dtypes."""
        inputs = (
            torch.arange(6, dtype=torch.float32).reshape(2, 3),
        )
        calls = (
            lambda x: torch.histc(input=x, bins=4, min=0, max=6),
            lambda x: x.histc(bins=4, min=0, max=6),
        )
        for index, call in enumerate(calls):
            with self.subTest(call=index):
                check_torch_signature(call, *inputs)


if __name__ == '__main__':
    unittest.main()
