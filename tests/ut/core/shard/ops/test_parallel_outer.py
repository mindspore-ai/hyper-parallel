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
"""parallel_outer test"""
import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import torch

from tests.common.shard_signature import check_torch_signature
from hyper_parallel.core.dtensor.dtensor import _build_layout, _LAYOUT_CACHE
from hyper_parallel.core.dtensor.placement_types import Shard, Replicate
from hyper_parallel.core.shard.ops.parallel_outer import OuterDistributedOp
from hyper_parallel.core.dtensor.device_mesh import (
    init_device_mesh,
    _DEVICE_MESH_MAP
)
from hyper_parallel.core.utils.communication import EXISTING_COMM_GROUPS

op = OuterDistributedOp("outer")


class TestParallelOuter(unittest.TestCase):
    """Unit tests for OuterDistributedOp."""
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
        """Set up mock and return a standard 2x4 (dp, tp) mesh via init_device_mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(device_type="npu", mesh_shape=(2, 4), mesh_dim_names=("dp", "tp"))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_outer_layout_inference_both_replicated(self, mock_platform):
        """
        Feature: Outer product with fully replicated inputs
        Description: Compute outer product of two 1-D tensors that are fully replicated.
        Expectation: Output layout is a 2-D tensor that is fully replicated.
        """
        mesh = self._make_2x4_mesh(mock_platform)

        x1_placements = (Replicate(), Replicate())
        x2_placements = (Replicate(), Replicate())

        x1_layout = _build_layout(mesh, x1_placements, 1)
        x2_layout = _build_layout(mesh, x2_placements, 1)

        cache_values = [x1_layout, x2_layout]
        output_layouts, extra_info = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        expected_map = (-1, -1)
        assert output_layout.to_dict()["tensor_map"] == expected_map, (
            f"Replicated outer failed. Expected {expected_map}, "
            f"got {output_layout.to_dict()['tensor_map']}"
        )

        # Since `get_expand_impl` is not overridden, it returns None by default.
        # The same applies to other test classes, so it is unnecessary to test its return value.
        assert op.get_expand_impl(None, (output_layouts, None), cache_values) is None, (
            f"get_expand_impl test failed. Expected None, "
            f"got {op.get_expand_impl(None, (output_layouts, None), cache_values)}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_outer_layout_inference_orthogonal_sharding(self, mock_platform):
        """
        Feature: Outer product with orthogonal sharding
        Description: Compute outer product of two 1-D tensors sharded on different mesh dimensions.
        Expectation: Output layout inherits dim0 sharding from input1 and dim1 sharding from input2.
        """
        mesh = self._make_2x4_mesh(mock_platform)

        x1_placements = (Shard(0), Replicate())
        x1_layout = _build_layout(mesh, x1_placements, 1)

        x2_placements = (Replicate(), Shard(0))
        x2_layout = _build_layout(mesh, x2_placements, 1)

        cache_values = [x1_layout, x2_layout]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        expected_map = (1, 0)
        assert output_layout.to_dict()["tensor_map"] == expected_map, (
            f"Orthogonal sharding failed. Expected {expected_map}, "
            f"got {output_layout.to_dict()['tensor_map']}"
        )
        # No need to verify get_expand_impl here - already verified in
        # test_outer_layout_inference_both_replicated

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_outer_layout_inference_partial_sharding(self, mock_platform):
        """
        Feature: Outer product with partial sharding
        Description: Compute outer product where only the first input is sharded.
        Expectation: Output inherits sharding for dim0, and is unsharded for dim1.
        """
        mesh = self._make_2x4_mesh(mock_platform)

        x1_placements = (Shard(0), Replicate())
        x1_layout = _build_layout(mesh, x1_placements, 1)

        x2_placements = (Replicate(), Replicate())
        x2_layout = _build_layout(mesh, x2_placements, 1)

        cache_values = [x1_layout, x2_layout]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        expected_map = (1, -1)
        assert output_layout.to_dict()["tensor_map"] == expected_map, (
            f"Partial sharding failed. Expected {expected_map}, "
            f"got {output_layout.to_dict()['tensor_map']}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_outer_layout_invalid_overlapping_sharding(self, mock_platform):
        """
        Feature: Validate overlapping sharding
        Description: Attempt to compute outer product when both inputs are sharded on the same mesh dimension.
        Expectation: ValueError is raised because it violates orthogonal placement rules.
        """
        mesh = self._make_2x4_mesh(mock_platform)

        placements = (Shard(0), Replicate())
        layout = _build_layout(mesh, placements, 1)

        with self.assertRaisesRegex(
            ValueError, "should not be sharded on the same device mesh dimension"
        ):
            op.infer_layout([layout, layout])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_outer_layout_invalid_not_1d_tensor(self, mock_platform):
        """
        Feature: Validate input dimensionality
        Description: Attempt to compute outer product using inputs that are not exactly 1-D.
        Expectation: ValueError is raised.
        """
        mesh = self._make_2x4_mesh(mock_platform)

        x1_placements = (Replicate(), Replicate())
        x1_layout = _build_layout(mesh, x1_placements, 1)

        x2_placements = (Replicate(), Replicate())
        x2_layout = _build_layout(mesh, x2_placements, 2)

        with self.assertRaisesRegex(
            ValueError, "should be exactly 1-D tensors"
        ):
            op.infer_layout([x1_layout, x2_layout])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_outer_layout_invalid_none_layout(self, mock_platform):
        """
        Feature: Validate non-None layouts
        Description: Attempt to compute outer product with a None layout.
        Expectation: ValueError is raised.
        """
        mesh = self._make_2x4_mesh(mock_platform)

        x1_placements = (Replicate(), Replicate())
        x1_layout = _build_layout(mesh, x1_placements, 1)

        with self.assertRaisesRegex(
            ValueError, "both inputs should be DTensors with valid layouts"
        ):
            op.infer_layout([x1_layout, None])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_outer_layout_invalid_partial_input(self, mock_platform):
        """
        Feature: Validate no Partial inputs
        Description: Attempt to compute outer product with a Partial input.
        Expectation: ValueError is raised.
        """
        mesh = self._make_2x4_mesh(mock_platform)

        x1_placements = (Replicate(), Replicate())
        x1_layout = _build_layout(mesh, x1_placements, 1)
        x1_layout.set_partial_by_dev_axis("dp", "sum")

        x2_placements = (Replicate(), Replicate())
        x2_layout = _build_layout(mesh, x2_placements, 1)

        with self.assertRaisesRegex(
            ValueError, "has Partial status which is not allowed"
        ):
            op.infer_layout([x1_layout, x2_layout])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_outer_preprocess(self, mock_platform):
        """
        Feature: Preprocess for Outer operator
        Description: Verify preprocess converts DTensor inputs to local and builds cache_values.
        Expectation: local_args contain local tensors, cache_values contain layouts.
        """
        mesh = self._make_2x4_mesh(mock_platform)

        x1_placements = (Shard(0), Replicate())
        x2_placements = (Replicate(), Shard(0))

        x1_layout = _build_layout(mesh, x1_placements, 1)
        x2_layout = _build_layout(mesh, x2_placements, 1)

        mock_local1 = MagicMock()
        mock_local2 = MagicMock()
        mock_dtensor1 = MagicMock()
        mock_dtensor1.layout = x1_layout
        mock_dtensor1.to_local.return_value = mock_local1
        mock_dtensor2 = MagicMock()
        mock_dtensor2.layout = x2_layout
        mock_dtensor2.to_local.return_value = mock_local2

        local_args, local_kwargs, cache_values = op.preprocess(
            (mock_dtensor1, mock_dtensor2), {}
        )

        assert local_args == (mock_local1, mock_local2), (
            f"Expected local_args to be ({mock_local1}, {mock_local2}), "
            f"got {local_args}"
        )
        assert not local_kwargs, (
            f"Expected local_kwargs to be empty, got {local_kwargs}"
        )
        assert cache_values == [x1_layout, x2_layout], (
            f"Expected cache_values to be [{x1_layout}, {x2_layout}], "
            f"got {cache_values}"
        )

    def test_torch_keyword_signatures(self) -> None:
        """Functional and method keywords retain Torch values, shapes and dtypes."""
        inputs = (
            torch.arange(3, dtype=torch.float32),
            torch.arange(4, dtype=torch.float32),
        )
        calls = (
            lambda x, y: torch.outer(input=x, vec2=y),
            lambda x, y: x.outer(vec2=y),
        )
        for index, call in enumerate(calls):
            with self.subTest(call=index):
                check_torch_signature(call, *inputs)


if __name__ == "__main__":
    unittest.main()
