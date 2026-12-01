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
"""parallel_pad test"""
import os
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

import torch

from tests.common.shard_signature import check_torch_signature
from hyper_parallel.core.dtensor.dtensor import _build_layout, _LAYOUT_CACHE
from hyper_parallel.core.dtensor.placement_types import Shard, Replicate
from hyper_parallel.core.shard.ops.parallel_pad import PadDistributedOp
from hyper_parallel.core.dtensor.device_mesh import (
    init_device_mesh,
    _DEVICE_MESH_MAP
)
from hyper_parallel.core.utils.communication import EXISTING_COMM_GROUPS

op = PadDistributedOp("pad")


class TestParallelPad(unittest.TestCase):
    """Unit tests for PadDistributedOp."""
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

    def _make_2x2x2_mesh(self, mock_platform):
        """Set up mock and return a standard 2x2x2 (dp, tp, mp) mesh via init_device_mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(device_type="npu", mesh_shape=(2, 2, 2), mesh_dim_names=("dp", "tp", "mp"))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_pad_infer_layout_success_unsharded(self, mock_platform):
        """
        Feature: Pad unsharded dimension
        Description: Pad the last dimension which is Replicated.
        Expectation: Output layout is identical to input layout.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        pad = (1, 1)
        cache_values = [x_layout, pad]
        output_layouts, extra_info = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert extra_info is None, f"Pad extra_info should be None, got {extra_info}"
        assert output_layout.to_dict()["tensor_map"] == x_layout.to_dict()["tensor_map"]

        # Since `get_expand_impl` is not overridden, it returns None by default.
        # The same applies to other test classes, so it is unnecessary to test its return value.
        assert op.get_expand_impl(None, (output_layouts, None), cache_values) is None, (
            f"get_expand_impl test failed. Expected None, "
            f"got {op.get_expand_impl(None, (output_layouts, None), cache_values)}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_pad_infer_layout_fail_sharded(self, mock_platform):
        """
        Feature: Pad sharded dimension
        Description: Attempt to pad a dimension that is Sharded with non-zero values.
        Expectation: Raises ValueError.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        pad = (0, 0, 1, 1)

        with self.assertRaisesRegex(ValueError, "does not support padding on a sharded dimension"):
            op.infer_layout([x_layout, pad])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_pad_infer_layout_mixed_dims(self, mock_platform):
        """
        Feature: Pad specific dimension in multi-dim tensor
        Description: Pad only the replicated dimension in a 3D tensor with mixed sharding.
        Expectation: Success for unsharded pad, Failure for sharded pad.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_placements = (Shard(0), Shard(1), Replicate())
        x_layout = _build_layout(mesh, x_placements, 3)

        pad_success = (1, 1)
        output_layouts, extra_info = op.infer_layout([x_layout, pad_success])
        output_layout = output_layouts[0]
        assert extra_info is None, f"Pad extra_info should be None, got {extra_info}"
        assert output_layout.to_dict()["tensor_map"] == x_layout.to_dict()["tensor_map"]

        pad_fail = (0, 0, 1, 1)
        with self.assertRaisesRegex(ValueError, "does not support padding on a sharded dimension"):
            op.infer_layout([x_layout, pad_fail])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_pad_infer_layout_zero_padding_on_sharded(self, mock_platform):
        """
        Feature: Zero padding on sharded dimension
        Description: If pad values are 0, it should be allowed even if dimension is sharded.
        Expectation: Success.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        pad = (1, 1, 0, 0)

        output_layouts, extra_info = op.infer_layout([x_layout, pad])
        output_layout = output_layouts[0]
        assert extra_info is None, f"Pad extra_info should be None, got {extra_info}"
        assert output_layout.to_dict()["tensor_map"] == x_layout.to_dict()["tensor_map"]

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_pad_infer_layout_invalid_args(self, mock_platform):
        """
        Feature: Validate arguments
        Description: Check invalid pad tuple length or size mismatches.
        Expectation: Raises ValueError.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Replicate(),)
        x_layout = _build_layout(mesh, x_placements, 1)

        with self.assertRaisesRegex(ValueError, "Pad tuple length must be even"):
            op.infer_layout([x_layout, (1, 2, 3)])

        with self.assertRaisesRegex(ValueError, "but tensor only has"):
            op.infer_layout([x_layout, (1, 1, 1, 1)])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_pad_partial_input_raises_error(self, mock_platform):
        """
        Feature: Partial input validation
        Description: Input has Partial status set on dp axis.
        Expectation: Raises ValueError.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Replicate(), Replicate()), 2)
        x_layout.set_partial_by_dev_axis("dp", "sum")

        with self.assertRaisesRegex(ValueError, "Partial status"):
            op.infer_layout([x_layout, (1, 1)])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_pad_preprocess_positional_args(self, mock_platform):
        """
        Feature: Pad preprocess
        Description: Pad arguments are normalized into positional args for local execution.
        Expectation: local_kwargs is empty and cache_values carries layout and pad.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate()), 2)
        mock_tensor = MagicMock()
        mock_tensor.layout = x_layout
        mock_tensor.to_local.return_value = MagicMock()

        pad = (1, 1)
        local_args, local_kwargs, cache_values = op.preprocess((mock_tensor, pad), {})

        assert not local_kwargs, f"Pad local_kwargs should be empty, got {local_kwargs}"
        assert len(local_args) == 4, f"Pad local_args should have 4 elements, got {len(local_args)}"
        assert local_args[1:] == (pad, 'constant', None), f"Unexpected Pad local_args tail: {local_args[1:]}"
        assert cache_values == [x_layout, pad], f"Unexpected Pad cache_values: {cache_values}"

    def test_torch_keyword_signatures(self) -> None:
        """Functional and method keywords retain Torch values, shapes and dtypes."""
        inputs = (
            torch.arange(6, dtype=torch.float32).reshape(2, 3),
        )
        calls = (
            lambda x: torch.nn.functional.pad(input=x, pad=(1, 2), mode="constant", value=2),
        )
        for index, call in enumerate(calls):
            with self.subTest(call=index):
                check_torch_signature(call, *inputs)


if __name__ == "__main__":
    unittest.main()
