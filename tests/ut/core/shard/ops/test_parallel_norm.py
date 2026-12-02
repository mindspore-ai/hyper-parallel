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
"""parallel_norm test"""
import os
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

import torch

from tests.common.shard_signature import check_torch_signature
from hyper_parallel.core.dtensor.dtensor import _build_layout, _LAYOUT_CACHE
from hyper_parallel.core.dtensor.placement_types import Shard, Replicate
from hyper_parallel.core.shard.ops.parallel_norm import NormDistributedOp, LayerNormDistributedOp
from hyper_parallel.core.dtensor.device_mesh import (
    init_device_mesh,
    _DEVICE_MESH_MAP
)
from hyper_parallel.core.utils.communication import EXISTING_COMM_GROUPS

rmsnorm_op = NormDistributedOp("RmsNorm")
layernorm_op = LayerNormDistributedOp("layernorm")


class TestRmsNorm(unittest.TestCase):
    """Unit tests for RmsNorm distributed operator."""

    def test_rms_norm_input_keyword(self) -> None:
        """The NPU public input/gamma keywords reach local tensor arguments."""
        input_tensor, gamma = MagicMock(), MagicMock()
        local_args, local_kwargs, cache_values = rmsnorm_op.preprocess(
            (), {"input": input_tensor, "gamma": gamma, "epsilon": 1e-4})
        self.assertEqual(local_args, (input_tensor.to_local(), gamma.to_local(), 1e-4))
        self.assertEqual(local_kwargs, {})
        self.assertEqual(cache_values, [input_tensor.layout, gamma.layout])

    def setUp(self):
        """Set up test fixtures before each test method.

        Clears global caches to ensure test isolation and initializes
        the platform for testing.
        """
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
        """Configure common mock-platform attributes used across tests.

            Args:
                mock_platform: The MagicMock object injected by @patch.
                world_size: Value returned by mock_platform.get_world_size().
        """
        mock_platform.get_rank.return_value = 0
        mock_platform.get_world_size.return_value = world_size

    def _make_2x4_mesh(self, mock_platform):
        """Set up mock and return a standard 2x4 (dp, mp) mesh via init_device_mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(device_type="npu", mesh_shape=(2, 4), mesh_dim_names=("dp", "mp"))

    def _make_2x2x2_mesh(self, mock_platform):
        """Set up mock and return a standard 2x2x2 (dp, mp, tp) mesh via init_device_mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(device_type="npu", mesh_shape=(2, 2, 2), mesh_dim_names=("dp", "mp", "tp"))

    def _make_8_mesh(self, mock_platform, mesh_dim_name="dp"):
        """Set up mock and return a standard 8-element mesh via init_device_mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(device_type="npu", mesh_shape=(8,), mesh_dim_names=(mesh_dim_name,))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_rmsnorm_data_parallel_success(self, mock_platform):
        """
        Feature: RmsNorm data parallel
        Description: Data parallel scenario with no splitting on normalization axis
        Expectation: Success
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)
        gamma_placements = (Replicate(), Replicate())
        gamma_layout = _build_layout(mesh, gamma_placements, 1)
        x_layout._partial = [None] * len(x_layout._partial)

        cache_values = [x_layout, gamma_layout]
        (output_layouts, _) = rmsnorm_op.infer_layout(cache_values)
        x_out_layout, out_layout = output_layouts

        expected_map = (1, -1)
        assert out_layout.tensor_map == expected_map, (
            f"RmsNorm data parallel test failed. Expected {expected_map}, "
            f"got {out_layout.tensor_map}"
        )

        # Since `get_expand_impl` is not overridden, it returns None by default.
        # The same applies to other test classes, so it is unnecessary to test its return value.
        assert rmsnorm_op.get_expand_impl(None, (output_layouts, None), cache_values) is None, (
            f"get_expand_impl should return None, "
            f"got {rmsnorm_op.get_expand_impl(None, (output_layouts, None), cache_values)}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_rmsnorm_model_parallel_success(self, mock_platform):
        """
        Feature: RmsNorm model parallel
        Description: Model parallel scenario with multiple dimensions sharded
        Expectation: Success
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Replicate(), Shard(1), Replicate())
        x_layout = _build_layout(mesh, x_placements, 3)
        gamma_placements = (Replicate(), Replicate(), Replicate())
        gamma_layout = _build_layout(mesh, gamma_placements, 1)
        x_layout._partial = [None] * len(x_layout._partial)

        cache_values = [x_layout, gamma_layout]
        (output_layouts, _) = rmsnorm_op.infer_layout(cache_values)
        x_out_layout, out_layout = output_layouts

        expected_map = (-1, 0, -1)
        assert out_layout.tensor_map == expected_map, (
            f"RmsNorm model parallel test failed. Expected {expected_map}, "
            f"got {out_layout.tensor_map}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_rmsnorm_hybrid_parallel_success(self, mock_platform):
        """
        Feature: RmsNorm hybrid parallel
        Description: Hybrid parallel scenario with multiple dimensions sharded
        Expectation: Success
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Shard(1), Replicate())
        x_layout = _build_layout(mesh, x_placements, 3)
        gamma_placements = (Replicate(), Replicate(), Replicate())
        gamma_layout = _build_layout(mesh, gamma_placements, 1)

        cache_values = [x_layout, gamma_layout]
        (output_layouts, _) = rmsnorm_op.infer_layout(cache_values)
        x_out_layout, out_layout = output_layouts

        expected_map = (1, 0, -1)
        assert out_layout.tensor_map == expected_map, (
            f"RmsNorm hybrid parallel test failed. Expected {expected_map}, "
            f"got {out_layout.tensor_map}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_rmsnorm_all_replicated(self, mock_platform):
        """
        Feature: RmsNorm all replicated
        Description: All replicated scenario with no sharding
        Expectation: Success
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Replicate(), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)
        gamma_placements = (Replicate(), Replicate())
        gamma_layout = _build_layout(mesh, gamma_placements, 1)
        x_layout._partial = [None] * len(x_layout._partial)

        cache_values = [x_layout, gamma_layout]
        (output_layouts, _) = rmsnorm_op.infer_layout(cache_values)
        x_out_layout, out_layout = output_layouts

        expected_map = (-1, -1)
        assert out_layout.tensor_map == expected_map, (
            f"RmsNorm all replicated test failed. Expected {expected_map}, "
            f"got {out_layout.tensor_map}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_rmsnorm_3d_tensor(self, mock_platform):
        """
        Feature: RmsNorm 3D tensor
        Description: Test with 3D tensor input
        Expectation: Success
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_placements = (Shard(0), Shard(1), Replicate())
        x_layout = _build_layout(mesh, x_placements, 3)
        gamma_placements = (Replicate(), Replicate())
        gamma_layout = _build_layout(mesh, gamma_placements, 1)

        cache_values = [x_layout, gamma_layout]
        (output_layouts, _) = rmsnorm_op.infer_layout(cache_values)
        x_out_layout, out_layout = output_layouts

        expected_map = (2, 1, -1)
        assert out_layout.tensor_map == expected_map, (
            f"RmsNorm 3D tensor test failed. Expected {expected_map}, "
            f"got {out_layout.tensor_map}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_rmsnorm_sharded_dim_failure(self, mock_platform):
        """
        Feature: RmsNorm sharded dimension error
        Description: Test error when normalization dimension is sharded
        Expectation: Raise ValueError
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Replicate(), Shard(1))
        x_layout = _build_layout(mesh, x_placements, 2)
        gamma_placements = (Replicate(), Replicate())
        gamma_layout = _build_layout(mesh, gamma_placements, 1)

        cache_values = [x_layout, gamma_layout]

        with self.assertRaisesRegex(ValueError, "splitting after begin_norm_axis"):
            rmsnorm_op.infer_layout(cache_values)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_rmsnorm_sharding_mismatch_failure(self, mock_platform):
        """
        Feature: RmsNorm sharding mismatch error
        Description: Test error when x normalized dims sharding doesn't match gamma sharding
        Expectation: Raise ValueError
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)
        # gamma has Shard(0) on its only dim — doesn't match x's normalized dim alias ("None")
        gamma_placements = (Shard(0),)
        gamma_layout = _build_layout(mesh, gamma_placements, 1)

        cache_values = [x_layout, gamma_layout]

        with self.assertRaisesRegex(ValueError, "should equal"):
            rmsnorm_op.infer_layout(cache_values)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_rmsnorm_insufficient_cache_values_failure(self, mock_platform):
        """
        Feature: RmsNorm insufficient cache values error
        Description: Test error when cache_values has fewer than 2 elements
        Expectation: Raise ValueError
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout]

        with self.assertRaisesRegex(ValueError, "cache_values size .* is less than 2"):
            rmsnorm_op.infer_layout(cache_values)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_rmsnorm_mismatched_mesh_shape_failure(self, mock_platform):
        """
        Feature: RmsNorm mismatched mesh shape error
        Description: Test error when input layouts have different mesh shapes
        Expectation: Raise ValueError
        """
        self._setup_mock_platform(mock_platform, world_size=8)
        mesh1 = init_device_mesh(device_type="npu", mesh_shape=(8,), mesh_dim_names=("dp",))
        mesh2 = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0),)
        x_layout = _build_layout(mesh1, x_placements, 2)
        gamma_placements = (Replicate(), Replicate())
        gamma_layout = _build_layout(mesh2, gamma_placements, 1)

        cache_values = [x_layout, gamma_layout]

        with self.assertRaisesRegex(ValueError, "must have same mesh_shape"):
            rmsnorm_op.infer_layout(cache_values)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_rmsnorm_partial_input_failure(self, mock_platform):
        """
        Feature: RmsNorm partial input error
        Description: Test error when input has partial status
        Expectation: Raise ValueError
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)
        x_layout.set_partial_by_dev_axis("mp", "sum")
        gamma_placements = (Replicate(), Replicate())
        gamma_layout = _build_layout(mesh, gamma_placements, 1)

        cache_values = [x_layout, gamma_layout]

        with self.assertRaisesRegex(ValueError, "has Partial status which is not allowed"):
            rmsnorm_op.infer_layout(cache_values)


class TestLayerNorm(unittest.TestCase):
    """Unit tests for LayerNorm distributed operator."""
    def setUp(self):
        """Set up test fixtures before each test method.

        Clears global caches to ensure test isolation and initializes
        the platform for testing.
        """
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
        """Configure common mock-platform attributes used across tests.

            Args:
                mock_platform: The MagicMock object injected by @patch.
                world_size: Value returned by mock_platform.get_world_size().
        """
        mock_platform.get_rank.return_value = 0
        mock_platform.get_world_size.return_value = world_size

    def _make_2x4_mesh(self, mock_platform):
        """Set up mock and return a standard 2x4 (dp, mp) mesh via init_device_mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(device_type="npu", mesh_shape=(2, 4), mesh_dim_names=("dp", "mp"))

    def _make_2x2x2_mesh(self, mock_platform):
        """Set up mock and return a standard 2x2x2 (dp, mp, tp) mesh via init_device_mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(device_type="npu", mesh_shape=(2, 2, 2), mesh_dim_names=("dp", "mp", "tp"))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_layernorm_data_parallel_success(self, mock_platform):
        """
        Feature: LayerNorm data parallel
        Description: Data parallel scenario with no splitting on normalization axis
        Expectation: Success
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, (64,)]
        (output_layouts, _) = layernorm_op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        expected_map = (1, -1)
        assert output_layout.tensor_map == expected_map, (
            f"LayerNorm data parallel test failed. Expected {expected_map}, "
            f"got {output_layout.tensor_map}"
        )

        # Since `get_expand_impl` is not overridden, it returns None by default.
        # The same applies to other test classes, so it is unnecessary to test its return value.
        assert layernorm_op.get_expand_impl(None, (output_layouts, None), cache_values) is None, (
            f"get_expand_impl should return None, "
            f"got {layernorm_op.get_expand_impl(None, (output_layouts, None), cache_values)}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_layernorm_model_parallel_success(self, mock_platform):
        """
        Feature: LayerNorm model parallel
        Description: Model parallel scenario with multiple dimensions sharded
        Expectation: Success
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Replicate(), Shard(1), Replicate())
        x_layout = _build_layout(mesh, x_placements, 3)

        cache_values = [x_layout, (64,)]
        (output_layouts, _) = layernorm_op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        expected_map = (-1, 0, -1)
        assert output_layout.tensor_map == expected_map, (
            f"LayerNorm model parallel test failed. Expected {expected_map}, "
            f"got {output_layout.tensor_map}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_layernorm_hybrid_parallel_success(self, mock_platform):
        """
        Feature: LayerNorm hybrid parallel
        Description: Hybrid parallel scenario with multiple dimensions sharded
        Expectation: Success
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Shard(1), Replicate())
        x_layout = _build_layout(mesh, x_placements, 3)

        cache_values = [x_layout, (64,)]
        (output_layouts, _) = layernorm_op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        expected_map = (1, 0, -1)
        assert output_layout.tensor_map == expected_map, (
            f"LayerNorm hybrid parallel test failed. Expected {expected_map}, "
            f"got {output_layout.tensor_map}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_layernorm_all_replicated(self, mock_platform):
        """
        Feature: LayerNorm all replicated
        Description: All replicated scenario with no sharding
        Expectation: Success
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Replicate(), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, (64,)]
        (output_layouts, _) = layernorm_op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        expected_map = (-1, -1)
        assert output_layout.tensor_map == expected_map, (
            f"LayerNorm all replicated test failed. Expected {expected_map}, "
            f"got {output_layout.tensor_map}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_layernorm_3d_tensor(self, mock_platform):
        """
        Feature: LayerNorm 3D tensor
        Description: Test with 3D tensor input
        Expectation: Success
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_placements = (Shard(0), Shard(1), Replicate())
        x_layout = _build_layout(mesh, x_placements, 3)

        cache_values = [x_layout, (64,)]
        (output_layouts, _) = layernorm_op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        expected_map = (2, 1, -1)
        assert output_layout.tensor_map == expected_map, (
            f"LayerNorm 3D tensor test failed. Expected {expected_map}, "
            f"got {output_layout.tensor_map}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_layernorm_sharded_dim_failure(self, mock_platform):
        """
        Feature: LayerNorm sharded dimension error
        Description: Test error when normalized dimension is sharded
        Expectation: Raise ValueError
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Replicate(), Shard(1))
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, (64,)]

        with self.assertRaisesRegex(ValueError, "Cannot perform sharding on normalized dimension"):
            layernorm_op.infer_layout(cache_values)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_layernorm_normalized_shape_too_large_failure(self, mock_platform):
        """
        Feature: LayerNorm normalized_shape too large error
        Description: Test error when normalized_shape is larger than input ndim
        Expectation: Raise ValueError
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Shard(1))
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, (128, 64, 56)]

        with self.assertRaisesRegex(ValueError, "larger than input ndim"):
            layernorm_op.infer_layout(cache_values)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_layernorm_none_input_failure(self, mock_platform):
        """
        Feature: LayerNorm None input error
        Description: Test error when input layout is None
        Expectation: Raise ValueError
        """
        cache_values = [None, (64,)]

        with self.assertRaisesRegex(ValueError, "requires a valid input tensor layout"):
            layernorm_op.infer_layout(cache_values)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_layernorm_invalid_normalized_shape_type_failure(self, mock_platform):
        """
        Feature: LayerNorm invalid normalized_shape type error
        Description: Test error when normalized_shape has invalid type
        Expectation: Raise ValueError
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)

        cache_values = [x_layout, "invalid"]

        with self.assertRaisesRegex(ValueError, "normalized_shape must be int, list, or tuple"):
            layernorm_op.infer_layout(cache_values)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_layernorm_partial_input_failure(self, mock_platform):
        """
        Feature: LayerNorm partial input error
        Description: Test error when input has partial status
        Expectation: Raise ValueError
        """
        mesh = self._make_2x4_mesh(mock_platform)
        x_placements = (Shard(0), Replicate())
        x_layout = _build_layout(mesh, x_placements, 2)
        x_layout.set_partial_by_dev_axis("mp", "sum")

        cache_values = [x_layout, (64,)]

        with self.assertRaisesRegex(ValueError, "has Partial status which is not allowed"):
            layernorm_op.infer_layout(cache_values)

    def test_torch_keyword_signatures(self) -> None:
        """Functional and method keywords retain Torch values, shapes and dtypes."""
        inputs = (
            torch.arange(6, dtype=torch.float32).reshape(2, 3),
        )
        calls = (
            lambda x: torch.nn.functional.layer_norm(input=x, normalized_shape=(3,), eps=1e-4),
            lambda x: torch.layer_norm(input=x, normalized_shape=(3,), eps=1e-4, cudnn_enable=False),
        )
        for index, call in enumerate(calls):
            with self.subTest(call=index):
                check_torch_signature(call, *inputs)



if __name__ == "__main__":
    unittest.main()
