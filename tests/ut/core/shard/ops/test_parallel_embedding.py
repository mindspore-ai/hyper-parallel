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
"""parallel_embedding test"""
import os
import unittest
from unittest.mock import patch, MagicMock
import numpy as np

import torch

from tests.common.shard_signature import check_torch_signature
from hyper_parallel.core.dtensor.dtensor import _build_layout, _LAYOUT_CACHE
from hyper_parallel.core.dtensor.placement_types import Shard, Replicate, Partial
from hyper_parallel.core.shard.ops.parallel_embedding import EmbeddingDistributedOp
from hyper_parallel.core.dtensor.device_mesh import (
    init_device_mesh,
    _DEVICE_MESH_MAP
)
from hyper_parallel.core.utils.communication import EXISTING_COMM_GROUPS

# Initialize distributed op for 'embedding'
embedding_ops = [
    EmbeddingDistributedOp("embedding"),
]


class TestParallelEmbedding(unittest.TestCase):
    """Unit tests for EmbeddingDistributedOp covering both functional and class interfaces."""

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
        """Configure common mock-platform attributes."""
        mock_platform.get_rank.return_value = 0
        mock_platform.get_world_size.return_value = world_size

    def _make_2x4_mesh(self, mock_platform):
        """Set up mock and return a standard 2x4 (dp, mp) mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(device_type="npu", mesh_shape=(2, 4), mesh_dim_names=("dp", "mp"))

    def _make_2x2x2_mesh(self, mock_platform, mesh_dim_names=("dp", "vp", "mp")):
        """Set up mock and return a standard 2x2x2 mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(device_type="npu", mesh_shape=(2, 2, 2), mesh_dim_names=mesh_dim_names)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_embedding_data_parallel(self, mock_platform):
        """
        Feature: Data Parallel for Embedding
        Description: Input sharded on batch dimension, weights fully replicated.
        Expectation: Output layout inherits input sharding, no partial state.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        # Input [batch, seq]: sharded on dp (dim 0) -> map (1, -1)
        input_layout = _build_layout(mesh, (Shard(0), Replicate()), 2)
        # Weight [vocab, embed]: replicated -> map (-1, -1)
        weight_layout = _build_layout(mesh, (Replicate(), Replicate()), 2)

        for op in embedding_ops:
            cache_values = [input_layout, weight_layout]
            output_layouts, _ = op.infer_layout(cache_values)
            output_layout = output_layouts[0]
            # Expected map: input(1, -1) + weight_embed(-1) = (1, -1, -1)
            expected_map = (1, -1, -1)
            self.assertEqual(output_layout.tensor_map, expected_map, f"Op {op.op_name} failed")
            self.assertFalse(output_layout.is_partial())
            # Implementation should be native (None) for DP
            self.assertIsNone(op.get_expand_impl(None, (output_layouts, None), cache_values))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_embedding_column_parallel(self, mock_platform):
        """
        Feature: Column Parallel (Model Parallel) for Embedding
        Description: Weights sharded on the embedding dimension (dim 1).
        Expectation: Output layout inherits embed dimension sharding mapping.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        # Input [batch, seq]: sharded on dp -> map (1, -1)
        input_layout = _build_layout(mesh, (Shard(0), Replicate()), 2)
        # Weight [vocab, embed]: sharded on mp (dim 1) -> map (-1, 0)
        weight_layout = _build_layout(mesh, (Replicate(), Shard(1)), 2)

        for op in embedding_ops:
            cache_values = [input_layout, weight_layout]
            output_layouts, _ = op.infer_layout(cache_values)
            output_layout = output_layouts[0]
            # Expected map: input(1, -1) + weight_embed(0) = (1, -1, 0)
            expected_map = (1, -1, 0)
            self.assertEqual(output_layout.tensor_map, expected_map, f"Op {op.op_name} failed")

            # CP requires wrapper to intercept max_norm
            impl = op.get_expand_impl(None, (output_layouts, None), cache_values)
            self.assertTrue(callable(impl))
            with self.assertRaisesRegex(ValueError, "Column-Parallel.*does not support `max_norm`"):
                impl(MagicMock(), MagicMock(), max_norm=1.0)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_embedding_row_parallel(self, mock_platform):
        """
        Feature: Row Parallel for Embedding (Vocab Sharding)
        Description: Weights sharded on vocab dimension (dim 0).
        Expectation: Output gets Partial Sum state on the vocab sharding axis (mp).
        """
        mesh = self._make_2x4_mesh(mock_platform)
        input_layout = _build_layout(mesh, (Shard(0), Replicate()), 2)
        # Weight vocab sharded on mp (Shard(0) on second mesh axis) -> map (0, -1)
        weight_layout = _build_layout(mesh, (Replicate(), Shard(0)), 2)

        for op in embedding_ops:
            output_layouts, _ = op.infer_layout([input_layout, weight_layout])
            output_layout = output_layouts[0]
            # Expected map: input(1, -1) + weight_embed(-1) = (1, -1, -1)
            self.assertEqual(output_layout.tensor_map, (1, -1, -1))
            self.assertTrue(output_layout.is_partial())

            # Partial should be on mp axis (index 1)
            mp_idx = mesh.axis_index("mp")
            self.assertEqual(output_layout.partial[mp_idx], "sum")

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_embedding_row_and_column_parallel_3d(self, mock_platform):
        """
        Feature: Row and Column Parallel on 3D Mesh
        Description: Weight sharded on vocab (vp) and embed (mp) dimensions.
        Expectation: Output inherits embed sharding and generates partial sum on vp.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        # Input sharded on dp (dim 0) -> map (2, -1)
        input_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 2)
        # Weight vocab sharded on vp (dim 1), embed sharded on mp (dim 2) -> map (1, 0)
        weight_layout = _build_layout(mesh, (Replicate(), Shard(0), Shard(1)), 2)

        for op in embedding_ops:
            output_layouts, _ = op.infer_layout([input_layout, weight_layout])
            output_layout = output_layouts[0]
            # Expected map: input(2, -1) + weight_embed(0) = (2, -1, 0)
            expected_map = (2, -1, 0)
            self.assertEqual(output_layout.tensor_map, expected_map)

            vp_idx = mesh.axis_index("vp")
            self.assertEqual(output_layout.partial[vp_idx], "sum")

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_embedding_seq_dimension_sharding(self, mock_platform):
        """
        Feature: Sequence dimension sharding
        Description: Input sharded on sequence dimension (dim 1), weight replicated.
        Expectation: Output preserves sequence sharding, embed dim replicated.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        # Input map (-1, 0)
        input_layout = _build_layout(mesh, (Replicate(), Shard(1)), 2)
        weight_layout = _build_layout(mesh, (Replicate(), Replicate()), 2)

        for op in embedding_ops:
            output_layouts, _ = op.infer_layout([input_layout, weight_layout])
            output_layout = output_layouts[0]
            self.assertEqual(output_layout.tensor_map, (-1, 0, -1))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_embedding_invalid_missing_weight_layout(self, mock_platform):
        """
        Feature: Input validation
        Description: Pass only input layout to infer_layout.
        Expectation: ValueError raised.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        input_layout = _build_layout(mesh, (Replicate(), Replicate()), 2)

        for op in embedding_ops:
            with self.assertRaisesRegex(ValueError, "cache_values length should be 2"):
                op.infer_layout([input_layout])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_embedding_partial_conflict_error(self, mock_platform):
        """
        Feature: Sharding/Partial conflict detection
        Description: Input batch sharded on 'dp', weight vocab also sharded on 'dp'.
        Expectation: ValueError raised (Partial and Shard on same axis).
        """
        mesh = self._make_2x4_mesh(mock_platform)
        input_layout = _build_layout(mesh, (Shard(0), Replicate()), 2)
        # Weight vocab sharded on dp (mesh index 0)
        weight_layout = _build_layout(mesh, (Shard(0), Replicate()), 2)

        for op in embedding_ops:
            with self.assertRaisesRegex(ValueError, "Partial dim must be replicate"):
                op.infer_layout([input_layout, weight_layout])

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_embedding_row_parallel_params_validation(self, mock_platform):
        """
        Feature: Row Parallel runtime parameter validation
        Description: Attempt to use scale_grad_by_freq with row sharding.
        Expectation: ValueError raised by the impl wrapper.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        input_layout = _build_layout(mesh, (Replicate(), Replicate()), 2)
        weight_layout = _build_layout(mesh, (Shard(0), Replicate()), 2)

        for op in embedding_ops:
            cache_values = [input_layout, weight_layout]
            output_layouts, _ = op.infer_layout(cache_values)
            impl = op.get_expand_impl(None, (output_layouts, None), cache_values)

            with self.assertRaisesRegex(ValueError, "Row-Parallel.*does not support `scale_grad_by_freq=True`"):
                impl(MagicMock(), MagicMock(), scale_grad_by_freq=True)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_embedding_fully_sharded_weights(self, mock_platform):
        """
        Feature: Fully sharded weights (Vocab and Embed dimensions).
        Description: Weight sharded on dim 0 (Vocab) and dim 1 (Embed) across different mesh axes.
        Expectation: Output inherits embed sharding and has Partial Sum state from vocab sharding.
        """
        mesh = self._make_2x4_mesh(mock_platform) # (dp:2, mp:4)
        input_layout = _build_layout(mesh, (Replicate(), Replicate()), 2)
        # Weight [vocab, embed]: Vocab sharded on dp (axis 0), Embed sharded on mp (axis 1)
        # tensor_map: (1, 0)
        weight_layout = _build_layout(mesh, (Shard(0), Shard(1)), 2)

        for op in embedding_ops:
            output_layouts, _ = op.infer_layout([input_layout, weight_layout])
            output_layout = output_layouts[0]
            # Input map (-1, -1) + weight_embed(0) = (-1, -1, 0)
            self.assertEqual(output_layout.tensor_map, (-1, -1, 0))
            self.assertTrue(output_layout.is_partial())
            # Partial should be on dp axis (index 0) due to vocab sharding
            self.assertEqual(output_layout.partial[0], "sum")

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_embedding_3d_input_sharding(self, mock_platform):
        """
        Feature: 3D input tensor sharding.
        Description: Input shape [batch, seq, feat] sharded on batch, weight Column Parallel.
        Expectation: Output shape [batch, seq, feat, embed] preserves input sharding and appends embed sharding.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        # Input [B, S, F]: Sharded on B (axis 0) -> map (1, -1, -1)
        input_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)
        # Weight [V, E]: Sharded on E (axis 1) -> map (-1, 0)
        weight_layout = _build_layout(mesh, (Replicate(), Shard(1)), 2)

        for op in embedding_ops:
            output_layouts, _ = op.infer_layout([input_layout, weight_layout])
            output_layout = output_layouts[0]
            # Expected map: (1, -1, -1, 0)
            self.assertEqual(output_layout.tensor_map, (1, -1, -1, 0))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_embedding_input_multi_dim_sharding(self, mock_platform):
        """
        Feature: Multi-sharded input.
        Description: Input sharded on both dim 0 and dim 1, weight replicated.
        Expectation: Output preserves all input sharding dimensions.
        """
        mesh = self._make_2x4_mesh(mock_platform)
        # Input [B, S]: B sharded on dp (1), S sharded on mp (0) -> map (1, 0)
        input_layout = _build_layout(mesh, (Shard(0), Shard(1)), 2)
        weight_layout = _build_layout(mesh, (Replicate(), Replicate()), 2)

        for op in embedding_ops:
            output_layouts, _ = op.infer_layout([input_layout, weight_layout])
            output_layout = output_layouts[0]
            # Expected map: (1, 0, -1)
            self.assertEqual(output_layout.tensor_map, (1, 0, -1))

    def test_embedding_preprocess_routes_args(self):
        """
        Feature: New dispatch preprocessing.
        Description: Convert DTensor inputs to local tensors and cache layouts.
        Expectation: local_args carries the seven normalized embedding arguments and empty kwargs.
        """
        input_layout = MagicMock()
        weight_layout = MagicMock()
        input_tensor = MagicMock()
        input_tensor.layout = input_layout
        input_tensor.to_local.return_value = "local_input"
        weight_tensor = MagicMock()
        weight_tensor.layout = weight_layout
        weight_tensor.to_local.return_value = "local_weight"

        local_args, local_kwargs, cache_values = EmbeddingDistributedOp("embedding").preprocess(
            (input_tensor, weight_tensor), {}
        )
        self.assertEqual(local_args, ("local_input", "local_weight", None, None, 2.0, False, False))
        self.assertEqual(local_kwargs, {})
        self.assertEqual(cache_values, [input_layout, weight_layout])



    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_embedding_column_parallel_scale_grad_freq(self, mock_platform):
        """
        Feature: CP Parameter validation.
        Description: scale_grad_by_freq is allowed in Column Parallel.
        Expectation: No error raised (unlike Row Parallel).
        """
        mesh = self._make_2x4_mesh(mock_platform)
        input_layout = _build_layout(mesh, (Replicate(), Replicate()), 2)
        weight_layout = _build_layout(mesh, (Replicate(), Shard(1)), 2) # Column Parallel

        for op in embedding_ops:
            cache_values = [input_layout, weight_layout]
            output_layouts, _ = op.infer_layout(cache_values)
            impl = op.get_expand_impl(MagicMock(), (output_layouts, None), cache_values)

            # Should not raise ValueError for scale_grad_by_freq
            try:
                impl(MagicMock(), MagicMock(), scale_grad_by_freq=True)
            except ValueError as e:
                if "does not support `scale_grad_by_freq`" in str(e):
                    self.fail("CP Embedding should support scale_grad_by_freq")

    def test_torch_keyword_signatures(self) -> None:
        """Functional and method keywords retain Torch values, shapes and dtypes."""
        inputs = (
            torch.tensor([[0, 2], [1, 3]]),
            torch.arange(20, dtype=torch.float32).reshape(4, 5),
        )
        calls = (
            lambda x, w: torch.nn.functional.embedding(input=x, weight=w, padding_idx=0),
        )
        for index, call in enumerate(calls):
            with self.subTest(call=index):
                check_torch_signature(call, *inputs)

class TestEmbeddingRowParallelImpl(unittest.TestCase):
    """
    Feature: EmbeddingDistributedOp row-parallel get_expand_impl execution paths
    Description: Test _handle_rp_input and row-parallel closure behavior.
    Expectation: Correct index shifting, masking, and error handling.
    """

    def setUp(self):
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
        EXISTING_COMM_GROUPS.clear()
        _DEVICE_MESH_MAP.clear()
        _LAYOUT_CACHE.clear()

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_row_parallel_max_norm_raises(self, mock_platform):
        """RP impl with max_norm raises ValueError."""
        mock_platform.get_rank.return_value = 0
        mock_platform.get_world_size.return_value = 4
        mesh = init_device_mesh(
            device_type="npu", mesh_shape=(4,), mesh_dim_names=("mp",), init_backend=False
        )
        input_layout = _build_layout(mesh, (Replicate(),), 2)
        weight_layout = _build_layout(mesh, (Shard(0),), 2)

        for embedding_op in embedding_ops:
            cache_values = [input_layout, weight_layout]
            output_layouts, _ = embedding_op.infer_layout(cache_values)
            impl = embedding_op.get_expand_impl(
                MagicMock(), (output_layouts, None), cache_values
            )
            with self.assertRaisesRegex(ValueError, "Row-Parallel.*does not support.*max_norm"):
                impl(MagicMock(), MagicMock(), max_norm=1.0)

    def test_handle_rp_input_no_padding(self):
        """_handle_rp_input shifts indices and masks out-of-range entries (no padding_idx)."""
        weight_layout = MagicMock()
        weight_layout.mesh.mesh_shape = (4,)
        weight_layout.mesh.get_local_rank.return_value = 0

        weight_tensor = MagicMock()
        weight_tensor.shape = [100, 64]

        input_tensor = np.array([50, 150, 200], dtype=np.float32)
        new_args = [input_tensor, weight_tensor]

        op_instance = EmbeddingDistributedOp("embedding_test_rp")
        mapped_input, mask_int = op_instance._handle_rp_input(
            input_tensor, weight_tensor, weight_layout, 0, new_args, {}, False, None
        )

        np.testing.assert_array_almost_equal(mask_int, [1.0, 0.0, 0.0])
        np.testing.assert_array_almost_equal(mapped_input, [50.0, 0.0, 0.0])

    def test_handle_rp_input_padding_in_range_updates_args(self):
        """_handle_rp_input with padding_idx in local range maps it to local index."""
        weight_layout = MagicMock()
        weight_layout.mesh.mesh_shape = (4,)
        weight_layout.mesh.get_local_rank.return_value = 0

        weight_tensor = MagicMock()
        weight_tensor.shape = [100, 64]

        input_tensor = np.array([50], dtype=np.float32)
        new_args = [input_tensor, weight_tensor]
        kwargs = {}

        op_instance = EmbeddingDistributedOp("embedding_test_rp2")
        op_instance._handle_rp_input(
            input_tensor, weight_tensor, weight_layout, 0, new_args, kwargs, False, 50
        )
        self.assertEqual(kwargs.get("padding_idx"), 50)

    def test_handle_rp_input_padding_out_of_range_removes_from_kwargs(self):
        """_handle_rp_input with padding_idx out of local range removes it from kwargs."""
        weight_layout = MagicMock()
        weight_layout.mesh.mesh_shape = (4,)
        weight_layout.mesh.get_local_rank.return_value = 0

        weight_tensor = MagicMock()
        weight_tensor.shape = [100, 64]

        input_tensor = np.array([50], dtype=np.float32)
        new_args = [input_tensor, weight_tensor]
        kwargs = {"padding_idx": 200}

        op_instance = EmbeddingDistributedOp("embedding_test_rp3")
        op_instance._handle_rp_input(
            input_tensor, weight_tensor, weight_layout, 0, new_args, kwargs, False, 200
        )
        self.assertNotIn("padding_idx", kwargs)


if __name__ == "__main__":
    unittest.main()
