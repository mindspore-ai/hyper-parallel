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
"""Unit tests for parallel reduce distributed operators."""
import unittest
from unittest.mock import patch, MagicMock

import numpy as np

import torch

from tests.common.shard_signature import check_torch_signature
from hyper_parallel.core.dtensor.dtensor import _build_layout, _LAYOUT_CACHE
from hyper_parallel.core.dtensor.placement_types import Shard, Replicate
from hyper_parallel.core.shard._op_dispatch import LayoutCacheKey
from hyper_parallel.core.shard.ops.parallel_reduce import (
    AmaxDistributedOp,
    ReduceMaxDistributedOp,
    MaxDistributedOp,
    SumExtDistributedOp,
    MeanExtDistributedOp,
    _normalize_reduce_args,
)
from hyper_parallel.core.dtensor.device_mesh import (
    init_device_mesh,
    _DEVICE_MESH_MAP,
)
from hyper_parallel.core.utils.communication import EXISTING_COMM_GROUPS


class TestParallelReduceMax(unittest.TestCase):
    """Unit tests for ReduceMaxDistributedOp (base reduce family)."""

    def setUp(self) -> None:
        """Set up test fixtures before each test method.

        Clears global caches to ensure test isolation.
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
        """Set up mock and return a standard 2x2x2 (dp, cp, mp) mesh via init_device_mesh."""
        self._setup_mock_platform(mock_platform, world_size=8)
        return init_device_mesh(device_type="npu", mesh_shape=(2, 2, 2), mesh_dim_names=("dp", "cp", "mp"))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_amax_redistributes_only_reduced_axes(self, mock_platform: MagicMock) -> None:
        """Keep unrelated shards and divide gradients over the complete reduction slice."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        tensor = MagicMock(shape=(4, 4, 2), device_mesh=mesh, placements=(Shard(0), Shard(1), Replicate()))
        tensor.layout = _build_layout(mesh, tensor.placements, 3)
        op = AmaxDistributedOp()
        _, _, cache = op.preprocess((tensor,), {"dim": -1})
        tensor.redistribute.assert_not_called()
        self.assertEqual(op.infer_layout(cache)[0][0].tensor_map, (2, 1))

        target = (Replicate(), Shard(1), Replicate())
        gathered = tensor.redistribute.return_value
        gathered.layout = _build_layout(mesh, target, 3)
        gathered.to_local.return_value = torch.tensor([[9.], [9.], [9.], [1.]], requires_grad=True)
        args, kwargs, cache = op.preprocess((tensor, 0, True), {})
        tensor.redistribute.assert_called_once_with(mesh, target)
        output = op.infer_layout(cache)[0][0]
        self.assertEqual(output.tensor_map, (-1, 1, -1))
        self.assertFalse(output.is_partial())
        torch.amax(*args, **kwargs).sum().backward()
        torch.testing.assert_close(args[0].grad, torch.tensor([[1/3], [1/3], [1/3], [0.]]))

    def test_amax_checks_axes_before_communication(self) -> None:
        """Reject invalid and repeated dimensions before gathering."""
        tensor = MagicMock(shape=(4, 4))
        tensor.layout.is_partial.return_value = False
        op = AmaxDistributedOp()
        with self.assertRaisesRegex(IndexError, "out of range"):
            op.preprocess((tensor, -3), {})
        with self.assertRaisesRegex(ValueError, "distinct reduction axes"):
            op.preprocess((tensor, (0, -2)), {})
        for dim in (True, False, (True,), [0, False]):
            with self.subTest(dim=dim), self.assertRaisesRegex(TypeError, "boolean"):
                op.preprocess((tensor, dim), {})
        tensor.layout.is_partial.return_value = True
        with self.assertRaisesRegex(ValueError, "Partial status"):
            op.preprocess((tensor, 0), {})
        tensor.redistribute.assert_not_called()

    def test_amax_scalar_axes(self) -> None:
        """Use the same empty axis tuple for scalar execution and layout inference."""
        tensor = MagicMock(shape=(), placements=(Replicate(),))
        tensor.layout.is_partial.return_value = False
        tensor.to_local.return_value = torch.tensor(3.)
        op = AmaxDistributedOp()
        for dim in (0, -1, (), None):
            args, kwargs, cache = op.preprocess((tensor, dim, True), {})
            self.assertEqual(args[1], ())
            self.assertEqual(cache[1:], [(), True])
            torch.testing.assert_close(torch.amax(*args, **kwargs), tensor.to_local())
        with self.assertRaisesRegex(ValueError, "distinct reduction axes"):
            op.preprocess((tensor, (0, -1)), {})
        with self.assertRaisesRegex(IndexError, "out of range"):
            op.preprocess((tensor, 1), {})
        tensor.redistribute.assert_not_called()

    def test_amax_cache_key_axis_order(self) -> None:
        """Share keys across equivalent axis permutations while preserving keepdim."""
        tensor = MagicMock(shape=(2, 3, 4), placements=(Replicate(),))
        tensor.layout.is_partial.return_value = False
        op = AmaxDistributedOp()
        keys = []
        for dim, keep in [((2, 0), True), ((0, -1), True), ((0, 2), False)]:
            args, _, cache = op.preprocess((tensor, dim, keep), {})
            self.assertEqual(args[1], (0, 2))
            keys.append(LayoutCacheKey.from_cache_values(cache))
        self.assertEqual(keys[0], keys[1])
        self.assertNotEqual(keys[0], keys[2])
        tensor.redistribute.assert_not_called()

    # ------------------------------------------------------------------
    # ReduceMaxDistributedOp — reduction scenarios
    # ------------------------------------------------------------------

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_reduce_max_data_parallel_1(self, mock_platform):
        """
        Feature: Data parallel.
        Description: reduce dp axis, keepdim=False.
        Expectation: dp axis reduced.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)

        op = ReduceMaxDistributedOp("ReduceMax")
        cache_values = [x_layout, 0, False]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert output_layout.tensor_map == (-1, -1), (
            f"ReduceMax failed. Expected (-1, -1), got {output_layout.tensor_map}"
        )
        # get_expand_impl is not overridden for reduce ops — returns None.
        # Verified once here; other reduction tests skip it.
        assert op.get_expand_impl(None, (output_layouts, None), cache_values) is None, (
            f"get_expand_impl should return None, "
            f"got {op.get_expand_impl(None, (output_layouts, None), cache_values)}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_reduce_max_model_parallel_2(self, mock_platform):
        """
        Feature: Model parallel.
        Description: reduce mp axis, keepdim=True.
        Expectation: mp axis -> None.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Replicate(), Replicate(), Shard(2)), 3)

        op = ReduceMaxDistributedOp("ReduceMax")
        cache_values = [x_layout, 2, True]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert output_layout.tensor_map == (-1, -1, -1), (
            f"ReduceMax failed. Expected (-1, -1, -1), got {output_layout.tensor_map}"
        )
        # get_expand_impl already verified in test_reduce_max_data_parallel_1

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_reduce_max_hybrid_parallel_3(self, mock_platform):
        """
        Feature: Hybrid parallel.
        Description: reduce cp axis, keepdim=False.
        Expectation: cp reduced, dp/mp kept.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Shard(1), Shard(2)), 3)

        op = ReduceMaxDistributedOp("ReduceMax")
        cache_values = [x_layout, 1, False]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert output_layout.tensor_map == (2, 0), (
            f"ReduceMax failed. Expected (2, 0), got {output_layout.tensor_map}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_reduce_max_reduce_multiple_dims_4(self, mock_platform):
        """
        Feature: Reduce over multiple dims.
        Description: reduce (0, 2), keepdim=True.
        Expectation: dp/mp -> None, cp kept.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Shard(1), Shard(2)), 3)

        op = ReduceMaxDistributedOp("ReduceMax")
        cache_values = [x_layout, (0, 2), True]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert output_layout.tensor_map == (-1, 1, -1), (
            f"ReduceMax failed. Expected (-1, 1, -1), got {output_layout.tensor_map}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_reduce_max_reduce_all_dims_5(self, mock_platform):
        """
        Feature: Reduce over all dims.
        Description: dim=None, keepdim=False.
        Expectation: all reduced.
        """
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Shard(1), Shard(2)), 3)

        op = ReduceMaxDistributedOp("ReduceMax")
        cache_values = [x_layout, None, False]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert output_layout.tensor_map == (), (
            f"ReduceMax failed. Expected (), got {output_layout.tensor_map}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_reduce_max_negative_dim(self, mock_platform):
        """Reduce with negative dim index — -1 means last axis (mp)."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Shard(1), Shard(2)), 3)

        op = ReduceMaxDistributedOp("ReduceMax")
        cache_values = [x_layout, -1, False]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        # dim=-1 → axis 2 (mp, tensor_map value 0); dp(2)+cp(1) kept
        assert output_layout.tensor_map == (2, 1), (
            f"ReduceMax failed. Expected (2, 1), got {output_layout.tensor_map}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_reduce_max_dim_as_list(self, mock_platform):
        """Reduce with dim as list — [0, 2], keepdim=True."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Shard(1), Shard(2)), 3)

        op = ReduceMaxDistributedOp("ReduceMax")
        cache_values = [x_layout, [0, 2], True]
        output_layouts, _ = op.infer_layout(cache_values)
        output_layout = output_layouts[0]

        assert output_layout.tensor_map == (-1, 1, -1), (
            f"ReduceMax failed. Expected (-1, 1, -1), got {output_layout.tensor_map}"
        )

    # ------------------------------------------------------------------
    # Preprocess tests
    # ------------------------------------------------------------------

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_preprocess_reduce_max(self, mock_platform):
        """preprocess for ReduceMax builds correct cache_values and local_args."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)

        # Create a mock DTensor
        mock_tensor = MagicMock()
        mock_tensor.layout = x_layout
        mock_tensor.to_local.return_value = "local_tensor"

        op = ReduceMaxDistributedOp("ReduceMax")
        local_args, local_kwargs, cache_values = op.preprocess(
            (mock_tensor, 0, False), {}
        )

        assert local_args == ("local_tensor", 0, False), (
            f"Expected ('local_tensor', 0, False), got {local_args}"
        )
        assert not local_kwargs, (
            f"Expected empty kwargs, got {local_kwargs}"
        )
        assert cache_values[0] is x_layout, (
            f"Expected layout in cache_values[0], got {cache_values[0]}"
        )
        assert cache_values[1] == 0, (
            f"Expected dim=0 in cache_values[1], got {cache_values[1]}"
        )
        assert cache_values[2] is False, (
            f"Expected keepdim=False in cache_values[2], got {cache_values[2]}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_preprocess_max_element_wise(self, mock_platform):
        """preprocess for MaxDistributedOp routes element-wise mode correctly."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        a_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)
        b_layout = _build_layout(mesh, (Replicate(), Shard(1), Replicate()), 3)

        mock_a = MagicMock()
        mock_a.layout = a_layout
        mock_a.to_local.return_value = "local_a"
        mock_b = MagicMock()
        mock_b.layout = b_layout
        mock_b.to_local.return_value = "local_b"

        op = MaxDistributedOp("max")
        local_args, local_kwargs, cache_values = op.preprocess(
            (mock_a, mock_b), {}
        )

        assert local_args == ("local_a", "local_b"), (
            f"Expected ('local_a', 'local_b'), got {local_args}"
        )
        assert cache_values == [a_layout, b_layout], (
            f"Expected two layouts in cache_values, got {cache_values}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_preprocess_max_reduction(self, mock_platform):
        """preprocess for MaxDistributedOp routes reduction mode correctly."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)

        mock_tensor = MagicMock()
        mock_tensor.layout = x_layout
        mock_tensor.to_local.return_value = "local_tensor"

        op = MaxDistributedOp("max")
        local_args, local_kwargs, cache_values = op.preprocess(
            (mock_tensor, 1, True), {}
        )

        assert local_args == ("local_tensor", 1, True), (
            f"Expected ('local_tensor', 1, True), got {local_args}"
        )
        assert cache_values == [x_layout, 1, True], (
            f"Expected [layout, 1, True], got {cache_values}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_preprocess_maxdim_primitive(self, mock_platform):
        """preprocess for MaxDim routes positional args with empty kwargs."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)

        mock_tensor = MagicMock()
        mock_tensor.layout = x_layout
        mock_tensor.to_local.return_value = "local_tensor"

        op = MaxDistributedOp("MaxDim")
        local_args, local_kwargs, cache_values = op.preprocess(
            (mock_tensor, 0, False), {}
        )

        assert local_args == ("local_tensor", 0, False), (
            f"Expected ('local_tensor', 0, False), got {local_args}"
        )
        assert not local_kwargs, (
            f"MaxDim Primitive should have empty kwargs, got {local_kwargs}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_preprocess_default_dim(self, mock_platform):
        """preprocess with torch.sum(tensor) — dim defaults to None, keepdim to False."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)

        mock_tensor = MagicMock()
        mock_tensor.layout = x_layout
        mock_tensor.to_local.return_value = "local_tensor"

        op = SumExtDistributedOp("sum")
        local_args, local_kwargs, cache_values = op.preprocess(
            (mock_tensor,), {}
        )

        assert local_args == ("local_tensor", None, False), (
            f"Expected ('local_tensor', None, False), got {local_args}"
        )
        assert cache_values[1] is None, (
            f"Expected dim=None in cache_values[1], got {cache_values[1]}"
        )
        assert cache_values[2] is False, (
            f"Expected keepdim=False in cache_values[2], got {cache_values[2]}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_preprocess_sum_ext_routes_none_dtype_positional(self, mock_platform):
        """SumExt requires the dtype slot even when dtype is None."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)

        mock_tensor = MagicMock()
        mock_tensor.layout = x_layout
        mock_tensor.to_local.return_value = "local_tensor"

        op = SumExtDistributedOp("SumExt")
        local_args, local_kwargs, cache_values = op.preprocess(
            (mock_tensor, None, False, None), {}
        )

        assert local_args == ("local_tensor", None, False, None), (
            f"Expected ('local_tensor', None, False, None), got {local_args}"
        )
        assert not local_kwargs, (
            f"SumExt should route dtype as positional, got {local_kwargs}"
        )
        assert cache_values == [x_layout, None, False], (
            f"Expected [layout, None, False], got {cache_values}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_preprocess_sum_ext_routes_explicit_dtype_positional(self, mock_platform):
        """preprocess routes explicit SumExt dtype as a positional argument."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)

        mock_tensor = MagicMock()
        mock_tensor.layout = x_layout
        mock_tensor.to_local.return_value = "local_tensor"

        dtype = object()
        op = SumExtDistributedOp("SumExt")
        local_args, local_kwargs, cache_values = op.preprocess(
            (mock_tensor, None, False, dtype), {}
        )

        assert local_args == ("local_tensor", None, False, dtype), (
            f"Expected ('local_tensor', None, False, dtype), got {local_args}"
        )
        assert not local_kwargs, (
            f"SumExt should route explicit dtype as positional, got {local_kwargs}"
        )
        assert cache_values == [x_layout, None, False], (
            f"Expected [layout, None, False], got {cache_values}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_preprocess_mean_ext_routes_none_dtype_positional(self, mock_platform):
        """MeanExt requires the dtype slot even when dtype is None."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)

        mock_tensor = MagicMock()
        mock_tensor.layout = x_layout
        mock_tensor.to_local.return_value = "local_tensor"

        op = MeanExtDistributedOp("MeanExt")
        local_args, local_kwargs, cache_values = op.preprocess(
            (mock_tensor, 1, False, None), {}
        )

        assert local_args == ("local_tensor", 1, False, None), (
            f"Expected ('local_tensor', 1, False, None), got {local_args}"
        )
        assert not local_kwargs, (
            f"MeanExt should route dtype as positional, got {local_kwargs}"
        )
        assert cache_values == [x_layout, 1, False], (
            f"Expected [layout, 1, False], got {cache_values}"
        )

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_preprocess_reduce_max_rejects_dtype(self, mock_platform):
        """ReduceMax raises TypeError when dtype argument is provided."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)

        mock_tensor = MagicMock()
        mock_tensor.layout = x_layout
        mock_tensor.to_local.return_value = "local_tensor"

        op = ReduceMaxDistributedOp("ReduceMax")
        with self.assertRaisesRegex(TypeError, "the `dtype` argument is not supported"):
            op.preprocess((mock_tensor, 1, False, None), {})

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_preprocess_maxdim_rejects_dtype(self, mock_platform):
        """MaxDim raises TypeError when dtype argument is provided."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)

        mock_tensor = MagicMock()
        mock_tensor.layout = x_layout
        mock_tensor.to_local.return_value = "local_tensor"

        op = MaxDistributedOp("MaxDim")
        with self.assertRaisesRegex(TypeError, "the `dtype` argument is not supported"):
            op.preprocess((mock_tensor, 1, False, None), {})

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_preprocess_torch_sum_routes_dtype_keyword(self, mock_platform):
        """preprocess keeps dtype as keyword-only for torch-style reduce ops."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)

        mock_tensor = MagicMock()
        mock_tensor.layout = x_layout
        mock_tensor.to_local.return_value = "local_tensor"

        dtype = object()
        op = SumExtDistributedOp("sum")
        local_args, local_kwargs, cache_values = op.preprocess(
            (mock_tensor, 1, True), {"dtype": dtype}
        )

        assert local_args == ("local_tensor", 1, True), (
            f"Expected ('local_tensor', 1, True), got {local_args}"
        )
        assert local_kwargs == {"dtype": dtype}, (
            f"Expected dtype keyword, got {local_kwargs}"
        )
        assert cache_values == [x_layout, 1, True], (
            f"Expected [layout, 1, True], got {cache_values}"
        )

    # ------------------------------------------------------------------
    # _normalize_reduce_args
    # ------------------------------------------------------------------

    def test_normalize_reduce_args_all_positional(self):
        """_normalize_reduce_args returns all-positional with empty kwargs."""
        args, kwargs = _normalize_reduce_args("tensor", 0, True)
        assert args == ("tensor", 0, True, None), (
            f"Expected ('tensor', 0, True, None), got {args}"
        )
        assert not kwargs, f"Expected empty kwargs, got {kwargs}"

    def test_normalize_reduce_args_defaults(self):
        """_normalize_reduce_args defaults dim=None, keepdim=False."""
        args, kwargs = _normalize_reduce_args("tensor")
        assert args == ("tensor", None, False, None), (
            f"Expected ('tensor', None, False, None), got {args}"
        )
        assert not kwargs, f"Expected empty kwargs, got {kwargs}"

    def test_normalize_reduce_args_dim_only(self):
        """_normalize_reduce_args with only dim specified."""
        args, kwargs = _normalize_reduce_args("tensor", dim=-1)
        assert args == ("tensor", -1, False, None), (
            f"Expected ('tensor', -1, False, None), got {args}"
        )

    def test_normalize_reduce_args_dtype_placeholder(self):
        """_normalize_reduce_args accepts frontend dtype placeholders."""
        args, kwargs = _normalize_reduce_args("tensor", None, False, None)
        assert args == ("tensor", None, False, None), (
            f"Expected ('tensor', None, False, None), got {args}"
        )
        assert not kwargs, f"Expected empty kwargs, got {kwargs}"

    # ------------------------------------------------------------------
    # Error cases
    # ------------------------------------------------------------------

    @patch("hyper_parallel.core.dtensor.device_mesh.dist")
    def test_infer_layout_invalid_dim_index(self, mock_platform):
        """infer_layout raises ValueError for out-of-range dim."""
        mesh = self._make_2x2x2_mesh(mock_platform)
        x_layout = _build_layout(mesh, (Shard(0), Replicate(), Replicate()), 3)

        op = ReduceMaxDistributedOp("ReduceMax")
        with self.assertRaises(ValueError):
            op.infer_layout([x_layout, 5, False])

    def test_torch_keyword_signatures(self) -> None:
        """Functional and method keywords retain Torch values, shapes and dtypes."""
        inputs = (
            torch.arange(1, 7, dtype=torch.float32).reshape(2, 3),
        )
        calls = (
            lambda x: torch.sum(input=x, dim=1, keepdim=True, dtype=torch.float64),
            lambda x: torch.mean(input=x, dim=1, keepdim=True, dtype=torch.float64),
            lambda x: torch.prod(input=x, dtype=torch.float64),
            lambda x: x.prod(dtype=torch.float64),
            lambda x: torch.prod(input=x, dim=1, keepdim=True, dtype=torch.float64),
            lambda x: torch.all(input=x, dim=1, keepdim=True),
            lambda x: torch.amax(input=x, dim=(0, -1), keepdim=True),
            lambda x: x.amax(dim=-1),
            lambda x: x.amax(dim=()),
            lambda x: x.amax(),
            lambda x: torch.max(input=x, other=x + 1),
            lambda x: torch.min(input=x, other=x + 1),
            lambda x: x.max(other=x + 1),
            lambda x: x.min(other=x + 1),
            lambda x: torch.max(input=x, dim=1, keepdim=True),
            lambda x: torch.min(input=x),
        )
        for index, call in enumerate(calls):
            with self.subTest(call=index):
                check_torch_signature(call, *inputs)


if __name__ == "__main__":
    unittest.main()
