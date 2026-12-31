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
"""Unit tests for unflatten layout inference and local views."""
import unittest
from copy import deepcopy
from unittest.mock import MagicMock, patch

import torch

from hyper_parallel.core.dtensor.device_mesh import _DEVICE_MESH_MAP, init_device_mesh
from hyper_parallel.core.dtensor.dtensor import DTensor, _LAYOUT_CACHE, _build_layout
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard, StridedShard
from hyper_parallel.core.shard._op_dispatch import LayoutCacheManager
from hyper_parallel.core.shard.ops.parallel_unflatten import UnflattenDistributedOp
from hyper_parallel.core.utils.communication import EXISTING_COMM_GROUPS


class TestParallelUnflatten(unittest.TestCase):
    """Verify layout, shard boundaries and metadata without a process group."""

    def setUp(self) -> None:
        """Create an isolated two-by-two mesh."""
        self._clear_caches()
        for name in ("dist", "_utils"):
            patcher = patch(f"hyper_parallel.core.dtensor.device_mesh.{name}")
            mock = patcher.start()
            self.addCleanup(patcher.stop)
            mock.get_world_size.return_value = 4
            mock.get_rank.return_value = 0
        self.mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
        self.op = UnflattenDistributedOp("unflatten")

    def tearDown(self) -> None:
        """Isolate subsequent tests from cached layouts."""
        self._clear_caches()

    @staticmethod
    def _clear_caches():
        EXISTING_COMM_GROUPS.clear()
        _DEVICE_MESH_MAP.clear()
        _LAYOUT_CACHE.clear()
        LayoutCacheManager.get_instance().clear_cache()

    def _infer(self, layout, dim, sizes, shape, local_sizes=None):
        """Check the local call arguments and return the inferred output layout."""
        values = [layout, dim, sizes, shape]
        result = self.op.infer_layout(values)
        self.assertIsNone(result[1])
        if local_sizes is None:
            self.assertIsNone(self.op.get_expand_impl(torch.unflatten, result, values))
        else:
            impl = self.op.get_expand_impl(torch.unflatten, result, values)
            self.assertTrue(callable(impl))
            local = object()
            with patch("torch.unflatten") as unflatten:
                impl(local, dim, sizes)
                unflatten.assert_called_once_with(local, dim % len(shape), local_sizes)
        return result[0][0]

    def test_preprocess_keywords_and_shape_cache(self) -> None:
        """Lists, torch.Size and tuples must share a key only for the same global shape."""
        layout = _build_layout(self.mesh, (Shard(0), Replicate()), 2)
        for width in (4, 8, 4):
            tensor = MagicMock(layout=layout, shape=(4, width))
            for sizes in ([2, -1], torch.Size([2, -1]), (2, -1)):
                args, kwargs, values = self.op.preprocess((), {"sizes": sizes, "dim": -1, "input": tensor})
                self.assertEqual(args, (tensor.to_local(), -1, (2, -1)))
                self.assertEqual(kwargs, {})
                self.assertEqual(values, [layout, -1, (2, -1), (4, width)])
                self._infer(*values)

    def test_unsharded_axis(self) -> None:
        """Splitting a replicated axis shifts only shards to its right."""
        for placement, dim, expected in (
            (Replicate(), 1, (-1, -1, -1)),
            (Shard(0), 1, (1, -1, -1)),
            (Shard(-1), -2, (-1, -1, 1)),
        ):
            with self.subTest(placement=placement, dim=dim):
                layout = _build_layout(self.mesh, (placement, Replicate()), 2)
                output = self._infer(layout, dim, (2, 2), (4, 4))
                self.assertEqual(output.tensor_map, expected)
                self.assertIs(output.mesh, self.mesh)
                self.assertEqual(len(layout.tensor_map), 2)

    def test_cached_dispatch(self) -> None:
        """Alternate axis lengths and call forms without reusing stale local sizes or data."""
        for offset, width in enumerate((4, 8, 4)):
            local = torch.arange(width * 2).reshape(4, width // 2) + offset
            tensor = DTensor.from_local(local, self.mesh, (Replicate(), Shard(-1)))
            if offset:
                output = torch.unflatten(input=tensor, dim=-1, sizes=[-1, 2])
            else:
                output = tensor.unflatten(-1, (-1, 2))
            self.assertIsInstance(output, DTensor)
            self.assertEqual(tuple(output.shape), (4, width // 2, 2))
            self.assertEqual(output.placements, (Replicate(), Shard(1)))
            self.assertTrue(torch.equal(output.to_local(), local.view(4, width // 4, 2)))

    def test_sharded_axis(self) -> None:
        """The first non-unit factor carries the original shard on a hybrid mesh."""
        layout = _build_layout(self.mesh, (Shard(0), Shard(1)), 2)
        for sizes, expected, local in (
            ((2, -1), (1, 0, -1), (1, 4)),
            ((-1, 2), (1, 0, -1), (2, 2)),
            ((1, 4, 2), (1, -1, 0, -1), (1, 2, 2)),
            ((8,), (1, 0), (4,)),
        ):
            with self.subTest(sizes=sizes):
                output = self._infer(layout, -1, sizes, (4, 8), local)
                self.assertEqual(output.tensor_map, expected)

    def test_same_axis_sharded_twice(self) -> None:
        """Two mesh axes can partition the first factor together."""
        layout = _build_layout(self.mesh, (Shard(0), Shard(0)), 2)
        output = self._infer(layout, 0, (4, 2), (8, 4), (1, 2))
        self.assertEqual(output.tensor_map, ((1, 0), -1, -1))

    def test_unnamed_mesh(self) -> None:
        """The mesh does not require axis aliases to split a view."""
        mesh = init_device_mesh("cpu", (4,))
        layout = _build_layout(mesh, (Shard(0),), 2)
        output = self._infer(layout, 0, (1, 4, 2), (8, 4), (1, 1, 2))
        self.assertEqual(output.tensor_map, (-1, 0, -1, -1))

    def test_partial(self) -> None:
        """A view preserves the pending reduction and its mesh axis."""
        layout = _build_layout(self.mesh, (Partial("max"), Shard(1)), 2)
        output = self._infer(layout, 1, (2, 2), (4, 4), (1, 2))
        self.assertTrue(output.is_partial())
        self.assertEqual(output.partial, layout.partial)
        self.assertEqual(output.tensor_map, (-1, 0, -1))

    def test_empty_axis(self) -> None:
        """An inferred zero remains a literal zero locally, even on a sharded axis."""
        layout = _build_layout(self.mesh, (Shard(0), Replicate()), 2)
        output = self._infer(layout, 1, (-1, 2), (4, 0))
        self.assertEqual(output.tensor_map, (1, -1, -1))
        output = self._infer(layout, 0, (2, -1), (0, 4), (2, 0))
        self.assertEqual(output.tensor_map, (-1, 1, -1))
        output = self._infer(layout, 0, (2, 2), (4, 0), (1, 2))
        self.assertEqual(output.tensor_map, (1, -1, -1))

    def test_explicit_metadata(self) -> None:
        """Global shape and stride follow the view without mutating input metadata."""
        for shape, stride, sizes in (
            ((4, 4), (1, 4), (2, 2)),
            ((4, 4), (1, 4), (4, 1)),
            ((0, 4), (1, 1), (2, 0)),
            ((0, 4), (1, 1), (0,)),
        ):
            with self.subTest(shape=shape, sizes=sizes):
                layout = deepcopy(_build_layout(self.mesh, (Replicate(), Shard(1)), 2))
                layout.set_tensor_meta(shape, stride, torch.float32)
                output = self._infer(layout, 0, sizes, shape)
                ref = torch.empty_strided(shape, stride).unflatten(0, sizes)
                self.assertEqual(output.tensor_shape, tuple(ref.shape))
                self.assertEqual(output.tensor_stride, ref.stride())
                self.assertEqual(output.tensor_dtype, ref.dtype)
                self.assertEqual(layout.tensor_shape, shape)
                self.assertEqual(layout.tensor_stride, stride)

    def test_view_and_backward(self) -> None:
        """Cached expansion uses current storage and keeps the non-contiguous gradient path."""
        layout = _build_layout(self.mesh, (Shard(0), Replicate()), 2)
        values = [layout, 0, (-1, 2), (8, 3)]
        impl = self.op.get_expand_impl(torch.unflatten, self.op.infer_layout(values), values)
        self.assertTrue(callable(impl))
        for offset in (0, 12):
            local = (torch.arange(12.0) + offset).reshape(3, 4).t().requires_grad_()
            view = impl(local, 0, (-1, 2))
            self.assertEqual(view.data_ptr(), local.data_ptr())
            self.assertEqual(tuple(view.shape), (2, 2, 3))
            self.assertTrue(torch.equal(view, local.view(2, 2, 3)))
            weights = torch.arange(12.0).reshape_as(view)
            (view * weights).sum().backward()
            self.assertTrue(torch.equal(local.grad, weights.reshape_as(local)))

    def test_invalid_sizes(self) -> None:
        """Reject malformed, ambiguous and globally inconsistent sizes."""
        layout = _build_layout(self.mesh, (Replicate(), Replicate()), 2)
        for sizes in ((), (-1, -1), (True, 4), (2.0, 2), (-2, 2), (0, -1), (3, -1), (3, 2)):
            with self.subTest(sizes=sizes), self.assertRaisesRegex(ValueError, "sizes"):
                self.op.infer_layout([layout, 0, sizes, (4, 4)])

    def test_invalid_dim(self) -> None:
        """Reject out-of-range and non-integer dimensions before indexing the shape."""
        layout = _build_layout(self.mesh, (Replicate(), Replicate()), 2)
        for dim in (-3, 2, False, 1.0):
            with self.subTest(dim=dim), self.assertRaisesRegex(ValueError, "dim"):
                self.op.infer_layout([layout, dim, (2, 2), (4, 4)])

    def test_invalid_layout(self) -> None:
        """Reject missing, inconsistent, uneven and interleaved layouts."""
        layout = _build_layout(self.mesh, (Shard(0), Replicate()), 2)
        uneven = _build_layout(self.mesh, (Shard(0, uneven_shard=True), Replicate()), 2)
        strided = _build_layout(self.mesh, (StridedShard(0, split_factor=2), Shard(0)), 2)
        for invalid, shape, message in (
            (None, (4, 4), "layout rank"),
            (layout, (4,), "layout rank"),
            (layout, (5, 4), "split evenly"),
            (uneven, (4, 4), "uniform"),
            (strided, (4, 4), "uniform"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.op.infer_layout([invalid, 0, (2, 2), shape])

    def test_cross_shard_boundary(self) -> None:
        """A local view cannot form a group from rows owned by two different ranks."""
        layout = _build_layout(self.mesh, (Shard(0), Replicate()), 2)
        with self.assertRaisesRegex(ValueError, "divisible"):
            self.op.infer_layout([layout, 0, (3, 2), (6, 4)])
        with self.assertRaisesRegex(ValueError, "one zero"):
            self.op.infer_layout([layout, 0, (0, 0), (0, 4)])
