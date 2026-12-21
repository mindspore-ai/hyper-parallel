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
"""CPU storage-reuse tests for grouped and ordinary activation swap."""

import contextlib
import importlib
import os
from unittest.mock import patch

import pytest
import torch

os.environ["HYPER_PARALLEL_PLATFORM"] = "torch"

from hyper_parallel.core.activation_checkpoint.swap import Storage, SwapGroup, SwapManager, SwapTensor
from tests.ut.core.activation_checkpoint.test_swap import _build_mock_platform


def _swap_plat_patch():
    """Use real CPU allocations and synchronous streams."""
    platform = _build_mock_platform()
    platform.get_stream_context = lambda: lambda _: contextlib.nullcontext()
    module = importlib.import_module("hyper_parallel.core.activation_checkpoint.swap")
    return patch.object(module, "platform", platform)


def _wrap(value: torch.Tensor, packed: bool) -> SwapTensor:
    """Exercise device-only registration on real CPU storage."""
    with patch.object(torch.Tensor, "device", property(lambda _: torch.device("cuda:0"))):
        return SwapTensor(value, "probe", group_swap=packed)


def _round_trip(group: SwapGroup, values: list) -> None:
    """Overwrite reallocated bytes to expose missed restores deterministically."""
    group.launch_offload(None)
    group.wait_offload()
    for value in values:
        storage = value.val.untyped_storage()
        if not storage.size():
            storage.resize_(value.storage_size)
            value.val.fill_(-1234)
    group.launch_load(None)
    group.wait_load()


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_same_offset_slices_preserve_entire_allocation(late: bool, packed: bool) -> None:
    """A prefix must never suppress a longer view, even with a late pack hook."""
    with _swap_plat_patch():
        original = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        base = original.clone()
        views = [_wrap(value, packed) for value in (base[:2], base[:5], base[2:4])]
        assert views[0].dedup_key() != views[1].dedup_key()
        storage, group = Storage(), SwapGroup("slices")
        if late:
            group.add(storage)
        storage[0].append(tuple(views))
        if not late:
            group.add(storage)
        _round_trip(group, views)
        torch.testing.assert_close(base, original)
        torch.testing.assert_close(views[1].get_val(), original[:5])


def test_group_packing_preserves_shared_views_and_swaps_others() -> None:
    """Rebinding a packed tensor must not strand a sibling view on the old allocation."""
    with _swap_plat_patch():
        x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        first, second = _wrap(x, True), _wrap(x.t(), False)
        others = [_wrap(torch.full((8,), float(i)), True) for i in range(2)]
        group, storage = SwapGroup("pack"), Storage()
        group.add(storage)
        storage[0].extend([first, second, *others])
        _round_trip(group, [first, second, *others])
        assert all(entry._group_managed for entry in others)
        assert first.val.untyped_storage().data_ptr() == second.val.untyped_storage().data_ptr()
        first.val[0, 0] = 42
        assert second.val[0, 0].item() == 42
        for i, entry in enumerate(others):
            torch.testing.assert_close(entry.get_val(), torch.full((8,), float(i)))


@pytest.mark.parametrize("packed", [False, True])
def test_neighboring_groups_share_a_live_tensor(packed: bool) -> None:
    """A later group can register a view while the previous offload is in flight."""
    with _swap_plat_patch(), patch.object(SwapManager, "_instance", None):
        manager = SwapManager()
        base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        views = []
        for name, value in (("a", base), ("b", base.t())):
            storage = Storage()
            views.append(_wrap(value, packed))
            storage[0].extend([views[-1], _wrap(torch.ones(3), packed)])
            manager.add_storage(name, storage)
            manager.launch_offload(name, copy_stream=1)
        for name in ("a", "b"):
            manager.wait_offload(name)
            assert base.untyped_storage().size() == 48
        for name in ("b", "a"):
            manager.launch_load(name, copy_stream=1)
            manager.wait_load(name)
        base[0, 0] = 47
        assert views[1].get_val()[0, 0].item() == 47
        torch.testing.assert_close(views[0].get_val(), views[1].get_val().t())
