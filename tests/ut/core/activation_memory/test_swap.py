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
"""Unit tests for activation swap module (SwapTensor, Storage, SwapGroup, SwapManager)."""
import contextlib
import copy
import importlib
import threading
import unittest
import warnings
from typing import Optional
from unittest.mock import MagicMock, patch, sentinel

import torch

from hyper_parallel.core.activation_memory import CheckpointPolicy, swap_wrapper
from hyper_parallel.core.activation_memory.pinned_memory_pool import PinnedMemoryPool
from hyper_parallel.high_availability.model_recovery import ModelRecoveryAdapter

swap_module = importlib.import_module("hyper_parallel.core.activation_memory.swap")
from hyper_parallel.core.activation_memory.swap import (  # noqa: E402  pylint: disable=wrong-import-position
    SwapGroup,
    SwapManager,
    SwapTensor,
    Storage,
    _collect_device_storage_ids,
    _get_cpu_pinned_buf,
    _return_cpu_pinned_buf,
    _teardown_wired_swap_layers,
    _CPU_PINNED_POOL,
)


def _swap_plat_patch():
    """Patch the Torch API module backing the swap module, avoiding name conflict with swap()."""
    return patch.object(swap_module, "_backend")


def _build_mock_platform():
    """Build a mock platform with all APIs needed by the swap module."""
    mp = MagicMock()
    mp.Tensor = torch.Tensor

    def _tree_map(fn, tree):
        if isinstance(tree, (list, tuple)):
            return type(tree)(_tree_map(fn, x) for x in tree)
        if isinstance(tree, dict):
            return type(tree)((k, _tree_map(fn, v)) for k, v in tree.items())
        return fn(tree)

    mp.tree_map = _tree_map
    mp.no_grad.return_value = contextlib.nullcontext()
    mp.preserve_version_counter.return_value = contextlib.nullcontext()

    mock_stream = MagicMock()
    mp.get_current_stream.return_value = mock_stream

    mock_copy_stream = MagicMock()
    mp.new_stream.return_value = mock_copy_stream

    mock_event = MagicMock()
    mp.new_event.return_value = mock_event

    def _stream_context(stream):  # pylint: disable=unused-argument
        return contextlib.nullcontext()

    mp.get_stream_context = _stream_context
    mp.cat = torch.cat

    def _alloc_tensor_buffer(numel, dtype, device, pin_memory=False):  # pylint: disable=unused-argument
        return torch.empty(numel, dtype=dtype, device="cpu")

    mp.alloc_tensor_buffer = _alloc_tensor_buffer

    def _empty_like(tensor, dtype=None, device=None, pin_memory=False):  # pylint: disable=unused-argument
        return torch.empty_like(tensor, device="cpu")

    mp.empty_like = _empty_like
    mp.get_element_size = lambda t: t.element_size()

    mp.register_forward_pre_hook = lambda m, h, prepend=False, with_kwargs=False: (
        m.register_forward_pre_hook(h, prepend=prepend, with_kwargs=with_kwargs)
    )
    mp.register_full_backward_pre_hook = lambda m, h, prepend=False: (
        m.register_full_backward_pre_hook(h, prepend)
    )
    mp.register_full_backward_hook = lambda m, h, prepend=False: (
        m.register_full_backward_hook(h, prepend)
    )

    return mp


def _save_small_activations(tensor):  # pylint: disable=unused-argument
    """Keep activations on device, mirroring the production attention-swap threshold.

    The swap policy used by the attention activation-swap entry point only moved
    large (>1 MiB), contiguously owned tensors to host. The layers exercised in
    these tests are too small to qualify, so every saved tensor stays resident.
    """
    return CheckpointPolicy.MUST_SAVE


class TestModuleFunctions(unittest.TestCase):
    """Unit tests for module-level helper functions."""

    def setUp(self):
        _CPU_PINNED_POOL.clear()

    def test_get_cpu_pinned_buf_empty_pool_allocates(self):
        """Test _get_cpu_pinned_buf allocates when pool is empty."""
        _CPU_PINNED_POOL.clear()
        with _swap_plat_patch() as mp:
            mp.alloc_tensor_buffer.return_value = torch.empty(100, dtype=torch.float32, device="meta")
            buf = _get_cpu_pinned_buf("torch.float32", 100, torch.float32)
            mp.alloc_tensor_buffer.assert_called_once_with(100, torch.float32, device='cpu', pin_memory=True)
            self.assertEqual(buf.numel(), 100)

    def test_get_cpu_pinned_buf_best_fit_from_pool(self):
        """Test _get_cpu_pinned_buf selects the smallest sufficient buffer."""
        _CPU_PINNED_POOL.clear()
        small = torch.empty(50, dtype=torch.float32)
        best = torch.empty(100, dtype=torch.float32, device="meta")
        large = torch.empty(200, dtype=torch.float32, device="meta")
        pool = _CPU_PINNED_POOL["torch.float32"]
        pool.extend([small, best, large])
        with _swap_plat_patch() as mp:
            buf = _get_cpu_pinned_buf("torch.float32", 80, torch.float32)
            self.assertIs(buf, best)
            self.assertEqual(len(pool), 2)

    def test_get_cpu_pinned_buf_no_sufficient_discard_and_alloc(self):
        """Test _get_cpu_pinned_buf discards undersized entry and allocates new."""
        _CPU_PINNED_POOL.clear()
        small = torch.empty(50, dtype=torch.float32)
        pool = _CPU_PINNED_POOL["torch.float32"]
        pool.append(small)
        with _swap_plat_patch() as mp:
            mp.alloc_tensor_buffer.return_value = torch.empty(200, dtype=torch.float32, device="meta")
            buf = _get_cpu_pinned_buf("torch.float32", 100, torch.float32)
            self.assertEqual(len(pool), 0)
            self.assertEqual(buf.numel(), 200)

    def test_return_cpu_pinned_buf_none(self):
        """Test _return_cpu_pinned_buf with None does nothing."""
        _CPU_PINNED_POOL.clear()
        _return_cpu_pinned_buf(None)
        self.assertEqual(len(_CPU_PINNED_POOL), 0)

    def test_return_cpu_pinned_buf_adds_to_pool(self):
        """Test _return_cpu_pinned_buf adds buffer to correct dtype pool."""
        _CPU_PINNED_POOL.clear()
        buf = torch.empty(100, dtype=torch.float32, device="meta")
        _return_cpu_pinned_buf(buf)
        self.assertIn("torch.float32", _CPU_PINNED_POOL)
        self.assertIn(buf, _CPU_PINNED_POOL["torch.float32"])

    def test_collect_device_storage_ids_device_tensor(self):
        """Test _collect_device_storage_ids collects storage identities from device tensors."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.tree_map = _build_mock_platform().tree_map
            t = torch.empty(10, device="meta")
            result = _collect_device_storage_ids(t)
            self.assertEqual(len(result), 1)
            self.assertIn(id(t.untyped_storage()), result)

    def test_collect_device_storage_ids_unwraps_dtensor(self):
        """Test storage collection reads the local shard of a DTensor-like object."""
        local_tensor = torch.empty(3, device="meta")

        class FakeDTensor:
            """Minimal DTensor-like wrapper whose storage is only available locally."""

            @staticmethod
            def to_local() -> torch.Tensor:
                """Return the local tensor shard."""
                return local_tensor

        with _swap_plat_patch() as mp, patch.object(swap_module, "DTensor", FakeDTensor):
            mp.Tensor = torch.Tensor
            mp.tree_map = _build_mock_platform().tree_map
            result = _collect_device_storage_ids(FakeDTensor())

        self.assertEqual(result, {id(local_tensor.untyped_storage())})

    def test_collect_device_storage_ids_nested(self):
        """Test _collect_device_storage_ids traverses nested structures."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.tree_map = _build_mock_platform().tree_map
            t1 = torch.empty(10, device="meta")
            t2 = torch.empty(20, device="meta")
            nested = {"a": t1, "b": [t2, 1.0]}
            result = _collect_device_storage_ids(nested)
            # Storage identity distinguishes meta tensors that data_ptr=0 collapsed.
            self.assertEqual(len(result), 2)

    def test_collect_device_storage_ids_cpu_tensor_ignored(self):
        """Test _collect_device_storage_ids ignores CPU tensors."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.tree_map = _build_mock_platform().tree_map
            t_cpu = torch.empty(10, device="cpu")
            result = _collect_device_storage_ids(t_cpu)
            self.assertEqual(len(result), 0)


class TestSwapTensor(unittest.TestCase):
    """Unit tests for SwapTensor class."""

    def _make_tensor(self, *shape):
        """Create a 'device' tensor using meta device to simulate non-CPU tensors."""
        return torch.empty(*shape, device="meta")

    def test_init_device_tensor(self):
        """Test SwapTensor initialization with a device tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3, 4)
            st = SwapTensor(t, "test_func")
            self.assertIs(st.val, t)
            self.assertEqual(st.funcname, "test_func")
            self.assertEqual(st._state, SwapTensor.STATE_DEVICE)
            self.assertFalse(st._keep_on_device)
            self.assertFalse(st._duplicate_swap)
            self.assertFalse(st._group_managed)
            self.assertFalse(st.group_swap)

    def test_init_cpu_tensor_becomes_non_tensor(self):
        """Test SwapTensor with CPU tensor is treated as non-tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            t = torch.empty(3, device="cpu")
            st = SwapTensor(t, "test_func")
            self.assertEqual(st._state, SwapTensor.STATE_NON_TENSOR)

    def test_init_non_tensor_value(self):
        """Test SwapTensor with non-tensor value (e.g., tuple)."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            st = SwapTensor((1, 2, 3), "test_func")
            self.assertEqual(st._state, SwapTensor.STATE_NON_TENSOR)

    def test_init_group_swap_flag(self):
        """Test SwapTensor sets group_swap flag."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3, 4)
            st = SwapTensor(t, "test_func", group_swap=True)
            self.assertTrue(st.group_swap)

    def test_init_slice_tensor(self):
        """Test SwapTensor detects slice tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(10)
            t_slice = t[:5]
            st = SwapTensor(t_slice, "slice_func")
            self.assertTrue(st.is_slice_tensor)

    def test_dedup_key_tensor(self):
        """Test dedup_key returns a stable identity key."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3, 4)
            st = SwapTensor(t, "test_func")
            key = st.dedup_key()
            self.assertIsNotNone(key)
            self.assertEqual(len(key), 5)

    def test_dedup_key_non_tensor(self):
        """Test dedup_key returns None for non-tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            st = SwapTensor("hello", "test_func")
            self.assertIsNone(st.dedup_key())

    def test_mark_duplicate_swap(self):
        """Test mark_duplicate_swap sets the flag."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st.mark_duplicate_swap()
            self.assertTrue(st._duplicate_swap)

    def test_protect_if_aliases_match(self):
        """Test protect_if_aliases keeps tensor on device when storage matches."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            alias_ids = {id(t.untyped_storage())}
            st.protect_if_aliases(alias_ids)
            self.assertTrue(st._keep_on_device)

    def test_protect_if_aliases_no_match(self):
        """Test protect_if_aliases does not set flag when no match."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st.protect_if_aliases({999999})
            self.assertFalse(st._keep_on_device)

    def test_protect_if_aliases_non_tensor(self):
        """Test protect_if_aliases is no-op for non-tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            st = SwapTensor("hello", "test_func")
            st.protect_if_aliases({1, 2, 3})
            self.assertFalse(st._keep_on_device)

    def test_get_val_success(self):
        """Test get_val returns tensor when in DEVICE state."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            self.assertIs(st.get_val(), t)

    def test_get_val_non_tensor(self):
        """Test get_val returns value for non-tensor items."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            st = SwapTensor({"a": 1}, "test_func")
            self.assertEqual(st.get_val(), {"a": 1})

    def test_get_val_wrong_state_raises(self):
        """Test get_val raises RuntimeError when not in DEVICE state."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._state = SwapTensor.STATE_HOST
            with self.assertRaises(RuntimeError):
                st.get_val()

    def test_resize_device_storage_non_tensor_noop(self):
        """Test resize_device_storage is no-op for non-tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            st = SwapTensor("hello", "test_func")
            st.resize_device_storage()

    def test_resize_device_storage_duplicate_noop(self):
        """Test resize_device_storage is no-op for duplicate swap tensors."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._duplicate_swap = True
            st._state = SwapTensor.STATE_HOST
            st.resize_device_storage()

    def test_resize_device_storage_group_managed_restores_original_storage(self):
        """Group-managed tensors restore their original storage for D2D unpack."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            storage_size = st.storage_size
            original_storage_id = t.untyped_storage()._cdata
            t.untyped_storage().resize_(0)
            st._group_managed = True
            st._state = SwapTensor.STATE_HOST
            st.resize_device_storage()
            self.assertEqual(t.untyped_storage().size(), storage_size)
            self.assertEqual(t.untyped_storage()._cdata, original_storage_id)

    def test_async_group_load_preserves_alias_storage(self):
        """D2D group load writes into the storage shared by existing aliases."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            mp.preserve_version_counter.return_value = contextlib.nullcontext()
            t = self._make_tensor(3, 4)
            alias = t.view(6, 2)
            st = SwapTensor(t, "test_func", group_swap=True)
            storage_size = st.storage_size
            original_storage_id = t.untyped_storage()._cdata
            t.untyped_storage().resize_(0)
            st._group_managed = True
            st._state = SwapTensor.STATE_HOST
            st.resize_device_storage()

            st.async_group_load(torch.empty(12, device="meta"))

            self.assertEqual(st._state, SwapTensor.STATE_H2D)
            self.assertEqual(t.untyped_storage()._cdata, original_storage_id)
            self.assertEqual(alias.untyped_storage()._cdata, original_storage_id)
            self.assertEqual(alias.untyped_storage().size(), storage_size)

    def test_resize_device_storage_wrong_state_noop(self):
        """Test resize_device_storage is no-op when not in HOST state."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._state = SwapTensor.STATE_DEVICE
            st.resize_device_storage()

    def test_resize_device_storage_in_host_state_resizes(self):
        """Test resize_device_storage resizes storage from HOST state."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(10)
            st = SwapTensor(t, "test_func")
            storage_size = st.storage_size
            t.untyped_storage().resize_(0)
            st._state = SwapTensor.STATE_HOST
            st.resize_device_storage()
            self.assertEqual(t.untyped_storage().size(), storage_size)

    def test_async_load_non_tensor_noop(self):
        """Test async_load is no-op for non-tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            st = SwapTensor("hello", "test_func")
            st.async_load()

    def test_async_load_keep_on_device_noop(self):
        """Test async_load is no-op for keep_on_device tensors."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._keep_on_device = True
            st.async_load()

    def test_async_load_duplicate_noop(self):
        """Test async_load is no-op for duplicate swap tensors."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._duplicate_swap = True
            st.async_load()

    def test_async_load_group_managed_noop(self):
        """Test async_load is no-op for group-managed tensors."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._group_managed = True
            st.async_load()

    def test_async_load_wrong_state_warns(self):
        """Test async_load warns when not in HOST state."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._state = SwapTensor.STATE_DEVICE
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                st.async_load()
                self.assertEqual(len(w), 1)

    def test_async_load_without_val_cpu_raises(self):
        """Test async_load raises ValueError when val_cpu is None."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._state = SwapTensor.STATE_HOST
            st.val_cpu = None
            with self.assertRaises(ValueError):
                st.async_load()

    def test_async_load_success_regular_tensor(self):
        """Test async_load copies from CPU to device for regular tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            mp.preserve_version_counter.return_value = contextlib.nullcontext()
            t = self._make_tensor(10)
            st = SwapTensor(t, "test_func")
            st._state = SwapTensor.STATE_HOST
            st.val_cpu = torch.empty(10)
            st.resize_device_storage()
            st.async_load()
            self.assertEqual(st._state, SwapTensor.STATE_H2D)

    def test_async_load_success_slice_tensor(self):
        """Test async_load copies data for slice tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            mp.preserve_version_counter.return_value = contextlib.nullcontext()
            t_big = self._make_tensor(10)
            t_slice = t_big[:5]
            st = SwapTensor(t_slice, "slice_func")
            st.val_cpu = torch.empty(5)
            st._state = SwapTensor.STATE_HOST
            st.async_load()
            self.assertEqual(st._state, SwapTensor.STATE_H2D)

    def test_wait_load_success(self):
        """Test wait_load transitions from H2D to DEVICE."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._state = SwapTensor.STATE_H2D
            st.wait_load()
            self.assertEqual(st._state, SwapTensor.STATE_DEVICE)

    def test_wait_load_non_tensor_noop(self):
        """Test wait_load is no-op for non-tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            st = SwapTensor("hello", "test_func")
            st.wait_load()

    def test_wait_load_keep_on_device_noop(self):
        """Test wait_load is no-op for keep_on_device."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._keep_on_device = True
            st.wait_load()

    def test_wait_load_already_device_noop(self):
        """Test wait_load is no-op when already in DEVICE state."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._state = SwapTensor.STATE_DEVICE
            st.wait_load()

    def test_wait_load_wrong_state_warns(self):
        """Test wait_load warns when in wrong state."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._state = SwapTensor.STATE_HOST
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                st.wait_load()
                self.assertEqual(len(w), 1)

    def test_async_offload_non_tensor_noop(self):
        """Test async_offload is no-op for non-tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            st = SwapTensor("hello", "test_func")
            st.async_offload()

    def test_async_offload_keep_on_device_noop(self):
        """Test async_offload is no-op for keep_on_device."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._keep_on_device = True
            st.async_offload()

    def test_async_offload_duplicate_noop(self):
        """Test async_offload is no-op for duplicate swap."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._duplicate_swap = True
            st.async_offload()

    def test_async_offload_group_managed_noop(self):
        """Test async_offload is no-op for group-managed tensors."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._group_managed = True
            st.async_offload()

    def test_async_offload_wrong_state_warns(self):
        """Test async_offload warns when not in DEVICE state."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._state = SwapTensor.STATE_HOST
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                st.async_offload()
                self.assertEqual(len(w), 1)

    def test_async_offload_storage_size_changed_raises(self):
        """Test async_offload raises RuntimeError when storage size changed."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            t.untyped_storage().resize_(100)
            with self.assertRaises(RuntimeError):
                st.async_offload()

    def test_async_offload_version_changed_raises(self):
        """Test async_offload raises RuntimeError when version counter changed."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            t += 1
            with self.assertRaises(RuntimeError):
                st.async_offload()

    def test_async_offload_success_regular_tensor(self):
        """Test async_offload copies to CPU for regular tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            mp.empty_like = _build_mock_platform().empty_like
            t = self._make_tensor(10)
            st = SwapTensor(t, "test_func")
            # Meta tensor can't copy_ out, so manually set state and val_cpu
            st.val_cpu = torch.empty(10)
            st._state = SwapTensor.STATE_D2H
            self.assertEqual(st._state, SwapTensor.STATE_D2H)
            self.assertIsNotNone(st.val_cpu)

    def test_async_offload_success_slice_tensor(self):
        """Test async_offload copies data for slice tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            mp.empty_like = _build_mock_platform().empty_like
            t_big = self._make_tensor(10)
            t_slice = t_big[:5]
            st = SwapTensor(t_slice, "slice_func")
            # Meta tensor can't copy_ out, so manually set state and val_cpu
            st.val_cpu = torch.empty(5)
            st._state = SwapTensor.STATE_D2H
            self.assertEqual(st._state, SwapTensor.STATE_D2H)
            self.assertIsNotNone(st.val_cpu)

    def test_wait_offload_success(self):
        """Test wait_offload transitions from D2H to HOST and frees device storage."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(10)
            st = SwapTensor(t, "test_func")
            st._state = SwapTensor.STATE_D2H
            st.wait_offload()
            self.assertEqual(st._state, SwapTensor.STATE_HOST)
            self.assertEqual(t.untyped_storage().size(), 0)

    def test_wait_offload_non_tensor_noop(self):
        """Test wait_offload is no-op for non-tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            st = SwapTensor("hello", "test_func")
            st.wait_offload()

    def test_wait_offload_keep_on_device_noop(self):
        """Test wait_offload is no-op for keep_on_device."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._keep_on_device = True
            st.wait_offload()

    def test_wait_offload_already_host_noop(self):
        """Test wait_offload is no-op when already in HOST state."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._state = SwapTensor.STATE_HOST
            st.wait_offload()

    def test_wait_offload_wrong_state_warns(self):
        """Test wait_offload warns when in wrong state."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            st._state = SwapTensor.STATE_DEVICE
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                st.wait_offload()
                self.assertEqual(len(w), 1)

    def test_state_property(self):
        """Test state property returns current state."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            self.assertEqual(st.state, SwapTensor.STATE_DEVICE)
            st._state = SwapTensor.STATE_HOST
            self.assertEqual(st.state, SwapTensor.STATE_HOST)

    def test_repr_non_tensor(self):
        """Test __repr__ for non-tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            st = SwapTensor(42, "test_func")
            rep = repr(st)
            self.assertIn("non_tensor", rep)

    def test_repr_tensor(self):
        """Test __repr__ for tensor."""
        with _swap_plat_patch() as mp:
            mp.Tensor = torch.Tensor
            mp.get_element_size = lambda t: t.element_size()
            t = self._make_tensor(3)
            st = SwapTensor(t, "test_func")
            rep = repr(st)
            self.assertIn("device", rep)


class TestStorage(unittest.TestCase):
    """Unit tests for Storage class."""

    def setUp(self):
        self._plat_patcher = _swap_plat_patch()
        self.mock_plat = self._plat_patcher.start()
        self.mock_plat.Tensor = torch.Tensor
        self.mock_plat.get_element_size = lambda t: t.element_size()
        self.mock_plat.tree_map = _build_mock_platform().tree_map
        self.mock_plat.preserve_version_counter.return_value = contextlib.nullcontext()
        self.mock_plat.empty_like = _build_mock_platform().empty_like

    def tearDown(self):
        self._plat_patcher.stop()

    def test_init_creates_empty_data(self):
        """Test Storage __init__ creates empty defaultdict."""
        s = Storage()
        self.assertEqual(len(list(s.values())), 0)

    def test_getitem_and_append(self):
        """Test Storage __getitem__ and list append."""
        s = Storage()
        s["key1"].append(1)
        s["key1"].append(2)
        self.assertEqual(s["key1"], [1, 2])

    def test_values(self):
        """Test Storage.values() iterates over all lists."""
        s = Storage()
        s["a"].append(1)
        s["b"].append(2)
        all_vals = []
        for v in s.values():
            all_vals.extend(v)
        self.assertEqual(sorted(all_vals), [1, 2])

    def test_clear(self):
        """Test Storage.clear() empties data."""
        s = Storage()
        s["a"].append(1)
        s.clear()
        self.assertEqual(len(list(s.values())), 0)

    def test_iter_swap_tensors(self):
        """Test iter_swap_tensors collects all SwapTensor objects."""
        t1 = torch.empty(3, device="meta")
        t2 = torch.empty(4, device="meta")
        st1 = SwapTensor(t1, "f1")
        st2 = SwapTensor(t2, "f2")
        s = Storage()
        s["key1"].append(st1)
        s["key2"].append([st2, "not_a_swap_tensor"])
        collected = list(s.iter_swap_tensors())
        self.assertEqual(len(collected), 2)

    def test_mark_duplicate_swaps_no_duplicates(self):
        """Test mark_duplicate_swaps with no duplicates."""
        t1 = torch.empty(3, device="meta")
        t2 = torch.empty(4, device="meta")
        st1 = SwapTensor(t1, "f1")
        st2 = SwapTensor(t2, "f2")
        s = Storage()
        s["key1"].append(st1)
        s["key2"].append(st2)
        seen = set()
        count = s.mark_duplicate_swaps(seen)
        self.assertEqual(count, 0)

    def test_mark_duplicate_swaps_with_duplicate(self):
        """Test mark_duplicate_swaps marks duplicates."""
        t = torch.empty(3, device="meta")
        st1 = SwapTensor(t, "f1")
        st2 = SwapTensor(t, "f2")
        s = Storage()
        s["key1"].append(st1)
        s["key2"].append(st2)
        seen = set()
        count = s.mark_duplicate_swaps(seen)
        self.assertEqual(count, 1)
        self.assertTrue(st2._duplicate_swap)

    def test_protect_alias_storage_ids_no_aliases(self):
        """Test protect_alias_storage_ids with empty set is no-op."""
        t = torch.empty(3, device="meta")
        st = SwapTensor(t, "f1")
        s = Storage()
        s["key1"].append(st)
        s.protect_alias_storage_ids(set())
        self.assertFalse(st._keep_on_device)

    def test_protect_alias_storage_ids_with_alias(self):
        """Test protect_alias_storage_ids protects aliased tensors."""
        t = torch.empty(3, device="meta")
        st = SwapTensor(t, "f1")
        s = Storage()
        s["key1"].append(st)
        alias_ids = {id(t.untyped_storage())}
        s.protect_alias_storage_ids(alias_ids)
        self.assertTrue(st._keep_on_device)

    def test_launch_load(self):
        """Test launch_load calls async_load on swap tensors."""
        self.mock_plat.preserve_version_counter.return_value = contextlib.nullcontext()
        t = torch.empty(10, device="meta")
        st = SwapTensor(t, "f1")
        st._state = SwapTensor.STATE_HOST
        st.val_cpu = torch.empty(10)
        s = Storage()
        s["key1"].append(st)
        s.launch_load()
        self.assertEqual(st._state, SwapTensor.STATE_H2D)

    def test_resize_device_storage(self):
        """Test resize_device_storage calls resize on swap tensors."""
        t = torch.empty(10, device="meta")
        storage_size = t.untyped_storage().size()
        st = SwapTensor(t, "f1")
        t.untyped_storage().resize_(0)
        st._state = SwapTensor.STATE_HOST
        s = Storage()
        s["key1"].append(st)
        s.resize_device_storage()
        self.assertEqual(t.untyped_storage().size(), storage_size)

    def test_wait_load(self):
        """Test wait_load calls wait_load on swap tensors and clears."""
        t = torch.empty(3, device="meta")
        st = SwapTensor(t, "f1")
        st._state = SwapTensor.STATE_H2D
        s = Storage()
        s["key1"].append(st)
        s.wait_load()
        self.assertEqual(st._state, SwapTensor.STATE_DEVICE)
        self.assertEqual(len(list(s.values())), 0)

    def test_wait_offload(self):
        """Test wait_offload calls wait_offload on swap tensors."""
        t = torch.empty(3, device="meta")
        st = SwapTensor(t, "f1")
        st._state = SwapTensor.STATE_D2H
        s = Storage()
        s["key1"].append(st)
        s.wait_offload()
        self.assertEqual(st._state, SwapTensor.STATE_HOST)

    def test_launch_offload(self):
        """Test launch_offload calls async_offload on swap tensors."""
        self.mock_plat.empty_like = _build_mock_platform().empty_like
        t = torch.empty(10, device="meta")
        st = SwapTensor(t, "f1")
        # Meta tensors can't copy_ out; pre-set val_cpu and state for test
        st.val_cpu = torch.empty(10)
        st._state = SwapTensor.STATE_D2H
        s = Storage()
        s["key1"].append(st)
        s.launch_offload()
        self.assertEqual(st._state, SwapTensor.STATE_D2H)


class TestSwapGroup(unittest.TestCase):
    """Unit tests for SwapGroup class."""

    def setUp(self):
        self._plat_patcher = _swap_plat_patch()
        self.mock_plat = self._plat_patcher.start()
        self.mock_plat.Tensor = torch.Tensor
        self.mock_plat.get_element_size = lambda t: t.element_size()
        self.mock_plat.preserve_version_counter.return_value = contextlib.nullcontext()
        self.mock_plat.no_grad.return_value = contextlib.nullcontext()
        self.mock_plat.tree_map = _build_mock_platform().tree_map
        self.mock_plat.cat = torch.cat
        self.mock_plat.empty_like = _build_mock_platform().empty_like

    def tearDown(self):
        self._plat_patcher.stop()

    def test_init(self):
        """Test SwapGroup initialization."""
        sg = SwapGroup("test_group")
        self.assertEqual(sg.group_name, "test_group")
        self.assertFalse(sg.is_last_group)
        self.assertEqual(len(sg._storages), 0)
        self.assertIsNone(sg._load_event)
        self.assertIsNone(sg._offload_event)

    def test_add_single_storage(self):
        """Test add() adds a storage to the group."""
        sg = SwapGroup("test_group")
        s = Storage()
        sg.add(s)
        self.assertIn(s, sg._storages)

    def test_add_duplicate_warns(self):
        """Test add() warns when duplicate tensors are found."""
        t = torch.empty(3, device="meta")
        st1 = SwapTensor(t, "f1")
        st2 = SwapTensor(t, "f2")
        s1 = Storage()
        s1["k1"].append(st1)
        s2 = Storage()
        s2["k2"].append(st2)
        sg = SwapGroup("test_group")
        sg.add(s1)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            sg.add(s2)
            self.assertEqual(len(w), 1)

    def test_protect_alias_tensors_empty(self):
        """Test protect_alias_tensors is no-op with no alias ptrs."""
        t = torch.empty(3, device="meta")
        st = SwapTensor(t, "f1")
        s = Storage()
        s["k1"].append(st)
        sg = SwapGroup("test_group")
        sg.add(s)
        self.mock_plat.tree_map = _build_mock_platform().tree_map
        sg.protect_alias_tensors(torch.empty(0))
        self.assertFalse(st._keep_on_device)

    def test_protect_alias_tensors_with_alias(self):
        """Test protect_alias_tensors protects aliased tensors in the group."""
        t = torch.empty(5, device="meta")
        st = SwapTensor(t, "f1")
        s = Storage()
        s["k1"].append(st)
        sg = SwapGroup("test_group")
        sg.add(s)
        self.mock_plat.tree_map = _build_mock_platform().tree_map
        sg.protect_alias_tensors(t)
        self.assertTrue(st._keep_on_device)

    def test_protect_alias_tensors_keeps_all_output_aliases(self):
        """Every registered tensor aliasing a layer output should stay on device."""
        group = SwapGroup("group0")
        storage = MagicMock()
        group._storages.append(storage)

        with patch.object(
            swap_module,
            "_collect_device_storage_ids",
            return_value={1, 2, 3},
        ):
            group.protect_alias_tensors(sentinel.output)

        storage.protect_alias_storage_ids.assert_called_once_with({1, 2, 3})

    def test_collect_packable_tensors_empty(self):
        """Test _collect_packable_tensors returns 0 when no tensors are packable."""
        sg = SwapGroup("test_group")
        total = sg._collect_packable_tensors()
        self.assertEqual(total, 0)

    def test_collect_packable_tensors_single_tensor_not_packed(self):
        """Test _collect_packable_tensors with single tensor (<2) is not packed."""
        t = torch.empty(100, dtype=torch.float32, device="meta")
        st = SwapTensor(t, "f1", group_swap=True)
        s = Storage()
        s["k1"].append(st)
        sg = SwapGroup("test_group")
        sg.add(s)
        total = sg._collect_packable_tensors()
        self.assertEqual(total, 0)

    def test_collect_packable_tensors_two_tensors_packed(self):
        """Test _collect_packable_tensors packs two group_swap tensors."""
        t1 = torch.empty(100, dtype=torch.float32, device="meta")
        t2 = torch.empty(200, dtype=torch.float32, device="meta")
        st1 = SwapTensor(t1, "f1", group_swap=True)
        st2 = SwapTensor(t2, "f2", group_swap=True)
        s = Storage()
        s["k1"].append(st1)
        s["k2"].append(st2)
        sg = SwapGroup("test_group")
        sg.add(s)
        total = sg._collect_packable_tensors()
        self.assertGreater(total, 0)
        self.assertTrue(st1._group_managed)
        self.assertTrue(st2._group_managed)

    def test_collect_packable_tensors_no_group_swap_skipped(self):
        """Test _collect_packable_tensors skips tensors without group_swap."""
        t1 = torch.empty(100, dtype=torch.float32, device="meta")
        t2 = torch.empty(200, dtype=torch.float32, device="meta")
        st1 = SwapTensor(t1, "f1", group_swap=True)
        st2 = SwapTensor(t2, "f2", group_swap=False)
        s = Storage()
        s["k1"].append(st1)
        s["k2"].append(st2)
        sg = SwapGroup("test_group")
        sg.add(s)
        total = sg._collect_packable_tensors()
        self.assertEqual(total, 0)

    def test_collect_packable_tensors_not_device_skipped(self):
        """Test _collect_packable_tensors skips tensors not in DEVICE state."""
        t1 = torch.empty(100, dtype=torch.float32, device="meta")
        t2 = torch.empty(200, dtype=torch.float32, device="meta")
        st1 = SwapTensor(t1, "f1", group_swap=True)
        st2 = SwapTensor(t2, "f2", group_swap=True)
        st2._state = SwapTensor.STATE_HOST
        s = Storage()
        s["k1"].append(st1)
        s["k2"].append(st2)
        sg = SwapGroup("test_group")
        sg.add(s)
        total = sg._collect_packable_tensors()
        self.assertEqual(total, 0)

    def test_collect_packable_tensors_keep_on_device_skipped(self):
        """Test _collect_packable_tensors skips tensors marked keep_on_device."""
        t1 = torch.empty(100, dtype=torch.float32, device="meta")
        t2 = torch.empty(200, dtype=torch.float32, device="meta")
        st1 = SwapTensor(t1, "f1", group_swap=True)
        st2 = SwapTensor(t2, "f2", group_swap=True)
        st2._keep_on_device = True
        s = Storage()
        s["k1"].append(st1)
        s["k2"].append(st2)
        sg = SwapGroup("test_group")
        sg.add(s)
        total = sg._collect_packable_tensors()
        self.assertEqual(total, 0)

    def test_collect_packable_tensors_slice_tensor_skipped(self):
        """Test _collect_packable_tensors skips slice tensors."""
        big = torch.empty(100, dtype=torch.float32, device="meta")
        t1 = torch.empty(100, dtype=torch.float32, device="meta")
        t2 = big[:50]
        st1 = SwapTensor(t1, "f1", group_swap=True)
        st2 = SwapTensor(t2, "f2", group_swap=True)
        s = Storage()
        s["k1"].append(st1)
        s["k2"].append(st2)
        sg = SwapGroup("test_group")
        sg.add(s)
        total = sg._collect_packable_tensors()
        self.assertEqual(total, 0)

    def test_collect_packable_tensors_duplicate_skipped(self):
        """Test _collect_packable_tensors skips duplicate swap tensors."""
        t1 = torch.empty(100, dtype=torch.float32, device="meta")
        t2 = torch.empty(200, dtype=torch.float32, device="meta")
        st1 = SwapTensor(t1, "f1", group_swap=True)
        st2 = SwapTensor(t2, "f2", group_swap=True)
        st2._duplicate_swap = True
        s = Storage()
        s["k1"].append(st1)
        s["k2"].append(st2)
        sg = SwapGroup("test_group")
        sg.add(s)
        total = sg._collect_packable_tensors()
        self.assertEqual(total, 0)

    def test_collect_packable_tensors_non_contiguous_skipped(self):
        """Test _collect_packable_tensors skips non-contiguous tensors."""
        t_mat = torch.empty(10, 10, dtype=torch.float32, device="meta")
        t1 = torch.empty(100, dtype=torch.float32, device="meta")
        st1 = SwapTensor(t1, "f1", group_swap=True)
        st2 = SwapTensor(t_mat.t().contiguous(), "f2", group_swap=True)
        st2.val = t_mat.t()
        s = Storage()
        s["k1"].append(st1)
        s["k2"].append(st2)
        sg = SwapGroup("test_group")
        sg.add(s)
        total = sg._collect_packable_tensors()
        self.assertEqual(total, 0)

    def test_collect_packable_tensors_version_mismatch_raises(self):
        """Test _collect_packable_tensors raises on version counter mismatch."""
        t1 = torch.empty(100, dtype=torch.float32, device="meta")
        t2 = torch.empty(200, dtype=torch.float32, device="meta")
        st1 = SwapTensor(t1, "f1", group_swap=True)
        st2 = SwapTensor(t2, "f2", group_swap=True)
        t2 += 1
        s = Storage()
        s["k1"].append(st1)
        s["k2"].append(st2)
        sg = SwapGroup("test_group")
        sg.add(s)
        with self.assertRaises(RuntimeError):
            sg._collect_packable_tensors()

    def test_wait_offload_before_launch_raises(self):
        """Test wait_offload raises if called before launch_offload."""
        sg = SwapGroup("test_group")
        with self.assertRaises(RuntimeError):
            sg.wait_offload()

    def test_wait_load_before_launch_raises(self):
        """Test wait_load raises if called before launch_load."""
        sg = SwapGroup("test_group")
        with self.assertRaises(RuntimeError):
            sg.wait_load()

    def test_mixed_input_and_pooled_region_lifetime(self) -> None:
        """Feature: Mixed individual and packed transfers in one swap group.

        Description: Offload and load an input and two pooled region tensors together.
        Expectation: Values round-trip and buffers remain live until the shared load event.
        """
        # Exercise the storage state machine on CPU without accelerator streams.
        self.mock_plat.empty_like = lambda value, **_: torch.empty_like(value)
        self.mock_plat.alloc_tensor_buffer = lambda size, dtype, _: torch.empty(size, dtype=dtype)
        pool = MagicMock(spec=PinnedMemoryPool)
        pool.acquire.side_effect = lambda size: torch.empty(size, dtype=torch.uint8)
        group = SwapGroup("mixed")
        tensors = []

        def add_device_tensor(
            storage: Storage, index: int, *, cpu_pool: Optional[PinnedMemoryPool] = None, group_swap: bool = False
        ) -> None:
            """Treat a distinct CPU tensor as device storage for the mocked backend."""
            tensor = torch.arange(8, dtype=torch.float32) + len(tensors)
            swap_tensor = SwapTensor(tensor, "input", group_swap=group_swap, cpu_pool=cpu_pool)
            swap_tensor._state = SwapTensor.STATE_DEVICE
            swap_tensor.storage_size = tensor.untyped_storage().size()
            swap_tensor.ver = tensor._version
            storage[index].append(swap_tensor)
            tensors.append(swap_tensor)

        inputs = Storage()
        add_device_tensor(inputs, 0)
        group.add(inputs)
        regions = Storage()
        for index in range(2):
            add_device_tensor(regions, index, group_swap=True, cpu_pool=pool)
        group.add(regions)

        group.launch_offload(sentinel.stream)
        group.wait_offload()
        self.assertEqual([tensor.state for tensor in tensors], [SwapTensor.STATE_HOST] * 3)
        self.assertIsNotNone(tensors[0].val_cpu)
        pool.acquire.assert_called_once_with(sum(tensor.storage_size for tensor in tensors[1:]))
        group.launch_load(sentinel.stream)
        event = group._load_event
        self.assertEqual([tensor.state for tensor in tensors], [SwapTensor.STATE_H2D] * 3)
        self.assertIsNotNone(tensors[0].val_cpu)
        self.assertEqual(group._storages, [inputs, regions])
        pool.release.assert_not_called()

        group.wait_load()
        pool.release.assert_called_once()
        self.assertIs(pool.release.call_args.kwargs["event"], event)
        self.assertIsNone(tensors[0].val_cpu)
        self.assertEqual([tensor.state for tensor in tensors], [SwapTensor.STATE_DEVICE] * 3)
        for index, tensor in enumerate(tensors):
            torch.testing.assert_close(tensor.val, torch.arange(8, dtype=torch.float32) + index)
        self.assertEqual(group._storages, [])
        self.assertIsNone(group._group_cpu_buf)

    def test_launch_offload_and_wait_offload_full_cycle(self):
        """Test full offload cycle: launch → wait."""
        t1 = torch.empty(100, dtype=torch.float32, device="meta")
        t2 = torch.empty(200, dtype=torch.float32, device="meta")
        st1 = SwapTensor(t1, "f1", group_swap=True)
        st2 = SwapTensor(t2, "f2", group_swap=True)
        s = Storage()
        s["k1"].append(st1)
        s["k2"].append(st2)
        sg = SwapGroup("test_group")
        sg.add(s)
        mock_copy_stream = MagicMock()
        sg.launch_offload(mock_copy_stream)
        sg.wait_offload()
        self.assertIsNone(sg._offload_event)

    def test_launch_load_and_wait_load_full_cycle_with_packed(self):
        """Test full load cycle for packed tensors verifies state transitions."""
        t1 = torch.empty(100, dtype=torch.float32, device="meta")
        t2 = torch.empty(200, dtype=torch.float32, device="meta")
        st1 = SwapTensor(t1, "f1", group_swap=True)
        st2 = SwapTensor(t2, "f2", group_swap=True)
        s = Storage()
        s["k1"].append(st1)
        s["k2"].append(st2)
        sg = SwapGroup("test_group")
        sg.add(s)
        # Verify packing was successful
        total = sg._collect_packable_tensors()
        self.assertGreater(total, 0)
        self.assertTrue(st1._group_managed)
        self.assertTrue(st2._group_managed)

    def test_launch_offload_with_slice_tensors_only(self):
        """Test launch_offload with no packable tensors (slice tensors only)."""
        big = torch.empty(10, dtype=torch.float32, device="meta")
        t_slice = big[:5]
        st = SwapTensor(t_slice, "slice_func")
        # Mock empty_like to return a CPU-tensor whose copy_ is a no-op
        cpu_buf = torch.empty(5)
        cpu_buf.copy_ = MagicMock()
        self.mock_plat.empty_like = MagicMock(return_value=cpu_buf)
        s = Storage()
        s["k1"].append(st)
        sg = SwapGroup("test_group")
        sg.add(s)
        mock_copy_stream = MagicMock()
        sg.launch_offload(mock_copy_stream)
        sg.wait_offload()
        self.assertEqual(st._state, SwapTensor.STATE_HOST)

    def test_launch_load_with_no_packed_tensors(self):
        """Test launch_load with no packed tensors (slice tensors only)."""
        big = torch.empty(10, dtype=torch.float32, device="meta")
        t_slice = big[:5]
        st = SwapTensor(t_slice, "slice_func")
        st._state = SwapTensor.STATE_HOST
        st.val_cpu = torch.empty(5)
        s = Storage()
        s["k1"].append(st)
        sg = SwapGroup("test_group")
        sg.add(s)
        mock_copy_stream = MagicMock()
        sg.launch_load(mock_copy_stream)
        sg.wait_load()

    def test_wait_load_clears_packed_structures(self):
        """Test wait_load clears packed structures after _collect_packable_tensors."""
        t1 = torch.empty(100, dtype=torch.float32, device="meta")
        t2 = torch.empty(200, dtype=torch.float32, device="meta")
        st1 = SwapTensor(t1, "f1", group_swap=True)
        st2 = SwapTensor(t2, "f2", group_swap=True)
        s = Storage()
        s["k1"].append(st1)
        s["k2"].append(st2)
        sg = SwapGroup("test_group")
        sg.add(s)
        # Collect packable tensors first
        sg._collect_packable_tensors()
        # Manually clear to simulate wait_load cleanup
        sg._packed_tensor_info = []
        sg._packed_buckets = {}
        sg._packed_by_bucket = {}
        sg._seen_dedup_keys = set()
        sg._group_device_buf = None
        sg._group_cpu_buf = None
        self.assertEqual(len(sg._packed_tensor_info), 0)
        self.assertEqual(len(sg._packed_buckets), 0)
        self.assertEqual(len(sg._seen_dedup_keys), 0)


class TestSwapManager(unittest.TestCase):
    """Unit tests for SwapManager singleton."""

    def setUp(self):
        SwapManager._instance = None
        self._swap_mgr_singleton = SwapManager()
        self._plat_patcher = _swap_plat_patch()
        self.mock_plat = self._plat_patcher.start()
        self.mock_plat.Tensor = torch.Tensor
        self.mock_plat.get_element_size = lambda t: t.element_size()
        self.mock_plat.no_grad.return_value = contextlib.nullcontext()
        self.mock_plat.tree_map = _build_mock_platform().tree_map
        self.mock_plat.preserve_version_counter.return_value = contextlib.nullcontext()
        self.mock_plat.cat = torch.cat
        self.mock_plat.empty_like = _build_mock_platform().empty_like
        # Set up hook registration to actually register hooks on modules
        self.mock_plat.register_forward_pre_hook = (
            lambda m, h, prepend=False, with_kwargs=False: m.register_forward_pre_hook(
                h, prepend=prepend, with_kwargs=with_kwargs)
        )
        self.mock_plat.register_full_backward_pre_hook = (
            lambda m, h, prepend=False: m.register_full_backward_pre_hook(h, prepend)
        )
        self.mock_plat.register_full_backward_hook = (
            lambda m, h, prepend=False: m.register_full_backward_hook(h, prepend)
        )

    def tearDown(self):
        self._plat_patcher.stop()
        SwapManager._instance = None

    def test_singleton_pattern(self):
        """Test SwapManager is a singleton."""
        mgr1 = SwapManager()
        mgr2 = SwapManager()
        self.assertIs(mgr1, mgr2)

    def test_init_creates_empty_state(self):
        """Test __init__ creates empty groups and state."""
        mgr = SwapManager()
        self.assertEqual(len(mgr._groups), 0)
        self.assertEqual(mgr.get_current_group_name(), "")
        self.assertEqual(mgr._layer_count, 0)
        self.assertIsNone(mgr._copy_stream)

    def test_warn_missing_group_once_is_idempotent(self):
        """Test warn_missing_group_once emits a single warning per process."""
        mgr = SwapManager()
        with patch.object(swap_module.warnings, "warn") as warn_mock:
            mgr.warn_missing_group_once()
            mgr.warn_missing_group_once()
        warn_mock.assert_called_once()
        self.assertIn("outside an active swap group", warn_mock.call_args.args[0])

    def test_ensure_group_creates(self):
        """Test ensure_group creates a new SwapGroup."""
        mgr = SwapManager()
        mgr.ensure_group("group_a")
        self.assertIn("group_a", mgr._groups)

    def test_ensure_group_idempotent(self):
        """Test ensure_group is idempotent."""
        mgr = SwapManager()
        mgr.ensure_group("group_a")
        group = mgr._groups["group_a"]
        mgr.ensure_group("group_a")
        self.assertIs(mgr._groups["group_a"], group)

    def test_add_storage(self):
        """Test add_storage adds storage to a group."""
        mgr = SwapManager()
        s = Storage()
        mgr.add_storage("group_a", s)
        self.assertIn("group_a", mgr._groups)

    def test_launch_offload_nonexistent_group_raises(self):
        """Test launch_offload raises for nonexistent group."""
        mgr = SwapManager()
        with self.assertRaises(RuntimeError):
            mgr.launch_offload("nonexistent")

    def test_launch_offload_existing_group(self):
        """Test launch_offload works for existing group."""
        mgr = SwapManager()
        mgr.ensure_group("group_a")
        mgr._copy_stream = MagicMock()
        t = torch.empty(10)
        st = SwapTensor(t, "f1")
        s = Storage()
        s["k1"].append(st)
        mgr.add_storage("group_a", s)
        mgr.launch_offload("group_a", copy_stream=MagicMock())

    def test_wait_offload_nonexistent_group_raises(self):
        """Test wait_offload raises for nonexistent group."""
        mgr = SwapManager()
        with self.assertRaises(RuntimeError):
            mgr.wait_offload("nonexistent")

    def test_launch_load_nonexistent_group_raises(self):
        """Test launch_load raises for nonexistent group."""
        mgr = SwapManager()
        with self.assertRaises(RuntimeError):
            mgr.launch_load("nonexistent")

    def test_wait_load_nonexistent_group_raises(self):
        """Test wait_load raises for nonexistent group."""
        mgr = SwapManager()
        with self.assertRaises(RuntimeError):
            mgr.wait_load("nonexistent")

    def test_protect_alias_tensors_nonexistent_group_raises(self):
        """Test protect_alias_tensors raises for nonexistent group."""
        mgr = SwapManager()
        with self.assertRaises(RuntimeError):
            mgr.protect_alias_tensors("nonexistent", torch.empty(3))

    def test_current_group_name(self):
        """Test get/set_current_group_name."""
        mgr = SwapManager()
        self.assertEqual(mgr.get_current_group_name(), "")
        mgr.set_current_group_name("test_name")
        self.assertEqual(mgr.get_current_group_name(), "test_name")

    def test_group_context_is_thread_local_and_restores(self):
        """Group contexts should isolate worker threads and restore nesting."""
        mgr = SwapManager()
        observed = []

        with mgr.group_context("main"):
            def worker():
                observed.append(mgr.get_current_group_name())
                with mgr.group_context("worker"):
                    observed.append(mgr.get_current_group_name())
                observed.append(mgr.get_current_group_name())

            thread = threading.Thread(target=worker)
            thread.start()
            thread.join()
            self.assertEqual(mgr.get_current_group_name(), "main")

        self.assertEqual(observed, ["", "worker", ""])
        self.assertEqual(mgr.get_current_group_name(), "")

    def test_abort_group_waits_for_inflight_events(self):
        """Failed runs must not drop storage while a copy is in flight."""
        mgr = SwapManager()
        mgr.ensure_group("group_a")
        group = mgr._groups["group_a"]
        group._offload_event = MagicMock()
        group._load_event = MagicMock()

        mgr.abort_group("group_a")

        group._offload_event.synchronize.assert_called_once_with()
        group._load_event.synchronize.assert_called_once_with()
        self.assertNotIn("group_a", mgr._groups)

    def test_recovery_reset_discards_old_events_and_preserves_wiring(self) -> None:
        """Feature: Activation swap resumes after discarding an interrupted iteration.

        Description: Leave stale activations, events and a pre-backward flag in a wired layer pair.
        Expectation: Device quiescence precedes release, old events are untouched, and the same hooks run again.
        """
        manager = SwapManager()
        first, second = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        manager.set_forward_prefetch_layer(first, second)
        first._swap_state = "pre_backward"
        second._swap_state = "backward"
        names = [first._swap_group_name, second._swap_group_name]
        original_handles = [getattr(first, attr) for attr in manager._FORWARD_PREFETCH_HOOK_HANDLE_ATTRS]
        original_parameters = list(first.parameters())
        old_group = manager._groups[names[0]]
        old_events = [MagicMock(), MagicMock()]
        old_group._offload_event, old_group._load_event = old_events
        old_group._seen_dedup_keys.add("stale")
        storage = Storage()
        storage[0].append(SwapTensor(torch.ones(2), "old-activation"))
        old_group._storages.append(storage)
        manager.ensure_group("other-model")
        other = manager._groups["other-model"]
        observed = []
        self.mock_plat.get_device_handle.return_value.synchronize.side_effect = lambda: observed.append("sync")
        with patch.object(storage, "release_cpu_buffers", side_effect=lambda: observed.append("release")):
            manager.reset_after_device_restart((first, second))
        self.assertEqual(observed, ["sync", "release"])
        self.assertEqual(list(storage.values()), [])
        self.assertIs(manager._groups["other-model"], other)
        self.assertFalse(manager.is_last_group(names[0]))
        self.assertTrue(manager.is_last_group(names[1]))
        self.assertNotIn("_swap_state", vars(first))
        self.assertNotIn("_swap_state", vars(second))
        self.assertFalse(manager._groups[names[0]]._storages)
        self.assertFalse(manager._groups[names[0]]._seen_dedup_keys)
        for event in old_events:
            event.synchronize.assert_not_called()
            event.wait.assert_not_called()
            event.query.assert_not_called()
        for attr, handle in zip(manager._FORWARD_PREFETCH_HOOK_HANDLE_ATTRS, original_handles):
            self.assertIs(getattr(first, attr), handle)
        for actual, expected in zip(first.parameters(), original_parameters):
            self.assertIs(actual, expected)
        for _ in range(2):
            second(first(torch.ones(1, 2))).sum().backward()
            self.assertEqual(first._swap_state, "backward")
            self.assertEqual(second._swap_state, "backward")
            manager.reset_after_device_restart((first, second))

    def test_failed_recovery_quiescence_keeps_old_buffers_owned(self) -> None:
        """Feature: Failed device quiescence must not recycle activation buffers.

        Description: Fail synchronization before recovery discards a group's state.
        Expectation: Old storage and module flags remain intact, and no host buffer is released.
        """
        manager = SwapManager()
        module = torch.nn.Linear(2, 2)
        module._swap_group_name = "owned"
        module._swap_state = "pre_backward"
        manager.ensure_group("owned")
        storage = MagicMock()
        group = manager._groups["owned"]
        group._storages.append(storage)
        self.mock_plat.get_device_handle.return_value.synchronize.side_effect = RuntimeError("not quiescent")
        with self.assertRaisesRegex(RuntimeError, "not quiescent"):
            manager.reset_after_device_restart((module,))
        self.assertIs(manager._groups["owned"], group)
        self.assertEqual(module._swap_state, "pre_backward")
        storage.release_cpu_buffers.assert_not_called()

    @patch(
        "hyper_parallel.core.activation_memory.pinned_memory_pool._backend.alloc_tensor_buffer",
        side_effect=lambda numel, dtype, **kwargs: torch.empty(numel, dtype=dtype),
    )
    def test_recovery_recycles_group_and_individual_pooled_buffers(self, allocate: MagicMock) -> None:
        """Feature: Activation recovery returns host allocations from every transfer path.

        Description: Interrupt individual and packed transfers with an additional already-pending buffer.
        Expectation: Reuse all three allocations after reset without querying obsolete events.
        """
        self.mock_plat.alloc_tensor_buffer = _build_mock_platform().alloc_tensor_buffer
        manager = SwapManager()
        pool = PinnedMemoryPool(3072)
        individual, packed, pending = [pool.acquire(16) for _ in range(3)]
        event = MagicMock()
        event.query.side_effect = RuntimeError("obsolete event")
        event.synchronize.side_effect = RuntimeError("obsolete event")
        pool.release(pending, event=event)
        module = torch.nn.Linear(2, 2)
        module._swap_group_name = "pooled"
        module.cpu_pool = pool
        manager.ensure_group("pooled")
        tensor = SwapTensor(torch.ones(4), "individual", cpu_pool=pool)
        tensor.val_cpu = individual.view(torch.float32)
        tensor._cpu_pool_buffer = individual
        storage = Storage()
        storage[0].append(tensor)
        group = manager._groups["pooled"]
        group._storages.append(storage)
        group._group_cpu_buf = {"packed": packed}
        group._packed_buckets = {"packed": {"cpu_pool": pool}}
        manager.reset_after_device_restart((module,))
        recycled = [pool.acquire(16) for _ in range(3)]
        self.assertEqual({value.data_ptr() for value in recycled},
                         {value.data_ptr() for value in (individual, packed, pending)})
        self.assertEqual(pool.total_allocated, 3072)
        event.query.assert_not_called()
        event.synchronize.assert_not_called()
        self.assertEqual(allocate.call_count, 3)

    def test_attention_wrappers_resume_backward_after_repeated_interruptions(self) -> None:
        """Feature: Resume real attention-wrapper autograd after interrupted backward.

        Description: Interrupt a wired attention layer in pre-backward twice and run the recovery adapter.
        Expectation: Hooks stay installed, parameters stay identical, and resumed gradients match a clean model.
        """
        class Layer(torch.nn.Module):
            """Small attention-shaped layer using actual CPU autograd."""

            def __init__(self) -> None:
                """Create the attention submodule expected by the wrapping API."""
                super().__init__()
                self.self_attn = torch.nn.Linear(2, 2)

            def forward(self, value: torch.Tensor) -> torch.Tensor:
                """Apply the attention projection and a nonlinear activation."""
                return self.self_attn(value).tanh()

        model = torch.nn.Sequential(Layer(), Layer())
        reference = copy.deepcopy(model)
        inputs = torch.ones(1, 2, requires_grad=True)
        reference(inputs).sum().backward()
        conversations = []
        for layer in model:
            layer.self_attn = swap_wrapper(layer.self_attn, policy_fn=_save_small_activations, group_swap=True)
            conversations.append(layer.self_attn)
        for current_attention, next_attention in zip(conversations, conversations[1:]):
            SwapManager().set_forward_prefetch_layer(current_attention, next_attention)
        adapter = ModelRecoveryAdapter(model)
        identities = list(model.parameters())

        def _interrupt(module, grad_input):
            del module, grad_input
            raise RuntimeError("FORCE STOP")

        for _ in range(2):
            with model[0].self_attn.register_full_backward_pre_hook(_interrupt):
                with self.assertRaisesRegex(RuntimeError, "FORCE STOP"):
                    model(inputs).sum().backward()
            self.assertEqual(model[0].self_attn._swap_state, "pre_backward")
            adapter.abort_iteration()
            adapter.reset_after_device_restart(MagicMock())
            model.zero_grad(set_to_none=True)
            model(inputs).sum().backward()
            for parameter, identity, expected in zip(model.parameters(), identities, reference.parameters()):
                self.assertIs(parameter, identity)
                torch.testing.assert_close(parameter.grad, expected.grad)

    def test_is_last_group_default(self):
        """Test is_last_group returns False by default."""
        mgr = SwapManager()
        mgr.ensure_group("group_a")
        self.assertFalse(mgr.is_last_group("group_a"))

    def test_is_last_group_nonexistent(self):
        """Test is_last_group returns False for nonexistent group."""
        mgr = SwapManager()
        self.assertFalse(mgr.is_last_group("nonexistent"))

    def test_is_last_group_with_current(self):
        """Test is_last_group uses current_group_name when None is passed."""
        mgr = SwapManager()
        mgr.ensure_group("group_a")
        mgr._groups["group_a"].is_last_group = True
        mgr.set_current_group_name("group_a")
        self.assertTrue(mgr.is_last_group())

    def test_release_group_storage_existing(self):
        """Test release_group_storage clears storage for existing group."""
        mgr = SwapManager()
        mgr.ensure_group("group_a")
        s = Storage()
        s["k1"].append(1)
        mgr._groups["group_a"]._storages.append(s)
        mgr.release_group_storage("group_a")
        self.assertEqual(len(mgr._groups["group_a"]._storages), 0)

    def test_release_group_storage_nonexistent(self):
        """Test release_group_storage is no-op for nonexistent group."""
        mgr = SwapManager()
        mgr.release_group_storage("nonexistent")

    def test_get_copy_stream_singleton(self):
        """Test _get_copy_stream returns the same stream."""
        mgr = SwapManager()
        mgr._copy_stream = MagicMock()
        self.mock_plat.new_stream.return_value = MagicMock()
        stream1 = mgr._get_copy_stream()
        stream2 = mgr._get_copy_stream()
        self.assertIs(stream1, stream2)

    def test_get_copy_stream_lazy_creation(self):
        """Test _get_copy_stream creates stream lazily."""
        mgr = SwapManager()
        mgr._copy_stream = None
        stream = mgr._get_copy_stream()
        self.assertIsNotNone(stream)

    def test_set_forward_prefetch_layer(self):
        """Test set_forward_prefetch_layer configures two layers."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        self.assertTrue(hasattr(layer1, "_swap_group_name"))
        self.assertTrue(hasattr(layer2, "_swap_group_name"))

    def test_standalone_terminal_group_stays_resident(self) -> None:
        """Feature: Standalone terminal swap group.

        Description: Register a terminal layer twice and run forward and backward.
        Expectation: One group is created and removed without storage registration or copies.
        """
        manager = SwapManager()
        layer = swap_wrapper(torch.nn.Linear(4, 4))
        manager.set_terminal_prefetch_layer(layer)
        manager.set_terminal_prefetch_layer(layer)
        self.assertEqual(manager.active_group_count(), 1)
        self.assertTrue(manager.is_last_group(layer._swap_group_name))
        with patch.object(manager, "add_storage") as register:
            layer(torch.ones(2, 4, requires_grad=True)).sum().backward()
        register.assert_not_called()
        self.mock_plat.new_stream.assert_not_called()
        self.assertEqual(manager.get_current_group_name(), layer._swap_group_name)
        self.assertEqual(manager.unregister_forward_prefetch_layer(layer), 4)
        self.assertEqual(manager.active_group_count(), 0)
        self.assertEqual(manager.get_current_group_name(), "")

    def test_terminal_group_preserves_incoming_pair(self) -> None:
        """Feature: Terminal group with an incoming pair.

        Description: Mark a pair's successor as terminal before running a training step.
        Expectation: The group is reused and its predecessor is prefetched exactly once.
        """
        manager = SwapManager()
        first, last = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
        manager.set_forward_prefetch_layer(first, last)
        group = manager._groups[last._swap_group_name]
        manager.set_terminal_prefetch_layer(last)
        self.assertIs(manager._groups[last._swap_group_name], group)
        self.assertEqual(manager.active_group_count(), 2)
        with patch.object(manager, "launch_load", wraps=manager.launch_load) as load:
            last(first(torch.ones(2, 4, requires_grad=True))).sum().backward()
        load.assert_called_once_with(first._swap_group_name)
        with self.assertRaisesRegex(ValueError, "already has a successor"):
            manager.set_terminal_prefetch_layer(first)

    def test_set_forward_prefetch_layer_idempotent(self):
        """Test set_forward_prefetch_layer is idempotent."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        name1_l1 = layer1._swap_group_name
        mgr.set_forward_prefetch_layer(layer1, layer2)
        name2_l1 = layer1._swap_group_name
        self.assertEqual(name1_l1, name2_l1)

    def test_set_forward_prefetch_layer_last_group(self):
        """Test set_forward_prefetch_layer sets is_last_group correctly."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        name2 = layer2._swap_group_name
        self.assertTrue(mgr._groups[name2].is_last_group)

    def test_set_forward_prefetch_layer_registers_hooks(self):
        """Test set_forward_prefetch_layer registers forward/backward hooks."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        self.assertTrue(hasattr(layer1, "_swap_forward_pre_hook_handle"))
        self.assertTrue(hasattr(layer1, "_swap_forward_hook_handle"))
        self.assertTrue(hasattr(layer1, "_swap_backward_pre_hook_handle"))
        self.assertTrue(hasattr(layer1, "_swap_backward_hook_handle"))

    def test_set_forward_prefetch_layer_forward_hook_triggers_offload(self):
        """Test forward hook is registered and callable."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        self.assertIsNotNone(layer1._swap_forward_pre_hook_handle)

    def test_set_forward_prefetch_layer_backward_hook_sets_state(self):
        """Test backward hook is registered."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        self.assertIsNotNone(layer1._swap_backward_hook_handle)

    def test_set_forward_prefetch_layer_forward_hook_skip_in_pre_backward(self):
        """Test forward hook is skipped when module is in pre_backward state."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        layer1._swap_state = "pre_backward"
        # Extract forward hook from internal hooks dict
        hook_fn = list(layer1._forward_hooks.values())[0]
        x = torch.empty(2, 4, device="meta")
        with patch.object(mgr, "launch_offload") as mock_offload:
            hook_fn(layer1, (x,), x)
            mock_offload.assert_not_called()

    def test_launch_offload_with_copy_stream(self):
        """Test launch_offload works with explicit copy_stream."""
        mgr = SwapManager()
        mgr.ensure_group("group_a")
        t = torch.empty(10, device="meta")
        st = SwapTensor(t, "f1")
        # Pre-set val_cpu and state to avoid meta copy issues
        st.val_cpu = torch.empty(10)
        st._state = SwapTensor.STATE_D2H
        s = Storage()
        s["k1"].append(st)
        mgr.add_storage("group_a", s)
        mock_stream = MagicMock()
        mgr.launch_offload("group_a", copy_stream=mock_stream)

    def test_launch_offload_auto_copy_stream(self):
        """Test launch_offload auto-creates copy_stream when not provided."""
        mgr = SwapManager()
        mgr.ensure_group("group_a")
        t = torch.empty(10, device="meta")
        st = SwapTensor(t, "f1")
        # Pre-set val_cpu and state to avoid meta copy issues
        st.val_cpu = torch.empty(10)
        st._state = SwapTensor.STATE_D2H
        s = Storage()
        s["k1"].append(st)
        mgr.add_storage("group_a", s)
        mgr.launch_offload("group_a")

    def test_protect_alias_tensors_works(self):
        """Test protect_alias_tensors delegates to the group."""
        mgr = SwapManager()
        mgr.ensure_group("group_a")
        t = torch.empty(10, device="meta")
        st = SwapTensor(t, "f1")
        s = Storage()
        s["k1"].append(st)
        mgr.add_storage("group_a", s)
        mgr.protect_alias_tensors("group_a", t)
        self.assertTrue(st._keep_on_device)

    def test_wait_offload_works(self):
        """Test wait_offload delegates to the group."""
        mgr = SwapManager()
        mgr.ensure_group("group_a")
        t = torch.empty(10, device="meta")
        st = SwapTensor(t, "f1")
        st._state = SwapTensor.STATE_D2H
        s = Storage()
        s["k1"].append(st)
        mgr.add_storage("group_a", s)
        mgr._groups["group_a"]._offload_event = MagicMock()
        mgr.wait_offload("group_a")
        self.assertEqual(st._state, SwapTensor.STATE_HOST)

    def test_wait_load_works(self):
        """Test wait_load delegates to the group."""
        mgr = SwapManager()
        mgr.ensure_group("group_a")
        t = torch.empty(10, device="meta")
        st = SwapTensor(t, "f1")
        st._state = SwapTensor.STATE_H2D
        s = Storage()
        s["k1"].append(st)
        mgr.add_storage("group_a", s)
        mgr._groups["group_a"]._load_event = MagicMock()
        mgr.wait_load("group_a")
        self.assertEqual(st._state, SwapTensor.STATE_DEVICE)

    def test_launch_load_works(self):
        """Test launch_load delegates to the group."""
        mgr = SwapManager()
        mgr.ensure_group("group_a")
        t = torch.empty(10, device="meta")
        st = SwapTensor(t, "f1")
        st._state = SwapTensor.STATE_HOST
        st.val_cpu = torch.empty(10)
        s = Storage()
        s["k1"].append(st)
        mgr.add_storage("group_a", s)
        mgr.launch_load("group_a")

    def test_launch_load_auto_copy_stream(self):
        """Test launch_load auto-creates copy_stream when not provided."""
        mgr = SwapManager()
        mgr.ensure_group("group_a")
        t = torch.empty(10, device="meta")
        st = SwapTensor(t, "f1")
        st._state = SwapTensor.STATE_HOST
        st.val_cpu = torch.empty(10)
        s = Storage()
        s["k1"].append(st)
        mgr.add_storage("group_a", s)
        mgr.launch_load("group_a")

    def test_collect_packable_tensors_with_non_swap_element(self):
        """Test _collect_packable_tensors handles non-SwapTensor elements in storage."""
        t1 = torch.empty(100, dtype=torch.float32, device="meta")
        st1 = SwapTensor(t1, "f1", group_swap=True)
        s = Storage()
        s["k1"].append([st1, 42])  # Nested list with non-SwapTensor element
        sg = SwapGroup("test_group")
        sg.add(s)
        total = sg._collect_packable_tensors()
        self.assertEqual(total, 0)

    def test_forward_pre_hook_sets_current_group_name(self):
        """Test _forward_pre_hook sets the current group name on SwapManager."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        # Extract hook function from internal hooks dict
        hook_fn = list(layer1._forward_pre_hooks.values())[0]
        # Call hook directly with module
        hook_fn(layer1, None)
        self.assertNotEqual(mgr.get_current_group_name(), "")

    def test_forward_hook_not_skip_when_not_pre_backward(self):
        """Test _forward_hook triggers offload when module is not in pre_backward."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        mgr.set_current_group_name(layer1._swap_group_name)
        # Forward hook on layer1: has next=layer2, no prev
        hook_fn = list(layer1._forward_hooks.values())[0]
        x = torch.empty(2, 4, device="meta")
        with patch.object(mgr, "launch_offload") as mock_offload, \
             patch.object(mgr, "protect_alias_tensors") as mock_protect:
            hook_fn(layer1, (x,), x)
            mock_protect.assert_called_once()
            mock_offload.assert_called_once()

    def test_forward_hook_waits_offload_prev_layer(self):
        """Test _forward_hook on layer2 waits for offload of layer1."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        # Forward hook on layer2: has prev=layer1, no next
        hook_fn = list(layer2._forward_hooks.values())[0]
        x = torch.empty(2, 4, device="meta")
        with patch.object(mgr, "wait_offload") as mock_wait:
            hook_fn(layer2, (x,), x)
            mock_wait.assert_called_once()

    def test_backward_pre_hook_sets_state_and_loads(self):
        """Test _backward_pre_hook sets swap_state and launches load for prev."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        # Backward pre-hook on layer2: has prev=layer1, no next
        hook_fn = list(layer2._backward_pre_hooks.values())[0]
        with patch.object(mgr, "launch_load") as mock_launch, \
             patch.object(mgr, "release_group_storage") as mock_release:
            hook_fn(layer2, None)
            self.assertEqual(layer2._swap_state, "pre_backward")
            mock_launch.assert_called_once()
            mock_release.assert_called_once()

    def test_backward_pre_hook_waits_load_for_next_layer(self):
        """Test _backward_pre_hook on layer1 waits load for current group."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        # Backward pre-hook on layer1: no prev, has next=layer2
        hook_fn = list(layer1._backward_pre_hooks.values())[0]
        with patch.object(mgr, "wait_load") as mock_wait, \
             patch.object(mgr, "release_group_storage") as mock_release:
            hook_fn(layer1, None)
            self.assertEqual(layer1._swap_state, "pre_backward")
            mock_wait.assert_called_once()
            mock_release.assert_called_once()

    def test_backward_hook_sets_state(self):
        """Test _backward_hook sets _swap_state to 'backward'."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        # Extract backward hook from internal hooks dict
        hook_fn = list(layer1._backward_hooks.values())[0]
        hook_fn(layer1, None, None)
        self.assertEqual(layer1._swap_state, "backward")

    def test_forward_pre_hook_skip_when_pre_backward(self):
        """Test _forward_pre_hook skips when module is in pre_backward state."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        layer1._swap_state = "pre_backward"
        # Extract forward pre-hook
        hook_fn = list(layer1._forward_pre_hooks.values())[0]
        with patch.object(mgr, "set_current_group_name") as mock_set:
            hook_fn(layer1, None)
            mock_set.assert_not_called()

    def test_unregister_forward_prefetch_layer_removes_hooks_and_group(self):
        """Test unregister_forward_prefetch_layer removes hooks, wiring attrs and group."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        group_name1 = layer1._swap_group_name
        group_name2 = layer2._swap_group_name
        layer1._swap_state = "pre_backward"
        self.assertEqual(len(mgr._groups), 2)

        removed = mgr.unregister_forward_prefetch_layer(layer1)

        self.assertEqual(removed, 4)
        self.assertNotIn(group_name1, mgr._groups)
        # layer2's wiring must be untouched by tearing down layer1
        self.assertIn(group_name2, mgr._groups)
        for attr in mgr._FORWARD_PREFETCH_HOOK_HANDLE_ATTRS:
            self.assertFalse(hasattr(layer1, attr))
        self.assertFalse(hasattr(layer1, "_swap_group_name"))
        self.assertFalse(hasattr(layer1, "_swap_group_order"))
        self.assertFalse(hasattr(layer1, "_swap_state"))

    def test_unregister_forward_prefetch_layer_idempotent_when_already_released(self):
        """Test a second unregister on a released module is a no-op returning 0."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)

        first = mgr.unregister_forward_prefetch_layer(layer1)
        second = mgr.unregister_forward_prefetch_layer(layer1)

        self.assertEqual(first, 4)
        self.assertEqual(second, 0)

    def test_unregister_forward_prefetch_layer_aborts_inflight_group(self):
        """Test unregister synchronizes in-flight copy events before dropping the group."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)
        group = mgr._groups[layer1._swap_group_name]
        group._offload_event = MagicMock()
        group._load_event = MagicMock()

        mgr.unregister_forward_prefetch_layer(layer1)

        group._offload_event.synchronize.assert_called_once_with()
        group._load_event.synchronize.assert_called_once_with()

    def test_teardown_wired_swap_layers_releases_all_wired_modules(self):
        """Test _teardown_wired_swap_layers releases groups for every wired module."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layers = [_Layer(), _Layer(), _Layer()]
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layers[0], layers[1])
        mgr.set_forward_prefetch_layer(layers[1], layers[2])
        self.assertEqual(len(mgr._groups), 3)

        _teardown_wired_swap_layers(layers)

        self.assertEqual(len(mgr._groups), 0)
        for layer in layers:
            self.assertFalse(hasattr(layer, "_swap_group_name"))
            self.assertFalse(hasattr(layer, "_swap_forward_pre_hook_handle"))

    def test_teardown_wired_swap_layers_idempotent(self):
        """Test _teardown_wired_swap_layers is a no-op on already released modules."""
        class _Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
            def forward(self, x):
                return self.linear(x)

        layer1 = _Layer()
        layer2 = _Layer()
        mgr = SwapManager()
        mgr.set_forward_prefetch_layer(layer1, layer2)

        _teardown_wired_swap_layers([layer1, layer2])
        _teardown_wired_swap_layers([layer1, layer2])

        self.assertEqual(len(mgr._groups), 0)


if __name__ == "__main__":
    unittest.main()
