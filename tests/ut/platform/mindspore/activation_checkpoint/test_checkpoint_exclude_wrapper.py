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
"""Tests for the MindSpore checkpoint exclusion wrapper."""
import dataclasses
import contextlib
import gc
import importlib
from typing import Any, Iterator, Tuple
import unittest
import weakref
from unittest.mock import patch

import numpy as np
import pytest
from tests.ut.platform.mindspore._ensure_mindspore_platform import (
    ensure_mindspore_platform_default,
)

ms = pytest.importorskip("mindspore")
from hyper_parallel.platform.mindspore.autograd_compat import enable_mindspore_backward_compat

ParameterTuple = ms.ParameterTuple
Parameter = ms.Parameter
Tensor = ms.Tensor
nn = ms.nn
ops = ms.ops
_Function = importlib.import_module("mindspore.common._grad_function")._Function
_pynative_executor = importlib.import_module("mindspore.graph.api")._pynative_executor

enable_mindspore_backward_compat()
ensure_mindspore_platform_default()

activation_checkpoint = importlib.import_module("hyper_parallel.core.activation_checkpoint")
checkpoint_wrapper = activation_checkpoint.checkpoint_wrapper
checkpoint_exclude_wrapper = activation_checkpoint.checkpoint_exclude_wrapper
is_recomputing = activation_checkpoint.is_recomputing
get_platform = importlib.import_module("hyper_parallel.platform").get_platform
forward_and_gradfn = importlib.import_module(
    "hyper_parallel.platform.mindspore.pipeline_parallel.backward"
).forward_and_gradfn
checkpoint_exclude_wrapper_module = importlib.import_module(
    "hyper_parallel.platform.mindspore.activation_checkpoint.checkpoint_exclude_wrapper"
)
CheckpointExcludeWrapper = checkpoint_exclude_wrapper_module.CheckpointExcludeWrapper


def _pack_with_inputs(saved_tensor, args, kwargs=None):
    """Run the exclude pack hook with storage metadata captured from inputs."""
    kwargs = {} if kwargs is None else kwargs
    inputs = checkpoint_exclude_wrapper_module._capture_recompute_inputs(args, kwargs)
    bindings = []
    state = checkpoint_exclude_wrapper_module._PackState(inputs, bindings)
    token = checkpoint_exclude_wrapper_module._ACTIVE_PACK_STATE.set(state)
    try:
        packed = checkpoint_exclude_wrapper_module._pack_saved_tensor(saved_tensor)
    finally:
        checkpoint_exclude_wrapper_module._ACTIVE_PACK_STATE.reset(token)
    return packed, bindings


class _SaveExactInput(_Function):
    """Autograd function that saves its exact input for backward."""

    calls = 0

    @staticmethod
    def forward(ctx: Any, tensor: Tensor) -> Tensor:
        """Save the input and return its square."""
        _SaveExactInput.calls += 1
        ctx.save_for_backward(tensor)
        return tensor * tensor

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tensor:
        """Use the saved input to compute the square gradient."""
        (tensor,) = ctx.saved_tensors
        return grad_output * 2 * tensor


class _FunctionBlock(nn.Cell):
    """Checkpointed block with a plain function excluded from recomputation."""

    def __init__(self, calls: dict) -> None:
        """Initialize the wrapped middle function and shared call counter."""
        super().__init__()
        self.calls = calls

        def middle(x: Tensor, y: Tensor) -> Tensor:
            """Multiply inputs and count real executions."""
            self.calls["middle"] += 1
            return x * y

        self.middle = checkpoint_exclude_wrapper(middle)

    def construct(self, x: Tensor, y: Tensor) -> Tensor:
        """Keep the excluded function between two recomputed operations."""
        head = x * y
        middle = self.middle(head, y)
        tail = middle * y
        return tail.sum()


class _StateBlock(nn.Cell):
    """Record the unified recompute state around an excluded region."""

    def __init__(self, states: list, calls: dict) -> None:
        """Initialize the recorder and wrapped middle function."""
        super().__init__()
        self.states = states

        def middle(x: Tensor) -> Tensor:
            """Record one real execution of the excluded region."""
            calls["middle"] += 1
            return x * x

        self.middle = checkpoint_exclude_wrapper(middle)

    def construct(self, x: Tensor) -> Tensor:
        """Record the current phase before entering the wrapped region."""
        self.states.append(is_recomputing())
        output = self.middle(x * 2)
        return (output * x).sum()


class _SavedInputBlock(nn.Cell):
    """Checkpointed block whose excluded tail saves its exact input."""

    def __init__(self, calls: dict) -> None:
        """Wrap a custom saved-input function and retain the shared counter."""
        super().__init__()
        self.calls = calls

        def excluded(tensor: Tensor) -> Tensor:
            """Save the exact recomputed input without rerunning on replay."""
            self.calls["excluded"] += 1
            return _SaveExactInput.apply(tensor)

        self.excluded = checkpoint_exclude_wrapper(excluded)

    def construct(self, tensor: Tensor) -> Tensor:
        """End the checkpoint body at the excluded region's scalar output."""
        self.calls["block"] += 1
        return self.excluded(tensor * 3).sum()


class _PrecisionMiddle(nn.Cell):
    """Parameterized nonlinear region used by the precision test."""

    def __init__(self, calls: dict) -> None:
        """Initialize deterministic parameters and the shared call counter."""
        super().__init__()
        self.calls = calls
        self.dense = nn.Dense(
            5,
            5,
            has_bias=True,
            weight_init=Tensor(np.linspace(-0.2, 0.2, 25, dtype=np.float32).reshape(5, 5)),
            bias_init=Tensor(np.linspace(-0.1, 0.1, 5, dtype=np.float32)),
        )

    def construct(self, x: Tensor) -> Tensor:
        """Run a nonlinear transformation and record real executions."""
        self.calls["middle"] += 1
        output = self.dense(x)
        return ops.tanh(output) + output * output * 0.01


class _PrecisionBlock(nn.Cell):
    """Small deterministic network with an optionally excluded middle Cell."""

    def __init__(self, calls: dict, skip_middle: bool) -> None:
        """Initialize deterministic layers and optionally wrap the middle Cell."""
        super().__init__()
        self.head = nn.Dense(
            4,
            5,
            has_bias=True,
            weight_init=Tensor(np.linspace(-0.3, 0.3, 20, dtype=np.float32).reshape(5, 4)),
            bias_init=Tensor(np.linspace(-0.05, 0.05, 5, dtype=np.float32)),
        )
        middle = _PrecisionMiddle(calls)
        self.middle = checkpoint_exclude_wrapper(middle) if skip_middle else middle
        self.tail = nn.Dense(
            5,
            3,
            has_bias=True,
            weight_init=Tensor(np.linspace(-0.25, 0.25, 15, dtype=np.float32).reshape(3, 5)),
            bias_init=Tensor(np.linspace(-0.02, 0.02, 3, dtype=np.float32)),
        )

    def construct(self, x: Tensor) -> Tensor:
        """Return a scalar loss for input and parameter gradient comparison."""
        output = self.head(x)
        output = self.middle(output)
        output = self.tail(output)
        return (output * output).mean()


def _run_precision_sequence(net):
    """Run two different inputs through one network and collect all gradients."""
    weights = ParameterTuple(net.trainable_params())
    value_and_grad = ms.value_and_grad(net, grad_position=0, weights=weights)
    base_input = np.linspace(-1.5, 1.25, 24, dtype=np.float32).reshape(6, 4)
    results = []
    for scale in (1.0, 1.7):
        value, (input_grad, param_grads) = value_and_grad(Tensor(base_input * scale))
        results.append((value, input_grad, tuple(param_grads)))
    return results


def _run_split_backward(net, x: Tensor, prefire_recompute: bool):
    """Run the PP recompute-session sequence and return value, dx, and dw."""
    platform = get_platform()
    weights = tuple(net.trainable_params())
    with platform.recompute_handle_collector_ctx() as handles:
        value, grad_fn = forward_and_gradfn(net, x, weights=weights, grad_position=0)

    session_id = ("checkpoint_exclude_dxdw", id(net))
    if prefire_recompute:
        if not handles:
            raise AssertionError("PP dx/dw validation requires at least one recompute handle")
        with platform.recompute_session_ctx(session_id=session_id, retain_on_unpack=True):
            for handle in handles:
                platform.recompute_handle(handle, session_id)

    session_context = (
        platform.recompute_session_ctx(session_id=session_id, retain_on_unpack=True)
        if handles else contextlib.nullcontext()
    )
    with session_context:
        input_grad = grad_fn.compute_input_grad()

    session_context = (
        platform.recompute_session_ctx(session_id=session_id, retain_on_unpack=False)
        if handles else contextlib.nullcontext()
    )
    with session_context:
        weight_grads = grad_fn.compute_weight_grad()
    if handles:
        platform.clear_recompute_session(session_id)
    return value, input_grad, weight_grads


class TestCheckpointExcludeWrapper(unittest.TestCase):
    """Validate MindSpore function and Cell checkpoint exclusion wrappers."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run saved tensor hooks in supported PyNative mode."""
        ms.set_context(mode=ms.PYNATIVE_MODE)

    def setUp(self) -> None:
        """Clear PyNative autodiff state left by earlier same-process tests."""
        ensure_mindspore_platform_default()
        _pynative_executor.clear_res()

    def tearDown(self) -> None:
        """Keep this test's PyNative autodiff state away from later tests."""
        _pynative_executor.clear_res()

    def test_exclusion_swap_requires_compatible_cache_options(self) -> None:
        """Reject swapping early-backward caches and unused pinned pools."""
        with self.assertRaisesRegex(ValueError, "preserve_inputs"):
            CheckpointExcludeWrapper(ops.relu, preserve_inputs=True, swap=True)
        with self.assertRaisesRegex(ValueError, "swap=True"):
            CheckpointExcludeWrapper(ops.relu, pinned_pool=object())

    def test_exclusion_swap_registers_only_distinct_private_storage(self) -> None:
        """Ignore input aliases and repeated outputs while forwarding the pinned pool."""
        source = Tensor(np.ones(8, dtype=np.float32))
        result = source + 1
        pool = object()
        with patch.object(checkpoint_exclude_wrapper_module, "swap_tensor_wrapper") as register:
            checkpoint_exclude_wrapper_module._register_excluded_tensors(
                [source, result], (result, source), (source,), {}, pool
            )
        register.assert_called_once()
        tensors = register.call_args.args[0]
        self.assertEqual(len(tensors), 1)
        self.assertIs(register.call_args.kwargs["pinned_pool"], pool)
        np.testing.assert_array_equal(tensors[0].asnumpy(), result.asnumpy())

    def test_saved_tensor_hooks_detach_only_when_packing(self):
        """The pack hook detaches while the unpack hook restores its result unchanged."""
        tensor = Tensor(np.arange(4, dtype=np.float32))

        packed = checkpoint_exclude_wrapper_module._pack_saved_tensor(tensor)

        self.assertIsNot(packed, tensor)
        np.testing.assert_array_equal(packed.asnumpy(), tensor.asnumpy())
        self.assertIs(checkpoint_exclude_wrapper_module._unpack_saved_tensor(packed), packed)

    def test_saved_tensor_hook_uses_storage_matched_handle(self):
        """An exact saved input should be deferred by storage/layout matching."""
        tensor = Tensor(np.arange(4, dtype=np.float32))
        recomputed = Tensor(np.arange(4, dtype=np.float32) * 2)

        packed, bindings = _pack_with_inputs(tensor, (tensor,))

        self.assertIsInstance(packed, checkpoint_exclude_wrapper_module._RecomputedInputHandle)
        self.assertEqual(len(bindings), 1)
        self.assertTrue(packed.recipe.exact_input)
        with self.assertRaisesRegex(RuntimeError, "before recomputation"):
            checkpoint_exclude_wrapper_module._unpack_saved_tensor(packed)
        entry = checkpoint_exclude_wrapper_module._ExcludeCacheEntry(None, bindings)
        checkpoint_exclude_wrapper_module._materialize_recompute_inputs(entry, (recomputed,), {})
        unpacked = checkpoint_exclude_wrapper_module._unpack_saved_tensor(packed)
        np.testing.assert_array_equal(unpacked.asnumpy(), recomputed.asnumpy())

    def test_saved_input_view_is_rebuilt_from_replay_storage(self):
        """A saved slice should be reconstructed with its shape, stride, and offset."""
        base = Tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
        saved_view = base[:, 1:, :]

        packed, bindings = _pack_with_inputs(saved_view, (base,))

        self.assertIsInstance(packed, checkpoint_exclude_wrapper_module._RecomputedInputHandle)
        self.assertFalse(packed.recipe.exact_input)
        self.assertEqual(packed.recipe.relative_offset, 4)

        replay = Tensor((np.arange(24, dtype=np.float32) + 100).reshape(2, 3, 4))
        expected = replay[:, 1:, :]
        entry = checkpoint_exclude_wrapper_module._ExcludeCacheEntry(None, bindings)
        checkpoint_exclude_wrapper_module._materialize_recompute_inputs(entry, (replay,), {})
        restored = checkpoint_exclude_wrapper_module._unpack_saved_tensor(packed)

        np.testing.assert_array_equal(restored.asnumpy(), expected.asnumpy())
        self.assertEqual(tuple(restored.shape), tuple(expected.shape))
        self.assertEqual(tuple(restored.stride()), tuple(expected.stride()))
        self.assertEqual(restored.storage_offset(), expected.storage_offset())
        self.assertEqual(
            restored.untyped_storage().data_ptr(),
            replay.untyped_storage().data_ptr(),
        )

    def test_storage_match_prefers_exact_input_among_shared_storage_views(self):
        """Exact layout should disambiguate query/rope-like views sharing storage."""
        packed_q_rope = Tensor(np.arange(48, dtype=np.float32).reshape(2, 3, 8))
        query = packed_q_rope[:, :, :6]
        query_rope = packed_q_rope[:, :, 6:]

        packed, bindings = _pack_with_inputs(query_rope, (query, query_rope))

        self.assertIsInstance(packed, checkpoint_exclude_wrapper_module._RecomputedInputHandle)
        self.assertEqual(len(bindings), 1)
        self.assertEqual(bindings[0].path, (("arg", 1),))
        self.assertTrue(packed.recipe.exact_input)

    def test_non_overlapping_and_dense_layout_detection(self):
        """Dense non-contiguous layouts pass; holed, expanded, and negative ones fail."""
        metadata = checkpoint_exclude_wrapper_module._tensor_metadata
        is_dense = checkpoint_exclude_wrapper_module._is_non_overlapping_and_dense

        contiguous = Tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
        self.assertTrue(is_dense(metadata(contiguous)))
        self.assertTrue(is_dense(metadata(contiguous.transpose(1, 0, 2))))
        self.assertTrue(is_dense(metadata(contiguous.transpose(2, 0, 1))))
        self.assertFalse(is_dense(metadata(contiguous[:, ::2, :])))
        self.assertFalse(
            is_dense(metadata(ops.broadcast_to(Tensor(np.arange(4, dtype=np.float32)), (3, 4))))
        )
        negative_stride = dataclasses.replace(metadata(contiguous), stride=(-12, 4, 1))
        self.assertFalse(is_dense(negative_stride))

    def test_saved_view_of_transposed_dense_base_is_rebuilt(self):
        """A view of a transposed (non-contiguous but dense) base should be rebuilt."""
        source = Tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
        base = source.transpose(1, 0, 2)
        self.assertFalse(base.is_contiguous())
        saved_view = base[1:, :, :]

        packed, bindings = _pack_with_inputs(saved_view, (base,))

        self.assertIsInstance(packed, checkpoint_exclude_wrapper_module._RecomputedInputHandle)
        self.assertEqual(len(bindings), 1)
        self.assertFalse(packed.recipe.exact_input)

        replay = Tensor((np.arange(24, dtype=np.float32) + 100).reshape(2, 3, 4)).transpose(1, 0, 2)
        expected = replay[1:, :, :]
        entry = checkpoint_exclude_wrapper_module._ExcludeCacheEntry(None, bindings)
        checkpoint_exclude_wrapper_module._materialize_recompute_inputs(entry, (replay,), {})
        restored = checkpoint_exclude_wrapper_module._unpack_saved_tensor(packed)

        np.testing.assert_array_equal(restored.asnumpy(), expected.asnumpy())
        self.assertEqual(tuple(restored.stride()), tuple(expected.stride()))
        self.assertEqual(
            restored.untyped_storage().data_ptr(),
            replay.untyped_storage().data_ptr(),
        )

    def test_saved_view_of_holed_base_falls_back_to_real_save(self):
        """A view whose base has storage holes cannot be replayed and is saved for real."""
        source = Tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
        holed_base = source[:, ::2, :]
        saved_view = holed_base[:, 0:1, :]

        packed, bindings = _pack_with_inputs(saved_view, (holed_base,))

        self.assertNotIsInstance(packed, checkpoint_exclude_wrapper_module._RecomputedInputHandle)
        self.assertEqual(bindings, [])
        np.testing.assert_array_equal(packed.asnumpy(), saved_view.asnumpy())

    def test_new_storage_saved_tensor_falls_back_to_real_save(self):
        """A computed copy cannot be rebuilt from layout metadata alone."""
        tensor = Tensor(np.arange(4, dtype=np.float32))
        copied = tensor + 1

        packed, bindings = _pack_with_inputs(copied, (tensor,))

        self.assertNotIsInstance(packed, checkpoint_exclude_wrapper_module._RecomputedInputHandle)
        self.assertEqual(bindings, [])
        np.testing.assert_array_equal(packed.asnumpy(), copied.asnumpy())

    def test_recompute_boundary_saves_zero_element_trigger(self):
        """The replay boundary should not retain storage from its tensor output."""
        packed_shapes = []
        unpacked_shapes = []

        def pack_hook(tensor: Tensor) -> Tensor:
            """Record the tensor packed by the boundary."""
            packed_shapes.append(tuple(tensor.shape))
            return tensor

        def unpack_hook(tensor: Tensor) -> Tensor:
            """Record the tensor unpacked by the boundary."""
            unpacked_shapes.append(tuple(tensor.shape))
            return tensor

        def apply_boundary(tensor: Tensor) -> Tensor:
            """Apply the boundary in a differentiable function."""
            return checkpoint_exclude_wrapper_module._RecomputeBoundary.apply(tensor).sum()

        tensor = Tensor(np.arange(4, dtype=np.float32))
        with ms.saved_tensors_hooks(pack_hook, unpack_hook):
            _, grad = ms.value_and_grad(apply_boundary)(tensor)

        self.assertEqual(packed_shapes, [(0,)])
        self.assertEqual(unpacked_shapes, [(0,)])
        np.testing.assert_array_equal(grad.asnumpy(), np.ones(4, dtype=np.float32))

    def test_recompute_boundary_lazily_reuses_trigger(self):
        """The boundary trigger should be created lazily and reused globally."""
        get_trigger = checkpoint_exclude_wrapper_module._get_recompute_trigger
        get_trigger.cache_clear()

        self.assertEqual(get_trigger.cache_info().currsize, 0)
        trigger = get_trigger()
        self.assertIs(trigger, get_trigger())
        self.assertEqual(trigger.dtype, ms.float32)
        self.assertEqual(tuple(trigger.shape), (0,))
        self.assertEqual(get_trigger.cache_info().currsize, 1)

    def test_parameter_input_is_not_captured(self):
        """Parameter inputs should keep the existing saved-tensor behavior."""
        parameter = Parameter(Tensor(np.arange(4, dtype=np.float32)), name="exclude_parameter")

        inputs = checkpoint_exclude_wrapper_module._capture_recompute_inputs((parameter,), {})

        self.assertEqual(inputs, ())

    def test_input_capture_does_not_change_active_pack_state_on_failure(self):
        """A traversal failure should not leak active pack state."""
        class _BrokenDict(dict):
            """Raise while exposing nested items."""

            def items(self) -> Any:
                """Fail before returning nested items."""
                raise RuntimeError("nested traversal failed")

        tensor = Tensor(np.arange(4, dtype=np.float32))

        with self.assertRaisesRegex(RuntimeError, "nested traversal failed"):
            checkpoint_exclude_wrapper_module._capture_recompute_inputs((tensor, _BrokenDict()), {})

        self.assertIsNone(checkpoint_exclude_wrapper_module._ACTIVE_PACK_STATE.get())

    def test_nested_input_paths_materialize_matching_replay_tensors(self):
        """Nested args and kwargs should bind handles without retaining forward inputs."""
        first = Tensor(np.array([1.0, 2.0], dtype=np.float32))
        second = Tensor(np.array([3.0, 4.0], dtype=np.float32))
        args = ({"items": [first]}, first)
        kwargs = {"second": second}

        packed_first, first_bindings = _pack_with_inputs(first, args, kwargs)
        packed_second, second_bindings = _pack_with_inputs(second, args, kwargs)
        bindings = first_bindings + second_bindings

        replay_first = Tensor(np.array([5.0, 6.0], dtype=np.float32))
        replay_second = Tensor(np.array([7.0, 8.0], dtype=np.float32))
        entry = checkpoint_exclude_wrapper_module._ExcludeCacheEntry(output=None, input_bindings=bindings)
        checkpoint_exclude_wrapper_module._materialize_recompute_inputs(
            entry,
            ({"items": [replay_first]}, replay_first),
            {"second": replay_second},
        )

        self.assertEqual(len(bindings), 2)
        self.assertEqual(bindings[0].path, (("arg", 0), ("key", "items"), ("index", 0)))
        self.assertEqual(bindings[1].path, (("kwarg", "second"),))
        np.testing.assert_array_equal(
            checkpoint_exclude_wrapper_module._unpack_saved_tensor(packed_first).asnumpy(),
            replay_first.asnumpy(),
        )
        np.testing.assert_array_equal(
            checkpoint_exclude_wrapper_module._unpack_saved_tensor(packed_second).asnumpy(),
            replay_second.asnumpy(),
        )

    def test_input_traversal_does_not_require_cycle_collection(self):
        """Input traversal should release tensor leaves without waiting for cyclic GC."""
        def traverse_tensor() -> weakref.ReferenceType:
            """Collect a tensor input and return a non-owning reference to it."""
            tensor = Tensor(np.arange(4, dtype=np.float32))
            inputs = checkpoint_exclude_wrapper_module._capture_recompute_inputs(([tensor],), {})
            self.assertEqual(len(inputs), 1)
            return weakref.ref(tensor)

        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            tensor_ref = traverse_tensor()
            self.assertIsNone(tensor_ref())
        finally:
            if gc_was_enabled:
                gc.enable()
            gc.collect()

    def test_recomputed_input_materializes_before_excluded_backward(self):
        """A terminal excluded region should recover its saved input from replay."""
        calls = {"block": 0, "excluded": 0}
        _SaveExactInput.calls = 0
        net = checkpoint_wrapper(_SavedInputBlock(calls))
        tensor = Tensor(np.array([1.0, 2.0], dtype=np.float32))

        value, grad = ms.value_and_grad(net, grad_position=0)(tensor)

        np.testing.assert_allclose(value.asnumpy(), np.array(45.0, np.float32), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(
            grad.asnumpy(),
            np.array([18.0, 36.0], np.float32),
            atol=1e-6,
            rtol=1e-6,
        )
        self.assertEqual(calls, {"block": 2, "excluded": 1})
        self.assertEqual(_SaveExactInput.calls, 1)

    def test_preserved_inputs_allow_backward_before_trunk_replay(self):
        """An excluded side loss must not replay the trunk during early backward."""
        calls = {"block": 0, "excluded": 0}
        losses = []
        weight = Parameter(Tensor(np.ones(2, np.float32)), name="side_weight")

        def side_loss(tensor: Tensor) -> Tensor:
            """Save the detached trunk activation for a trainable side projection."""
            calls["excluded"] += 1
            return (tensor * weight).sum()

        excluded = checkpoint_exclude_wrapper(side_loss, preserve_inputs=True)

        def block(tensor: Tensor) -> Tensor:
            """Publish the side loss while retaining a separate trunk graph."""
            calls["block"] += 1
            output = tensor * tensor
            losses.append(excluded(output.detach()))
            return output.sum()

        tensor = Tensor(np.array([1.0, 2.0], np.float32))
        tensor.requires_grad_()
        weight.requires_grad_()
        previous_grad_flag = _pynative_executor.grad_flag()
        _pynative_executor.set_grad_flag(True)
        try:
            output = checkpoint_wrapper(block)(tensor)
            losses[0].backward()
            self.assertEqual(calls, {"block": 1, "excluded": 1})
            np.testing.assert_allclose(weight.grad.asnumpy(), [1.0, 4.0])
            output.backward()
            self.assertEqual(calls, {"block": 2, "excluded": 1})
            np.testing.assert_allclose(tensor.grad.asnumpy(), [2.0, 4.0])
        finally:
            _pynative_executor.set_grad_flag(previous_grad_flag)

    def test_function_wrapper_skips_middle_recompute(self):
        """A wrapped function should run in forward and reuse its output in recompute."""
        calls = {"middle": 0}
        block = _FunctionBlock(calls)
        net = checkpoint_wrapper(block)
        x = Tensor(np.arange(1, 5, dtype=np.float32))
        y = Tensor(np.full((4,), 2, dtype=np.float32))

        value, grads = ms.value_and_grad(net, grad_position=(0, 1))(x, y)

        self.assertIsInstance(block.middle, CheckpointExcludeWrapper)
        self.assertEqual(calls["middle"], 1)
        np.testing.assert_allclose(value.asnumpy(), np.array(80.0, np.float32), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(grads[0].asnumpy(), np.full((4,), 8, np.float32), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(
            grads[1].asnumpy(),
            np.array([12, 24, 36, 48], np.float32),
            atol=1e-6,
            rtol=1e-6,
        )

    def test_unified_state_reports_forward_and_recompute(self):
        """The shared state API should distinguish checkpoint execution phases."""
        states = []
        calls = {"middle": 0}
        net = checkpoint_wrapper(_StateBlock(states, calls))
        x = Tensor(np.arange(1, 5, dtype=np.float32))

        _ = ms.value_and_grad(net, grad_position=0)(x)

        self.assertEqual(states, [False, True])
        self.assertEqual(calls["middle"], 1)
        self.assertFalse(is_recomputing())

    def test_wrapper_is_transparent_outside_checkpoint(self):
        """Outside checkpoint execution the wrapper should call through normally."""
        calls = {"middle": 0}

        def multiply(x: Tensor, y: Tensor) -> Tensor:
            """Multiply inputs and record direct executions."""
            calls["middle"] += 1
            return x * y

        wrapped = checkpoint_exclude_wrapper(multiply)
        x = Tensor(np.arange(1, 5, dtype=np.float32))
        y = Tensor(np.full((4,), 2, dtype=np.float32))

        output = wrapped(x, y)

        self.assertEqual(calls["middle"], 1)
        np.testing.assert_allclose(output.asnumpy(), (x * y).asnumpy(), atol=1e-6, rtol=1e-6)

    def test_same_checkpoint_wrapper_keeps_invocation_caches_isolated(self):
        """Separate checkpoint invocations should reuse their matching outputs."""
        calls = {"middle": 0}
        net = checkpoint_wrapper(_FunctionBlock(calls))

        def forward(x: Tensor, y: Tensor) -> Tensor:
            """Invoke one checkpoint wrapper twice with different inputs."""
            return net(x, y) + net(x * 1.7, y)

        x = Tensor(np.arange(1, 5, dtype=np.float32))
        y = Tensor(np.full((4,), 2, dtype=np.float32))

        value, grads = ms.value_and_grad(forward, grad_position=(0, 1))(x, y)

        self.assertEqual(calls["middle"], 2)
        np.testing.assert_allclose(value.asnumpy(), np.array(216.0, np.float32), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(grads[0].asnumpy(), np.full((4,), 21.6, np.float32), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(
            grads[1].asnumpy(),
            np.array([32.4, 64.8, 97.2, 129.6], np.float32),
            atol=1e-5,
            rtol=1e-6,
        )

    def test_checkpoint_exclusion_composes_with_user_context(self):
        """A user context should compose with checkpoint exclusion state."""
        calls = {"middle": 0}
        events = []

        @contextlib.contextmanager
        def record(name: str) -> Iterator[None]:
            """Record entry and exit around one checkpoint phase."""
            events.append(f"enter:{name}")
            try:
                yield
            finally:
                events.append(f"exit:{name}")

        def context_fn() -> Tuple[object, object]:
            """Create user contexts for the original forward and replay."""
            return record("forward"), record("recompute")

        net = checkpoint_wrapper(_FunctionBlock(calls), context_fn=context_fn)
        x = Tensor(np.arange(1, 5, dtype=np.float32))
        y = Tensor(np.full((4,), 2, dtype=np.float32))

        value, grads = ms.value_and_grad(net, grad_position=(0, 1))(x, y)

        self.assertEqual(calls["middle"], 1)
        self.assertEqual(events, ["enter:forward", "exit:forward", "enter:recompute", "exit:recompute"])
        np.testing.assert_allclose(value.asnumpy(), np.array(80.0, np.float32), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(grads[0].asnumpy(), np.full((4,), 8, np.float32), atol=1e-6, rtol=1e-6)

    def test_platform_checkpoint_preserves_default_reentrant_behavior(self):
        """The platform checkpoint API should retain MindSpore's reentrant default."""
        calls = {"middle": 0}
        block = _FunctionBlock(calls)
        x = Tensor(np.arange(1, 5, dtype=np.float32))
        y = Tensor(np.full((4,), 2, dtype=np.float32))

        def forward(input_x: Tensor, input_y: Tensor) -> Tensor:
            """Use the low-level platform checkpoint without checkpoint kwargs."""
            return get_platform().checkpoint(block, input_x, input_y)

        value, grads = ms.value_and_grad(forward, grad_position=(0, 1))(x, y)

        self.assertEqual(calls["middle"], 2)
        np.testing.assert_allclose(value.asnumpy(), np.array(80.0, np.float32), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(grads[0].asnumpy(), np.full((4,), 8, np.float32), atol=1e-6, rtol=1e-6)

    def test_rejects_non_callable_input(self):
        """The public wrapper should reject values that cannot be executed."""
        with self.assertRaisesRegex(ValueError, "Cell or callable"):
            checkpoint_exclude_wrapper(1)

    def test_cell_wrapper_preserves_repeated_step_precision(self):
        """Repeated calls should match non-checkpoint values and all gradients."""
        reference_calls = {"middle": 0}
        skip_calls = {"middle": 0}
        reference_net = _PrecisionBlock(reference_calls, skip_middle=False)
        skip_block = _PrecisionBlock(skip_calls, skip_middle=True)
        skip_net = checkpoint_wrapper(skip_block)

        reference_results = _run_precision_sequence(reference_net)
        skip_results = _run_precision_sequence(skip_net)

        self.assertEqual(reference_calls["middle"], 2)
        self.assertEqual(skip_calls["middle"], 2)
        for step, (reference, actual) in enumerate(zip(reference_results, skip_results)):
            reference_value, reference_input_grad, reference_param_grads = reference
            actual_value, actual_input_grad, actual_param_grads = actual
            np.testing.assert_allclose(
                actual_value.asnumpy(), reference_value.asnumpy(), atol=1e-6, rtol=1e-6,
                err_msg=f"value mismatch at step {step}",
            )
            np.testing.assert_allclose(
                actual_input_grad.asnumpy(), reference_input_grad.asnumpy(), atol=1e-6, rtol=1e-6,
                err_msg=f"input gradient mismatch at step {step}",
            )
            self.assertEqual(len(actual_param_grads), len(reference_param_grads))
            for param_index, (reference_grad, actual_grad) in enumerate(zip(reference_param_grads, actual_param_grads)):
                np.testing.assert_allclose(
                    actual_grad.asnumpy(), reference_grad.asnumpy(), atol=1e-6, rtol=1e-6,
                    err_msg=f"parameter gradient {param_index} mismatch at step {step}",
                )

    def test_prefired_recompute_supports_dxdw_split(self):
        """PP pre-recompute, dx, and dw should share one excluded-region result."""
        reference_calls = {"middle": 0}
        skip_calls = {"middle": 0}
        reference_net = _PrecisionBlock(reference_calls, skip_middle=False)
        skip_net = checkpoint_wrapper(_PrecisionBlock(skip_calls, skip_middle=True))
        input_data = np.linspace(-1.5, 1.25, 24, dtype=np.float32).reshape(6, 4)

        reference = _run_split_backward(reference_net, Tensor(input_data), prefire_recompute=False)
        actual = _run_split_backward(skip_net, Tensor(input_data), prefire_recompute=True)

        self.assertEqual(reference_calls["middle"], 1)
        self.assertEqual(skip_calls["middle"], 1)
        for name, reference_value, actual_value in zip(("value", "dx"), reference[:2], actual[:2]):
            np.testing.assert_allclose(
                actual_value.asnumpy(), reference_value.asnumpy(), atol=1e-6, rtol=1e-6,
                err_msg=f"{name} mismatch for PP dx/dw split",
            )
        self.assertEqual(len(actual[2]), len(reference[2]))
        for index, (reference_grad, actual_grad) in enumerate(zip(reference[2], actual[2])):
            np.testing.assert_allclose(
                actual_grad.asnumpy(), reference_grad.asnumpy(), atol=1e-6, rtol=1e-6,
                err_msg=f"dw {index} mismatch for PP dx/dw split",
            )


if __name__ == "__main__":
    unittest.main()
