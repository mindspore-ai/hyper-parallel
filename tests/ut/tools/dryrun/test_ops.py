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
"""Tests for dry-run FakeTensor operator registry and built-in kernels."""
# pylint: disable=protected-access

import importlib.util
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyper_parallel.components.ops.impl.dsa._lightning_indexer import lightning_indexer
from hyper_parallel.components.functional.mhc_post import mhc_post
from hyper_parallel.components.functional.mhc_pre import mhc_pre
from hyper_parallel.components.ops.impl.dsa._sparse_flash_mla import sparse_flash_mla
from hyper_parallel.components.ops import ops
from hyper_parallel.components.ops.impl.mhc_post import _load_cann
from hyper_parallel.tools.dryrun.ops import (
    DryRunOpRegistry,
    get_dryrun_op_registry,
    register_builtin_fake_ops,
    register_fake_op,
    register_lazy_op_loader,
    unsupported_operator_hint,
)
from hyper_parallel.tools.dryrun.ops import fake_kernels as dryrun_kernels

_OP_NAME = "hp_dryrun_test::identity"
torch.library.define(_OP_NAME, "(Tensor input) -> Tensor")


def test_decorator_registers_shape_only_kernel():
    """A user decorator registers a shape-only FakeTensor implementation."""
    registry = DryRunOpRegistry()

    @registry.register_fake(_OP_NAME)
    def identity_fake(input_tensor: torch.Tensor) -> torch.Tensor:
        """Preserve tensor metadata without running a device kernel."""
        return torch.empty_like(input_tensor)

    with FakeTensorMode():
        fake = torch.empty(2, 3)
        output = torch.ops.hp_dryrun_test.identity.default(fake)
    assert output.shape == fake.shape
    assert registry.registered_ops == (_OP_NAME,)


def test_unsupported_operator_hint_is_actionable():
    """Unsupported-op diagnostics explain immediate registration."""
    hint = unsupported_operator_hint(
        RuntimeError("UnsupportedOperatorException: custom::missing"),
    )
    assert hint is not None
    assert "register_fake_op" in hint
    assert "Import the defining module" in hint
    assert unsupported_operator_hint(RuntimeError("plain error")) is None


def test_public_decorator_targets_global_registry():
    """The package-level shortcut delegates to the process registry."""
    assert callable(register_fake_op)
    assert get_dryrun_op_registry() is not None


def test_registry_validations_and_allow_missing():
    """DryRunOpRegistry validates op names, callables, idempotency, and allow_missing."""
    registry = DryRunOpRegistry()
    with pytest.raises(ValueError, match="namespace::operator"):
        registry.register_fake("missing_namespace", lambda x: x)
    with pytest.raises(TypeError, match="must be callable"):
        registry.register_fake("ns::bad_fn", "not_callable")

    def _identity(x):
        return x

    assert registry.register_fake("ns::nonexistent_op_xyz", _identity, allow_missing=True) is _identity
    assert "ns::nonexistent_op_xyz" not in registry.registered_ops

    with pytest.raises(RuntimeError, match="Unable to register"):
        registry.register_fake("ns::nonexistent_op_xyz", _identity, allow_missing=False)

    registry._registered.add(_OP_NAME)
    assert registry.register_fake(_OP_NAME, _identity) is _identity


def test_register_lazy_op_loader_wraps_once_and_invokes_callback():
    """register_lazy_op_loader wraps a loader idempotently and invokes on_loaded."""
    calls = []
    holder = SimpleNamespace(load=lambda x: x + 1)
    register_lazy_op_loader(holder, "load", lambda: calls.append("loaded"))
    register_lazy_op_loader(holder, "load", lambda: calls.append("duplicate"))
    assert holder.load(41) == 42
    assert calls == ["loaded"]


def test_builtin_fake_kernels_invoked_directly():
    """Invoke every built-in shape-only kernel directly from ops/kernels.py."""
    register_builtin_fake_ops()
    # Second call is naturally idempotent.
    register_builtin_fake_ops()

    q = torch.empty(2, 4, 2, 8)
    k = torch.empty(2, 4, 2, 8)
    v = torch.empty(2, 4, 2, 8)
    rope = torch.empty(2, 4, 2, 4)

    pinned = dryrun_kernels.pin_memory_fake(q)
    assert pinned.shape == q.shape

    grads = dryrun_kernels.sparse_attention_grad_fake(
        q, k, v, None, q, q, None, None, 1.0, 16, query_rope=rope, key_rope=rope
    )
    assert grads[0].shape == q.shape and grads[3].shape == rope.shape
    grads_no_rope = dryrun_kernels.sparse_attention_grad_fake(
        q, k, v, None, q, q, None, None, 1.0, 16
    )
    assert grads_no_rope[3].shape == q.shape

    qi = torch.empty(2, 4, 8)
    ki = torch.empty(2, 4, 8)
    w = torch.empty(2, 4)
    kl_grads = dryrun_kernels.indexer_kl_loss_grad_fake(
        q, k, qi, ki, w, None, None, None, 1.0
    )
    assert kl_grads[0].shape == qi.shape and kl_grads[3].shape == ()

    x = torch.empty(2, 4, 16)
    phi = torch.empty(24, 16)
    alpha = torch.empty(3)
    mhc_g = dryrun_kernels.mhc_pre_grad_fake(
        x, phi, alpha, None, None, None, None, None, None, None
    )
    assert mhc_g[0].shape == x.shape and mhc_g[3].shape == (24,)

    for layout, shape in (("TND", (8, 2, 8)), ("BNSD", (2, 2, 4, 8)), ("BSND", (2, 4, 2, 8))):
        qt = torch.empty(*shape)
        out, lse1, lse2 = dryrun_kernels.flash_attention_score_enhance_fake(qt, qt, qt, 2, layout)
        assert out.shape == qt.shape and lse1.shape == (2, 8, 8) and lse2.shape == (2, 8, 8)

    dq, dk, dv, dpse, dsink = dryrun_kernels.flash_attention_score_grad_enhance_fake(
        q, k, v, q, 2, "BSND", sink_tensor=torch.empty(2)
    )
    assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape
    assert dpse is None and dsink.shape == (2,)

    meta = dryrun_kernels.cann_sparse_mla_metadata_fake(2, 2, 64)
    assert meta.shape == (1,)
    mla_out, mla_lse = dryrun_kernels.cann_sparse_mla_forward_fake(
        q, ori_kv=k, layout_q="BSND", return_softmax_lse=True,
    )
    assert mla_out.shape == q.shape and mla_lse.shape == (2, k.shape[2], 4, 2 // k.shape[2])
    mla_tnd, lse_tnd = dryrun_kernels.cann_sparse_mla_forward_fake(
        torch.empty(8, 2, 16), ori_kv=torch.empty(8, 1, 16), layout_q="TND", return_softmax_lse=True,
    )
    assert mla_tnd.shape == (8, 2, 16) and lse_tnd.shape == (1, 8, 2)
    assert dryrun_kernels.cann_sparse_mla_forward_fake(q, ori_kv=k)[1].shape == ()
    bwd = dryrun_kernels.cann_sparse_mla_backward_fake(q, q, mla_out, mla_lse, ori_kv=k)
    assert bwd[0].shape == q.shape and bwd[1].shape == k.shape

    idx_meta = dryrun_kernels.cann_lightning_indexer_metadata_fake(2, 2, 64, 4)
    assert idx_meta.shape == (1,)
    idx, aux = dryrun_kernels.cann_lightning_indexer_fake(q, k, w, topk=4, layout_q="BSND")
    assert idx.shape == (2, 4, 1, 4) and aux.shape == (2, 4, 1, 4)
    idx_tnd, aux_tnd = dryrun_kernels.cann_lightning_indexer_fake(torch.empty(8, 2, 16), k, w, topk=4, layout_q="TND")
    assert idx_tnd.shape == (8, 1, 4) and aux_tnd.shape == (8, 1, 4)


def test_builtin_mhc_and_sink_attention_backward_under_fake_mode():
    """Built-in dry-run kernels match backward gradient shapes under FakeTensorMode."""
    register_builtin_fake_ops()
    custom_ns = getattr(torch.ops, "custom", None)
    if custom_ns is not None and hasattr(custom_ns, "npu_manifold_constrained_hyper_connection_pre_grad"):
        with FakeTensorMode():
            x = torch.empty(2, 4, 4, 16, dtype=torch.bfloat16)
            phi = torch.empty(24, 64, dtype=torch.float32)
            alpha = torch.empty(3, dtype=torch.float32)
            dy = torch.empty(2, 4, 16, dtype=torch.bfloat16)
            dpost = torch.empty(2, 4, 4, dtype=torch.float32)
            dres = torch.empty(2, 4, 24, dtype=torch.float32)
            inv_rms = torch.empty(2, 4, 1, dtype=torch.float32)
            mm_res = torch.empty(2, 4, 24, dtype=torch.float32)
            h_pre = torch.empty(2, 4, 4, dtype=torch.float32)
            h_post = torch.empty(2, 4, 4, dtype=torch.float32)
            grads = custom_ns.npu_manifold_constrained_hyper_connection_pre_grad(
                x, phi, alpha, dy, dpost, dres, inv_rms, mm_res, h_pre, h_post
            )
            assert grads[3].shape == (24,)

    if custom_ns is not None and hasattr(custom_ns, "npu_flash_attention_score_grad_enhance"):
        with FakeTensorMode():
            q = torch.empty(8, 2, 16, dtype=torch.bfloat16)
            k = torch.empty(8, 2, 16, dtype=torch.bfloat16)
            v = torch.empty(8, 2, 16, dtype=torch.bfloat16)
            dy = torch.empty(8, 2, 16, dtype=torch.bfloat16)
            lse = torch.empty(2, 8, 8, dtype=torch.float32)
            grads = custom_ns.npu_flash_attention_score_grad_enhance(
                q, k, v, dy, 2, "TND",
                softmax_max=lse, softmax_sum=lse, attention_in=dy,
            )
            assert grads[0].shape == q.shape
            assert grads[1].shape == k.shape
            assert grads[2].shape == v.shape

    if custom_ns is not None and hasattr(custom_ns, "npu_flash_attention_score_enhance") and hasattr(torch, "npu"):
        with FakeTensorMode():
            q = torch.empty(8, 2, 16, dtype=torch.bfloat16, device="npu:0", requires_grad=True)
            k = torch.empty(8, 2, 16, dtype=torch.bfloat16, device="npu:0", requires_grad=True)
            v = torch.empty(8, 2, 16, dtype=torch.bfloat16, device="npu:0", requires_grad=True)
            out = custom_ns.npu_flash_attention_score_enhance(
                q, k, v, 2, "TND", actual_seq_qlen=[8], actual_seq_kvlen=[8]
            )[0]
            out.sum().backward()
            assert q.grad.shape == q.shape
            assert k.grad.shape == k.shape
            assert v.grad.shape == v.shape


def test_cann_mhc_pre_and_post_dispatch_under_fake_mode():
    """CANN mhc_pre and mhc_post route through torch.ops under FakeTensorMode."""
    if importlib.util.find_spec("cann_ops_transformer") is None:
        return
    if not hasattr(torch, "npu"):
        return
    try:
        importlib.import_module("cann_ops_transformer.ops.mhc_post")
        importlib.import_module("cann_ops_transformer.ops.mhc_pre_sinkhorn")
    except (ImportError, RuntimeError):
        return

    with FakeTensorMode(), patch.object(ops, "_state", ops._state):
        ops.set_backends({"mhc_post": "cann"})
        x = torch.empty(2, 4, 4 * 128, dtype=torch.bfloat16, device="npu:0", requires_grad=True)
        phi = torch.empty(24, 4 * 128, dtype=torch.float32, device="npu:0", requires_grad=True)
        alpha = torch.empty(3, dtype=torch.float32, device="npu:0", requires_grad=True)
        beta = torch.empty(24, dtype=torch.float32, device="npu:0", requires_grad=True)
        y, h_post, h_res, res = mhc_pre(x, phi, alpha, beta, 4, backend="cann")
        out = mhc_post(y, res, h_post, h_res, 4)
        out.sum().backward()
        assert x.grad.shape == x.shape
        assert phi.grad.shape == phi.shape
        assert alpha.grad.shape == alpha.shape
        assert beta.grad.shape == beta.shape


def test_cann_sparse_attention_and_indexer_dispatch_under_fake_mode():
    """CSA fused paths use Dispatcher Fake kernels for BSND/TND forward and backward."""
    if importlib.util.find_spec("cann_ops_transformer") is None:
        pytest.skip("cann_ops_transformer is not installed")
    if not hasattr(torch, "npu"):
        pytest.skip("CANN dispatch test requires the torch.npu backend")
    namespace = getattr(torch.ops, "cann_ops_transformer", None)
    if namespace is None:
        pytest.skip("CANN sparse attention and indexer operators are unavailable")
    try:
        sparse = namespace.sparse_flash_mla
        indexer = namespace.lightning_indexer
        _ = sparse.default._schema
        _ = indexer.default._schema
    except (AttributeError, RuntimeError) as error:
        pytest.skip(f"CANN sparse attention and indexer operators are unavailable: {error}")

    register_builtin_fake_ops()
    segments = ((0, 2, 0, 2, 0), (2, 4, 2, 4, 0))
    with FakeTensorMode(allow_non_fake_inputs=True):
        query = torch.empty(1, 1, 4, 512, dtype=torch.bfloat16, device="npu:0", requires_grad=True)
        raw = torch.empty(1, 1, 4, 512, dtype=torch.bfloat16, device="npu:0", requires_grad=True)
        sinks = torch.empty(1, dtype=torch.float32, device="npu:0", requires_grad=True)
        output = sparse_flash_mla(query, raw, None, None, sinks, 1.0, 0, 128, 0, segments)
        assert output.shape == (1, 4, 1, 512)
        output.sum().backward()
        assert query.grad.shape == query.shape
        assert raw.grad.shape == raw.shape

        index_query = torch.empty(1, 4, 1, 128, dtype=torch.bfloat16, device="npu:0")
        index_key = torch.empty(1, 4, 128, dtype=torch.bfloat16, device="npu:0")
        weights = torch.empty(1, 4, 1, dtype=torch.float32, device="npu:0")
        indices = lightning_indexer(index_query, index_key, weights, 1, 2, segments)
        assert indices.shape == (1, 4, 2)


def test_cann_mhc_pre_and_post_autograd_with_mocked_ops():
    """Cover _CannMhcPre and _CannMhcPost forward/backward even on CPU-only CI."""
    fake_ops = SimpleNamespace(
        mhc_pre_sinkhorn=MagicMock(
            side_effect=lambda x, phi, alpha, bias, num_stream, *args: (
                torch.empty(*x.shape[:-2], x.shape[-1], dtype=x.dtype),
                torch.empty(*x.shape[:-2], num_stream, dtype=torch.float32),
                torch.empty(*x.shape[:-2], num_stream * num_stream, dtype=torch.float32),
                torch.empty(*x.shape[:-2], num_stream, dtype=torch.float32),
                torch.empty(*x.shape[:-2], 1, dtype=torch.float32),
                torch.empty(*x.shape[:-2], 1, dtype=torch.float32),
                torch.empty(*x.shape[:-2], 1, dtype=torch.float32),
                torch.empty(*x.shape[:-2], 1, dtype=torch.float32),
            )
        ),
        mhc_pre_sinkhorn_backward=MagicMock(
            side_effect=lambda grad_hin, grad_hp, grad_hr, x, phi, alpha, bias, *args: (
                torch.empty_like(x),
                torch.empty_like(phi),
                torch.empty_like(alpha),
                torch.empty_like(bias),
            )
        ),
        mhc_post=MagicMock(
            side_effect=lambda x, h_res, h_out, h_post: torch.empty_like(x)
        ),
        mhc_post_backward=MagicMock(
            side_effect=lambda grad_out, x, h_res, h_out, h_post: (
                torch.empty_like(x),
                torch.empty_like(h_res),
                torch.empty_like(h_out),
                torch.empty_like(h_post),
            )
        ),
    )
    with (
        patch("hyper_parallel.components.ops.impl.mhc_post._select_for_call",
              side_effect=lambda spec, device: _load_cann()),
        patch("hyper_parallel.components.ops.impl.mhc_post.require_package"),
        patch("hyper_parallel.components.functional.mhc_pre.importlib",
              SimpleNamespace(import_module=MagicMock())),
        patch.object(torch.ops, "cann_ops_transformer", fake_ops, create=True),
    ):
        x = torch.randn(2, 4, 16, dtype=torch.bfloat16, requires_grad=True)
        phi = torch.randn(24, 16, requires_grad=True)
        alpha = torch.randn(3, requires_grad=True)
        beta = torch.randn(24, requires_grad=True)
        y, h_post, h_res, res = mhc_pre(x, phi, alpha, beta, 4, backend="cann")
        out = mhc_post(y, res, h_post, h_res, 4)
        out.sum().backward()
        assert x.grad.shape == x.shape
        assert phi.grad.shape == phi.shape
        assert alpha.grad.shape == alpha.shape
        assert beta.grad.shape == beta.shape
        fake_ops.mhc_post.assert_called_once()
        fake_ops.mhc_post_backward.assert_called_once()
