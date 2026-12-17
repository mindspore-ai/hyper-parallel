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
"""Verify CSA2 policy binding across family variants and packed CP recompute."""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import DefaultDeviceType

from hyper_parallel.components.modules import CompressedSparseAttention2
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressed_sparse_attention2 import (
    CompressedSparseAttention2Module, SharedCompressedAttentionState, _apply_v41_rope,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.cp_compressed_sparse_attention2 import (
    CPCompressedSparseAttention2,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.indexer import (
    CSA2Indexer,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import (
    quantized_compressed_sparse_attention2 as csa2_qat,
)
from hyper_parallel.components.quantization.config import LowPrecisionConfig
from hyper_parallel.components.quantization.tensor.csa2_cache_tensor import CSA2CacheTensor
from hyper_parallel.core.activation_memory.api import checkpoint_wrapper
from hyper_parallel.distributed.context_parallel.csa2_cache_transport import packed_rewrap
from hyper_parallel.distributed.module_binding import MeshBinding, ParallelBinding

HIDDEN, HEADS, HEAD_DIM, GROUPS, OUT_PER_GROUP = 8, 2, 8, 2, 4
BATCH, SEQUENCE, RATIO, LAYER = 1, 8, 2, 20
CP_SIZE = 2

FULL_CONFIG = LowPrecisionConfig(enabled=True, dtype_schemes={
    "indexer_qk": {"act_format": "mxfp4"},
    "main_kv": {"act_format": "fp4_e2m1", "scale_format": "e4m3"},
    "swa_kv": {"act_format": "fp8_e4m3"},
})


class _Source(nn.Module):
    """Duck-typed source carrying the CSA2 structural contract."""

    def __init__(self, *, index_source: bool) -> None:
        """Describe the CSA2 structural contract this layer exposes."""
        super().__init__()
        self.q_a_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.q_a_norm = nn.LayerNorm(HIDDEN, bias=False)
        self.q_b_proj = nn.Linear(HIDDEN, HEADS * HEAD_DIM, bias=False)
        self.kv_proj = nn.Linear(HIDDEN, HEAD_DIM, bias=False)
        self.kv_norm = nn.LayerNorm(HEAD_DIM, bias=False)
        self.o_a_proj = nn.Linear(GROUPS * OUT_PER_GROUP, HIDDEN, bias=False)
        self.o_b_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.sinks = nn.Parameter(torch.zeros(HEADS))
        self.config = SimpleNamespace(o_groups=GROUPS, qk_rope_head_dim=4)
        self.layer_idx = LAYER
        self.num_heads = HEADS
        self.num_key_value_groups = 1
        self.compress_ratio = RATIO
        self.is_kv_source = True
        self.is_index_source = index_source
        self.kv_source_layer_idx = LAYER
        self.index_source_layer_idx = LAYER
        self.candidate_source_layer_idx = LAYER
        self.head_dim = HEAD_DIM
        self.sliding_window = 4
        self.scaling = HEAD_DIM ** -0.5
        if index_source:
            self.indexer = CSA2Indexer(_IndexerSource(), apply_rope=_apply_v41_rope)


class _IndexerSource(nn.Module):
    """Duck-typed indexer parameters for a Reindex source."""

    def __init__(self) -> None:
        """Create the projections used by the real CSA2 indexer."""
        super().__init__()
        self.q_b_proj = nn.Linear(HIDDEN, HEADS * HEAD_DIM, bias=False)
        self.weights_proj = nn.Linear(HIDDEN, HEADS, bias=False)
        self.wk = nn.Linear(HIDDEN, HEAD_DIM, bias=False)
        self.k_norm = nn.LayerNorm(HEAD_DIM, bias=False)
        self.compress_ratio = RATIO
        self.num_heads = HEADS
        self.head_dim = HEAD_DIM
        self.index_topk = 2
        self.owns_key = True
        self.is_candidate_source = False
        self.uses_candidates = False
        self.candidate_topk_blocks = 1
        self.candidate_block_size = 2
        self.loss_coeff = 0.0


def _full_source() -> CompressedSparseAttention2Module:
    """Build a base module over a Full fixture, keeping its CSA2 indexer."""
    return CompressedSparseAttention2Module(_Source(index_source=True))


def test_every_variant_binds_kv_strategies_and_qk_policy():
    """All four family members carry the bound policies on the right class."""
    cases = (
        (False, {}, csa2_qat.QuantizedCompressedSparseAttention2Module),
        (True, {}, csa2_qat.QuantizedCompressedSparseAttention2Module),
        (False, {"cp_size": CP_SIZE}, CPCompressedSparseAttention2),
        (True, {"cp_size": CP_SIZE}, CPCompressedSparseAttention2),
    )
    for fused, axes, expected in cases:
        context = dict(axes)
        context["low_precision"] = FULL_CONFIG
        layer = CompressedSparseAttention2(module=_full_source(), context=context,
                                           use_fused_ops=fused)
        assert layer.__class__ is expected
        assert layer.use_fused_ops is fused
        assert layer._main_kv_qat_strategy.format_config is FULL_CONFIG.main_kv
        assert layer._swa_kv_qat_strategy.format_config is FULL_CONFIG.swa_kv
        assert isinstance(layer.indexer._qk_policy, csa2_qat.IndexerQATPolicy)


def test_build_without_low_precision_leaves_strategies_empty():
    """No enabled format registers no policy: the QDQ hooks stay passthroughs."""
    layer = CompressedSparseAttention2(module=_full_source(), context={})
    assert layer._main_kv_qat_strategy is None
    assert layer._swa_kv_qat_strategy is None


def test_cp_packed_main_kv_recompute_matches_plain_with_producer_pack():
    """A CP Main KV QAT source reproduces its plain run with producer-side packing.

    The local shard is packed in ``prepare_attention_inputs`` before the bank
    exchange, so ``.packed`` bytes cross the CP seam and the recompute re-packs
    once during replay (deterministic, unguarded); the publish guard still keeps
    the first-pass packed bank authoritative, so gradients stay identical to a
    plain run while packing stays exactly once per forward pass.
    """
    for use_cp in (False, True):
        _assert_packed_recompute_matches_plain(use_cp=use_cp)


def test_worker_query_requires_equal_rows_and_applies_indexer_qk_qdq_once():
    """A worker projects and quantizes exactly one owner-sized batch of real rows."""
    indexer = CSA2Indexer(_IndexerSource(), apply_rope=_apply_v41_rope)
    torch.manual_seed(5)
    query_residual = torch.randn(1, 5, HIDDEN)
    cos = torch.randn(1, 5, 2)
    sin = torch.randn(1, 5, 2)
    expected = indexer._project_index_query(query_residual, cos, sin, sequence_major=True)
    policy = mock.Mock()
    policy.quantize_query.side_effect = torch.neg
    indexer.set_qk_policy(policy)
    with mock.patch.object(indexer.q_b_proj, "forward", wraps=indexer.q_b_proj.forward) as project:
        for owner_rows in (3, 7):
            with pytest.raises(ValueError, match="owner"):
                indexer._project_worker_index_query(query_residual, cos, sin, owner_rows)
        actual = indexer._project_worker_index_query(query_residual, cos, sin, owner_query_length=5)
    project.assert_called_once()
    policy.quantize_query.assert_called_once()
    assert not actual.requires_grad
    torch.testing.assert_close(actual, -expected, rtol=0, atol=0)


class _Compressor(nn.Module):
    """Compress along the sequence dim so a KV source produces a shorter K=V."""

    def __init__(self) -> None:
        """Create the compressor projection."""
        super().__init__()
        self.wkv = nn.Linear(HIDDEN, HEAD_DIM, bias=False)

    def forward(self, hidden_states: torch.Tensor, *_: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the latent and the compressed K=V."""
        pooled = hidden_states.reshape(BATCH, SEQUENCE // RATIO, RATIO, HIDDEN).mean(dim=2)
        compressed = self.wkv(pooled)
        return compressed, compressed


class _CountingState(SharedCompressedAttentionState):
    """Record how often a layer writes into the shared state."""

    def __init__(self, **kwargs: Any) -> None:
        """Create the counters used by the assertions."""
        super().__init__(**kwargs)
        self.publish_count = 0

    def publish_compressed_kv(self, source_layer: int, value: torch.Tensor, key_offset: int = 0) -> bool:
        """Count one compressed K=V publication."""
        published = super().publish_compressed_kv(source_layer, value, key_offset)
        self.publish_count += int(published)
        return published


class _GatherCounter:
    """Stand-in for the CP rank-ordered all-gather that counts its calls."""

    def __init__(self) -> None:
        """Start with an empty gather record."""
        self.calls = []

    def gather(self, tensor: torch.Tensor, sequence_dim: int) -> torch.Tensor:
        """Return a two-rank stand-in gather and record the requested shape."""
        self.calls.append(tuple(tensor.shape))
        return torch.cat((tensor, tensor), dim=sequence_dim)

    def launch(self, tensor: torch.Tensor, sequence_dim: int) -> Any:
        """Return a handle whose ``wait`` yields the stand-in gather."""
        gathered = self.gather(tensor, sequence_dim)
        return SimpleNamespace(wait=lambda: gathered)


class _FakePackedGather(torch.autograd.Function):
    """Differentiable two-rank stand-in for a packed all-gather on CPU bytes.

    Mirrors ``_PackedBankGather`` for a CP size of two: forward duplicates the
    producer's ``.packed`` rows and re-wraps them in the producer's layout, so
    the consumer's decode sees ``2K`` logical rows; backward SUMs the two rank
    contributions back into the producer's float gradient, matching the real
    reduce-scatter SUM.
    """

    @staticmethod
    def forward(ctx: Any, cache: CSA2CacheTensor, gather_dim: int) -> CSA2CacheTensor:
        """Duplicate the byte rows and re-wrap with the producer's logical layout."""
        ctx.gather_dim = gather_dim
        gathered = torch.cat((cache.packed, cache.packed), dim=gather_dim)
        return packed_rewrap(gathered, cache)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Return the summed producer gradient and no tensor input gradient."""
        first, second = grad.chunk(2, dim=ctx.gather_dim)
        return first + second, None


def _fake_packed_bank_gather(cache, counts, group, world_size, gather_dim=1):
    """Stand-in launcher for ``launch_packed_bank_gather`` on CPU bytes."""
    del counts, group, world_size
    return SimpleNamespace(wait=lambda: _FakePackedGather.apply(cache, gather_dim))


def _fake_packed_sequence_dispatch(cache, sequence_dim, route, group):
    """Stand-in launcher for ``launch_packed_sequence_dispatch`` on CPU bytes."""
    del route, group
    return SimpleNamespace(wait=lambda: _FakePackedGather.apply(cache, sequence_dim))


class _GatherCSA2(CPCompressedSparseAttention2):
    """CP member that ships packed bytes through the patched transport launchers.

    The raw SWA and Main KV banks are packed on the producer, so ``exchange_raw``
    and ``_launch_compressed_bank`` route them through ``launch_packed_sequence_dispatch``
    / ``launch_packed_bank_gather``; the test patches those two launchers (no real
    process group on CPU) with a differentiable two-rank byte gather.
    """


def _bind_gather(layer):
    """Bind the same explicit CP stages used by the family runtime."""
    counter = _GatherCounter()
    context = SimpleNamespace(size=CP_SIZE, rank=0,
                              mesh=SimpleNamespace(get_group=lambda: "mock-group"),
                              launch_gather_sequence=lambda tensor, dim: SimpleNamespace(
                                  collective=counter.launch(tensor, dim)))
    layer.bind_parallel(ParallelBinding(MeshBinding(SimpleNamespace(tp_size=1)), cp_context=context))


def _inputs():
    """Return one deterministic (hidden_states, rope) pair."""
    torch.manual_seed(23)
    return (
        torch.randn(BATCH, SEQUENCE, HIDDEN, requires_grad=True),
        torch.randn(BATCH, SEQUENCE, 2),
    )


def _run(layer: nn.Module, state: SharedCompressedAttentionState, inputs):
    """Run one forward/backward and return the loss and the input gradient."""
    hidden, rope = inputs
    output, _ = layer(
        hidden,
        {"compress": (rope, rope), "main": (rope, rope)},
        torch.arange(SEQUENCE).unsqueeze(0),
        None,
        shared_attention_state=state,
    )
    loss = output.float().square().sum()
    loss.backward()
    return loss.item(), hidden.grad.clone()


def _checkpointed_run(layer: nn.Module, state: SharedCompressedAttentionState, inputs):
    """Run one checkpointed case with the checkpoint's device type pinned to the CPU."""
    previous = DefaultDeviceType.get_device_type()
    DefaultDeviceType.set_device_type("cpu")
    try:
        return _run(checkpoint_wrapper(layer), state, inputs)
    finally:
        DefaultDeviceType.set_device_type(previous)


def _assert_packed_recompute_matches_plain(*, use_cp: bool) -> None:
    """Compare one CP/local packed KV source's plain and recomputed runs."""
    def _build(state):
        """Build a fresh layer, compressor and shared state for one run."""
        torch.manual_seed(11)
        implementation = _GatherCSA2 if use_cp else csa2_qat.QuantizedCompressedSparseAttention2Module
        layer = implementation(_Source(index_source=False), replace_indexer=False,
                               use_fused_ops=False)
        layer.compressor = _Compressor()
        layer.set_main_kv_qat_strategy(csa2_qat.MainKVQATStrategy(FULL_CONFIG.main_kv))
        layer.set_swa_kv_qat_strategy(csa2_qat.SWAKVQATStrategy(FULL_CONFIG.swa_kv))
        state.publish_topk_indices(LAYER, torch.zeros(BATCH, SEQUENCE, 2, dtype=torch.int32))
        if use_cp:
            _bind_gather(layer)
        return layer

    def _pack(value, *_args):
        """Encode a deterministic CPU byte stand-in for checkpoint ownership."""
        return (value.detach() + 8).round().clamp(0, 255).to(torch.uint8)

    def _unpack(packed, width, *_args):
        """Restore the stand-in value at its original logical width."""
        if packed.shape[-1] != width:
            raise ValueError("stand-in cache width changed")
        return packed.to(torch.float32) - 8

    main_pack_calls = {"count": 0}

    def _counted_main_pack(kv, *_args):
        """Count real Main KV pack codec calls across both passes."""
        main_pack_calls["count"] += 1
        return _pack(kv)

    cache_module = "hyper_parallel.components.quantization.quantizers.csa2.csa2_cache"
    cp_module = (
        "hyper_parallel.components.modules.attention.compressed_sparse_attention2."
        "cp_compressed_sparse_attention2"
    )
    with ExitStack() as stack:
        for name, implementation in (
            ("quantize_main_kv", _counted_main_pack), ("dequantize_main_kv", _unpack),
            ("quantize_swa_kv", _pack), ("dequantize_swa_kv", _unpack),
        ):
            stack.enter_context(mock.patch(f"{cache_module}.{name}", side_effect=implementation))
        stack.enter_context(mock.patch(f"{cp_module}.launch_packed_bank_gather",
                                       side_effect=_fake_packed_bank_gather))
        stack.enter_context(mock.patch(f"{cp_module}.launch_packed_sequence_dispatch",
                                       side_effect=_fake_packed_sequence_dispatch))

        plain_state = _CountingState()
        plain_layer = _build(plain_state)
        main_pack_calls["count"] = 0
        plain_loss, plain_grad = _run(plain_layer, plain_state, _inputs())
        plain_pack_count = main_pack_calls["count"]
        plain_publishes = plain_state.publish_count

        recomputed_state = _CountingState()
        recomputed_layer = _build(recomputed_state)
        main_pack_calls["count"] = 0
        recomputed_loss, recomputed_grad = _checkpointed_run(
            recomputed_layer, recomputed_state, _inputs()
        )
        recomputed_pack_count = main_pack_calls["count"]

    assert recomputed_loss == plain_loss
    assert torch.equal(recomputed_grad, plain_grad)
    assert plain_publishes == recomputed_state.publish_count == 1
    # CP replay repacks Main KV but preserves the first-pass published cache.
    assert plain_pack_count == 1
    assert recomputed_pack_count == (2 if use_cp else 1)
