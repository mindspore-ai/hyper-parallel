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
"""Contracts for recomputing CSA2 sources without replaying discrete selection.

The tests exercise the shared-state and context-parallel contracts on CPU:

* State-owned phase guards keep ``publish_*`` from writing twice.
  Those calls contain no differentiable op, so skipping them cannot change the
  checkpoint's saved-tensor count.
* Full/Reindex selection is retained across replay, including CP transfers whose
  asynchronous handles can only be consumed once.
* nothing drops a published entry early: a recomputed consumer reads its
  entries a second time during backward, so they stay alive until the graph
  releases the state.
"""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import DefaultDeviceType
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

from hyper_parallel.components.modules import CompressedSparseAttention2
from hyper_parallel.components.modules.linear import Linear
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.models.replacement import ModuleReplacementRequest

from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressed_sparse_attention2 import (
    CompressedSparseAttention2Module, SharedCompressedAttentionState, _apply_v41_rope,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.cp_compressed_sparse_attention2 import (
    CPCompressedSparseAttention2, _CPIndexer,
)
from hyper_parallel.components.quantization.config import LowPrecisionConfig
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.indexer import (
    CSA2Indexer,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import (
    compressed_sparse_attention2 as csa2_impl,
    quantized_compressed_sparse_attention2 as csa2_qat,
)
from hyper_parallel.distributed.module_binding import MeshBinding, ParallelBinding
from hyper_parallel.core.activation_memory.api import (
    checkpoint_exclude_wrapper,
    checkpoint_wrapper,
)
from hyper_parallel.core.activation_memory.wrapper import (
    CheckpointExcludeWrapper,
)
from hyper_parallel.models.deepseek_v41.deepseek_v41_spec import (
    configure_deepseek_v41_activation_checkpointing,
)

HIDDEN, HEADS, HEAD_DIM, GROUPS, OUT_PER_GROUP = 8, 2, 8, 2, 4
BATCH, SEQUENCE, RATIO, LAYER = 1, 8, 2, 20
CP_SIZE = 2


class _CountingState(SharedCompressedAttentionState):
    """Record how often a layer writes into or drops from the shared state."""

    def __init__(self, **kwargs: Any) -> None:
        """Create the counters used by the assertions."""
        super().__init__(**kwargs)
        self.publish_count = 0
        self.topk_count = 0
        self.index_key_count = 0

    def publish_compressed_kv(self, source_layer: int, value: torch.Tensor, key_offset: int = 0) -> bool:
        """Count one compressed K=V publication."""
        published = super().publish_compressed_kv(source_layer, value, key_offset)
        self.publish_count += int(published)
        return published

    def publish_topk_indices(self, source_layer: int, value: torch.Tensor) -> bool:
        """Count one Top-K publication."""
        published = super().publish_topk_indices(source_layer, value)
        self.topk_count += int(published)
        return published

    def publish_index_key(self, source_layer: int, value: torch.Tensor, plan: Any = None,
                          owner_key: torch.Tensor | None = None) -> bool:
        """Count one indexer-K publication."""
        published = super().publish_index_key(source_layer, value, plan, owner_key)
        self.index_key_count += int(published)
        return published


class _Compressor(nn.Module):
    """Compress along the sequence dim so a KV source produces a shorter K=V."""

    def __init__(self) -> None:
        """Create the compressor projection."""
        super().__init__()
        self.wkv = nn.Linear(HIDDEN, HEAD_DIM, bias=False)

    def forward(self, hidden_states: torch.Tensor, position_embeddings: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the latent and the compressed K=V."""
        del position_embeddings
        pooled = hidden_states.reshape(BATCH, SEQUENCE // RATIO, RATIO, HIDDEN).mean(dim=2)
        compressed = self.wkv(pooled)
        return compressed, compressed


class _Source(nn.Module):
    """Duck-typed attention source carrying the CSA2 structural contract."""

    def __init__(self) -> None:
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
        self.is_index_source = False
        self.kv_source_layer_idx = LAYER
        self.index_source_layer_idx = LAYER
        self.candidate_source_layer_idx = LAYER
        self.head_dim = HEAD_DIM
        self.sliding_window = 4
        self.scaling = HEAD_DIM ** -0.5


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
        self.owns_key = False
        self.is_candidate_source = False
        self.uses_candidates = False
        self.candidate_topk_blocks = 1
        self.candidate_block_size = 2
        self.loss_coeff = 0.0


class _IndexSource(nn.Module):
    """Attention source that consumes shared keys and republishes Top-K."""

    def __init__(self) -> None:
        """Describe the Reindex-style CSA2 structural contract."""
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
        self.is_kv_source = False
        self.is_index_source = True
        self.kv_source_layer_idx = LAYER
        self.index_source_layer_idx = LAYER
        self.candidate_source_layer_idx = LAYER
        self.head_dim = HEAD_DIM
        self.sliding_window = 4
        self.scaling = HEAD_DIM ** -0.5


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


class _GatherCSA2(CPCompressedSparseAttention2):
    """Use the counting gather for raw KV without creating a process group in UT."""

    def exchange_raw(self, tensor: torch.Tensor, sequence_dim: int, route: Any) -> Any:
        """Use the counting gather in place of raw-halo communication."""
        del route
        return self.launch_bank(tensor, sequence_dim)


def _bind_gather(layer):
    """Bind the same explicit CP stages used by the family runtime."""
    counter = _GatherCounter()
    context = SimpleNamespace(size=CP_SIZE, rank=0,
                              launch_gather_sequence=lambda tensor, dim: SimpleNamespace(
                                  collective=counter.launch(tensor, dim)))
    layer.bind_parallel(ParallelBinding(MeshBinding(SimpleNamespace(tp_size=1)), cp_context=context))
    return counter


def _run(layer: nn.Module, state: SharedCompressedAttentionState, gather_counter, inputs):
    """Run one forward/backward and return the loss and the input gradient."""
    hidden, rope = inputs
    kwargs = {"shared_attention_state": state}
    del gather_counter
    output, _ = layer(
        hidden,
        {"compress": (rope, rope), "main": (rope, rope)},
        torch.arange(SEQUENCE).unsqueeze(0),
        None,
        **kwargs,
    )
    loss = output.float().square().sum()
    loss.backward()
    return loss.item(), hidden.grad.clone()


def _kv_source_layer(use_cp, state, *, local_implementation=CompressedSparseAttention2Module):
    """Build a KV-source attention layer and the inputs for one run."""
    torch.manual_seed(11)
    implementation = _GatherCSA2 if use_cp else local_implementation
    layer = implementation(
        _Source(), replace_indexer=False
    )
    layer.compressor = _Compressor()
    state.publish_topk_indices(LAYER, torch.zeros(BATCH, SEQUENCE, 2, dtype=torch.int32))
    counter = _bind_gather(layer) if use_cp else None
    return layer, _inputs(), counter


def _index_source_layer(use_cp, state):
    """Build a replay-safe Reindex layer and its shared source state."""
    torch.manual_seed(11)
    source = _IndexSource()
    source.indexer = CSA2Indexer(_IndexerSource(), apply_rope=_apply_v41_rope)
    implementation = _GatherCSA2 if use_cp else CompressedSparseAttention2Module
    layer = implementation(source, replace_indexer=False)
    layer.indexer.enable_selection_exclude()
    state.publish_compressed_kv(LAYER, torch.zeros(BATCH, SEQUENCE // RATIO, HEAD_DIM))
    state.publish_index_key(LAYER, torch.zeros(BATCH, SEQUENCE // RATIO, HEAD_DIM))
    counter = _bind_gather(layer) if use_cp else None
    return layer, _inputs(), counter


def _inputs():
    """Return one deterministic (hidden_states, rope) pair."""
    torch.manual_seed(23)
    return (
        torch.randn(BATCH, SEQUENCE, HIDDEN, requires_grad=True),
        torch.randn(BATCH, SEQUENCE, 2),
    )


def _snapshot(state: _CountingState) -> dict[str, int]:
    """Return the current write counts of one counting state."""
    return {
        "publish_compressed_kv": state.publish_count,
        "publish_topk_indices": state.topk_count,
        "publish_index_key": state.index_key_count,
    }


def _delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    """Return the writes performed between two snapshots."""
    return {name: after[name] - before[name] for name in before}


def _checkpointed_run(layer: nn.Module, state: SharedCompressedAttentionState, gathers, inputs):
    """Run one checkpointed case with the checkpoint's device type pinned to the CPU.

    Every input of these cases is on the CPU, so the checkpoint falls back to
    torch's default device type. On a host that has an accelerator backend
    installed but no usable device, that fallback makes the recomputation build
    that device's autocast context and initialize the accelerator, which these
    CPU cases neither need nor can succeed at. Pin the type they actually use.
    """
    previous = DefaultDeviceType.get_device_type()
    DefaultDeviceType.set_device_type("cpu")
    try:
        return _run(checkpoint_wrapper(layer), state, gathers, inputs)
    finally:
        DefaultDeviceType.set_device_type(previous)


def _assert_recompute_matches_plain(builder, *, use_cp: bool) -> None:
    """Compare one role's plain and recomputed runs, including its state writes."""
    plain_state = _CountingState()
    plain_layer, plain_inputs, plain_gathers = builder(use_cp, plain_state)
    plain_before = _snapshot(plain_state)
    plain_loss, plain_grad = _run(plain_layer, plain_state, plain_gathers, plain_inputs)
    plain_writes = {name: count for name, count in _delta(plain_before, _snapshot(plain_state)).items() if count}

    recomputed_state = _CountingState()
    recomputed_layer, recomputed_inputs, recomputed_gathers = builder(use_cp, recomputed_state)
    recomputed_before = _snapshot(recomputed_state)
    recomputed_loss, recomputed_grad = _checkpointed_run(
        recomputed_layer, recomputed_state, recomputed_gathers, recomputed_inputs
    )
    recomputed_after = _snapshot(recomputed_state)
    recomputed_writes = {
        name: count for name, count in _delta(recomputed_before, recomputed_after).items() if count
    }

    assert recomputed_loss == plain_loss
    assert torch.equal(recomputed_grad, plain_grad)
    assert plain_writes == recomputed_writes
    # Every write the plain pass performs must happen exactly once under
    # recompute: the phase guards keep the publishes from running twice.
    assert plain_writes and all(value == 1 for value in plain_writes.values())
    if use_cp:
        # The CP gather is pure, so the recompute issues it again with the same shapes.
        assert len(recomputed_gathers.calls) == 2 * len(plain_gathers.calls)
        assert recomputed_gathers.calls[: len(plain_gathers.calls)] == plain_gathers.calls


def test_checkpointed_kv_source_matches_plain_and_writes_state_once():
    """A recomputed KV source reproduces the plain result and writes state once."""
    for use_cp in (False, True):
        _assert_recompute_matches_plain(_kv_source_layer, use_cp=use_cp)


def test_checkpointed_packed_kv_source_matches_plain_without_cp():
    """Single-card packed Main/SWA reads retain gradients during recompute."""
    config = LowPrecisionConfig(enabled=True, dtype_schemes={
        "main_kv": {"act_format": "fp4_e2m1", "scale_format": "e4m3"},
        "swa_kv": {"act_format": "fp8_e4m3"},
    })

    def _builder(use_cp, state):
        """Bind both physical cache policies to the existing Full fixture."""
        layer, inputs, gather = _kv_source_layer(
            use_cp, state, local_implementation=csa2_qat.QuantizedCompressedSparseAttention2Module,
        )
        layer.set_main_kv_qat_strategy(csa2_qat.MainKVQATStrategy(config.main_kv))
        layer.set_swa_kv_qat_strategy(csa2_qat.SWAKVQATStrategy(config.swa_kv))
        return layer, inputs, gather

    def _pack(value, *_args):
        """Encode a deterministic CPU byte stand-in for checkpoint ownership."""
        return (value.detach() + 8).round().clamp(0, 255).to(torch.uint8)

    def _unpack(packed, width, dtype, *_args):
        """Restore the stand-in value at its original logical width."""
        if packed.shape[-1] != width:
            raise ValueError("stand-in cache width changed")
        return packed.to(dtype) - 8

    def _unpack_swa(packed, width, *_args):
        """SWA's production decoder returns the local bank in its floating dtype."""
        return _unpack(packed, width, torch.float32)

    cache_module = "hyper_parallel.components.quantization.quantizers.csa2.csa2_cache"
    with ExitStack() as stack:
        for name, implementation in (
            ("quantize_main_kv", _pack), ("dequantize_main_kv", _unpack),
            ("quantize_swa_kv", _pack), ("dequantize_swa_kv", _unpack_swa),
        ):
            stack.enter_context(mock.patch(f"{cache_module}.{name}", side_effect=implementation))
        _assert_recompute_matches_plain(_builder, use_cp=False)


def test_checkpointed_index_source_matches_plain_and_writes_state_once():
    """A protected Reindex source matches eager execution and publishes once."""
    for use_cp in (False, True):
        _assert_recompute_matches_plain(_index_source_layer, use_cp=use_cp)


def test_attention_replacement_binds_independent_kv_formats():
    """Only configured KV strategies are installed by the existing replacement."""
    config = LowPrecisionConfig(
        enabled=True,
        dtype_schemes={"main_kv": {"act_format": "fp4_e2m1", "scale_format": "e4m3"}},
    )
    layer = CompressedSparseAttention2(module=CompressedSparseAttention2Module(_Source(), replace_indexer=False),
                                       context={"low_precision": config})
    assert layer._main_kv_qat_strategy.format_config is config.main_kv
    assert layer._swa_kv_qat_strategy is None

    swa_only = LowPrecisionConfig(enabled=True, dtype_schemes={"swa_kv": {"act_format": "fp8_e4m3"}})
    layer = CompressedSparseAttention2(module=CompressedSparseAttention2Module(_Source(), replace_indexer=False),
                                       context={"low_precision": swa_only})
    assert layer._main_kv_qat_strategy is None
    assert layer._swa_kv_qat_strategy.format_config is swa_only.swa_kv

    qk_only = LowPrecisionConfig(enabled=True, dtype_schemes={"indexer_qk": {"act_format": "mxfp4"}})
    source = _IndexSource()
    source.indexer = _IndexerSource()
    layer = CompressedSparseAttention2(module=CompressedSparseAttention2Module(source),
                                       context={"low_precision": qk_only})
    assert isinstance(layer.indexer._qk_policy, csa2_qat.IndexerQATPolicy)
    assert layer._main_kv_qat_strategy is None
    assert layer._swa_kv_qat_strategy is None

    disabled = LowPrecisionConfig(enabled=False, dtype_schemes=qk_only.dtype_schemes)
    source = _IndexSource()
    source.indexer = _IndexerSource()
    layer = CompressedSparseAttention2(module=CompressedSparseAttention2Module(source),
                                       context={"low_precision": disabled})
    assert layer.indexer._qk_policy is None
    assert layer._main_kv_qat_strategy is None
    assert layer._swa_kv_qat_strategy is None


class _RecordingIndexer(nn.Module):
    """Record post-install selection-exclusion requests."""

    def __init__(self) -> None:
        """Start without an installed exclusion region."""
        super().__init__()
        self.enable_calls = 0

    def enable_selection_exclude(self) -> None:
        """Record one automatic protection request."""
        self.enable_calls += 1


class _RoleAttention(nn.Module):
    """Minimal attention exposing one CSA2 role to the adapter hook."""

    def __init__(self, *, index_source: bool) -> None:
        """Create an index source or an ordinary Reuse consumer."""
        super().__init__()
        self.is_index_source = index_source
        self.indexer = _RecordingIndexer()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Keep the fixture callable for activation wrappers."""
        return hidden_states


class _ReplayBlock(nn.Module):
    """Transformer-block stand-in containing one attention module."""

    def __init__(self, attention: nn.Module) -> None:
        """Register the supplied attention under its production child name."""
        super().__init__()
        self.self_attn = attention

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Delegate to the attention child."""
        return self.self_attn(hidden_states)


def test_post_install_hook_protects_only_replayed_index_sources() -> None:
    """Index sources inside replay are pinned unless their attention is excluded."""
    protected = _RoleAttention(index_source=True)
    excluded = _RoleAttention(index_source=True)
    reuse = _RoleAttention(index_source=False)
    resident = _RoleAttention(index_source=True)
    model = nn.Module()
    model.layers = nn.ModuleList([
        checkpoint_wrapper(_ReplayBlock(protected)),
        checkpoint_wrapper(_ReplayBlock(checkpoint_exclude_wrapper(excluded))),
        checkpoint_wrapper(_ReplayBlock(reuse)),
        _ReplayBlock(resident),
    ])

    configure_deepseek_v41_activation_checkpointing(model)

    assert protected.indexer.enable_calls == 1
    assert excluded.indexer.enable_calls == 0
    assert reuse.indexer.enable_calls == 0
    assert resident.indexer.enable_calls == 0


def test_post_install_hook_is_idempotent_for_real_indexers() -> None:
    """Repeated adapter application must not nest selection exclusions."""
    attention = _RoleAttention(index_source=True)
    attention.indexer = CSA2Indexer(_IndexerSource(), apply_rope=_apply_v41_rope)
    model = nn.Module()
    model.layer = checkpoint_wrapper(_ReplayBlock(attention))

    configure_deepseek_v41_activation_checkpointing(model)
    first_region = attention.indexer._selection_region  # pylint: disable=protected-access
    configure_deepseek_v41_activation_checkpointing(model)

    assert isinstance(first_region, CheckpointExcludeWrapper)
    assert attention.indexer._selection_region is first_region  # pylint: disable=protected-access


class _SelectionReplayProbe(CSA2Indexer):
    """Minimal local indexer that records discrete selection executions."""

    def __init__(self) -> None:
        """Initialize only the state needed by ``_run_selection``."""
        super().__init__(_IndexerSource(), apply_rope=_apply_v41_rope)
        self.selection_calls = 0

    def _select_tokens(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, None]:
        """Return a no-grad stand-in for discrete Top-K IDs.

        The parent accepts the whole ``_select_indices`` argument list, so the
        probe keeps the same variadic shape and reads the query positionally.
        """
        del kwargs
        self.selection_calls += 1
        return args[0].detach().round(), None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # pylint: disable=arguments-differ
        """Combine differentiable work with the retained selection."""
        selected, _ = self._run_selection(inputs)
        return inputs.sin() + selected


def test_local_selection_exclusion_executes_once_across_replay() -> None:
    """The local Top-K callable runs in forward and is reused during replay."""
    probe = _SelectionReplayProbe()
    probe.enable_selection_exclude()
    inputs = torch.randn(4, requires_grad=True)

    checkpoint_wrapper(probe)(inputs).square().sum().backward()

    assert probe.selection_calls == 1
    assert inputs.grad is not None


class _WaitHandle:
    """One-shot asynchronous handle used by the CP replay probe."""

    def __init__(self, value: Any) -> None:
        """Store the value and start with no waits."""
        self.value = value
        self.wait_calls = 0
        self.owner_queries = value[0].shape[1] if isinstance(value, tuple) else None

    def wait(self) -> Any:
        """Return the value while rejecting a second handle consumption."""
        self.wait_calls += 1
        if self.wait_calls > 1:
            raise RuntimeError("CP test handle was consumed more than once")
        return self.value


class _CPSelectionReplayProbe(_CPIndexer):
    """Exercise the CP launch, result transfer, and wait exclusion regions."""

    def __init__(self) -> None:
        """Initialize real indexer state and the transfer counters."""
        super().__init__(_IndexerSource(), apply_rope=_apply_v41_rope)
        self.launch_calls = 0
        self.selection_calls = 0
        self.finish_calls = 0
        self.wave = None
        self.result = None

    def _launch_selection(
            self, qr: torch.Tensor, weights: torch.Tensor,
            embeddings: tuple[torch.Tensor, torch.Tensor], lengths: tuple, prepared_batch: Any = None,
    ) -> _WaitHandle:
        """Create one input-transfer receipt."""
        del lengths, prepared_batch
        self.launch_calls += 1
        self.wave = _WaitHandle((qr.detach(), weights, *embeddings))
        return self.wave

    def _project_worker_index_query(
            self, query_residual: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
            owner_query_length: int,
    ) -> torch.Tensor:
        """Keep the probe's received query unchanged."""
        del cos, sin, owner_query_length
        return query_residual

    def _select_dispatched(self, prepared: tuple, key: torch.Tensor, key_plan: Any = None) -> _WaitHandle:
        """Create one result-transfer receipt from prepared worker inputs."""
        del key, key_plan
        self.selection_calls += 1
        query, _, _ = prepared
        self.result = _WaitHandle(query.round())
        return self.result

    def _finish_selection(self, result: _WaitHandle) -> torch.Tensor:  # pylint: disable=arguments-differ
        """Consume the result receipt exactly once and tally the protected call."""
        self.finish_calls += 1
        return result.wait()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # pylint: disable=arguments-differ
        """Mirror the protected CP selection stages around differentiable work."""
        launch = self._launch_selection if self._input_region is None else self._input_region
        wave = launch(inputs, torch.ones_like(inputs), (inputs, inputs), ())
        prepared = self._prepare_dispatched(wave)
        select = self._select_dispatched if self._result_region is None else self._result_region
        result = select(prepared, inputs)
        finish = self._finish_selection if self._wait_region is None else self._wait_region
        selected = finish(result)
        return inputs.sin() + selected.detach()


def test_cp_selection_transfers_and_handles_execute_once_across_replay() -> None:
    """CP replay reuses every protected stage without consuming handles twice."""
    probe = _CPSelectionReplayProbe()
    probe.enable_selection_exclude()
    inputs = torch.randn(1, 4, requires_grad=True)

    checkpoint_wrapper(probe)(inputs).square().sum().backward()

    assert probe.launch_calls == 1
    assert probe.selection_calls == 1
    assert probe.finish_calls == 1
    assert probe.wave.wait_calls == 1
    assert probe.result.wait_calls == 1
    assert inputs.grad is not None


def test_attention_source_replacement_retains_norm_parameters() -> None:
    """Feature: CSA2 conversion of an existing attention tree.
    Description: Compare a native source with a tree already containing directly built Linear members.
    Expectation: Native parameters are reused and a second replacement of direct members is rejected.
    """
    config = DeepseekV4Config.from_dict({
        "vocab_size": 32, "hidden_size": 16, "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 8,
        "q_lora_rank": 8, "o_groups": 2, "o_lora_rank": 4,
        "index_n_heads": 2, "index_head_dim": 4, "index_topk": 2,
        "sliding_window": 4, "partial_rotary_factor": 0.5,
        "layer_types": ["sliding_attention"], "mlp_layer_types": ["moe"],
        "v41_compress_ratios": [2], "v41_kv_source_layer_ids": [0],
        "v41_index_source_layer_ids": [0], "v41_candidate_source_layer_id": -1,
    })

    def native_projection(in_features, out_features, bias=True, **_):
        """Model the pre-Family source layout, including the flat grouped output weight."""
        return nn.Linear(in_features, out_features, bias=bias)

    with torch.random.fork_rng(devices=[]):
        direct = nn.Sequential(CompressedSparseAttention2Module(config=config, layer_idx=0))
        with mock.patch.object(Linear, "from_shape", side_effect=native_projection), mock.patch.object(
            csa2_impl, "RMSNorm", side_effect=lambda hidden_size, eps, **_: nn.RMSNorm(hidden_size, eps=eps),
        ):
            model = nn.Sequential(CompressedSparseAttention2Module(config=config, layer_idx=0))
    original = dict(model.named_parameters())
    context = {
        "cp_size": 1, "tp_size": 1,
        "module_replacement_requests": (ModuleReplacementRequest(
            match=("0",), target=CompressedSparseAttention2,
            kwargs={},
        ),),
    }
    with pytest.raises(ValueError, match="overlaps a directly constructed family"):
        prepare_model_components(direct, context)
    converted, _ = prepare_model_components(model, context)
    info = get_family_build_info(converted[0])
    assert info is not None, f"family provenance={info}, expected a converted CSA2 member"
    assert info.request.target is CompressedSparseAttention2, (
        f"actual={info.request.target}, expected={CompressedSparseAttention2}"
    )
    actual = dict(converted.named_parameters())
    assert actual.keys() == original.keys(), f"actual={actual.keys()}, expected={original.keys()}"
    for name, parameter in original.items():
        assert actual[name] is parameter, f"{name}: actual={id(actual[name])}, expected={id(parameter)}"
