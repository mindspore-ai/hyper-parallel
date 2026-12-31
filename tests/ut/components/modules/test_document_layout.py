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
"""Cover packed graph compression with natural document lengths."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch._dynamo import mark_dynamic
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils import _pytree as pytree
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

from hyper_parallel.compile import GraphCompiler, PassConfig
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressed_sparse_attention2 import (
    CompressedSparseAttention2Module,
    SharedCompressedAttentionState,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressor import CSA2Compressor
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence,
)
from hyper_parallel.components.ops import DsaQueryLayout, dsa_indexer, ops
from hyper_parallel.components.ops.impl.dsa._utils import needs_symbolic_matmul_workaround
from hyper_parallel.data.batching.runtime_input import IndexedBoundaryResolver, OnlineBoundaryResolver
from hyper_parallel.models.build_options import CompileConfig
from hyper_parallel.models.deepseek_v41.data.processor import DeepseekV41Runtime


_ATTENTION_LENGTH = 64
# Nine seven-token documents leave one complete eight-token block.
_SINGLE_BLOCK_BOUNDS = [0, 8, 15, 22, 29, 36, 43, 50, 57, 64]
# No document holds a complete block.
_NO_BLOCK_BOUNDS = [0, 7, 14, 21, 28, 35, 42, 49, 56, 63, 64]


def _rope(value, cos, sin):
    """Use distinct coefficients to expose any incorrect block-start positions."""
    return value * cos.unsqueeze(1) + sin.unsqueeze(1)


def _loss(model, model_inputs):
    """Train on only the compressed keys visible to each original query."""
    hidden = model_inputs["input_ids"]
    packed = model_inputs["packed_seq_params"]
    sequence_length = hidden.shape[1]
    positions = torch.arange(sequence_length, dtype=hidden.dtype).view(1, -1, 1) / sequence_length
    embeddings = (positions + 1, positions)
    plan = packed.block_plan(2)
    if plan is not None:
        embeddings = packed.compressed_positions(plan, embeddings)
    _, key = model(hidden, embeddings, block_plan=plan)
    query = hidden.unsqueeze(2)
    weights = hidden.new_ones((1, sequence_length, 1))
    indices = dsa_indexer(
        query, key, weights, sparse_count=2,
        layout=DsaQueryLayout(
            compress_ratio=2,
            minimum_key_indices=packed.minimum_key_indices(hidden.device, 2),
            causal_upper=packed.causal_key_upper_bounds(hidden.device, 2),
        ),
    ).long()
    gathered = key.index_select(1, indices.clamp_min(0).reshape(-1)).reshape(1, sequence_length, 2, -1)
    return gathered.masked_fill((indices < 0).unsqueeze(-1), 0).sum()


class TestGraphDocumentBlocks(unittest.TestCase):
    """Exercise the real compressor and reference selector on CPU."""

    def setUp(self):
        """Create the same adapter used by an Indexed training batch."""
        self.runtime = DeepseekV41Runtime(compress_ratios=[1, 2])
        self.device = torch.device("cpu")
        self.hidden = torch.arange(24, dtype=torch.float64).reshape(1, 12, 2) / 20
        self.attention = Mock(
            spec=CompressedSparseAttention2Module, compress_ratio=2, sinks=torch.zeros(1),
            candidate_source_layer_idx=None,
        )
        self.attention_model = Mock(spec=torch.nn.Module)
        self.attention_model.modules.return_value = [self.attention]
        self.batch_runtime = SimpleNamespace(
            boundary_resolver=IndexedBoundaryResolver(None), parallel_context=SimpleNamespace(cp_world_size=1),
        )

    def _inputs(self, bounds):
        return {
            "input_ids": self.hidden,
            "packed_seq_params": SharedCompressedPackedSequence(torch.tensor(bounds), 0, 12, 12),
        }

    def _configure_indexed(self, runtime):
        """Enable document blocks supported by the active attention layers."""
        runtime.configure_graph_inputs(
            CompileConfig(dynamic=True), model=self.attention_model, batch_runtime=self.batch_runtime,
        )

    def test_incomplete_blocks_are_excluded(self):
        """Keep only complete within-document blocks and retain original boundaries."""
        self._configure_indexed(self.runtime)
        original = self._inputs([0, 3, 4, 12])
        prepared = self.runtime.prepare_graph_inputs(original)
        leaves, spec = pytree.tree_flatten(prepared)
        packed = pytree.tree_unflatten(leaves, spec)["packed_seq_params"]
        rows, starts = packed.block_plan(2).indices(self.device)
        self.assertEqual(rows.tolist(), [0, 1, 4, 5, 6, 7, 8, 9, 10, 11])
        self.assertEqual(starts.tolist(), [0, 4, 6, 8, 10])
        self.assertEqual(original["packed_seq_params"].document_boundaries(), (0, 3, 4, 12))

        query = torch.ones(1, 12, 1, 2)
        key = torch.ones(1, 5, 2)
        indices = dsa_indexer(
            query, key, torch.ones(1, 12, 1), sparse_count=2,
            layout=DsaQueryLayout(
                compress_ratio=2,
                minimum_key_indices=packed.minimum_key_indices(self.device, 2),
                causal_upper=packed.causal_key_upper_bounds(self.device, 2),
            ),
        )
        self.assertEqual(packed.compressed_key_length(2), 5)
        self.assertEqual(indices[0, 3].tolist(), [-1, -1])

        no_complete_blocks = self.runtime.prepare_graph_inputs(self._inputs(list(range(13))))
        short = no_complete_blocks["packed_seq_params"]
        self.assertEqual(short.causal_key_upper_bounds(self.device, 2).count_nonzero().item(), 0)

    def test_aligned_path_without_dynamic_block_count(self):
        """Preserve aligned packing with no dynamic dimensions or unrelated dimensions."""
        for marked in (False, True):
            with self.subTest(marked=marked):
                inputs = self._inputs([0, 4, 12])
                if marked:
                    mark_dynamic(inputs["input_ids"], 1)
                prepared = self.runtime.prepare_graph_inputs(inputs)
                leaves, spec = pytree.tree_flatten(prepared)
                packed = pytree.tree_unflatten(leaves, spec)["packed_seq_params"]
                self.assertIsNone(packed.block_plan(2))
                self.assertTrue(packed.is_compression_aligned(2))
                self.assertEqual(packed.compressed_key_length(2), 6)
                with self.assertRaisesRegex(ValueError, "multiple of 2"):
                    self.runtime.prepare_graph_inputs(self._inputs([0, 3, 4, 12]))

    def test_only_declared_ratio_can_be_unaligned(self):
        """Apply the original alignment check to ratios with static block counts."""
        runtime = DeepseekV41Runtime(compress_ratios=[1, 2, 3])
        self._configure_indexed(runtime)
        prepared = runtime.prepare_graph_inputs(self._inputs([0, 3, 12]))
        self.assertEqual(set(prepared["packed_seq_params"].graph_block_starts), {"2"})
        with self.assertRaisesRegex(ValueError, "multiple of 3"):
            runtime.prepare_graph_inputs(self._inputs([0, 4, 12]))

    def test_automatic_document_blocks_mark_only_starts(self):
        """Mark only the final block starts, including aligned and padded cases."""
        self._configure_indexed(self.runtime)
        for bounds in ([0, 4, 12], [0, 3, 12], list(range(13))):
            original = self._inputs(bounds)
            packed = self.runtime.prepare_graph_inputs(original)["packed_seq_params"]
            starts = packed.graph_block_starts["2"]
            self.assertEqual(getattr(starts, "_dynamo_dynamic_indices", None), {0})
            self.assertFalse(original["packed_seq_params"].graph_block_starts)
            for tensor in pytree.tree_leaves(packed):
                if tensor is not starts:
                    self.assertFalse(getattr(tensor, "_dynamo_dynamic_indices", None))

    def test_graph_kl_rows_follow_valid_tokens_and_preserve_chunk_count(self):
        """Move padding out of the KL reduction without losing a traced chunk on short packs."""
        self.attention.indexer = SimpleNamespace(query_chunk_size=8, loss_coeff=0.001)
        self._configure_indexed(self.runtime)
        inputs = self._inputs([0, 4, 12])
        mask = torch.ones(1, 12, dtype=torch.bool)
        inputs["kl_token_valid_mask"] = mask
        mask[0, 2] = False
        rows = self.runtime.prepare_graph_inputs(inputs)["kl_query_indices"]
        self.assertEqual(rows.tolist(), mask[0].nonzero().flatten().tolist())
        self.assertEqual(getattr(rows, "_dynamo_dynamic_indices", None), {0})
        mask.zero_()
        rows = self.runtime.prepare_graph_inputs(inputs)["kl_query_indices"]
        self.assertEqual(rows.unique().numel(), 10)
        self.assertFalse(mask[:, rows].any())

    def test_token_metadata_follows_marked_sequence(self) -> None:
        """A producer mark on the sequence axis propagates only to per-token packing tensors."""
        inputs = self._inputs([0, 4, 12])
        mark_dynamic(inputs["input_ids"], 1)
        packed = self.runtime.prepare_graph_inputs(inputs)["packed_seq_params"]
        for tensor in pytree.tree_leaves(packed):
            self.assertEqual(getattr(tensor, "_dynamo_dynamic_indices", None), {1})

    def test_sequence_marks_follow_token_axis_only(self) -> None:
        """Handle negative axes and aliased targets without widening fixed-length inputs."""
        for axis, expected in ((0, set()), (-1, {1})):
            with self.subTest(axis=axis):
                inputs = self._inputs([0, 4, 12])
                tokens = torch.arange(12).reshape(1, 12)
                labels = tokens.clone()
                mark_dynamic(tokens, axis)
                inputs.update(input_ids=tokens, position_ids=tokens.clone(), labels=labels, shift_labels=labels,
                              chunk_loss_targets=tokens.clone(), chunk_loss_mask=tokens.bool())
                prepared = self.runtime.prepare_graph_inputs(inputs)
                self.assertIs(prepared["labels"], prepared["shift_labels"])
                for name in ("position_ids", "labels", "shift_labels", "chunk_loss_targets", "chunk_loss_mask"):
                    self.assertEqual(getattr(prepared[name], "_dynamo_dynamic_indices", set()), expected)
                for tensor in pytree.tree_leaves(prepared["packed_seq_params"]):
                    self.assertEqual(getattr(tensor, "_dynamo_dynamic_indices", set()), expected)

    def test_automatic_document_blocks_respect_attention_and_data(self):
        """Keep existing graph input structure for Online or unsupported attention paths."""
        self.addCleanup(ops.set_backends, ops.get_backends())
        scenarios = (
            (OnlineBoundaryResolver(), 1, False, None, True),
            (IndexedBoundaryResolver(None), 2, False, None, True),
            (IndexedBoundaryResolver(None), 1, True, None, True),
            (IndexedBoundaryResolver(None), 1, False, 0, True),
            (IndexedBoundaryResolver(None), 1, False, None, False),
        )
        for resolver, cp_size, fused, candidate, dynamic in scenarios:
            with self.subTest(resolver=type(resolver), cp_size=cp_size, fused=fused, candidate=candidate,
                              dynamic=dynamic):
                self.batch_runtime.boundary_resolver = resolver
                self.batch_runtime.parallel_context.cp_world_size = cp_size
                ops.set_backends({"dsa_indexer": "cann" if fused else "native"})
                self.attention.candidate_source_layer_idx = candidate
                self.runtime.configure_graph_inputs(
                    CompileConfig(dynamic=dynamic),
                    model=self.attention_model, batch_runtime=self.batch_runtime,
                )
                packed = self.runtime.prepare_graph_inputs(self._inputs([0, 4, 12]))["packed_seq_params"]
                self.assertFalse(packed.graph_block_starts)

    def test_same_graph_reuses_mixed_geometry(self):
        """Compare eager and graph training when aligned capture is followed by odd boundaries."""
        torch.manual_seed(42)
        config = SimpleNamespace(hidden_size=2, head_dim=2, rms_norm_eps=1e-6)
        eager = CSA2Compressor(config, 2, apply_rope=_rope).double()
        compiled = deepcopy(eager)
        # torch_npu's foreach detection initializes the NPU even for CPU parameters.
        eager_optimizer = torch.optim.SGD(eager.parameters(), lr=0.01, foreach=False, fused=False)
        graph_optimizer = torch.optim.SGD(compiled.parameters(), lr=0.01, foreach=False, fused=False)
        compiler = GraphCompiler(
            compiled, _loss, pass_config=PassConfig(fsdp_enabled=False), dynamic=True,
        )
        self._configure_indexed(self.runtime)
        with patch.object(compiler, "compile", wraps=compiler.compile) as capture:
            for bounds in ([0, 4, 12], [0, 3, 4, 12], [0, 2, 5, 8, 9, 12], [0, 6, 12]):
                with self.subTest(bounds=bounds):
                    original = self._inputs(bounds)
                    loss = _loss(eager, original)
                    loss.backward()
                    actual, _ = compiler.forward_backward(model_inputs=self.runtime.prepare_graph_inputs(original))
                    torch.testing.assert_close(actual, loss, rtol=0, atol=0)
                    for result, reference in zip(compiled.parameters(), eager.parameters()):
                        torch.testing.assert_close(result.grad, reference.grad, rtol=0, atol=1e-12)
                    eager_optimizer.step()
                    graph_optimizer.step()
                    for result, reference in zip(compiled.parameters(), eager.parameters()):
                        torch.testing.assert_close(result, reference, rtol=0, atol=1e-12)
                    eager.zero_grad()
                    compiled.zero_grad()
            self.assertEqual(capture.call_count, 1)


def _attention(ratio, topk, indexer_loss_coeff=0.0):
    """Build one Full DSA layer that owns its compressor and Indexer."""
    config = DeepseekV4Config(  # pylint: disable=unexpected-keyword-arg
        vocab_size=32, hidden_size=16, moe_intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=1, head_dim=8, q_lora_rank=8,
        n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2,
        layer_types=["sliding_attention"], mlp_layer_types=["moe"],
        swiglu_limit=1.5, sliding_window=_ATTENTION_LENGTH, o_groups=2, o_lora_rank=4,
        index_n_heads=2, index_head_dim=4, index_topk=topk, partial_rotary_factor=0.5,
    )
    config.v41_compress_ratios = [ratio]
    config.v41_kv_source_layer_ids = [0]
    config.v41_index_source_layer_ids = [0]
    config.v41_candidate_source_layer_id = -1
    config.v41_indexer_loss_coeff = indexer_loss_coeff
    model = CompressedSparseAttention2Module(config=config, layer_idx=0).train()
    # The source attention allocates its sinks uninitialised; weight loading zeroes them.
    with torch.no_grad():
        model.sinks.zero_()
    return model


def _attention_loss(model, *, model_inputs):
    """Train the complete layer: compressor, Indexer, KL loss and reference attention."""
    hidden = model_inputs["input_ids"]
    positions = torch.arange(hidden.shape[1], dtype=hidden.dtype).view(1, -1, 1) / hidden.shape[1]
    embeddings = {"compress": (positions + 1, positions), "main": (positions + 1, positions)}
    state = SharedCompressedAttentionState()
    output, _ = model(hidden, embeddings, None, None, shared_attention_state=state,
                      packed_seq_params=model_inputs["packed_seq_params"])
    return output.float().pow(2).mean()


_requires_symbolic_cpu_linear = unittest.skipIf(
    torch.__version__.startswith(("2.10.", "2.11.", "2.12.")),
    "CPU 3D Linear specializes the symbolic query or compressed block count on PyTorch 2.10-2.12",
)


class TestGraphAttentionReplay(unittest.TestCase):
    """Replay one captured DSA layer while the complete-block count of the batch changes."""

    def _assert_gradients(self, pairs, phase, rtol, atol):
        """Check each gradient, including graph zeros for unused eager parameters."""
        for (name, result), (_, reference) in pairs:
            if reference.grad is None and result.grad is None:
                continue
            expected = reference.grad if reference.grad is not None else torch.zeros_like(reference)
            torch.testing.assert_close(
                result.grad, expected, rtol=rtol, atol=atol,
                msg=lambda message, name=name: f"{name} {phase} gradient: {message}",
            )

    def _replay(self, ratio, topk, batches, *, indexer_loss_coeff=0.0, rtol=1e-5, atol=1e-8, marked_dims=None):
        """Compare loss, gradient clipping and optimizer updates while reusing one graph."""
        torch.manual_seed(0)
        eager = _attention(ratio, topk, indexer_loss_coeff)
        compiled = deepcopy(eager)
        optimizers = [torch.optim.SGD(model.parameters(), lr=0.01, foreach=False, fused=False)
                      for model in (eager, compiled)]
        config = CompileConfig(dynamic=True)
        compiler = GraphCompiler(
            compiled, _attention_loss, pass_config=PassConfig(fsdp_enabled=False), dynamic=config.dynamic,
        )
        resolver = IndexedBoundaryResolver(eod_token_id=1)
        batch_runtime = SimpleNamespace(boundary_resolver=resolver, parallel_context=SimpleNamespace(cp_world_size=1))
        runtime = DeepseekV41Runtime(compress_ratios=[ratio])
        runtime.configure_graph_inputs(config, model=compiled, batch_runtime=batch_runtime)
        generator = torch.Generator().manual_seed(42)
        pairs = list(zip(compiled.named_parameters(), eager.named_parameters()))
        with patch.object(compiler, "compile", wraps=compiler.compile) as capture:
            for bounds in batches:
                with self.subTest(bounds=bounds):
                    length = bounds[-1]
                    tokens = torch.zeros((1, length), dtype=torch.long)
                    tokens[0, [end - 1 for end in bounds[1:-1]]] = 1
                    resolved = resolver.resolve({"input_ids": tokens})
                    self.assertEqual(resolved.tolist(), bounds)
                    inputs = {
                        "input_ids": torch.randn(1, length, 16, generator=generator) * 0.3,
                        "packed_seq_params": SharedCompressedPackedSequence(resolved, 0, length, length),
                    }
                    loss = _attention_loss(eager, model_inputs=deepcopy(inputs))
                    loss.backward()
                    if marked_dims is not None:
                        mark_dynamic(inputs["input_ids"], marked_dims)
                    actual, _ = compiler.forward_backward(
                        model_inputs=runtime.prepare_graph_inputs(inputs),
                    )
                    torch.testing.assert_close(actual, loss, rtol=rtol, atol=atol)
                    self._assert_gradients(pairs, "preclip", rtol, atol)
                    eager_norm = torch.nn.utils.clip_grad_norm_(eager.parameters(), 0.025, foreach=False)
                    graph_norm = torch.nn.utils.clip_grad_norm_(compiled.parameters(), 0.025, foreach=False)
                    torch.testing.assert_close(graph_norm, eager_norm, rtol=rtol, atol=atol)
                    self._assert_gradients(pairs, "postclip", rtol, atol)
                    for optimizer in optimizers:
                        optimizer.step()
                    for (name, result), (_, reference) in pairs:
                        torch.testing.assert_close(
                            result, reference, rtol=rtol, atol=atol,
                            msg=lambda message, name=name: f"{name} weight: {message}",
                        )
                    eager.zero_grad()
                    compiled.zero_grad()
            self.assertEqual(capture.call_count, 1)

    def test_matmul_workaround_requires_symbolic_capture(self):
        """A symbolic length outside make_fx must also use native operators."""
        lengths = []

        def probe(tensor):
            length = tensor.shape[0]
            lengths.append(length)
            self.assertFalse(needs_symbolic_matmul_workaround(8))
            affected = torch.__version__.startswith(("2.10.", "2.11.", "2.12."))
            self.assertEqual(needs_symbolic_matmul_workaround(length), affected)
            return tensor

        make_fx(probe, tracing_mode="symbolic")(torch.randn(8))
        self.assertIsInstance(lengths[0], torch.SymInt)
        self.assertFalse(needs_symbolic_matmul_workaround(lengths[0]))

    @_requires_symbolic_cpu_linear
    def test_replay_changes_query_length_and_window_width(self) -> None:
        """One joint graph handles lengths on both sides of the sliding window with Indexer KL enabled."""
        self._replay(2, 8, [[0, 64], [0, 17, 80], [0, 19, 48], [0, 15, 64]],
                     indexer_loss_coeff=0.001, marked_dims=[0, 1, 2], rtol=0, atol=0)

    @_requires_symbolic_cpu_linear
    def test_selective_sequence_replay(self) -> None:
        """Selecting the token axis also covers document metadata at new sequence lengths."""
        self._replay(2, 8, [[0, 64], [0, 17, 80], [0, 19, 48], [0, 15, 64]],
                     indexer_loss_coeff=0.001, rtol=0, atol=0,
                     marked_dims=1)

    @_requires_symbolic_cpu_linear
    def test_replay_above_topk_threshold(self):
        """Vary the compressed bank length while the selection width stays fixed."""
        self._replay(2, 8, [[0, 64], [0, 15, 64]] * 3, indexer_loss_coeff=0.001)

    @_requires_symbolic_cpu_linear
    def test_replay_crosses_topk_threshold(self):
        """Keep one graph across index_topk in both capture orders, including Indexed EOD."""
        for ratio, whole, split in ((2, [0, 64], [0, 31, 64]), (4, [0, 128], [0, 63, 128])):
            with self.subTest(ratio=ratio):
                self._replay(ratio, 32, [whole, split, whole], indexer_loss_coeff=0.001)
                self._replay(ratio, 32, [split, whole, split], indexer_loss_coeff=0.001)

    @_requires_symbolic_cpu_linear
    def test_replay_single_complete_block(self):
        """Ignore padded slots regardless of the first batch's number of blocks."""
        whole, single = [0, 64], _SINGLE_BLOCK_BOUNDS
        self._replay(8, 16, [whole, single, whole], indexer_loss_coeff=0.001)
        self._replay(8, 16, [single, whole, single], indexer_loss_coeff=0.001)
        # A lone block may start after short documents. Two real blocks must
        # still use separate pooling weights despite having the same slot count.
        late = [0, 7, 14, 21, 28, 35, 42, 49, 56, 64]
        two = [0, 8, 16, 23, 30, 37, 44, 51, 58, 64]
        self._replay(8, 16, [late, two, whole, late], indexer_loss_coeff=0.001)
        self._replay(8, 16, [_NO_BLOCK_BOUNDS, whole, single, _NO_BLOCK_BOUNDS], indexer_loss_coeff=0.001)

    def test_sequence_shorter_than_one_block(self):
        """A padded block would read beyond the entire sequence."""
        self._replay(8, 16, [[0, 4], [0, 2, 4]], indexer_loss_coeff=0.001)

    def test_graph_block_starts_reserve_two_slots(self):
        """Pad block starts below two slots and leave larger block lists unchanged."""
        runtime = DeepseekV41Runtime(compress_ratios=[2])
        batch_runtime = SimpleNamespace(
            boundary_resolver=IndexedBoundaryResolver(None), parallel_context=SimpleNamespace(cp_world_size=1),
        )
        runtime.configure_graph_inputs(CompileConfig(dynamic=True), model=_attention(2, 8, 0.0),
                                       batch_runtime=batch_runtime)
        single = [0, 2, *range(3, 13)]
        for bounds, expected in (([0, 3, 4, 12], [0, 4, 6, 8, 10]), (single, [0, 0]), (list(range(13)), [0, 0])):
            with self.subTest(bounds=bounds):
                packed = runtime.prepare_graph_inputs({
                    "input_ids": torch.zeros(1, 12, 2),
                    "packed_seq_params": SharedCompressedPackedSequence(torch.tensor(bounds), 0, 12, 12),
                })["packed_seq_params"]
                self.assertEqual(packed.graph_block_starts["2"].tolist(), expected)
