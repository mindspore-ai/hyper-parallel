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
"""Dynamic-static unified packing and DSA compression graph regressions."""

import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch
from types import MethodType, SimpleNamespace

import torch
from torch import nn
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_flatten, tree_unflatten

from hyper_parallel.compile.tracer.graph_tracer import trace_model_graph, run_traced_graph
from hyper_parallel.components.ops import DsaQueryLayout, dsa_indexer
from hyper_parallel.components.ops.impl.dsa import sparse_attention
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressor import CSA2Compressor
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.cp_compressed_sparse_attention2 import (
    CPCompressedSparseAttention2,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence,
)
from hyper_parallel.distributed.context_parallel import compressed_document
from hyper_parallel.distributed.context_parallel.batch_plan import CPBatchPlanConfig, prepare_cp_batch
from hyper_parallel.models.deepseek_v41.data.processor import DeepseekV41Runtime
from hyper_parallel.components.losses.aux_loss import sequence_load_balancing_loss
from hyper_parallel.core.fully_shard.hsdp_scheduler import HSDPSchedulerV2
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.runtime.model_integration import DisabledModelIntegrationSession


def _inputs(
        boundaries: list[int], *, graph: bool = True, dynamic_sequence: bool = False,
        compress_ratios: tuple[int, ...] = (),
        cp_rank: int = 0, cp_size: int = 1,
) -> dict:
    """Build metadata using the standard adapter, optionally with compression."""
    length = boundaries[-1] // cp_size
    ids = torch.arange(cp_rank * length, (cp_rank + 1) * length).unsqueeze(0)
    runtime = DeepseekV41Runtime(
        include_position_ids=False, include_image_sequence_start=False,
        compress_ratios=compress_ratios,
    )
    result = runtime.build(
        batch={"input_ids": ids, "cu_seq_lens": torch.tensor(boundaries, dtype=torch.int32)},
        parallel_context=SimpleNamespace(tp_rank=0, tp_world_size=1, cp_rank=cp_rank, cp_world_size=cp_size),
    )
    if dynamic_sequence:
        torch._dynamo.mark_dynamic(ids, 1)
    inputs = {"input_ids": ids, **result}
    return runtime.prepare_graph_inputs(inputs) if graph else inputs


class _PackingModel(nn.Module):
    """Consume only packing metadata, preserving a real parameter-gradient path."""

    def __init__(self) -> None:
        """Initialize a deterministic scalar parameter."""
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5))

    def forward(
            self, input_ids: torch.Tensor, packed_seq_params: object, use_cache: bool = False,
    ) -> torch.Tensor:
        """Read prepared geometry without any compression or indexing operations."""
        del use_cache
        packed = packed_seq_params.prepare(input_ids.device, (0,))
        document_ids, _ = packed.router_metadata(input_ids.device)
        values = (input_ids.float() + packed.local_segment_starts(input_ids.device)
                  + packed.local_positions(input_ids.device) + document_ids
                  + packed.segment_start_mask(input_ids.device))
        return (values * self.weight).square().mean()


class _RouterPackingModel(nn.Module):
    """Expose the router's row count alongside its real auxiliary gradient."""

    def __init__(self, include_capacity: bool = True) -> None:
        super().__init__()
        self.include_capacity = include_capacity
        self.scores = nn.Parameter(torch.arange(1, 33, dtype=torch.float32).view(8, 4))

    def forward(self, input_ids: torch.Tensor, packed_seq_params: object, use_cache: bool = False) -> torch.Tensor:
        """Consume the same local token IDs and global count as the V4.1 gate."""
        del use_cache
        packed = packed_seq_params.prepare(input_ids.device, (1, 2))
        ids, count = packed.router_metadata(input_ids.device)
        experts = self.scores.topk(2, dim=-1).indices
        loss = sequence_load_balancing_loss(self.scores, experts, ids.flatten(), count)
        return loss + count if self.include_capacity else loss


class _CompressionPackingModel(nn.Module):
    """Consume compressed-key metadata exactly as attention layers do."""

    def __init__(self, compress_ratio: int) -> None:
        """Keep the consumed ratio and one deterministic parameter."""
        super().__init__()
        self.compress_ratio = compress_ratio
        self.weight = nn.Parameter(torch.tensor(0.25))

    def forward(
            self, input_ids: torch.Tensor, packed_seq_params: object, use_cache: bool = False,
    ) -> torch.Tensor:
        """Read per-token minima and causal bounds shared by eager and graph."""
        del use_cache
        packed = packed_seq_params.prepare(input_ids.device, (self.compress_ratio,))
        minima = packed.minimum_key_indices(input_ids.device, self.compress_ratio)
        upper = packed.causal_key_upper_bounds(input_ids.device, self.compress_ratio)
        values = (minima + upper + input_ids.long()).float()
        return (values * self.weight).square().mean()


class _SplitBankModel(nn.Module):
    """Simulate two CP owners on CPU, keeping the boundary row in autograd."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, 10, 4))

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        """Use global slices as the transport oracle for a 5+5 split."""
        projected = rows * self.weight
        banks = []
        for rank in range(2):
            plan = compressed_document.document_compression_plan((0, 10), 2, 5, 2, rank)
            complete = projected[:, plan.route.global_start:(rank + 1) * 5]
            banks.append(CSA2Compressor.pool(complete, plan))

        def gather(padded: torch.Tensor, dim: int) -> SimpleNamespace:
            return SimpleNamespace(wait=lambda: torch.cat((padded, banks[1]), dim))

        bank = compressed_document.launch_compressed_bank(banks[0], (2, 3), gather).wait()
        return bank.square().sum()


def _train_fn(model: nn.Module, model_inputs: dict) -> tuple:
    """Use the graph compiler's production training protocol."""
    return model(**model_inputs), {}


class TestPackingOnlyGraph(unittest.TestCase):
    """Exercise changing lengths and documents with no compression/indexing modules."""

    def test_trainer_converts_packing_only_for_graph_execution(self) -> None:
        """The production dispatch invokes model-owned conversion only in graph mode."""
        for graph in (False, True):
            with self.subTest(graph=graph):
                runtime = DeepseekV41Runtime(include_position_ids=False, include_image_sequence_start=False)
                inputs = _inputs([0, 3, 8], graph=False)
                trainer = BaseTrainer.__new__(BaseTrainer)
                trainer.config = SimpleNamespace(training=SimpleNamespace(empty_cache_before_backward=False))
                trainer.device, trainer.state, trainer.mesh = torch.device("cpu"), None, None
                trainer.current_token_counts, trainer.step_token_counts = {}, {}
                trainer.model_fwd_context, trainer.model_bwd_context = nullcontext(), nullcontext()
                trainer.model_integration = DisabledModelIntegrationSession()
                trainer.model = _PackingModel()
                trainer.preforward = lambda batch: batch
                trainer.postforward = lambda output, labels, **kwargs: (output, {})
                trainer.get_batch = SimpleNamespace(runtime_input_adapter=runtime)
                trainer.graph_compiler = Mock() if graph else None
                if graph:
                    trainer.graph_compiler.forward_backward.return_value = (torch.tensor(1.), {})
                with patch.object(runtime, "prepare_graph_inputs", wraps=runtime.prepare_graph_inputs) as prepare:
                    trainer.forward_backward_step(inputs, loss_inputs={})
                if graph:
                    prepare.assert_called_once()
                    converted = trainer.graph_compiler.forward_backward.call_args.kwargs["model_inputs"]
                    self.assertIsNot(converted["packed_seq_params"], inputs["packed_seq_params"])
                else:
                    prepare.assert_not_called()
                torch.testing.assert_close(inputs["packed_seq_params"].cu_seq_lens,
                                           torch.tensor([0, 3, 8], dtype=torch.int32))

    def test_eager_fsdp_hook_preserves_compression_boundaries(self) -> None:
        """Real FSDP autograd input wrapping retains eager compression geometry."""
        for boundaries in ([0, 4, 8], [0, 3, 8]):
            with self.subTest(boundaries=boundaries):
                inputs = _inputs(boundaries, graph=False)
                packed = inputs["packed_seq_params"]
                hidden = torch.ones(1, boundaries[-1], 2, requires_grad=True)
                _, kwargs = HSDPSchedulerV2._register_post_backward_hook(
                    SimpleNamespace(), (hidden,), {"packed_seq_params": packed},
                )
                self.assertIs(kwargs["packed_seq_params"], packed)
                restored = kwargs["packed_seq_params"].prepare(torch.device("cpu"), (2,))
                torch.testing.assert_close(restored.cu_seq_lens, torch.tensor(boundaries, dtype=torch.int32))
                torch.testing.assert_close(restored.minimum_key_indices(torch.device("cpu"), 2),
                                           packed.prepare(torch.device("cpu"), (2,)).minimum_key_indices(
                                               torch.device("cpu"), 2))

    def test_graph_preparation_does_not_mutate_eager_inputs(self) -> None:
        """Preparing graph inputs leaves the source usable by eager compression."""
        source = _inputs([0, 3, 8], graph=False)
        runtime = DeepseekV41Runtime(
            include_position_ids=False, include_image_sequence_start=False,
        )
        prepared = runtime.prepare_graph_inputs(source)
        self.assertIsNot(prepared["packed_seq_params"], source["packed_seq_params"])
        leaves, spec = tree_flatten(source["packed_seq_params"])
        eager = tree_unflatten(leaves, spec).prepare(torch.device("cpu"), (2,))
        torch.testing.assert_close(eager.cu_seq_lens, torch.tensor([0, 3, 8], dtype=torch.int32))
        leaves, spec = tree_flatten(prepared["packed_seq_params"])
        graph = tree_unflatten(leaves, spec)
        self.assertEqual(graph.cu_seq_lens.numel(), 0)
        self.assertFalse(hasattr(prepared["packed_seq_params"].cu_seq_lens, "_dynamo_dynamic_indices"))
        self.assertFalse(hasattr(source["packed_seq_params"].cu_seq_lens, "_dynamo_dynamic_indices"))
        with self.assertRaisesRegex(ValueError, "no compressed-key metadata for ratio 2"):
            graph.prepare(torch.device("cpu"), (2,))

    def test_symbolic_joint_graph_replays_lengths_boundaries_and_gradients(self) -> None:
        """Reuse one guarded graph across odd/even lengths and different document counts."""
        model = _PackingModel()
        initial = _inputs([0, 4, 8], dynamic_sequence=True)
        graph = trace_model_graph(model, _train_fn, {"model_inputs": initial}, dynamic=True)
        for boundaries in ([0, 3, 8], [0, 1, 3, 8], [0, 3, 10], [0, 3, 7], [0, 7]):
            with self.subTest(boundaries=boundaries):
                current = _inputs(boundaries)
                values = []
                for doc, (begin, end) in enumerate(zip(boundaries, boundaries[1:])):
                    values.extend(2 * position + begin + doc + int(position == begin)
                                  for position in range(begin, end))
                expected = (torch.tensor(values).float() * model.weight).square().mean()
                gradient = torch.autograd.grad(expected, model.weight)[0]
                loss, gradients, _ = run_traced_graph(graph, model, {"model_inputs": current})
                torch.testing.assert_close(loss, expected.detach())
                torch.testing.assert_close(gradients[0], gradient)

    def test_pytree_schema_does_not_depend_on_compression_or_length(self) -> None:
        """Packing metadata is a Tensor-only schema even without compressed blocks."""
        first, spec = tree_flatten(_inputs([0, 4, 8])["packed_seq_params"])
        second, updated = tree_flatten(_inputs([0, 3, 10])["packed_seq_params"])
        self.assertEqual(spec, updated)
        self.assertTrue(all(isinstance(value, torch.Tensor) for value in first + second))

    def test_router_capacity_preserves_original_document_loss_and_gradients(self) -> None:
        """Unused CP1 rows do not affect the per-document mean or gradients."""
        packed = _inputs([0, 3, 8])["packed_seq_params"]
        leaves, spec = tree_flatten(packed)
        restored = tree_unflatten(leaves, spec)
        actual_ids, capacity = restored.router_metadata(torch.device("cpu"))
        ids, count = packed.router_metadata(torch.device("cpu"))
        self.assertEqual(count, 2)
        self.assertEqual(capacity, 8)
        self.assertTrue(packed._use_prepared_packing_inputs)
        self.assertFalse(packed._restored_from_packing_tensors)
        self.assertTrue(restored._use_prepared_packing_inputs)
        self.assertTrue(restored._restored_from_packing_tensors)
        torch.testing.assert_close(ids, actual_ids)
        scores = torch.rand(8, 4, requires_grad=True)
        experts = scores.topk(2, -1).indices
        actual = sequence_load_balancing_loss(scores, experts, actual_ids.flatten(), capacity)
        expected = sequence_load_balancing_loss(scores, experts, ids.flatten(), count)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, scores, retain_graph=True)[0],
                                   torch.autograd.grad(expected, scores)[0])

    def test_cp1_static_graph_replays_different_document_counts(self) -> None:
        """CP1 must keep the variable-length boundaries out of the static input schema."""
        model = _RouterPackingModel(include_capacity=False)
        first = _inputs([0, 8], compress_ratios=(1, 2))
        graph = trace_model_graph(model, _train_fn, {"model_inputs": first}, dynamic=False)
        self.assertIsNone(graph.input_guards.shape_env)
        for boundaries in ([0, 8], [0, 2, 6, 8], [0, 4, 8]):
            inputs = _inputs(boundaries, compress_ratios=(1, 2))
            loss, gradients, _ = run_traced_graph(graph, model, {"model_inputs": inputs})
            expected = model(**_inputs(boundaries, graph=False, compress_ratios=(1, 2)))
            gradient = torch.autograd.grad(expected, model.scores)[0]
            torch.testing.assert_close(loss, expected.detach(), rtol=0, atol=0)
            torch.testing.assert_close(gradients[0], gradient, rtol=0, atol=0)

    def test_router_joint_graph_reuses_single_and_multi_document_batches(self) -> None:
        """Both trace orders must handle changing global counts with static local tokens."""
        options = {"cp_size": 4, "cp_rank": 2, "compress_ratios": (1, 2)}
        batches = ([0, 32], [0, 6, 22, 32], [0, 16, 32], list(range(0, 33, 2)))
        for first in batches[:2]:
            model = _RouterPackingModel()
            graph = trace_model_graph(
                model, _train_fn, {"model_inputs": _inputs(first, **options)}, dynamic=True,
            )
            for boundaries in batches:
                with self.subTest(first=first, boundaries=boundaries):
                    eager = model(**_inputs(boundaries, graph=False, **options))
                    expected = torch.autograd.grad(eager, model.scores)[0]
                    loss, gradients, _ = run_traced_graph(
                        graph, model, {"model_inputs": _inputs(boundaries, **options)},
                    )
                    torch.testing.assert_close(loss, eager.detach(), rtol=0, atol=0)
                    torch.testing.assert_close(gradients[0], expected, rtol=0, atol=0)

    def test_invalid_boundaries_are_rejected_before_capture(self) -> None:
        """The ordinary runtime still owns validation for every real batch."""
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            _inputs([0, 9, 8])

    def test_boundary_mutation_invalidates_owned_snapshot(self) -> None:
        """Caller mutation creates fresh metadata while existing snapshots stay unchanged."""
        packed = _inputs([0, 4, 8])["packed_seq_params"]
        before = packed.local_segment_starts(torch.device("cpu")).clone()
        packed.cu_seq_lens[1] = 2
        updated = packed.prepare(torch.device("cpu"), (0,))
        torch.testing.assert_close(updated.local_segment_starts(torch.device("cpu")),
                                   torch.tensor([[0, 0, 2, 2, 2, 2, 2, 2]]))
        torch.testing.assert_close(before, torch.tensor([[0, 0, 0, 0, 4, 4, 4, 4]]))


class TestCompressionGraphInputs(unittest.TestCase):
    """Graph packing metadata carries compressed-key geometry for DSA layers."""

    def test_preparation_shares_document_lookup(self) -> None:
        """One owned snapshot shares document IDs across all compression ratios."""
        packed = SharedCompressedPackedSequence(torch.tensor([0, 4, 12, 16]), 8, 8, 16)
        device = torch.device("cpu")
        with patch.object(torch, "bucketize", wraps=torch.bucketize) as lookup:
            prepared = packed.prepare(device, (1, 2, 4))
            prepared.prepare_graph_packing_geometry(device)
            prepared.prepare(device, (1, 2, 4))
        self.assertEqual(lookup.call_count, 1)
        self.assertEqual(prepared.local_segment_starts(device).tolist(), [[4] * 4 + [12] * 4])
        self.assertEqual(prepared.router_metadata(device)[0].tolist(), [[1] * 4 + [2] * 4])

    def test_unprepared_geometry_observes_boundary_mutation(self) -> None:
        """Only owned snapshots may reuse host boundaries across calls."""
        packed = SharedCompressedPackedSequence(torch.tensor([0, 4, 8]), 4, 4, 8)
        device = torch.device("cpu")
        self.assertEqual(packed.local_segment_starts(device).tolist(), [[4, 4, 4, 4]])
        packed.cu_seq_lens[1] = 6
        self.assertEqual(packed.local_segment_starts(device).tolist(), [[0, 0, 6, 6]])

    def test_graph_geometry_rejects_invalid_cp_intervals(self) -> None:
        """Invalid CP ranks cannot become static pytree context, even with cached masks."""
        for start, length, total in ((-4, 4, 8), (8, 4, 8), (0, 0, 8), (0, 4, 0), (2, 4, 8)):
            with self.subTest(start=start, length=length, total=total):
                packed = SharedCompressedPackedSequence(torch.tensor([0, 8]), start, length, total)
                with self.assertRaisesRegex(ValueError, "equal contiguous CP query shards"):
                    packed.prepare_graph_packing_geometry(torch.device("cpu"))

    def test_all_cp_ranks_match_independent_document_oracle(self) -> None:
        """CP2/4/8 preserve global IDs, starts and compressed bounds on every rank."""
        device = torch.device("cpu")
        for cp_size in (2, 4, 8):
            for rank in range(cp_size):
                for boundaries in ([0, 32], [0, 6, 22, 32], list(range(0, 33, 2))):
                    with self.subTest(cp_size=cp_size, rank=rank, boundaries=boundaries):
                        inputs = _inputs(boundaries, cp_size=cp_size, cp_rank=rank, compress_ratios=(1, 2))
                        leaves, spec = tree_flatten(inputs["packed_seq_params"])
                        packed = tree_unflatten(leaves, spec)
                        positions = list(range(rank * (32 // cp_size), (rank + 1) * (32 // cp_size)))
                        ids = [sum(boundary <= position for boundary in boundaries[1:]) for position in positions]
                        starts = [boundaries[index] for index in ids]
                        self.assertEqual(packed.local_positions(device).tolist(), [positions])
                        self.assertEqual(packed.compressed_key_length(2), 16)
                        self.assertEqual(packed.router_metadata(device)[0].tolist(), [ids])
                        self.assertEqual(packed.router_metadata(device)[1], len(boundaries) - 1)
                        self.assertEqual(packed.local_segment_starts(device).tolist(), [starts])
                        self.assertEqual(packed.segment_start_mask(device).tolist(),
                                         [[position == start for position, start in zip(positions, starts)]])
                        for ratio in (1, 2):
                            minima = [sum((end - start) // ratio for start, end in
                                          zip(boundaries[:index], boundaries[1:index + 1])) for index in ids]
                            upper = [base + (position - start + 1) // ratio
                                     for base, position, start in zip(minima, positions, starts)]
                            self.assertEqual(packed.minimum_key_indices(device, ratio).tolist(), [minima])
                            self.assertEqual(packed.causal_key_upper_bounds(device, ratio).tolist(), [upper])

    def test_cp_joint_graph_replays_document_changes(self) -> None:
        """Replay changed boundaries and lengths without mutating the captured batch."""
        for rank in range(2):
            options = {"compress_ratios": (1, 2), "cp_rank": rank, "cp_size": 2}
            model = _CompressionPackingModel(2)
            captured = _inputs([0, 6, 8], dynamic_sequence=True, **options)
            leaves, _ = tree_flatten(captured["packed_seq_params"])
            saved = [value.clone() for value in leaves]
            graph = trace_model_graph(model, _train_fn, {"model_inputs": captured}, dynamic=True)
            for boundaries in ([0, 8], [0, 2, 4, 6, 8], [0, 6, 12]):
                with self.subTest(rank=rank, boundaries=boundaries):
                    eager = model(**_inputs(boundaries, graph=False, **options))
                    gradient = torch.autograd.grad(eager, model.weight)[0]
                    loss, gradients, _ = run_traced_graph(
                        graph, model, {"model_inputs": _inputs(boundaries, **options)},
                    )
                    torch.testing.assert_close(loss, eager.detach(), rtol=0, atol=0)
                    torch.testing.assert_close(gradients[0], gradient, rtol=0, atol=0)
            torch.testing.assert_close(leaves, saved, rtol=0, atol=0)

    def test_cp_halo_matches_compact_eager_attention(self) -> None:
        """Fixed graph transport must preserve the eager KV rows, indices and gradients."""
        torch.manual_seed(0)
        query = torch.randn(1, 2, 32, 64, dtype=torch.bfloat16, requires_grad=True)
        bank = torch.randn(1, 1, 64, 64, dtype=torch.bfloat16, requires_grad=True)
        sinks = torch.randn(2, requires_grad=True)
        module = Mock(cp_context=SimpleNamespace(size=2, rank=1), main_kv_comm="all_gather",
                      indexer_load_balance="none", index_k_comm="all_gather", sliding_window=8,
                      compress_ratio=0, is_index_source=False)
        module._attention_routes = MethodType(  # pylint: disable=protected-access
            CPCompressedSparseAttention2._attention_routes, module,  # pylint: disable=protected-access
        )
        module.prepare_compression.return_value = (None, None)
        module.compress_key_value.return_value = (None, None)
        module._project_query.return_value = (None, query)  # pylint: disable=protected-access
        for boundaries, prefix in (([0, 16, 32, 48, 64], 0), ([0, 31, 64], 1), ([0, 28, 64], 4), ([0, 64], 7)):
            with self.subTest(boundaries=boundaries):
                results = []
                for graph in (False, True):
                    inputs = _inputs(boundaries, cp_rank=1, cp_size=2, graph=graph)
                    packed = inputs["packed_seq_params"]
                    if graph:
                        packed = tree_unflatten(*tree_flatten(packed))
                    pending = CPCompressedSparseAttention2.prepare_attention_inputs(
                        module, inputs["input_ids"], {"main": (None, None)}, None,
                        SimpleNamespace(packed=packed, global_length=64, batch_plan=None),
                    )
                    route = module.exchange_raw.call_args.args[2]
                    self.assertEqual(sum(route.output_splits), 7 if graph else prefix)
                    self.assertEqual(route.needs_exchange, graph or prefix > 0)
                    pending.raw_handle.wait.return_value = bank[:, :, route.global_start:route.global_end]
                    received = CPCompressedSparseAttention2.exchange_attention(module, pending, None)
                    layout = DsaQueryLayout(query_offset=32, segment_starts=packed.local_segment_starts(bank.device))
                    with patch.object(sparse_attention, "reference_sparse_attention",
                                      wraps=sparse_attention.reference_sparse_attention) as attention:
                        output = sparse_attention.native_deepseek_sparse_attention(
                            query, received.key_value, None, None, sinks, scale=0.125, window=8,
                            layout=layout, global_sequence_length=64, raw_key_offset=received.raw_key_offset,
                        )
                    values, indices = attention.call_args.args[1:3]
                    torch.testing.assert_close(values, bank[:, :, 32 - prefix:], rtol=0, atol=0)
                    self.assertEqual(indices[0, 0].tolist(), [-1] * (7 - prefix) + list(range(prefix + 1)))
                    grads = torch.autograd.grad(output.float().square().sum(), (query, bank, sinks))
                    results.append((indices, output, grads))
                torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)

    def test_cp_compression_reuses_batch_plan(self) -> None:
        """Reuse the prepared plan and skip incomplete document tails on rank zero."""
        context = SimpleNamespace(size=2, rank=0)
        module = SimpleNamespace(is_kv_source=True, compress_ratio=2, cp_context=context)
        batch = prepare_cp_batch((3, 1, 4), CPBatchPlanConfig(size=2, rank=0, ratios=(2,)))
        packed = SharedCompressedPackedSequence(torch.tensor([0, 3, 4, 8]), 0, 4, 8)
        document = SimpleNamespace(packed=packed, global_length=8, batch_plan=Mock(wraps=batch))
        cos = torch.arange(4).view(1, 4, 1)

        plan, positions = CPCompressedSparseAttention2.prepare_compression(
            module, document, {"compress": (cos, -cos)}, cos.device,
        )
        document.batch_plan.for_ratio.assert_called_once_with(2)
        self.assertIs(plan, batch.for_ratio(2).compression)
        torch.testing.assert_close(positions, (cos[:, :1], -cos[:, :1]))

    def test_cp_symbolic_split_blocks_preserve_rope(self) -> None:
        """Replay rank one's split block with different odd shard lengths and its peer's last row."""
        context = SimpleNamespace(size=2, rank=1, mesh=Mock())
        module = SimpleNamespace(is_kv_source=True, compress_ratio=2, cp_context=context)

        def inputs(length):
            packed = _inputs([0, 2 * length], cp_size=2, cp_rank=1, compress_ratios=(2,))["packed_seq_params"]
            cos = torch.arange(length - 1, 2 * length).view(1, -1, 1)
            return tree_flatten(packed), torch.cat((cos, -cos), dim=-1)

        (leaves, spec), example = inputs(5)

        def compress(tensors, tables):
            packed = tree_unflatten(tensors, spec)
            document = SimpleNamespace(packed=packed, global_length=packed.global_sequence_length, batch_plan=None)
            embeddings = {"compress": tables[:, 1:].chunk(2, dim=-1)}
            with patch.object(compressed_document.funcol, "all_to_all_single_autograd",
                              return_value=tables[:, :1].transpose(0, 1)):
                _, positions = CPCompressedSparseAttention2.prepare_compression(
                    module, document, embeddings, tables.device,
                )
            return torch.cat(positions, dim=-1)

        with patch.object(compressed_document, "_is_tracing_or_compiling", return_value=True):
            traced = make_fx(compress, tracing_mode="symbolic")(leaves, example)
        for length in (5, 7, 9):
            (tensors, _), tables = inputs(length)
            torch.testing.assert_close(traced(tensors, tables), tables[:, ::2])

    def test_cp_split_blocks_preserve_rope_and_ownership(self) -> None:
        """Only complete global blocks contribute keys, even for empty local banks."""
        for size, length in ((2, 5), (4, 5), (8, 1)):
            total = length * size
            for rank in range(size):
                start = rank * length
                options = {"cp_size": size, "cp_rank": rank, "compress_ratios": (2,)}
                context = SimpleNamespace(size=size, rank=rank, mesh=Mock())
                module = SimpleNamespace(is_kv_source=True, compress_ratio=2, cp_context=context)
                for boundaries in ([0, total], [0, 6, total]):
                    with self.subTest(size=size, rank=rank, boundaries=boundaries):
                        packed = _inputs(boundaries, **options)["packed_seq_params"]
                        packed = tree_unflatten(*tree_flatten(packed))
                        document = SimpleNamespace(packed=packed, global_length=total, batch_plan=None)
                        cos = torch.arange(total).view(1, total, 1)
                        tables = torch.cat((cos, -cos), dim=-1)
                        embeddings = {"compress": tables[:, start:start + length].chunk(2, dim=-1)}
                        prefix = tables[:, start - start % 2:start].transpose(0, 1)
                        with patch.object(compressed_document, "_is_tracing_or_compiling", return_value=True), \
                                patch.object(compressed_document.funcol, "all_to_all_single_autograd",
                                             return_value=prefix) as exchange, \
                                patch.object(compressed_document.funcol, "wait_tensor") as wait:
                            plan, positions = CPCompressedSparseAttention2.prepare_compression(
                                module, document, embeddings, cos.device,
                            )
                        wait.assert_not_called()
                        send, receives, sends, _ = exchange.call_args.args
                        self.assertEqual(receives, [int(rank % 2 and peer == rank - 1) for peer in range(size)])
                        self.assertEqual(sends, [int(rank % 2 == 0 and peer == rank + 1) for peer in range(size)])
                        end = start + length
                        torch.testing.assert_close(send, tables[:, end - end % 2:end].transpose(0, 1))
                        self.assertEqual(plan.counts, (length // 2, length // 2 + 1) * (size // 2))
                        torch.testing.assert_close(torch.cat(positions, -1), tables[:, start // 2 * 2:end // 2 * 2:2])

    def test_cp_split_pool_and_compact_bank_gradients(self) -> None:
        """Trace twice with warm eager caches and compare every row gradient to global pooling."""
        model = _SplitBankModel()
        rows = torch.arange(40, dtype=torch.float32).reshape(1, 10, 4)
        model(rows)
        inputs = {"model_inputs": {"rows": rows}}
        for _ in range(2):
            graph = trace_model_graph(model, _train_fn, inputs, dynamic=True)
            for batch in (rows, rows.flip(1)):
                values, scores = (batch * model.weight).reshape(1, 5, 2, 4).chunk(2, dim=-1)
                expected = (values * scores.softmax(2)).sum(2).square().sum()
                gradient = torch.autograd.grad(expected, model.weight)[0]
                loss, gradients, _ = run_traced_graph(graph, model, {"model_inputs": {"rows": batch}})
                torch.testing.assert_close(loss, expected.detach(), rtol=0, atol=0)
                torch.testing.assert_close(gradients[0], gradient, rtol=0, atol=0)

    def test_graph_metadata_matches_eager_compressed_keys(self) -> None:
        """Restored graph inputs reproduce eager minima and causal bounds exactly."""
        device = torch.device("cpu")
        # Ratio 1 carries no alignment contract, so natural lengths replay too.
        cases = [([0, 3, 8], 1), ([0, 1, 3, 8], 1), ([0, 7], 1), ([0, 3, 10], 1)]
        # Ratio 2 requires the data-side per-document alignment the collate pads.
        cases += [([0, 4, 8], 2), ([0, 2, 4, 8], 2), ([0, 8], 2), ([0, 6, 10], 2)]
        for boundaries, ratio in cases:
            with self.subTest(boundaries=boundaries, ratio=ratio):
                eager = _inputs(boundaries, graph=False)["packed_seq_params"]
                prepared = eager.prepare(device, (ratio,))
                graph = _inputs(boundaries, compress_ratios=(1, ratio))["packed_seq_params"]
                torch.testing.assert_close(
                    graph.minimum_key_indices(device, ratio),
                    prepared.minimum_key_indices(device, ratio),
                )
                torch.testing.assert_close(
                    graph.causal_key_upper_bounds(device, ratio),
                    prepared.causal_key_upper_bounds(device, ratio),
                )

    def test_causal_bounds_reproduce_segment_math_including_misaligned_docs(self) -> None:
        """The shared tensor bound equals the legacy Python segment derivation."""
        device = torch.device("cpu")
        for boundaries in ([0, 3, 8], [0, 1, 4, 9], [0, 2, 7, 8]):
            for ratio in (2, 3):
                with self.subTest(boundaries=boundaries, ratio=ratio):
                    packed = _inputs(boundaries, graph=False)["packed_seq_params"]
                    prepared = packed.prepare(device, (ratio,))
                    query = torch.zeros(1, boundaries[-1], 1, 4)
                    minima = prepared.minimum_key_indices(device, ratio)
                    segment_upper, lower = DsaQueryLayout(
                        compress_ratio=ratio, segments=prepared.indexer_segments(ratio), minimum_key_indices=minima,
                    ).compressed_bounds(query)
                    tensor_upper, tensor_lower = DsaQueryLayout(
                        compress_ratio=ratio, causal_upper=prepared.causal_key_upper_bounds(device, ratio),
                        minimum_key_indices=minima,
                    ).compressed_bounds(query)
                    self.assertEqual(tensor_upper.ndim, 2)
                    torch.testing.assert_close(tensor_upper.long(), segment_upper.long())
                    torch.testing.assert_close(tensor_lower, lower)

    def test_graph_boundary_rejects_misaligned_documents(self) -> None:
        """Compression capture refuses boundaries that cross a complete block."""
        with self.assertRaisesRegex(ValueError, "multiple of 2"):
            _inputs([0, 3, 8], compress_ratios=(1, 2))
        with self.assertRaisesRegex(ValueError, "multiple of 2"):
            _inputs([0, 3, 10], cp_size=2, compress_ratios=(1, 2))
        # Even boundaries pass and restore one alignment fact for in-graph checks.
        leaves, spec = tree_flatten(_inputs([0, 4, 8], compress_ratios=(1, 2))["packed_seq_params"])
        restored = tree_unflatten(leaves, spec)
        self.assertTrue(restored._restored_from_packing_tensors)  # pylint: disable=protected-access
        self.assertTrue(restored.is_compression_aligned(2))
        self.assertTrue(restored.is_compression_aligned(1))

    def test_restored_inputs_keep_graph_only_semantics(self) -> None:
        """Restored inputs answer alignment, bank length and plan questions tensor-side."""
        leaves, spec = tree_flatten(_inputs([0, 4, 8], compress_ratios=(1, 2))["packed_seq_params"])
        restored = tree_unflatten(leaves, spec)
        self.assertEqual(restored.block_plan(2), None)
        self.assertEqual(restored.compressed_key_length(2), 4)
        self.assertEqual(restored.compressed_key_length(1), 8)
        self.assertEqual(restored.compressed_key_length(0), 8)
        self.assertEqual(restored.raw_document_starts(), ())
        with self.assertRaisesRegex(NotImplementedError, "Python document segments"):
            restored.indexer_segments(2)

    def test_compression_schema_is_stable_across_batches(self) -> None:
        """Adding compressed-key metadata keeps one pytree schema for every batch."""
        first, spec = tree_flatten(_inputs([0, 4, 8], compress_ratios=(1, 2))["packed_seq_params"])
        second, updated = tree_flatten(_inputs([0, 2, 4, 8], compress_ratios=(1, 2))["packed_seq_params"])
        self.assertEqual(spec, updated)
        self.assertTrue(all(isinstance(value, torch.Tensor) for value in first + second))

    def test_symbolic_graph_replays_compressed_keys_across_batches(self) -> None:
        """One guarded graph serves every document count and length with DSA metadata."""
        model = _CompressionPackingModel(compress_ratio=2)
        initial = _inputs([0, 4, 8], compress_ratios=(1, 2), dynamic_sequence=True)
        graph = trace_model_graph(model, _train_fn, {"model_inputs": initial}, dynamic=True)
        for boundaries in ([0, 2, 4, 8], [0, 4, 8], [0, 8], [0, 6, 10]):
            with self.subTest(boundaries=boundaries):
                current = _inputs(boundaries, compress_ratios=(1, 2))
                eager_packed = _inputs(boundaries, graph=False, compress_ratios=(1, 2))["packed_seq_params"]
                device = torch.device("cpu")
                prepared = eager_packed.prepare(device, (2,))
                ids = current["input_ids"]
                values = (prepared.minimum_key_indices(device, 2)
                          + prepared.causal_key_upper_bounds(device, 2) + ids.long()).float()
                expected = (values * model.weight).square().mean()
                gradient = torch.autograd.grad(expected, model.weight)[0]
                loss, gradients, _ = run_traced_graph(graph, model, {"model_inputs": current})
                torch.testing.assert_close(loss, expected.detach())
                torch.testing.assert_close(gradients[0], gradient)

    def test_topk_multichunk_slices_bounds_along_queries(self) -> None:
        """Chunked reference selection stays query-aligned when S exceeds the chunk."""
        device = torch.device("cpu")
        torch.manual_seed(7)
        # Reviewer regression shape: two 256-token documents, default chunk 256,
        # plus a ragged chunk tail; the packed tensor bound must match segments.
        boundaries = [0, 256, 512]
        packed = _inputs(boundaries, graph=False)["packed_seq_params"]
        prepared = packed.prepare(device, (2,))
        query = torch.randn(1, 512, 2, 8)
        key = torch.randn(1, 256, 8)
        weights = torch.rand(1, 512, 2)
        shared = {
            "compress_ratio": 2,
            "minimum_key_indices": prepared.minimum_key_indices(device, 2),
        }
        for chunk in (256, 100):
            with self.subTest(chunk=chunk):
                from_segments = dsa_indexer(
                    query, key, weights, layout=DsaQueryLayout(segments=prepared.indexer_segments(2), **shared),
                    query_chunk_size=chunk, sparse_count=3,
                )
                from_tensors = dsa_indexer(
                    query, key, weights,
                    layout=DsaQueryLayout(causal_upper=prepared.causal_key_upper_bounds(device, 2), **shared),
                    query_chunk_size=chunk, sparse_count=3,
                )
                self.assertEqual(tuple(from_tensors.shape), (1, 512, 3))
                torch.testing.assert_close(from_tensors, from_segments)
        # Multi-document, multi-chunk tail on a tiny sequence.
        small = _inputs([0, 4, 8], graph=False)["packed_seq_params"].prepare(device, (2,))
        small_shared = {
            "compress_ratio": 2,
            "minimum_key_indices": small.minimum_key_indices(device, 2),
        }
        small_query = torch.randn(1, 8, 1, 4)
        small_key = torch.ones(1, 4, 4)
        small_weights = torch.ones(1, 8, 1)
        from_segments = dsa_indexer(
            small_query, small_key, small_weights,
            layout=DsaQueryLayout(segments=small.indexer_segments(2), **small_shared),
            query_chunk_size=3, sparse_count=2,
        )
        from_tensors = dsa_indexer(
            small_query, small_key, small_weights,
            layout=DsaQueryLayout(causal_upper=small.causal_key_upper_bounds(device, 2), **small_shared),
            query_chunk_size=3, sparse_count=2,
        )
        torch.testing.assert_close(from_tensors, from_segments)

    def test_topk_selection_matches_between_tensor_and_segment_bounds(self) -> None:
        """Reference selection picks the same keys from either bound source."""
        boundaries = [0, 3, 8]
        ratio = 2
        device = torch.device("cpu")
        packed = _inputs(boundaries, graph=False)["packed_seq_params"]
        prepared = packed.prepare(device, (ratio,))
        query = torch.ones(1, 8, 1, 2)
        key = torch.ones(1, 3, 2)
        weights = torch.ones(1, 8, 1)
        shared = {
            "compress_ratio": ratio,
            "minimum_key_indices": prepared.minimum_key_indices(device, ratio),
        }
        from_segments = dsa_indexer(
            query, key, weights, layout=DsaQueryLayout(segments=prepared.indexer_segments(ratio), **shared),
            sparse_count=3,
        )
        from_tensors = dsa_indexer(
            query, key, weights,
            layout=DsaQueryLayout(causal_upper=prepared.causal_key_upper_bounds(device, ratio), **shared),
            sparse_count=3,
        )
        torch.testing.assert_close(from_tensors, from_segments)


if __name__ == "__main__":
    unittest.main()
