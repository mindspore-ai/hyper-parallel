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
"""Data-dependent expert partitions and changing numbers of native DSA query chunks."""

import unittest
from unittest.mock import patch

import torch

from hyper_parallel.compile.tracer.graph_tracer import run_traced_graph, trace_model_graph
from hyper_parallel.components.ops import DsaQueryLayout, dsa_indexer, dsa_indexer_kl, grouped_matmul, ops


def _input(length: int, *features: int) -> torch.Tensor:
    tensor = torch.randn(1, length, *features)
    torch._dynamo.mark_dynamic(tensor, 1)
    return tensor


def _index_loss(module, query, key, weights, teacher, bank, lower):
    query = query * module.scale[0]
    key = key * module.scale[1]
    weights = weights * module.scale[2]
    layout = DsaQueryLayout(compress_ratio=2, minimum_key_indices=lower)
    selected = dsa_indexer(query, key, weights, layout=layout, sparse_count=4, query_chunk_size=8)
    loss = dsa_indexer_kl(
        query, key, weights, teacher.transpose(1, 2), bank, selected, query.new_zeros(2),
        attention_scale=0.5, loss_coeff=0.01, query_chunk_size=8,
        teacher_reduce_sum=lambda mass: 2 * mass,
    )
    return loss, {"selected": selected}


class TestDynamicNativeOps(unittest.TestCase):
    """Replay one joint graph and compare outputs and gradients with eager execution."""

    def setUp(self) -> None:
        """Select native implementations for the duration of each test."""
        self.addCleanup(ops.set_backends, ops.get_backends())
        ops.set_backends({"dsa_indexer": "native", "dsa_indexer_kl": "native", "grouped_matmul": "native"})

    def test_dsa_replays_both_directions(self) -> None:
        """Include a full chunk, a partial tail, split documents and a return to one chunk."""
        model = torch.nn.Module()
        model.scale = torch.nn.Parameter(torch.ones(3))
        graph = None
        for length, split in ((6, 0), (14, 4), (8, 2), (18, 10), (6, 2)):
            lower = torch.zeros(1, length, dtype=torch.long)
            lower[:, split:] = split // 2
            torch._dynamo.mark_dynamic(lower, 1)
            inputs = {
                "query": _input(length, 2, 4), "key": _input(length // 2, 4), "weights": _input(length, 2),
                "teacher": _input(length, 2, 4), "bank": _input(length // 2, 4), "lower": lower,
            }
            if graph is None:
                graph = trace_model_graph(model, _index_loss, inputs, dynamic=True)
            loss, grads, extra = run_traced_graph(graph, model, inputs)
            expected, reference = _index_loss(model, **inputs)
            torch.testing.assert_close(extra["selected"], reference["selected"])
            torch.testing.assert_close(loss, expected)
            torch.testing.assert_close(grads[0], torch.autograd.grad(expected, model.scale)[0])

    def test_expert_ranges_are_live_graph_inputs(self) -> None:
        """Rerouting, including empty experts, must affect both sides of backward."""
        model = torch.nn.Module()
        model.x = torch.nn.Parameter(torch.randn(7, 3))
        model.w = torch.nn.Parameter(torch.randn(3, 3, 4))

        def loss_fn(module, ends):
            result = grouped_matmul(module.x, module.w, ends)
            return result.square().sum(), {"out": result}

        for dynamic in (False, True):
            graph = trace_model_graph(model, loss_fn, {"ends": torch.tensor([2, 5, 7])}, dynamic=dynamic)
            for counts in ([2, 3, 2], [0, 3, 4], [6, 0, 1], [3, 4, 0], [0, 7, 0]):
                sizes = torch.tensor(counts)
                loss, grads, extra = run_traced_graph(graph, model, {"ends": sizes.cumsum(0)})
                expert = torch.arange(3).repeat_interleave(sizes)
                expected = torch.einsum("ij,ijk->ik", model.x, model.w[expert])
                torch.testing.assert_close(extra["out"], expected)
                torch.testing.assert_close(loss, expected.square().sum())
                reference = torch.autograd.grad(expected.square().sum(), (model.x, model.w))
                torch.testing.assert_close(tuple(grads), reference)
            for ends in ([-1, 5, 7], [3, 2, 7], [3, 6, 6], [3, 4, 8], [3, 7]):
                with self.assertRaises(ValueError):
                    run_traced_graph(graph, model, {"ends": torch.tensor(ends)})

    def test_expert_backward_shares_partition(self) -> None:
        """A transposed expert table needs at most one host boundary read in each direction."""
        model = torch.nn.Module()
        model.x = torch.nn.Parameter(torch.randn(7, 3))
        model.w = torch.nn.Parameter(torch.randn(4, 5, 3))
        ends = torch.tensor([0, 7, 7, 7])

        def loss_fn(module, ends):
            return grouped_matmul(module.x, module.w.transpose(1, 2), ends).sum()

        inputs = {"ends": ends}
        graph = trace_model_graph(model, loss_fn, inputs, dynamic=True)
        tolist = torch.Tensor.tolist
        reads = []

        def count_reads(tensor):
            if tensor.data_ptr() == ends.data_ptr():
                reads.append(tensor)
            return tolist(tensor)

        with patch.object(torch.Tensor, "tolist", count_reads):
            _, grads, _ = run_traced_graph(graph, model, inputs)
        self.assertLessEqual(len(reads), 2)
        expected = (model.x @ model.w[1].T).sum()
        torch.testing.assert_close(tuple(grads), torch.autograd.grad(expected, (model.x, model.w)))
