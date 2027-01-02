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
"""CPU contract tests for local projections and their TP entry point."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from hyper_parallel.components.losses import ChunkedCausalLMLoss
from hyper_parallel.components.ops import VocabParallel, chunked_cross_entropy, ops
from hyper_parallel.components.ops.impl import _vocab_chunk as vocab
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.forward_rewriter import (
    _wrap_production_forward,
    _wrap_vocab_parallel_embedding,
)


def _mesh(size=2, rank=0):
    return SimpleNamespace(size=lambda: size, get_local_rank=lambda: rank, get_group=object)


class TestVocabChunk(unittest.TestCase):
    """Exercise layout, masking and scaling independently of the distributed runtime."""

    def setUp(self) -> None:
        """Run the CPU reference with the native backend and restore global settings."""
        self.addCleanup(ops.set_backends, ops.get_backends(), cce=ops.get_cce_config())
        ops.set_backends({"chunked_cross_entropy": "native"})

    def test_single_sequence_source(self):
        """Feature: Sparse sequence-parallel CCE.
        Description: Only the first sequence rank holds input rows, both labels belong to the second vocabulary.
        Expectation: Broadcast and FP32 reduction respect the window and use the global rank of the source.
        """
        x = torch.arange(12, dtype=torch.bfloat16).view(2, 2, 3).requires_grad_()
        y = torch.tensor([[-1, 5, -1, -1], [3, -1, -1, -1]])
        w = torch.ones(3, 3, dtype=x.dtype, requires_grad=True)
        packed = x.flatten(0, 1)[1:3].unsqueeze(0)

        def _project(states, weight, labels, *_args):
            torch.testing.assert_close(states, packed)
            stat = labels.new_zeros(labels.shape, dtype=torch.float32)
            return stat, stat, stat + 1, weight.new_empty(0)

        def _backward(states, weight, _labels, _maximum, _mass, scale, *_args, **kwargs):
            self.assertTrue(kwargs["keep_accumulator"])
            return torch.ones_like(states, dtype=torch.float32), torch.ones_like(weight) * scale

        def _reduce(tensor, dst, group):
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertEqual(tensor.size(1), 1)
            self.assertEqual(dst, 4)
            self.assertIs(group, plan.group)
            tensor.mul_(2)

        def _broadcast(tensor, **_kwargs):
            self.assertEqual(tensor.size(1), 1)
            if rank:
                tensor.copy_(packed[:, send.call_count - 1:send.call_count])

        for rank in (0, 1):
            plan = VocabParallel.from_mesh(_mesh(rank=rank), 6, True)
            with patch.object(vocab.dist, "get_rank", return_value=rank), \
                    patch.object(vocab.dist, "get_global_rank", return_value=4) as root, \
                    patch.object(vocab.dist, "broadcast", side_effect=_broadcast) as send, \
                    patch.object(vocab.dist, "reduce", side_effect=_reduce) as reduce, \
                    patch.object(vocab, "differentiable_all_reduce", side_effect=lambda a, *args: a), \
                    patch.object(torch.ops.ascendc_cce, "_vocab_forward", create=True, side_effect=_project), \
                    patch.object(torch.ops.ascendc_cce, "cce_grad", create=True, side_effect=_backward):
                loss = vocab.parallel_chunk_loss(x, w, y, 1, -1, plan, fused=(128, 0, False))
                root.assert_called_once_with(plan.group, 0)
                self.assertEqual(send.call_count, 2)
                self.assertEqual(send.call_args.kwargs, {"src": 4, "group": plan.group})
                for factor in (-0.375, 1.0):
                    dx, dw = torch.autograd.grad(loss * factor, (x, w), retain_graph=True)
                    expected = torch.zeros_like(x)
                    if rank == 0:
                        expected.flatten(0, 1)[1:3].fill_(2 * factor)
                    torch.testing.assert_close(dx, expected)
                    torch.testing.assert_close(dw, torch.full_like(w, factor))
                self.assertEqual(reduce.call_count, 4)
                ignored = vocab.parallel_chunk_loss(x, w, -torch.ones_like(y), 1, -1, plan, fused=(128, 0, False))
                grads = torch.autograd.grad(ignored, (x, w))
                torch.testing.assert_close(grads, (torch.zeros_like(x), torch.zeros_like(w)))
                self.assertEqual((send.call_count, reduce.call_count), (2, 4))

    def test_intervals(self):
        """Feature: vocabulary layout
        Description: Check ceil-split ownership with a short final shard.
        Expectation: Every column belongs to exactly one rank and empty shards are rejected.
        """
        plans = [VocabParallel.from_mesh(_mesh(3, i), 7, False) for i in range(3)]
        self.assertEqual([(p.start, p.stop) for p in plans], [(0, 3), (3, 6), (6, 7)])
        with self.assertRaisesRegex(ValueError, "nonempty"):
            VocabParallel.from_mesh(_mesh(4), 5, False)
        mesh = _mesh()
        mesh.get_group = lambda: None
        with self.assertRaisesRegex(ValueError, "process group"):
            VocabParallel.from_mesh(mesh, 11, False)

    def test_invalid_or_ignored(self):
        """Feature: global SFT validity
        Description: Validate inputs before entering the TP collectives.
        Expectation: Invalid labels fail and all-ignored labels produce differentiable zeros.
        """
        plan = VocabParallel.from_mesh(_mesh(), 7, True)
        x = torch.randn(2, 3, 5, requires_grad=True)
        w = torch.randn(4, 5, requires_grad=True)
        labels = torch.full((2, 6), -100)
        with patch.object(vocab, "differentiable_all_gather_concat") as gather:
            loss = chunked_cross_entropy(x, labels, w, vocab_parallel=plan)
            dx, dw = torch.autograd.grad(loss, (x, w))
            self.assertEqual(loss.item(), 0)
            torch.testing.assert_close(dx, torch.zeros_like(x))
            torch.testing.assert_close(dw, torch.zeros_like(w))
            with self.assertRaisesRegex(ValueError, "batch/sequence"):
                chunked_cross_entropy(x, labels[:, :3], w, vocab_parallel=plan)
            with self.assertRaisesRegex(ValueError, "local|Local"):
                chunked_cross_entropy(x, labels, w[:3], vocab_parallel=plan)
            for invalid in (-1, 7):
                labels[0, 1] = invalid
                with self.assertRaisesRegex(ValueError, "global vocabulary"):
                    chunked_cross_entropy(x, labels, w, vocab_parallel=plan)
            gather.assert_not_called()

    def test_embedding_ownership(self):
        """Feature: tied vocabulary shards
        Description: Use the short last shard for the embedding and output projection.
        Expectation: Its first and last global IDs map to the same rows in both layers.
        """
        embedding = torch.nn.Embedding(7, 2, padding_idx=6)
        mesh = _mesh(rank=1)
        plan = VocabParallel.from_mesh(mesh, 7, False)
        weight = torch.arange(14, dtype=torch.float32).reshape(7, 2)
        embedding.weight = torch.nn.Parameter(weight[plan.start:plan.stop])
        _wrap_vocab_parallel_embedding(embedding, mesh)
        actual = embedding(torch.tensor([3, 4, 6]))
        torch.testing.assert_close(actual, torch.stack((torch.zeros(2), weight[4], weight[6])))
        actual.sum().backward()
        torch.testing.assert_close(embedding.weight.grad, torch.tensor([[1., 1.], [0., 0.], [0., 0.]]))
        other = torch.nn.Embedding(7, 2, padding_idx=6)
        other.weight = torch.nn.Parameter(weight[:4])
        _wrap_vocab_parallel_embedding(other, _mesh(rank=0))
        self.assertIsNone(other.padding_idx)
        other(torch.tensor([2, 6])).sum().backward()
        torch.testing.assert_close(other.weight.grad[2], torch.ones(2))

    def test_boundary_gradient_owner(self):
        """Feature: production TP head
        Description: Route a replicated decoder input through a bound projection and its module hooks.
        Expectation: No generic redistribution or duplicate dX reduction occurs on the loss path.
        """
        head = torch.nn.Linear(2, 7, bias=False)
        head.weight = torch.nn.Parameter(torch.randn(4, 2))
        head.supports_chunked_cross_entropy = True
        model = SimpleNamespace(lm_head=head, supports_chunked_loss=True)
        calls = []
        head.register_forward_pre_hook(lambda *_: calls.append("unshard"))
        spec = SimpleNamespace(params={"weight": {"tp": Shard(0)}}, in_src={"input": {"tp": Replicate()}},
                               _deferred_bias_params=())
        boundary = SimpleNamespace(redistribute_inputs=lambda a, k: (a, k),
                                   redistribute_outputs=lambda x, **_: calls.append("logits") or x)
        _wrap_production_forward(head, boundary, spec, keep_output_dtensor=True)
        mesh = SimpleNamespace(tp_size=2, device_mesh={"tp": _mesh()}, loss_parallel=True)
        ChunkedCausalLMLoss().bind_model(model, SimpleNamespace(mesh_context=mesh))
        x = torch.randn(1, 3, 2, requires_grad=True)
        y = torch.tensor([[1, 2, 3]])
        with patch.object(vocab, "differentiable_all_reduce", side_effect=lambda z, *_: z) as reduce:
            output = head(x, targets=y, loss_mask=torch.tensor([[1, 0, 1]]))
            output.loss_sum.backward()
        self.assertEqual(output.valid_token_count.item(), 2)
        self.assertEqual([c.args[1] for c in reduce.call_args_list], ["max", "sum"])
        self.assertEqual(calls, ["unshard"])
        self.assertEqual(head(x).shape, (1, 3, 4))
        self.assertEqual(calls, ["unshard", "unshard", "logits"])

    def test_off_rank_targets(self):
        """Feature: stable distributed normalization
        Description: Feed remote maxima, masses, scores and hidden gradient into eager CE.
        Expectation: Non-owned rows still contribute to dW and ignored rows have zero dX.
        """
        plan = VocabParallel.from_mesh(_mesh(), 7, False)
        x = torch.tensor([[[1., 2.], [0., 1.], [-2., 0.], [2., 2.]]], requires_grad=True)
        w = torch.tensor([[1., 0.], [0., 1.], [0., 0.], [2., -1.], [0., -50.], [50., 0.], [1., 2.]],
                         requires_grad=True)
        y = torch.tensor([[5, -100, 2, 6]])
        factor = torch.tensor(-0.375)
        logits = x.flatten(0, 1) @ w.t()
        reference = F.cross_entropy(logits, y.flatten(), reduction="sum")
        dx, dw = torch.autograd.grad(reference, (x, w), factor)
        rows = [0, 2, 3]
        z = logits.detach()[rows]
        global_max = z.amax(1)
        shifted = (z - global_max[:, None]).exp().sum(1)
        target = z[torch.arange(3), y[0, rows]]
        reduced = [global_max, torch.stack((shifted, target)), dx[:, rows] / factor]
        local = w[:4].detach().requires_grad_()
        with patch.object(vocab, "differentiable_all_reduce", side_effect=reduced) as collective:
            loss = chunked_cross_entropy(x, y, local, vocab_parallel=plan)
            actual_x, actual_w = torch.autograd.grad(loss, (x, local), factor)
        self.assertEqual([c.args[1] for c in collective.call_args_list], ["max", "sum", "sum"])
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(actual_x, dx)
        torch.testing.assert_close(actual_w, dw[:4])

    def test_trainer_binding(self):
        """Feature: terminal projection placement
        Description: Bind the actual TP layout only when the model owns its projection.
        Expectation: Invalid layouts fail early and both supported source placements bind.
        """
        head = torch.nn.Linear(5, 7, bias=False)
        head.supports_chunked_cross_entropy = True
        model = SimpleNamespace(lm_head=head, supports_chunked_loss=True)
        ctx = SimpleNamespace(tp_size=2, device_mesh={"tp": _mesh()}, loss_parallel=True)
        setup = SimpleNamespace(mesh_context=ctx)
        loss = ChunkedCausalLMLoss()
        for placement in (None, Shard(2)):
            head._hp_vocab_input = placement
            with self.assertRaisesRegex(NotImplementedError, "Shard"):
                loss.bind_model(model, setup)
        for placement in (Replicate(), Shard(1)):
            head._hp_vocab_input = placement
            loss.bind_model(model, setup)
            self.assertEqual(head._hp_vocab_loss.args[0].sequence_parallel, placement == Shard(1))
            self.assertEqual(head._hp_vocab_loss.args[0].partial_hidden_grad, placement == Replicate())
        ctx.loss_parallel = False
        with self.assertRaisesRegex(NotImplementedError, "loss_parallel"):
            loss.bind_model(model, setup)
