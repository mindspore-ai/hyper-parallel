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
"""CPU regression tests for the local vocab-parallel cross-entropy kernel."""

import unittest
from unittest.mock import Mock, patch

import torch
from torch.nn import functional
from torch.utils._python_dispatch import TorchDispatchMode

from hyper_parallel.compile.tracer.graph_tracer import run_traced_graph, trace_model_graph
from hyper_parallel.components.losses import _vocab_parallel_cross_entropy as loss_module


def _mesh(size: int = 1, rank: int = 0) -> Mock:
    """Describe a vocab-sharding mesh without starting a process group."""
    return Mock(
        ndim=1,
        get_group=Mock(return_value=None),
        get_local_rank=Mock(return_value=rank),
        size=Mock(return_value=size),
    )


def _identity_reduce(value: torch.Tensor, **_kwargs) -> torch.Tensor:
    """Emulate a collective in a single-rank mesh."""
    return value


class TestVocabParallelCrossEntropy(unittest.TestCase):
    """Compare real forward/backward calculations with native cross-entropy."""

    def _check_single_rank(self, target: torch.Tensor, weight, reduction: str) -> None:
        """Compare single-rank loss values and scaled gradients with native cross-entropy."""
        logits = torch.randn(4, 5, generator=torch.Generator().manual_seed(17), dtype=torch.float64)
        local_logits = logits.clone().requires_grad_()
        reference_logits = logits.clone().requires_grad_()
        with patch.object(loss_module, "_differentiable_all_reduce", side_effect=_identity_reduce):
            actual = loss_module.DistributedCrossEntropyFunction.apply(
                local_logits, target, weight, -100, reduction, 5, _mesh(), 0,
            )
        reference = functional.cross_entropy(reference_logits, target, weight=weight, reduction=reduction)
        torch.testing.assert_close(actual.reshape(reference.shape), reference, equal_nan=True)

        scale = torch.linspace(0.3, 1.2, actual.numel(), dtype=actual.dtype)
        actual.backward(scale.reshape(actual.shape))
        reference.backward(scale.reshape(reference.shape))
        torch.testing.assert_close(local_logits.grad, reference_logits.grad, equal_nan=True)

    def test_eager_ce_reuses_local_vocab_buffers(self) -> None:
        """Feature: Eager vocab-parallel cross entropy.
        Description: Count full-shard allocations during the custom forward and backward.
        Expectation: Each direction needs one buffer, and the input logits stay intact.
        """
        logits = torch.randn(8, 17, generator=torch.Generator().manual_seed(37), requires_grad=True)
        original = logits.detach().clone()
        target = torch.tensor([0, 1, -100, 4, 8, 12, 15, 16])
        allocations = []

        class RecordShardAllocations(TorchDispatchMode):
            """Ignore views and writes into an existing buffer."""

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                result = func(*args, **kwargs)
                if isinstance(result, torch.Tensor) and result.shape == logits.shape:
                    inputs = (*args, *kwargs.values())
                    if all(result.data_ptr() != x.data_ptr() for x in inputs if isinstance(x, torch.Tensor)):
                        allocations.append(str(func))
                return result

        with patch.object(loss_module, "_differentiable_all_reduce", side_effect=_identity_reduce):
            with RecordShardAllocations():
                loss = loss_module.DistributedCrossEntropyFunction.apply(
                    logits, target, None, -100, "mean", 17, _mesh(), 0,
                )
            self.assertEqual(len(allocations), 1, f"Expected 1 forward buffer, got {allocations}")
            allocations.clear()
            scale = torch.full_like(loss, 0.25)
            with RecordShardAllocations():
                grad, = torch.autograd.grad(loss, logits, grad_outputs=scale)
            self.assertEqual(len(allocations), 1, f"Expected 1 backward buffer, got {allocations}")

        torch.testing.assert_close(logits, original, rtol=0, atol=0)
        reference = original.requires_grad_()
        expected = functional.cross_entropy(reference, target)
        torch.testing.assert_close(loss.reshape(()), expected)
        torch.testing.assert_close(grad, torch.autograd.grad(expected * 0.25, reference)[0])

    def test_workspace_reuse_respects_device_autocast(self) -> None:
        """Feature: Eager vocab-parallel CE under automatic mixed precision.
        Description: Observe forward workspace operations for FP16, BF16 and FP32 on CPU.
        Expectation: Only low-precision inputs with active autocast use the functional path.
        """
        operations = []

        class RecordForwardOps(TorchDispatchMode):
            """Record ATen operations without changing the backend autocast policy."""

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                operations.append(func)
                return func(*args, **(kwargs or {}))

        target = torch.zeros(4, dtype=torch.long)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for enabled in (False, True):
                with self.subTest(dtype=dtype, autocast=enabled):
                    logits = torch.zeros(4, 8, dtype=dtype, requires_grad=True)
                    operations.clear()
                    with patch.object(loss_module, "_differentiable_all_reduce", side_effect=_identity_reduce), \
                            torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled), RecordForwardOps():
                        loss = loss_module.vocab_parallel_cross_entropy_local(
                            logits, target, vocab_size=8, mesh=_mesh(), reduction="mean",
                        )
                    reuse = dtype == torch.float32 or not enabled
                    self.assertEqual(
                        torch.ops.aten.exp_.default in operations, reuse,
                        f"Unexpected workspace reuse for dtype={dtype}, autocast={enabled}: {operations}",
                    )
                    self.assertEqual(
                        torch.ops.aten.exp.default in operations, not reuse,
                        f"Unexpected functional exponential for dtype={dtype}, autocast={enabled}: {operations}",
                    )
                    loss.backward()
                    reference_logits = logits.detach().float().requires_grad_()
                    reference = functional.cross_entropy(reference_logits, target)
                    reference.backward()
                    torch.testing.assert_close(loss.float().reshape(()), reference, rtol=5e-3, atol=0)
                    torch.testing.assert_close(logits.grad, reference_logits.grad.to(dtype), rtol=5e-3, atol=0)

    def test_joint_graph_replays_different_target_ownership(self) -> None:
        """Feature: Vocab-parallel CE in the joint training graph.
        Description: Replay mixed, non-local and ignored targets on the same rank.
        Expectation: The loss and the projection gradient match eager execution exactly.
        """
        model = torch.nn.Linear(3, 5, bias=False)
        hidden = torch.randn(6, 3, generator=torch.Generator().manual_seed(29))
        mesh = _mesh(size=2, rank=0)

        def objective(module: torch.nn.Module, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            """Isolate the local contribution on a two-shard vocabulary."""
            return loss_module.vocab_parallel_cross_entropy_local(
                module(features), labels, vocab_size=10, mesh=mesh, reduction="sum",
            ).squeeze(0)

        batches = (
            torch.tensor([0, 5, -100, 4, 7, 1]),
            torch.tensor([8, 7, 6, 9, -100, 5]),
            torch.full((6,), -100),
            torch.tensor([4, 2, 1, 3, 3, 0]),
        )
        with patch.object(loss_module, "_differentiable_all_reduce", side_effect=_identity_reduce):
            for dynamic, dtype in ((False, torch.int32), (True, torch.int64)):
                inputs = {"features": hidden, "labels": batches[0].to(dtype)}
                joint = trace_model_graph(model, objective, inputs, dynamic=dynamic)
                for labels in (batch.to(dtype) for batch in batches):
                    inputs = {"features": hidden, "labels": labels}
                    expected = objective(model, **inputs)
                    grad, = torch.autograd.grad(expected, model.weight)
                    loss, grads, _ = run_traced_graph(joint, model, inputs)
                    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
                    torch.testing.assert_close(grads[0], grad, rtol=0, atol=0)

    def test_all_reductions_and_class_weights(self) -> None:
        """Preserve ignored targets, weighted normalization, and upstream gradient scaling."""
        target = torch.tensor([0, -100, 4, 2])
        for reduction in ("none", "sum", "mean"):
            for weight in (None, torch.tensor([0.5, 1.0, 2.0, 3.0, 1.5], dtype=torch.float64)):
                with self.subTest(reduction=reduction, weighted=weight is not None):
                    self._check_single_rank(target, weight, reduction)

    def test_all_ignored_targets(self) -> None:
        """Match PyTorch's zero gradients and NaN mean for an entirely ignored batch."""
        for reduction in ("none", "sum", "mean"):
            with self.subTest(reduction=reduction):
                self._check_single_rank(torch.full((4,), -100), None, reduction)

    def test_uneven_vocab_shards_match_reference_gradients(self) -> None:
        """Respect nonzero shard offsets and the shorter final vocab shard."""
        logits = torch.randn(4, 5, generator=torch.Generator().manual_seed(23), dtype=torch.float64)
        target = torch.tensor([0, -100, 4, 2])
        reference_logits = logits.clone().requires_grad_()
        reference = functional.cross_entropy(reference_logits, target, reduction="sum")
        (reference * 0.7).backward()
        maximum = logits.max(dim=-1, keepdim=True).values
        exp_sum = (logits - maximum).exp().sum(dim=-1, keepdim=True)
        local_losses = []

        for rank, shard in enumerate(logits.chunk(2, dim=-1)):
            with self.subTest(rank=rank):
                local_logits = shard.clone().requires_grad_()
                with patch.object(
                    loss_module, "_differentiable_all_reduce",
                    side_effect=[maximum, exp_sum, reference.detach().reshape(1)],
                ) as reduce_mock:
                    loss = loss_module.vocab_parallel_cross_entropy_local(
                        local_logits, target, vocab_size=5, mesh=_mesh(2, rank), reduction="sum",
                    )
                local_losses.append(reduce_mock.call_args_list[2].args[0])
                # Custom autograd installs its backward even when the mocked
                # collective returns a tensor detached from the local logits.
                self.assertTrue(loss.requires_grad)
                self.assertIsNotNone(loss.grad_fn)
                (loss * 0.7).backward()
                torch.testing.assert_close(local_logits.grad, reference_logits.grad.chunk(2, dim=-1)[rank])
        torch.testing.assert_close(sum(local_losses).reshape(()), reference)

    def test_rank_without_targets_still_receives_softmax_gradient(self) -> None:
        """Keep remote-target contributions on a shard with no locally selected classes."""
        logits = torch.tensor([[0.1, -0.2, 0.4, 0.3, 0.6]], dtype=torch.float64, requires_grad=True)
        target = torch.tensor([0])
        reference = functional.cross_entropy(logits, target, reduction="sum")
        reference.backward()
        local_logits = logits.detach()[:, 3:].clone().requires_grad_()
        maximum = logits.detach().max(dim=-1, keepdim=True).values
        with patch.object(
            loss_module, "_differentiable_all_reduce",
            side_effect=[
                maximum,
                (logits.detach() - maximum).exp().sum(-1, keepdim=True),
                reference.detach().reshape(1),
            ],
        ):
            loss = loss_module.vocab_parallel_cross_entropy_local(
                local_logits, target, vocab_size=5, mesh=_mesh(2, 1), reduction="sum",
            )
        self.assertTrue(loss.requires_grad)
        self.assertIsNotNone(loss.grad_fn)
        loss.backward()
        torch.testing.assert_close(local_logits.grad, logits.grad[:, 3:])

    def test_local_loss_validates_mesh_targets_and_reduction(self) -> None:
        """Accept the named or explicit TP axis and reject ambiguous input."""
        logits = torch.randn(2, 3, 4)
        targets = torch.zeros((2, 3), dtype=torch.long)
        mesh = _mesh()
        mesh.ndim = 2
        mesh.mesh_dim_names = ("dp", "tp")
        for mesh_dim in (None, 1):
            with self.subTest(mesh_dim=mesh_dim), patch.object(
                loss_module, "_differentiable_all_reduce", side_effect=_identity_reduce,
            ):
                loss = loss_module.vocab_parallel_cross_entropy_local(
                    logits, targets, vocab_size=4, mesh=mesh, mesh_dim=mesh_dim,
                )
                torch.testing.assert_close(loss.squeeze(), functional.cross_entropy(
                    logits.flatten(0, 1), targets.flatten(), reduction="sum",
                ))
                mesh.get_group.assert_called_with(1)

        with self.assertRaisesRegex(ValueError, "mesh_dim=2"):
            loss_module.vocab_parallel_cross_entropy_local(logits, targets, vocab_size=4, mesh=mesh, mesh_dim=2)
        with self.assertRaisesRegex(ValueError, "Probabilistic target"):
            loss_module.vocab_parallel_cross_entropy_local(logits, targets.float(), vocab_size=4, mesh=mesh)
        with self.assertRaisesRegex(ValueError, "Invalid reduction"):
            loss_module.vocab_parallel_cross_entropy_local(logits, targets, vocab_size=4, mesh=mesh, reduction="max")
        mesh.mesh_dim_names = ("dp", "cp")
        with self.assertRaisesRegex(ValueError, "name the sharding axis"):
            loss_module.vocab_parallel_cross_entropy_local(logits, targets, vocab_size=4, mesh=mesh)

    def test_collective_materializes_noncontiguous_input(self) -> None:
        """The autograd-aware collective receives a contiguous tensor and the requested op."""
        values = torch.arange(6).reshape(2, 3).T
        with patch.object(loss_module.dist_func, "all_reduce", side_effect=_identity_reduce) as reduce:
            result = loss_module._differentiable_all_reduce(values, "max", group=None)
        torch.testing.assert_close(result, values)
        self.assertTrue(reduce.call_args.args[0].is_contiguous())
        self.assertEqual(reduce.call_args.kwargs, {"op": torch.distributed.ReduceOp.MAX, "group": None})

    def test_entropy_validates_mesh_and_chunk_size(self) -> None:
        """Reject ambiguous vocabulary axes and invalid chunk lengths."""
        logits = torch.zeros(2, 3)
        mesh = _mesh()
        with self.assertRaisesRegex(ValueError, "chunk_size"):
            loss_module.entropy_from_logits(logits, mesh=mesh, chunk_size=0)
        mesh.ndim = 2
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            loss_module.entropy_from_logits(logits, mesh=mesh)

    def test_recompute_matches_native_entropy_without_fp32_vocab_caches(self) -> None:
        """Cross chunk boundaries while retaining only input logits and per-token entropy."""
        saved = []

        def pack(tensor):
            saved.append(tensor)
            return tensor

        for options in ({}, {"chunk_size": 1024}):
            with self.subTest(options=options):
                generator = torch.Generator().manual_seed(43)
                logits = torch.randn(2051, 11, generator=generator, requires_grad=True)
                reference_logits = logits.detach().clone().requires_grad_()
                saved.clear()

                with patch.object(loss_module, "_differentiable_all_reduce", side_effect=_identity_reduce), \
                        patch.object(torch.distributed, "all_reduce"), \
                        torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                    actual = loss_module.entropy_from_logits(logits, mesh=_mesh(), **options)
                    gradient = torch.randn(actual.shape, generator=generator)
                    actual.backward(gradient)
                reference_log_probs = reference_logits.log_softmax(-1)
                reference = -(reference_log_probs.exp() * reference_log_probs).sum(-1)
                reference.backward(gradient)
                torch.testing.assert_close(actual, reference)
                torch.testing.assert_close(logits.grad, reference_logits.grad, atol=1e-6, rtol=1e-5)
                retained = sum(tensor.numel() for tensor in saved)
                limit = logits.numel() + logits.shape[0]
                self.assertLessEqual(retained, limit, f"entropy retained {retained} elements, limit={limit}")

    def test_repeated_backward_preserves_inputs_and_zeros_ignored_rows(self) -> None:
        """Feature: Repeated backward on a retained vocab-parallel CE graph.
        Description: Apply two upstream gradients with an ignored NaN row.
        Expectation: Both gradients match native CE and all caller tensors remain unchanged.
        """
        logits_before = torch.tensor([[2.0, 2.0], [float("nan"), 0.0], [-1.0, -1.0]])
        target_before = torch.tensor([1, -100, 0])
        logits = logits_before.clone().requires_grad_()
        target = target_before.clone()
        with patch.object(loss_module, "_differentiable_all_reduce", side_effect=_identity_reduce):
            loss = loss_module.vocab_parallel_cross_entropy_local(
                logits, target, vocab_size=logits.shape[-1], mesh=_mesh(), reduction="sum",
            )

        # Exclude ignored NaNs before native log-softmax to obtain a finite reference gradient.
        valid = target_before != -100
        reference_logits = logits_before.clone().requires_grad_()
        reference_loss = functional.cross_entropy(reference_logits[valid], target_before[valid], reduction="sum")
        reference_grad, = torch.autograd.grad(reference_loss, reference_logits)

        for scale, retain_graph in ((2.0, True), (-0.5, False)):
            grad_output = torch.full_like(loss, scale)
            grad_before = grad_output.clone()
            grad, = torch.autograd.grad(loss, logits, grad_outputs=grad_output, retain_graph=retain_graph)
            torch.testing.assert_close(loss, reference_loss.reshape(1), rtol=0, atol=0)
            torch.testing.assert_close(grad, reference_grad * scale, rtol=0, atol=0)
            torch.testing.assert_close(logits, logits_before, rtol=0, atol=0, equal_nan=True)
            torch.testing.assert_close(target, target_before, rtol=0, atol=0)
            torch.testing.assert_close(grad_output, grad_before, rtol=0, atol=0)

    def test_backward_supports_differentiable_grad_output(self) -> None:
        """Feature: Differentiable upstream gradients in vocab-parallel CE.
        Description: Differentiate the target logit gradient for unbatched logits and a scalar label.
        Expectation: The derivative equals the target probability minus one.
        """
        logits = torch.zeros(2, requires_grad=True)
        with patch.object(loss_module, "_differentiable_all_reduce", side_effect=_identity_reduce):
            loss = loss_module.vocab_parallel_cross_entropy_local(
                logits, torch.tensor(0), vocab_size=2, mesh=_mesh(), reduction="sum",
            )
        scale = torch.ones_like(loss, requires_grad=True)
        grad, = torch.autograd.grad(loss, logits, grad_outputs=scale, create_graph=True)
        torch.testing.assert_close(grad, torch.tensor([-0.5, 0.5]), rtol=0, atol=0)
        derivative, = torch.autograd.grad(grad[0], scale)
        torch.testing.assert_close(derivative, torch.full_like(scale, -0.5), rtol=0, atol=0)
