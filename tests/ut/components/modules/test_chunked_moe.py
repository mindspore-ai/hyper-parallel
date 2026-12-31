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
"""Training semantics and parameter compatibility of common MoE chunks."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from examples.torch.module_family.config import SharedExpertConfig
from hyper_parallel.components.modules.moe import chunked_moe_schedule as schedule
from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.modules.moe.moe import MoE


class TestChunkedMoE(unittest.TestCase):
    """Compare each bounded schedule against the ordinary model graph."""

    def setUp(self) -> None:
        """Use reproducible model weights and inputs."""
        torch.manual_seed(17)

    @staticmethod
    def _model(score_func="sigmoid", mode="before_fc2", **kwargs):
        router = SimpleNamespace(hidden_size=16, num_experts=8, top_k=2, scoring_func=score_func,
                                 initializer_range=0.1, routed_scaling_factor=1.7, moe_aux_loss_coeff=0.07,
                                 moe_router_enable_expert_bias=True)
        experts = GroupedExpertsConfig(8, 16, 24, routing_weight_mode=mode, num_layers=1, init_method_std=0.1)
        return MoE(router_config=router, experts_config=experts,
                   shared_expert_config=SharedExpertConfig(16, 12, bias=True, return_bias_tuple=True), **kwargs)

    def test_full_gradients_statistics_and_original_routes(self):
        """Feature: Original MoE routing.
        Description: Compare both weight orders and multiple overlap policies on uneven chunks.
        Expectation: Short tails preserve all gradients and do not rerun discrete selection.
        """
        cases = (("sigmoid", "both", "none"), ("softmax", "forward", "none"),
                 ("sigmoid", "backward", "none"), ("softmax", "none", "none"),
                 ("sigmoid", "both", "shared"), ("softmax", "forward", "shared"))
        for score_func, overlap, returns in cases:
            with self.subTest(score_func=score_func, overlap=overlap, returns=returns):
                expected = self._model(score_func, "output" if score_func == "softmax" else "before_fc2")
                actual = copy.deepcopy(expected)
                actual.chunk_size = 7
                actual.chunk_overlap = overlap
                actual.chunk_return_overlap = returns
                expected.experts.gate_up_proj.requires_grad_(False)
                actual.experts.gate_up_proj.requires_grad_(False)
                x = torch.randn(11, 2, 16).transpose(0, 1).detach().requires_grad_()
                ref_x = x.detach().contiguous().clone().requires_grad_()
                cotangent = torch.randn_like(x)
                mask = torch.arange(22).view(2, 11) % 3 != 0
                ref_output = expected(ref_x, token_mask=mask)
                with patch.object(actual.gate, "forward", wraps=actual.gate.forward) as route:
                    output = actual(x, token_mask=mask)
                    output.backward(cotangent)
                ref_output.backward(cotangent)
                torch.testing.assert_close(output, ref_output, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(x.grad, ref_x.grad, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(actual.gate.tokens_per_expert, expected.gate.tokens_per_expert)
                torch.testing.assert_close(actual.gate.last_aux_loss, expected.gate.last_aux_loss)
                self.assertEqual(route.call_count, 1, f"Expected one gate call, got {route.call_count}")
                for (name, parameter), (_, reference) in zip(actual.named_parameters(), expected.named_parameters()):
                    if parameter.requires_grad:
                        torch.testing.assert_close(parameter.grad, reference.grad, atol=2e-6, rtol=2e-5, msg=name)
                    else:
                        self.assertIsNone(parameter.grad, f"Frozen {name} acquired a gradient")

    def test_parameters_checkpoint_optimizer_and_microbatch_accumulation(self):
        """Feature: Checkpoint and optimizer compatibility.
        Description: Accumulate gradients across microbatches with a pre-existing optimizer.
        Expectation: Enabling chunks preserves parameter identities and an existing optimizer.
        """
        expected = self._model()
        actual = copy.deepcopy(expected)
        actual.load_state_dict(expected.state_dict(), strict=True)
        identities = {name: id(parameter) for name, parameter in actual.named_parameters()}
        optimizer = torch.optim.AdamW(actual.parameters(), lr=1e-3, foreach=False)
        reference_optimizer = torch.optim.AdamW(expected.parameters(), lr=1e-3, foreach=False)
        actual.chunk_size = 5
        actual.chunk_overlap = "both"
        outputs, reference_outputs = [], []
        for _ in range(2):
            x = torch.randn(1, 13, 16)
            outputs.append(actual(x))
            reference_outputs.append(expected(x))
        actual.chunk_overlap = "none"
        for output, reference in zip(reversed(outputs), reversed(reference_outputs)):
            output.square().sum().backward()
            reference.square().sum().backward()
        optimizer.step()
        reference_optimizer.step()
        self.assertEqual(set(actual.state_dict()), set(expected.state_dict()), "State keys changed")
        for name, parameter in actual.named_parameters():
            self.assertEqual(id(parameter), identities[name], f"Parameter identity changed for {name}")
        for name, value in actual.state_dict().items():
            torch.testing.assert_close(value, expected.state_dict()[name], atol=1e-6, rtol=2e-5, msg=name)
        restored = self._model()
        restored.chunk_size = actual.chunk_size
        restored.load_state_dict(actual.state_dict(), strict=True)
        x = torch.randn(1, 9, 16)
        torch.testing.assert_close(restored(x), actual(x))

    def test_multilayer_and_one_backward_contract(self):
        """Feature: Stacked MoE layers.
        Description: Run a chain of two chunked MoE modules and attempt a second backward.
        Expectation: Two layers retain complete chain gradients and reject consumed plans.
        """
        expected = torch.nn.Sequential(self._model(), self._model())
        actual = copy.deepcopy(expected)
        for layer in actual:
            layer.chunk_size = 5
            layer.chunk_overlap = "both"
        x = torch.randn(1, 12, 16, requires_grad=True)
        ref_x = x.detach().contiguous().clone().requires_grad_()
        output, reference = actual(x), expected(ref_x)
        output.sum().backward(retain_graph=True)
        reference.sum().backward()
        torch.testing.assert_close(x.grad, ref_x.grad, atol=2e-6, rtol=2e-5)
        for name, parameter in actual.named_parameters():
            torch.testing.assert_close(parameter.grad, expected.get_parameter(name).grad, atol=2e-6, rtol=2e-5)
        with self.assertRaisesRegex(RuntimeError, "one backward"):
            output.sum().backward()

    def test_window_count_exchange(self):
        """Feature: Window metadata.
        Description: Combine two count messages and inspect both peer split tables.
        Expectation: A short second block can have zero incoming rows despite sending to both peers.
        """
        mesh = SimpleNamespace(size=lambda: 2, get_group=lambda: None)
        ids = torch.tensor([[0, 3], [0, 2], [1, 2]])
        received = torch.tensor([[1, 1, 0, 0], [2, 2, 0, 0]])
        with patch.object(schedule, "ep_exchange_counts", return_value=received) as exchange, \
                patch.object(schedule, "ep_split_sizes", wraps=schedule.ep_split_sizes) as read:
            first, tail = schedule._prepare_window(ids, [(0, 2), (2, 3)], 4, mesh)
        exchange.assert_called_once()
        read.assert_called_once()
        torch.testing.assert_close(exchange.call_args.args[0], torch.tensor([[2, 0, 0, 1], [1, 1, 1, 0]]))
        self.assertEqual((first.send, first.receive), ([2, 2], [2, 4]))
        self.assertEqual((tail.send, tail.receive), ([1, 1], [0, 0]))
        torch.testing.assert_close(first.counts, torch.tensor([3, 3]))
        torch.testing.assert_close(first.reorder, torch.tensor([0, 2, 3, 1, 4, 5]))
        torch.testing.assert_close(first.restore[first.reorder], torch.arange(6))
        torch.testing.assert_close(tail.counts, torch.zeros(2, dtype=torch.long))
        self.assertEqual(tail.reorder.numel(), 0)

    def test_communication_consumers(self):
        """Feature: Chunk communication lifetime.
        Description: Record launch, consumption and failure cleanup with mock work handles.
        Expectation: Waits occur at first use and all outstanding sends are drained.
        """
        model = self._model(mode="output")
        x = torch.randn(6, 16)
        _, scores, ids = model.gate(x)
        events = []

        def exchange(values: torch.Tensor, plan: schedule.ChunkPlan, mesh: object,
                     reverse: bool = False) -> schedule._Pending:
            """Record the simulated launch without making its result ready."""
            del mesh
            tag = ("C" if reverse else "D") + str(plan.start)
            events.append(tag)

            def wait() -> torch.Tensor:
                """Materialize the fake result at its first consumer."""
                events.append("wait_" + tag)
                return values

            return schedule._Pending(values, SimpleNamespace(wait=wait))

        shared = model.shared_experts
        runtime = SimpleNamespace(experts=model.experts, shared=shared, mesh=None, chunk_size=3, weighted=False,
                                  split_shared=True, forward_overlap=True)
        weights = (model.experts.gate_up_proj, model.experts.down_proj)
        handle = shared.register_forward_pre_hook(lambda _m, _a, kw: events.append(kw["stage"]), with_kwargs=True)
        with patch.object(schedule, "_exchange", side_effect=exchange), torch.no_grad():
            _, plans = schedule.chunk_forward(runtime, x, ids, scores, weights)
            handle.remove()
            self.assertEqual(events, ["D0", "fc1", "wait_D0", "D3", "fc1", "C0", "fc2",
                                      "wait_D3", "C3", "fc2", "wait_C0", "wait_C3"])
            events.clear()
            first = plans.pop()
            with schedule.backward_window(x, plans, None, 2) as window:
                window.inputs(first, scores[3:], x[3:], prefetch=True)
                self.assertEqual(events, ["D3", "wait_D3"] * 3 + ["D0"])
                window.launch_return(first, x[3:].repeat_interleave(2, dim=0), scores[3:].flatten())
                self.assertEqual(events[-2:], ["C3", "C3"], "Both returns must precede the first wait")
            self.assertEqual(events[-3:], ["wait_D0", "wait_C3", "wait_C3"], "Drain all pending exchanges")

    def test_delayed_output_gradient(self):
        """Feature: Deferred gradient wait.
        Description: Consume a pending gradient once or abort before its first use.
        Expectation: The gradient waits at first use or on failure, without delaying a prefetched input.
        """
        x = torch.randn(3, 4)
        scores = torch.randn(3, 2)
        plan = schedule.ChunkPlan(0, 3, torch.tensor([6]), order=torch.arange(6))
        for consume in (False, True):
            with self.subTest(consume=consume):
                with schedule.backward_window(x, [], None, 2) as window:
                    _, _, receive = window.inputs(plan, scores, x, prefetch=False, defer_gradient=True)
                    pending = window.gradient
                    self.assertIsNotNone(pending.send)
                    if consume:
                        torch.testing.assert_close(receive(), x.repeat_interleave(2, dim=0))
                        self.assertIsNone(pending.send)
                        with self.assertRaisesRegex(RuntimeError, "once"):
                            receive()
                self.assertIsNone(pending.result)
                self.assertIsNone(pending.send)
        with schedule.backward_window(x, [plan], None, 2) as window:
            _, _, gradient = window.inputs(plan, scores, x, prefetch=True, defer_gradient=True)
            torch.testing.assert_close(gradient, x.repeat_interleave(2, dim=0))
            self.assertIsNotNone(window.pending)

    def test_reverse_input_budget(self):
        """Feature: Input cache agreement.
        Description: Check both sides of the byte budget with a zero-row peer.
        Expectation: All owners skip the same reload, including owners with fewer rows than the maximum.
        """
        mesh = SimpleNamespace(size=lambda: 2, get_group=lambda: None)
        ids = torch.tensor([[0, 3], [0, 2], [2, 3]])
        peer = torch.tensor([[0, 0, 1, 1], [0, 0, 0, 2]])

        def gather(output: torch.Tensor, counts: torch.Tensor, **kwargs: object) -> SimpleNamespace:
            """Return the count collective with one empty owner and one busy owner.

            Args:
                output: Destination for the concatenated counts.
                counts: Local source counts.
                **kwargs: Communication options.
            """
            self.assertTrue(kwargs["async_op"])
            return SimpleNamespace(wait=lambda: output.copy_(torch.cat((counts, peer))))

        with patch.object(schedule.dist, "get_rank", return_value=0), \
                patch.object(schedule.dist, "all_gather_into_tensor", side_effect=gather):
            for limit in (3, 4):
                first, last = schedule._prepare_window(ids, [(0, 2), (2, 3)], 4, mesh, limit)
                self.assertFalse(first.keep_input)
                self.assertEqual(last.keep_input, limit == 4)
                self.assertEqual(first.receive, [2, 0])
                self.assertEqual(last.send, [0, 2])
                self.assertEqual(last.receive, [0, 0])
        last.cached_input = torch.empty(0, 16)
        with schedule.backward_window(torch.empty(3, 16), [], None, 2) as window:
            with patch.object(window, "_launch") as launch:
                self.assertEqual(window._rows(last).shape, (0, 16))
                launch.assert_not_called()
                self.assertIsNone(last.cached_input)

    def test_invalid_configuration_and_eval(self):
        """Feature: Chunk configuration.
        Description: Validate options and compare the no-grad and evaluation paths.
        Expectation: Invalid schedules raise and evaluation uses the ordinary forward.
        """
        for size in (0, -1, True, 1.5):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "chunk_size"):
                self._model(chunk_size=size)
        with self.assertRaisesRegex(ValueError, "chunk_overlap"):
            self._model(chunk_size=4, chunk_overlap="invalid")
        with self.assertRaisesRegex(ValueError, "chunk_size"):
            self._model(chunk_overlap="both")
        for args in ({"chunk_overlap_grad": 1}, {"chunk_return_overlap": "all"}, {"chunk_cache_bytes": -1},
                     {"chunk_cache_bytes": True}, {"chunk_cache_bytes": 2 ** 63}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self._model(chunk_size=4, **args)
        with self.assertRaisesRegex(ValueError, "chunk_size"):
            self._model(chunk_cache_bytes=1024)
        model = self._model()
        model.chunk_size = 4
        with torch.no_grad(), self.assertRaisesRegex(ValueError, "grad mode"):
            model(torch.randn(1, 9, 16))
        model.eval()
        with torch.no_grad():
            output = model(torch.randn(1, 9, 16))
        self.assertEqual(output.shape, (1, 9, 16), f"Unexpected eval shape {output.shape}")
