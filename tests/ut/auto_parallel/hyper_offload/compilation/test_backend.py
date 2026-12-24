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
"""Compile-time planning and compiled training correctness tests."""

import copy
import unittest

import torch
from torch._dynamo.backends.common import aot_autograd
from torch._functorch.aot_autograd import make_boxed_func
from torch._subclasses.fake_tensor import FakeTensorMode

from hyper_parallel.auto_parallel.hyper_offload import OffloadBackend, OffloadConfig, skip_offload
from hyper_parallel.auto_parallel.hyper_offload.planning.peak import PeakResidencyPlanner


def compile_aten(graph, inputs):
    """Execute AOT graphs directly to keep these tests hardware independent."""
    del inputs
    return make_boxed_func(graph.forward)


class TestOffloadBackend(unittest.TestCase):
    """Exercise the real Dynamo/AOTAutograd pipeline on CPU."""

    def tearDown(self):
        torch._dynamo.reset()

    def test_static_plan_and_multistep_gradients(self):
        """Reuse one static offload plan while preserving outputs and gradients across steps."""
        backend = OffloadBackend(OffloadConfig(max_resident_activation_mb=0), compiler=compile_aten)

        def function(value):
            return value.sin().cos().sum()

        compiled = torch.compile(function, backend=backend, fullgraph=True, dynamic=False)
        self.assertEqual(backend.plans, [])
        for _ in range(3):
            value = torch.randn(16, requires_grad=True)
            reference = value.detach().clone().requires_grad_()
            expected = function(reference)
            actual = compiled(value)
            expected.backward()
            actual.backward()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(value.grad, reference.grad)
        self.assertEqual(len(backend.plans), 1)
        plan = backend.plans[0]
        self.assertTrue(plan.selected)
        self.assertEqual(plan.host_bytes, 16 * 4)
        self.assertEqual(plan.saved_bytes - plan.resident_saved_bytes, plan.host_bytes)

    def test_minimum_transfer_size_preserves_small_activations(self):
        backend = OffloadBackend(
            OffloadConfig(max_resident_activation_mb=0), compiler="aot_eager", min_offload_bytes=1024,
        )
        value = torch.randn(8, requires_grad=True)
        compiled = torch.compile(lambda tensor: tensor.sin().cos().sum(), backend=backend, fullgraph=True)
        compiled(value).backward()
        torch.testing.assert_close(value.grad, -(value.sin().sin() * value.cos()))
        self.assertEqual(backend.plans[0].selected, ())
        self.assertGreater(backend.plans[0].resident_peak_bytes, 0)

    def test_minimum_transfer_size_validation(self):
        for minimum in (-1, True, 1.5):
            with self.subTest(minimum=minimum), self.assertRaises(ValueError):
                OffloadBackend(OffloadConfig(), min_offload_bytes=minimum)

    def test_compile_preserves_explicit_offload_exclusion(self):
        """Keep explicitly excluded operators outside compiled graphs without changing gradients."""
        graphs = []

        @skip_offload
        def excluded(value):
            return value.sigmoid()

        def compiler(graph, inputs):
            graphs.append(graph)
            return compile_aten(graph, inputs)

        def function(value):
            return excluded(value.sin()).cos().sum()

        backend = OffloadBackend(OffloadConfig(max_resident_activation_mb=0), compiler=compiler)
        value = torch.randn(32, requires_grad=True)
        reference = value.detach().clone().requires_grad_()
        compiled = torch.compile(function, backend=backend, fullgraph=False, dynamic=False)
        compiled(value).backward()
        function(reference).backward()
        torch.testing.assert_close(value.grad, reference.grad)
        self.assertTrue(graphs)
        self.assertFalse(any(node.target == torch.ops.aten.sigmoid.default
                             for graph in graphs for node in graph.graph.nodes))

    def test_shared_planner_receives_static_capture(self):
        """Pass static graph metadata to the configured planner without measured timings."""
        class RecordingPlanner:
            def __init__(self):
                self.inputs = []

            def build(self, trace):
                self.inputs.append(trace)
                return PeakResidencyPlanner().build(trace)

        planner = RecordingPlanner()
        backend = OffloadBackend(OffloadConfig(max_resident_activation_mb=0, planner=planner), compiler="aot_eager")
        compiled = torch.compile(lambda value: value.sin().cos().sum(), backend=backend, fullgraph=True)
        self.assertEqual(planner.inputs, [])
        compiled(torch.randn(32, requires_grad=True)).backward()
        self.assertEqual(len(planner.inputs), 1)
        self.assertIs(backend.plans[0].trace, planner.inputs[0])
        self.assertEqual(backend.plans[0].schedule, PeakResidencyPlanner().build(planner.inputs[0]))
        self.assertTrue(backend.plans[0].selected)
        self.assertTrue(all(op.duration_ms == 0 for op in planner.inputs[0].ops))

    def test_host_budget_and_input_preservation(self):
        backend = OffloadBackend(
            OffloadConfig(max_resident_activation_mb=0, max_offload_activation_mb=0), compiler=compile_aten,
        )
        compiled = torch.compile(lambda value: value.sin().cos().sum(), backend=backend, fullgraph=True)
        compiled(torch.randn(8, requires_grad=True)).backward()
        self.assertEqual(backend.plans[0].selected, ())
        self.assertEqual(backend.plans[0].host_bytes, 0)

    def test_graph_copy_placement(self):
        """Insert one explicit copy into each forward and backward graph."""
        graphs = []

        def compiler(graph, inputs):
            graphs.append(graph)
            return compile_aten(graph, inputs)

        backend = OffloadBackend(OffloadConfig(max_resident_activation_mb=0), compiler=compiler)
        compiled = torch.compile(lambda value: value.sin().cos().sum(), backend=backend, fullgraph=True)
        compiled(torch.randn(8, requires_grad=True)).backward()
        self.assertEqual(len(graphs), 2)
        for graph in graphs:
            copies = [node for node in graph.graph.nodes if node.target == torch.ops.aten._to_copy.default]
            self.assertEqual(len(copies), 1)
            graph.graph.lint()

    def test_default_inductor_compiler(self):
        backend = OffloadBackend(OffloadConfig(max_resident_activation_mb=0))
        compiled = torch.compile(lambda value: value.sin().cos().sum(), backend=backend, fullgraph=True)
        value = torch.randn(8, requires_grad=True)
        expected = -(value.sin().sin() * value.cos())
        compiled(value).backward()
        torch.testing.assert_close(value.grad, expected)
        self.assertTrue(backend.plans[0].selected)

    def test_network_parameter_gradients(self):
        """Preserve network losses and parameter gradients over repeated backward passes."""
        network = torch.nn.Sequential(
            torch.nn.Linear(32, 64), torch.nn.GELU(),
            torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 8),
        )
        reference = copy.deepcopy(network)
        backend = OffloadBackend(OffloadConfig(max_resident_activation_mb=0), compiler="aot_eager")
        compiled = torch.compile(network, backend=backend, fullgraph=True, dynamic=False)
        for _ in range(3):
            inputs = torch.randn(4, 32)
            actual = compiled(inputs).square().mean()
            expected = reference(inputs).square().mean()
            actual.backward()
            expected.backward()
            torch.testing.assert_close(actual, expected)
            for parameter, baseline in zip(network.parameters(), reference.parameters()):
                torch.testing.assert_close(parameter.grad, baseline.grad)
            network.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
        self.assertTrue(backend.plans[0].selected)

    def test_offload_toggle_preserves_compiled_training_exactly(self):
        """Compare the pass against the same AOT compiler without offload."""
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype), torch.random.fork_rng(devices=[]):
                torch.manual_seed(2026)
                network = torch.nn.Sequential(
                    torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 16),
                ).to(dtype=dtype)
                reference = copy.deepcopy(network)
                baseline = torch.compile(
                    reference, backend=aot_autograd(fw_compiler=compile_aten, bw_compiler=compile_aten),
                    fullgraph=True, dynamic=False,
                )
                backend = OffloadBackend(OffloadConfig(max_resident_activation_mb=0), compiler="aot_eager")
                candidate = torch.compile(network, backend=backend, fullgraph=True, dynamic=False)
                baseline_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, foreach=False)
                candidate_optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3, foreach=False)
                for _ in range(20):
                    inputs = torch.randn(4, 16, dtype=dtype)
                    baseline_optimizer.zero_grad(set_to_none=True)
                    candidate_optimizer.zero_grad(set_to_none=True)
                    expected = baseline(inputs).float().square().mean()
                    actual = candidate(inputs).float().square().mean()
                    expected.backward()
                    actual.backward()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    for parameter, baseline_parameter in zip(network.parameters(), reference.parameters(), strict=True):
                        self.assertIsNotNone(parameter.grad)
                        torch.testing.assert_close(parameter.grad, baseline_parameter.grad, rtol=0, atol=0)
                    baseline_optimizer.step()
                    candidate_optimizer.step()
                    for parameter, baseline_parameter in zip(network.parameters(), reference.parameters(), strict=True):
                        torch.testing.assert_close(parameter, baseline_parameter, rtol=0, atol=0)
                self.assertTrue(backend.plans)
                self.assertTrue(any(plan.selected for plan in backend.plans))
                for parameter, baseline_parameter in zip(network.parameters(), reference.parameters(), strict=True):
                    for name, state in candidate_optimizer.state[parameter].items():
                        torch.testing.assert_close(
                            state, baseline_optimizer.state[baseline_parameter][name], rtol=0, atol=0,
                        )
                torch._dynamo.reset()

    def test_planning_uses_execution_peak_without_running_graph(self):
        """Plan from metadata peaks and preserve required waits through dead-code elimination."""
        for device, masking in (("cpu", True), ("cuda:0", False), ("cuda:0", True)):
            with self.subTest(device=device, masking=masking):
                with FakeTensorMode():
                    inputs = torch.empty(262144, device=device)
                    activation = torch.empty_like(inputs)
                    temporary = torch.empty(4 * 262144, device=device)
                    scalar = torch.empty((), device=device)
                    gradient = torch.empty_like(inputs)
                graph = torch.fx.Graph()
                source = graph.placeholder("inputs")
                source.meta["val"] = inputs
                saved = graph.call_function(torch.ops.aten.sin.default, (source,))
                saved.meta["val"] = activation
                scratch = graph.call_function(torch.ops.aten.zeros.default, ([4 * 262144],))
                scratch.meta["val"] = temporary
                result = graph.call_function(torch.ops.aten.sum.default, (scratch,))
                result.meta["val"] = scalar
                graph.output((result, saved))
                forward = torch.fx.GraphModule({}, graph)
                graph = torch.fx.Graph()
                saved_input = graph.placeholder(saved.name)
                saved_input.meta["val"] = activation
                result = graph.call_function(torch.ops.aten.cos.default, (saved_input,))
                result.meta["val"] = gradient
                graph.output((result,))
                backward = torch.fx.GraphModule({}, graph)
                backend = OffloadBackend(
                    OffloadConfig(max_resident_activation_mb=4,
                                  planner=PeakResidencyPlanner(enable_communication_masking=masking)),
                    async_transfers=True,
                )
                plan = backend.offload_pass.run(forward, backward, 1)
                self.assertLessEqual(plan.saved_bytes, 4 * 1024**2)
                self.assertGreater(plan.activation_peak_bytes, 4 * 1024**2)
                self.assertTrue(plan.selected)
                self.assertLessEqual(plan.resident_peak_bytes, plan.activation_peak_bytes)
                if device != "cpu":
                    reloads = [node for node in backward.graph.nodes
                               if str(node.target) == "hyper_offload.graph_prefetch.default"]
                    self.assertEqual(len(reloads), 1)
                    self.assertEqual(reloads[0].kwargs["device"], torch.device(device))
                    self.assertEqual(len(reloads[0].args), 1)
                    if masking:
                        waits = [node for node in backward.graph.nodes if "graph_wait" in str(node.target)]
                        self.assertEqual(len(waits), 1)
                        self.assertTrue(waits[0].is_impure())
                        backward.graph.eliminate_dead_code()
                        self.assertIn(waits[0], list(backward.graph.nodes))
