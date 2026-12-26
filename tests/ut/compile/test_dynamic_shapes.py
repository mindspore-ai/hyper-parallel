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
"""End-to-end symbolic joint graphs, configuration and runtime shape guards."""

import copy
import gc
import unittest
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_parallel.compile import GraphCompiler, PassConfig
from hyper_parallel.compile.passes.parallel.fsdp_pass import FSDPPass
from hyper_parallel.compile.tracer.graph_tracer import run_traced_graph, trace_model_graph
from hyper_parallel.data.batching import RuntimeInputAdapter, build_online_text_collate_fn
from hyper_parallel.models.build_options import CompileConfig
from hyper_parallel.trainer.base import BaseTrainer


def _loss(model, x, y):
    return ((model(x) - y) ** 2).mean()


def _marked(tensor, dims):
    """Mark final input tensors before the first capture."""
    torch._dynamo.mark_dynamic(tensor, dims)
    return tensor


class TestDynamicShapes(unittest.TestCase):
    """Real forward/backward capture with changing user tensor sizes."""

    def setUp(self) -> None:
        """Create a CPU-only compiler configuration."""
        torch.manual_seed(42)
        self.model = torch.nn.Linear(4, 3)
        self.config = PassConfig(fsdp_enabled=False)

    def _compiler(self, **kwargs):
        return GraphCompiler(self.model, _loss, pass_config=self.config, **kwargs)

    def _assert_step(self, compiler, batch, sequence, dims=None):
        """Compare the compiled loss and gradients with eager for the given input shape."""
        x = torch.randn(batch, sequence, 4)
        y = torch.randn(batch, sequence, 3)
        if dims is not None:
            torch._dynamo.mark_dynamic(x, dims)
            torch._dynamo.mark_dynamic(y, dims)
        self.model.zero_grad()
        actual, _ = compiler.forward_backward(x=x, y=y)
        expected = _loss(self.model, x, y)
        gradients = torch.autograd.grad(expected, tuple(self.model.parameters()))
        torch.testing.assert_close(actual, expected)
        for parameter, gradient in zip(self.model.parameters(), gradients):
            torch.testing.assert_close(parameter.grad, gradient)

    def test_batch_and_sequence_reuse_graph(self):
        """
        Feature: Symbolic graph shape contracts.
        Description: One symbolic graph computes loss and gradients for several shapes.
        Expectation: Dynamic dimensions reuse graphs and static dimensions retain guards.
        """
        compiler = self._compiler(dynamic=True)
        with patch.object(compiler, "compile", wraps=compiler.compile) as compile_spy:
            for batch, sequence in [(2, 5), (3, 7), (4, 3), (2, 9)]:
                self._assert_step(compiler, batch, sequence, [0, 1])
            self.assertEqual(compile_spy.call_count, 1)
        joint = compiler._joint_graph
        for value in joint.example_inputs[:2]:
            for dim in value.shape:
                self.assertIs(type(dim), int)
        self.assertIsInstance(joint.example_inputs[2].shape[0], torch.SymInt)
        self.assertEqual(joint.example_inputs[2].shape[2], 4)

    def test_dynamic_without_marks_keeps_all_dimensions_static(self) -> None:
        """Enabling the dynamic tracer alone does not relax any input sizes."""
        compiler = self._compiler(dynamic=True)
        self._assert_step(compiler, 2, 5)
        for tensor in compiler._joint_graph.example_inputs:
            for dim in tensor.shape:
                self.assertIs(type(dim), int)
        with self.assertRaisesRegex(ValueError, "shape guards"):
            self._assert_step(compiler, 3, 7, [0, 1])

    def test_negative_dims_and_nested_inputs(self):
        """Nested tensor leaves support negative dimension indices."""
        compiler = GraphCompiler(
            self.model, lambda model, batch: _loss(model, batch["items"][0], batch["target"]),
            pass_config=self.config,
            dynamic=True,
        )
        for batch, sequence in [(2, 5), (3, 7)]:
            inputs = {"items": [torch.randn(batch, sequence, 4)], "target": torch.randn(batch, sequence, 3)}
            torch._dynamo.mark_dynamic(inputs["items"][0], [-3, -2])
            torch._dynamo.mark_dynamic(inputs["target"], [0, 1])
            actual, _ = compiler.forward_backward(batch=inputs)
            torch.testing.assert_close(actual, _loss(self.model, inputs["items"][0], inputs["target"]))

    def test_same_sample_sizes_are_independent(self):
        """Unrelated dimensions with equal hints do not acquire equality guards."""
        compiler = GraphCompiler(
            self.model, lambda model, x, z: model(x).mean() + model(z).mean(),
            pass_config=self.config, dynamic=True,
        )
        compiler.forward_backward(x=_marked(torch.randn(3, 4), 0), z=_marked(torch.randn(3, 4), 0))
        x, z = torch.randn(5, 4), torch.randn(7, 4)
        actual, _ = compiler.forward_backward(x=x, z=z)
        torch.testing.assert_close(actual, self.model(x).mean() + self.model(z).mean())

    def test_unmarked_tensor_with_equal_size_stays_static(self) -> None:
        """An equal sample size must not transfer a mark to an unrelated tensor."""
        compiler = GraphCompiler(
            self.model, lambda model, x, z: model(x).mean() + model(z).mean(),
            pass_config=self.config, dynamic=True,
        )
        compiler.forward_backward(x=_marked(torch.randn(3, 4), 0), z=torch.randn(3, 4))
        compiler.forward_backward(x=torch.randn(5, 4), z=torch.randn(3, 4))
        with self.assertRaisesRegex(ValueError, "shape guards"):
            compiler.forward_backward(x=torch.randn(5, 4), z=torch.randn(5, 4))

    def test_online_text_replays_variable_sequence_lengths(self) -> None:
        """Online padding marks model, dense mask and independent loss inputs before capture."""
        def loss(model, model_inputs, labels):
            logits = model(model_inputs["input_ids"]).mean(-1)
            return (logits - labels).square().mean()

        model = torch.nn.Embedding(16, 4)
        base = BaseTrainer.__new__(BaseTrainer)
        base.device = torch.device("cpu")
        base.model_integration = Mock()
        base.collate_fn = build_online_text_collate_fn(pad_to_length=False, max_seq_len=12)
        base.graph_compiler = GraphCompiler(model, loss, pass_config=self.config, dynamic=True)
        with patch.object(base.graph_compiler, "compile", wraps=base.graph_compiler.compile) as capture:
            for length in (6, 12, 8):
                ids = torch.arange(length)
                batch = base.collate_fn([{"input_ids": ids, "labels": ids + 1}])
                batch.pop("cu_seq_lens")
                batch.update(position_ids=ids.unsqueeze(0), shift_labels=batch["labels"],
                             attention_mask=torch.ones(1, 1, length, length, dtype=torch.bool))
                targets = {"labels": batch["labels"].clone()}
                inputs, labels = base._prepare_micro_batch(batch, targets, graph_inputs=True)
                model.zero_grad()
                actual, _ = base.graph_compiler.forward_backward(model_inputs=inputs, labels=labels)
                expected = loss(model, inputs, labels)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(model.weight.grad, torch.autograd.grad(expected, model.weight)[0])
            self.assertEqual(capture.call_count, 1)

    def test_online_text_marks_only_dynamic_graph_with_variable_padding(self) -> None:
        """Fixed padding, static compilation and eager execution preserve unmarked inputs."""
        base = BaseTrainer.__new__(BaseTrainer)
        base.device = torch.device("cpu")
        base.model_integration = Mock()
        for fixed, dynamic, graph in ((True, True, True), (False, False, True), (False, True, False)):
            with self.subTest(fixed=fixed, dynamic=dynamic, graph=graph):
                base.collate_fn = build_online_text_collate_fn(pad_to_length=fixed, max_seq_len=8)
                base.graph_compiler = SimpleNamespace(dynamic=dynamic) if graph else None
                inputs, labels = base._prepare_micro_batch(
                    {"input_ids": torch.ones(2, 8)}, {"labels": torch.zeros(2, 8)}, graph_inputs=graph,
                )
                for tensor in (inputs["input_ids"], labels):
                    self.assertFalse(getattr(tensor, "_dynamo_dynamic_indices", None))

    def test_grad_accumulation_across_shapes(self):
        """Microbatches of different sizes still accumulate gradients."""
        compiler = self._compiler(dynamic=True)
        expected_grads = [torch.zeros_like(parameter) for parameter in self.model.parameters()]
        for batch in (2, 5, 3):
            x, y = torch.randn(batch, 4), torch.randn(batch, 3)
            compiler.forward_backward(x=_marked(x, 0), y=_marked(y, 0))
            grads = torch.autograd.grad(_loss(self.model, x, y), tuple(self.model.parameters()))
            for expected, grad in zip(expected_grads, grads):
                expected.add_(grad)
        for parameter, expected in zip(self.model.parameters(), expected_grads):
            torch.testing.assert_close(parameter.grad, expected)

    def test_optimizer_updates_match_eager(self):
        """Live state survives variable-length optimizer steps."""
        reference = copy.deepcopy(self.model)
        optimizer = torch.optim.Adam(reference.parameters(), lr=1e-3, foreach=False)
        graph_optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3, foreach=False)
        compiler = self._compiler(dynamic=True)
        for batch, sequence in [(2, 5), (3, 7), (4, 3)]:
            x, y = torch.randn(batch, sequence, 4), torch.randn(batch, sequence, 3)
            actual, _ = compiler.forward_backward(x=_marked(x, [0, 1]), y=_marked(y, [0, 1]))
            expected = _loss(reference, x, y)
            expected.backward()
            torch.testing.assert_close(actual, expected)
            graph_optimizer.step()
            graph_optimizer.zero_grad()
            optimizer.step()
            optimizer.zero_grad()
            for parameter, ref in zip(self.model.parameters(), reference.parameters()):
                torch.testing.assert_close(parameter, ref)

    def test_python_shape_branch_is_guarded(self):
        """
        Feature: Symbolic graph shape contracts.
        Description: A branch chosen while tracing must not silently run for incompatible sizes.
        Expectation: Dynamic dimensions reuse graphs and static dimensions retain guards.
        """
        def train(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
            """Evaluate the parameterized loss for the dynamic input."""
            loss = model(x).sum()
            return loss * 2 if x.shape[0] > 3 else loss * 3

        compiler = GraphCompiler(self.model, train, pass_config=self.config, dynamic=True)
        compiler.forward_backward(x=_marked(torch.randn(5, 4), 0))
        x = torch.randn(7, 4)
        actual, _ = compiler.forward_backward(x=x)
        torch.testing.assert_close(actual, train(self.model, x))
        before = self.model.weight.grad.clone()
        with self.assertRaisesRegex(ValueError, "shape guards"):
            compiler.forward_backward(x=torch.randn(2, 4))
        torch.testing.assert_close(self.model.weight.grad, before)

    def test_producer_marks_only_symbolize_selected_input_dims(self):
        """Marks enable the same selective capture with either dynamic setting."""
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                compiler = self._compiler(dynamic=dynamic)
                self._assert_step(compiler, 2, 5, 0)
                self._assert_step(compiler, 3, 5)
                with self.assertRaisesRegex(ValueError, "shape guards"):
                    self._assert_step(compiler, 3, 7)

    def test_mark_dynamic_range_survives_unmarked_replay(self):
        """Both explicit bounds remain effective for unmarked inputs after tracing."""
        compiler = self._compiler(dynamic=True)
        x, y = torch.randn(3, 5, 4), torch.randn(3, 5, 3)
        torch._dynamo.mark_dynamic(x, 0, min=2, max=4)
        torch._dynamo.mark_dynamic(y, 0)
        compiler.compile(x=x, y=y)
        for batch in (2, 4):
            self._assert_step(compiler, batch, 5)
        for batch in (1, 8):
            with self.assertRaisesRegex(ValueError, "mark_dynamic bounds"):
                compiler.forward_backward(x=torch.randn(batch, 5, 4), y=torch.randn(batch, 5, 3))

    def test_related_sizes_are_guarded(self):
        """Broadcast-incompatible label sizes fail before graph execution."""
        compiler = self._compiler(dynamic=True)
        self._assert_step(compiler, 2, 5, [0, 1])
        with self.assertRaisesRegex(ValueError, "shape guards"):
            compiler.forward_backward(x=torch.randn(3, 7, 4), y=torch.randn(2, 7, 3))

    def test_zero_one_specialization_is_guarded(self):
        """Torch's size-one specialization is reported instead of silently reused."""
        compiler = self._compiler(dynamic=True)
        self._assert_step(compiler, 1, 5, 0)
        with self.assertRaisesRegex(ValueError, "sizes 0/1"):
            self._assert_step(compiler, 2, 5)

    def test_metadata_and_constants_are_guarded(self):
        """Dtype, rank and captured Python constants cannot change underneath a graph."""
        compiler = GraphCompiler(self.model, lambda model, x, scale: model(x).mean() * scale,
                                 pass_config=self.config, dynamic=True)
        compiler.forward_backward(x=_marked(torch.randn(2, 4), 0), scale=2)
        for inputs in [
            {"x": torch.randn(3, 4), "scale": 3},
            {"x": torch.randn(3, 4, dtype=torch.float64), "scale": 2},
            {"x": torch.randn(3, 2, 4), "scale": 2},
        ]:
            with self.subTest(inputs=inputs):
                with self.assertRaisesRegex(ValueError, "rank, dtype"):
                    compiler.forward_backward(**inputs)

    def test_stride_is_guarded(self):
        """Changing layout cannot invalidate traced view/reshape assumptions."""
        compiler = self._compiler(dynamic=True)
        compiler.forward_backward(x=_marked(torch.randn(2, 4), 0), y=_marked(torch.randn(2, 3), 0))
        with self.assertRaisesRegex(ValueError, "shape guards"):
            compiler.forward_backward(x=torch.randn(4, 3).t(), y=torch.randn(3, 3))

    def test_aliases_share_marks_and_alias_changes_fail(self):
        """Aliases share dimension marks and retain identity guards."""
        compiler = GraphCompiler(self.model, lambda model, x, z: (model(x) + model(z)).mean(),
                                 pass_config=self.config, dynamic=True)
        for shape in [(2, 5, 4), (3, 7, 4)]:
            value = _marked(torch.randn(*shape), [0, 1])
            actual, _ = compiler.forward_backward(x=value, z=value)
            torch.testing.assert_close(actual, (2 * self.model(value)).mean())
        with self.assertRaisesRegex(ValueError, "aliasing"):
            compiler.forward_backward(x=value, z=value.clone())

    def test_sample_storage_is_not_retained(self):
        """Runtime guards retain only metadata and fake tensors."""
        compiler = self._compiler(dynamic=True)
        x, y = torch.randn(2, 4), torch.randn(2, 3)
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_dynamic(y, 0)
        references = weakref.ref(x), weakref.ref(y)
        compiler.compile(x=x, y=y)
        del x, y
        gc.collect()
        self.assertTrue(all(reference() is None for reference in references))

    def test_static_default_unchanged(self):
        """
        Feature: Symbolic graph shape contracts.
        Description: Opting out retains concrete tensor metadata and no symbolic guards.
        Expectation: Dynamic dimensions reuse graphs and static dimensions retain guards.
        """
        compiler = self._compiler()
        self._assert_step(compiler, 2, 5)
        self.assertIsNone(compiler._joint_graph.input_guards.shape_env)
        for dim in compiler._joint_graph.example_inputs[2].shape:
            self.assertIs(type(dim), int)

    def test_pp_rejected_before_tracing(self):
        """Unsupported pipeline mode fails without mutating model state."""
        compiler = GraphCompiler(self.model, _loss, pass_config=PassConfig(pp_enabled=True), dynamic=True)
        with patch("hyper_parallel.compile.compiler.trace_model_graph") as tracer:
            with self.assertRaisesRegex(ValueError, "pipeline parallel"):
                compiler.compile(x=torch.randn(2, 4), y=torch.randn(2, 3))
            tracer.assert_not_called()

    def test_pp_rejects_marked_inputs_before_tracing(self):
        """A producer mark cannot bypass the dynamic pipeline restriction."""
        compiler = GraphCompiler(self.model, _loss, pass_config=PassConfig(pp_enabled=True))
        x = torch.randn(2, 4)
        torch._dynamo.mark_dynamic(x, 0)
        with patch("hyper_parallel.compile.compiler.trace_model_graph") as tracer:
            with self.assertRaisesRegex(ValueError, "pipeline parallel"):
                compiler.compile(x=x, y=torch.randn(2, 3))
            tracer.assert_not_called()

    def test_buffer_shapes_stay_static(self):
        """
        Feature: Symbolic graph shape contracts.
        Description: Model buffers keep fixed dimensions even when user dims are symbolic.
        Expectation: Dynamic dimensions reuse graphs and static dimensions retain guards.
        """
        model = torch.nn.Sequential(torch.nn.Linear(4, 3))
        model.register_buffer("offset", torch.ones(3))
        joint = trace_model_graph(model, lambda m, x: (m(x) + m.offset).mean(),
                                  {"x": _marked(torch.randn(2, 4), 0)}, dynamic=True)
        for tensor in joint.example_inputs[:joint.graph_module.num_state_inputs]:
            for dim in tensor.shape:
                self.assertIs(type(dim), int)
        x = torch.randn(5, 4)
        actual, _, _ = run_traced_graph(joint, model, {"x": x})
        torch.testing.assert_close(actual, (model(x) + model.offset).mean())

    def test_fsdp_pass_preserves_symbolic_inputs(self):
        """Parameter sharding leaves dynamic user metadata and guards intact."""
        model = torch.nn.Linear(4, 4)
        joint = trace_model_graph(model, lambda m, x: m(x).square().mean(),
                                  {"x": _marked(torch.randn(3, 4), 0)}, dynamic=True)
        with patch("hyper_parallel.compile.passes.parallel.fsdp_pass.dist") as distributed, \
                patch("hyper_parallel.compile.passes.parallel.fsdp_pass._resolve_process_group"):
            distributed.is_initialized.return_value = True
            distributed.get_world_size.return_value = 2
            distributed.get_rank.return_value = 0
            FSDPPass().run(joint.graph_module, PassConfig(fsdp_degree=2), model=model, fsdp_group_name="fsdp")
        joint.graph_module.graph.lint()
        self.assertEqual(tuple(model.weight.shape), (2, 4))
        joint.input_guards.refresh()
        joint.input_guards.validate([torch.randn(7, 4)])
        self.assertTrue(any("all_gather" in str(node.target) for node in joint.graph_module.graph.nodes))

    def test_basetrainer_inherits_dynamic_config(self):
        """
        Feature: Dynamic joint-graph training.
        Description: Existing BaseTrainer construction and step paths pass the new configuration through.
        Expectation: Losses, gradients and public contracts remain correct.
        """
        class KeywordModel(torch.nn.Module):
            def __init__(self) -> None:
                """Create a keyword-compatible linear model."""
                super().__init__()
                self.linear = torch.nn.Linear(4, 3)

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
                """Apply the model to a variable-shape input."""
                del use_cache
                return self.linear(input_ids)

        base = BaseTrainer.__new__(BaseTrainer)
        base.model_integration = Mock(spec=["record_batch"])
        runtime_adapter = Mock(spec=RuntimeInputAdapter)
        runtime_adapter.prepare_graph_inputs.side_effect = lambda inputs: inputs
        base.get_batch = SimpleNamespace(runtime_input_adapter=runtime_adapter)
        base.config = SimpleNamespace(
            compile=CompileConfig(enabled=True, use_joint_graph=True, dynamic=True),
            accelerator=SimpleNamespace(tp_size=1, sequence_parallel=False, loss_parallel=False),
            fsdp_config=SimpleNamespace(dp_shard_size=1, edp_shard_size=1),
            training=SimpleNamespace(empty_cache_before_backward=False),
        )
        base.model, base.device, base.mesh, base.state = KeywordModel(), torch.device("cpu"), None, None
        base.model_fwd_context = nullcontext()
        base.current_token_counts = {"foundation_tokens": torch.tensor(4)}
        base.step_token_counts = {"foundation_tokens": torch.tensor(8)}

        def postforward(
            outputs: torch.Tensor, labels: torch.Tensor, *,
            current_token_counts: dict,
        ) -> tuple:
            """Build the scalar loss and named diagnostics."""
            del current_token_counts
            loss = ((outputs - labels) ** 2).mean()
            return loss, {"main": loss.detach()}

        base.postforward = postforward
        base._build_graph_compiler()
        runtime_adapter.configure_graph_inputs.assert_called_once_with(
            base.config.compile, model=base.model, batch_runtime=base.get_batch,
        )
        self.assertTrue(base.graph_compiler.dynamic)
        with patch.object(base.graph_compiler, "compile", wraps=base.graph_compiler.compile) as compile_spy:
            for batch, sequence in [(2, 5), (3, 7)]:
                x, y = torch.randn(batch, sequence, 4), torch.randn(batch, sequence, 3)
                torch._dynamo.mark_dynamic(x, [0, 1])
                torch._dynamo.mark_dynamic(y, [0, 1])
                base.model.zero_grad()
                actual, losses = base.forward_backward_step({"input_ids": x}, loss_inputs={"labels": y})
                expected, _ = postforward(
                    base.model(x), y,
                    current_token_counts=base.current_token_counts,
                )
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(losses["main"], expected.detach())
                gradients = torch.autograd.grad(expected, tuple(base.model.parameters()))
                for parameter, gradient in zip(base.model.parameters(), gradients):
                    torch.testing.assert_close(parameter.grad, gradient)
            self.assertEqual(compile_spy.call_count, 1)


    def test_basetrainer_token_weights_are_runtime_inputs(self):
        """
        Feature: Dynamic joint-graph training.
        Description: Changing token counts updates the loss and gradients without retracing.
        Expectation: Losses, gradients and public contracts remain correct.
        """
        for mode in ("eager", "static", "dynamic"):
            with self.subTest(mode=mode):
                self._assert_basetrainer_token_weights(mode)

    def _assert_basetrainer_token_weights(self, mode: str) -> None:
        """Compare live token weighting with the original eager loss formula."""
        class KeywordModel(torch.nn.Linear):
            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
                """Apply the model to a variable-shape input."""
                del use_cache
                return super().forward(input_ids)

        base = BaseTrainer.__new__(BaseTrainer)
        base.model_integration = Mock(spec=["record_batch"])
        base.config = SimpleNamespace(training=SimpleNamespace(empty_cache_before_backward=False))
        base.model = KeywordModel(4, 3)
        base.device, base.state = torch.device("cpu"), None
        base.mesh = SimpleNamespace(dp_cp_mesh=None, sequence_parallel=False, dp_size=1, cp_size=1)
        base.model_fwd_context = nullcontext()
        base.model_bwd_context = nullcontext()
        base.loss_fn = lambda model_output, labels: (model_output - labels).square().mean()
        compiler = GraphCompiler(base.model, base._graph_train_fn,
                                 pass_config=self.config, dynamic=mode == "dynamic")
        base.graph_compiler = None if mode == "eager" else compiler

        with patch.object(compiler, "compile", wraps=compiler.compile) as compile_spy:
            batches = [(2, 2), (2, 0), (2, 6), (2 if mode == "static" else 3, 3)]
            for batch, count in batches:
                x, y = torch.randn(batch, 4), torch.randn(batch, 3)
                if mode == "dynamic":
                    torch._dynamo.mark_dynamic(x, 0)
                    torch._dynamo.mark_dynamic(y, 0)
                base.current_token_counts = {"foundation_tokens": torch.tensor(count)}
                base.step_token_counts = {}
                base.model.zero_grad()
                actual, losses = base.forward_backward_step({"input_ids": x}, loss_inputs={"labels": y})
                expected = (base.model(x) - y).square().mean() * count
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(losses["foundation_loss"], expected)
                gradients = torch.autograd.grad(expected, tuple(base.model.parameters()))
                for parameter, gradient in zip(base.model.parameters(), gradients):
                    torch.testing.assert_close(parameter.grad, gradient)
            self.assertEqual(compile_spy.call_count, 0 if mode == "eager" else 1)


    def test_causal_label_padding_preserves_dynamic_length(self):
        """
        Feature: Symbolic graph shape contracts.
        Description: The standard shifted-label CE path must not specialize token length.
        Expectation: Dynamic dimensions reuse graphs and static dimensions retain guards.
        """
        model = torch.nn.Sequential(torch.nn.Embedding(32, 8), torch.nn.Linear(8, 32))

        def causal_loss(module: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            """Compute cross entropy with dynamically shifted labels."""
            shifted = torch.nn.functional.pad(y, (0, 1), value=-100)[..., 1:].contiguous()
            return torch.nn.functional.cross_entropy(module(x).flatten(0, 1), shifted.flatten())

        compiler = GraphCompiler(model, causal_loss, pass_config=self.config, dynamic=True)
        for length in (5, 7, 11):
            x, y = (torch.randint(0, 32, (1, length)) for _ in range(2))
            model.zero_grad()
            actual, _ = compiler.forward_backward(x=_marked(x, 1), y=_marked(y, 1))
            expected = causal_loss(model, x, y)
            torch.testing.assert_close(actual, expected)
            gradients = torch.autograd.grad(expected, tuple(model.parameters()))
            for parameter, gradient in zip(model.parameters(), gradients):
                torch.testing.assert_close(parameter.grad, gradient)
        self.assertFalse(any(node.target == torch.ops.aten.constant_pad_nd.default
                             for node in compiler._joint_graph.graph_module.graph.nodes))
