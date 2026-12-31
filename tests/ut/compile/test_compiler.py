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
"""Unit tests for ``hyper_parallel.compile.compiler.GraphCompiler``.

Covers the compiler surface:

1. Single-process ``forward_backward`` (no ``torch.distributed`` init): the
   graph is compiled lazily on the first call and runs as plain graph mode,
   because ``FSDPPass`` early-returns when distributed is not up.
2. ``compile`` with ``fsdp_enabled=True`` and *no* dist does not raise.
3. Gradient semantics: accumulation across calls (sums into ``param.grad``)
   and the refusal to assign on a graph/live-model trainable mismatch.
4. ``_init_device_mesh`` both branches (fallback 1-D mesh over the world, and
   the external automodel ``MeshContext`` path that back-fills ``fsdp_degree``
   and registers the FSDP sub-group) -- exercised via mocks so no real
   backend is needed.
5. ``to()`` (device move).

Tracing uses a tiny ``nn.Linear`` model and the same joint-graph capture the
tracer tests validate; only the compiler wiring is asserted here.
"""

import math
import os
import random
from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from hyper_parallel.compile.compiler import GraphCompiler
from hyper_parallel.compile.pass_config import PassConfig
from hyper_parallel.compile.replica_gradients import ReplicaGradients, ReplicaLayout
from hyper_parallel.compile.tracer.graph_tracer import run_traced_graph
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressed_sparse_attention2 import (
    SharedCompressedAttentionState,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import GraphPackedSequence
from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.models._transformers.checkpoint_loader import CheckpointManager
from hyper_parallel.models.build_options import FSDP2Config, FSDP2MixedPrecisionConfig
from hyper_parallel.trainer.base import BaseTrainer
from tests.torch.compile._fsdp_gradient import ViewGradient

os.environ["HYPER_PARALLEL_PLATFORM"] = "torch"


def _make_model() -> nn.Linear:
    """A tiny CPU-linear model; tracing is cheap and deterministic."""
    return nn.Linear(4, 4)


def _mse_train_fn(model, *, x, y) -> torch.Tensor:
    """Training function: mean-squared error between prediction and target."""
    return ((model(x) - y) ** 2).mean()


def _fixed_batch():
    """A deterministic ``(input, label)`` batch (same tensors every call)."""
    torch.manual_seed(7)
    return torch.randn(2, 4), torch.randn(2, 4)


class TestGraphCompilerForwardBackward(unittest.TestCase):
    """``compile`` / lazy ``forward_backward`` without distributed."""

    def test_static_input_guards(self) -> None:
        """Reject changed constants or tensor metadata before a static graph runs."""
        model = _make_model()
        compiler = GraphCompiler(model, lambda model, x, scale: model(x).sum() * scale)
        x, _ = _fixed_batch()
        compiler.compile(x=x, scale=2)
        for value, scale in ((x, 3), (x, 2.0), (x[:1], 2), (x.double(), 2), (x.T.contiguous().T, 2)):
            with self.subTest(scale=scale, shape=value.shape, dtype=value.dtype, stride=value.stride()):
                with self.assertRaisesRegex(ValueError, "Graph input"):
                    compiler.forward_backward(x=value, scale=scale)
        self.assertIsNone(model.weight.grad)
        loss, _ = compiler.forward_backward(x=x.clone(), scale=2)
        torch.testing.assert_close(loss, model(x).sum() * 2)

    def test_tensor_dispatch_flags(self) -> None:
        """Reject flag changes that can specialize Python branches during tracing."""
        complex_input = torch.ones(4, dtype=torch.complex64)
        with torch.inference_mode():
            inference_input = torch.ones(4)
        for flag, sample, changed in (
            ("is_conj", complex_input, complex_input.conj()),
            ("is_neg", complex_input.imag, complex_input.conj().imag),
            ("is_inference", torch.ones(4), inference_input),
        ):
            with self.subTest(flag=flag):
                model = _make_model()

                def train_fn(model, x, attribute=flag):
                    return model.weight.sum() * (2 if getattr(x, attribute)() else 1)

                compiler = GraphCompiler(model, train_fn)
                compiler.compile(x=sample)
                with self.assertRaisesRegex(ValueError, "Graph input"):
                    compiler.forward_backward(x=changed)
                self.assertIsNone(model.weight.grad)

    def test_packed_position_cache_replay(self) -> None:
        """Trace the real version-aware cache and replay with updated positions."""
        device = torch.device("cpu")
        packed = GraphPackedSequence(torch.tensor([0, 4, 8], dtype=torch.int32), 0, 8, 8).prepare(device, (2,))
        packed.prepare_graph_packing_geometry(device)

        def train_fn(model, x, packing):
            embeddings = (x, x)
            positions = packing.cached_compressed_positions(2, embeddings)
            if positions is None:
                positions = tuple(value[::2] for value in embeddings)
                packing.cache_compressed_positions(2, embeddings, positions)
            return model.weight.sum() * positions[0].sum()

        model = _make_model()
        compiler = GraphCompiler(model, train_fn)
        x = torch.ones(8)
        compiler.compile(x=x, packing=packed)
        x.add_(1)
        compiler.forward_backward(x=x, packing=packed)
        torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, 8))

    def test_tensor_subclass_specialization(self) -> None:
        """A frozen Parameter can share every ordinary tensor flag with a plain input."""
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                model = _make_model()

                def train_fn(model, x):
                    return model.weight.sum() * (2 if isinstance(x, nn.Parameter) else 1)

                compiler = GraphCompiler(model, train_fn, dynamic=dynamic)
                compiler.compile(x=torch.ones(4))
                with self.assertRaisesRegex(ValueError, "tensor type"):
                    compiler.forward_backward(x=nn.Parameter(torch.ones(4), requires_grad=False))
                self.assertIsNone(model.weight.grad)

    def test_signed_zero_constant(self) -> None:
        """Distinguish both signs of zero when a Python constant is folded."""
        model = _make_model()
        compiler = GraphCompiler(model, lambda model, scale: model.weight.sum() * math.copysign(1., scale))
        compiler.compile(scale=0.0)
        with self.assertRaisesRegex(ValueError, "Python constant"):
            compiler.forward_backward(scale=-0.0)
        self.assertIsNone(model.weight.grad)
        loss, _ = compiler.forward_backward(scale=0.0)
        torch.testing.assert_close(loss, model.weight.sum())

    def test_model_state_aliases(self) -> None:
        """Reject shared parameters and buffer views both at trace time and replay."""
        model = _make_model()
        model.register_buffer("cache", torch.ones(4, 4))
        for value in (model.weight, model.cache.view_as(model.cache)):
            with self.subTest(requires_grad=value.requires_grad):
                compiler = GraphCompiler(model, lambda model, x: (model.weight * x).sum())
                with self.assertRaisesRegex(ValueError, "aliases model"):
                    compiler.compile(x=value)
                compiler.compile(x=value.clone())
                with self.assertRaisesRegex(ValueError, "aliases model"):
                    compiler.forward_backward(x=value)
                self.assertIsNone(model.weight.grad)

    def test_static_storage_aliases(self) -> None:
        """Guard storage sharing independently of tensor identity and allocation."""
        def loss_fn(model, x, y):
            shared = x.untyped_storage() is y.untyped_storage()
            return model.weight.sum() * (2 if shared else 1)

        x, y = torch.ones(4, 4).chunk(2)
        for shared in (True, False):
            with self.subTest(shared=shared):
                model = _make_model()
                compiler = GraphCompiler(model, loss_fn)
                compiler.compile(x=x, y=y if shared else y.clone())
                with self.assertRaisesRegex(ValueError, "aliasing"):
                    compiler.forward_backward(x=x, y=y.clone() if shared else y)
                self.assertIsNone(model.weight.grad)
                left, right = torch.ones(4, 4).chunk(2)
                if not shared:
                    right = right.clone()
                loss, _ = compiler.forward_backward(x=left, y=right)
                torch.testing.assert_close(loss, loss_fn(model, left, right))

    def test_replay_with_different_input_views(self) -> None:
        """Logical inputs may move between slices of different allocations."""
        model = _make_model()
        compiler = GraphCompiler(model, lambda model, x: model(x).sum())
        compiler.compile(x=torch.ones(4, 4)[:2])
        second = torch.randn(8, 4)[3:5]
        loss, _ = compiler.forward_backward(x=second)
        torch.testing.assert_close(loss, model(second).sum())

    def test_swapped_trainable_parameters(self) -> None:
        """Changing trainable names with equal shapes and counts must fail before execution."""
        model = nn.Module()
        model.a = nn.Parameter(torch.ones(()))
        model.b = nn.Parameter(torch.ones(()), requires_grad=False)
        compiler = GraphCompiler(model, lambda model, x: model.a * x + model.b * x * 5)
        x = torch.tensor(2.)
        compiler.compile(x=x)
        model.a.requires_grad_(False)
        model.b.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "Trainable parameter names"):
            compiler.forward_backward(x=x)
        self.assertIsNone(model.b.grad)

    def test_deferred_writeback_skips_unused_gradients(self) -> None:
        """Accumulate two microbatches without cloning an unused gradient."""
        model = _make_model()
        model.extra = nn.Parameter(torch.ones(()))
        compiler = GraphCompiler(model, lambda model, x: model(x).sum())
        x, _ = _fixed_batch()
        compiler.set_requires_replica_sync(False)
        compiler.compile(x=x)
        joint = compiler._joint_graph
        joint.graph_module.meta["deferred_replica_gradients"] = dict.fromkeys(range(3), (None, "sum"))
        compiler._init_replica_gradients()
        compiler.forward_backward(x=x)
        self.assertIsNone(model.bias.grad)
        compiler.set_requires_replica_sync(True)
        compiler.forward_backward(x=x)
        torch.testing.assert_close(model.bias.grad, torch.full_like(model.bias, 2 * x.size(0)))
        self.assertIsNone(model.extra.grad)

    def test_unused_gradient_preserves_adamw_semantics(self) -> None:
        """AdamW must skip unused weights and still decay weights with a real zero gradient."""
        model = _make_model()
        model.extra = nn.Parameter(torch.ones(()))
        # TorchNPU can probe the device during foreach selection even for CPU parameters.
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.1, foreach=False, fused=False)
        compiler = GraphCompiler(model, lambda model, x: model(x).sum() * 0, device=torch.device("cpu"))
        x, _ = _fixed_batch()
        with torch.no_grad():
            weight = model.weight.clone()
        compiler.forward_backward(x=x)
        self.assertIsNone(model.extra.grad)
        optimizer.step()
        torch.testing.assert_close(model.extra, torch.ones(()))
        self.assertNotIn(model.extra, optimizer.state)
        torch.testing.assert_close(model.weight, weight * 0.99)
        model.extra.grad = torch.tensor(3.)
        compiler.forward_backward(x=x)
        torch.testing.assert_close(model.extra.grad, torch.tensor(3.))

    def test_compile_preserves_python_rng_on_success_and_failure(self) -> None:
        """Feature: Recompilation preserves the checkpoint random stream.

        Description: A graph pass consumes Python randomness, optionally failing.
        Expectation: Compilation restores the exact RNG state on either path.
        """
        for fail in (False, True):
            with self.subTest(fail=fail):
                model = _make_model()
                x, y = _fixed_batch()
                compiler = GraphCompiler(model, _mse_train_fn, device=torch.device("cpu"))

                def _pass_run(graph, *, should_fail: bool = fail, **_kwargs):
                    """Consume compiler-only randomness before returning or failing."""
                    random.random()
                    if should_fail:
                        raise RuntimeError("pass failed")
                    return graph

                state = random.getstate()
                with patch("hyper_parallel.compile.compiler.PassPipeline.run", side_effect=_pass_run):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "pass failed"):
                            compiler.compile(x=x, y=y)
                    else:
                        compiler.compile(x=x, y=y)
                self.assertEqual(random.getstate(), state)

    def test_failed_restore_hook_prevents_first_and_subsequent_graph_execution(self) -> None:
        """Feature: Fail closed on post-compile restore errors.

        Description: A registered restore hook raises after the graph passes finish.
        Expectation: Neither the first nor subsequent calls execute the compiled graph.
        """
        model = _make_model()
        x, y = _fixed_batch()
        compiler = GraphCompiler(model, _mse_train_fn, device=torch.device("cpu"))
        restore = MagicMock(side_effect=RuntimeError("optimizer load failed"))
        compiler.add_post_compile_hook(restore)
        with patch.object(compiler, "_run_graph") as run:
            with self.assertRaisesRegex(RuntimeError, "optimizer load failed"):
                compiler.forward_backward(x=x, y=y)
            with self.assertRaisesRegex(RuntimeError, "post-compile initialization failed"):
                compiler.forward_backward(x=x, y=y)
            with self.assertRaisesRegex(RuntimeError, "post-compile initialization failed"):
                compiler.add_post_compile_hook(MagicMock())
        restore.assert_called_once()
        run.assert_not_called()

    def test_restore_hook_precedes_first_graph_execution(self) -> None:
        """Feature: Restore before the first graph execution.

        Description: Register a restore hook and execute two forward/backward calls.
        Expectation: The hook runs once with final layouts and no accumulated gradients.
        """
        model = _make_model()
        x, y = _fixed_batch()
        compiler = GraphCompiler(model, _mse_train_fn, device=torch.device("cpu"))
        calls = []

        def restore() -> None:
            """Check the restore boundary before the first actual backward."""
            self.assertTrue(compiler.is_compiled)
            self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
            calls.append("restore")

        compiler.add_post_compile_hook(restore)
        compiler.forward_backward(x=x, y=y)
        compiler.forward_backward(x=x, y=y)
        self.assertEqual(calls, ["restore"])
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))

    def test_unit_bindings_reach_passes_with_tied_expert(self) -> None:
        """Claim nested experts before the root and keep every alias on EDP."""
        model = nn.Module()
        model.dense = nn.Linear(4, 4, bias=False)
        model.mlp = nn.Module()
        model.mlp.experts = nn.Linear(4, 4, bias=False)
        model.tied_expert = model.mlp.experts.weight
        dense = init_device_mesh("cpu", (4, 1), mesh_dim_names=("fsdp_shard", "tp"),
                                 rank_list=(0, 1, 2, 3), init_backend=False)
        expert = init_device_mesh("cpu", (2, 2), mesh_dim_names=("edp_shard", "ep"),
                                  rank_list=(0, 1, 2, 3), init_backend=False)
        compiler = GraphCompiler(
            model, _mse_train_fn, PassConfig(fsdp_enabled=True), device=torch.device("cpu"),
            trainer_config=SimpleNamespace(fsdp_config=FSDP2Config(dp_shard_size=4, edp_shard_size=2)),
            mesh_context=MeshContext(fsdp_non_moe_mesh=dense, fsdp_moe_mesh=expert, dp_size=4, ep_size=2),
            source_shard_info={"dense.weight": ((Replicate(),), dense["tp"]),
                               "mlp.experts.weight": ((Shard(0),), expert["ep"])},
        )
        with patch.object(compiler, "_register_mesh_group") as register:
            compiler._bind_parameter_meshes()
            kwargs = compiler._build_pass_kwargs()
        groups = kwargs["fsdp_plan"].params
        registered = {call.args[0]: call.args[1] for call in register.call_args_list}
        self.assertEqual(len(registered), 2)
        self.assertEqual(groups["tied_expert"], groups["mlp.experts.weight"])
        self.assertEqual(groups["tied_expert"].degree, 2)
        self.assertEqual(groups["dense.weight"].degree, 4)
        self.assertIs(registered[groups["tied_expert"].group_name], expert["edp_shard"])
        self.assertIs(registered[groups["dense.weight"].group_name], dense["fsdp_shard"])
        order = compiler._parameter_order
        self.assertEqual(order["tied_expert"], order["mlp.experts.weight"])
        self.assertNotEqual(order["dense.weight"][0], order["tied_expert"][0])
        self.assertIs(model.tied_expert, model.mlp.experts.weight)
        self.assertFalse(hasattr(model, "hsdp_scheduler"))
        self.assertFalse(hasattr(model.mlp.experts, "hsdp_scheduler"))

    def test_unit_bindings_preserve_hsdp_replica_reduction(self) -> None:
        """Feature: HSDP unit policies retain both gradient communication axes.

        Description: Bind a dense parameter on two replicas of two shards.
        Expectation: The per-parameter plan reuses the dense mesh's orthogonal replica group.
        """
        model = nn.Sequential(_make_model())
        mesh = init_device_mesh(
            "cpu", (2, 2, 1), mesh_dim_names=("fsdp_replicate", "fsdp_shard", "tp"),
            rank_list=(0, 1, 2, 3), init_backend=False,
        )
        context = MeshContext(fsdp_non_moe_mesh=mesh, dp_size=2, cp_size=2,
                              dp_shard_size=2, dp_replicate_size=2)
        compiler = GraphCompiler(
            model, _mse_train_fn, PassConfig(fsdp_enabled=True), device="cpu",
            trainer_config=SimpleNamespace(fsdp_config=FSDP2Config(dp_shard_size=2, wrapper_class=["Linear"])),
            mesh_context=context,
        )
        with patch.object(compiler, "_register_mesh_group") as register:
            compiler._init_device_mesh(context)
            compiler._bind_parameter_meshes()
            plan = compiler._build_fsdp_plan()
        registered = {call.args[0]: call.args[1] for call in register.call_args_list}
        for name in ("0.weight", "0.bias"):
            spec = plan.spec(name)
            self.assertEqual((spec.degree, spec.replicate_degree), (2, 2))
            self.assertEqual(spec.replicate_group_name, "dp_replicate")
            self.assertEqual(tuple(registered[spec.group_name].rank_list), (0, 1))
            self.assertEqual(tuple(registered[spec.replicate_group_name].rank_list), (0, 2))
        self.assertEqual(sum(call.args[0] == "dp_replicate" for call in register.call_args_list), 1)

    def test_singleton_shard_reduces_only_on_replica_group(self) -> None:
        """A singleton shard keeps full parameters and only schedules replica SUMs."""
        mesh = init_device_mesh(
            "cpu", (2, 1, 1), mesh_dim_names=("fsdp_replicate", "fsdp_shard", "tp"),
            rank_list=(0, 1), init_backend=False,
        )
        context = MeshContext(fsdp_non_moe_mesh=mesh, dp_size=1, cp_size=2, dp_shard_size=1, dp_replicate_size=2)
        config = SimpleNamespace(fsdp_config=FSDP2Config(dp_shard_size=1, edp_shard_size=1, wrapper_class=["Linear"]))
        compiler = GraphCompiler(
            nn.Sequential(_make_model()), _mse_train_fn, device="cpu", trainer_config=config,
            mesh_context=context, source_shard_info={},
        )
        self.assertTrue(compiler.pass_config.fsdp_enabled)
        override = GraphCompiler(_make_model(), _mse_train_fn, PassConfig(fsdp_enabled=False),
                                 device="cpu", trainer_config=config, mesh_context=context)
        self.assertFalse(override.pass_config.fsdp_enabled)
        x, y = _fixed_batch()
        with patch.object(compiler, "_register_mesh_group"), \
                patch("hyper_parallel.compile.compiler.dist") as dist, \
                patch("hyper_parallel.compile.passes.parallel.fsdp_pass.dist", dist):
            dist.is_initialized.return_value = True
            dist.get_world_size.return_value = 2
            compiler.compile(x=x, y=y)
        plan = compiler._build_fsdp_plan()
        for name in ("0.weight", "0.bias"):
            spec = plan.spec(name)
            self.assertEqual((spec.mode, spec.degree), ("replicate", 1))
            self.assertEqual((spec.replicate_group_name, spec.replicate_degree), ("dp_replicate", 2))
        graph = compiler._joint_graph.graph_module
        self.assertFalse(graph.fsdp_sharded_param_names)
        self.assertNotIn("all_gather", graph.code)
        self.assertNotIn("reduce_scatter", graph.code)
        self.assertEqual(graph.meta["deferred_replica_gradients"],
                         {0: ("dp_replicate", "sum"), 1: ("dp_replicate", "sum")})

    def test_external_parameters_rejected_before_compile_side_effects(self) -> None:
        """Reject external parameters at explicit and lazy graph entry points."""
        x, y = _fixed_batch()
        for fsdp_enabled in (False, True):
            for entry_point in ("compile", "forward_backward"):
                with self.subTest(fsdp_enabled=fsdp_enabled, entry_point=entry_point):
                    model = _make_model()
                    compiler = GraphCompiler(
                        model, _mse_train_fn, PassConfig(fsdp_enabled=fsdp_enabled, ac_mode="full"),
                        device=torch.device("cpu"),
                    )
                    model._hp_external_state = SimpleNamespace(parameters={"weight": model.weight})
                    preparation = MagicMock()
                    compiler.set_pytree_pre_hook(preparation.pytree)
                    with (
                        patch.object(compiler, "_init_device_mesh", preparation.mesh),
                        patch("hyper_parallel.compile.compiler.prepare_activation_checkpoint", preparation.checkpoint),
                        patch("hyper_parallel.compile.compiler.trace_model_graph", preparation.trace),
                        self.assertRaisesRegex(ValueError, "externally managed parameters"),
                    ):
                        getattr(compiler, entry_point)(x=x, y=y)
                    self.assertEqual(preparation.mock_calls, [])

    def test_empty_external_state_preserves_loss_and_gradients(self) -> None:
        """An empty provider leaves ordinary graph execution numerically unchanged."""
        model = _make_model()
        x, y = _fixed_batch()
        expected_loss = _mse_train_fn(model, x=x, y=y)
        expected_grads = torch.autograd.grad(expected_loss, tuple(model.parameters()))
        compiler = GraphCompiler(model, _mse_train_fn, device=torch.device("cpu"))
        model._hp_external_state = SimpleNamespace(parameters={})

        compiler.compile(x=x, y=y)
        loss, _ = compiler.forward_backward(x=x, y=y)

        torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
        for parameter, expected in zip(model.parameters(), expected_grads):
            torch.testing.assert_close(parameter.grad, expected, rtol=0, atol=0)

    def test_second_compile_is_rejected(self) -> None:
        """Compilation mutates the live model, so a second call must fail fast."""
        model = _make_model()
        x, y = _fixed_batch()
        compiler = GraphCompiler(model, _mse_train_fn, device=torch.device("cpu"))

        compiler.compile(x=x, y=y)
        with self.assertRaisesRegex(RuntimeError, "may only be called once"):
            compiler.compile(x=x, y=y)

    def test_preflight_failure_allows_retry(self) -> None:
        """Pre-trace failures leave the compiler reusable.

        Feature: One-shot graph compilation.
        Description: Fail a pre-flight check before any pass mutates the model,
            then retry compile after clearing the failure.
        Expectation: The retry compiles instead of tripping the one-shot guard.
        """
        model = _make_model()
        x, y = _fixed_batch()
        compiler = GraphCompiler(model, _mse_train_fn, device=torch.device("cpu"))
        model._hp_external_state = SimpleNamespace(parameters={"weight": object()})

        with self.assertRaisesRegex(ValueError, "externally managed parameters"):
            compiler.compile(x=x, y=y)
        self.assertFalse(compiler._compile_started)

        model._hp_external_state = SimpleNamespace(parameters={})
        compiler.compile(x=x, y=y)
        self.assertTrue(compiler.is_compiled)

    def test_self_built_mesh_uses_explicit_device(self) -> None:
        """Explicit device overrides accelerator autodetection for the mesh.

        Feature: Device selection for self-built meshes.
        Description: Build a compiler on an explicit CPU device on any host.
        Expectation: The self-built mesh backend is CPU, not the detected device.
        """
        compiler = GraphCompiler(_make_model(), _mse_train_fn, device=torch.device("cpu"))

        self.assertEqual(compiler._mesh_device_type(), "cpu")

    def test_cast_forward_inputs_preserves_packed_geometry(self) -> None:
        """Preserve packed geometry and share compressed KV across cast boundaries."""
        device = torch.device("cpu")
        packed = GraphPackedSequence(torch.tensor([0, 4, 8], dtype=torch.int32), 0, 8, 8).prepare(device, (2,))
        packed.prepare_graph_packing_geometry(device)
        observed_packing = []

        class CacheLinear(nn.Linear):
            """Publish the layer's BF16 output through the shared attention state."""

            def forward(self, x, *, shared_state):
                result = super().forward(x)
                shared_state.publish_compressed_kv(0, result)
                return result

        class PackedModel(nn.Module):
            """Consume both the floating activation and cached packing tensors."""

            def __init__(self):
                super().__init__()
                self.linear = CacheLinear(4, 4)

            def forward(self, x, *, packing):
                observed_packing.append(packing)
                minima = packing.minimum_key_indices(device, 2)
                masks = packing.segment_start_mask(device)
                shared_state = SharedCompressedAttentionState()
                self.linear(x, shared_state=shared_state)
                cached = shared_state.require_compressed_kv(0, 1)
                return cached.float().sum() + minima.float().sum() + masks.float().sum()

        model = PackedModel()
        config = FSDP2Config(
            wrapper_class=["CacheLinear"],
            mix_precision=FSDP2MixedPrecisionConfig(param_dtype="bfloat16", cast_forward_inputs=True),
        )
        compiler = GraphCompiler(
            model, lambda mdl, **kwargs: mdl(**kwargs), device=device,
            trainer_config=SimpleNamespace(fsdp_config=config),
        )
        reference = PackedModel()
        reference.load_state_dict(model.state_dict())
        reference.bfloat16()
        x = torch.randn(8, 4)
        expected = reference(x.bfloat16(), packing=packed)
        expected_grads = torch.autograd.grad(expected, tuple(reference.parameters()))
        observed_packing.clear()
        with model.register_forward_pre_hook(
            lambda _module, _args, kwargs: observed_packing.append(kwargs["packing"]), with_kwargs=True,
        ):
            loss, _ = compiler.forward_backward(x=x, packing=packed)

        self.assertEqual(len(observed_packing), 2)
        self.assertIs(observed_packing[0], observed_packing[1])
        torch.testing.assert_close(loss, expected, rtol=0, atol=0)
        for actual, grad in zip(model.parameters(), expected_grads):
            torch.testing.assert_close(actual.grad, grad.float(), rtol=0, atol=0)

    def test_self_built_hsdp_accepts_gradient_dtype_conversion(self) -> None:
        """HSDP still applies the requested gradient dtype after resolving its mesh."""
        config = FSDP2Config(
            wrapper_class=["Linear"], mix_precision=FSDP2MixedPrecisionConfig(reduce_dtype="float32"),
        )
        compiler = GraphCompiler(
            nn.Sequential(_make_model()).bfloat16(), _mse_train_fn,
            PassConfig(fsdp_enabled=True, dp_mode="hsdp", fsdp_degree=2),
            device=torch.device("cpu"), trainer_config=SimpleNamespace(fsdp_config=config),
        )
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("fsdp_replicate", "fsdp_shard"),
                                rank_list=(0, 1, 2, 3), init_backend=False)
        x, y = _fixed_batch()
        with (
            patch("hyper_parallel.compile.compiler.dist") as dist,
            patch("hyper_parallel.compile.compiler.init_device_mesh", return_value=mesh),
            patch.object(compiler, "_register_mesh_group"),
        ):
            dist.is_initialized.return_value = True
            dist.get_world_size.return_value = 4
            compiler.compile(x=x.bfloat16(), y=y.bfloat16())
        self.assertEqual(compiler.pass_config.dp_replicate_degree, 2)
        self.assertTrue(compiler.is_compiled)
        self.assertTrue(compiler._mixed_precision.has_param_or_grad_casts)

    def test_replica_gradients_sync_only_after_accumulation(self):
        """Reduce pending BF16 shards once, while exposing single-replica gradients per microbatch."""
        replicas = ReplicaGradients({0: ("dense", "sum"), 2: ("experts", "sum")})
        first = torch.tensor([1, 2], dtype=torch.bfloat16)
        second = torch.tensor([3, 4], dtype=torch.bfloat16)
        with patch.object(replicas._graph, "forward", side_effect=lambda *args: args) as reduce:
            pending = [first.clone(), first, second.clone()]
            replicas.accumulate(pending, synchronize=False)
            self.assertIsNone(pending[0])
            self.assertIs(pending[1], first)
            self.assertIsNone(pending[2])
            replicas.accumulate([first, first, second], synchronize=False)
            reduce.assert_not_called()

            final = [second, second, first]
            replicas.accumulate(final, synchronize=True)
            reduce.assert_called_once()
            torch.testing.assert_close(final[0], 2 * first + second, rtol=0, atol=0)
            torch.testing.assert_close(final[2], first + 2 * second, rtol=0, atol=0)
            self.assertIs(final[1], second)
            self.assertEqual(replicas._partials, {})

    def test_replica_buckets_follow_unit_order_and_alignment(self):
        """Keep BF16 sums in unit order, even when trace order differs and units share a group."""
        grads = [torch.tensor([1, 2]), torch.arange(6).view(2, 3).t(), torch.tensor([3]), torch.tensor([4])]
        grads = [grad.bfloat16() for grad in grads]
        grads[-1] = grads[-1].float()
        layouts = {
            0: ReplicaLayout(0, 1, grads[0].dtype, grads[0].shape),
            1: ReplicaLayout(0, 0, grads[1].dtype, grads[1].shape),
            2: ReplicaLayout(1, 0, grads[2].dtype, grads[2].shape),
            3: ReplicaLayout(0, 2, grads[3].dtype, grads[3].shape),
        }
        for fusion in (True, False):
            replicas = ReplicaGradients(dict.fromkeys(layouts, ("replica", "sum")), layouts, comm_fusion=fusion)
            with (
                self.subTest(comm_fusion=fusion),
                patch.object(torch.ops._c10d_functional, "all_reduce", side_effect=lambda x, op, group: x * 4) as ar,
                patch.object(torch.ops._c10d_functional, "wait_tensor", side_effect=lambda x: x),
            ):
                pending = grads.copy()
                replicas.accumulate(pending, synchronize=False)
                self.assertEqual(pending, [None] * 4)
                ar.assert_not_called()
                result = grads.copy()
                replicas.accumulate(result, synchronize=True)
                buffers = [call.args[0] for call in ar.call_args_list]
                self.assertEqual([buf.numel() for buf in buffers], [8, 1, 1] if fusion else [256, 256, 128])
                expected = torch.cat((grads[1].flatten(), grads[0])) * 2
                torch.testing.assert_close(buffers[0][:8], expected, rtol=0, atol=0)
                self.assertEqual(torch.count_nonzero(buffers[0][8:]).item(), 0)
                for actual, grad in zip(result, grads):
                    torch.testing.assert_close(actual, grad * 8, rtol=0, atol=0)

    def test_single_replica_fused_grad_accumulates_before_cast(self):
        """A fused shard without a replica group should stay BF16 until writeback."""
        replicas = ReplicaGradients({0: (None, "sum")})
        first = torch.tensor([1.0], dtype=torch.bfloat16)
        second = torch.tensor([0.00390625], dtype=torch.bfloat16)

        pending = [first]
        replicas.accumulate(pending, synchronize=False)
        self.assertEqual(pending, [None])
        ready = [second.clone()]
        last_shard = weakref.ref(ready[0])
        hook = replicas._graph.register_forward_pre_hook(lambda *_: self.assertIsNone(last_shard()))
        self.addCleanup(hook.remove)
        replicas.accumulate(ready, synchronize=True)
        final, = ready

        torch.testing.assert_close(final, first + second, rtol=0, atol=0)
        self.assertFalse(torch.equal(final.float(), first.float() + second.float()))
        self.assertEqual([node.op for node in replicas._graph.graph.nodes], ["placeholder", "output"])
        self.assertEqual(replicas._partials, {})

    def test_first_replica_sync_setting_requires_uncompiled_graph(self):
        """Neither value can register deferred synchronization on an already compiled graph."""
        compiler = GraphCompiler(_make_model(), _mse_train_fn, device=torch.device("cpu"))
        x, y = _fixed_batch()
        compiler.compile(x=x, y=y)

        for required in (False, True):
            with self.subTest(required=required):
                with self.assertRaisesRegex(RuntimeError, "set_requires_replica_sync before compiling"):
                    compiler.set_requires_replica_sync(required)

    def test_pp_hsdp_only_accepts_inline_replica_sync(self) -> None:
        """PP must never pass global gradient indices to stage-local writeback or unit fusion."""
        config = PassConfig(
            pp_enabled=True, pp_degree=2, fsdp_enabled=True, dp_mode="hsdp",
            fsdp_degree=2, dp_replicate_degree=2,
        )
        compiler = GraphCompiler(_make_model(), _mse_train_fn, config, device=torch.device("cpu"))
        compiler._fsdp_config = FSDP2Config(dp_shard_size=2, comm_fusion=True)
        compiler._parameter_order = {"weight": (0, 0)}
        for compiled in (False, True):
            with self.subTest(compiled=compiled):
                compiler._joint_graph = MagicMock() if compiled else None
                with self.assertRaisesRegex(ValueError, "PP.*deferred"):
                    compiler.set_requires_replica_sync(False)
                for required in (True, None):
                    compiler.set_requires_replica_sync(required)
                    kwargs = compiler._build_pass_kwargs()
                    self.assertNotIn("defer_replica_all_reduce", kwargs)
                    self.assertNotIn("fsdp_unit_order", kwargs)
                    self.assertEqual(kwargs["dp_replicate_group_name"], "dp_replicate")

    def test_trainer_switches_replica_sync_after_compile(self):
        """An explicitly compiled HSDP graph accepts changing microbatch counts."""
        model = _make_model()
        x, y = _fixed_batch()
        expected = torch.autograd.grad(_mse_train_fn(model, x=x, y=y), tuple(model.parameters()))
        pass_config = PassConfig(fsdp_enabled=True, dp_mode="hsdp", fsdp_degree=2, dp_replicate_degree=2)
        compiler = GraphCompiler(model, _mse_train_fn, pass_config, device=torch.device("cpu"))
        trainer = SimpleNamespace(
            graph_compiler=compiler,
            config=SimpleNamespace(fsdp_config=FSDP2Config(dp_shard_size=2)),
            mesh=SimpleNamespace(dp_replicate_size=2),
            hsdp_model_parts=[MagicMock()],
        )

        def simulate_partition(graph, **kwargs):
            """Return the deferred-replica metadata normally produced by FSDPPass."""
            self.assertTrue(kwargs["defer_replica_all_reduce"])
            graph.meta["deferred_replica_gradients"] = {0: ("replica", "sum")}
            return graph

        with patch("hyper_parallel.compile.compiler.PassPipeline.run", side_effect=simulate_partition):
            compiler.compile(x=x, y=y)

        with patch.object(compiler._replica_gradients._graph, "forward", side_effect=lambda *args: args) as reduce:
            BaseTrainer._configure_fsdp_gradient_sync(trainer, 0, 1)
            compiler.forward_backward(x=x, y=y)
            reduce.assert_called_once()
            torch.testing.assert_close(model.weight.grad, expected[0], atol=0, rtol=0)
            model.zero_grad(set_to_none=True)
            reduce.reset_mock()

            BaseTrainer._configure_fsdp_gradient_sync(trainer, 0, 2)
            compiler.forward_backward(x=x, y=y)
            self.assertIsNone(model.weight.grad)
            torch.testing.assert_close(model.bias.grad, expected[1])
            reduce.assert_not_called()

            BaseTrainer._configure_fsdp_gradient_sync(trainer, 1, 2)
            compiler.forward_backward(x=x, y=y)
            reduce.assert_called_once()
            torch.testing.assert_close(model.weight.grad, 2 * expected[0])
            torch.testing.assert_close(model.bias.grad, 2 * expected[1])

            model.zero_grad(set_to_none=True)
            BaseTrainer._configure_fsdp_gradient_sync(trainer, 0, 2)
            _, graph_outputs, _ = compiler._run_graph(x=x, y=y)
            compiler._accumulate_grads(graph_outputs)
            self.assertEqual(graph_outputs, [])
            self.assertTrue(compiler._replica_gradients._partials)

            BaseTrainer._configure_fsdp_gradient_sync(trainer, 0, 1)
            compiler.forward_backward(x=x, y=y)
            torch.testing.assert_close(model.weight.grad, expected[0], atol=0, rtol=0)
            self.assertEqual(compiler._replica_gradients._partials, {})

    def test_compile_attaches_checkpoint_shard_metadata(self) -> None:
        """Compiled parameters expose the layout HF export and DCP consume."""
        model = _make_model()
        mesh = init_device_mesh(
            "cpu",
            (1,),
            mesh_dim_names=("fsdp_shard",),
            rank_list=(0,),
            init_backend=False,
        )
        compiler = GraphCompiler(
            model,
            _mse_train_fn,
            PassConfig(fsdp_enabled=False),
            mesh_context=MeshContext(fsdp_non_moe_mesh=mesh),
        )

        compiler.compile(x=torch.randn(2, 4), y=torch.randn(2, 4))
        compiler.attach_shard_metadata()

        self.assertFalse(hasattr(model.weight, "_sharding_spec"))
        chunk_info = model.weight.chunk_info
        self.assertEqual(chunk_info.global_shape, (4, 4))
        self.assertEqual(chunk_info.chunk.offsets, (0, 0))
        self.assertEqual(chunk_info.chunk.sizes, (4, 4))
        gathered = CheckpointManager(model, compiler)._gather_full_state_dict(
            keep_state_dict=True
        )
        self.assertEqual(tuple(gathered["weight"].shape), (4, 4))

    def test_frozen_parameters_get_checkpoint_layouts(self) -> None:
        """Frozen params still need export/DCP metadata even without gradients."""

        class _MixedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.trained = nn.Linear(4, 4, bias=False)
                self.frozen = nn.Linear(4, 4, bias=False)
                self.frozen.requires_grad_(False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                """Add a trainable and a frozen projection to exercise mixed grads."""
                return self.trained(x) + self.frozen(x)

        model = _MixedModel()
        mesh = init_device_mesh(
            "cpu",
            (1,),
            mesh_dim_names=("fsdp_shard",),
            rank_list=(0,),
            init_backend=False,
        )
        compiler = GraphCompiler(
            model,
            _mse_train_fn,
            PassConfig(fsdp_enabled=False),
            mesh_context=MeshContext(fsdp_non_moe_mesh=mesh),
        )

        compiler.compile(x=torch.randn(2, 4), y=torch.randn(2, 4))
        compiler.attach_shard_metadata()

        layouts = compiler.parameter_layouts
        self.assertIn(model.trained.weight, layouts)
        self.assertIn(model.frozen.weight, layouts)
        self.assertEqual(
            model.frozen.weight.chunk_info.global_shape,
            tuple(model.frozen.weight.shape),
        )

    def test_source_layouts_describe_precompile_tp_storage(self) -> None:
        """Before compile, source-local TP params still expose global metadata."""
        model = nn.Module()
        model.weight = nn.Parameter(torch.randn(4, 2))
        mesh = init_device_mesh(
            "cpu",
            (2,),
            mesh_dim_names=("tp",),
            rank_list=(0, 1),
            init_backend=False,
        )
        compiler = GraphCompiler(
            model,
            _mse_train_fn,
            PassConfig(fsdp_enabled=False),
            mesh_context=MeshContext(fsdp_non_moe_mesh=mesh),
            source_shard_info={"weight": ((Shard(1),), mesh)},
        )

        self.assertFalse(compiler.is_compiled)
        compiler.attach_source_shard_metadata()

        chunk_info = model.weight.chunk_info
        self.assertEqual(chunk_info.global_shape, (4, 4))
        self.assertEqual(chunk_info.chunk.offsets, (0, 0))
        self.assertEqual(chunk_info.chunk.sizes, (4, 2))
        layouts = compiler.source_parameter_layouts or {}
        self.assertIn(model.weight, layouts)
        self.assertIs(model.weight._sharding_spec, layouts[model.weight])

    def test_parameter_layouts_are_lazy_and_refresh_replaced_parameters(self):
        """Only final physical storage is described; no gradient references are cached."""
        model = _make_model()
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("fsdp_shard",),
                                rank_list=(0,), init_backend=False)
        compiler = GraphCompiler(model, _mse_train_fn, PassConfig(fsdp_enabled=False),
                                 mesh_context=MeshContext(fsdp_non_moe_mesh=mesh))
        self.assertIsNone(compiler.parameter_layouts)
        x, y = _fixed_batch()
        compiler.forward_backward(x=x, y=y)
        first = compiler.parameter_layouts
        self.assertIs(compiler.parameter_layouts, first)
        old = model.weight
        model.weight = nn.Parameter(old.clone().detach())
        updated = compiler.parameter_layouts
        self.assertIsNot(updated, first)
        self.assertIn(model.weight, updated)
        self.assertNotIn(old, updated)
        self.assertEqual(updated[model.weight].tensor_shape, (4, 4))
        self.assertFalse(hasattr(compiler, "clip_grad_norm_"))

    def test_forward_backward_compiles_lazily_without_dist(self):
        """Test the first ``forward_backward`` compiles and the graph runs.

        With ``fsdp_enabled=True`` (the default) but ``dist`` uninitialised,
        the compiler must NOT raise: it skips mesh setup, and ``FSDPPass``
        no-ops, so the step runs as plain graph mode.
        """
        model = _make_model()
        comp = GraphCompiler(
            model=model,
            train_fn=_mse_train_fn,
            pass_config=PassConfig(),
            device=torch.device("cpu"),
        )

        loss, _ = comp.forward_backward(x=torch.randn(2, 4), y=torch.randn(2, 4))

        self.assertIsNotNone(
            comp._joint_graph, "compile should populate the joint graph"
        )
        self.assertIsInstance(loss, torch.Tensor)
        # A real forward/backward ran: the model now holds a non-zero grad.
        self.assertIsNotNone(model.weight.grad)
        self.assertGreater(float(model.weight.grad.abs().sum()), 0.0)

    def test_explicit_compile_then_forward_backward(self):
        """Test an explicit ``compile`` is honoured and gradients land."""
        model = _make_model()
        comp = GraphCompiler(
            model=model,
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=False),
            device=torch.device("cpu"),
        )

        comp.compile(x=torch.randn(2, 4), y=torch.randn(2, 4))
        loss, _ = comp.forward_backward(x=torch.randn(2, 4), y=torch.randn(2, 4))

        self.assertIsInstance(loss, torch.Tensor)
        self.assertIsNotNone(model.weight.grad)
        # An explicit compile must NOT be re-triggered by forward_backward.
        joint = comp._joint_graph
        comp.forward_backward(x=torch.randn(2, 4), y=torch.randn(2, 4))
        self.assertIs(comp._joint_graph, joint)

    def test_grads_accumulate_across_forward_backward_calls(self):
        """Test repeated ``forward_backward`` SUMS into ``param.grad``.

        Accumulation (not overwrite) is the micro-batch contract: the caller
        runs several ``forward_backward`` calls before its optimizer step.
        The same batch twice must therefore yield exactly twice the gradient.
        """
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=False),
            device=torch.device("cpu"),
        )
        x, y = _fixed_batch()

        comp.forward_backward(x=x, y=y)
        first = comp.model.weight.grad.clone()
        self.assertIsNotNone(first)

        comp.forward_backward(x=x, y=y)
        self.assertTrue(
            torch.allclose(comp.model.weight.grad, 2 * first),
            "an identical second step must double the accumulated gradient",
        )

    def test_single_rank_respects_fsdp_intent_for_reduce_dtype(self):
        """Single-rank precision works with source metadata and no FSDP mesh."""
        x, y = _fixed_batch()
        source_mesh = init_device_mesh(
            "cpu", (1,), mesh_dim_names=("tp",), rank_list=(0,), init_backend=False,
        )
        for automatic, reduce_dtype in ((True, "bfloat16"), (True, None), (False, "bfloat16")):
            with self.subTest(automatic=automatic, reduce_dtype=reduce_dtype):
                config = FSDP2Config(
                    wrapper_class=["Linear"],
                    mix_precision=FSDP2MixedPrecisionConfig(reduce_dtype=reduce_dtype),
                )
                model = nn.Sequential(_make_model())
                expected = torch.autograd.grad(_mse_train_fn(model, x=x, y=y), tuple(model.parameters()))
                compiler = GraphCompiler(
                    model, _mse_train_fn, None if automatic else PassConfig(fsdp_enabled=False),
                    device=torch.device("cpu"), trainer_config=SimpleNamespace(fsdp_config=config),
                    source_shard_info={"0.weight": ((Replicate(),), source_mesh)},
                )
                compiler.forward_backward(x=x, y=y)
                self.assertFalse(compiler.pass_config.fsdp_enabled)
                for parameter, gradient in zip(model.parameters(), expected):
                    reference = gradient.bfloat16().float() if automatic and reduce_dtype else gradient
                    torch.testing.assert_close(parameter.grad, reference, rtol=0, atol=0)

    def test_late_dist_initialization_keeps_unsharded_policy(self):
        """Resolve the single-rank precision exception when the graph is compiled."""
        x, y = _fixed_batch()
        model = nn.Sequential(_make_model())
        config = FSDP2Config(
            wrapper_class=["Linear"],
            mix_precision=FSDP2MixedPrecisionConfig(reduce_dtype="bfloat16"),
        )
        expected = torch.autograd.grad(_mse_train_fn(model, x=x, y=y), tuple(model.parameters()))
        with (
            patch("hyper_parallel.compile.compiler.dist") as dist,
            patch.object(GraphCompiler, "_init_device_mesh") as init_mesh,
        ):
            dist.is_initialized.return_value = False
            compiler = GraphCompiler(
                model, _mse_train_fn, device=torch.device("cpu"), trainer_config=SimpleNamespace(fsdp_config=config),
            )
            dist.is_initialized.return_value = True
            dist.get_world_size.return_value = 4
            compiler.forward_backward(x=x, y=y)

        init_mesh.assert_not_called()
        self.assertFalse(compiler.pass_config.fsdp_enabled)
        for parameter, gradient in zip(model.parameters(), expected):
            torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)

    def test_ddp_keeps_param_grad_mixed_precision(self):
        """Multi-rank DDP keeps whole params but still applies compute precision."""
        config = FSDP2Config(
            wrapper_class=["Linear"],
            mix_precision=FSDP2MixedPrecisionConfig(param_dtype="bfloat16"),
        )
        compiler = GraphCompiler(
            model=nn.Sequential(_make_model()),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(
                fsdp_enabled=True, dp_mode="ddp", dp_replicate_degree=2
            ),
            device=torch.device("cpu"),
            trainer_config=SimpleNamespace(fsdp_config=config),
        )
        mesh = init_device_mesh(
            "cpu",
            (2,),
            mesh_dim_names=("fsdp_replicate",),
            rank_list=(0, 1),
            init_backend=False,
        )
        x, y = _fixed_batch()
        with (
            patch("hyper_parallel.compile.compiler.dist") as dist,
            patch(
                "hyper_parallel.compile.compiler.init_device_mesh",
                return_value=mesh,
            ),
            patch.object(compiler, "_register_mesh_group"),
        ):
            dist.is_initialized.return_value = True
            dist.get_world_size.return_value = 2
            compiler.compile(x=x, y=y)
        precision = compiler._mixed_precision
        self.assertIsNotNone(precision)
        self.assertTrue(precision.has_param_or_grad_casts)
        gm = compiler._joint_graph.graph_module
        placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
        self.assertEqual(placeholders[0].meta["fsdp_compute_dtype"], torch.bfloat16)
        compute_dtypes = {
            node.meta["val"].dtype
            for node in gm.graph.nodes
            if node.op == "call_function"
            and node.target in (
                torch.ops.aten.mm.default,
                torch.ops.aten.addmm.default,
            )
        }
        self.assertIn(torch.bfloat16, compute_dtypes)

    def test_tp_precision_uses_live_storage_dtype(self):
        """TP supports FP32 computation with either FP32 or BF16 parameter storage."""
        dense = init_device_mesh("cpu", (1, 2), mesh_dim_names=("fsdp_shard", "tp"),
                                 rank_list=(0, 1), init_backend=False)
        context = MeshContext(fsdp_non_moe_mesh=dense, tp_size=2)
        x, y = _fixed_batch()
        for compute, storage in (("float32", torch.float32), (None, torch.float32), ("float32", torch.bfloat16)):
            with self.subTest(compute=compute, storage=storage), patch.object(GraphCompiler, "_register_mesh_group"):
                model = nn.Sequential(_make_model()).to(dtype=storage)
                config = FSDP2Config(
                    wrapper_class=["Linear"],
                    mix_precision=FSDP2MixedPrecisionConfig(param_dtype=compute, reduce_dtype="float32"),
                )
                compiler = GraphCompiler(
                    model, _mse_train_fn, PassConfig(fsdp_enabled=True), device=torch.device("cpu"),
                    mesh_context=context, trainer_config=SimpleNamespace(fsdp_config=config),
                    source_shard_info={name: ((Replicate(),), dense["tp"]) for name, _ in model.named_parameters()},
                )
                reference = nn.Sequential(_make_model())
                reference.load_state_dict(model.state_dict())
                loss = _mse_train_fn(reference, x=x, y=y)
                expected = torch.autograd.grad(loss, tuple(reference.parameters()))
                actual, _ = compiler.forward_backward(x=x, y=y)
                torch.testing.assert_close(actual, loss.detach(), rtol=0, atol=0)
                for parameter, gradient in zip(model.parameters(), expected):
                    torch.testing.assert_close(parameter.grad, gradient.to(storage), rtol=0, atol=0)

    def test_gradients_match_parameter_layout(self):
        """Preserve eager's optimizer-facing layout for dense and transposed weights."""
        for transposed in (False, True):
            with self.subTest(transposed=transposed):
                model = _make_model()
                if transposed:
                    model.weight = nn.Parameter(model.weight.T)
                x, y = _fixed_batch()
                expected = torch.autograd.grad(
                    _mse_train_fn(model, x=x, y=y), tuple(model.parameters())
                )
                compiler = GraphCompiler(
                    model,
                    _mse_train_fn,
                    PassConfig(fsdp_enabled=False),
                    device=torch.device("cpu"),
                )
                compiler.forward_backward(x=x, y=y)
                for parameter, gradient in zip(model.parameters(), expected):
                    self.assertEqual(parameter.grad.stride(), parameter.stride())
                    torch.testing.assert_close(
                        parameter.grad, gradient, rtol=1e-5, atol=1e-6
                    )

    def test_accumulation_releases_each_graph_output_after_copy(self):
        """Release each output before allocating the next parameter's gradient."""
        model = _make_model()
        compiler = GraphCompiler(model, _mse_train_fn, PassConfig(fsdp_enabled=False), device=torch.device("cpu"))
        x, y = _fixed_batch()
        compiler.compile(x=x, y=y)
        weight_grad = torch.arange(16, dtype=model.weight.dtype).reshape(4, 4).T
        expected = weight_grad.clone()
        original = weakref.ref(weight_grad)
        graph_outputs = [weight_grad, torch.ones_like(model.bias)]
        del weight_grad
        empty_like = torch.empty_like

        def check_previous_output(parameter, **kwargs):
            if parameter is model.bias:
                self.assertIsNone(original(), f"expected the weight gradient output to be released, got {original()}")
            return empty_like(parameter, **kwargs)

        with patch.object(torch, "empty_like", side_effect=check_previous_output):
            compiler._accumulate_grads(graph_outputs)

        self.assertEqual(graph_outputs, [], f"expected consumed graph outputs, got {graph_outputs}")
        self.assertEqual(model.weight.grad.stride(), model.weight.stride())
        torch.testing.assert_close(model.weight.grad, expected, rtol=0, atol=0)
        torch.testing.assert_close(model.bias.grad, torch.ones_like(model.bias), rtol=0, atol=0)

    def test_grad_count_mismatch_raises(self):
        """Test the compiler refuses to assign on a trainable-count mismatch.

        Flipping the graph's ``state_is_param`` flag makes the compiler
        expect one fewer gradient than the graph emits; it must raise
        instead of silently misaligning gradients onto parameters.
        """
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=False),
            device=torch.device("cpu"),
        )
        comp.compile(x=torch.randn(2, 4), y=torch.randn(2, 4))

        # Linear has exactly two parameters (weight, bias): hiding one makes
        # the expected trainable count diverge from the graph's grad count.
        comp._joint_graph.graph_module.state_is_param[0] = False
        with self.assertRaises(ValueError):
            comp.forward_backward(x=torch.randn(2, 4), y=torch.randn(2, 4))


class TestGraphCompilerDevice(unittest.TestCase):
    """``to`` (device move)."""

    def test_pytree_pre_hook_runs_before_lazy_compile(self):
        """The compiler should run tracer setup before its first lazy compile."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=False),
            device=torch.device("cpu"),
        )
        calls = []
        comp.set_pytree_pre_hook(lambda: calls.append("hook"))

        comp.forward_backward(x=torch.randn(2, 4), y=torch.randn(2, 4))

        self.assertEqual(calls, ["hook"])

    def test_to_moves_model_and_device(self):
        """Test ``to`` moves the model and records the device."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=False),
            device=torch.device("cpu"),
        )
        returned = comp.to(torch.device("cpu"))
        self.assertIs(returned, comp, "to() should be chainable")
        self.assertEqual(comp.device, torch.device("cpu"))


class TestGraphCompilerDeviceMesh(unittest.TestCase):
    """``_init_device_mesh`` fallback and external-mesh branches."""

    def test_init_device_mesh_fallback_registers_fsdp(self):
        """Test the no-mesh fallback builds a 1-D fsdp mesh over the world."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=True),
            device=torch.device("cpu"),
        )
        mock_dist = MagicMock()
        mock_dist.is_initialized.return_value = True
        mock_dist.get_world_size.return_value = 4
        mock_dist.get_rank.return_value = 0
        mock_register = MagicMock()
        mock_init_mesh = MagicMock()

        # A fake 1-D mesh whose ["fsdp"] sub-mesh has size 4 and a group.
        fake_sub = MagicMock()
        fake_sub.size.return_value = 4
        fake_sub.get_group.return_value = "FAKE_PG"
        fake_mesh = MagicMock()
        fake_mesh.__getitem__.return_value = fake_sub

        mock_init_mesh.return_value = fake_mesh

        with (
            patch("hyper_parallel.compile.compiler.dist", mock_dist),
            patch(
                "hyper_parallel.compile.compiler._register_process_group",
                mock_register,
            ),
            patch("hyper_parallel.compile.compiler.init_device_mesh", mock_init_mesh),
        ):
            comp._init_device_mesh(None)

        mock_init_mesh.assert_called_once()
        self.assertEqual(
            fake_mesh.__getitem__.call_args.args,
            ("fsdp_shard",),
            "the 1-D fallback mesh must be indexed by its 'fsdp_shard' dim",
        )
        self.assertEqual(
            mock_register.call_args.args[0],
            "fsdp",
            "the FSDP group should be registered under the name 'fsdp'",
        )
        self.assertEqual(
            comp.pass_config.fsdp_degree,
            4,
            "fallback should back-fill fsdp_degree from the world size",
        )

    def test_init_device_mesh_external_uses_fsdp_shard_submesh(self):
        """Test the automodel ``MeshContext`` path back-fills ``fsdp_degree``.

        The FSDP group is a proper sub-group of the world (TP+FSDP hybrid), so
        ``fsdp_degree`` must come from the sub-mesh, not ``world_size``.
        """
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=True, fsdp_degree=None),
            device=torch.device("cpu"),
        )

        # Each axis returns a DISTINCT sub-mesh (different size + group) so a
        # wrong-axis selection surfaces as the wrong fsdp_degree / group.
        shard_sub = MagicMock()
        shard_sub.size.return_value = 2
        shard_sub.get_group.return_value = "SHARD_PG"
        repl_sub = MagicMock()
        repl_sub.size.return_value = 99
        repl_sub.get_group.return_value = "REPL_PG"
        tp_sub = MagicMock()
        tp_sub.size.return_value = 77
        tp_sub.get_group.return_value = "TP_PG"
        mock_non_moe = MagicMock()
        mock_non_moe.mesh_dim_names = ("fsdp_replicate", "fsdp_shard", "tp")
        mock_non_moe.__getitem__.side_effect = {
            "fsdp_shard": shard_sub,
            "fsdp_replicate": repl_sub,
            "tp": tp_sub,
        }.__getitem__

        mesh_context = MagicMock()
        mesh_context.ep_size = 1
        mesh_context.fsdp_non_moe_mesh = mock_non_moe
        mesh_context.device_mesh = None

        mock_register = MagicMock()
        with patch(
            "hyper_parallel.compile.compiler._register_process_group", mock_register
        ):
            comp._init_device_mesh(mesh_context)

        self.assertEqual(
            mock_non_moe.__getitem__.call_args.args,
            ("fsdp_shard",),
            "must resolve the fsdp_shard axis of a hybrid mesh",
        )
        self.assertEqual(
            comp.pass_config.fsdp_degree,
            2,
            "external mesh should back-fill fsdp_degree from the fsdp_shard sub-mesh",
        )
        self.assertEqual(mock_register.call_args.args[0], "fsdp")
        self.assertEqual(
            mock_register.call_args.args[1],
            "SHARD_PG",
            "the fsdp_shard sub-mesh's group must be the one registered",
        )

    def test_init_device_mesh_external_falls_back_to_dp_axis(self):
        """Test an automodel mesh with no ``fsdp_shard`` uses the ``dp`` axis."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=True, fsdp_degree=None),
            device=torch.device("cpu"),
        )
        # Each axis returns a DISTINCT sub-mesh so picking "dp" (not cp/tp) is
        # the only way to land on fsdp_degree == 8.
        dp_sub = MagicMock()
        dp_sub.size.return_value = 8
        dp_sub.get_group.return_value = "DPPG"
        cp_sub = MagicMock()
        cp_sub.size.return_value = 55
        cp_sub.get_group.return_value = "CP_PG"
        tp_sub = MagicMock()
        tp_sub.size.return_value = 77
        tp_sub.get_group.return_value = "TP_PG"
        mock_mesh = MagicMock()
        mock_mesh.mesh_dim_names = ("dp", "cp", "tp")
        mock_mesh.__getitem__.side_effect = {
            "dp": dp_sub,
            "cp": cp_sub,
            "tp": tp_sub,
        }.__getitem__

        mesh_context = MagicMock()
        mesh_context.ep_size = 1
        mesh_context.fsdp_non_moe_mesh = None
        mesh_context.device_mesh = mock_mesh

        mock_register = MagicMock()
        with patch(
            "hyper_parallel.compile.compiler._register_process_group", mock_register
        ):
            comp._init_device_mesh(mesh_context)

        self.assertEqual(
            mock_mesh.__getitem__.call_args.args,
            ("dp",),
            "must fall back to the dp axis when fsdp_shard is absent",
        )
        self.assertEqual(
            comp.pass_config.fsdp_degree,
            8,
            "a mesh without fsdp_shard should use the dp axis",
        )
        self.assertEqual(mock_register.call_args.args[1], "DPPG")

    def test_init_device_mesh_fallback_ddp_registers_replicate(self):
        """Test ``dp_mode='ddp'`` builds a 1-D ``dp_replicate`` mesh."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=True, dp_mode="ddp"),
            device=torch.device("cpu"),
        )
        mock_dist = MagicMock()
        mock_dist.get_world_size.return_value = 4
        fake_sub = MagicMock()
        fake_sub.size.return_value = 4
        fake_sub.get_group.return_value = "REPL_PG"
        fake_mesh = MagicMock()
        fake_mesh.__getitem__.return_value = fake_sub
        mock_init_mesh = MagicMock(return_value=fake_mesh)
        mock_register = MagicMock()

        with (
            patch("hyper_parallel.compile.compiler.dist", mock_dist),
            patch(
                "hyper_parallel.compile.compiler._register_process_group",
                mock_register,
            ),
            patch("hyper_parallel.compile.compiler.init_device_mesh", mock_init_mesh),
        ):
            comp._init_device_mesh(None)

        self.assertEqual(
            fake_mesh.__getitem__.call_args.args,
            ("fsdp_replicate",),
            "the DDP fallback mesh must be indexed by its 'fsdp_replicate' dim",
        )
        self.assertEqual(mock_register.call_args.args[0], "dp_replicate")
        self.assertEqual(mock_register.call_args.args[1], "REPL_PG")
        self.assertEqual(comp.pass_config.dp_replicate_degree, 4)

    def test_init_device_mesh_fallback_hsdp_builds_2d(self):
        """Test ``dp_mode='hsdp'`` builds a 2-D ``(dp_replicate, fsdp)`` mesh."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(
                fsdp_enabled=True,
                dp_mode="hsdp",
                fsdp_degree=2,
                dp_replicate_degree=2,
            ),
            device=torch.device("cpu"),
        )
        mock_dist = MagicMock()
        mock_dist.get_world_size.return_value = 4
        repl_sub = MagicMock()
        repl_sub.size.return_value = 2
        repl_sub.get_group.return_value = "REPL_PG"
        shard_sub = MagicMock()
        shard_sub.size.return_value = 2
        shard_sub.get_group.return_value = "SHARD_PG"
        fake_mesh = MagicMock()
        fake_mesh.__getitem__.side_effect = {
            "fsdp_replicate": repl_sub,
            "fsdp_shard": shard_sub,
        }.__getitem__
        mock_init_mesh = MagicMock(return_value=fake_mesh)
        mock_register = MagicMock()

        with (
            patch("hyper_parallel.compile.compiler.dist", mock_dist),
            patch(
                "hyper_parallel.compile.compiler._register_process_group",
                mock_register,
            ),
            patch("hyper_parallel.compile.compiler.init_device_mesh", mock_init_mesh),
        ):
            comp._init_device_mesh(None)

        call = mock_init_mesh.call_args
        self.assertEqual(
            call.args[1],
            (2, 2),
            "HSDP fallback must build a (replicate, shard) 2-D mesh",
        )
        self.assertEqual(
            call.kwargs.get("mesh_dim_names"),
            ("fsdp_replicate", "fsdp_shard"),
            "HSDP mesh axes must match automodel (fsdp_replicate / fsdp_shard)",
        )
        registered = {c.args[0]: c.args[1] for c in mock_register.call_args_list}
        self.assertEqual(
            registered,
            {"dp_replicate": "REPL_PG", "fsdp": "SHARD_PG"},
            "both HSDP groups must be registered",
        )
        self.assertEqual(comp.pass_config.dp_replicate_degree, 2)
        self.assertEqual(comp.pass_config.fsdp_degree, 2)

    def test_init_device_mesh_pp_fsdp_builds_2d(self):
        """Test the PP+FSDP hybrid builds a 2-D ``(pp, fsdp_shard)`` mesh."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(
                fsdp_enabled=True, pp_enabled=True, pp_degree=2, fsdp_degree=2
            ),
            device=torch.device("cpu"),
        )
        mock_dist = MagicMock()
        mock_dist.get_world_size.return_value = 4

        def _sub(group: str) -> MagicMock:
            sub = MagicMock()
            sub.size.return_value = 2
            sub.get_group.return_value = group
            return sub

        fake_mesh = MagicMock()
        fake_mesh.__getitem__.side_effect = {
            "pp": _sub("PP_PG"),
            "fsdp_shard": _sub("SHARD_PG"),
        }.__getitem__
        mock_init_mesh = MagicMock(return_value=fake_mesh)
        mock_register = MagicMock()
        with (
            patch("hyper_parallel.compile.compiler.dist", mock_dist),
            patch(
                "hyper_parallel.compile.compiler._register_process_group",
                mock_register,
            ),
            patch("hyper_parallel.compile.compiler.init_device_mesh", mock_init_mesh),
        ):
            comp._init_device_mesh(None)

        call = mock_init_mesh.call_args
        self.assertEqual(call.args[1], (2, 2))
        self.assertEqual(call.kwargs.get("mesh_dim_names"), ("pp", "fsdp_shard"))
        self.assertEqual(call.kwargs.get("rank_list"), tuple(range(4)))
        registered = {c.args[0]: c.args[1] for c in mock_register.call_args_list}
        self.assertEqual(registered, {"pp": "PP_PG", "fsdp": "SHARD_PG"})
        self.assertEqual(comp.pass_config.pp_degree, 2)
        self.assertEqual(comp.pass_config.fsdp_degree, 2)
        self.assertEqual(comp._pp_group_name, "pp")

    def test_build_pass_kwargs_hands_pp_group_to_pp_pass(self):
        """Test ``_build_pass_kwargs`` forwards the registered pp group name."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(
                fsdp_enabled=True, pp_enabled=True, pp_degree=2, fsdp_degree=2
            ),
            device=torch.device("cpu"),
        )
        self.assertIsNone(comp._build_pass_kwargs().get("pp_group_name"))
        comp._pp_group_name = "pp"
        self.assertEqual(comp._build_pass_kwargs()["pp_group_name"], "pp")

    def test_init_device_mesh_pp_reuses_context_pp_mesh(self):
        """Test PP with a MeshContext reuses ``pp_mesh`` and the stage DP tile."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(
                fsdp_enabled=True, pp_enabled=True, pp_degree=2, fsdp_degree=2
            ),
            device=torch.device("cpu"),
        )
        pp_mesh = MagicMock()
        pp_mesh.size.return_value = 2
        pp_mesh.get_group.return_value = "PP_PG"
        shard_sub = MagicMock()
        shard_sub.size.return_value = 2
        shard_sub.get_group.return_value = "SHARD_PG"
        mock_non_moe = MagicMock()
        mock_non_moe.mesh_dim_names = ("fsdp_replicate", "fsdp_shard", "tp")
        mock_non_moe.__getitem__.side_effect = {"fsdp_shard": shard_sub}.__getitem__
        mesh_context = MagicMock()
        mesh_context.pp_mesh = pp_mesh
        mesh_context.pp_size = 2
        mesh_context.ep_size = 1
        mesh_context.fsdp_non_moe_mesh = mock_non_moe
        mesh_context.device_mesh = None
        mesh_context.dp_replicate_size = 1
        mesh_context.dp_shard_size = 2

        mock_register = MagicMock()
        with patch(
            "hyper_parallel.compile.compiler._register_process_group", mock_register
        ):
            comp._init_device_mesh(mesh_context)

        registered = {c.args[0]: c.args[1] for c in mock_register.call_args_list}
        self.assertEqual(registered, {"pp": "PP_PG", "fsdp": "SHARD_PG"})
        self.assertEqual(comp._pp_group_name, "pp")
        self.assertTrue(comp._pp_from_context)
        self.assertEqual(comp.pass_config.pp_degree, 2)
        self.assertEqual(comp.pass_config.fsdp_degree, 2)
        self.assertTrue(comp._build_pass_kwargs()["pp_from_context"])

    def test_init_device_mesh_pp_context_allows_hsdp(self):
        """Test a context-backed PP hybrid accepts HSDP (per-stage 3-D tile)."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(
                fsdp_enabled=True, pp_enabled=True, pp_degree=2, dp_mode="hsdp"
            ),
            device=torch.device("cpu"),
        )
        pp_mesh = MagicMock()
        pp_mesh.size.return_value = 2
        pp_mesh.get_group.return_value = "PP_PG"
        repl_sub = MagicMock()
        repl_sub.size.return_value = 2
        repl_sub.get_group.return_value = "REPL_PG"
        shard_sub = MagicMock()
        shard_sub.size.return_value = 2
        shard_sub.get_group.return_value = "SHARD_PG"
        mock_non_moe = MagicMock()
        mock_non_moe.mesh_dim_names = ("fsdp_replicate", "fsdp_shard", "tp")
        mock_non_moe.__getitem__.side_effect = {
            "fsdp_replicate": repl_sub,
            "fsdp_shard": shard_sub,
            ("fsdp_replicate", "fsdp_shard"): MagicMock(),
        }.__getitem__
        mesh_context = MagicMock()
        mesh_context.pp_mesh = pp_mesh
        mesh_context.pp_size = 2
        mesh_context.ep_size = 1
        mesh_context.fsdp_non_moe_mesh = mock_non_moe
        mesh_context.device_mesh = None
        mesh_context.dp_replicate_size = 2
        mesh_context.dp_shard_size = 2

        mock_register = MagicMock()
        with patch(
            "hyper_parallel.compile.compiler._register_process_group", mock_register
        ):
            comp._init_device_mesh(mesh_context)

        registered = {c.args[0]: c.args[1] for c in mock_register.call_args_list}
        self.assertEqual(
            registered,
            {"pp": "PP_PG", "dp_replicate": "REPL_PG", "fsdp": "SHARD_PG"},
        )
        self.assertEqual(comp.pass_config.dp_mode, "hsdp")
        self.assertEqual(comp.pass_config.fsdp_degree, 2)
        self.assertEqual(comp.pass_config.dp_replicate_degree, 2)

    def test_register_mesh_group_idempotent_and_unique(self):
        """Same PG is idempotent; a different PG gets a unique group name."""
        registry = {}
        first_pg, second_pg = object(), object()

        def resolve(name):
            if name not in registry:
                raise RuntimeError(f"no group {name}")
            return registry[name]

        def register(name, group):
            if name in registry:
                raise RuntimeError(f"already registered: {name}")
            registry[name] = group

        first_mesh = MagicMock()
        first_mesh.get_group.return_value = first_pg
        second_mesh = MagicMock()
        second_mesh.get_group.return_value = second_pg
        comp = GraphCompiler(
            _make_model(),
            _mse_train_fn,
            PassConfig(fsdp_enabled=False),
            device=torch.device("cpu"),
        )
        with (
            patch(
                "hyper_parallel.compile.compiler._resolve_process_group",
                side_effect=resolve,
            ),
            patch(
                "hyper_parallel.compile.compiler._register_process_group",
                side_effect=register,
            ),
        ):
            self.assertEqual(comp._register_mesh_group("pp", first_mesh), "pp")
            self.assertEqual(comp._register_mesh_group("pp", first_mesh), "pp")
            self.assertEqual(comp._register_mesh_group("pp", second_mesh), "pp_1")
            self.assertEqual(comp._register_mesh_group("pp", second_mesh), "pp_1")
        self.assertEqual(registry, {"pp": first_pg, "pp_1": second_pg})

    def test_pp_group_name_survives_process_group_collision(self):
        """Second compiler with a distinct pp PG passes its unique name on."""
        registry = {}
        first_pg, second_pg = object(), object()

        def resolve(name):
            if name not in registry:
                raise RuntimeError(f"no group {name}")
            return registry[name]

        def register(name, group):
            if name in registry:
                raise RuntimeError(f"already registered: {name}")
            registry[name] = group

        def make_context(group):
            pp_mesh = MagicMock()
            pp_mesh.size.return_value = 2
            pp_mesh.get_group.return_value = group
            context = MagicMock()
            context.pp_mesh = pp_mesh
            context.pp_size = 2
            context.ep_size = 1
            context.tp_size = 1
            context.cp_size = 1
            context.dp_replicate_size = 1
            context.dp_shard_size = 1
            return context

        def make_compiler():
            return GraphCompiler(
                _make_model(),
                _mse_train_fn,
                PassConfig(
                    fsdp_enabled=False, pp_enabled=True, pp_degree=2
                ),
                device=torch.device("cpu"),
            )

        with (
            patch(
                "hyper_parallel.compile.compiler._resolve_process_group",
                side_effect=resolve,
            ),
            patch(
                "hyper_parallel.compile.compiler._register_process_group",
                side_effect=register,
            ),
        ):
            first = make_compiler()
            first._init_device_mesh(make_context(first_pg))
            same = make_compiler()
            same._init_device_mesh(make_context(first_pg))
            different = make_compiler()
            different._init_device_mesh(make_context(second_pg))
        self.assertEqual(first._pp_group_name, "pp")
        self.assertEqual(same._pp_group_name, "pp")
        self.assertEqual(different._pp_group_name, "pp_1")
        self.assertEqual(
            different._build_pass_kwargs()["pp_group_name"], "pp_1"
        )

    def test_source_group_name_is_unique_across_compilers(self):
        """Source reduction groups avoid colliding with other compilers' groups."""
        registry = {}
        first_pg, second_pg = object(), object()

        def resolve(name):
            if name not in registry:
                raise RuntimeError(f"no group {name}")
            return registry[name]

        def register(name, group):
            if name in registry:
                raise RuntimeError(f"already registered: {name}")
            registry[name] = group

        def make_compiler(group):
            tp = MagicMock(mesh_dim_names=("tp",), rank_list=(0, 1))
            tp.size.return_value = 2
            tp.__getitem__.return_value = tp
            tp.flatten.return_value = tp
            tp.get_group.return_value = group
            replica = MagicMock()
            replica.is_replicate.return_value = True
            context = MagicMock(
                dp_size=1, cp_size=1, tp_size=2, loss_parallel=False, vp_size=1
            )
            return GraphCompiler(
                _make_model(),
                _mse_train_fn,
                PassConfig(fsdp_enabled=False),
                device=torch.device("cpu"),
                mesh_context=context,
                source_shard_info={"bias": ((replica,), tp)},
            )

        with (
            patch(
                "hyper_parallel.compile.compiler._resolve_process_group",
                side_effect=resolve,
            ),
            patch(
                "hyper_parallel.compile.compiler._register_process_group",
                side_effect=register,
            ),
        ):
            first = make_compiler(first_pg)._source_reduction_kwargs()
            second = make_compiler(second_pg)._source_reduction_kwargs()
        self.assertEqual(first["source_gradient_groups"], {"bias": "fsdp_source_0"})
        self.assertEqual(second["source_gradient_groups"], {"bias": "fsdp_source_0_1"})

    def test_init_device_mesh_pp_context_without_fsdp_registers_only_pp_group(self):
        """Pure PP + TP/CP reuses ``pp_mesh`` without wiring any DP group.

        With ``fsdp_enabled=False`` the compiler still initialises the mesh so
        the cross-stage ``"pp"`` group exists; TP/CP are read straight from the
        ``MeshContext`` by the source-layout path, so no FSDP/HSDP tile is bound.
        """
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(
                fsdp_enabled=False, pp_enabled=True, pp_degree=2
            ),
            device=torch.device("cpu"),
        )
        pp_mesh = MagicMock()
        pp_mesh.size.return_value = 2
        pp_mesh.get_group.return_value = "PP_PG"
        mesh_context = MagicMock()
        mesh_context.pp_mesh = pp_mesh
        mesh_context.pp_size = 2
        mesh_context.ep_size = 1
        mesh_context.tp_size = 2
        mesh_context.cp_size = 1
        mesh_context.dp_replicate_size = 1
        mesh_context.dp_shard_size = 1

        mock_register = MagicMock()
        with patch(
            "hyper_parallel.compile.compiler._register_process_group", mock_register
        ):
            comp._init_device_mesh(mesh_context)

        registered = {c.args[0]: c.args[1] for c in mock_register.call_args_list}
        self.assertEqual(registered, {"pp": "PP_PG"})
        self.assertEqual(comp._pp_group_name, "pp")
        self.assertTrue(comp._pp_from_context)
        self.assertEqual(comp.pass_config.pp_degree, 2)
        self.assertIsNone(comp._fsdp_mesh)
        self.assertIsNone(comp._build_fsdp_plan())

    def test_init_device_mesh_pp_context_promotes_pure_dp_to_ddp(self):
        """PP + pure DP replica (shard=1) is promoted to effective DDP.

        With ``dp_shard_size=1`` the sharded-DP intent is off, so a
        ``dp_replicate_size>1`` topology has no pass to reduce the replicate
        axis. The compiler must promote it to ``dp_mode="ddp"`` and register the
        ``dp_replicate`` group so ``FSDPPass`` all-reduces gradients (matching
        eager ``fully_shard``) instead of leaving replicas unsynchronized.
        """
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(
                fsdp_enabled=False, pp_enabled=True, pp_degree=2
            ),
            device=torch.device("cpu"),
        )
        pp_mesh = MagicMock()
        pp_mesh.size.return_value = 2
        pp_mesh.get_group.return_value = "PP_PG"
        repl_sub = MagicMock()
        repl_sub.size.return_value = 2
        repl_sub.get_group.return_value = "REPL_PG"
        mock_non_moe = MagicMock()
        mock_non_moe.mesh_dim_names = ("fsdp_replicate", "fsdp_shard", "tp")
        mock_non_moe.__getitem__.side_effect = {"fsdp_replicate": repl_sub}.__getitem__
        mesh_context = MagicMock()
        mesh_context.pp_mesh = pp_mesh
        mesh_context.pp_size = 2
        mesh_context.ep_size = 1
        mesh_context.fsdp_non_moe_mesh = mock_non_moe
        mesh_context.device_mesh = None
        mesh_context.tp_size = 1
        mesh_context.cp_size = 1
        mesh_context.dp_replicate_size = 2
        mesh_context.dp_shard_size = 1

        mock_register = MagicMock()
        with patch(
            "hyper_parallel.compile.compiler._register_process_group", mock_register
        ):
            comp._init_device_mesh(mesh_context)

        registered = {c.args[0]: c.args[1] for c in mock_register.call_args_list}
        self.assertEqual(registered, {"pp": "PP_PG", "dp_replicate": "REPL_PG"})
        self.assertTrue(comp.pass_config.fsdp_enabled)
        self.assertEqual(comp.pass_config.dp_mode, "ddp")
        self.assertEqual(comp.pass_config.dp_replicate_degree, 2)
        self.assertEqual(comp._pp_group_name, "pp")

    def test_needs_mesh_init_true_for_pp_enabled_context(self):
        """A PP-enabled context must initialise even when ``pp_size==1``.

        Returning False here would skip ``_init_pp_from_context`` (and thus the
        ``pp_size`` / ``pp_degree`` validation and ``_reject_shard_without_fsdp``)
        and let ``PpPass`` split the world (DP) ranks into pipeline stages on
        its fallback group. The gate must let the init flow reject the mismatch.
        """
        mesh_context = MagicMock(vp_size=1)
        mesh_context.pp_size = 1
        mesh_context.dp_shard_size = 1
        mesh_context.dp_replicate_size = 1
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=False, pp_enabled=True),
            device=torch.device("cpu"),
            mesh_context=mesh_context,
        )
        self.assertTrue(comp._needs_mesh_init())

    def test_init_device_mesh_pp_context_rejects_pp_size_one(self):
        """``pp_enabled=True`` against a ``pp_size==1`` context fails loudly.

        A context with no PP axis cannot host pipeline stages; the compiler must
        reject it instead of silently treating the DP ranks as PP stages.
        """
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=False, pp_enabled=True, pp_degree=4),
            device=torch.device("cpu"),
        )
        mesh_context = MagicMock()
        mesh_context.pp_size = 1
        mesh_context.ep_size = 1
        mesh_context.tp_size = 1
        mesh_context.cp_size = 1
        mesh_context.dp_replicate_size = 1
        mesh_context.dp_shard_size = 4

        mock_register = MagicMock()
        with patch(
            "hyper_parallel.compile.compiler._register_process_group", mock_register
        ):
            with self.assertRaisesRegex(ValueError, "pp_size>1"):
                comp._init_device_mesh(mesh_context)
        mock_register.assert_not_called()

    def test_needs_mesh_init_promotes_non_pp_replica_only_dp(self):
        """A non-PP shard-less replicate mesh must initialise ``dp_replicate``.

        Without PP, ``_resolve_fsdp_intent`` disables FSDP because it keys on
        the shard size, so a pure-DP mesh (shard=1, replicate>1) would otherwise
        never register a group or all-reduce gradients. The compile gate must
        still initialise the mesh so the promotion below can happen.
        """
        mesh_context = MagicMock(vp_size=1)
        mesh_context.ep_size = 1
        mesh_context.dp_replicate_size = 2
        mesh_context.dp_shard_size = 1
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=False),
            device=torch.device("cpu"),
            mesh_context=mesh_context,
        )
        self.assertTrue(comp._needs_mesh_init())

        mesh_context.dp_replicate_size = 1
        self.assertFalse(comp._needs_mesh_init())

        # A sharding mesh must still reach the conflict check (and be rejected),
        # not silently skip mesh init and leave its shards unsynchronized.
        mesh_context.dp_shard_size = 2
        self.assertTrue(comp._needs_mesh_init())

    def test_init_device_mesh_rejects_non_pp_shard_without_fsdp(self):
        """A non-PP sharding mesh with fsdp_enabled=False is a conflict."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=False),
            device=torch.device("cpu"),
        )
        mesh_context = MagicMock()
        mesh_context.ep_size = 1
        mesh_context.dp_replicate_size = 2
        mesh_context.dp_shard_size = 2

        mock_register = MagicMock()
        with patch(
            "hyper_parallel.compile.compiler._register_process_group", mock_register
        ):
            with self.assertRaisesRegex(ValueError, "needs sharded DP"):
                comp._init_device_mesh(mesh_context)
        mock_register.assert_not_called()
        self.assertFalse(comp.pass_config.fsdp_enabled)

    def test_init_device_mesh_promotes_non_pp_pure_dp_to_ddp(self):
        """A non-PP ``dp_shard_size==1`` replicate mesh runs as effective DDP."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=False),
            device=torch.device("cpu"),
        )
        repl_sub = MagicMock()
        repl_sub.size.return_value = 2
        repl_sub.get_group.return_value = "REPL_PG"
        mock_non_moe = MagicMock()
        mock_non_moe.mesh_dim_names = ("fsdp_replicate", "fsdp_shard", "tp")
        mock_non_moe.__getitem__.side_effect = {"fsdp_replicate": repl_sub}.__getitem__
        mesh_context = MagicMock()
        mesh_context.ep_size = 1
        mesh_context.fsdp_non_moe_mesh = mock_non_moe
        mesh_context.device_mesh = None
        mesh_context.dp_replicate_size = 2
        mesh_context.dp_shard_size = 1

        mock_register = MagicMock()
        with patch(
            "hyper_parallel.compile.compiler._register_process_group", mock_register
        ):
            comp._init_device_mesh(mesh_context)

        registered = {c.args[0]: c.args[1] for c in mock_register.call_args_list}
        self.assertEqual(registered, {"dp_replicate": "REPL_PG"})
        self.assertTrue(comp.pass_config.fsdp_enabled)
        self.assertEqual(comp.pass_config.dp_mode, "ddp")
        self.assertEqual(comp.pass_config.dp_replicate_degree, 2)
        self.assertEqual(
            comp._build_pass_kwargs()["dp_replicate_group_name"], "dp_replicate"
        )

    def test_compile_promotes_replica_only_dp_with_ep(self) -> None:
        """Dense DDP and replicated experts use distinct groups even with both shard sizes one."""
        dense = MagicMock(mesh_dim_names=("fsdp_replicate", "fsdp_shard", "tp"))
        dense["fsdp_replicate"].size.return_value = 4
        expert = MagicMock(mesh_dim_names=("edp_replicate", "edp_shard", "ep"))
        axes = {name: MagicMock() for name in ("edp_shard", "edp_replicate", ("edp_replicate", "edp_shard"))}
        axes["edp_shard"].size.return_value = 1
        axes["edp_replicate"].size.return_value = 2
        expert.__getitem__.side_effect = axes.__getitem__
        context = MeshContext(
            dp_size=4, dp_replicate_size=4, dp_shard_size=1, ep_size=2, edp_shard_size=1,
            fsdp_non_moe_mesh=dense, fsdp_moe_mesh=expert,
        )
        model = nn.Sequential(_make_model(), _make_model())
        model[1].local_expert_count = 1
        compiler = GraphCompiler(
            model, _mse_train_fn, PassConfig(fsdp_enabled=False), device=torch.device("cpu"), mesh_context=context,
        )
        x, y = _fixed_batch()
        with (
            patch("hyper_parallel.compile.compiler.dist.is_initialized", return_value=True),
            patch("hyper_parallel.compile.compiler.dist.get_world_size", return_value=4),
            patch("hyper_parallel.compile.compiler._register_process_group"),
            patch("hyper_parallel.compile.compiler.PassPipeline.run", side_effect=lambda graph, **kwargs: graph) as run,
        ):
            compiler.compile(x=x, y=y)

        self.assertTrue(compiler.pass_config.fsdp_enabled)
        self.assertEqual(compiler.pass_config.dp_mode, "ddp")
        self.assertEqual(compiler.pass_config.dp_replicate_degree, 4)
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["dp_replicate_group_name"], "dp_replicate")
        spec = kwargs["fsdp_plan"].spec("1.weight")
        self.assertEqual((spec.mode, spec.degree), ("replicate", 1))
        self.assertEqual((spec.replicate_group_name, spec.replicate_degree), ("fsdp_expert_replicate", 2))

    def test_build_fsdp_plan_hsdp_carries_replicate_axis(self):
        """HSDP shard-unit specs must also all-reduce on ``dp_replicate``."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(
                fsdp_enabled=True, dp_mode="hsdp", fsdp_degree=2, dp_replicate_degree=2
            ),
            device=torch.device("cpu"),
        )
        comp._parameter_groups = {"weight": ("fsdp_unit_0", 2)}
        spec = comp._build_fsdp_plan().spec("weight")
        self.assertEqual((spec.group_name, spec.degree), ("fsdp_unit_0", 2))
        self.assertEqual(
            (spec.replicate_group_name, spec.replicate_degree), ("dp_replicate", 2)
        )
        self.assertEqual(spec.mode, "shard")

    def test_build_fsdp_plan_ddp_replicates_on_dp_replicate(self):
        """DDP must reduce the full gradient on ``dp_replicate``, not shard."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(
                fsdp_enabled=True, dp_mode="ddp", dp_replicate_degree=4
            ),
            device=torch.device("cpu"),
        )
        comp._parameter_groups = {"weight": ("fsdp_unit_0", 1)}
        spec = comp._build_fsdp_plan().spec("weight")
        self.assertEqual(
            (spec.group_name, spec.degree, spec.mode),
            ("dp_replicate", 4, "replicate"),
        )
        self.assertIsNone(spec.replicate_group_name)

    def test_build_fsdp_plan_ddp_keeps_expert_edp_axes(self):
        """DDP must not collapse expert params onto the dense replicate group."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(
                fsdp_enabled=True, dp_mode="ddp", dp_replicate_degree=4
            ),
            device=torch.device("cpu"),
        )
        comp._parameter_groups = {
            "dense": ("fsdp_unit_0", 1),
            "expert": ("fsdp_unit_1", 2),
        }
        comp._expert_param_names = {"expert"}
        comp._expert_fsdp_mesh = MagicMock()
        comp._expert_shard_degree = 2
        comp._expert_replicate_group_name = "fsdp_expert_replicate"
        comp._expert_replicate_degree = 2
        plan = comp._build_fsdp_plan()
        dense = plan.spec("dense")
        self.assertEqual((dense.group_name, dense.degree, dense.mode), ("dp_replicate", 4, "replicate"))
        expert = plan.spec("expert")
        self.assertEqual((expert.group_name, expert.degree), ("fsdp_unit_1", 2))
        self.assertEqual(
            (expert.replicate_group_name, expert.replicate_degree),
            ("fsdp_expert_replicate", 2),
        )

    def test_build_pass_kwargs_hands_gradient_policy_to_fsdp_pass(self):
        """Forward the DP loss domain independently of the expert group size."""
        context = MagicMock(dp_size=8, cp_size=1, tp_size=1, loss_parallel=False, ep_size=4,
                            edp_shard_size=2, vp_size=1, vdp_shard_size=2)
        comp = GraphCompiler(
            model=_make_model(), train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_degree=4), device=torch.device("cpu"), mesh_context=context,
        )
        self.assertNotIn("gradient_reductions", comp._build_pass_kwargs())
        comp._expert_param_names = {"weight"}
        comp._expert_fsdp_mesh = MagicMock()
        comp._expert_shard_degree = 2
        kwargs = comp._build_pass_kwargs()
        self.assertEqual(set(kwargs["gradient_reductions"]), {"weight"})
        self.assertEqual(kwargs["gradient_reductions"]["weight"].reduce_op, "sum")
        self.assertEqual(kwargs["gradient_reductions"]["weight"].divisor, 8)
        self.assertNotIn("expert_parallel_degree", kwargs)
        spec = kwargs["fsdp_plan"].params["weight"]
        self.assertEqual(spec.group_name, "fsdp_expert")
        self.assertEqual(spec.degree, 2)

    def test_tp_source_policies_and_replicated_gradients_are_forwarded(self):
        """Source-sharded weights and tied aliases avoid replicated-TP gradient sums."""
        model = _make_model()
        model.register_parameter("alias", model.weight)
        replica, shard = MagicMock(), MagicMock()
        replica.is_replicate.return_value = True
        shard.is_replicate.return_value = False
        tp = MagicMock(mesh_dim_names=("tp",), rank_list=(0, 1))
        tp.size.return_value = 2
        tp.__getitem__.return_value = tp
        tp.flatten.return_value = tp
        source = {"weight": ((shard,), tp), "bias": ((replica,), tp)}
        context = MagicMock(dp_size=4, cp_size=1, tp_size=2, loss_parallel=False, vp_size=1)
        comp = GraphCompiler(model, _mse_train_fn, PassConfig(fsdp_degree=4),
                             mesh_context=context, source_shard_info=source)
        with patch.object(comp, "_register_mesh_group") as register:
            kwargs = comp._build_pass_kwargs()
        self.assertEqual(set(kwargs["gradient_reductions"]), {"weight", "bias", "alias"})
        self.assertTrue(all(policy.reduce_op == "sum" and policy.divisor == 8
                            for policy in kwargs["gradient_reductions"].values()))
        self.assertEqual(kwargs["source_gradient_groups"], {"bias": "fsdp_source_0"})
        register.assert_called_once_with("fsdp_source_0", tp)
        self.assertIs(comp.source_layout_for_parameter("alias"), source["weight"])

    def test_tp_source_policies_without_fsdp_are_forwarded(self):
        """PP+TP with DP disabled still forwards source scaling and TP all-reduce."""
        model = _make_model()
        replica, shard = MagicMock(), MagicMock()
        replica.is_replicate.return_value = True
        shard.is_replicate.return_value = False
        tp = MagicMock(mesh_dim_names=("tp",), rank_list=(0, 1))
        tp.size.return_value = 2
        tp.__getitem__.return_value = tp
        tp.flatten.return_value = tp
        source = {"weight": ((shard,), tp), "bias": ((replica,), tp)}
        context = MagicMock(
            dp_size=1, cp_size=1, tp_size=2, pp_size=2, loss_parallel=False, vp_size=1
        )
        comp = GraphCompiler(
            model,
            _mse_train_fn,
            PassConfig(fsdp_enabled=False, pp_enabled=True, pp_degree=2),
            mesh_context=context,
            source_shard_info=source,
        )
        with patch.object(comp, "_register_mesh_group") as register:
            kwargs = comp._build_pass_kwargs()
        self.assertEqual(set(kwargs["gradient_reductions"]), {"weight", "bias"})
        self.assertTrue(all(
            policy.reduce_op == "sum" and policy.divisor == 2
            for policy in kwargs["gradient_reductions"].values()
        ))
        self.assertEqual(kwargs["source_gradient_groups"], {"bias": "fsdp_source_0"})
        register.assert_called_once_with("fsdp_source_0", tp)

    def test_tp_requires_source_layout_before_capture(self):
        """Localized TP parameters cannot silently lose their gradient-sync semantics."""
        context = MagicMock(tp_size=2, ep_size=1, vp_size=1)
        for source in (None, {}):
            comp = GraphCompiler(_make_model(), _mse_train_fn, mesh_context=context, source_shard_info=source)
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "Graph TP requires source_shard_info"):
                comp.compile()

    def test_init_device_mesh_pp_rejects_invalid_topology(self):
        """Test PP rejects an external MeshContext, HSDP, and untiled degrees."""
        cases = (
            ({"fsdp_degree": 2}, MagicMock(), "fsdp", "MeshContext"),
            ({"fsdp_degree": 2, "dp_mode": "hsdp"}, None, "hsdp", "3-D"),
            ({"pp_degree": 3, "fsdp_degree": 2}, None, "fsdp", "tile the world"),
        )
        for overrides, context, dp_mode, match in cases:
            with self.subTest(match=match):
                cfg = {"fsdp_enabled": True, "pp_enabled": True, "pp_degree": 2}
                cfg.update(overrides)
                comp = GraphCompiler(
                    model=_make_model(),
                    train_fn=_mse_train_fn,
                    pass_config=PassConfig(**cfg),
                    device=torch.device("cpu"),
                )
                mock_dist = MagicMock()
                mock_dist.get_world_size.return_value = 4
                with patch("hyper_parallel.compile.compiler.dist", mock_dist):
                    with self.assertRaisesRegex(ValueError, match):
                        comp._init_pp_dp_mesh(dp_mode, context)

    def test_init_device_mesh_context_upgrades_fsdp_to_hsdp(self):
        """Test a replicate axis > 1 upgrades ``dp_mode='fsdp'`` to ``'hsdp'``.

        Eager ``fully_shard`` picks HSDP from ``dp_replicate_size > 1``; the
        graph path must not silently treat such a mesh as plain FSDP.
        """
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=True),  # dp_mode defaults "fsdp"
            device=torch.device("cpu"),
        )
        repl_sub = MagicMock()
        repl_sub.size.return_value = 2
        repl_sub.get_group.return_value = "REPL_PG"
        shard_sub = MagicMock()
        shard_sub.size.return_value = 2
        shard_sub.get_group.return_value = "SHARD_PG"
        mock_non_moe = MagicMock()
        mock_non_moe.mesh_dim_names = ("fsdp_replicate", "fsdp_shard", "tp")
        mock_non_moe.__getitem__.side_effect = {
            "fsdp_replicate": repl_sub,
            "fsdp_shard": shard_sub,
            ("fsdp_replicate", "fsdp_shard"): MagicMock(),
        }.__getitem__
        mesh_context = MagicMock()
        mesh_context.ep_size = 1
        mesh_context.fsdp_non_moe_mesh = mock_non_moe
        mesh_context.device_mesh = None
        mesh_context.dp_replicate_size = 2
        mesh_context.dp_shard_size = 2

        mock_register = MagicMock()
        with patch(
            "hyper_parallel.compile.compiler._register_process_group", mock_register
        ):
            comp._init_device_mesh(mesh_context)

        self.assertEqual(comp.pass_config.dp_mode, "hsdp")
        registered = {c.args[0]: c.args[1] for c in mock_register.call_args_list}
        self.assertEqual(registered, {"dp_replicate": "REPL_PG", "fsdp": "SHARD_PG"})
        self.assertEqual(comp.pass_config.fsdp_degree, 2)
        self.assertEqual(comp.pass_config.dp_replicate_degree, 2)

    def test_world_mesh_replica_axis_drives_registration_and_parameter_plan(self):
        """Use the actual world mesh when the legacy replica count is unset."""
        mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("dp_replicate", "dp_shard", "cp"),
                                rank_list=tuple(range(8)), init_backend=False)
        context = MeshContext(device_mesh=mesh, dp_size=4, dp_shard_size=2, cp_size=2)
        config = FSDP2Config(dp_shard_size=2, wrapper_class=["Linear"])
        compiler = GraphCompiler(
            nn.Sequential(_make_model()), _mse_train_fn, PassConfig(fsdp_enabled=True), device=torch.device("cpu"),
            trainer_config=SimpleNamespace(fsdp_config=config), mesh_context=context,
        )

        with patch.object(compiler, "_register_mesh_group") as register:
            compiler._init_device_mesh(context)
            compiler._bind_parameter_meshes()
            spec = compiler._build_fsdp_plan().spec("0.weight")

        registered = {call.args[0]: call.args[1] for call in register.call_args_list}
        self.assertEqual(compiler.pass_config.dp_mode, "hsdp")
        self.assertEqual(spec.degree, 4)
        self.assertEqual(spec.replicate_degree, 2)
        self.assertEqual(spec.replicate_group_name, "dp_replicate")
        self.assertEqual(registered[spec.replicate_group_name].rank_list, mesh["dp_replicate"].rank_list)
        self.assertEqual(registered[spec.group_name].rank_list, mesh[("dp_shard", "cp")].rank_list)

    def test_init_device_mesh_context_downgrades_hsdp_to_fsdp(self):
        """Test a 1-wide replicate axis downgrades ``'hsdp'`` to ``'fsdp'``."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=True, dp_mode="hsdp"),
            device=torch.device("cpu"),
        )
        shard_sub = MagicMock()
        shard_sub.size.return_value = 4
        shard_sub.get_group.return_value = "SHARD_PG"
        mock_non_moe = MagicMock()
        mock_non_moe.mesh_dim_names = ("fsdp_replicate", "fsdp_shard", "tp")
        mock_non_moe.__getitem__.side_effect = {"fsdp_shard": shard_sub}.__getitem__
        mesh_context = MagicMock()
        mesh_context.ep_size = 1
        mesh_context.fsdp_non_moe_mesh = mock_non_moe
        mesh_context.device_mesh = None
        mesh_context.dp_replicate_size = 1
        mesh_context.dp_shard_size = 4

        mock_register = MagicMock()
        with patch(
            "hyper_parallel.compile.compiler._register_process_group", mock_register
        ):
            comp._init_device_mesh(mesh_context)

        self.assertEqual(comp.pass_config.dp_mode, "fsdp")
        self.assertEqual(mock_register.call_args.args[0], "fsdp")
        self.assertEqual(comp.pass_config.fsdp_degree, 4)

    def test_init_device_mesh_context_ddp_rejects_sharding(self):
        """Test ``dp_mode='ddp'`` with a sharding mesh raises (use ``hsdp``)."""
        comp = GraphCompiler(
            model=_make_model(),
            train_fn=_mse_train_fn,
            pass_config=PassConfig(fsdp_enabled=True, dp_mode="ddp"),
            device=torch.device("cpu"),
        )
        mesh_context = MagicMock()
        mesh_context.ep_size = 1
        mesh_context.fsdp_non_moe_mesh = None
        mesh_context.device_mesh = MagicMock()
        mesh_context.dp_replicate_size = 1
        mesh_context.dp_shard_size = 2

        with self.assertRaises(ValueError) as ctx:
            comp._init_device_mesh(mesh_context)
        self.assertIn("dp_shard_size", str(ctx.exception))


class TestParameterLayoutMeshFallback(unittest.TestCase):
    """Standalone compilers retain the meshes chosen during initialization."""

    def test_plain_graph_layouts_without_distributed_initialization(self):
        """Lazy metadata access needs neither FSDP wrapping nor process groups."""
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("fsdp_shard",),
                                rank_list=(0,), init_backend=False)
        for enabled in (False, True):
            with self.subTest(fsdp_enabled=enabled):
                model = _make_model()
                compiler = GraphCompiler(model, _mse_train_fn, pass_config=PassConfig(fsdp_enabled=enabled),
                                         mesh_context=MeshContext(fsdp_non_moe_mesh=mesh))
                with patch("hyper_parallel.compile.compiler.dist.is_initialized", return_value=False), \
                        patch.object(compiler, "_register_mesh_group") as register:
                    compiler.compile(x=torch.ones(2, 4), y=torch.zeros(2, 4))
                    layouts = compiler.parameter_layouts
                register.assert_not_called()
                self.assertEqual(layouts[model.weight].placements, (Replicate(),))
                self.assertEqual(layouts[model.weight].tensor_shape, tuple(model.weight.shape))

    def test_dense_and_expert_layouts_without_fsdp_config(self):
        """Fallback retains source EP sharding even for a singleton EDP axis."""
        for ep in (4, 8):
            with self.subTest(ep=ep):
                dense = init_device_mesh("cpu", (8,), mesh_dim_names=("fsdp_shard",),
                                         rank_list=tuple(range(8)), init_backend=False)
                expert = init_device_mesh("cpu", (8 // ep, ep), mesh_dim_names=("edp_shard", "ep"),
                                          rank_list=tuple(range(8)), init_backend=False)
                model = nn.Module()
                model.dense = nn.Parameter(torch.ones(2, 4))
                model.experts = nn.Linear(4, 2, bias=False)
                model.experts.local_expert_count = 2
                context = MeshContext(fsdp_non_moe_mesh=dense, fsdp_moe_mesh=expert,
                                      dp_size=8, dp_shard_size=8, ep_size=ep, edp_shard_size=8 // ep)
                compiler = GraphCompiler(model, _mse_train_fn, mesh_context=context)
                with patch.object(compiler, "_register_mesh_group"):
                    compiler._init_device_mesh(context)
                compiler._bind_parameter_meshes()
                self.assertEqual(compiler._parameter_meshes, {})
                compiler._joint_graph = SimpleNamespace(graph_module=SimpleNamespace())
                layouts = compiler.parameter_layouts
                self.assertEqual(layouts[model.dense].mesh.mesh_dim_names, ("fsdp_shard",))
                expert_layout = layouts[model.experts.weight]
                self.assertEqual(expert_layout.mesh.mesh_dim_names, ("edp_shard", "ep"))
                self.assertEqual(expert_layout.placements, (Replicate(), Shard(0)))
                self.assertEqual(expert_layout.tensor_shape, (2 * ep, 4))

    def test_expert_layout_includes_edp_replicate_axis(self):
        """Expert layouts describe replication and sharding, in mesh order."""
        dense = init_device_mesh(
            "cpu",
            (8,),
            mesh_dim_names=("fsdp_shard",),
            rank_list=tuple(range(8)),
            init_backend=False,
        )
        expert = init_device_mesh(
            "cpu",
            (2, 2, 2),
            mesh_dim_names=("edp_replicate", "edp_shard", "ep"),
            rank_list=tuple(range(8)),
            init_backend=False,
        )
        model = nn.Module()
        model.dense = nn.Parameter(torch.ones(2, 4))
        model.experts = nn.Linear(4, 2, bias=False)
        model.experts.local_expert_count = 2
        context = MeshContext(
            fsdp_non_moe_mesh=dense,
            fsdp_moe_mesh=expert,
            dp_size=8,
            dp_shard_size=8,
            ep_size=2,
            edp_shard_size=2,
        )
        compiler = GraphCompiler(model, _mse_train_fn, mesh_context=context)
        with patch.object(compiler, "_register_mesh_group"):
            compiler._init_device_mesh(context)
        compiler._bind_parameter_meshes()
        compiler._joint_graph = SimpleNamespace(
            graph_module=SimpleNamespace(
                fsdp_sharded_param_names=frozenset({"experts.weight"})
            )
        )
        expert_layout = compiler.parameter_layouts[model.experts.weight]
        self.assertEqual(
            expert_layout.mesh.mesh_dim_names, ("edp_replicate", "edp_shard", "ep")
        )
        self.assertTrue(expert_layout.placements[0].is_replicate())
        self.assertTrue(expert_layout.placements[1].is_shard(0))
        self.assertTrue(expert_layout.placements[2].is_shard(0))
        self.assertEqual(expert_layout.tensor_shape, (8, 4))

    def test_legacy_named_world_metadata_flattens_dp_and_cp(self):
        """Retain world-only layout queries without a dense mesh or FSDP config."""
        for replicate in (1, 2):
            with self.subTest(replicate=replicate):
                shape = (replicate, 2, 2)
                mesh = init_device_mesh("cpu", shape, mesh_dim_names=("dp_replicate", "dp_shard", "cp"),
                                        rank_list=tuple(range(replicate * 4)), init_backend=False)
                context = MeshContext(device_mesh=mesh, dp_replicate_size=replicate, dp_shard_size=2)
                model = _make_model()
                compiler = GraphCompiler(model, _mse_train_fn, PassConfig(fsdp_enabled=False), mesh_context=context)
                compiler._joint_graph = SimpleNamespace(graph_module=SimpleNamespace())
                with patch.object(compiler, "_register_mesh_group") as register:
                    layout = compiler.parameter_layouts[model.weight]
                register.assert_not_called()
                expected = ("fsdp_shard",) if replicate == 1 else ("dp_replicate", "fsdp_shard")
                self.assertEqual(layout.mesh.mesh_dim_names, expected)
                self.assertEqual(layout.mesh.mesh_shape[-1], 4)

    def test_hsdp_and_named_world_layout_meshes(self):
        """Use initialized child axes rather than reconstructing mesh selection."""
        for world_only in (False, True):
            with self.subTest(world_only=world_only):
                names = ("dp", "cp", "tp") if world_only else ("fsdp_replicate", "fsdp_shard", "tp")
                mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=names,
                                        rank_list=tuple(range(8)), init_backend=False)
                context = MeshContext(device_mesh=mesh, fsdp_non_moe_mesh=None if world_only else mesh,
                                      dp_replicate_size=1 if world_only else 2, dp_shard_size=2)
                model = _make_model()
                compiler = GraphCompiler(model, _mse_train_fn, mesh_context=context)
                with patch.object(compiler, "_register_mesh_group"):
                    compiler._init_device_mesh(context)
                expected = ("dp",) if world_only else ("fsdp_replicate", "fsdp_shard")
                self.assertEqual(compiler._fsdp_mesh.mesh_dim_names, expected)
                compiler._joint_graph = SimpleNamespace(graph_module=SimpleNamespace())
                layout_names = expected if world_only else (*expected, "tp")
                self.assertEqual(compiler.parameter_layouts[model.weight].mesh.mesh_dim_names, layout_names)


class TestGraphCompilerMicroBatches(unittest.TestCase):
    """Whole-step entry point used by Trainer-driven graph PP."""

    def test_whole_step_registers_pytree_before_validation(self) -> None:
        """Register custom leaves once across invalid input, lazy compilation and replay."""
        class Features(list):
            """A container registered only by the compiler's preparation hook."""

        def register_features():
            torch.utils._pytree.register_pytree_node(
                Features, lambda values: (list(values), None), lambda values, _: Features(values)
            )
            self.addCleanup(torch.utils._pytree._deregister_pytree_node, Features)

        compiler = GraphCompiler(
            _make_model(), lambda model, x: model(x[0]).sum(), PassConfig(pp_enabled=True, pp_degree=2)
        )
        compiler.set_pytree_pre_hook(register_features)
        schedule = SimpleNamespace(grad_reduction="sum", num_microbatches=2)
        compiler.add_post_compile_hook(lambda: setattr(compiler._joint_graph.graph_module, "pp_schedule", schedule))
        batches = [{"x": Features([torch.randn(2, 4)])} for _ in range(2)]
        with self.assertRaisesRegex(ValueError, "dtype/device"):
            compiler.forward_backward_micro_batches([batches[0], {"x": Features([torch.ones(2, 4).double()])}])

        grads = [torch.zeros_like(param) for param in compiler.model.parameters()]
        outputs = [(torch.zeros(()), grads.copy(), {}) for _ in range(2)]
        with patch.object(compiler, "_run_graph", side_effect=outputs) as run:
            for _ in range(2):
                compiler.forward_backward_micro_batches(batches)
                grouped = run.call_args.kwargs["x"][0]
                for index, batch in enumerate(batches):
                    self.assertIs(grouped[index], batch["x"][0])

    def test_whole_step_checks_traced_aliases_and_metadata(self) -> None:
        """Reject mismatched later microbatches before running any pipeline stage."""
        model = _make_model()
        compiler = GraphCompiler(model, lambda model, x, y: (model(x) + model(y)).sum())
        x = torch.ones(2, 4)
        first = {"x": x, "y": x}
        compiler.compile(**first)
        compiler.pass_config.pp_enabled = True
        compiler._joint_graph.graph_module.pp_schedule = SimpleNamespace(grad_reduction="sum", num_microbatches=2)
        transposed = x.T.contiguous().T
        differentiable = x.clone().requires_grad_()
        with patch.object(compiler, "_run_graph") as run:
            for left, right, reason in (
                (x, x * 3, "aliasing"),
                (transposed, transposed, "stride"),
                (differentiable, differentiable, "requires_grad"),
            ):
                with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, f"micro-batch 1.*{reason}"):
                    compiler.forward_backward_micro_batches([first, {"x": left, "y": right}])
            run.assert_not_called()

    def test_whole_step_rejects_invalid_entry(self) -> None:
        """Reject non-PP, empty, and post-compile-failed entries before running."""
        with self.subTest(case="no pp"):
            compiler = GraphCompiler(_make_model(), _mse_train_fn, device=torch.device("cpu"))
            with self.assertRaisesRegex(ValueError, "requires graph pipeline"):
                compiler.forward_backward_micro_batches([{"x": torch.zeros(2, 4)}])
        with self.subTest(case="empty"):
            compiler = GraphCompiler(_make_model(), _mse_train_fn, device=torch.device("cpu"))
            with self.assertRaisesRegex(ValueError, "at least one micro-batch"):
                compiler.forward_backward_micro_batches([])
        with self.subTest(case="post-compile failed"):
            compiler = GraphCompiler(
                _make_model(), _mse_train_fn,
                PassConfig(pp_enabled=True, pp_degree=2, pp_microbatch_size=2),
                device=torch.device("cpu"),
            )
            compiler._post_compile_error = RuntimeError("boom")
            with self.assertRaisesRegex(RuntimeError, "rebuild the trainer"):
                compiler.forward_backward_micro_batches([{"x": torch.zeros(2, 4)}])

    def test_whole_step_pp_passes_per_microbatch_lists_without_copy(self) -> None:
        """Graph PP forwards each microbatch value verbatim, field-major."""
        model = _make_model()
        compiler = GraphCompiler(
            model, _mse_train_fn, PassConfig(pp_enabled=True, pp_degree=2, pp_microbatch_size=2),
            device=torch.device("cpu"),
        )
        batches = [
            {"model_inputs": {"x": torch.zeros(2, 4)}, "labels": torch.zeros(1), "count": torch.tensor(4)},
            {"model_inputs": {"x": torch.ones(2, 4)}, "labels": torch.ones(1), "count": torch.tensor(6)},
        ]

        schedule = SimpleNamespace(grad_reduction="sum", num_microbatches=2)
        with patch.object(compiler, "compile", side_effect=lambda **inputs: setattr(
            compiler,
            "_joint_graph",
            SimpleNamespace(graph_module=SimpleNamespace(pp_schedule=schedule)),
        )) as compile_mock:
            with patch.object(
                compiler, "_run_graph", return_value=(torch.zeros(()), [], {})
            ) as run_mock:
                with patch.object(compiler, "_accumulate_grads"):
                    compiler.forward_backward_micro_batches(batches)

        self.assertEqual(compile_mock.call_args.kwargs["model_inputs"]["x"].shape[0], 2)
        self.assertEqual(compiler._pp_num_microbatches, 2)
        run_inputs = run_mock.call_args.kwargs
        # Each leaf is a list over microbatches holding the original tensors.
        self.assertIs(run_inputs["model_inputs"]["x"][0], batches[0]["model_inputs"]["x"])
        self.assertIs(run_inputs["model_inputs"]["x"][1], batches[1]["model_inputs"]["x"])
        self.assertEqual(run_inputs["count"][1].item(), 6)
        self.assertIs(run_inputs["validate_inputs"], False)

    def test_micro_batch_list_inputs_field_major_and_structure(self) -> None:
        """Re-flattening yields (field, microbatch) order; structure must match."""
        batches = [
            {"model_inputs": {"x": torch.zeros(2, 3)}, "count": torch.tensor(4)},
            {"model_inputs": {"x": torch.ones(2, 3)}, "count": torch.tensor(6)},
        ]
        inputs = GraphCompiler._micro_batch_list_inputs(batches)
        flat, _ = torch.utils._pytree.tree_flatten(inputs)
        self.assertEqual(len(flat), 4)
        self.assertIs(flat[0], batches[0]["model_inputs"]["x"])
        self.assertIs(flat[1], batches[1]["model_inputs"]["x"])
        self.assertEqual([leaf.item() for leaf in flat[2:]], [4, 6])
        with self.assertRaisesRegex(ValueError, "different pytree structures"):
            GraphCompiler._micro_batch_list_inputs([
                {"x": torch.zeros(2, 3)},
                {"y": torch.zeros(2, 3)},
            ])

    def test_micro_batch_list_inputs_does_not_run_custom_unflatten(self) -> None:
        """Feature: Graph PP packed-sequence inputs.

        Description: Group two micro-batches whose leaves live inside a custom
            pytree node whose unflatten reads tensor shapes.
        Expectation: Grouping emits the same field-major flat leaf order without
            invoking the node's tensor-only unflatten.
        """
        device = torch.device("cpu")

        def packed(ends: list[int]) -> GraphPackedSequence:
            """Build one prepared graph packing input."""
            value = GraphPackedSequence(
                torch.tensor(ends, dtype=torch.int32), 0, 8, 8,
            ).prepare(device, (2,))
            value.prepare_graph_packing_geometry(device)
            return value

        batches = [
            {"packed": packed([0, 4, 8]), "x": torch.zeros(2, 3), "count": torch.tensor(4)},
            {"packed": packed([0, 2, 8]), "x": torch.ones(2, 3), "count": torch.tensor(6)},
        ]
        per_microbatch = [torch.utils._pytree.tree_flatten(batch)[0] for batch in batches]
        expected = [
            value
            for leaf_index in range(len(per_microbatch[0]))
            for value in (per_microbatch[0][leaf_index], per_microbatch[1][leaf_index])
        ]

        inputs = GraphCompiler._micro_batch_list_inputs(batches)
        flat, _ = torch.utils._pytree.tree_flatten(inputs)

        # The custom node stays opaque: grouping must not call its tensor-only
        # unflatten or rebuild a GraphPackedSequence from list-valued leaves.
        self.assertIsInstance(inputs["packed"], list)
        self.assertEqual(len(flat), len(expected))
        for got, want in zip(flat, expected):
            self.assertIs(got, want)

    def test_whole_step_rejects_stale_compiled_graph(self) -> None:
        """Reject a compiled graph built for a different contract or count."""
        cases = {
            "mean": (
                SimpleNamespace(grad_reduction="mean"),
                [{"x": torch.zeros(2, 4)}],
                "mean microbatch reduction",
            ),
            "count": (
                SimpleNamespace(grad_reduction="sum", num_microbatches=2),
                [{"x": torch.zeros(2, 4)}] * 3,
                "different microbatch",
            ),
            "no schedule": (None, [{"x": torch.zeros(2, 4)}], "without a PP schedule"),
        }
        for name, (schedule, batches, message) in cases.items():
            with self.subTest(case=name):
                compiler = GraphCompiler(
                    _make_model(), _mse_train_fn,
                    PassConfig(pp_enabled=True, pp_degree=2, pp_microbatch_size=2),
                    device=torch.device("cpu"),
                )
                compiler._joint_graph = SimpleNamespace(
                    graph_module=SimpleNamespace(pp_schedule=schedule)
                )
                with patch.object(compiler, "_run_graph") as run_mock:
                    with self.assertRaisesRegex(ValueError, message):
                        compiler.forward_backward_micro_batches(batches)
                run_mock.assert_not_called()

    def test_whole_step_first_compile_requires_pp_schedule(self) -> None:
        """A first compile that skipped PpPass fails clearly, not on pytree shape."""
        compiler = GraphCompiler(
            _make_model(), _mse_train_fn,
            PassConfig(pp_enabled=True, pp_degree=2, pp_microbatch_size=2),
            device=torch.device("cpu"),
        )

        def _skip_pp_compile(**inputs):
            del inputs
            compiler._joint_graph = SimpleNamespace(
                graph_module=SimpleNamespace()
            )

        with patch.object(compiler, "compile", side_effect=_skip_pp_compile):
            with patch.object(compiler, "_run_graph") as run_mock:
                with self.assertRaisesRegex(ValueError, "without a PP schedule"):
                    compiler.forward_backward_micro_batches(
                        [{"x": torch.zeros(2, 4)}]
                    )
        run_mock.assert_not_called()

    def test_whole_step_shape_contract(self) -> None:
        """Static traces reject shape changes; dynamic traces allow them."""
        config = PassConfig(pp_enabled=True, pp_degree=2, pp_microbatch_size=2)
        batches = [{"x": torch.zeros(2, 4)}, {"x": torch.zeros(3, 4)}]
        with self.subTest(case="static"):
            compiler = GraphCompiler(
                _make_model(), _mse_train_fn, config, device=torch.device("cpu")
            )
            with patch.object(compiler, "_run_graph") as run_mock:
                with self.assertRaisesRegex(ValueError, "share shapes"):
                    compiler.forward_backward_micro_batches(batches)
            run_mock.assert_not_called()
        with self.subTest(case="dynamic"):
            compiler = GraphCompiler(
                _make_model(), _mse_train_fn, config,
                device=torch.device("cpu"), dynamic=True,
            )
            compiler._joint_graph = SimpleNamespace(
                graph_module=SimpleNamespace(
                    pp_schedule=SimpleNamespace(grad_reduction="sum", num_microbatches=2)
                )
            )
            with patch.object(compiler, "_run_graph", return_value=(torch.zeros(()), [], {})) as run_mock:
                with patch.object(compiler, "_accumulate_grads"):
                    compiler.forward_backward_micro_batches(batches)
            run_mock.assert_called_once()
            # Dynamic traces accept the varying shapes and forward them verbatim.
            self.assertEqual(tuple(run_mock.call_args.kwargs["x"][1].shape), (3, 4))

    def test_whole_step_realigns_reordered_keys_to_traced_spec(self) -> None:
        """A later step's dict key order must not reorder positional stub inputs."""
        compiler = GraphCompiler(
            _make_model(), _mse_train_fn,
            PassConfig(pp_enabled=True, pp_degree=2, pp_microbatch_size=2),
            device=torch.device("cpu"),
        )
        compiler._joint_graph = SimpleNamespace(
            graph_module=SimpleNamespace(
                pp_schedule=SimpleNamespace(grad_reduction="sum", num_microbatches=2)
            )
        )
        first = [
            {"input_ids": torch.zeros(1, 2), "labels": torch.ones(1, 2)},
            {"input_ids": torch.full((1, 2), 2.0), "labels": torch.full((1, 2), 3.0)},
        ]
        with patch.object(
            compiler, "_run_graph", return_value=(torch.zeros(()), [], {})
        ):
            with patch.object(compiler, "_accumulate_grads"):
                compiler.forward_backward_micro_batches(first)

        reordered = [
            {"labels": first[0]["labels"], "input_ids": first[0]["input_ids"]},
            {"labels": first[1]["labels"], "input_ids": first[1]["input_ids"]},
        ]
        with patch.object(
            compiler, "_run_graph", return_value=(torch.zeros(()), [], {})
        ) as run_mock:
            with patch.object(compiler, "_accumulate_grads"):
                compiler.forward_backward_micro_batches(reordered)

        run_inputs = run_mock.call_args.kwargs
        # Canonical traced order is pinned by the first compile, regardless of
        # the reordered dict this step supplied.
        self.assertEqual(
            [key for key in run_inputs if key != "validate_inputs"],
            ["input_ids", "labels"],
        )
        self.assertIs(run_inputs["input_ids"][0], first[0]["input_ids"])
        self.assertIs(run_inputs["labels"][1], first[1]["labels"])

    def test_whole_step_rejects_shape_change_across_steps(self) -> None:
        """A later step must keep the shapes baked into the first compile."""
        compiler = GraphCompiler(
            _make_model(), _mse_train_fn,
            PassConfig(pp_enabled=True, pp_degree=2, pp_microbatch_size=2),
            device=torch.device("cpu"),
        )
        compiler._joint_graph = SimpleNamespace(
            graph_module=SimpleNamespace(
                pp_schedule=SimpleNamespace(grad_reduction="sum", num_microbatches=2)
            )
        )
        first = [{"x": torch.zeros(2, 4)}, {"x": torch.zeros(2, 4)}]
        with patch.object(
            compiler, "_run_graph", return_value=(torch.zeros(()), [], {})
        ):
            with patch.object(compiler, "_accumulate_grads"):
                compiler.forward_backward_micro_batches(first)

        changed = [{"x": torch.zeros(2, 3)}, {"x": torch.zeros(2, 3)}]
        with patch.object(compiler, "_run_graph") as run_mock:
            with self.assertRaisesRegex(ValueError, "share shapes"):
                compiler.forward_backward_micro_batches(changed)
        run_mock.assert_not_called()

    def test_whole_step_rejects_dtype_change_across_steps(self) -> None:
        """Whole-step guards disabled for shape still reject dtype/device drift."""
        compiler = GraphCompiler(
            _make_model(), _mse_train_fn,
            PassConfig(pp_enabled=True, pp_degree=2, pp_microbatch_size=2),
            device=torch.device("cpu"),
        )
        compiler._joint_graph = SimpleNamespace(
            graph_module=SimpleNamespace(
                pp_schedule=SimpleNamespace(grad_reduction="sum", num_microbatches=2)
            )
        )
        first = [{"x": torch.zeros(2, 4)}, {"x": torch.zeros(2, 4)}]
        with patch.object(
            compiler, "_run_graph", return_value=(torch.zeros(()), [], {})
        ):
            with patch.object(compiler, "_accumulate_grads"):
                compiler.forward_backward_micro_batches(first)

        changed = [
            {"x": torch.zeros(2, 4, dtype=torch.float64)},
            {"x": torch.zeros(2, 4, dtype=torch.float64)},
        ]
        with patch.object(compiler, "_run_graph") as run_mock:
            with self.assertRaisesRegex(ValueError, "dtype/device"):
                compiler.forward_backward_micro_batches(changed)
        run_mock.assert_not_called()

    def test_whole_step_rejects_control_value_change_across_steps(self) -> None:
        """A same-type Python control value change must fail, not replay.

        The traced graph bakes ``if shift_tokens:`` from the first step, so a
        later ``False`` -> ``True`` change of the same bool type would silently
        keep training the first branch. Whole-step validation must reject it.
        """
        compiler = GraphCompiler(
            _make_model(), _mse_train_fn,
            PassConfig(pp_enabled=True, pp_degree=2, pp_microbatch_size=2),
            device=torch.device("cpu"),
        )
        compiler._joint_graph = SimpleNamespace(
            graph_module=SimpleNamespace(
                pp_schedule=SimpleNamespace(grad_reduction="sum", num_microbatches=2)
            )
        )
        first = [
            {"x": torch.zeros(2, 4), "shift_tokens": False},
            {"x": torch.zeros(2, 4), "shift_tokens": False},
        ]
        with patch.object(
            compiler, "_run_graph", return_value=(torch.zeros(()), [], {})
        ):
            with patch.object(compiler, "_accumulate_grads"):
                compiler.forward_backward_micro_batches(first)

        changed = [
            {"x": torch.zeros(2, 4), "shift_tokens": True},
            {"x": torch.zeros(2, 4), "shift_tokens": True},
        ]
        with patch.object(compiler, "_run_graph") as run_mock:
            with self.assertRaisesRegex(ValueError, "changed from"):
                compiler.forward_backward_micro_batches(changed)
        run_mock.assert_not_called()

        # A change inside the same step's micro-batches is just as unsafe.
        mixed = [
            {"x": torch.zeros(2, 4), "shift_tokens": False},
            {"x": torch.zeros(2, 4), "shift_tokens": True},
        ]
        with patch.object(compiler, "_run_graph") as run_mock:
            with self.assertRaisesRegex(ValueError, "changed from"):
                compiler.forward_backward_micro_batches(mixed)
        run_mock.assert_not_called()

    def test_whole_step_rejects_non_tensor_value_drift(self) -> None:
        """A same-type int/tuple leaf change must fail, matching runtime scalars.

        Regression for the ``loss * 1`` vs ``loss * 2`` case: an ``int`` weight
        (or a Python-int ``cu_seq_lens`` tuple of equal length/total) changes
        its baked constant between micro-batches and must be rejected. Equal
        values supplied as new objects must still pass.
        """

        def _run(first: list[dict], second: list[dict], *, expect_error: bool) -> None:
            """Pin ``first`` then feed ``second`` through whole-step validation."""
            compiler = GraphCompiler(
                _make_model(), _mse_train_fn,
                PassConfig(pp_enabled=True, pp_degree=2, pp_microbatch_size=2),
                device=torch.device("cpu"),
            )
            compiler._joint_graph = SimpleNamespace(
                graph_module=SimpleNamespace(
                    pp_schedule=SimpleNamespace(grad_reduction="sum", num_microbatches=2)
                )
            )
            with patch.object(
                compiler, "_run_graph", return_value=(torch.zeros(()), [], {})
            ):
                with patch.object(compiler, "_accumulate_grads"):
                    compiler.forward_backward_micro_batches(first)
            with patch.object(
                compiler, "_run_graph", return_value=(torch.zeros(()), [], {})
            ) as run_mock:
                if expect_error:
                    with self.assertRaisesRegex(ValueError, "changed from"):
                        compiler.forward_backward_micro_batches(second)
                    run_mock.assert_not_called()
                else:
                    with patch.object(compiler, "_accumulate_grads"):
                        compiler.forward_backward_micro_batches(second)
                    run_mock.assert_called_once()

        with self.subTest(case="int weight"):
            _run(
                [{"x": torch.zeros(2, 4), "loss_scale": 1}, {"x": torch.zeros(2, 4), "loss_scale": 1}],
                [{"x": torch.zeros(2, 4), "loss_scale": 2}, {"x": torch.zeros(2, 4), "loss_scale": 2}],
                expect_error=True,
            )
        with self.subTest(case="tuple boundaries"):
            _run(
                [{"x": torch.zeros(2, 4), "cu_seq_lens_q": (0, 2, 4)}] * 2,
                [{"x": torch.zeros(2, 4), "cu_seq_lens_q": (0, 1, 4)}] * 2,
                expect_error=True,
            )
        with self.subTest(case="equal new-object values"):
            # Fresh equal values (not the cached small-int singletons) must pass.
            _run(
                [{"x": torch.zeros(2, 4), "loss_scale": 1000}] * 2,
                [{"x": torch.zeros(2, 4), "loss_scale": int("1000")}] * 2,
                expect_error=False,
            )

    def test_whole_step_selects_sum_reduction_pass_kwargs(self) -> None:
        """The whole-step compile asks PpPass for sum reduction and the count.

        The single-call entry keeps the legacy mean and must not pass a
        microbatch count. This pins the ``_whole_step_call`` wiring into
        ``_build_pass_kwargs`` (otherwise graph PP would silently use mean).
        """
        compiler = GraphCompiler(
            _make_model(), _mse_train_fn,
            PassConfig(pp_enabled=True, pp_degree=2, pp_microbatch_size=2),
            device=torch.device("cpu"),
        )
        single = compiler._build_pass_kwargs()
        self.assertEqual(single["pp_grad_reduction"], "mean")
        self.assertNotIn("pp_num_microbatches", single)

        compiler._whole_step_call = True
        compiler._pp_num_microbatches = 3
        whole = compiler._build_pass_kwargs()
        self.assertEqual(whole["pp_grad_reduction"], "sum")
        self.assertEqual(whole["pp_num_microbatches"], 3)

    def test_published_metrics_mapping(self) -> None:
        """Rows map to per-microbatch keyed metrics; no rows means no metrics."""
        compiler = GraphCompiler(_make_model(), _mse_train_fn, device=torch.device("cpu"))
        rows = torch.tensor([[1.0, 10.0, 100.0], [2.0, 20.0, 200.0]])
        compiler._joint_graph = SimpleNamespace(
            graph_module=SimpleNamespace(
                pp_schedule=SimpleNamespace(last_microbatch_rows=rows)
            )
        )
        mappings = compiler._published_microbatch_metrics({"a": None, "b": None})
        self.assertEqual(len(mappings), 2)
        self.assertEqual(mappings[0]["a"].item(), 10.0)
        self.assertEqual(mappings[0]["b"].item(), 100.0)
        self.assertEqual(mappings[1]["a"].item(), 20.0)
        self.assertEqual(mappings[1]["b"].item(), 200.0)
        compiler._joint_graph = SimpleNamespace(
            graph_module=SimpleNamespace(
                pp_schedule=SimpleNamespace(last_microbatch_rows=None)
            )
        )
        self.assertEqual(compiler._published_microbatch_metrics({"a": None}), [])

    def test_run_traced_graph_skips_input_guards_when_disabled(self) -> None:
        """The whole-step entry opts out of the traced input guards."""
        joint = SimpleNamespace(
            state_fqns=[],
            param_names=[],
            unused_params=set(),
            input_guards=MagicMock(),
            graph_module=lambda *args: torch.zeros(()),
        )
        run_traced_graph(joint, nn.Module(), {"x": torch.zeros(2)}, validate_inputs=False)
        joint.input_guards.validate.assert_not_called()
        run_traced_graph(joint, nn.Module(), {"x": torch.zeros(2)})
        joint.input_guards.validate.assert_called_once()


class TestJointGradientAccumulation(unittest.TestCase):
    """Exercise real FX replay through the Trainer microbatch boundary."""

    def test_gradient_view_write(self) -> None:
        """Both consumers must see the completed write through the second gradient."""
        def loss_fn(module, x):
            return ViewGradient.apply(module.weight, module.bias, x)

        for sync in (True, False):
            with self.subTest(sync=sync):
                model = nn.LayerNorm(2)
                reference = nn.LayerNorm(2)
                config = SimpleNamespace(fsdp_config=FSDP2Config(requires_grad_sync=sync))
                compiler = GraphCompiler(model, loss_fn, PassConfig(), device=torch.device("cpu"), trainer_config=config)
                optimizers = [torch.optim.SGD(module.parameters(), lr=0.125, foreach=False, fused=False)
                              for module in (model, reference)]
                for step in range(2):
                    for micro in range(2):
                        x = torch.tensor([1., 2.]) * (1 + micro + 2 * step)
                        expected = loss_fn(reference, x)
                        expected.backward()
                        compiler.set_microbatch(micro, 2)
                        actual, _ = compiler.forward_backward(x=x)
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                        for index, (param, ref) in enumerate(zip(model.parameters(), reference.parameters())):
                            if sync or micro:
                                grad = param.grad
                            else:
                                self.assertIsNone(param.grad)
                                grad = compiler._gradient_window.full[index]
                            torch.testing.assert_close(grad, ref.grad, atol=0, rtol=0)
                    for optimizer in optimizers:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    for param, ref in zip(model.parameters(), reference.parameters()):
                        torch.testing.assert_close(param, ref, atol=0, rtol=0)
                nodes = list(compiler.joint_graph.graph_module.graph.nodes)
                write = next(node for node in nodes if node.target == torch.ops.aten.copy_.default)
                consumers = [node for node in nodes if node.target == ("write_gradient" if sync else "accumulate_full")]
                self.assertEqual(len(consumers), 2)
                self.assertTrue(all(nodes.index(write) < nodes.index(node) for node in consumers))

    def test_restart_deferred_replica_window(self) -> None:
        """Discard an abandoned shard without losing contributions within the next windows."""
        model = nn.Linear(1, 1, bias=False)
        passes = PassConfig(fsdp_enabled=True, dp_mode="hsdp", fsdp_degree=2, dp_replicate_degree=2)
        compiler = GraphCompiler(model, lambda module, x: module(x).sum(), passes, device=torch.device("cpu"))
        compiler.set_requires_replica_sync(False)
        compiler.compile(x=torch.ones(1, 1))
        compiler.joint_graph.graph_module.meta["deferred_replica_gradients"] = {0: ("replica", "sum")}
        compiler._init_replica_gradients()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.25, foreach=False, fused=False)
        with patch.object(compiler._replica_gradients._graph, "forward", side_effect=lambda *args: args) as reduce:
            for count in (1, 3):
                compiler.set_microbatch(0, 2)
                compiler.set_requires_replica_sync(False)
                compiler.forward_backward(x=torch.full((1, 1), 9.0))
                self.assertIsNone(model.weight.grad)
                optimizer.zero_grad(set_to_none=True)
                for _ in range(2):
                    before = model.weight.detach().clone()
                    for index in range(count):
                        compiler.set_microbatch(index, count)
                        compiler.set_requires_replica_sync(index == count - 1)
                        compiler.forward_backward(x=torch.full((1, 1), float(index + 1)))
                        if index < count - 1:
                            reduce.assert_not_called()
                            self.assertIsNone(model.weight.grad)
                    reduce.assert_called_once()
                    expected = torch.full_like(before, sum(range(1, count + 1)))
                    torch.testing.assert_close(reduce.call_args.args[0], expected, atol=0, rtol=0)
                    torch.testing.assert_close(model.weight.grad, expected, atol=0, rtol=0)
                    optimizer.step()
                    torch.testing.assert_close(model.weight, before - 0.25 * expected)
                    optimizer.zero_grad(set_to_none=True)
                    reduce.reset_mock()

    def test_custom_main_gradient_precision(self) -> None:
        """Match eager per-parameter reduction rounding in FX and Python writeback."""
        def loss_fn(module, x):
            return (module(torch.ones_like(x)) * x).sum()

        for passes in (PassConfig(), None):
            model = nn.Sequential(nn.Linear(1, 1)).bfloat16()
            precision = FSDP2MixedPrecisionConfig(
                param_dtype="float32", reduce_dtype="float32", custom_params={"0.weight": {"reduce_dtype": "bfloat16"}},
            )
            config = SimpleNamespace(fsdp_config=FSDP2Config(wrapper_class=["Linear"], mix_precision=precision),
                                     optimizer=SimpleNamespace(fp32_main_params=True))
            compiler = GraphCompiler(model, loss_fn, passes, device=torch.device("cpu"), trainer_config=config)
            eager = nn.Linear(1, 1)
            eager.load_state_dict(model[0].state_dict())
            expected = [torch.zeros_like(model[0].weight), torch.zeros_like(eager.bias)]
            for index, value in enumerate((1., 0.00390625)):
                x = torch.tensor([[value]])
                gradients = torch.autograd.grad(loss_fn(eager, x), tuple(eager.parameters()))
                compiler.set_microbatch(index, 2)
                compiler.forward_backward(x=x)
                self.assertEqual(compiler._gradient_window is not None, passes is not None)
                for parameter, grad, reference in zip(model.parameters(), gradients, expected):
                    reference.add_(grad.to(reference.dtype))
                    torch.testing.assert_close(parameter.main_grad, reference, rtol=0, atol=0)
            self.assertEqual(expected[0].item(), 1.)
            self.assertEqual(expected[1].item(), 1.00390625)
            with torch.no_grad():
                for parameter, master, grad in zip(model.parameters(), eager.parameters(), expected):
                    master.add_(grad.float(), alpha=-0.25)
                    parameter.copy_(parameter.float() - 0.25 * parameter.main_grad.float())
                    torch.testing.assert_close(parameter, master.bfloat16(), rtol=0, atol=0)

    def test_window_replay(self) -> None:
        """Check shared non-contiguous weights, named losses and both zeroing modes."""
        for sync in (True, False):
            model = nn.Module()
            model.weight = nn.Parameter(torch.arange(12.).reshape(4, 3).T)
            model.alias = model.weight
            model.extra = nn.Parameter(torch.ones(()))
            model.frozen = nn.Parameter(torch.ones(()), requires_grad=False)

            def loss_fn(module, x):
                value = ((module.weight + module.alias) * x).sum()
                return value, {"metric": value.detach() * 2}

            config = FSDP2Config(dp_shard_size=2, requires_grad_sync=sync)
            compiler = GraphCompiler(model, loss_fn, PassConfig(), device=torch.device("cpu"),
                                     trainer_config=SimpleNamespace(fsdp_config=config))
            trainer = SimpleNamespace(graph_compiler=compiler, config=SimpleNamespace(fsdp_config=config),
                                      mesh=SimpleNamespace(dp_replicate_size=1), hsdp_model_parts=[])
            optimizer = torch.optim.SGD(model.parameters(), lr=0.25, foreach=False, fused=False)
            with patch.object(compiler, "_accumulate_grads", side_effect=AssertionError("Python writeback")):
                for count in (3, 1, 3):
                    expected = torch.zeros_like(model.weight)
                    for index in range(count):
                        BaseTrainer._configure_fsdp_gradient_sync(trainer, index, count)
                        x = torch.full((4, 3), float(index + count)).T
                        reference, metrics = loss_fn(model, x)
                        loss, actual = compiler.forward_backward(x=x)
                        torch.testing.assert_close(loss, reference)
                        torch.testing.assert_close(actual, metrics)
                        expected.add_(2 * x)
                        if sync or index == count - 1:
                            torch.testing.assert_close(model.weight.grad, expected)
                            self.assertEqual(model.weight.grad.stride(), model.weight.stride())
                        else:
                            self.assertIsNone(model.weight.grad)
                        self.assertIsNone(model.extra.grad)
                        self.assertIsNone(model.frozen.grad)
                    updated = model.weight.detach() - 0.25 * expected
                    optimizer.step()
                    torch.testing.assert_close(model.weight, updated)
                    optimizer.zero_grad(set_to_none=count == 1)
                    if count != 1:
                        torch.testing.assert_close(model.weight.grad, torch.zeros_like(expected))
                        optimizer.zero_grad(set_to_none=True)
            output = next(node for node in compiler.joint_graph.graph_module.graph.nodes if node.op == "output")
            self.assertEqual(len(output.args[0]), 2)

    def test_reduction_rounding_and_main_grad(self) -> None:
        """Distinguish BF16 per-contribution rounding from a single final cast."""
        for sync, main in ((True, False), (False, False), (True, True), (False, True)):
            model = nn.Sequential(nn.Linear(1, 1, bias=False)).bfloat16()
            weight = model[0].weight
            fsdp = FSDP2Config(
                wrapper_class=["Linear"], requires_grad_sync=sync,
                mix_precision=FSDP2MixedPrecisionConfig(param_dtype="float32", reduce_dtype="float32"),
            )
            config = SimpleNamespace(fsdp_config=fsdp, optimizer=SimpleNamespace(fp32_main_params=main))
            compiler = GraphCompiler(model, lambda module, x: module(x).sum(), PassConfig(),
                                     trainer_config=config, dynamic=True)
            contributions = (torch.tensor([[1.001]]), torch.tensor([[0.003]]))
            for _ in range(2):
                for index, x in enumerate(contributions):
                    compiler.set_microbatch(index, 2)
                    compiler.forward_backward(x=x)
                    if not sync and index == 0:
                        self.assertIsNone(getattr(weight, "main_grad" if main else "grad", None))
                expected = sum(contributions)
                if main:
                    self.assertIsNone(weight.grad)
                    torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)
                    weight.main_grad = None
                else:
                    rounded = sum(x.bfloat16() for x in contributions)
                    self.assertFalse(torch.equal(rounded, expected.bfloat16()))
                    torch.testing.assert_close(weight.grad, rounded if sync else expected.bfloat16(), rtol=0, atol=0)
                    model.zero_grad(set_to_none=True)

    def test_invalid_and_abandoned_windows(self) -> None:
        """Reject unsupported schedules before partitioning and discard partial sums on restart."""
        config = SimpleNamespace(fsdp_config=FSDP2Config(requires_grad_sync=False))
        model = _make_model()

        def loss_fn(module, x):
            return module(x).sum()

        for passes in (PassConfig(fsdp_enabled=False), PassConfig(pp_enabled=True, pp_degree=2),
                       PassConfig(aclgraph_mode="static")):
            compiler = GraphCompiler(model, loss_fn, passes, trainer_config=config)
            with self.assertRaisesRegex(ValueError, "non-PP FSDP FX"):
                compiler.compile(x=torch.ones(1, 4))
        compiler = GraphCompiler(model, loss_fn, PassConfig(), trainer_config=config)
        with self.assertRaisesRegex(ValueError, "micro_step"):
            compiler.set_microbatch(2, 2)
        compiler.set_microbatch(0, 2)
        compiler.forward_backward(x=torch.full((1, 4), 9.))
        compiler.set_microbatch(0, 1)
        compiler.forward_backward(x=torch.ones(1, 4))
        torch.testing.assert_close(model.weight.grad, torch.ones_like(model.weight))


if __name__ == "__main__":
    unittest.main()
