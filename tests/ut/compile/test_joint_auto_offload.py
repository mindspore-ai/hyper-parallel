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
"""Native joint graph activation offload regressions."""

import gc
import importlib
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace
from typing import get_args, get_type_hints
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import yaml
from torch import nn

from hyper_parallel.auto_parallel.auto_offload.api.config import AutoOffloadConfig
from hyper_parallel.auto_parallel.auto_offload.compilation import joint
from hyper_parallel.auto_parallel.auto_offload.compilation.transfers import (
    GRAPH_OFFLOAD, GRAPH_PREFETCH, GRAPH_RELEASE_HOST, GRAPH_RETIRE, GRAPH_WAIT,
)
from hyper_parallel.auto_parallel.auto_offload.planning import peak
from hyper_parallel.compile import GraphCompiler, PassConfig
from hyper_parallel.compile.pass_config import build_pass_config_from_trainer_config
from hyper_parallel.compile.passes.pipeline import PassPipeline
from hyper_parallel.compile.tracer.graph_tracer import JointGraph
from hyper_parallel.models.build_options import CompileConfig
from hyper_parallel.tools.dryrun.runtime import DryRunRuntime, init_fake_process_group
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.config.resolver import ConfigResolutionError, resolve_component, resolve_config
from hyper_parallel.trainer.config.trainer import TrainerConfig
from hyper_parallel.trainer.text_trainer import TextTrainer
from hyper_parallel.trainer.vlm_trainer import VLMTrainer


def _config(enabled=True, **options):
    return PassConfig(
        fsdp_enabled=False, enable_overlap=False, fsdp_allgather_prefetch=False, fsdp_overlap_grad_reduce=False,
        auto_offload=AutoOffloadConfig(enable=enabled, max_resident_activation_mb=1, max_offload_activation_mb=8),
        **options,
    )


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.full((256,), 0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Use both a saved activation and a view of it."""
        value = x * self.scale
        return value.sin() + value.t().cos().t()


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList([_Block(), _Block(), _Block()])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Leave a saved boundary between checkpointed blocks."""
        for block in self.layers:
            x = block(x)
        return x


def _loss(model, x):
    out = model(x)
    return out.square().mean(), {"mean": out.mean()}


class TestJointAutoOffload(unittest.TestCase):
    """Check training numerics and graph ownership without a process group."""

    def test_config(self) -> None:
        """Only native FX graphs bypass the eager session."""
        config = TrainerConfig(model=Mock(), optimizer=SimpleNamespace(fp32_main_params=False))
        config.compile = CompileConfig(enabled=True, use_joint_graph=True, fsdp_allgather_prefetch=False,
                                       fsdp_overlap_grad_reduce=False)
        config.auto_offload = AutoOffloadConfig(enable=True)
        config.__post_init__()
        projected = build_pass_config_from_trainer_config(config)
        self.assertEqual(projected.auto_offload.max_resident_activation_mb, 1024)
        self.assertEqual(projected.auto_offload.max_offload_activation_mb, 65536)
        self.assertIsNone(projected.auto_offload.planner)
        trainer = BaseTrainer.__new__(BaseTrainer)
        trainer.config = config
        with patch("hyper_parallel.trainer.base.OffloadSession") as session:
            trainer._build_training_context()
        session.assert_not_called()
        self.assertIsInstance(trainer.auto_offload_context, nullcontext)
        for name, value in (("fsdp_allgather_prefetch", True), ("fsdp_overlap_grad_reduce", True),
                            ("dvm", True), ("aclgraph_mode", "static"), ("backend", "inductor")):
            with patch.object(config.compile, name, value), self.assertRaisesRegex(ValueError, name):
                config.__post_init__()
        self.assertNotIn("joint_auto_offload", [p.name for p in PassPipeline.from_config(_config(False)).passes])

    def test_dit_joint_offload(self) -> None:
        """Reject joint offload before DiT setup while preserving either option alone."""
        raw = yaml.safe_load("""
model:
  _target_: hyper_parallel.models._transformers.HyperAutoModelForDiT.from_pretrained
  model_type: wan
  task: t2v
optimizer: {_target_: torch.optim.SGD}
compile:
  enabled: true
  use_joint_graph: true
  fsdp_allgather_prefetch: false
  fsdp_overlap_grad_reduce: false
auto_offload: {enable: true, max_resident_activation_mb: 64, max_offload_activation_mb: 512}
""")
        # DiT's video preprocessing imports optional torchvision before trainer setup.
        with patch.dict(sys.modules, {"hyper_parallel.data.dit": SimpleNamespace(DiTBatch=dict)}):
            trainer_class = importlib.import_module("hyper_parallel.trainer.dit_trainer").DiTTrainer
        config = resolve_config(raw)
        self.assertTrue(config.compile.selects_graph_compiler())
        with patch.object(BaseTrainer, "_setup", side_effect=RuntimeError("entered setup")) as setup:
            with self.assertRaisesRegex(ValueError, r"DiTTrainer.*auto_offload.enable.*compile.use_joint_graph"):
                trainer_class(config)
            setup.assert_not_called()
            for compiled, offload in ((True, False), (False, True), (False, False)):
                raw["compile"]["enabled"] = compiled
                raw["auto_offload"]["enable"] = offload
                with self.assertRaisesRegex(RuntimeError, "entered setup"):
                    trainer_class(resolve_config(raw))

    def test_trainer_recipe(self) -> None:
        """Exercise native YAML projection, pass ordering and swap normalization."""
        raw = yaml.safe_load("""
model: {_target_: torch.nn.Identity}
optimizer: {_target_: torch.optim.SGD}
compile:
  enabled: true
  use_joint_graph: true
  dynamic: true
  fsdp_allgather_prefetch: false
  fsdp_overlap_grad_reduce: false
activation_checkpoint: {mode: full}
auto_offload:
  enable: true
  max_resident_activation_mb: 64
  max_offload_activation_mb: 512
""")
        config = resolve_config(raw)
        projected = build_pass_config_from_trainer_config(config, fsdp_enabled=True)
        self.assertEqual(projected.auto_offload.max_resident_activation_mb, 64)
        self.assertEqual(projected.auto_offload.max_offload_activation_mb, 512)
        passes = [p.name for p in PassPipeline.from_config(projected).passes]
        self.assertLess(passes.index("activation_checkpoint"), passes.index("joint_auto_offload"))
        self.assertLess(passes.index("joint_auto_offload"), passes.index("fsdp_parallel"))
        full = {"recompute_layer": [0], "exclude_region": {"swap": {"attention": [0]}}}
        selective = {"swap": {"attention": [1]}}
        for mode in ("full", "selective", "hybrid"):
            policy = {"mode": mode}
            if mode != "selective":
                policy["full"] = full
            if mode != "full":
                policy["selective"] = selective
            raw["activation_checkpoint"] = policy
            field = "selective.swap" if mode == "selective" else "full.exclude_region.swap"
            with self.assertRaisesRegex(ValueError, field):
                resolve_config(raw)
        del raw["activation_checkpoint"]
        raw["compile"]["enabled"] = False
        trainer = BaseTrainer.__new__(BaseTrainer)
        trainer.config = resolve_config(raw)
        with patch("hyper_parallel.trainer.base.OffloadSession") as session:
            trainer._build_training_context()
        session.assert_called_once_with(trainer.config.auto_offload)

    def test_replay(self) -> None:
        """Compare two cached graphs and eager across different batches and updates."""
        for mode in ("off", "full"):
            models = [_Model() for _ in range(3)]
            compilers = [GraphCompiler(model, _loss, _config(enabled, ac_mode=mode), device=torch.device("cpu"))
                         for model, enabled in zip(models[1:], (False, True))]
            optimizers = [torch.optim.SGD(model.parameters(), lr=0.1, foreach=False, fused=False)
                          for model in models]
            for step in range(4):
                x = torch.full((1152, 256), 0.2 + step)
                expected, detail = _loss(models[0], x)
                expected.backward()
                for compiler in compilers:
                    loss, metrics = compiler.forward_backward(x=x)
                    torch.testing.assert_close(loss, expected.detach(), rtol=0, atol=0)
                    torch.testing.assert_close(metrics["mean"], detail["mean"].detach(), rtol=0, atol=0)
                stats = compilers[1].auto_offload_stats
                self.assertGreater(stats["selected"], 0)
                self.assertEqual(stats["selected"], stats["d2h"])
                self.assertEqual(stats["selected"], stats["h2d"])
                self.assertEqual(stats["planned_bytes"], stats["d2h_bytes"])
                self.assertEqual(stats["planned_bytes"], stats["h2d_bytes"])
                self.assertEqual(stats["in_flight"], 0)
                self.assertLessEqual(stats["host_peak"], 8 << 20)
                if step == 0:
                    graph = compilers[1].joint_graph
                    first = deepcopy(stats)
                self.assertIs(graph, compilers[1].joint_graph)
                self.assertEqual(stats, first)
                stats.clear()
                self.assertEqual(compilers[1].auto_offload_stats, first)
                for params in zip(*(model.parameters() for model in models)):
                    for candidate in params[1:]:
                        torch.testing.assert_close(candidate.grad, params[0].grad, atol=0, rtol=0)
                for optimizer in optimizers:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                for model in models[1:]:
                    torch.testing.assert_close(model.state_dict(), models[0].state_dict(), atol=0, rtol=0)
            self.assertFalse(torch.all(models[0].layers[-1].scale == 0.5))
            compilers[1].close()

    def test_yaml(self) -> None:
        """Resolve both budgets with the same strict types as eager."""
        defaults = resolve_component({}, annotation=AutoOffloadConfig, path="$.auto_offload")
        self.assertFalse(defaults.enable)
        for field in ("max_resident_activation_mb", "max_offload_activation_mb"):
            for invalid in (0, -1, False, 1.5, "1"):
                with self.subTest(field=field, invalid=invalid), self.assertRaises((ConfigResolutionError, ValueError)):
                    resolve_component({field: invalid}, annotation=AutoOffloadConfig, path="$.auto_offload")
        with self.assertRaises((ConfigResolutionError, TypeError)):
            resolve_component({"enable": "true"}, annotation=AutoOffloadConfig, path="$.auto_offload")
        with self.assertRaisesRegex(ValueError, "planner"):
            AutoOffloadConfig(enable=True, planner=Mock()).validate_joint(CompileConfig(), None)
        for pp, cp in ((2, 1), (1, 2)):
            with self.assertRaisesRegex(ValueError, "pp_size=1 and cp_size=1"):
                AutoOffloadConfig(enable=True).validate_joint(CompileConfig(), None, pp, cp)

    def test_dynamic(self) -> None:
        """Guarded dimensions reserve upper bounds but transfer only current payloads."""
        model = _Model()
        eager = deepcopy(model)
        compiler = GraphCompiler(model, _loss, _config(), dynamic=True, device=torch.device("cpu"))
        first = torch.full((1200, 256), 0.125)
        torch._dynamo.mark_dynamic(first, 0, min=2, max=1500)
        snapshots = []
        for x in (first, torch.full((1400, 256), 0.375), first):
            expected, _ = _loss(eager, x)
            expected.backward()
            actual, _ = compiler.forward_backward(x=x)
            torch.testing.assert_close(actual, expected.detach(), rtol=0, atol=0)
            for left, right in zip(eager.parameters(), model.parameters()):
                torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)
            stats = compiler.auto_offload_stats
            snapshots.append(stats)
            self.assertEqual(stats["host_peak"], 8 << 20)
            self.assertEqual(stats["selected"], 4)
            self.assertEqual(stats["planned_bytes"], 4 * x.nbytes)
            self.assertEqual(stats["d2h_bytes"], stats["planned_bytes"])
            self.assertEqual(stats["h2d_bytes"], stats["planned_bytes"])
        self.assertNotEqual(snapshots[0], snapshots[1])
        self.assertEqual(snapshots[0], snapshots[2])
        with self.assertRaisesRegex(ValueError, "bounds"):
            compiler.forward_backward(x=torch.ones(1501, 256))
        self.assertEqual(compiler.auto_offload_stats["in_flight"], 0)
        compiler.close()

    def test_unbounded_and_static(self) -> None:
        """An unbounded branch does not disqualify independent fixed-size activations."""
        def loss(model, x, fixed):
            return _loss(model, x)[0] + _loss(model, fixed)[0]

        compiler = GraphCompiler(_Model(), loss, _config(), dynamic=True, device=torch.device("cpu"))
        x = torch.ones(1200, 256)
        torch._dynamo.mark_dynamic(x, 0)
        fixed = torch.full((1152, 256), 0.75)
        for batch in (x, torch.ones(1300, 256)):
            compiler.forward_backward(x=batch, fixed=fixed)
            stats = compiler.auto_offload_stats
            self.assertGreater(stats["selected"], 0)
            self.assertEqual(stats["d2h_bytes"], stats["selected"] * fixed.nbytes)
            for node in compiler.joint_graph.graph_module.graph.nodes:
                if node.target == GRAPH_OFFLOAD:
                    self.assertIsInstance(node.args[0].meta["val"].shape[0], int)

    def test_protected(self) -> None:
        """Writes through views, external state and named outputs stay resident."""
        def loss(model, x):
            value = x * model.scale
            value.view(-1).add_(1)
            metric = value.sin()
            return metric.square().mean() + value.cos().mean(), {"saved": metric.detach()}

        compiler = GraphCompiler(_Block(), loss, _config(), device=torch.device("cpu"))
        with patch.object(joint, "_Slot") as allocate:
            compiler.forward_backward(x=torch.ones(1152, 256))
        allocate.assert_not_called()
        self.assertEqual(set(compiler.auto_offload_stats.values()), {0})
        self.assertNotIn("graph_offload", compiler.joint_graph.graph_module.code)

    def test_compute_weight(self) -> None:
        """A parameter cast can be folded into the gather by the subsequent FSDP pass."""
        model = _Block()
        model.weight = nn.Parameter(torch.ones(1152, 256, dtype=torch.bfloat16))

        def loss(module, x):
            return (module.weight.float() * module.scale + x).sum()

        compiler = GraphCompiler(model, loss, _config(), device=torch.device("cpu"))
        compiler.forward_backward(x=torch.ones(1152, 256))
        self.assertEqual(compiler.auto_offload_stats["selected"], 0)
        torch.testing.assert_close(model.scale.grad, torch.full_like(model.scale, 1152))
        compiler.close()

    def test_alias_replay(self) -> None:
        """Only original forward owners move, and all restored views follow the wait."""
        x = torch.full((1152, 256), 0.5)
        for mode in ("off", "full"):
            compiler = GraphCompiler(_Model(), _loss, _config(ac_mode=mode), device=torch.device("cpu"))
            compiler.forward_backward(x=x)
            nodes = list(compiler.joint_graph.graph_module.graph.nodes)
            owners = set()
            readers = []
            for host in (node for node in nodes if node.target == GRAPH_OFFLOAD):
                owner = host.args[0]
                key = owner.meta["val"].untyped_storage()
                self.assertNotIn(key, owners)
                owners.add(key)
                self.assertFalse(owner.meta.get("autograd_backward"))
                self.assertTrue(all(nodes.index(u) <= nodes.index(host) for u in owner.users))
                restored = next(user for user in host.users if user.target == GRAPH_PREFETCH)
                wait = next(user for user in restored.users if user.target == GRAPH_WAIT)
                for user in restored.users:
                    if user.target not in (GRAPH_WAIT, GRAPH_RELEASE_HOST):
                        self.assertTrue(user.meta.get("autograd_backward"))
                        self.assertLess(nodes.index(wait), nodes.index(user))
                        readers.append(user)
            if mode == "full":
                self.assertTrue(any(user.meta.get("ac_recomputed") for user in readers))
                self.assertTrue(all(node.args[0].target == torch.ops.aten.add.Tensor
                                    for node in nodes if node.target == GRAPH_OFFLOAD))
            else:
                views = [user for user in readers if user.target == torch.ops.aten.t.default]
                self.assertTrue(views)
                for view in views:
                    self.assertEqual(view.meta["val"].stride(), (1, 256))
                    self.assertGreater(len(view.args[0].users), 3)
            compiler.close()

    def test_reservations(self) -> None:
        """A failed host allocation removes all five operations for its interval."""
        gc.collect()
        config = _config()
        config.auto_offload.max_offload_activation_mb = 3
        compiler = GraphCompiler(_Model(), _loss, config, device=torch.device("cpu"))
        x = torch.ones(1152, 256)
        original = joint._Slot
        with patch.object(joint, "_Slot", side_effect=[MemoryError("injected"), original(2 << 20, x.device)]):
            compiler.forward_backward(x=x)
        stats = compiler.auto_offload_stats
        self.assertEqual(stats["host_peak"], 2 << 20)
        self.assertEqual(stats["selected"], 1)
        nodes = list(compiler.joint_graph.graph_module.graph.nodes)
        for op in (GRAPH_OFFLOAD, GRAPH_PREFETCH, GRAPH_RELEASE_HOST, GRAPH_RETIRE, GRAPH_WAIT):
            self.assertEqual(sum(node.target == op for node in nodes), 1)
        self.assertEqual(stats["planned_bytes"], x.nbytes)
        compiler.close()

    def test_empty_plan_shared_pool(self) -> None:
        """A cached graph with no slots still observes live reservations on its device."""
        gc.collect()
        device = torch.device("cpu")
        owner = GraphCompiler(_Model(), _loss, _config(), device=device)
        other = GraphCompiler(_Model(), _loss, _config(), device=device)
        self.addCleanup(other.close)
        self.addCleanup(owner.close)
        owner.forward_backward(x=torch.full((1152, 256), 0.25))
        self.assertEqual(owner.auto_offload_stats["selected"], 4)
        self.assertEqual(joint._allocated(device), 8 << 20)

        x = torch.full((2304, 256), 0.25)
        with self.assertLogs("hyper_parallel.compile.passes.joint_auto_offload", level="WARNING") as logs:
            loss, _ = other.forward_backward(x=x)
        self.assertIn("host capacity", " ".join(logs.output))
        graph = other.joint_graph
        snapshot = other.auto_offload_stats
        for key in ("selected", "planned_bytes", "d2h", "h2d", "d2h_bytes", "h2d_bytes", "in_flight"):
            self.assertEqual(snapshot[key], 0)
        self.assertEqual(snapshot["host_peak"], 8 << 20)

        # A graph within the resident target never attempts a reservation.
        tiny = GraphCompiler(_Model(), _loss, _config(), device=device)
        self.addCleanup(tiny.close)
        tiny.forward_backward(x=torch.full((8, 256), 0.25))
        self.assertEqual(tiny.auto_offload_stats["selected"], 0)
        self.assertEqual(tiny.auto_offload_stats["host_peak"], 8 << 20)

        owner.close()
        replay, _ = other.forward_backward(x=x)
        self.assertIs(other.joint_graph, graph)
        torch.testing.assert_close(replay, loss, rtol=0, atol=0)
        self.assertEqual(joint._allocated(device), 0)
        self.assertEqual(set(other.auto_offload_stats.values()), {0})
        self.assertEqual(snapshot["host_peak"], 8 << 20)

    def test_cache_isolation(self) -> None:
        """Two compiled modules share capacity without sharing replay records."""
        compilers = [GraphCompiler(_Model(), _loss, _config(ac_mode=mode), device=torch.device("cpu"))
                     for mode in ("off", "full")]
        snapshots = {}
        for index in (0, 1, 0, 1):
            compiler = compilers[index]
            x = torch.full((1152, 256), 0.125 + index)
            expected = _loss(compiler.model, x)[0]
            actual, _ = compiler.forward_backward(x=x)
            torch.testing.assert_close(actual, expected.detach(), rtol=0, atol=0)
            stats = compiler.auto_offload_stats
            self.assertGreater(stats["selected"], 0)
            self.assertEqual(stats["in_flight"], 0)
            snapshots[index] = stats
            for key, snapshot in snapshots.items():
                self.assertEqual(compilers[key].auto_offload_stats, snapshot)
        self.assertNotEqual(snapshots[0]["selected"], snapshots[1]["selected"])
        compilers[0].close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            compilers[0].forward_backward(x=x)
        compilers[1].forward_backward(x=x)
        self.assertEqual(compilers[1].auto_offload_stats["selected"], snapshots[1]["selected"])
        compilers[1].close()

    def test_interrupted(self) -> None:
        """Abort an interrupted transfer and start a fresh replay on the same graph."""
        model = _Model()
        compiler = GraphCompiler(model, _loss, _config(), device=torch.device("cpu"))
        x = torch.ones(1152, 256)
        compiler.compile(x=x)
        for method in ("copied", "release"):
            with patch.object(joint._Replay, method, side_effect=RuntimeError("injected")):
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    compiler.forward_backward(x=x)
            self.assertEqual(compiler.auto_offload_stats["in_flight"], 0)
            self.assertIsNone(joint._CURRENT.get())
            actual, _ = compiler.forward_backward(x=x)
            torch.testing.assert_close(actual, _loss(model, x)[0].detach())
            self.assertGreater(compiler.auto_offload_stats["d2h"], 0)
        compiler.close()

    def test_trainer_abort(self) -> None:
        """An interrupted training loop releases its budget even if the trainer survives."""
        gc.collect()
        x = torch.ones(1024, 256)
        for trainer_type in (BaseTrainer, TextTrainer, VLMTrainer):
            trainer = trainer_type.__new__(trainer_type)
            base = trainer
            if trainer_type is not BaseTrainer:
                trainer.base = base = BaseTrainer.__new__(BaseTrainer)
            base.config = SimpleNamespace(dataloader=SimpleNamespace(use_background_prefetcher=False))
            base.destroy_distributed = Mock()
            config = _config()
            config.auto_offload.max_offload_activation_mb = 1
            compiler = GraphCompiler(_Model(), _loss, config, device=x.device)
            self.addCleanup(compiler.close)
            base.graph_compiler = compiler

            def batches():
                compiler.forward_backward(x=x)
                self.assertEqual(compiler.auto_offload_stats["host_peak"], 1 << 20)
                compiler.model.zero_grad(set_to_none=True)
                with patch.object(joint._Replay, "release", side_effect=RuntimeError("interrupted after copy")):
                    compiler.forward_backward(x=x * 0.25)

            with patch.object(trainer, "on_train_begin", side_effect=batches):
                with self.assertRaisesRegex(RuntimeError, "interrupted after copy"):
                    trainer.train()
            base.destroy_distributed.assert_not_called()
            self.assertTrue(compiler.joint_graph.auto_offload_plan.closed)
            self.assertTrue(all(param.grad is None for param in compiler.model.parameters()))
            self.assertEqual(compiler.auto_offload_stats["d2h"], 1)
            self.assertEqual(compiler.auto_offload_stats["in_flight"], 0)
            self.assertEqual(joint._allocated(x.device), 0)
            replacement = GraphCompiler(_Model(), _loss, _config(), device=x.device)
            self.addCleanup(replacement.close)
            batch = torch.full((1200, 256), 0.75)
            actual = replacement.forward_backward(x=batch)
            torch.testing.assert_close(actual, _loss(replacement.model, batch), atol=0, rtol=0)
            self.assertEqual(replacement.auto_offload_stats["d2h"], 4)
            print(f"JO-03 {trainer_type.__name__} aborted={compiler.auto_offload_stats} "
                  f"replacement={replacement.auto_offload_stats}")
            replacement.close()

    def test_event_handoff(self) -> None:
        """A released host slot must fence its previous H2D before the next D2H."""
        gc.collect()
        plan = joint.JointPlan(1 << 20)
        value = torch.ones(256)
        self.assertTrue(plan.reserve(value, value.nbytes))
        first = joint._Replay(plan)
        host = first.acquire(value, 0, Mock())
        event, stream = Mock(), Mock()
        first.release(host, value, event)
        second = joint._Replay(plan)
        with self.assertRaisesRegex(RuntimeError, "bound"):
            second.acquire(torch.ones(257), 0, stream)
        next_host = second.acquire(value, 0, stream)
        self.assertEqual(host.data_ptr(), next_host.data_ptr())
        stream.wait_event.assert_called_once_with(event)
        second.drain()
        stream.synchronize.assert_called_once_with()
        self.assertEqual(second.snapshot()["in_flight"], 0)
        plan.close()
        event.synchronize.assert_called_once_with()

    def test_orphaned_dma(self) -> None:
        """Dropping the last graph cannot leave unfinished pinned storage uncharged."""
        gc.collect()
        plan = joint.JointPlan(2048)
        value = torch.ones(257)
        self.assertTrue(plan.reserve(value, value.nbytes))
        state = joint._Replay(plan)
        event = Mock()
        event.query.return_value = False
        state.release(state.acquire(value, 0, Mock()), value, event)
        del state, plan
        gc.collect()
        other = joint.JointPlan(2048)
        self.assertFalse(other.reserve(value[:128], 512))
        event.query.return_value = True
        self.assertTrue(other.reserve(value[:128], 512))
        other.close()

    def test_failed_orphan_recovery(self) -> None:
        """Only a successful stream drain frees an abandoned bucket under pressure."""
        gc.collect()
        value = torch.ones(257)
        plan = joint.JointPlan(2048)
        self.assertTrue(plan.reserve(value, value.nbytes))
        state = joint._Replay(plan)
        stream = Mock()
        state.acquire(value, 0, stream)
        stream.synchronize.side_effect = RuntimeError("busy")
        with self.assertRaisesRegex(RuntimeError, "busy"):
            state.drain()
        del state, plan
        gc.collect()
        replacement = joint.JointPlan(2048)
        self.addCleanup(replacement.close)
        self.assertFalse(replacement.reserve(value[:128], 512))
        self.assertEqual(joint._allocated(value.device), 2048)
        stream.synchronize.side_effect = None
        self.assertTrue(replacement.reserve(value[:128], 512))
        self.assertEqual(joint._allocated(value.device), 1024)
        self.assertFalse(joint._BUSY)

    def test_failed_drain(self) -> None:
        """If even stream synchronization fails the next owner cannot overwrite the slot."""
        plan = joint.JointPlan(8 << 20)
        value = torch.ones(257)
        self.assertTrue(plan.reserve(value, value.nbytes))
        stream = Mock()
        stream.synchronize.side_effect = RuntimeError("cannot drain")
        state = joint._Replay(plan)
        state.acquire(value, 0, stream)
        with self.assertRaisesRegex(RuntimeError, "cannot drain"):
            state.drain()
        with self.assertRaisesRegex(RuntimeError, "cannot drain"):
            joint._Replay(plan).acquire(value, 0, Mock())
        stream.synchronize.side_effect = None
        plan.close()
        self.assertEqual(stream.synchronize.call_count, 3)

    def test_budget_and_abort(self) -> None:
        """Rounded slots count across live graphs and interrupted copies notify peers."""
        gc.collect()
        small = joint.JointPlan(2048)
        large = joint.JointPlan(8192)
        value = torch.ones(257)
        self.assertTrue(small.reserve(value, value.nbytes))
        self.assertTrue(large.reserve(value, value.nbytes))
        self.assertFalse(large.reserve(value, value.nbytes))
        small.consensus = Mock(failed=False)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with small.replay():
                GRAPH_OFFLOAD(value, 0)
                raise RuntimeError("interrupted")
        small.consensus.check.assert_called_once_with(failed=True)
        self.assertEqual(small.stats["host_peak"], 2048)
        self.assertEqual(small.stats["d2h"], 1)
        self.assertEqual(small.stats["h2d"], 0)
        self.assertEqual(small.stats["in_flight"], 0)
        small.close()
        self.assertTrue(large.reserve(value, value.nbytes))
        large.close()

    def test_no_capacity(self) -> None:
        """An interval larger than the host budget never reaches the execution graph."""
        config = _config()
        config.auto_offload.max_offload_activation_mb = 1
        compiler = GraphCompiler(_Model(), _loss, config, device=torch.device("cpu"))
        x = torch.ones(1152, 256)
        with self.assertLogs("hyper_parallel.compile.passes.joint_auto_offload", level="WARNING") as logs:
            compiler.forward_backward(x=x)
        self.assertIn("host capacity", " ".join(logs.output))
        self.assertNotIn("graph_offload", compiler.joint_graph.graph_module.code)
        self.assertEqual(set(compiler.auto_offload_stats.values()), {0})
        compiler.close()

    def test_store_faults(self) -> None:
        """Transient cleanup retries never republish a vote, even after a read error."""
        store = Mock(wraps=dist.HashStore())
        with patch.object(joint, "dist") as backend:
            backend.distributed_c10d._get_default_store.return_value = store
            backend.get_rank.return_value = 0
            backend.get_world_size.return_value = 1
            plan = joint.JointPlan(4096)
            plan.consensus = joint._Consensus()
            persistent = joint.JointPlan(4096)
            persistent.consensus = joint._Consensus()
        self.addCleanup(plan.close)
        self.addCleanup(persistent.close)
        with plan.replay():
            joint.check_transfers()
            store.delete_key.side_effect = [RuntimeError("transient"), unittest.mock.DEFAULT]
            joint.check_transfers()
            store.delete_key.side_effect = None
        self.assertEqual(store.num_keys(), 1)
        store.delete_key.side_effect = RuntimeError("persistent")
        with self.assertRaisesRegex(RuntimeError, "failed on ranks"), persistent.replay():
            joint.check_transfers()
            joint.check_transfers()
            self.assertTrue(persistent.consensus.cleanup_failed)
        self.assertTrue(persistent.consensus.failed)
        store.delete_key.side_effect = None
        store.multi_get.side_effect = RuntimeError("read failed")
        with self.assertRaisesRegex(RuntimeError, "read failed"), plan.replay():
            joint.check_transfers()
        keys = [call.args[0] for call in store.set.call_args_list]
        self.assertEqual(len(set(keys)), len(keys))
        with self.assertRaisesRegex(RuntimeError, "new graph"), plan.replay():
            self.fail("reused failed consensus")

    def test_consensus_lifetime(self) -> None:
        """Even the final exchange of each graph leaves only per-rank counters."""
        gc.collect()
        store = torch.distributed.HashStore()
        store.set_timeout(timedelta(seconds=5))
        worker = threading.local()
        injected = []

        def remove(key):
            if worker.rank == 0 and worker.armed and not injected:
                injected.append(key)
                raise RuntimeError("transient delete")
            return store.delete_key(key)

        audited = Mock(wraps=store)
        audited.delete_key.side_effect = remove

        def run(rank):
            worker.rank = rank
            worker.armed = False
            for index in range(24):
                plan = joint.JointPlan(4096)
                if index >= 8 and rank == 0:
                    self.assertTrue(plan.reserve(torch.ones(256), 1024))
                self.assertEqual(plan.boundaries(0, []), [])
                if index >= 8:
                    plan.consensus.check(intermediate=True)
                    worker.armed = True
                    plan.consensus.check(intermediate=True)
                    plan.consensus.check(intermediate=index >= 16)
                    if index >= 16:
                        if rank == 0:
                            plan.consensus.check(failed=True)
                        else:
                            with self.assertRaisesRegex(RuntimeError, "ranks .0."):
                                plan.consensus.check()
                        self.assertTrue(plan.consensus.failed)
                plan.close()

        with patch.object(joint, "dist") as mock_dist, ThreadPoolExecutor(max_workers=2) as pool:
            mock_dist.distributed_c10d._get_default_store.return_value = audited
            mock_dist.get_world_size.return_value = 2
            mock_dist.get_rank.side_effect = lambda: worker.rank
            list(pool.map(run, range(2)))
        self.assertEqual(len(injected), 1)
        votes = [call.args[0] for call in audited.set.call_args_list]
        self.assertEqual(len(set(votes)), len(votes))
        self.assertEqual(store.num_keys(), 2)

    def test_capacity_priority(self) -> None:
        """Prefer the larger payload when only one of two buckets fits."""
        gc.collect()

        def loss(model, small, large):
            return _loss(model, small)[0] + _loss(model, large)[0]

        config = _config()
        config.auto_offload.max_offload_activation_mb = 2
        compiler = GraphCompiler(_Model(), loss, config, device=torch.device("cpu"))
        large = torch.ones(1920, 256)
        compiler.forward_backward(small=torch.ones(1152, 256), large=large)
        stats = compiler.auto_offload_stats
        self.assertEqual(stats["selected"], 1)
        self.assertEqual(stats["d2h_bytes"], large.nbytes)
        compiler.close()

    def test_pass_config_resolution(self) -> None:
        """Resolve nested offload options even when callers omit the field."""
        annotation = get_type_hints(PassConfig)["auto_offload"]
        self.assertIn(AutoOffloadConfig, get_args(annotation))
        self.assertIn(joint.JointPlan, get_args(get_type_hints(JointGraph)["auto_offload_plan"]))
        defaults = resolve_component({}, annotation=PassConfig, path="pass_config")
        self.assertIsNone(defaults.auto_offload)
        options = {"auto_offload": {"enable": True, "max_offload_activation_mb": 8}}
        with self.assertRaisesRegex(ValueError, "fsdp_allgather_prefetch"):
            PassConfig(auto_offload=AutoOffloadConfig(enable=True))
        options.update(fsdp_allgather_prefetch=False, fsdp_overlap_grad_reduce=False)
        explicit = resolve_component(options, annotation=PassConfig, path="pass_config")
        self.assertEqual(explicit.auto_offload, AutoOffloadConfig(enable=True, max_offload_activation_mb=8))
        for field, value in (("inductor_mode", "full"), ("aclgraph_mode", "dynamic"), ("pp_enabled", True)):
            with self.assertRaisesRegex(ValueError, "pp_size" if field == "pp_enabled" else field):
                _config(**{field: value})
        print(f"JO-10 annotation={annotation} default={defaults.auto_offload} explicit={explicit.auto_offload}")

    def test_cpu_devices(self) -> None:
        """Indexed CPU graphs share host reservations and agree with unindexed CPU."""
        gc.collect()
        x = torch.ones(1200, 256)
        graphs = [GraphCompiler(_Model(), _loss, _config(), device=torch.device(d)) for d in ("cpu", "cpu:0")]
        for compiler in graphs:
            self.addCleanup(compiler.close)
        for value in (x, x * 0.25, x * 0.5):
            left, right = [compiler.forward_backward(x=value) for compiler in graphs]
            torch.testing.assert_close(left, right, rtol=0, atol=0)
            for a, b in zip(graphs[0].model.parameters(), graphs[1].model.parameters()):
                torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
            for compiler in graphs:
                stats = compiler.auto_offload_stats
                self.assertEqual((stats["selected"], stats["d2h"], stats["h2d"]), (4, 4, 4))
                self.assertEqual(stats["host_peak"], 8 << 20)
                print(f"JO-10 device={compiler.device} loss={left[0].item()} stats={stats}")
        self.assertFalse(joint.JointPlan(8 << 20, torch.device("cuda:1")).reserve(x, x.nbytes))

    def test_standalone_in_hook(self) -> None:
        """Slotless transfer operators in a hook must not consume the joint graph's slots."""
        x = torch.ones(1200, 256)
        compiler = GraphCompiler(_Model(), _loss, _config(), device=x.device)
        self.addCleanup(compiler.close)
        compiler.compile(x=x)
        saved = []

        def save(module, args):
            host = GRAPH_OFFLOAD(x)
            GRAPH_RETIRE(host, True)
            saved.append(host)

        def restore(module, args, output):
            host = saved.pop()
            restored = GRAPH_PREFETCH(host, x.device)
            GRAPH_RELEASE_HOST(host, restored)
            GRAPH_WAIT(restored)
            torch.testing.assert_close(restored, x, rtol=0, atol=0)

        module = compiler.joint_graph.graph_module
        with module.register_forward_pre_hook(save), module.register_forward_hook(restore):
            result, _ = compiler.forward_backward(x=x)
        torch.testing.assert_close(result, _loss(compiler.model, x)[0].detach(), rtol=0, atol=0)
        self.assertEqual(compiler.auto_offload_stats["d2h"], 4)

    def test_reentrant_pool(self) -> None:
        """Reject recursive pool operations and serialize independent threads."""
        x = torch.ones(1200, 256)
        first, sibling = [GraphCompiler(_Model(), _loss, _config(), device=x.device) for _ in range(2)]
        for compiler in (first, sibling):
            self.addCleanup(compiler.close)
            compiler.compile(x=x)
        lazy = GraphCompiler(_Model(), _loss, _config(), device=x.device)
        self.addCleanup(lazy.close)
        plan = sibling.joint_graph.auto_offload_plan
        lock = threading.Lock()

        @contextmanager
        def bounded_lock():
            if not lock.acquire(timeout=3):
                raise TimeoutError("recursive pool lock")
            try:
                yield
            finally:
                lock.release()

        def callback(module, args):
            for operation in (sibling.close, lambda: plan.reserve(x, x.nbytes),
                              lambda: sibling.forward_backward(x=x)):
                with self.assertRaisesRegex(RuntimeError, "reentrant"):
                    operation()
            with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "reentrant"):
                lazy.forward_backward(x=x)
            self.assertFalse(lazy.is_compiled)
            self.assertFalse(plan.closed)
            self.assertEqual(len(plan.slots), 4)

        hook = first.joint_graph.graph_module.register_forward_pre_hook(callback)
        with patch.object(joint, "_LOCK", bounded_lock()):
            actual, _ = first.forward_backward(x=x)
        hook.remove()
        torch.testing.assert_close(lazy.forward_backward(x=x)[0], actual, atol=0, rtol=0)
        torch.testing.assert_close(actual, _loss(first.model, x)[0].detach(), atol=0, rtol=0)
        entered = threading.Event()

        def concurrent():
            entered.set()
            return sibling.forward_backward(x=x * 0.25)[0]

        with ThreadPoolExecutor(max_workers=1) as pool:
            with joint.JointPlan(1024).replay():
                future = pool.submit(concurrent)
                self.assertTrue(entered.wait(5))
                self.assertFalse(future.done())
            result = future.result(timeout=10)
        torch.testing.assert_close(result, _loss(sibling.model, x * 0.25)[0].detach(), atol=0, rtol=0)
        print(f"JO-10 recursive close/reserve/replay rejected, sibling loss={result.item()} stats={plan.stats}")

    def test_fake_backend(self) -> None:
        """Dry-run level one has real tensor computation and no remote store peers."""
        init_fake_process_group(DryRunRuntime(rank=0, world_size=2, local_rank=0))
        try:
            self.assertEqual(dist.get_backend(), "fake")
            self.assertEqual(dist.get_world_size(), 2)
            for enabled, capacity, count in ((False, 8, 0), (True, 1, 0), (True, 8, 4)):
                config = _config(enabled)
                config.auto_offload.max_offload_activation_mb = capacity
                compiler = GraphCompiler(_Model(), _loss, config, device=torch.device("cpu"))
                eager = _Model()
                try:
                    for scalar in (1., 0.25, 0.75):
                        x = torch.full((1200, 256), scalar)
                        expected, _ = _loss(eager, x)
                        expected.backward()
                        result, _ = compiler.forward_backward(x=x)
                        torch.testing.assert_close(result, expected.detach(), atol=0, rtol=0)
                        for a, b in zip(eager.parameters(), compiler.model.parameters()):
                            torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)
                        stats = compiler.auto_offload_stats
                        self.assertEqual(stats.get("d2h", 0), count)
                        self.assertEqual(stats.get("h2d", 0), count)
                        print(f"JO-10 backend={dist.get_backend()} on={enabled} loss={result.item()} stats={stats}")
                finally:
                    compiler.close()
        finally:
            dist.destroy_process_group()
        self.assertFalse(dist.is_initialized())

    def test_close_preserves_partials(self) -> None:
        """Reject callback teardown before resetting a pending replica reduction."""
        config = _config(dp_mode="hsdp", fsdp_degree=1, dp_replicate_degree=2)
        config.fsdp_enabled = True
        x = torch.ones(1200, 256)
        init_fake_process_group(DryRunRuntime(rank=0, world_size=2, local_rank=0))
        self.addCleanup(dist.destroy_process_group)
        compiler = GraphCompiler(_Model(), _loss, config, device=x.device)
        self.addCleanup(compiler.close)
        observed = []

        def reject(*_):
            pending = compiler._replica_gradients._partials
            saved = {key: value.clone() for key, value in pending.items()}
            with self.assertRaisesRegex(RuntimeError, "reentrant"):
                compiler.close()
            torch.testing.assert_close(compiler._replica_gradients._partials, saved, atol=0, rtol=0)
            observed.append(len(saved))

        for index in range(3):
            compiler.model.zero_grad(set_to_none=True)
            compiler.set_requires_replica_sync(False, new_step=True)
            compiler.forward_backward(x=x)
            compiler.set_requires_replica_sync(True)
            module = compiler.joint_graph.graph_module
            with module.register_forward_pre_hook(reject) if index == 1 else nullcontext():
                compiler.forward_backward(x=x)
            grads = [param.grad.clone() for param in compiler.model.parameters()]
            if index == 0:
                reference = grads
            torch.testing.assert_close(grads, reference, rtol=0, atol=0)
            print(f"JO-10 window={index} first_grads={[g[0].item() for g in grads]}")
        self.assertEqual(observed, [3])

    def test_derived_singleton(self) -> None:
        """Offload metadata must not specialize derived dynamic extents away from one."""
        for half in (False, True):
            def loss(model, x):
                return _loss(model, x[:x.size(0) // 2] if half else x[1:])[0]

            first = torch.ones(1200, 256)
            torch._dynamo.mark_dynamic(first, 0, min=2, max=1500)
            baseline, candidate = [GraphCompiler(_Model(), loss, _config(enabled), dynamic=True, device=first.device)
                                   for enabled in (False, True)]
            self.addCleanup(baseline.close)
            self.addCleanup(candidate.close)
            candidate.compile(x=first)
            graph = candidate.joint_graph
            for x in (first, torch.ones(2, 256), torch.full((1500, 256), 0.25), first * 0.5):
                baseline.model.zero_grad(set_to_none=True)
                candidate.model.zero_grad(set_to_none=True)
                expected = baseline.forward_backward(x=x)
                actual = candidate.forward_backward(x=x)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                for a, b in zip(baseline.model.parameters(), candidate.model.parameters()):
                    torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)
                self.assertIs(candidate.joint_graph, graph)
                stats = candidate.auto_offload_stats
                rows = x.size(0) // 2 if half else x.size(0) - 1
                self.assertGreater(stats["selected"], 0)
                for direction in ("d2h", "h2d"):
                    self.assertEqual(stats[direction], stats["selected"])
                    self.assertEqual(stats[direction + "_bytes"], rows * 256 * 4 * stats["selected"])
                self.assertEqual(stats["in_flight"], 0)
                print(f"JO-09 half={half} rows={rows} graph={id(graph)} loss={actual[0].item()} stats={stats}")
            with self.assertRaisesRegex(ValueError, "bounds"):
                candidate.forward_backward(x=torch.ones(1501, 256))
            candidate.close()
            baseline.close()

    def test_planner_overlap(self) -> None:
        """Compare half-open union lengths to explicit slots and bound scans per selection."""
        class Counted(list):
            scans = 0

            def __iter__(self):
                self.scans += 1
                return super().__iter__()

        selected = Counted(peak.EvictionGap(i, 4, a, b, a, a, b)
                           for i, (a, b) in enumerate(((0, 4), (2, 5), (5, 7), (10, 14), (11, 13))))
        covered = {i for gap in selected for i in range(gap.first, gap.last)}
        prefix = peak._coverage_prefix(selected, 16)
        for start in range(16):
            for end in range(start + 1, 17):
                self.assertEqual(prefix[end] - prefix[start], len(covered.intersection(range(start, end))))
        for count in (16, 64, 256):
            eligible = [peak.EvictionGap(i, 4, 6, 10, 0, 0, 14) for i in reversed(range(count))]
            eligible.append(peak.EvictionGap(count, 4, 7, 10, 7, 7, 10))
            for impact, winner in ((0, 0), (1, count)):
                selected.scans = 0
                weights = peak.ScoreWeights(0, 0, 0, impact)
                chosen = peak._choose_gap(eligible, 8, selected, weights)
                self.assertEqual(chosen.storage_id, winner)
                self.assertLessEqual(selected.scans, 1)

    def test_policy_replay(self) -> None:
        """Project YAML budgets and compare cached graphs through real SGD updates."""
        raw = yaml.safe_load("""
model: {_target_: torch.nn.Identity}
optimizer: {_target_: torch.optim.SGD}
compile:
  enabled: true
  use_joint_graph: true
  fsdp_allgather_prefetch: false
  fsdp_overlap_grad_reduce: false
""")
        with patch.dict(raw["compile"], use_joint_graph=False):
            with self.assertRaisesRegex(ValueError, "use_joint_graph"):
                resolve_config(dict(raw, auto_offload={"enable": True}))

        def protected(model, x):
            value = x * model.scale
            value.t().add_(0.25)
            metric = value.sin()
            return value.cos().mean() + metric.square().mean(), {"saved": metric.detach()}

        for options, selected, model_type, loss_fn in (
            ({}, 0, _Model, _loss),
            ({"enable": True}, 0, _Model, _loss),
            ({"enable": True, "max_resident_activation_mb": 1, "max_offload_activation_mb": 3}, 1, _Model, _loss),
            ({"enable": True, "max_resident_activation_mb": 1}, 0, _Block, protected),
        ):
            gc.collect()
            config = resolve_config(dict(raw, auto_offload=options))
            projected = build_pass_config_from_trainer_config(config, fsdp_enabled=False)
            enabled = config.auto_offload.enable
            self.assertEqual(projected.auto_offload is not None, enabled)
            self.assertEqual("joint_auto_offload" in [p.name for p in PassPipeline.from_config(projected).passes],
                             enabled)
            baseline = GraphCompiler(model_type(), loss_fn, _config(False), device=torch.device("cpu"))
            candidate = GraphCompiler(model_type(), loss_fn, projected, device=torch.device("cpu"))
            self.addCleanup(baseline.close)
            self.addCleanup(candidate.close)
            optimizers = [torch.optim.SGD(c.model.parameters(), lr=0.125, foreach=False, fused=False)
                          for c in (baseline, candidate)]
            for step, scalar in enumerate((0.25, 1., 0.75, 0.5)):
                x = torch.full((1200, 256), scalar)
                for optimizer in optimizers:
                    optimizer.zero_grad(set_to_none=True)
                expected = baseline.forward_backward(x=x)
                actual = candidate.forward_backward(x=x)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if step == 0:
                    graph = candidate.joint_graph
                    graph.graph_module.graph.lint()
                    for op in (GRAPH_OFFLOAD, GRAPH_RETIRE, GRAPH_PREFETCH, GRAPH_RELEASE_HOST, GRAPH_WAIT):
                        self.assertEqual(sum(n.target == op for n in graph.graph_module.graph.nodes), selected)
                self.assertIs(candidate.joint_graph, graph)
                stats = candidate.auto_offload_stats
                self.assertEqual(bool(stats), enabled)
                for direction in ("d2h", "h2d"):
                    self.assertEqual(stats.get(direction, 0), selected)
                    self.assertEqual(stats.get(direction + "_bytes", 0), selected * x.nbytes)
                self.assertEqual(stats.get("host_peak", 0), selected * (2 << 20))
                self.assertEqual(stats.get("in_flight", 0), 0)
                for a, b in zip(baseline.model.parameters(), candidate.model.parameters()):
                    torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)
                before = deepcopy(candidate.model.state_dict())
                for optimizer in optimizers:
                    optimizer.step()
                updated = candidate.model.state_dict()
                self.assertTrue(any(not torch.equal(before[k], v) for k, v in updated.items()))
                torch.testing.assert_close(updated, baseline.model.state_dict(), atol=0, rtol=0)
                print(f"JO-09 options={options} model={model_type.__name__} step={step} x={scalar} "
                      f"graph={id(graph)} loss={actual[0].item()} gradients+updated={len(updated)} stats={stats}")
            candidate.close()
            baseline.close()
            self.assertEqual(joint._allocated(torch.device("cpu")), 0)

    def test_partial_pool_recovery(self) -> None:
        """A smaller live budget limits the sibling even after an interrupted replay."""
        gc.collect()
        x = torch.ones(1200, 256)
        small = _config()
        small.auto_offload.max_offload_activation_mb = 2
        owner, sibling = [GraphCompiler(_Model(), _loss, cfg, device=x.device) for cfg in (small, _config())]
        for compiler in (owner, sibling):
            self.addCleanup(compiler.close)
            compiler.compile(x=x)
        graph = sibling.joint_graph
        with patch.object(joint._Replay, "release", side_effect=RuntimeError("after restore")):
            with self.assertRaisesRegex(RuntimeError, "after restore"):
                owner.forward_backward(x=x)
        self.assertEqual(owner.auto_offload_stats["in_flight"], 0)
        for compiler, scalar in ((sibling, 0.25), (owner, 0.75), (sibling, 1.25)):
            if scalar == 1.25:
                owner.close()
            eager = _Model()
            compiler.model.zero_grad(set_to_none=True)
            expected, metrics = _loss(eager, x * scalar)
            expected.backward()
            actual = compiler.forward_backward(x=x * scalar)
            torch.testing.assert_close(actual, (expected.detach(), metrics), rtol=0, atol=0)
            for a, b in zip(eager.parameters(), compiler.model.parameters()):
                torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)
            stats = compiler.auto_offload_stats
            self.assertEqual((stats["d2h"], stats["h2d"], stats["in_flight"]), (1, 1, 0))
            self.assertEqual(stats["host_peak"], 2 << 20)
            self.assertIs(graph, sibling.joint_graph)
            print(f"JO-03 x={scalar} graph={id(compiler.joint_graph)} loss={actual[0].item()} stats={stats}")
        sibling.close()
        self.assertEqual(joint._allocated(x.device), 0)

    def test_split_aliases(self) -> None:
        """Keep tuple aliases and buffers resident beside a safe multi-reader activation."""
        def loss(module, x):
            value = x * module.scale
            first, second = value.chunk(2)
            safe = value + module.offset
            return (first.sin() + second.cos()).mean() + safe[1:].square().mean() + safe.t().sin().mean()

        model = _Block()
        model.register_buffer("offset", torch.full((1200, 256), 0.25))
        eager = deepcopy(model)
        compiler = GraphCompiler(model, loss, _config(), device=torch.device("cpu"))
        self.addCleanup(compiler.close)
        for scalar in (1., 0.25, 0.75):
            x = torch.full_like(model.offset, scalar)
            expected = loss(eager, x)
            expected.backward()
            actual, _ = compiler.forward_backward(x=x)
            torch.testing.assert_close(actual, expected.detach(), rtol=0, atol=0)
            torch.testing.assert_close(model.scale.grad, eager.scale.grad, rtol=0, atol=0)
            graph = compiler.joint_graph.graph_module.graph
            copies = [n.args[0].target for n in graph.nodes if n.target == GRAPH_OFFLOAD]
            self.assertEqual(copies, [torch.ops.aten.add.Tensor])
            stats = compiler.auto_offload_stats
            self.assertEqual((stats["d2h_bytes"], stats["h2d_bytes"]), (x.nbytes, x.nbytes))
            print(f"JO-02 split aliases x={scalar} owners={copies} loss={actual.item()} stats={stats}")
