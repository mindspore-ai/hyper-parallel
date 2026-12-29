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
"""Replica optimizer behavior without a distributed process group."""

import subprocess
import sys
import unittest
import weakref
from collections import OrderedDict
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.optim.optimizer import register_optimizer_step_pre_hook

from hyper_parallel.components.checkpoint.dcp_checkpointer import initialize_optimizer_state
from hyper_parallel.core.distributed_checkpoint import ChunkInfo, ChunkStorageMetadata
from hyper_parallel.core.distributed_checkpoint.async_persist import build_staged_state_dict
from hyper_parallel.core.distributed_checkpoint.standard_planner import StandardSavePlanner
from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.core.optimizer import (
    AdamW, ChainedOptimizer, Muon, OptimizerLeaf, ReplicaDedupConfig, ReplicaDedupSizes,
    ShardedOptimizer, ShardingPolicy, StateSpec, build_sharded_optimizer,
)
from hyper_parallel.core.optimizer.replica_dedup_optimizer import ReplicaSync
from hyper_parallel.core.optimizer.replica_dedup_planner import ReplicaDomain, ReplicaPlanner
from hyper_parallel.trainer.config import OptimizerConfig
from hyper_parallel.trainer.config.resolver import _resolve_optimizer_config, replace_override_path


def _cpu_options(factory: type) -> dict:
    """Keep reference and sharded updates on CPU without torch_npu's automatic kernel probe."""
    options = {"lr": 0.0125}
    if factory in (torch.optim.AdamW, torch.optim.SGD):
        options["foreach"] = False
    return options


def _build(model: nn.Module, factory: type, **kwargs):
    """Build a single-leaf optimizer with the same options as the CPU reference."""
    groups = [{"params": list(model.parameters()), **_cpu_options(factory)}]
    return build_sharded_optimizer(model, {"test": OptimizerLeaf(factory, groups)},
                                   fp32_main_params=True, **kwargs)


class TestReplicaOptimizer(unittest.TestCase):
    """Compare physical update and checkpoint behavior with unpartitioned parameters."""

    def test_deferred_binding_releases_inputs(self) -> None:
        """Keep factory descriptions and group overrides only until the final layouts arrive."""
        model = nn.Linear(3, 2, bias=False).bfloat16()
        groups = [{"params": list(model.parameters())}]
        chain = ChainedOptimizer(model, {"vendor": torch.optim.Optimizer(groups, {})})
        chain.defer_parameter_binding()
        factory = Mock(side_effect=lambda local: torch.optim.SGD(local, lr=0.25))
        spec = OptimizerLeaf(factory, groups, ShardingPolicy("flat", {}))
        overrides = OrderedDict(weight=None)
        spec_ref, overrides_ref = weakref.ref(spec), weakref.ref(overrides)
        opt = ShardedOptimizer(chain, ReplicaDedupConfig(), True, overrides, {"vendor": spec})
        del spec, overrides
        self.assertFalse(opt.bound)
        self.assertIsNotNone(spec_ref())
        self.assertIsNotNone(overrides_ref())
        factory.assert_not_called()
        opt.reload_model_params()
        with self.assertRaisesRegex(RuntimeError, "final parameter layouts"):
            opt.step()

        opt.bind_parameter_layouts(None)
        self.assertTrue(opt.bound)
        self.assertIsNone(spec_ref())
        self.assertIsNone(overrides_ref())
        opt.bind_parameter_layouts(None)
        factory.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "layouts changed"):
            opt.bind_parameter_layouts({})

    def test_graph_gradient_excludes_padding(self) -> None:
        """Feature: Deferred replica binding.
        Description: Bind one valid BF16 row in a two-row buffer and replace storage after an update.
        Expectation: Only the valid row gets a master and a stale view fails before consuming gradients.
        """
        model = nn.Module()
        model.weight = nn.Parameter(torch.ones(2, 3, dtype=torch.bfloat16))
        chain = ChainedOptimizer(model, {"sgd": torch.optim.SGD(model.parameters(), lr=0.5, foreach=False)})
        chain.defer_parameter_binding()
        opt = ShardedOptimizer(chain, ReplicaDedupConfig(), True)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("fsdp_shard",), rank_list=(0, 1), init_backend=False)
        layout = Layout.from_device_mesh(mesh)
        layout.set_placements((Shard(0),))
        layout.placement_to_tensor_map(2)
        layout.set_tensor_meta((2, 3), (3, 1), torch.bfloat16)
        opt.bind_parameter_layouts({model.weight: (layout, (1, 3))})
        model.weight.main_grad = torch.full((2, 3), 3.0)
        opt.step()
        master, = opt.param_groups[0]["params"]
        torch.testing.assert_close(master, torch.full((3,), -0.5), rtol=0, atol=0)
        self.assertEqual(model.weight.tolist(), [[-0.5] * 3, [0.0] * 3])
        with torch.no_grad():
            model.weight.set_(model.weight.clone())
        model.weight.grad = torch.ones_like(model.weight)
        with self.assertRaisesRegex(RuntimeError, "storage changed for weight"):
            opt.prepare_grads()
        self.assertIsNotNone(model.weight.grad)

    def test_reload_partial_master(self) -> None:
        """Skip remote parameters and reload the local suffix of a flat BF16 parameter."""
        model = nn.ParameterList([nn.Parameter(torch.zeros(n, dtype=torch.bfloat16)) for n in (2, 6)])
        domain = ReplicaDomain(Mock(), (0, 1), 1, (0, 1))
        with patch.object(ReplicaPlanner, "_domain", return_value=domain):
            opt = _build(model, AdamW)
        self.assertIsNone(opt.shards[model[0]].param)
        with torch.no_grad():
            model[1].copy_(torch.arange(6))
        opt.reload_model_params()
        master, = opt.param_groups[0]["params"]
        torch.testing.assert_close(master, model[1][2:].float(), rtol=0, atol=0)

    def test_config(self) -> None:
        """Resolve the public hierarchy separately from the optimizer target."""
        raw = {"_target_": "hyper_parallel.components.optim.AdamW", "adamw_config": {}}
        original = _resolve_optimizer_config(raw, path="optimizer")
        self.assertNotIn("replica_dedup", original.to_dict())
        self.assertTrue(original.replica_dedup.enabled)
        self.assertEqual(original.replica_dedup.dedup_size, ReplicaDedupSizes(-1, -1, -1))
        self.assertTrue(original.replica_dedup.overlap_dedup_gather)
        self.assertEqual(original.replica_dedup.bucket_size_mib, 128)
        self.assertEqual(original.replica_dedup.bucket_size_bytes("flat"), 128 * 1024 ** 2)
        raw["replica_dedup"] = {
            "dedup_size": {"dense": 4, "vocab": 1},
            "overlap_dedup_gather": False,
            "bucket_size_mib": 8,
        }
        resolved = _resolve_optimizer_config(raw, path="optimizer")
        dedup = resolved.replica_dedup
        self.assertFalse(dedup.overlap_dedup_gather)
        self.assertEqual(dedup.dedup_size.resolve("dense", 8), 4)
        self.assertEqual(dedup.dedup_size.resolve("expert", 2), 2)
        self.assertEqual(dedup.dedup_size.resolve("vocab", 4), 1)
        self.assertEqual(dedup.bucket_size_bytes("whole"), 256 * 1024 ** 2)
        self.assertEqual(dedup.bucket_size_bytes("flat"), 8 * 1024 ** 2)
        self.assertEqual(resolved.to_dict()["replica_dedup"], raw["replica_dedup"])
        self.assertEqual(dedup, ReplicaDedupConfig(**raw["replica_dedup"]))
        raw["sharding"] = {}
        with self.assertRaisesRegex(ValueError, "replica_dedup"):
            _resolve_optimizer_config(raw, path="optimizer")

    def test_python_replica_options(self) -> None:
        """Trainer and standalone Python constructors must interpret the same public mapping."""
        raw = {"_target_": "hyper_parallel.components.optim.AdamW", "adamw_config": {}}
        target = _resolve_optimizer_config(raw, path="optimizer").target
        options = {"dedup_size": {"expert": 2}, "overlap_dedup_gather": False, "bucket_size_mib": 16}
        trainer = OptimizerConfig(target=target, replica_dedup=options)
        optimizer = _build(nn.Linear(3, 4), AdamW, replica_dedup=options)
        self.assertEqual(trainer.replica_dedup, optimizer.config)
        self.assertEqual(trainer.to_dict()["replica_dedup"], options)
        with self.assertRaisesRegex(TypeError, "replica_dedup"):
            OptimizerConfig(target=target, replica_dedup=False)
        with self.assertRaisesRegex(ValueError, "overlap_dedup_gather"):
            OptimizerConfig(target=target, replica_dedup={"overlap_dedup_gather": 1})

    def test_dedup_overrides(self) -> None:
        """Override a field absent from the YAML without changing other domains."""
        raw = {"_target_": "hyper_parallel.components.optim.AdamW", "adamw_config": {}}
        original = _resolve_optimizer_config(raw, path="optimizer")
        updated = replace_override_path(original, ["replica_dedup", "dedup_size", "expert"], "2", path="optimizer")
        self.assertEqual(original.replica_dedup.dedup_size.expert, -1)
        self.assertEqual(updated.replica_dedup.dedup_size, ReplicaDedupSizes(expert=2))
        self.assertEqual(updated.to_dict()["replica_dedup"], {"dedup_size": {"expert": 2}})
        path = ["replica_dedup", "bucket_size_mib"]
        updated = replace_override_path(updated, path, "64", path="optimizer")
        path = ["replica_dedup", "overlap_dedup_gather"]
        updated = replace_override_path(updated, path, False, path="optimizer")
        self.assertEqual(updated.replica_dedup.bucket_size_mib, 64)
        self.assertFalse(updated.replica_dedup.overlap_dedup_gather)
        self.assertEqual(updated.to_dict()["replica_dedup"],
                         {"dedup_size": {"expert": 2}, "overlap_dedup_gather": False, "bucket_size_mib": 64})
        restored = _resolve_optimizer_config(updated.to_dict(), path="optimizer")
        self.assertEqual(restored.replica_dedup, updated.replica_dedup)
        for key in ("dense", "expert", "vocab"):
            for value in (True, 1.0, 0, -2, "2"):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    ReplicaDedupSizes(**{key: value})

    def test_bucket_units(self) -> None:
        """Accept positive MiB limits only and keep Whole independent of the Flat option."""
        with self.assertRaisesRegex(TypeError, "bucket_bytes"):
            ReplicaDedupConfig(bucket_bytes=8)
        for invalid in (0, -1, True, 1.2, "8"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "replica_dedup.bucket_size_mib"):
                ReplicaDedupConfig(bucket_size_mib=invalid)

    def test_assignment_belongs_to_optimizer_integration(self) -> None:
        """Assignment is resolved by concrete optimizer type regardless of the leaf name."""
        raw = {"_target_": "hyper_parallel.components.optim.AdamW", "adamw_config": {}}
        original = _resolve_optimizer_config(raw, path="optimizer")
        raw["replica_dedup"] = {"assignment": {"adamw": "whole"}}
        with self.assertRaisesRegex(ValueError, "assignment"):
            _resolve_optimizer_config(raw, path="optimizer")
        with self.assertRaisesRegex(ValueError, "assignment"):
            replace_override_path(original, ["replica_dedup", "assignment", "adamw"], "whole", path="optimizer")
        model = nn.Linear(3, 4, bias=False)
        for factory, mode in ((Muon, "whole"), (AdamW, "flat"), (torch.optim.AdamW, "flat"), (torch.optim.SGD, "flat")):
            with self.subTest(factory=factory):
                opt = _build(model, factory)
                self.assertIsInstance(opt.policies["test"], ShardingPolicy)
                self.assertTrue(opt.policies["test"].supports_staged_step)
                self.assertEqual(opt.policies["test"].mode, mode)
                self.assertNotIn("assignment", opt.config.to_dict())

    def test_single_policy_mode(self) -> None:
        """Each leaf specifies exactly one ownership mode, including custom optimizers."""
        for mode in ("flat", "whole"):
            self.assertEqual(ShardingPolicy(mode=mode, states={}).mode, mode)
        for invalid in ("auto", "", ("flat", "whole")):
            with self.subTest(mode=invalid), self.assertRaisesRegex(ValueError, "ShardingPolicy.mode"):
                ShardingPolicy(mode=invalid, states={})

    def test_rejects_invalid_group_and_mode(self) -> None:
        """Reject invalid divisors, duplicate membership and unsupported algorithm modes."""
        model = nn.Linear(5, 3, bias=False)
        with patch("torch.distributed.get_process_group_ranks", return_value=[1, 3, 5, 7]):
            with self.assertRaisesRegex(ValueError, "weight.*P=4.*R=3"):
                _build(model, AdamW, replica_groups={"weight": object()},
                       replica_dedup={"dedup_size": {"dense": 3}})
        with self.assertRaisesRegex(TypeError, "modes"):
            _build(model, Muon, modes={"test": "flat"})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            leaf = OptimizerLeaf(AdamW, [{"params": [model.weight]}])
            build_sharded_optimizer(model, {"a": leaf, "b": leaf})
        with self.assertRaisesRegex(ValueError, "ShardingPolicy"):
            _build(model, torch.optim.RMSprop)

    def test_stripes_preserve_numerics_and_hook_count(self) -> None:
        """One giant update spans stripes with one logical step and independent missing gradients."""
        for factory in (AdamW, torch.optim.AdamW, torch.optim.SGD):
            with self.subTest(factory=factory):
                model = nn.Linear(7, 3).bfloat16()
                with torch.no_grad():
                    model.weight.fill_(0.125)
                    model.bias.fill_(-0.125)
                with patch.object(ReplicaDedupConfig, "bucket_size_bytes", return_value=8):
                    opt = _build(model, factory)
                ref = nn.Linear(7, 3)
                ref.load_state_dict(model.state_dict())
                baseline = factory(ref.parameters(), **_cpu_options(factory))
                hook = Mock()
                leaf = opt.optimizers_dict["test"]
                leaf.register_step_post_hook(hook)
                for index in range(3):
                    grad = torch.arange(21).view(3, 7).float() / (index + 1)
                    model.weight.main_grad = ref.weight.grad = grad
                    if index == 2:
                        model.bias.main_grad = ref.bias.grad = torch.ones(3)
                    opt.step()
                    with torch.no_grad():
                        baseline.step()
                    for param, expected in zip(opt.param_groups[0]["params"], ref.parameters()):
                        # Different vector widths can round the last FP32 bit differently.
                        torch.testing.assert_close(param.view_as(expected), expected, rtol=1e-6, atol=1e-7)
                    torch.testing.assert_close(model.weight, ref.weight.bfloat16(), rtol=0, atol=0)
                    if index < 2:
                        self.assertNotIn(opt.shards[model.bias].param, leaf.state)
                    opt.zero_grad()
                    baseline.zero_grad()
                self.assertEqual(hook.call_count, 3)
                if factory is AdamW:
                    self.assertEqual(opt.param_groups[0]["step"], 3)
                if factory is torch.optim.AdamW:
                    self.assertEqual(leaf.state[opt.shards[model.bias].param]["step"].item(), 1)

    def test_replica_sync_follows_all_native_steps(self) -> None:
        """Both leaves must finish once before synchronous model-precision communication."""
        model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4)).bfloat16()
        leaves = {
            "adamw": OptimizerLeaf(torch.optim.AdamW, [{"params": [layer.bias for layer in model], "foreach": False}]),
            "muon": OptimizerLeaf(Muon, [{"params": [layer.weight for layer in model]}]),
        }
        domain = ReplicaDomain(Mock(), (0, 1), 0, (0, 1))
        events = []

        def gather(output, source, **kwargs):
            self.assertFalse(kwargs.get("async_op", False))
            self.assertEqual(source.dtype, torch.bfloat16)
            events.append("gather")
            output.copy_(source.repeat(2))

        def broadcast(data, **kwargs):
            self.assertFalse(kwargs.get("async_op", False))
            self.assertEqual(data.dtype, torch.bfloat16)
            events.append("broadcast")

        with patch.object(ReplicaPlanner, "_domain", return_value=domain), \
                patch("torch.distributed.all_gather_into_tensor", gather), \
                patch("torch.distributed.broadcast", broadcast):
            with patch.object(ReplicaDedupConfig, "bucket_size_bytes", return_value=8):
                opt = build_sharded_optimizer(model, leaves, fp32_main_params=True)
            self.assertIs(type(opt.optimizers_dict["adamw"]), torch.optim.AdamW)
            for name, leaf in opt.optimizers_dict.items():
                leaf.register_step_post_hook(lambda *args, key=name: events.append(key))
            for param in model.parameters():
                param.grad = torch.ones_like(param)
            opt.step()
            self.assertEqual(events, ["adamw", "muon"] + ["gather"] * 2 + ["broadcast"] * 8)
            events.clear()
            opt.load_state_dict(opt.state_dict())
            self.assertEqual(events, ["gather"] * 2 + ["broadcast"] * 8)

    def test_replica_submission_boundaries(self) -> None:
        """Join once before returning, including hook fallback and failures after submission."""
        model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
        leaves = {str(i): OptimizerLeaf(torch.optim.SGD, [{"params": list(layer.parameters())}])
                  for i, layer in enumerate(model)}
        opt = build_sharded_optimizer(model, leaves)
        self.assertFalse(opt.replica_sync.overlap)
        calls = []
        for name, leaf in opt.optimizers_dict.items():
            leaf.step = Mock(side_effect=lambda key=name: calls.append(key))
        scheduler = Mock(overlap=True, batches={"0": [], "1": []})
        scheduler.submit.side_effect = lambda name, **_: calls.append(("submit", name))
        scheduler.finish.side_effect = lambda: calls.append("finish")
        opt.replica_sync = scheduler
        opt.step()
        self.assertEqual(calls, ["0", ("submit", "0"), "1", ("submit", "1"), "finish"])
        calls.clear()
        with opt.chained_optimizers[1].register_step_post_hook(Mock()):
            opt.step()
        self.assertEqual(calls, ["0", "1", ("submit", "0"), ("submit", "1"), "finish"])
        calls.clear()
        model.state_dict()
        state = opt.state_dict()
        self.assertEqual(calls, [])
        scheduler.submit.reset_mock()
        opt.load_state_dict(state)
        self.assertEqual(calls, [("submit", "0"), ("submit", "1")])
        self.assertTrue(all(call.kwargs["synchronous"] for call in scheduler.submit.call_args_list))
        calls.clear()

        opt.chained_optimizers[1].step.side_effect = RuntimeError("second update failed")
        with self.assertRaisesRegex(RuntimeError, "second update failed"):
            opt.step()
        self.assertEqual(calls, ["0", ("submit", "0"), "finish"])

    def test_muon_stage_submission(self) -> None:
        """Feature: Muon stage scheduling.
        Description: Run two updates, change the learning rate and install a step hook.
        Expectation: Interleave native steps and broadcasts, preserving logical groups and lazy state.
        """
        model = nn.Sequential(*(nn.Linear(4, 4, bias=False) for _ in range(8))).bfloat16()
        params = list(model.parameters())
        groups = [{"params": params[:4], "lr": 0.01}, {"params": params[4:], "lr": 0.02}]
        leaf = OptimizerLeaf(lambda gs: Muon(gs, momentum_mode="vanilla"), groups)
        domain = ReplicaDomain(Mock(), (0, 1), 0, (0, 1))
        with patch.object(ReplicaPlanner, "_domain", return_value=domain), \
                patch.object(ShardedOptimizer, "_overlap_device", return_value=torch.device("cpu")), \
                patch.object(ReplicaSync, "_verify_order"), \
                patch("torch.get_device_module"):
            with patch.object(ReplicaDedupConfig, "bucket_size_bytes", return_value=32):
                opt = build_sharded_optimizer(model, {"muon": leaf}, fp32_main_params=True)
        logical = opt.optimizers_dict["muon"]
        pipeline = opt._pipelines["muon"]
        scheduler = opt.replica_sync
        self.assertEqual(list(opt.optimizers_dict), ["muon"])
        self.assertEqual(len(opt.param_groups), 2)
        self.assertGreater(len(pipeline.workers), 1)
        self.assertTrue(scheduler.overlap)
        events = []
        expected = []
        for i, worker in enumerate(pipeline.workers):
            self.assertIs(worker.state, logical.state)
            self.assertEqual(worker._update_muon_momentum_mode, "vanilla")
            worker.register_step_post_hook(lambda *args, index=i: events.append(index))
            expected.extend([i, ("muon", i)])
        lr = torch.optim.lr_scheduler.StepLR(logical, step_size=1, gamma=0.5)
        with patch.object(scheduler, "submit", side_effect=lambda key, **_: events.append(key)):
            for step in (1, 2):
                for p in params:
                    p.grad = torch.ones_like(p)
                opt.step()
                self.assertEqual(events, expected)
                events.clear()
                for worker in pipeline.workers:
                    self.assertEqual([g["lr"] for g in worker.param_groups], lr.get_last_lr())
                lr.step()
                self.assertEqual([g["step"] for g in logical.param_groups], [step, step])
                self.assertEqual(set(logical.state), {s.param for s in opt.shards.values() if s.param is not None})
            self.assertEqual(len(opt.state_dict()["param_groups"]), 2)
            handle = logical.register_step_post_hook(lambda *args: events.append("logical"))
            opt.step()
            handle.remove()
            self.assertEqual(events, ["logical", *scheduler.batches])
            self.assertEqual([g["step"] for g in logical.param_groups], [3, 3])
            events.clear()
            with register_optimizer_step_pre_hook(lambda leaf, *args: events.append(leaf)):
                opt.step()
            self.assertEqual(events, [logical, *scheduler.batches])

    def test_policy_uses_local_factory_and_strict_restore(self) -> None:
        """A third-party factory gets owned views and a lazy checkpoint target."""
        model = nn.Linear(5, 3).bfloat16()
        factory = Mock(side_effect=lambda groups: torch.optim.SGD(groups, lr=0.1, momentum=0.7, foreach=False))
        policy = ShardingPolicy("flat", {"momentum_buffer": StateSpec.like_parameter()})
        leaf = OptimizerLeaf(factory, [{"params": list(model.parameters())}], policy)
        opt = build_sharded_optimizer(model, {"vendor": leaf}, fp32_main_params=True)
        self.assertEqual(factory.call_count, 1)
        self.assertEqual(factory.call_args.args[0][0]["params"][0].shape, (15,))
        self.assertTrue(initialize_optimizer_state(opt))
        self.assertFalse(opt.optimizers_dict["vendor"].state)
        model.weight.grad = torch.ones_like(model.weight)
        opt.step()
        saved = build_staged_state_dict(opt.state_dict())
        opt.load_state_dict(saved)
        self.assertNotIn(opt.shards[model.bias].param, opt.optimizers_dict["vendor"].state)
        saved.pop("_mixed_precision_optimizer")
        with self.assertRaisesRegex(ValueError, "missing FP32"):
            opt.load_state_dict(saved)

    def test_projection_and_staging(self) -> None:
        """A rank ending midway through a row exports distinct rectangles under one FQN."""
        model = nn.Linear(5, 3, bias=False).bfloat16()
        domain = ReplicaDomain(Mock(), (0, 1), 0, (0, 1))
        with patch.object(ReplicaPlanner, "_domain", return_value=domain):
            opt = _build(model, AdamW)
        staged = build_staged_state_dict(opt.state_dict())
        before = torch.detach(model.weight).float().flatten()[:7]
        with torch.no_grad():
            opt.param_groups[0]["params"][0].add_(9)
        planner = StandardSavePlanner()
        planner.configure_planner(staged)
        items = [x for x in planner.build_local_plan().items if "fp32_from_fp16_params" in x.index.fqn]
        self.assertEqual([item.index.offset for item in items], [(0, 0), (1, 0)])
        torch.testing.assert_close(torch.cat([planner.get_data(x).flatten() for x in items]), before)
        self.assertIsNone(planner.get_cached())
        with self.assertRaisesRegex(ValueError, "collective"):
            planner.configure_planner(staged, use_collectives=False)

    def test_custom_row_state(self) -> None:
        """Row accumulators use their own DCP coordinates and survive lazy restore."""
        model = nn.Linear(5, 3, bias=False)

        def project(shard, tensor):
            tensor.chunk_info = ChunkInfo(ChunkStorageMetadata((0,), (shard.param.size(0),)), (3,))
            return tensor

        rows = StateSpec.custom(dtype=torch.float32, allocate=lambda s: s.param.new_zeros(s.param.size(0)),
                                project=project)
        policy = ShardingPolicy("whole", {"rows": rows})
        spec = OptimizerLeaf(torch.optim.SGD, [{"params": [model.weight]}], policy)
        opt = build_sharded_optimizer(model, {"custom": spec})
        leaf = opt.optimizers_dict["custom"]
        param = opt.shards[model.weight].param
        leaf.state[param]["rows"] = torch.arange(3).float()
        snapshot = build_staged_state_dict(opt.state_dict())
        leaf.state.clear()
        opt.load_state_dict(snapshot)
        torch.testing.assert_close(leaf.state[param]["rows"], torch.arange(3).float())

    def test_muon_replica_limit(self) -> None:
        """Use the actual replica axis for each parameter, including smaller expert groups."""
        sizes = ReplicaDedupSizes()
        for domain, replicas, expected in (("dense", 8, 4), ("expert", 2, 2), ("vocab", 4, 4), ("dense", 1, 1)):
            with self.subTest(domain=domain, replicas=replicas):
                self.assertEqual(sizes.resolve(domain, replicas, replica_limit=4), expected)
        explicit = ReplicaDedupSizes(expert=2)
        self.assertEqual(explicit.resolve("expert", 2, replica_limit=4), 2)
        self.assertEqual(explicit.resolve("expert", 8, replica_limit=4), 2)
        self.assertEqual(explicit.resolve("dense", 8, replica_limit=4), 4)
        self.assertEqual(ReplicaDedupSizes(dense=8).resolve("dense", 8, replica_limit=2), 8)

    def test_explicit_full_axis_survives_config_roundtrip(self) -> None:
        """Preserve explicit -1 and inherit the legacy limit only for omitted domains."""
        raw = {"_target_": "hyper_parallel.components.optim.Muon", "muon_config": {"muon_hsdp_replica_count": 2},
               "adamw_config": {}, "replica_dedup": {"dedup_size": {"dense": -1}}}
        config = _resolve_optimizer_config(raw, path="optimizer")
        config = replace_override_path(config, ["replica_dedup", "dedup_size", "expert"], "1", path="optimizer")
        serialized = config.to_dict()
        self.assertEqual(serialized["replica_dedup"]["dedup_size"], {"dense": -1, "expert": 1})
        sizes = _resolve_optimizer_config(serialized, path="optimizer").replica_dedup.dedup_size
        self.assertEqual([sizes.resolve(key, 8, replica_limit=2) for key in ("dense", "expert", "vocab")],
                         [8, 1, 2])

    def test_muon_legacy_spelling(self) -> None:
        """Normalize both Muon spellings into one limit and reject contradictory aliases."""
        model = nn.Linear(4, 4, bias=False)
        self.assertEqual(Muon(model.parameters(), hsdp_replicate_count=2).hsdp_replica_count, 2)
        with self.assertRaisesRegex(ValueError, "must agree"):
            Muon(model.parameters(), hsdp_replica_count=2, hsdp_replicate_count=4)

    def test_muon_limit_uses_bound_layout(self) -> None:
        """Apply the hint to AdamW too, preserving the caller's configuration and strict divisibility."""
        model = nn.Linear(4, 3).bfloat16()
        leaves = {
            "muon": OptimizerLeaf(lambda groups: Muon(groups, hsdp_replica_count=2), [{"params": [model.weight]}]),
            "adamw": OptimizerLeaf(AdamW, [{"params": [model.bias]}]),
        }
        config = ReplicaDedupConfig()
        opt = build_sharded_optimizer(model, leaves, fp32_main_params=True, replica_dedup=config)
        self.assertEqual(config.to_dict(), {})
        self.assertEqual(len(opt.replica_sync.batches["muon"][0].domain.ranks), 1)
        with patch.object(ReplicaPlanner, "_replica_axis", side_effect=[
                (None, (), "dense"), (Mock(), (0, 1, 2), "expert")]):
            with self.assertRaisesRegex(ValueError, "bias.*expert.*P=3.*R=2"):
                build_sharded_optimizer(model, leaves)

    def test_muon_limit_validation(self) -> None:
        """Reject invalid hints and ambiguous limits across Muon leaves before planning."""
        model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False))

        def leaf(index, count):
            return OptimizerLeaf(lambda groups: Muon(groups, hsdp_replica_count=count),
                                 [{"params": [model[index].weight]}])

        for count in (True, 0, -1, (2, 4)):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "positive integer"):
                build_sharded_optimizer(model, {"a": leaf(0, 1), "b": leaf(1, count)})
        with self.assertRaisesRegex(ValueError, "must agree on hsdp_replica_count"):
            build_sharded_optimizer(model, {"a": leaf(0, 2), "b": leaf(1, 4)})

    def test_standalone_import(self) -> None:
        """Building and stepping an optimizer in a fresh process must not import components.optim."""
        script = """
import sys
import torch
from hyper_parallel.core.optimizer import OptimizerLeaf, ShardedOptimizer, build_sharded_optimizer

model = torch.nn.Linear(3, 2)
leaf = OptimizerLeaf(torch.optim.AdamW, [{"params": list(model.parameters()), "foreach": False}])
opt = build_sharded_optimizer(model, {"adam": leaf})
assert isinstance(opt, ShardedOptimizer)
model(torch.ones(1, 3)).sum().backward()
opt.step()
assert "hyper_parallel.components.optim" not in sys.modules
"""
        subprocess.run([sys.executable, "-c", script], check=True)

    def test_builtin_and_custom_group_schemas(self) -> None:
        """Resolve optional slots per group on export and after restoring the saved options."""
        for factory in (AdamW, torch.optim.AdamW):
            model = nn.Linear(3, 2)
            groups = [{"params": [model.weight], "amsgrad": True}, {"params": [model.bias]}]
            opt = build_sharded_optimizer(model, {"leaf": OptimizerLeaf(factory, groups)})
            state = opt.load_template()["state"]
            slots = {"exp_avg", "exp_avg_sq"}
            if factory is torch.optim.AdamW:
                slots.add("step")
            self.assertEqual(set(state["bias"]), slots)
            self.assertEqual(set(state["weight"]), slots | {"max_exp_avg_sq"})

        def schema(group):
            return {"momentum_buffer": StateSpec.like_parameter()} if group["momentum"] else {}

        policy = ShardingPolicy("flat", schema)
        model = nn.Linear(3, 2)
        groups = [
            {"params": [model.weight], "momentum": 0.5, "foreach": False},
            {"params": [model.bias], "foreach": False},
        ]
        spec = OptimizerLeaf(torch.optim.SGD, groups, policy)
        opt = build_sharded_optimizer(model, {"vendor": spec})
        for param in model.parameters():
            param.grad = torch.ones_like(param)
        opt.step()
        saved = opt.state_dict()
        self.assertEqual(set(saved["state"]), {"weight"})
        opt.param_groups[0]["momentum"] = 0
        opt.load_state_dict(saved)
        self.assertEqual(set(opt.state_dict()["state"]["weight"]), {"momentum_buffer"})

    def test_policy_stage_callbacks(self) -> None:
        """Vendor workers bind once and refresh their options before every independent update."""
        model = nn.ParameterList([nn.Parameter(torch.ones(4)) for _ in range(8)])
        bind, prepare = Mock(), Mock()
        policy = ShardingPolicy("flat", {}, supports_staged_step=True,
                                bind_stage=bind, prepare_stage=prepare)
        spec = OptimizerLeaf(torch.optim.SGD, [{"params": list(model), "lr": 0.25, "foreach": False}], policy)
        domain = ReplicaDomain(Mock(), (0, 1), 0, (0, 1))
        with patch.object(ReplicaPlanner, "_domain", return_value=domain), \
                patch.object(ShardedOptimizer, "_overlap_device", return_value=torch.device("cpu")), \
                patch.object(ReplicaSync, "_verify_order"), \
                patch.object(ReplicaDedupConfig, "bucket_size_bytes", return_value=32), \
                patch("torch.get_device_module"):
            opt = build_sharded_optimizer(model, {"vendor": spec})
        workers = opt._pipelines["vendor"].workers
        self.assertGreater(len(workers), 1)
        with patch.object(opt.replica_sync, "submit"):
            for _ in range(2):
                for param in model:
                    param.grad = torch.ones_like(param)
                opt.step()
        self.assertEqual(bind.call_count, len(workers))
        self.assertEqual(prepare.call_count, 2 * len(workers))
        for worker in workers:
            bind.assert_any_call(opt.optimizers_dict["vendor"], worker)
            prepare.assert_any_call(opt.optimizers_dict["vendor"], worker)
