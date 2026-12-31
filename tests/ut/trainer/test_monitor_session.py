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
"""CPU contract tests for monitor ownership, arithmetic, lifecycle and output."""

from contextlib import ExitStack
import importlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.utils.checkpoint import DefaultDeviceType, checkpoint

from hyper_parallel.trainer.runtime.monitor.interface import report_statistics
from hyper_parallel.trainer.runtime.timers import Timers, configure_timers
from hyper_parallel.core.dtensor import _utils
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.fully_shard.hsdp_param import ParameterHookMigrator
from hyper_parallel.data.batching.build_collate_fn import TextPackingCollator
from hyper_parallel.data.parallel.batch_parallel import CPBatchSharder
from hyper_parallel.distributed.expert_parallel import experts as ep_experts
from hyper_parallel.trainer.callbacks.checkpoint_callback import CheckpointerCallback
from hyper_parallel.trainer.callbacks.environ_meter_callback import EnvironMeterCallback
from hyper_parallel.trainer.callbacks.logging_callback import LoggingCallback
from hyper_parallel.trainer.config.monitor import MonitorConfig, SamplingConfig
from hyper_parallel.trainer.runtime.monitor.datasets import DatasetStatsRecorder
from hyper_parallel.trainer.runtime.monitor.flops import BlockFlopsEstimator, FlopsBlock
from hyper_parallel.trainer.runtime.monitor.output import OutputWriter
from hyper_parallel.trainer.runtime.monitor.session import MonitorSession
from hyper_parallel.trainer.state import TrainerState


class TestMonitorDefaults(unittest.TestCase):
    """Default training must not initialize distributed monitoring or SDK outputs."""

    def test_default_monitor_skips_identity_broadcast_and_output(self) -> None:
        """Feature: Opt-in monitoring. Description: Default distributed session. Expectation: No broadcast or writer."""
        trainer = SimpleNamespace(
            config=SimpleNamespace(monitor=MonitorConfig()), global_rank=1, world_size=2,
        )
        with patch("hyper_parallel.trainer.runtime.monitor.session.dist") as distributed, \
                patch("hyper_parallel.trainer.runtime.monitor.session.OutputWriter") as writer:
            distributed.is_available.return_value = True
            distributed.is_initialized.return_value = True
            session = MonitorSession(trainer)
            session.initialize()
            session.start_output()
            self.assertFalse(session.enabled)
            distributed.broadcast_object_list.assert_not_called()
            writer.assert_not_called()


class TestMonitorSession(unittest.TestCase):
    """Exercise sampling without modifying the numerical training path."""

    def setUp(self) -> None:
        """Allocate isolated output and a CPU-only trainer fixture."""
        self.addCleanup(DefaultDeviceType.set_device_type, DefaultDeviceType.get_device_type())
        DefaultDeviceType.set_device_type("cpu")
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("hyper_parallel.trainer.runtime.timers._TIMERS", Timers(enabled=True)))
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        self.config = MonitorConfig(enabled=True, report_to=[], output_dir=directory)
        self.model = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False))
        self.trainer = SimpleNamespace(
            config=SimpleNamespace(monitor=self.config, training=SimpleNamespace()),
            model=self.model,
            model_config=None,
            global_rank=0,
            world_size=1,
            mesh=None,
        )
        self.session = MonitorSession(self.trainer)
        self.trainer.monitor = self.session
        self.session.initialize()
        self.session.bind_model()
        self.session.start_output()
        self.addCleanup(self.session.close)
        self.captured = []
        self.session.writer.emit = self.captured.append

    def records(self) -> list:
        """Inspect decoded host events without adding an output backend."""
        return self.captured

    def test_progress_and_jsonl_split_diagnostics(self) -> None:
        """Feature: Step summary. Description: Multiple recorders. Expectation: One progress line and one JSON record."""
        self.config.report_to.extend(["console", "jsonl"])
        self.session.writer.close()
        self.session.writer = OutputWriter(self.config, 0, self.session.run_id)
        self.session.writer.emit = self.captured.append
        self.trainer.config.training.logging_steps = 1
        self.trainer.train_iters = 20
        self.trainer.step_env_metrics = {"training/total_loss": 2.5}
        self.config.local_loss = True
        self.config.local_grad_norm = True
        self.config.moe.enabled = True
        self.config.moe.sampler_steps = 1
        self.config.datasets.sampler_steps = 1
        self.config.optimizer.ns_norm = SamplingConfig(True, 1)
        self.model.add_module("other", torch.nn.Linear(1, 1, bias=False))
        self.session.bind_model()
        self.session.expert_recorder.register("<root>", 2, "cpu")
        callback = LoggingCallback(self.trainer)
        with self.assertLogs("hyper_parallel.trainer", level="INFO") as logs:
            self.session.begin_step(3)
            self.session.record_loss(torch.tensor(2.0), {"foundation_tokens": torch.tensor(1)})
            self.session.record_loss(torch.tensor(4.0), {"foundation_tokens": torch.tensor(3)})
            self.model[0].weight.sum().backward()
            self.model.other.weight.sum().backward()
            self.session.record_component("expert_load", self.model, {"counts": torch.tensor([3.0, 1.0])})
            self.session.record_component("dataset", None, {"batch": {
                "input_ids": torch.tensor([[1, 2, 3]]), "labels": torch.tensor([[1, 2, 3]]),
            }})
            for scale in (1, 2):
                self.session.record_component("ns_norm", None, {"values": torch.ones(2, 2, 2) * scale})
            self.session.end_step()
            state = TrainerState(global_step=3)
            callback.on_step_end(state, loss=2.5, loss_dict={}, grad_norm=1.0)
            callback.on_step_end(state, loss=2.5, loss_dict={}, grad_norm=1.0)
        self.assertEqual(len(logs.records), 1)
        message = logs.records[0].getMessage()
        self.assertIn("Loss 2.50000", message)
        self.assertNotIn("local_", message)
        self.session.close()
        path, = Path(self.config.output_dir).rglob("rank_0.jsonl")
        record = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(record["step"], 3)
        self.assertEqual(record["training"]["local_foundation_loss"], 3.5)
        self.assertAlmostEqual(record["training"]["local_grad_norm"]["0.weight"]["max"], 6 ** 0.5, places=5)
        self.assertEqual(record["moe"]["layers"]["<root>"]["max_vio"], 0.5)
        self.assertEqual(record["data"]["valid_tokens"], 2)
        self.assertEqual(record["optimizer"]["ns_norm_mean"], [2, 4])
        self.assertNotIn("micro", str(record))
        self.assertFalse(any(record["event"] == "local_micro_loss" for record in self.records()))
        self.assertEqual(sum(record["event"] == "train_step" for record in self.records()), 1)


    def test_gradient_hooks_sample_native_micro_norms_without_changing_gradients(self) -> None:
        """Real backward produces per-parameter micro mean/max, not accumulated-gradient norms."""
        self.config.local_grad_norm = r"0\.weight$"
        self.trainer.config.training.logging_steps = 2
        self.model.to(dtype=torch.bfloat16)
        self.session.bind_model()
        parameter = self.model[0].weight
        for step in (1, 2):
            parameter.grad = None
            self.session.begin_step(step)
            with patch("torch.linalg.vector_norm", wraps=torch.linalg.vector_norm) as norm:
                for scale in (1, -3):
                    (parameter.sum() * scale).backward()
                self.assertEqual(norm.call_count, 2 if step == 2 else 0)
                for call in norm.call_args_list:
                    self.assertEqual(call.args[0].dtype, torch.bfloat16)
                    self.assertNotIn("dtype", call.kwargs)
            self.session.end_step()
            torch.testing.assert_close(parameter.grad, torch.full_like(parameter, -2))
        records = [r for r in self.records() if r["event"] == "local_grad_norm"]
        self.assertEqual(len(records), 1)
        record = records[0]
        expected = torch.tensor([6**0.5, 3 * 6**0.5], dtype=torch.bfloat16)
        self.assertEqual(record["values"], [expected.mean().item(), expected.max().item()])
        self.assertEqual((record["parameter"], record["stage"]), ("0.weight", "pre_reduce"))
        self.assertEqual(set(record["metrics"]), {
            "training/local_grad_norm/0.weight/mean", "training/local_grad_norm/0.weight/max",
        })

    def test_parameter_selectors_and_migrated_hooks(self) -> None:
        """HSDP's actual migrator preserves selected hooks; stale generations are inactive."""
        self.model.append(torch.nn.Linear(2, 2))
        self.config.local_grad_norm = [r"0\.weight$", r"1\.bias$"]
        self.session.bind_model()
        original = self.model[0].weight
        migrator = ParameterHookMigrator()
        migrator._save_backward_hooks(original)  # pylint: disable=protected-access
        replacement = torch.nn.Parameter(original.detach().clone())
        migrator._migrate_backward_hooks(replacement)  # pylint: disable=protected-access
        migrator._migrate_backward_hooks(replacement)  # pylint: disable=protected-access
        self.session.begin_step(1)
        replacement.sum().backward()
        self.model[1].weight.sum().backward()
        self.model[1].bias.sum().backward()
        self.assertEqual(set(self.session.gradient_norms), {"0.weight", "1.bias"})
        self.assertEqual(len(self.session.gradient_norms["0.weight"]), 1)
        self.session.end_step()
        self.config.local_grad_norm = False
        self.session.bind_model()
        self.session.begin_step(2)
        replacement.sum().backward()
        self.assertFalse(self.session.gradient_norms)
        self.assertFalse(self.session.gradient_hooks)

    def test_jsonl_keeps_sampled_steps_between_progress_lines(self) -> None:
        """A non-reporting rank persists its sample once without an SDK or console event."""
        self.config.report_to = ["jsonl"]
        self.config.datasets.sampler_steps = 3
        self.trainer.config.training.logging_steps = 5
        self.trainer.world_size = 2
        session = MonitorSession(self.trainer)
        session.initialize()
        self.trainer.monitor = session
        self.trainer.step_env_metrics = {"training/total_loss": 1.0}
        callback = LoggingCallback(self.trainer)
        for step in (2, 3, 5):
            session.begin_step(step)
            session.end_step()
            state = TrainerState(global_step=step)
            callback.on_step_end(state, 1.0, {}, None)
            callback.on_step_end(state, 1.0, {}, None)
        session.close()
        path, = Path(self.config.output_dir).rglob("rank_0.jsonl")
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([item["step"] for item in records], [3, 5])
        self.assertIn("data", records[0])
        self.assertEqual(records[1]["training"]["total_loss"], 1.0)

    def test_summaries_make_one_host_copy_and_log_each_rank(self) -> None:
        """One packed copy serves step loss without a second progress line."""
        self.config.local_loss = True
        self.config.report_to = ["console"]
        original_cpu = torch.Tensor.cpu
        copies = []
        for rank in (0, 7):
            self.session.rank = rank
            self.session.begin_step(1)
            self.session.record_loss(torch.tensor(2.0), {"foundation_tokens": 1})
            self.session.record_loss(torch.tensor(4.0), {"foundation_tokens": 3})
            copies.clear()

            def copy_to_host(tensor):
                copies.append(tensor.numel())
                return original_cpu(tensor)

            with patch.object(torch.Tensor, "cpu", copy_to_host):
                self.session.end_step()
            self.assertEqual(copies, [2])
            self.assertEqual(self.records()[-1]["loss"], 3.5)
            with self.assertNoLogs("hyper_parallel.trainer.runtime.monitor.session", level="INFO"):
                self.session.log_step(TrainerState(global_step=1), {})
        self.assertFalse(self.session.pending)

    def test_group_creation_and_reuse(self) -> None:
        """A mesh split reports its local ranks and never recreates cached groups."""
        configure_timers(True)
        self.addCleanup(configure_timers, False)
        with patch.dict(_utils.EXISTING_COMM_GROUPS, clear=True), patch.object(
            _utils.dist, "get_rank", return_value=1
        ), patch.object(_utils.dist, "new_group") as create, self.assertLogs(
            "hyper_parallel.trainer.runtime.timers"
        ) as logs:
            _utils.split_group(split_ranks=[[0, 1], [2, 3]], timing_name="cp")
            for _ in range(2):
                _utils.split_group(split_ranks=[[0, 1], [2, 3]], timing_name="fsdp_shard")
        self.assertEqual(len(logs.output), 2)
        self.assertEqual(create.call_count, 2)
        self.assertIn("Created CP groups", logs.output[0])
        self.assertIn("ranks=[0, 1]", logs.output[0])
        self.assertIn("Reused FSDP_SHARD group", logs.output[1])

    def test_timing_follows_monitor_switch(self) -> None:
        """Monitor controls all host timing; disabling skips clock reads and logs."""
        for enabled in (False, True, False):
            with self.subTest(enabled=enabled):
                self.config.enabled = enabled
                timers = configure_timers(self.config.enabled)
                with patch("hyper_parallel.trainer.runtime.timers.time.perf_counter", side_effect=[10, 12]) as clock, \
                        patch("hyper_parallel.trainer.runtime.timers.logger.info") as log:
                    timers("model_build").start()
                    timers("model_build").stop()
                    if enabled:
                        self.assertEqual(clock.call_count, 2)
                        log.assert_called_once_with(
                            "timing: %s completed in %s (rank=%d step=%d)",
                            "Model build", "2.000s", timers.rank, 0,
                        )
                    else:
                        clock.assert_not_called()
                        log.assert_not_called()
        self.assertEqual(self.records(), [])

    def test_loss_weighting_cadence_mtp_and_gradient_invariance(self) -> None:
        """Unequal micro lengths weight foundation/MTP losses without changing gradients or cadence."""
        self.config.local_loss = True
        self.trainer.config.training.logging_steps = 2
        for step in (1, 2):
            self.session.begin_step(step)
            for foundation, mtp, count in ((2.0, 3.0, 2), (5.0, 9.0, 1)):
                losses = {"foundation_loss": torch.tensor(foundation, requires_grad=True),
                          "foundation_loss_mtp": torch.tensor(mtp, requires_grad=True)}
                self.session.record_loss(losses, {"foundation_tokens": torch.tensor(count)})
                for loss in losses.values():
                    loss.backward()
                    self.assertEqual(loss.grad.item(), 1.0)
            self.session.end_step()
        records = self.records()
        micros = [r for r in records if r["event"] == "local_micro_loss"]
        steps = {r["name"]: r for r in records if r["event"] == "local_step_loss"}
        self.assertFalse(micros)
        for name, expected in (("foundation_loss", 3.0), ("foundation_loss_mtp", 5.0)):
            self.assertEqual((steps[name]["loss"], steps[name]["tokens"], steps[name]["step"]), (expected, 3.0, 2))
        self.assertFalse(any(r.get("metric") == "local_loss" for r in records))


    def test_disabled_moe_skips_expert_registration_and_collection(self) -> None:
        """Disabled EP diagnostics must not impose recorder capacity on model startup."""
        self.trainer.model = torch.nn.Sequential(*[torch.nn.Linear(1, 1) for _ in range(64)])
        for module in self.trainer.model:
            module.monitor_expert_count = 1024
        self.assertFalse(self.config.moe.enabled)
        self.session.bind_model()
        self.session.begin_step(1)
        with patch("hyper_parallel.trainer.runtime.monitor.experts.dist.all_reduce") as collective:
            self.session.record_component(
                "expert_load", self.trainer.model[0], {"counts": torch.ones(1024)}
            )
            self.session.end_step()
        collective.assert_not_called()
        self.assertEqual(self.session.expert_recorder.specs, {})
        self.assertEqual(self.session.expert_recorder.counts, {})
        self.assertFalse(any(record["event"].startswith("expert_load") for record in self.records()))

    def test_moe_layers_filter_counters_collectives_and_outputs(self) -> None:
        """Selected global layer IDs bound buffers, collective payloads and summary scope."""
        layers = torch.nn.ModuleDict({str(index): torch.nn.Linear(2, 2) for index in (0, 5, 10, 17)})
        self.trainer.model = torch.nn.ModuleDict({"model": torch.nn.ModuleDict({"layers": layers})})
        for module in layers.values():
            module.monitor_expert_count = 2
        self.config.moe = replace(self.config.moe, enabled=True, sampler_steps=1, record_distribution=True)
        self.session.bind_model()
        self.assertEqual(len(self.session.expert_recorder.specs), 4)
        self.config.moe = replace(self.config.moe, layers=[10, 5])
        self.session.bind_model()
        self.session.begin_step(1)
        expected = ["model.layers.10", "model.layers.5"]
        self.assertEqual(list(self.session.expert_recorder.counts), expected)
        self.session.record_component("expert_load", layers["5"], {"counts": torch.tensor([3, 1])})
        self.session.record_component(
            "expert_routes", layers["10"], {"indices": torch.tensor([0, 1], dtype=torch.int32), "attempted": 2}
        )
        # Excluded layers must return before inspecting or allocating from source tensors.
        self.session.record_component("expert_load", layers["0"], {"counts": Mock()})
        self.session.record_component("expert_routes", layers["17"], {"indices": Mock(), "attempted": 8})
        self.trainer.mesh = SimpleNamespace(dp_cp_mesh=Mock())
        with patch("hyper_parallel.trainer.runtime.monitor.experts.dist") as distributed:
            self.session.end_step()
        distributed.all_reduce.assert_called_once()
        self.assertEqual(distributed.all_reduce.call_args.args[0].numel(), 8)
        records = self.records()
        for event in ("expert_load", "expert_load_local"):
            self.assertEqual([record["module"] for record in records if record["event"] == event], expected)
        summary = next(record for record in records if record["event"] == "expert_load_summary")
        self.assertEqual(summary["metrics"]["moe/max_vio"], 0.5)

    def test_moe_layers_without_local_match_report_unavailable(self) -> None:
        """A stage without selected layers has no buffers or collective and explains missing data."""
        self.model[0].monitor_expert_count = 2
        self.config.moe = replace(self.config.moe, enabled=True, sampler_steps=1, layers=[5])
        self.session.bind_model()
        self.session.begin_step(1)
        with patch("hyper_parallel.trainer.runtime.monitor.experts.dist.all_reduce") as collective:
            self.session.end_step()
        collective.assert_not_called()
        self.assertEqual(self.session.expert_recorder.specs, {})
        reasons = [record["reason"] for record in self.records()
                   if record.get("metric") == "expert_layer_selection"]
        self.assertTrue(any("cannot resolve layer index" in reason for reason in reasons))
        self.assertTrue(any("no selected instrumented" in reason for reason in reasons))

    def test_original_forward_only_with_checkpoint_recomputation(self) -> None:
        """Count repeated logical module calls, excluding both forms of backward recomputation."""
        self.config.moe = replace(self.config.moe, enabled=True, sampler_steps=1, record_distribution=True)
        owner = self.model[0]
        owner.monitor_expert_count = 4
        self.session.bind_model()
        base = importlib.import_module("hyper_parallel.trainer.base")
        self.trainer._callbacks = []  # pylint: disable=protected-access
        self.trainer.loss_fn = lambda **kwargs: kwargs["model_output"].sum()

        def forward(value: torch.Tensor) -> torch.Tensor:
            """Replay the same module's observation during checkpoint recomputation."""
            report_statistics("expert_load", owner, counts=torch.tensor([3, 1, 0, 0]))
            return value.square()

        for step, reentrant in enumerate((True, False), start=1):
            with self.subTest(use_reentrant=reentrant):
                self.session.begin_step(step)
                for _ in range(2):
                    source = torch.ones(2, requires_grad=True)
                    base.BaseTrainer.on_micro_step_begin(self.trainer, {})
                    result = sum(checkpoint(forward, source, use_reentrant=reentrant) for _ in range(2))
                    with (patch.object(base, "mean_global_loss", side_effect=lambda value, *_a, **_k:
                                       {"foundation_loss": value}), patch.object(base, "bind_aux_loss_scale")):
                        loss, _ = base.BaseTrainer.postforward(
                            self.trainer, result, None, current_token_counts={})
                    self.assertFalse(self.session.forward_active)
                    loss.backward()
                    torch.testing.assert_close(source.grad, torch.full_like(source, 4.0))
                self.session.end_step()
        records = [r for r in self.records() if r["event"] == "expert_load"]
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertEqual(record["counts"], [12, 4, 0, 0])
            self.assertEqual(record["summary"]["max_vio"], 2.0)

    def test_component_receivers_are_explicit_and_independent(self) -> None:
        """A missing receiver is a no-op; another owner's receiver is never borrowed."""
        first, second = Mock(), Mock()
        owner = SimpleNamespace(statistics_callback=first)
        other = SimpleNamespace(statistics_callback=second)
        report_statistics("dataset", owner, batch={})
        report_statistics("dataset", other, batch={})
        report_statistics("dataset", SimpleNamespace(), batch={})
        first.assert_called_once_with("dataset", owner, {"batch": {}})
        second.assert_called_once_with("dataset", other, {"batch": {}})


    def test_expert_records_preserve_local_counters_before_collective(self) -> None:
        """Local vectors remain unchanged when global counters are reduced in place."""
        self.config.moe = replace(self.config.moe, enabled=True, sampler_steps=1, record_distribution=True)
        self.session.expert_recorder.register("0", 2, "cpu")
        self.session.begin_step(3)
        self.session.expert_recorder.record("0", torch.tensor([3.0, 1.0]))
        self.trainer.mesh = SimpleNamespace(dp_cp_mesh=Mock())
        with patch("hyper_parallel.trainer.runtime.monitor.experts.dist.is_initialized", return_value=True), \
                patch("hyper_parallel.trainer.runtime.monitor.experts.dist.all_reduce",
                      side_effect=lambda tensor, **_: tensor.mul_(2)):
            self.session.end_step()
        local = next(r for r in self.records() if r["event"] == "expert_load_local")
        reduced = next(r for r in self.records() if r["event"] == "expert_load")
        self.assertEqual(local["values"], [3, 1])
        self.assertEqual(reduced["counts"], [6, 2])
        self.assertEqual(local["step"], 3)

    def test_ns_norm_is_pre_scale_and_does_not_retain_update(self) -> None:
        """Feature: Muon. Description: Batched NS matrices. Expectation: Frobenius norm per matrix."""
        self.config.optimizer.ns_norm = SamplingConfig(True, 1)
        self.session.begin_step(1)
        update = torch.tensor([[[3.0, 4.0]], [[0.0, 2.0]]])
        self.session.record_component("ns_norm", object(), {"values": update})
        update.zero_()
        self.session.end_step()
        record = next(r for r in self.records() if r["event"] == "ns_norm")
        self.assertEqual(record["values"], [5.0, 2.0])
        self.assertEqual(record["stage"], "post_ns_pre_scale")

    def test_native_ep_dispatch_preserves_counts_and_missing_observations(self) -> None:
        """Feature: Native EP. Description: Two dispatch paths. Expectation: Accepted and drop counts."""
        self.config.moe = replace(self.config.moe, enabled=True, sampler_steps=2, record_distribution=True)
        owner = self.model[0]
        owner.monitor_expert_count = 2
        owner.experts = SimpleNamespace(local_expert_count=2)
        self.session.bind_model()
        self.session.expert_recorder.register("not_executed", 2, "cpu")
        hidden = torch.ones(1, 2, 3)
        dispatch = SimpleNamespace(
            expert_indices=torch.tensor([[0], [0], [1]]),
            source_indices=torch.tensor([0, 0, 1]),
            expert_weights=torch.ones(3),
            dispatch_order=torch.arange(3),
            states=torch.ones(3, 3),
            send_counts=[3],
            receive_counts=[3],
            unpermute_indices=None,
            routing_weights=None,
        )
        router = Mock(return_value=(torch.tensor([[0, 1], [0, 1]]), torch.ones(2, 2)))
        group = Mock()
        group.size.return_value = 1
        with (
            patch.object(ep_experts.dist, "get_rank", return_value=0),
            patch.object(ep_experts, "_resolve_capacity_factor", return_value=None),
            patch.object(ep_experts, "_prepare_ep_dispatch", return_value=dispatch),
            patch.object(ep_experts, "_run_ep_local_experts", return_value=hidden),
            patch.object(ep_experts, "_aggregate_ep_outputs", return_value=hidden),
            patch.object(ep_experts, "ep_all_to_all_async", side_effect=lambda tensor, *_: tensor),
        ):
            for step in (1, 2):
                self.session.begin_step(step)
                self.session.forward_active = True
                ep_experts.ep_routed_forward(owner, hidden, router_fn=router, ep_group=group)
                ep_experts.ep_routed_dispatch(owner, hidden, router_fn=router, ep_group=group)
                self.session.end_step()
        loads = [r for r in self.records() if r["event"] == "expert_load"]
        self.assertEqual(len(loads), 1)
        self.assertEqual(loads[0]["step"], 2)
        self.assertEqual(loads[0]["counts"], [4, 2])
        self.assertEqual(loads[0]["summary"]["attempted_assignments"], 8)
        self.assertEqual(loads[0]["summary"]["dropped_assignments"], 2)
        self.assertTrue(any(r.get("module") == "not_executed" and r["event"] == "unavailable" for r in self.records()))

    def test_muon_native_and_transformed_batches_retain_parameter_identity(self) -> None:
        """Feature: NS ownership. Description: Real optimizer paths. Expectation: Pre-scale norm and name."""
        self.config.optimizer.ns_norm = SamplingConfig(True, 1)
        parameter = self.model[0].weight
        optimizer = Muon([parameter], lr=0.01, ns_steps=1)
        self.session.bind_optimizer(optimizer)
        optimizer.zeropower_fn = lambda value, **_: torch.ones_like(value)
        self.session.begin_step(1)
        for transform in (None, lambda *_: None):
            optimizer.ns_transform_fn = transform
            optimizer._compute_batched_ns_updates(  # pylint: disable=protected-access
                [parameter], {parameter: torch.ones_like(parameter)}, optimizer.param_groups[0], no_shard=True
            )
        self.session.end_step()
        records = [r for r in self.records() if r["event"] == "ns_norm"]
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertAlmostEqual(record["values"][0], 6**0.5, places=5)
            self.assertEqual(
                record["matrix_owners"],
                [
                    {"parameter": "0.weight", "transform_index": 0, "start": 0, "count": 1},
                ],
            )
        self.assertEqual(self.session.ns_tensor_names, {})

    def test_checkpoint_restores_monitor_identity_and_cumulative_counts(self) -> None:
        """Feature: Resume. Description: Real extra-state serialization. Expectation: Counts survive."""
        self.trainer.state = TrainerState(global_step=12)
        self.trainer.train_dataloader = None
        self.trainer.lr_scheduler = None
        meter = EnvironMeterCallback(self.trainer)
        self.trainer.environ_meter_callback = meter
        meter.load_state_dict({"consumed_tokens": 42, "consumed_samples": 6})
        callback = CheckpointerCallback.__new__(CheckpointerCallback)
        callback.trainer = self.trainer
        callback._restore_dataloader_state = True  # pylint: disable=protected-access
        with (
            patch("hyper_parallel.trainer.callbacks.checkpoint_callback.get_device_rng_state", return_value=None),
            patch("hyper_parallel.trainer.callbacks.checkpoint_callback.set_device_rng_state"),
        ):
            state = callback._collect_extra_state(self.trainer.state)  # pylint: disable=protected-access
            expected_meter = meter.state_dict()
            expected_id = self.session.run_id
            meter.load_state_dict({"consumed_tokens": 0, "consumed_samples": 0})
            self.session.load_state_dict({"run_id": "new-run"})
            callback._apply_extra_state(state)  # pylint: disable=protected-access
        self.assertEqual(meter.state_dict(), expected_meter)
        self.assertEqual(self.session.run_id, expected_id)
        self.assertEqual(self.session.step, 12)

    def test_jsonl_references_unchanged_details_and_preserves_dynamic_work(self) -> None:
        """Static details share one source step while dynamic values remain current."""
        self.config.report_to = ["jsonl"]
        writer = OutputWriter(self.config, 0, "details")
        for step, work in enumerate((12, 12, 16), 1):
            writer.write_step(step, 0, {"performance": {"flops_blocks": {"layer": work}},
                                        "optimizer": {"ns_norm_matrix_owners": [["weight"]]}})
        with self.assertLogs("hyper_parallel.trainer.runtime.monitor.output", level="WARNING"):
            writer.write_step(4, 0, {"training": {"total_loss": float("nan")}})
        writer.close()
        path, = writer.directory.rglob("rank_0.jsonl")
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(records[0]["performance"]["flops_blocks"], {"layer": 12})
        self.assertEqual(records[1]["performance"], {"flops_blocks_step": 1})
        self.assertEqual(records[2]["performance"]["flops_blocks"], {"layer": 16})
        self.assertEqual(records[2]["optimizer"], {"ns_norm_matrix_owners_step": 1})
        self.assertIsNone(records[3]["training"]["total_loss"])

    def test_flops_coverage_records_meter_results(self) -> None:
        """Feature: FLOPs detail. Description: Complete/missing blocks. Expectation: Preserve meter results."""
        self.session.record_flops({"linear": 1920.0}, ())
        self.session.record_flops({}, ("unknown_attention",))
        events = [record for record in self.records() if record["event"] == "flops_coverage"]
        self.assertTrue(events[0]["complete"])
        self.assertEqual(events[0]["blocks"], {"linear": 1920.0})
        self.assertFalse(events[1]["complete"])
        self.assertEqual(events[1]["missing_blocks"], ["unknown_attention"])

    def test_disabled_monitor_has_no_files_or_sampling(self) -> None:
        """Feature: Disabled monitor. Description: Execute lifecycle. Expectation: No output or work."""
        self.config.enabled = False
        session = MonitorSession(self.trainer)
        session.begin_step(1)
        session.record_loss(torch.tensor(2.0), {})
        session.close()
        self.assertIsNone(session.writer)
        self.assertFalse(session.in_step)
        self.assertEqual(session.end_step(), {})

    def test_resume_identity_is_validated_and_reused(self) -> None:
        """Feature: Resume. Description: Restore before sinks start. Expectation: Append same run."""
        session = MonitorSession(self.trainer)
        session.load_state_dict(self.session.state_dict())
        self.assertEqual(session.run_id, self.session.run_id)
        with self.assertRaises(ValueError):
            session.load_state_dict({"run_id": "../escape"})


class TestMonitorDataAndOutput(unittest.TestCase):
    """Check data contracts and SDK output."""

    def test_batch_statistics_and_packing_failures(self) -> None:
        """Feature: Data. Description: Masked targets and packed boundaries. Expectation: Exact counts."""
        config = replace(MonitorConfig().datasets, top_n_tokens=2)
        recorder = DatasetStatsRecorder(config)
        batch = {
            "input_ids": torch.tensor([[1, 2, 1, 3]]),
            "attention_mask": torch.ones(1, 4),
            "shift_labels": torch.tensor([[2, 9, 3, -100]]),
            "loss_mask": torch.tensor([[1, 1, 0, 1]]),
            "cu_seq_lens": torch.tensor([0, 2, 4]),
        }
        recorder.record(batch)
        snapshot = recorder.snapshot()
        self.assertEqual(snapshot["counts"]["valid_tokens"], 2)
        self.assertEqual(snapshot["top_tokens"][0], {"token_id": 1, "count": 2, "fraction": 0.5})
        self.assertEqual(snapshot["segment_lengths"]["mean"], 2.0)
        self.assertEqual(snapshot["packing_failures"], [])

    def test_packed_batches_use_existing_boundaries(self) -> None:
        """Valid document tails pass without extra metadata; malformed offsets report failures."""
        samples = [
            {"input_ids": torch.tensor([11, 12, 13]), "labels": torch.tensor([12, 13, 14])},
            {"input_ids": torch.tensor([21, 22, 23]), "labels": torch.tensor([22, 23, 24])},
        ]
        cases = [(count, alignment, fixed, None) for count, alignment, fixed in
                 ((1, 1, None), (1, 2, None), (2, 2, None), (2, 2, 8))]
        corruptions = {
            "offset_order": ("cu_seq_lens", 1, 0),
            "offset_coverage": ("cu_seq_lens", -1, 7),
        }
        cases.extend((2, 2, 8, failure) for failure in corruptions)
        for count, alignment, fixed, failure in cases:
            with self.subTest(documents=count, alignment=alignment, fixed=fixed, failure=failure):
                batch = dict(TextPackingCollator(alignment, fixed)(samples[:count]))
                if failure:
                    field, index, value = corruptions[failure]
                    batch[field][index] = value
                batch["shift_labels"] = batch["labels"]
                recorder = DatasetStatsRecorder(MonitorConfig().datasets)
                recorder.record(batch)
                snapshot = recorder.snapshot()
                self.assertEqual(snapshot["packing_failures"], [failure] if failure else [])
                if failure:
                    continue
                self.assertNotIn("unavailable", snapshot)
                self.assertNotIn("padding_fraction", snapshot)
                self.assertEqual(snapshot["counts"]["valid_tokens"], count * 3)
                self.assertNotIn("packing_metadata", batch)
                if alignment == 2:
                    sharder = CPBatchSharder(SimpleNamespace(cp_world_size=2, cp_rank=0))
                    local = sharder.shard(batch)
                    self.assertEqual(set(local), {"input_ids", "labels", "shift_labels"})
                    torch.testing.assert_close(local["shift_labels"], batch["shift_labels"].chunk(2, dim=1)[0])

    def test_packed_rows_only_check_boundaries(self) -> None:
        """Position IDs and padding targets do not participate in packing boundary checks."""
        samples = [
            {"input_ids": torch.tensor([11, 12, 13]), "labels": torch.tensor([12, 13, 14]),
             "cu_seq_lens": torch.tensor([0, 1, 3])},
            {"input_ids": torch.tensor([21, 22]), "labels": torch.tensor([22, 23]),
             "cu_seq_lens": torch.tensor([0, 2])},
        ]
        for corrupted_row in (None, 0, 1):
            with self.subTest(corrupted_row=corrupted_row):
                batch = dict(TextPackingCollator(pad_to_length=4)(samples))
                batch["attention_mask"] = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
                batch["position_ids"] = torch.full((2, 4), 99)
                self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 1, 3, 4, 6, 8])
                if corrupted_row is not None:
                    batch["labels"][corrupted_row, -1] = 99
                batch["shift_labels"] = batch["labels"]
                recorder = DatasetStatsRecorder(MonitorConfig().datasets)
                recorder.record(batch)
                snapshot = recorder.snapshot()
                self.assertEqual(snapshot["packing_failures"], [])
                self.assertEqual(snapshot["padding_fraction"], 3 / 8)
                self.assertNotIn("unavailable", snapshot)

    def test_step_top_tokens_merge_before_selecting_topn(self) -> None:
        """Feature: Top tokens. Description: Micro winners differ. Expectation: Exact step winner."""
        recorder = DatasetStatsRecorder(replace(MonitorConfig().datasets, top_n_tokens=1))
        for ids in ([1, 1, 1, 9, 9], [2, 2, 2, 9, 9]):
            recorder.record({"input_ids": torch.tensor([ids])})
        self.assertEqual(recorder.snapshot()["top_tokens"][0]["token_id"], 9)
        self.assertEqual(recorder.snapshot()["top_tokens"][0]["count"], 4)



    def test_invalid_sampling_configuration_is_rejected(self) -> None:
        """Feature: YAML boundary. Description: Invalid cadence. Expectation: Clear rejection."""
        for cadence in (0, -1, True, 1.5):
            with self.subTest(cadence=cadence), self.assertRaises(ValueError):
                SamplingConfig(sampler_steps=cadence)

    def test_block_flops_composition_and_duplicate_ownership(self) -> None:
        """Feature: FLOPs. Description: Linear and attention blocks. Expectation: Recomputable formula."""
        estimator = BlockFlopsEstimator(
            [FlopsBlock("q", "linear", 4, 8), FlopsBlock("attn", "attention", heads=2, head_dim=4)]
        )
        self.assertEqual(estimator.estimate(10, 100), {"q": 1920, "attn": 4800})
        with self.assertRaises(ValueError):
            BlockFlopsEstimator([FlopsBlock("same", "linear", 4, 8)] * 2)

    def test_sdk_output_uses_last_rank_or_explicit_single_rank(self) -> None:
        """Only the designated rank opens both SDKs and delivers loss metrics."""
        for configured, selected in ((None, 7), (0, 0)):
            config = MonitorConfig(report_to=["wandb", "tensorboard"], report_rank=configured)
            for rank in (0, 7):
                with self.subTest(configured=configured, rank=rank):
                    run, tensorboard = Mock(), Mock()
                    with patch.object(OutputWriter, "_open_sinks", return_value=(Mock(), run, tensorboard)) as open_sdk:
                        writer = OutputWriter(config, rank, "rank-test", world_size=8)
                    writer.emit({"event": "train_step", "step": 1, "metrics": {"training/total_loss": 2.5}})
                    self.assertEqual(open_sdk.call_count, int(rank == selected))
                    self.assertEqual(run.log.call_count, int(rank == selected))
                    self.assertEqual(tensorboard.add_scalar.call_count, int(rank == selected))
                    self.assertFalse(writer.directory.exists())
                    writer.close()
        with self.assertRaisesRegex(ValueError, "world_size"):
            OutputWriter(MonitorConfig(report_rank=8), 0, "invalid", world_size=8)

    def test_optional_wandb_preserves_native_scalars_and_tables(self) -> None:
        """Feature: W&B adapter. Description: Mock SDK. Expectation: One run, native data, finish."""
        run = Mock()
        sdk = SimpleNamespace(init=Mock(return_value=run), Table=Mock(side_effect=lambda **values: values))
        with tempfile.TemporaryDirectory() as directory:
            config = MonitorConfig(report_to=["wandb"], output_dir=directory)
            with patch("hyper_parallel.trainer.runtime.monitor.output.importlib.import_module", return_value=sdk):
                writer = OutputWriter(config, 0, "resume-id")
                writer.emit({"event": "train_step", "step": 7, "metrics": {"training/total_loss": 2.5}})
                run.log.assert_called_once_with({"global_step": 7, "training/total_loss": 2.5})
                writer.emit(
                    {"event": "datasets", "step": 7, "top_tokens": [{"token_id": 3, "count": 4, "fraction": 0.5}]}
                )
                writer.emit({"event": "flops_coverage", "step": 7, "blocks": {"q": 123}, "complete": True})
                writer.emit({"event": "expert_load", "step": 7, "module": "layer.0", "counts": [20, 10],
                             "scope": "dp_cp_and_sequence_tp",
                             "metrics": {"moe/max_vio": 1 / 3}})
                writer.emit({"event": "expert_load_local", "step": 7, "module": "layer.0", "values": [2, 1],
                             "scope": "rank"})
                writer.close()
            sdk.init.assert_called_once()
            self.assertEqual(sdk.init.call_args.kwargs["id"], "resume-id")
            self.assertEqual(sdk.init.call_args.kwargs["resume"], "allow")
            run.log.assert_any_call({"global_step": 7, "training/total_loss": 2.5})
            self.assertEqual(run.log.call_count, 4)
            self.assertEqual(sdk.Table.call_count, 3)
            table_call = run.log.call_args_list[1].args[0]
            self.assertEqual(table_call["data/top_tokens_rank_0"]["data"], [[7, 3, 4, 0.5]])
            self.assertEqual(table_call["global_step"], 7)
            expert_call = run.log.call_args_list[2].args[0]
            self.assertEqual(expert_call["moe/distribution_rank_0"]["columns"],
                             ["step", "scope", "module", "expert_id", "assignments"])
            self.assertEqual(expert_call["moe/distribution_rank_0"]["data"],
                             [[7, "dp_cp_and_sequence_tp", "layer.0", 0, 20],
                              [7, "dp_cp_and_sequence_tp", "layer.0", 1, 10]])
            self.assertEqual(expert_call["moe/max_vio/rank_0/layer.0"], 1 / 3)
            self.assertEqual(expert_call["global_step"], 7)
            local_call = run.log.call_args_list[3].args[0]
            self.assertNotIn("moe/distribution_rank_0", local_call)
            self.assertEqual(local_call["moe/local_distribution_rank_0"]["data"],
                             [[7, "rank", "layer.0", 0, 2], [7, "rank", "layer.0", 1, 1]])
            self.assertEqual(local_call["global_step"], 7)
            run.finish.assert_called_once()

    def test_packing_missing_and_empty_batches_are_not_success(self) -> None:
        """Missing boundaries skip checks silently; malformed existing boundaries still report failures."""
        recorder = DatasetStatsRecorder(MonitorConfig().datasets)
        recorder.record({"input_ids": torch.empty(1, 0, dtype=torch.int64)})
        snapshot = recorder.snapshot()
        self.assertNotIn("unavailable", snapshot)
        self.assertNotIn("padding_fraction", snapshot)
        self.assertNotIn("packing_checks", snapshot["counts"])
        recorder.reset()
        recorder.record(
            {"input_ids": torch.empty(0, 4, dtype=torch.int64), "labels": torch.empty(0, 4, dtype=torch.int64)}
        )
        self.assertEqual(recorder.snapshot()["counts"]["valid_tokens"], 0)
        recorder.reset()
        recorder.record({"input_ids": torch.ones(1, 4, dtype=torch.int64), "cu_seq_lens": torch.tensor([0.0, 4.0])})
        self.assertIn("offset_dtype", recorder.snapshot()["packing_failures"])
        self.assertEqual(snapshot["top_tokens"], [])

    def test_direct_output_isolates_sink_failure(self) -> None:
        """Feature: Optional output delivery.

        Description: Make W&B writes and shutdown fail while TensorBoard stays healthy.
        Expectation: TensorBoard writes immediately and errors log once.
        """
        run, tensorboard = Mock(), Mock()
        run.log.side_effect = OSError("unwritable artifact directory")
        run.finish.side_effect = OSError("sink shutdown failure")
        with tempfile.TemporaryDirectory() as directory:
            config = MonitorConfig(output_dir=directory, report_to=["wandb", "tensorboard"])
            with patch.object(OutputWriter, "_open_sinks", return_value=(Mock(), run, tensorboard)), \
                    patch("hyper_parallel.trainer.runtime.monitor.output.logger") as log:
                writer = OutputWriter(config, 0, "burst")
                writer.emit({"event": "train_step", "step": 1, "metrics": {"training/total_loss": 2.5}})
                tensorboard.add_scalar.assert_called_once_with("training/total_loss", 2.5, 1)
                writer.close()
                writer.close()
                run.finish.assert_called_once()
                tensorboard.close.assert_called_once()
                log.warning.assert_called_once()
