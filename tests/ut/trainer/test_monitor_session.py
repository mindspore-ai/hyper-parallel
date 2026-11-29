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

from collections.abc import Callable
from concurrent.futures import Future
from contextlib import ExitStack
import json
import importlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.utils.checkpoint import checkpoint

from hyper_parallel.trainer.runtime.monitor.interface import report_statistics
from hyper_parallel.trainer.runtime.timers import Timers, get_timers
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.utils import clip_grad_norm_
from hyper_parallel.data.batching.build_collate_fn import TextPackingCollator
from hyper_parallel.data.parallel.batch_parallel import CPBatchSharder
from hyper_parallel.distributed.expert_parallel import experts as ep_experts
from hyper_parallel.trainer.callbacks.checkpoint_callback import CheckpointerCallback
from hyper_parallel.trainer.callbacks.environ_meter_callback import EnvironMeterCallback
from hyper_parallel.trainer.callbacks.logging_callback import LoggingCallback
from hyper_parallel.trainer.config.monitor import MonitorConfig, SamplingConfig
from hyper_parallel.trainer.runtime.monitor.datasets import DatasetStatsRecorder
from hyper_parallel.trainer.runtime.monitor.flops import BlockFlopsEstimator, FlopsBlock
from hyper_parallel.trainer.runtime.monitor.output import OutputWriter, json_value
from hyper_parallel.trainer.runtime.monitor.session import MonitorSession
from hyper_parallel.trainer.runtime.monitor.detach import SummaryTransfer
from hyper_parallel.trainer.state import TrainerState


class TestMonitorSession(unittest.TestCase):
    """Exercise sampling without modifying the numerical training path."""

    def setUp(self) -> None:
        """Allocate isolated output and a CPU-only trainer fixture."""
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("hyper_parallel.trainer.runtime.timers._TIMERS", Timers(enabled=True)))
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        self.config = MonitorConfig(sinks=["jsonl"], output_dir=directory)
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

    def records(self) -> list:
        """Read parseable durable records before shutdown."""
        path = self.session.writer.directory / "rank_0.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_console_combines_all_diagnostics_after_progress(self) -> None:
        """Feature: Step summary. Description: Multiple recorders. Expectation: One diagnostic line."""
        self.config.sinks.append("console")
        self.trainer.config.training.logging_steps = 1
        self.trainer.train_iters = 20
        self.trainer.step_env_metrics = {"training/total_loss": 2.5}
        self.config.local_loss = True
        self.config.local_grad_norm = True
        self.config.moe.enabled = True
        self.config.moe.sampler_steps = 1
        self.config.datasets.sampler_steps = 1
        self.config.optimizer.ns_norm = SamplingConfig(True, 1)
        self.session.expert_recorder.register("<root>", 2, "cpu")
        callback = LoggingCallback(self.trainer)
        with self.assertLogs("hyper_parallel.trainer", level="INFO") as logs:
            self.session.begin_step(3)
            self.session.record_loss(torch.tensor(2.0), {"foundation_tokens": torch.tensor(1)})
            self.session.record_loss(torch.tensor(4.0), {"foundation_tokens": torch.tensor(3)})
            self.model[0].weight.grad = torch.ones_like(self.model[0].weight)
            self.session.record_gradients()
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
        self.assertEqual(len(logs.records), 2)
        self.assertTrue(logs.records[0].getMessage().startswith("Training:"))
        message = logs.records[1].getMessage()
        self.assertTrue(message.startswith("training metrics: step=3 rank=0 "))
        for field in ("training/local_foundation_loss=3.5", "training/local_grad_norm=2.44949",
                      "moe/<root>/max_vio=0.5", "data/local/valid_tokens=2",
                      "optimizer/ns_norm_mean/call_0=2", "optimizer/ns_norm_mean/call_1=4"):
            self.assertIn(field, message)
        for detail in ("\n", "\r", "top_tokens", "histogram", "micro_step", "training/total_loss"):
            self.assertNotIn(detail, message)
        self.assertFalse(self.session.console_steps)
        self.assertEqual(sum(record["event"] == "local_micro_loss" for record in self.records()), 2)
        self.assertEqual(sum(record["event"] == "train_step" for record in self.records()), 1)

    def test_console_waits_for_late_summaries_and_drains_at_close(self) -> None:
        """Feature: Async summary. Description: Late copies across steps. Expectation: Original step once."""
        self.config.sinks.append("console")
        self.trainer.config.training.logging_steps = 1
        self.config.local_loss = True
        event = Mock()
        event.query.return_value = False

        def defer(values: torch.Tensor, consume: Callable[[list], None]) -> bool:
            """Keep a copied summary pending until the simulated completion event is ready."""
            snapshot = values.detach().clone()
            self.session.transfer.pending.append((event, snapshot, snapshot, consume))
            return True

        with (
            patch.object(self.session.transfer, "submit", side_effect=defer),
            patch("hyper_parallel.trainer.runtime.monitor.session.logger.info") as log,
        ):
            for step in (1, 2):
                self.session.begin_step(step)
                self.session.record_loss(torch.tensor(float(step)), {"foundation_tokens": torch.tensor(2)})
                self.session.end_step()
                self.session.log_step(TrainerState(global_step=step), {})
            log.assert_not_called()
            event.synchronize.assert_not_called()
            # Deliver only the two submissions (micro + step) belonging to step one.
            event.query.side_effect = [True, True, False]
            self.session.transfer.poll()
            log.assert_called_once()
            self.assertIn("step=1 rank=0 training/local_foundation_loss=1", log.call_args.args[1])
            self.assertEqual(set(self.session.console_steps), {2})
            self.session.close()
            self.session.close()
            self.assertEqual(log.call_count, 2)
            self.assertIn("step=2 rank=0 training/local_foundation_loss=2", log.call_args.args[1])
        self.assertFalse(self.session.console_steps)

    def test_console_summary_obeys_rank_sink_and_external_cadence(self) -> None:
        """Feature: Console gating. Description: Rank/sink/cadence. Expectation: No extra lines or buffers."""
        self.config.local_loss = True
        cases = ((False, 0, 1, 1), (True, 1, 1, 1), (True, 0, 0, 1), (True, 0, 2, 1), (True, 0, 2, 2))
        for console, rank, cadence, step in cases:
            with self.subTest(console=console, rank=rank, cadence=cadence, step=step):
                self.config.sinks = ["jsonl", "console"] if console else ["jsonl"]
                self.session.rank = rank
                self.session.writer.rank = rank
                self.trainer.config.training.logging_steps = cadence
                with patch("hyper_parallel.trainer.runtime.monitor.session.logger.info") as log:
                    self.session.begin_step(step)
                    self.session.record_loss(torch.tensor(2.0), {"foundation_tokens": torch.tensor(1)})
                    self.session.end_step()
                    self.session.log_step(TrainerState(global_step=step), {})
                self.assertEqual(log.call_count, int(console and rank == 0 and cadence > 0 and step % cadence == 0))
                self.assertFalse(self.session.console_steps)

    def test_local_metrics_keep_global_rank_and_step_identity(self) -> None:
        """Ranks sharing local rank zero keep distinct JSONL records and one rank-zero console line."""
        self.config.local_loss = True
        self.config.local_grad_norm = True
        self.config.sinks.append("console")
        self.trainer.config.training.logging_steps = 2
        with patch("hyper_parallel.trainer.runtime.monitor.session.logger.info") as log:
            for rank in (0, 8):
                trainer = SimpleNamespace(**vars(self.trainer))
                trainer.global_rank, trainer.local_rank = rank, 0
                session = MonitorSession(trainer)
                self.addCleanup(session.close)
                session.initialize()
                session.run_id = "rank-identity"
                session.bind_model()
                session.start_output()
                for step in (1, 2):
                    session.begin_step(step)
                    session.record_loss(torch.tensor(float(rank + 2)), {"foundation_tokens": torch.tensor(3)})
                    self.model[0].weight.grad = torch.full_like(self.model[0].weight, rank + 1)
                    session.record_gradients()
                    session.end_step()
                    if step == 2:
                        session.log_step(TrainerState(global_step=step), {})
                session.close()
                path = session.writer.directory / f"rank_{rank}.jsonl"
                records = [json.loads(line) for line in path.read_text().splitlines()]
                local = [record for record in records
                         if record["event"] in ("local_micro_loss", "local_step_loss", "local_grad_norm")]
                self.assertEqual(len(local), 3)
                self.assertTrue(all(record["rank"] == rank and record["step"] == 2 for record in local))
                self.assertEqual(local[0]["micro_step"], 0)
                loss = next(record for record in local if record["event"] == "local_step_loss")
                self.assertEqual(loss["loss"], rank + 2)
                self.assertEqual(OutputWriter._scalars(loss),
                                 {f"training/local_foundation_loss/rank_{rank}/all": rank + 2})
            log.assert_called_once()
            self.assertIn("step=2 rank=0", log.call_args.args[1])
            self.assertIn("training/local_foundation_loss=2", log.call_args.args[1])
            self.assertIn("training/local_grad_norm=", log.call_args.args[1])

    def test_console_reports_dropped_summaries_without_reusing_values(self) -> None:
        """Feature: Backpressure. Description: Rejected copy then disabled recorder. Expectation: No stale value."""
        self.config.sinks.append("console")
        self.trainer.config.training.logging_steps = 1
        self.config.local_grad_norm = True
        self.model[0].weight.grad = torch.ones_like(self.model[0].weight)
        with (
            patch.object(self.session.transfer, "submit", return_value=False),
            patch("hyper_parallel.trainer.runtime.monitor.session.logger.info") as log,
        ):
            for step in (2, 3):
                self.config.local_grad_norm = step == 2
                self.session.begin_step(step)
                self.session.record_gradients()
                self.session.end_step()
                self.session.log_step(TrainerState(global_step=step), {})
            self.assertEqual(log.call_count, 2)
            self.assertIn("monitor/dropped_summaries=1", log.call_args_list[0].args[1])
            self.assertEqual(log.call_args_list[1].args[1], "step=3 rank=0 status=no_collected_metrics")
            self.assertFalse(self.session.console_steps)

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
        self.assertEqual([r["step"] for r in micros], [2, 2, 2, 2])
        self.assertEqual([r["values"] for r in micros], [[2, 2], [3, 2], [5, 1], [9, 1]])
        for name, expected in (("foundation_loss", 3.0), ("foundation_loss_mtp", 5.0)):
            self.assertEqual((steps[name]["loss"], steps[name]["tokens"], steps[name]["step"]), (expected, 3.0, 2))
        self.assertFalse(any(r.get("metric") == "local_loss" for r in records))

    def test_gradient_main_grad_across_modules(self) -> None:
        """Feature: Local norm. Description: Prefer main_grad. Expectation: No mutation or collective."""
        self.config.local_grad_norm = True
        self.model.append(torch.nn.Linear(2, 2, bias=False))
        self.session.bind_model()
        parameter = self.model[0].weight
        parameter.grad = torch.ones_like(parameter)
        parameter.main_grad = torch.full_like(parameter, 2.0)
        self.model[1].weight.grad = torch.full_like(self.model[1].weight, 3.0)
        self.session.begin_step(1)
        with patch("torch.distributed.all_reduce") as collective:
            self.session.record_gradients()
        collective.assert_not_called()
        records = [r for r in self.records() if r["event"] == "local_grad_norm"]
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["rank"], 0)
        self.assertEqual(record["scope"], "rank")
        self.assertNotIn("module", record)
        self.assertEqual(record["parameter_count"], 2)
        self.assertAlmostEqual(record["values"][0], 60**0.5, places=5)
        torch.testing.assert_close(parameter.grad, torch.ones_like(parameter))
        torch.testing.assert_close(parameter.main_grad, torch.full_like(parameter, 2.0))
        torch.testing.assert_close(self.model[1].weight.grad, torch.full_like(self.model[1].weight, 3.0))
        with patch("torch.distributed.all_reduce") as collective:
            total = clip_grad_norm_(self.model, 1.0, gradient_callback=self.session.record_gradients)
        collective.assert_not_called()
        record = [r for r in self.records() if r["event"] == "local_grad_norm"][-1]
        self.assertAlmostEqual(record["values"][0], 60**0.5, places=5)
        self.assertAlmostEqual(float(total), 60**0.5, places=5)
        scale = 1.0 / (60**0.5 + 1e-6)
        torch.testing.assert_close(parameter.main_grad, torch.full_like(parameter, 2.0 * scale))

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
        self.trainer._callbacks = []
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

    def test_named_timers_accumulate_without_controlling_collection(self) -> None:
        """Sum repeated micro intervals and keep observations independent of timing."""
        timers = get_timers()
        for timing in (True, False):
            with self.subTest(timing=timing):
                timers.enabled = timing
                timers.begin_step(1)
                self.session.begin_step(1)
                with (patch("hyper_parallel.trainer.runtime.timers.time.perf_counter",
                            side_effect=[10.0, 11.0, 13.0, 15.0, 20.0, 23.0]) as clock,
                      patch.object(self.session, "record_component") as record):
                    timers("forward").start()
                    self.model.statistics_callback = record
                    get_timers()("component").start()
                    report_statistics("expert_load", self.model)
                    get_timers()("component").stop()
                    timers("forward").stop()
                    timers("forward").start()
                    report_statistics("expert_load", self.model[0])
                    timers("forward").stop()
                record.assert_called_once_with("expert_load", self.model, {})
                self.assertEqual(dict(timers.durations), {"component": 2.0, "forward": 8.0} if timing else {})
                if not timing:
                    clock.assert_not_called()
                metrics = timers.end_step()
                self.assertEqual(metrics.get("timing/host/forward"), 8.0 if timing else None)
                self.assertNotIn("timing/host/forward", self.session.end_step())
                timers.begin_step(2)
                self.assertFalse(timers.durations)
                timers.end_step()

    def test_interrupted_timer_is_discarded_before_next_step(self) -> None:
        """Propagate the training error and discard its unfinished timing on retry."""
        timers = get_timers()
        with (patch("hyper_parallel.trainer.runtime.timers.time.perf_counter",
                    side_effect=[1.0, 4.0, 7.0, 9.0, 11.0]),
              patch("hyper_parallel.trainer.runtime.timers.logger.info") as log):
            timers.begin_step(1)
            with self.assertRaisesRegex(ValueError, "forward failed"):
                timers("forward").start()
                raise ValueError("forward failed")
            self.assertFalse(timers.durations)
            timers.begin_step(2)
            timers("forward").start()
            timers("forward").stop()
            with self.assertRaisesRegex(RuntimeError, "was not started"):
                timers("forward").stop()
            self.assertEqual(timers.end_step()["timing/host/forward"], 3.0)
            timers("checkpoint_save").start()
            timers("checkpoint_save").stop()
        self.assertEqual(log.call_args.args[1:], (timers.rank, 2, "checkpoint_save", 2.0, "ok"))
        self.assertFalse(any(r["event"] == "timing" for r in self.records()))

    def test_delayed_expert_records_keep_source_step_and_zero_load(self) -> None:
        """Decode ready summaries after another step without changing rank scope or zero counts."""
        self.config.moe = replace(self.config.moe, enabled=True, sampler_steps=1, record_distribution=True)
        self.session.expert_recorder.register("0", 2, "cpu")
        self.session.expert_recorder.register("missing", 2, "cpu")
        self.session.begin_step(3)
        self.session.expert_recorder.record("0", torch.zeros(2))
        pending = []
        with patch.object(self.session.transfer, "submit", side_effect=lambda tensor, consume: pending.append(
                (tensor.tolist(), consume))):
            self.session.end_step()
        self.session.begin_step(4)
        for values, consume in pending:
            consume(values)
        records = [r for r in self.records() if r.get("module") in ("0", "missing")]
        self.assertEqual(len(records), 4)
        self.assertTrue(all(record["step"] == 3 for record in records))
        local = next(record for record in records if record["event"] == "expert_load_local")
        self.assertEqual(local["scope"], "rank")
        self.assertEqual(local["values"], [0, 0])
        global_load = next(record for record in records if record["event"] == "expert_load")
        self.assertEqual(global_load["scope"], "dp_cp_and_sequence_tp")
        self.assertEqual(global_load["counts"], [0, 0])
        self.assertEqual(global_load["summary"]["empty_expert_fraction"], 1)
        self.assertIsNone(global_load["summary"]["max_vio"])
        self.assertEqual(sum(record["event"] == "unavailable" for record in records), 2)

    def test_ns_norm_is_pre_scale_and_does_not_retain_update(self) -> None:
        """Feature: Muon. Description: Batched NS matrices. Expectation: Frobenius norm per matrix."""
        self.config.optimizer.ns_norm = SamplingConfig(True, 1)
        self.session.begin_step(1)
        update = torch.tensor([[[3.0, 4.0]], [[0.0, 2.0]]])
        self.session.record_component("ns_norm", object(), {"values": update})
        update.zero_()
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

    def test_flops_coverage_records_meter_results(self) -> None:
        """Feature: FLOPs detail. Description: Complete/missing blocks. Expectation: Preserve meter results."""
        self.session.record_flops({"linear": 1920.0}, ())
        self.session.record_flops({}, ("unknown_attention",))
        events = [record for record in self.records() if record["event"] == "flops_coverage"]
        self.assertTrue(events[0]["complete"])
        self.assertEqual(events[0]["blocks"], {"linear": 1920.0})
        self.assertFalse(events[1]["complete"])
        self.assertEqual(events[1]["missing_blocks"], ["unknown_attention"])

    def test_async_checkpoint_timing_keeps_original_step(self) -> None:
        """Log future completion at the submission step without a MonitorSession receiver."""
        timers = get_timers()
        for outcome in ("ok", "failed", "cancelled"):
            with self.subTest(outcome=outcome):
                with patch("hyper_parallel.trainer.runtime.timers.time.perf_counter", return_value=10.0):
                    callback = timers.completion("checkpoint_persist", step=3)
                future = Future()
                future.add_done_callback(callback)
                timers.begin_step(8)
                with (patch("hyper_parallel.trainer.runtime.timers.time.perf_counter", return_value=12.0),
                      patch("hyper_parallel.trainer.runtime.timers.logger.info") as log):
                    if outcome == "cancelled":
                        future.cancel()
                    elif outcome == "failed":
                        future.set_exception(ValueError("save failed"))
                    else:
                        future.set_result(None)
                self.assertEqual(log.call_args.args[1:], (timers.rank, 3, "checkpoint_persist", 2.0, outcome))
        self.assertFalse(any(r["event"] == "timing" for r in self.records()))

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
    """Check data contracts, asynchronous readiness, and sink serialization."""

    def test_batch_statistics_and_packing_failures(self) -> None:
        """Feature: Data. Description: Masked targets and packed resets. Expectation: Exact counts."""
        config = replace(MonitorConfig().datasets, top_n_tokens=2)
        recorder = DatasetStatsRecorder(config)
        batch = {
            "input_ids": torch.tensor([[1, 2, 1, 3]]),
            "attention_mask": torch.ones(1, 4),
            "shift_labels": torch.tensor([[2, 9, 3, -100]]),
            "loss_mask": torch.tensor([[1, 1, 0, 1]]),
            "cu_seq_lens": torch.tensor([0, 2, 4]),
            "position_ids": torch.tensor([[0, 1, 0, 1]]),
            "packing_policy": "isolated",
            "packing_metadata": {
                "document_ends": torch.tensor([2, 4]),
                "document_end_labels": torch.tensor([-100, -100]),
            },
        }
        recorder.record(batch)
        snapshot = recorder.snapshot()
        self.assertEqual(snapshot["counts"]["valid_tokens"], 2)
        self.assertEqual(snapshot["top_tokens"][0], {"token_id": 1, "count": 2, "fraction": 0.5})
        self.assertEqual(snapshot["segment_lengths"]["mean"], 2.0)
        self.assertIn("boundary_target_mismatch", snapshot["packing_failures"])
        self.assertNotIn("position_reset", snapshot["packing_failures"])

    def test_packed_source_targets_and_corrupted_boundaries(self) -> None:
        """Valid EOS/padding boundaries pass; corrupt targets and offsets report their precise failure."""
        samples = [
            {"input_ids": torch.tensor([11, 12, 13]), "labels": torch.tensor([12, 13, 14])},
            {"input_ids": torch.tensor([21, 22, 23]), "labels": torch.tensor([22, 23, 24])},
        ]
        cases = [(count, alignment, fixed, None) for count, alignment, fixed in
                 ((1, 1, None), (1, 2, None), (2, 2, None), (2, 2, 8))]
        corruptions = {
            "boundary_target_mismatch": ("labels", (0, 2), 21),
            "padding_target": ("labels", (0, 6), 99),
            "packing_document_boundaries": ("cu_seq_lens", 1, 2),
        }
        cases.extend((2, 2, 8, failure) for failure in corruptions)
        for count, alignment, fixed, failure in cases:
            with self.subTest(documents=count, alignment=alignment, fixed=fixed, failure=failure):
                batch = dict(TextPackingCollator(alignment, fixed)(samples[:count]))
                if failure:
                    field, index, value = corruptions[failure]
                    batch[field][index] = value
                batch.update(shift_labels=batch["labels"], packing_policy="isolated")
                recorder = DatasetStatsRecorder(MonitorConfig().datasets)
                recorder.record(batch)
                snapshot = recorder.snapshot()
                self.assertEqual(snapshot["packing_failures"], [failure] if failure else [])
                if failure:
                    continue
                self.assertNotIn("packing_target_provenance", snapshot["unavailable"])
                self.assertEqual(snapshot["counts"]["valid_tokens"], count * 3)
                metadata = batch["packing_metadata"]
                self.assertEqual(metadata["document_ends"].tolist(), [3, 6][:count])
                self.assertEqual(metadata["document_end_labels"].tolist(), [14, 24][:count])
                if alignment == 2:
                    sharder = CPBatchSharder(SimpleNamespace(cp_world_size=2, cp_rank=0))
                    self.assertEqual(set(sharder.shard(batch)), {"input_ids", "labels"})

    def test_packed_rows_preserve_boundaries_and_check_each_padding_tail(self) -> None:
        """Multiple packed rows retain document tails and detect corrupt padding in either row."""
        samples = [
            {"input_ids": torch.tensor([11, 12, 13]), "labels": torch.tensor([12, 13, 14]),
             "cu_seq_lens": torch.tensor([0, 1, 3])},
            {"input_ids": torch.tensor([21, 22]), "labels": torch.tensor([22, 23]),
             "cu_seq_lens": torch.tensor([0, 2])},
        ]
        for corrupted_row in (None, 0, 1):
            with self.subTest(corrupted_row=corrupted_row):
                batch = dict(TextPackingCollator(pad_to_length=4)(samples))
                self.assertEqual(batch["packing_metadata"]["document_ends"].tolist(), [1, 3, 6])
                self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 1, 3, 4, 6, 8])
                if corrupted_row is not None:
                    batch["labels"][corrupted_row, -1] = 99
                batch.update(shift_labels=batch["labels"], packing_policy="isolated")
                recorder = DatasetStatsRecorder(MonitorConfig().datasets)
                recorder.record(batch)
                expected = [] if corrupted_row is None else ["padding_target"]
                self.assertEqual(recorder.snapshot()["packing_failures"], expected)

    def test_packing_without_source_provenance_does_not_infer_label_leakage(self) -> None:
        """Feature: Packing.
        Description: Observe packed labels without their source boundary metadata.
        Expectation: Mark target provenance unavailable instead of inferring label leakage.
        """
        recorder = DatasetStatsRecorder(MonitorConfig().datasets)
        recorder.record({
            "input_ids": torch.tensor([[11, 12, 13, 0]]),
            "shift_labels": torch.tensor([[12, 13, 14, -100]]),
            "cu_seq_lens": torch.tensor([0, 3, 4]),
            "packing_policy": "isolated",
        })
        snapshot = recorder.snapshot()
        self.assertEqual(snapshot["packing_failures"], [])
        self.assertIn("packing_target_provenance", snapshot["unavailable"])

    def test_step_top_tokens_merge_before_selecting_topn(self) -> None:
        """Feature: Top tokens. Description: Micro winners differ. Expectation: Exact step winner."""
        recorder = DatasetStatsRecorder(replace(MonitorConfig().datasets, top_n_tokens=1))
        for ids in ([1, 1, 1, 9, 9], [2, 2, 2, 9, 9]):
            recorder.record({"input_ids": torch.tensor([ids])})
        self.assertEqual(recorder.snapshot()["top_tokens"][0]["token_id"], 9)
        self.assertEqual(recorder.snapshot()["top_tokens"][0]["count"], 4)

    def test_transfer_waits_for_event_and_preserves_original_metadata(self) -> None:
        """Feature: Async copies. Description: Incomplete event. Expectation: Never read early."""
        transfer = SummaryTransfer(capacity=1)
        consume = Mock()
        event = Mock()
        event.query.return_value = False
        transfer.pending.append((event, torch.tensor(1), torch.tensor([2.0]), consume))
        transfer.poll()
        consume.assert_not_called()
        self.assertFalse(transfer.submit(torch.tensor([3.0]), consume))
        self.assertEqual(transfer.dropped, 1)
        event.query.return_value = True
        transfer.poll()
        consume.assert_called_once_with([2.0])
        self.assertFalse(transfer.pending)

    def test_jsonl_rank_and_nonfinite_output(self) -> None:
        """Feature: Outputs. Description: Nonzero rank plus NaN. Expectation: JSONL only, strict JSON."""
        with tempfile.TemporaryDirectory() as directory:
            config = MonitorConfig(output_dir=directory)
            writer = OutputWriter(config, 2, "test")
            with patch("hyper_parallel.trainer.runtime.monitor.output.logger.info") as log:
                writer.emit({"event": "train_step", "step": 1, "metrics": {"loss": float("nan")}})
            writer.close()
            log.assert_not_called()
            record = json.loads((Path(directory) / "test/rank_2.jsonl").read_text())
            self.assertEqual(record["metrics"]["loss"], "nan")
        with self.assertRaises(TypeError):
            json_value(torch.tensor(1.0))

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

    def test_optional_wandb_preserves_native_scalars_and_tables(self) -> None:
        """Feature: W&B adapter. Description: Mock SDK. Expectation: One run, native data, finish."""
        run = Mock()
        sdk = SimpleNamespace(init=Mock(return_value=run), Table=Mock(side_effect=lambda **values: values))
        with tempfile.TemporaryDirectory() as directory:
            config = MonitorConfig(sinks=["jsonl", "wandb"], output_dir=directory)
            with patch("hyper_parallel.trainer.runtime.monitor.output.importlib.import_module", return_value=sdk):
                writer = OutputWriter(config, 0, "resume-id")
                writer.emit({"event": "train_step", "step": 7, "metrics": {"training/total_loss": 2.5}})
                run.log.assert_called_once_with({"global_step": 7, "training/total_loss": 2.5})
                writer.emit(
                    {"event": "datasets", "step": 7, "top_tokens": [{"token_id": 3, "count": 4, "fraction": 0.5}]}
                )
                writer.emit({"event": "flops_coverage", "step": 7, "blocks": {"q": 123}, "complete": True})
                writer.emit({"event": "local_micro_loss", "step": 7, "values": [2.5, 10]})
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
            records = [json.loads(line) for line in (writer.directory / "rank_0.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 6)
            self.assertEqual(records[2]["blocks"], {"q": 123})
            self.assertEqual(records[3]["values"], [2.5, 10])
            run.finish.assert_called_once()

    def test_packing_missing_and_empty_batches_are_not_success(self) -> None:
        """Feature: Data coverage. Description: Empty input and no metadata. Expectation: Unavailable."""
        recorder = DatasetStatsRecorder(MonitorConfig().datasets)
        recorder.record({"input_ids": torch.empty(1, 0, dtype=torch.int64)})
        snapshot = recorder.snapshot()
        self.assertIn("packing_metadata", snapshot["unavailable"])
        self.assertIsNone(snapshot["padding_fraction"])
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
        Expectation: JSONL persists, TensorBoard writes immediately, and errors log once.
        """
        run, tensorboard = Mock(), Mock()
        run.log.side_effect = OSError("unwritable artifact directory")
        run.finish.side_effect = OSError("sink shutdown failure")
        with tempfile.TemporaryDirectory() as directory:
            config = MonitorConfig(output_dir=directory, sinks=["jsonl", "wandb", "tensorboard"])
            with patch.object(OutputWriter, "_open_sinks", return_value=(Mock(), run, tensorboard)), \
                    patch("hyper_parallel.trainer.runtime.monitor.output.logger") as log:
                writer = OutputWriter(config, 0, "burst")
                writer.emit({"event": "train_step", "step": 1, "metrics": {"training/total_loss": 2.5}})
                tensorboard.add_scalar.assert_called_once_with("training/total_loss", 2.5, 1)
                record = json.loads((writer.directory / "rank_0.jsonl").read_text())
                self.assertEqual(record["metrics"], {"training/total_loss": 2.5})
                writer.close()
                writer.close()
                run.finish.assert_called_once()
                tensorboard.close.assert_called_once()
                log.warning.assert_called_once()
