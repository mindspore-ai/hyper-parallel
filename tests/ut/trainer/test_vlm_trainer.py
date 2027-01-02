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
"""Regression tests for streaming VLM gradient-accumulation inputs."""

from collections.abc import Iterator
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

import torch

from hyper_parallel.lego.lego_config import LegoConfig
from hyper_parallel.lego.lego_runtime import LegoRuntime
from hyper_parallel.lego.lego_stage import LegoAdapter, LegoStage
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.callbacks.environ_meter_callback import EnvironMeterCallback
from hyper_parallel.trainer.callbacks.logging_callback import LoggingCallback
from hyper_parallel.trainer.state import TrainerState
from hyper_parallel.trainer.vlm_trainer import VLMTrainer
from tests.common.mark_utils import arg_mark


class TestVLMTrainer(unittest.TestCase):
    """Verify input lifetime, accumulation, and metrics without an accelerator."""

    def setUp(self) -> None:
        """Keep profiling, synchronization, and metric reductions on the CPU."""
        patches = (
            patch("hyper_parallel.trainer.vlm_trainer.memory_profiler.step"),
            patch("hyper_parallel.trainer.vlm_trainer.synchronize"),
            patch("hyper_parallel.trainer.callbacks.environ_meter_callback.get_world_size_safe", return_value=1),
            patch("hyper_parallel.trainer.callbacks.environ_meter_callback.get_device_type", return_value="cpu"),
        )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def _make_trainer(num_micro_steps: int, *, microbatch_sum_metrics: tuple[str, ...] = ()) -> VLMTrainer:
        """Build the step dependencies while retaining real callback dispatch."""
        trainer = VLMTrainer.__new__(VLMTrainer)
        base = BaseTrainer.__new__(BaseTrainer)
        trainer.base = base
        base.num_micro_batches = num_micro_steps
        base.state = TrainerState(global_step=0, epoch=0)
        base.mesh = SimpleNamespace(dp_cp_mesh=None, cp_size=1)
        base.optimizer = SimpleNamespace(param_groups=[{"lr": 0.001}])
        base.lr_scheduler = None
        base.model_integration = SimpleNamespace(begin_step=Mock())
        base.model_reshard = Mock()
        base.configure_fsdp_gradient_sync = Mock()
        base.begin_fsdp_runtime_diagnostics = Mock()
        base.model = torch.nn.Linear(1, 1)
        base.prepare_optimizer_step = Mock(side_effect=lambda loss, metrics: (loss, 0.5))
        base.step_optimizers_and_schedulers = Mock()
        base._end_model_integration_step = Mock()  # pylint: disable=protected-access
        meter = EnvironMeterCallback(base, microbatch_sum_metrics=microbatch_sum_metrics)
        base._callbacks = [meter]  # pylint: disable=protected-access  # Install callbacks in the lightweight fixture.
        return trainer

    def test_flattened_micro_batches_keep_logical_sample_count(self) -> None:
        """Count original rows through real callbacks without changing model inputs."""
        trainer = self._make_trainer(2)
        inputs = {"input_ids": torch.ones((1, 12), dtype=torch.long)}
        targets = {"labels": torch.ones((1, 12), dtype=torch.long), "logical_batch_size": 3}
        trainer.base.get_batch = Mock(return_value=(inputs, targets))
        trainer.base.forward_backward_step = Mock(return_value=(
            torch.tensor(0.5), {"foundation_loss": torch.tensor(0.5)},
        ))

        trainer.train_step(iter(range(2)))

        metrics = getattr(trainer.base, "step_env_metrics")
        self.assertEqual(metrics["data/step_samples"], 6)
        self.assertEqual(metrics["data/consumed_samples"], 6)
        self.assertEqual(metrics["data/step_tokens"], 24)
        self.assertNotIn("logical_batch_size", inputs)
        for call in trainer.base.forward_backward_step.call_args_list:
            self.assertIs(call.args[0], inputs)
            self.assertIs(call.args[1], targets)

    def test_diagnostic_means_reach_shared_metrics_and_logger(self) -> None:
        """Publish diagnostic means through VLM callbacks while preserving step losses."""
        trainer = self._make_trainer(3, microbatch_sum_metrics=("supervised_tokens",))
        trainer.base.loss_names = ("foundation_loss",)
        trainer.base.config = SimpleNamespace(training=SimpleNamespace(logging_steps=1))
        trainer.base._callbacks.append(  # pylint: disable=protected-access
            LoggingCallback(trainer.base),
        )
        trainer.base.get_batch = Mock(return_value=(
            {"input_ids": torch.ones((1, 4), dtype=torch.long)},
            {"labels": torch.ones((1, 4), dtype=torch.long)},
        ))
        trainer.base.forward_backward_step = Mock(side_effect=[
            (torch.tensor(0.5), {"foundation_loss": torch.tensor(0.5), "router_aux_loss": torch.tensor(1.0),
                                 "draft_quality": torch.tensor(1.0), "supervised_tokens": torch.tensor(3)}),
            (torch.tensor(0.5), {"foundation_loss": torch.tensor(0.5), "router_aux_loss": torch.tensor(2.0),
                                 "supervised_tokens": torch.tensor(4)}),
            (torch.tensor(0.5), {"foundation_loss": torch.tensor(0.5), "router_aux_loss": torch.tensor(3.0),
                                 "draft_quality": torch.tensor(4.0), "supervised_tokens": torch.tensor(5)}),
        ])

        with patch("hyper_parallel.trainer.callbacks.logging_callback.logger.info") as log:
            result = trainer.train_step(iter(range(3)))

        metrics = getattr(trainer.base, "step_env_metrics")
        expected = {
            "training/router_aux_loss": 2.0,
            "training/draft_quality": 2.5,
            "training/supervised_tokens": 12.0,
            "training/foundation_loss": 1.5,
            "training/total_loss": 1.5,
        }
        observed = {name: metrics[name] for name in expected}
        self.assertEqual(observed, expected, f"expected step metrics={expected}, got={observed}")
        self.assertEqual(result["loss"], 1.5, f"expected backward loss sum=1.5, got={result['loss']}")
        log.assert_called_once()
        message = log.call_args.args[1]
        self.assertIn("training/router_aux_loss=2", message.split(), f"expected terminal AUX=2, got={message}")
        self.assertIn("training/draft_quality=2.5", message.split())

    def _lego_trainer(self):
        trainer = self._make_trainer(2)
        base = trainer.base
        base.global_rank = 0
        base.model_integration.record_batch = Mock()
        base.graph_compiler = None
        base.config = SimpleNamespace(training=SimpleNamespace(empty_cache_before_backward=False))
        base.preforward = Mock(side_effect=dict)
        base.train_dataloader = ()
        base.model_fwd_context = nullcontext()
        base.model_bwd_context = nullcontext()
        base.loss_fn = None
        base.get_batch = next
        base.postforward = lambda output, *args, **kwargs: (output, {"foundation_loss": output.detach()})
        return trainer

    def test_frozen_decoder_with_text_only_microbatch(self):
        """
        Feature: Frozen decoder in a mixed LEGO window
        Description: Train a media-only parameter with one text-only microbatch.
        Expectation: All losses count, only media contributes gradients and an empty update fails.
        """
        trainer = self._lego_trainer()
        encoder = torch.nn.Parameter(torch.tensor(2.0))
        batches = [({"input_ids": torch.tensor([[i, 1, 2]])}, {"labels": torch.tensor([[0, i, 1]])})
                   for i in (0, 1)]

        def encode(group, _inputs):
            return [{"feature": encoder * 3} if batch["input_ids"][0, 0] else {} for batch in group]

        adapter = LegoAdapter((LegoStage("vision", encode),), lambda _, features: features["vision"])
        trainer.lego_runtime = LegoRuntime(adapter, LegoConfig("interleaved_1f1b", {"vision": 2}))
        trainer.base.model = lambda use_cache, feature=None: torch.tensor(1.) if feature is None else feature
        # The text-only loss is detached. Only the media gradient receives the FSDP factor.
        trainer.base._forward_loss_factor = 0.25
        metrics = trainer.train_step(iter(batches))
        self.assertEqual(metrics["loss"], 7.)
        self.assertEqual(encoder.grad.item(), 0.75)
        trainer.base.step_optimizers_and_schedulers.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "No differentiable loss"):
            trainer.train_step(iter([batches[0]] * 2))
        trainer.base.step_optimizers_and_schedulers.assert_called_once()

    def test_lego_update_boundary(self):
        """
        Feature: LEGO Trainer update boundary
        Description: Run a valid window followed by one with missing gradients.
        Expectation: Only the complete window advances the optimizer and global step.
        """
        trainer = self._lego_trainer()
        base = trainer.base
        encoder = torch.nn.Parameter(torch.tensor(2.0))
        decoder = torch.nn.Parameter(torch.tensor(3.0))
        batches = [({"input_ids": torch.tensor([[i, 1, 2]])}, {"labels": torch.tensor([[0, i, 1]])})
                   for i in (1, 2)]

        def encode(group, _):
            self.assertEqual(base.preforward.call_count, 4)
            self.assertIsNot(group[0], batches[0][0])
            return [{"feature": encoder * batch["input_ids"][0, 0]} for batch in group]

        adapter = LegoAdapter((LegoStage("custom", encode),), lambda batch, f: dict(f["custom"]))
        trainer.lego_runtime = LegoRuntime(adapter, LegoConfig("grouped_encoder", {"custom": 2}))
        base.model = lambda feature, use_cache: feature * decoder
        metrics = trainer.train_step(iter(batches))
        self.assertEqual(metrics["loss"], 18.0)
        self.assertEqual(base.step_token_counts["foundation_tokens"].item(), 4)
        self.assertEqual(base.model_integration.record_batch.call_count, 2)
        diagnostics = [args[0] for args, _ in base.begin_fsdp_runtime_diagnostics.call_args_list]
        self.assertEqual(diagnostics, [0, 1, 2, 3])
        self.assertEqual(encoder.grad.item(), 9.0)
        self.assertEqual(decoder.grad.item(), 6.0)
        base.step_optimizers_and_schedulers.assert_called_once()
        self.assertEqual(base.state.global_step, 1)
        self.assertEqual(base.preforward.call_count, 4)
        base.preforward.reset_mock()
        base.model = lambda feature, use_cache: decoder * 1
        with self.assertRaisesRegex(RuntimeError, "Missing gradient"):
            trainer.train_step(iter(batches))
        base.step_optimizers_and_schedulers.assert_called_once()
        self.assertEqual(base.state.global_step, 1)

    def test_graph_pipeline_step_routes_to_pipeline_entry(self) -> None:
        """Graph PP VLM steps must use the graph pipeline entry, not eager.

        Regression: ``VLMTrainer.train_step`` only branched on the eager
        ``_hp_pipeline_partition`` marker, so a graph-compiled VLM run silently
        fell into the eager full-model loop on every PP rank.
        """
        trainer = self._make_trainer(2)
        base = trainer.base
        base.loss_names = ("foundation_loss",)
        base.config = SimpleNamespace(
            pipeline=SimpleNamespace(schedule="interleaved_1f1b"),
            training=SimpleNamespace(logging_steps=1),
        )
        base.graph_compiler = SimpleNamespace(
            pass_config=SimpleNamespace(pp_enabled=True)
        )
        base.get_batch = Mock(return_value=(
            {"input_ids": torch.ones((1, 4), dtype=torch.long)},
            {"labels": torch.ones((1, 4), dtype=torch.long)},
        ))
        base.pipeline_forward_backward = Mock(return_value=(1.25, {"foundation_loss": 1.25}))
        trainer.forward_backward_step = Mock()

        result = trainer.train_step(iter(range(2)))

        base.pipeline_forward_backward.assert_called_once()
        self.assertEqual(base.pipeline_forward_backward.call_args.args[1], 2)
        trainer.forward_backward_step.assert_not_called()
        self.assertEqual(result["loss"], 1.25)

    def test_diagnostic_cannot_replace_named_objective(self) -> None:
        """Keep the token-weighted objective when diagnostics use the same key."""
        base = self._make_trainer(1).base
        base.loss_fn = Mock(return_value=torch.tensor(2.0, requires_grad=True))
        base.mesh.dp_size = 1
        base.mesh.sequence_parallel = False
        outputs = SimpleNamespace(extra_metrics={"foundation_loss": torch.tensor(99.0)})

        loss, metrics = base.postforward(outputs, None, current_token_counts={"foundation_tokens": torch.tensor(3)})

        torch.testing.assert_close(loss, torch.tensor(6.0))
        torch.testing.assert_close(metrics["foundation_loss"], loss)

    def test_micro_steps_release_images_before_fetching_next_batch(self) -> None:
        """Bound image residency without changing accumulation or step metrics.

        Feature: Streaming VLM micro-batches.
        Description: Fetch image tensors lazily and run real CPU backward over one or eight micro-steps.
        Expectation: Only one image payload lives at a time; gradients, losses, and counters accumulate.
        """
        for num_micro_steps in (1, 8):
            with self.subTest(num_micro_steps=num_micro_steps):
                self._assert_micro_step_lifetime(num_micro_steps)

    def _assert_micro_step_lifetime(self, num_micro_steps: int) -> None:
        """Check one accumulation window with callbacks bound to its own state."""
        trainer = self._make_trainer(num_micro_steps)
        image_refs = []
        events = []
        weight = torch.tensor(2.0, requires_grad=True)

        def get_batch(
                data_iterator: Iterator[int],
        ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
            """Allocate the next image only after the previous one is released."""
            index = next(data_iterator)
            alive = sum(reference() is not None for reference in image_refs)
            self.assertEqual(alive, 0, f"expected no previous image payload, got={alive}")
            events.append(("fetch", index))
            pixels = torch.full((2, 3, 2, 2), float(index))
            image_refs.append(weakref.ref(pixels))
            labels = torch.tensor([[-100, 1, 2, -100]])
            return (
                {"input_ids": torch.full((1, 4), index), "pixel_values": pixels, "labels": labels},
                {
                    "labels": labels,
                    "loss_mask": torch.tensor([[0, 1, index % 2, 0]], dtype=torch.bool),
                },
            )

        def forward_backward(
                model_inputs: dict[str, torch.Tensor], loss_inputs: dict[str, torch.Tensor],
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            """Accumulate a real gradient while checking the loss-token scale."""
            del loss_inputs
            index = int(model_inputs["input_ids"][0, 0])
            expected_tokens = 1 + index % 2
            counts = trainer.base.current_token_counts
            observed_tokens = int(counts["foundation_tokens"])
            self.assertEqual(
                observed_tokens, expected_tokens,
                f"expected local tokens={expected_tokens}, got={observed_tokens}",
            )
            loss = weight * model_inputs["pixel_values"].mean() / num_micro_steps
            loss.backward()
            events.append(("backward", index))
            return loss.detach(), {"foundation_loss": loss.detach()}

        trainer.base.get_batch = get_batch
        trainer.base.forward_backward_step = forward_backward
        result = trainer.train_step(iter(range(1, num_micro_steps + 1)))

        expected_events = [
            (phase, index)
            for index in range(1, num_micro_steps + 1)
            for phase in ("fetch", "backward")
        ]
        self.assertEqual(events, expected_events, f"expected={expected_events}, got={events}")
        alive = sum(reference() is not None for reference in image_refs)
        self.assertEqual(alive, 0, f"expected all image inputs released, got={alive}")
        torch.testing.assert_close(weight.grad, torch.tensor((num_micro_steps + 1) / 2))
        expected_metrics = {"loss": float(num_micro_steps + 1), "grad_norm": 0.5}
        self.assertEqual(result, expected_metrics, f"expected={expected_metrics}, got={result}")
        metrics = getattr(trainer.base, "step_env_metrics")
        expected_tokens = 2 * num_micro_steps
        self.assertEqual(
            metrics["data/step_tokens"], expected_tokens,
            f"expected step tokens={expected_tokens}, got={metrics['data/step_tokens']}",
        )
        self.assertEqual(
            metrics["data/step_samples"], num_micro_steps,
            f"expected samples={num_micro_steps}, got={metrics['data/step_samples']}",
        )
        self.assertEqual(
            trainer.base.state.global_step, 1,
            f"expected completed global step=1, got={trainer.base.state.global_step}",
        )
        trainer.base.model_integration.begin_step.assert_called_once_with(1)
        trainer.base.prepare_optimizer_step.assert_called_once()
        trainer.base.step_optimizers_and_schedulers.assert_called_once_with()

    def test_pipeline_step_schedules_batches_before_optimizer_update(self) -> None:
        """Route VLM accumulation through the pipeline while leaving its iterator lazy."""
        trainer = self._make_trainer(3)
        setattr(trainer.base.model, "_hp_pipeline_partition", object())
        trainer.base.config = SimpleNamespace(pipeline=SimpleNamespace(schedule="1f1b"))
        trainer.base.forward_backward_step = Mock()
        seen = []

        def get_batch(iterator):
            index = next(iterator)
            seen.append(index)
            return {"input_ids": torch.tensor([[index]])}, {"labels": torch.tensor([[index]])}

        def pipeline(batches, count):
            self.assertEqual(seen, [])
            self.assertEqual(count, 3)
            for inputs, labels in batches:
                torch.testing.assert_close(inputs["input_ids"], labels["labels"])
            return 6.0, {"foundation_loss": 6.0}

        trainer.base.get_batch = get_batch
        trainer.base.pipeline_forward_backward = Mock(side_effect=pipeline)
        result = trainer.train_step(iter(range(3)))
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual(result, {"loss": 6.0, "grad_norm": 0.5})
        trainer.base.forward_backward_step.assert_not_called()
        trainer.base.step_optimizers_and_schedulers.assert_called_once()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_mpipe_incomplete_batch_skips_optimizer_step(self) -> None:
        """Feature: MPipe epoch exhaustion.
        Description: Exhaust the loader after the first of two scheduled microbatches.
        Expectation: The epoch loop receives StopIteration and leaves optimizer state untouched.
        """
        trainer = self._make_trainer(2)
        setattr(trainer.base.model, "_hp_pipeline_partition", object())  # pylint: disable=protected-access
        trainer.base.mesh.pp_size = 2
        trainer.base.config = SimpleNamespace(pipeline=SimpleNamespace(schedule="mpipe"))
        trainer.base.get_batch = Mock(side_effect=[({}, {}), StopIteration])

        def _consume(batches, count):
            for _ in range(count):
                next(batches)

        trainer.base.pipeline_forward_backward = _consume
        with self.assertRaises(StopIteration):
            trainer.train_step(iter(()))
        owners = [call.kwargs["mpipe_owner"] for call in trainer.base.get_batch.call_args_list]
        self.assertEqual(owners, [0, 1])
        self.assertEqual(trainer.base.state.global_step, 0)
        trainer.base.step_optimizers_and_schedulers.assert_not_called()

    def test_discard_incomplete_graph_step(self) -> None:
        """Feature: Streaming VLM training with deferred synchronization.
        Description: Exhaust the real iterator after the first of two microbatches.
        Expectation: Drop the partial graph state before leaving the epoch without an update.
        """
        trainer = self._make_trainer(2)
        base = trainer.base
        base.train_iters = base.train_steps = 1
        base.train_dataloader = [(
            {"input_ids": torch.ones((1, 4), dtype=torch.long)},
            {"labels": torch.ones((1, 4), dtype=torch.long)},
        )]
        base.config = SimpleNamespace(dataloader=SimpleNamespace(drop_last=True))
        base.get_batch = next
        base.forward_backward_step = Mock(return_value=(torch.tensor(0.5), {}))
        base.graph_compiler = SimpleNamespace(pass_config=SimpleNamespace(pp_enabled=False), discard_step=Mock())
        base.optimizer.zero_grad = Mock()

        self.assertTrue(trainer._train_epoch(0, False))  # pylint: disable=protected-access
        base.forward_backward_step.assert_called_once()
        base.graph_compiler.discard_step.assert_called_once_with()
        base.optimizer.zero_grad.assert_called_once_with()
        base.step_optimizers_and_schedulers.assert_not_called()
        self.assertEqual(base.state.global_step, 0)

    def test_backward_failure_does_not_fetch_later_micro_batches(self) -> None:
        """Stop reading input when the current micro-step fails.

        Feature: Streaming VLM failure handling.
        Description: Fail the first backward in an eight-micro-step optimizer update.
        Expectation: Only one batch is fetched and neither optimizer nor global step advances.
        """
        trainer = self._make_trainer(8)
        data_iterator = iter(range(8))
        trainer.base.get_batch = Mock(return_value=(
            {"input_ids": torch.ones((1, 4), dtype=torch.long)},
            {"labels": torch.ones((1, 4), dtype=torch.long)},
        ))
        trainer.base.forward_backward_step = Mock(side_effect=RuntimeError("backward failed"))

        with self.assertRaisesRegex(RuntimeError, "backward failed"):
            trainer.train_step(data_iterator)

        trainer.base.get_batch.assert_called_once_with(data_iterator)
        trainer.base.prepare_optimizer_step.assert_not_called()
        trainer.base.step_optimizers_and_schedulers.assert_not_called()
        self.assertEqual(
            trainer.base.state.global_step, 0,
            f"expected unchanged global step=0, got={trainer.base.state.global_step}",
        )


if __name__ == "__main__":
    unittest.main()
