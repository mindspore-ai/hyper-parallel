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
"""Public evaluation API: real forward math, state ownership and host reuse."""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from hyper_parallel.evaluation import (
    EvaluationBatch, LossEvalStep, LossMetric, PerplexityMetric, evaluate,
)
from hyper_parallel.trainer.config.tasks import EvaluationConfig
from hyper_parallel.trainer.runtime.eval_step import TrainerEvaluationData
from hyper_parallel.trainer.text_trainer import TextTrainer
from tests.ut.evaluation.test_loss_eval_step import _MeanLoss, _StubModel, _reference_loss


def _loader() -> DataLoader:
    """Return unequal supervision counts, a masked row and an incomplete tail."""
    rows = [
        {"input_ids": torch.tensor([1, 2, 3, 4]), "labels": torch.tensor([1, 2, 3, 4])},
        {"input_ids": torch.tensor([2, 3, 4, 5]), "labels": torch.tensor([2, -100, -100, 5])},
        {"input_ids": torch.tensor([3, 4, 5, 6]), "labels": torch.full((4,), -100)},
        {"input_ids": torch.tensor([4, 5, 6, 1]), "labels": torch.tensor([4, 5, 6, 1])},
        {"input_ids": torch.tensor([5, 6, 1, 2]), "labels": torch.tensor([5, 6, 1, 2])},
    ]
    return DataLoader(rows, batch_size=2, shuffle=False)


class TestEvaluate(unittest.TestCase):
    """A Python caller needs only existing model, data and loss objects."""

    def test_default_metrics_match_independent_token_reference(self):
        """The direct path preserves token weighting and counts real tail samples."""
        model, loader = _StubModel(), _loader()
        report = evaluate(model, loader, _MeanLoss())
        expected, tokens = _reference_loss(model, [(batch, {}) for batch in loader])
        self.assertAlmostEqual(report.metrics["loss"], expected, places=6)
        self.assertAlmostEqual(report.metrics["perplexity"], math.exp(expected), places=5)
        self.assertEqual(report.num_tokens, tokens)
        self.assertEqual(report.num_samples, 4)
        self.assertEqual(report.num_batches, 3)

    def test_round_cap_and_repeated_calls_reuse_the_same_objects(self):
        """Metrics and iteration reset, while model weights remain unchanged."""
        model, loader = _StubModel(), _loader()
        weights = {name: value.clone() for name, value in model.state_dict().items()}
        metrics = [LossMetric(), PerplexityMetric()]
        first = evaluate(model, loader, _MeanLoss(), metrics=metrics, max_batches=1)
        second = evaluate(model, loader, _MeanLoss(), metrics=metrics, max_batches=1)
        self.assertEqual(first.metrics, second.metrics)
        self.assertEqual(first.num_batches, 1)
        self.assertEqual(first.num_tokens, 4)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, weights[name], rtol=0, atol=0)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_no_grad_no_cache_and_mixed_training_flags_restore(self):
        """Forward observes eval mode, and frozen child modes survive restoration."""
        model = _StubModel()
        model.train()
        model.embed.eval()
        observed = []

        def record(module: torch.nn.Module, _args: tuple, kwargs: dict) -> None:
            """Observe the forward state without changing inputs."""
            observed.append((module.training, torch.is_grad_enabled(), kwargs["use_cache"]))

        hook = model.register_forward_pre_hook(record, with_kwargs=True)
        try:
            batch = next(iter(_loader()))
            batch["use_cache"] = True
            evaluate(model, [batch], _MeanLoss())
        finally:
            hook.remove()
        self.assertEqual(observed, [(False, False, False)])
        self.assertTrue(model.training)
        self.assertFalse(model.embed.training)
        self.assertTrue(torch.is_grad_enabled())

    def test_failure_restores_model_flags_and_forward_context(self):
        """A failed forward exits the caller's context and restores model state."""
        model = _StubModel()
        model.embed.eval()
        events = []

        @contextmanager
        def forward_context() -> Iterator[None]:
            """Record exception-safe context entry and exit."""
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

        with patch.object(model, "forward", side_effect=RuntimeError("forward failed")):
            with self.assertRaisesRegex(RuntimeError, "forward failed"):
                evaluate(model, _loader(), _MeanLoss(), forward_context=forward_context)
        self.assertEqual(events, ["enter", "exit"])
        self.assertTrue(model.training)
        self.assertFalse(model.embed.training)

    def test_eval_model_stays_in_eval_mode(self):
        """An already-evaluating model is not switched into training afterward."""
        model = _StubModel().eval()
        evaluate(model, _loader(), _MeanLoss())
        self.assertFalse(model.training)

    def test_invalid_limits_fail_before_forward(self):
        """Limits must be positive integers, never booleans or fractions."""
        model = _StubModel()
        with patch.object(model, "forward") as forward:
            for limit in (0, -1, True, 1.5, "2"):
                with self.subTest(limit=limit):
                    with self.assertRaisesRegex(ValueError, "max_batches"):
                        evaluate(model, _loader(), _MeanLoss(), max_batches=limit)
            forward.assert_not_called()

    def test_invalid_metrics_and_empty_data_are_rejected(self):
        """Missing metrics and data cannot produce a misleading empty report."""
        model = _StubModel()
        with self.assertRaisesRegex(ValueError, "at least one metric"):
            evaluate(model, _loader(), _MeanLoss(), metrics=[])
        with self.assertRaisesRegex(TypeError, "Metric"):
            evaluate(model, _loader(), _MeanLoss(), metrics=[object()])
        with self.assertRaisesRegex(RuntimeError, "no real samples"):
            evaluate(model, [], _MeanLoss())
        self.assertTrue(model.training)

    def test_duplicate_metric_outputs_fail_instead_of_overwriting(self):
        """The public object API detects colliding metric output keys."""
        with self.assertRaisesRegex(ValueError, "duplicate output key"):
            evaluate(_StubModel(), _loader(), _MeanLoss(), metrics=[LossMetric(), LossMetric()])

    def test_existing_runtime_is_not_initialized_or_destroyed(self):
        """A caller-owned process group remains untouched throughout evaluation."""
        with patch("hyper_parallel.evaluation.api.dist") as distributed:
            distributed.is_initialized.return_value = False
            evaluate(_StubModel(), _loader(), _MeanLoss())
            distributed.init_process_group.assert_not_called()
            distributed.destroy_process_group.assert_not_called()
            distributed.is_initialized.return_value = True
            distributed.get_world_size.return_value = 2
            with self.assertRaisesRegex(ValueError, "ReductionContext"):
                evaluate(_StubModel(), _loader(), _MeanLoss())

    def test_raw_pre_shifted_batches_require_explicit_adapter(self):
        """A raw shifted batch cannot silently use an unshifted denominator."""
        batch = next(iter(_loader()))
        batch["shift_labels"] = batch["labels"]
        with self.assertRaisesRegex(ValueError, "EvaluationBatch"):
            evaluate(_StubModel(), [batch], _MeanLoss())

    def test_existing_trainer_uses_the_same_public_path(self):
        """An assembled host reuses its objects and matches the direct result."""
        model, loader, loss_fn = _StubModel(), _loader(), _MeanLoss()
        def get_batch(iterator: Iterator[dict]) -> tuple[dict, dict]:
            """Adapt a mapping batch into model and loss arguments."""
            batch = next(iterator)
            return batch, {"labels": batch["labels"]}

        trainer = TextTrainer.__new__(TextTrainer)
        trainer.base = SimpleNamespace(
            model=model, loss_fn=loss_fn, device=torch.device("cpu"),
            valid_dataloader=loader, get_batch=get_batch,
            mesh=SimpleNamespace(dp_size=1),
            config=SimpleNamespace(run_mode="eval", evaluation=EvaluationConfig(),
                                   accelerator=SimpleNamespace(loss_parallel=False)),
        )
        with patch("hyper_parallel.trainer.text_trainer.build_metrics",
                   return_value=[LossMetric(), PerplexityMetric()]):
            with patch("hyper_parallel.trainer.text_trainer.evaluate", wraps=evaluate) as shared:
                hosted = trainer.evaluate()
                shared.assert_called_once()
                self.assertIs(shared.call_args.kwargs["model"], model)
                self.assertIs(shared.call_args.kwargs["loss_fn"], loss_fn)
        direct = evaluate(model, loader, loss_fn)
        self.assertEqual(hosted.metrics, direct.metrics)
        self.assertEqual(hosted.num_tokens, direct.num_tokens)
        self.assertEqual(hosted.num_samples, direct.num_samples)


class TestDistributedStep(unittest.TestCase):
    """Control-flow tests use mocked collectives, never actual distributed setup."""

    def test_exhausted_lane_reuses_shapes_with_zero_contribution(self):
        """A peer's extra forward does not count this rank's last batch twice."""
        model = _StubModel()
        with patch("hyper_parallel.evaluation.loss_step.dist") as distributed:
            context = SimpleNamespace(distributed=True, group=object())
            step = LossEvalStep(model, [next(iter(_loader()))], _MeanLoss(),
                                device=torch.device("cpu"), context=context)

            def peer_still_active(state: torch.Tensor, **_kwargs: Any) -> None:
                """Simulate one peer that still has real samples."""
                state[0] = 1

            distributed.all_reduce.side_effect = peer_still_active
            self.assertEqual(int(step(0).sample_count), 2)
            dummy = step(1)
            self.assertEqual(int(dummy.sample_count), 0)
            self.assertEqual(int(dummy.statistics["foundation"].denominator), 0)
            self.assertEqual(float(dummy.statistics["foundation"].numerator), 0)

    def test_empty_lane_template_is_explicit(self):
        """An empty lane can participate without duplicating another rank's data."""
        batch = next(iter(_loader()))
        prepared = EvaluationBatch(batch, {"labels": batch["labels"]}, has_samples=False)
        context = SimpleNamespace(distributed=True, group=object())
        with patch("hyper_parallel.evaluation.loss_step.dist.all_reduce") as reduce:
            reduce.side_effect = lambda state, **_kwargs: state.__setitem__(0, 1)
            step = LossEvalStep(_StubModel(), [prepared], _MeanLoss(),
                                device=torch.device("cpu"), context=context)
            self.assertEqual(int(step(0).sample_count), 0)

    def test_missing_template_fails_on_active_and_empty_ranks_before_forward(self):
        """Every rank observes the error before any rank enters FSDP collectives."""
        for batches in ([], [next(iter(_loader()))]):
            with self.subTest(empty=not batches):
                model = _StubModel()
                context = SimpleNamespace(distributed=True, group=object())
                with patch("hyper_parallel.evaluation.loss_step.dist.all_reduce") as reduce:
                    reduce.side_effect = lambda state, **_kwargs: state.fill_(1)
                    step = LossEvalStep(model, batches, _MeanLoss(), device=torch.device("cpu"), context=context)
                    with patch.object(model, "forward") as forward:
                        with self.assertRaisesRegex(RuntimeError, "empty evaluation lane"):
                            step(0)
                        forward.assert_not_called()


class TestTrainerEvaluationData(unittest.TestCase):
    """Trainer-specific reset and packing metadata stay outside evaluation."""

    def test_cursor_and_candidate_buffer_reset(self):
        """Both sampler and buffered packing state rewind without a Trainer."""
        sampler = SimpleNamespace(consumed_samples=8)
        buffer = SimpleNamespace(buffer=[1], buffer_output_indices=[2], buffer_token_count=3)
        loader = SimpleNamespace(candidate_buffer=buffer)
        data = TrainerEvaluationData(loader, next, sampler)
        data.reset()
        self.assertEqual(sampler.consumed_samples, 0)
        self.assertEqual(buffer.buffer, [])
        self.assertEqual(buffer.buffer_output_indices, [])
        self.assertEqual(buffer.buffer_token_count, 0)

    def test_packed_boundaries_survive_get_batch(self):
        """A batch adapter may strip metadata without losing sample boundaries."""
        batch = next(iter(_loader()))
        boundaries = torch.tensor([0, 4, 8])
        batch["cu_seq_lens"] = boundaries

        def get_batch(iterator: Iterator[dict]) -> tuple[dict, dict]:
            """Adapt a mapping batch into model and loss arguments."""
            raw = next(iterator)
            return {"input_ids": raw["input_ids"], "labels": raw["labels"]}, {"labels": raw["labels"]}

        prepared = next(iter(TrainerEvaluationData([batch], get_batch)))
        self.assertIs(prepared.sequence_boundaries, boundaries)
        self.assertNotIn("cu_seq_lens", prepared.model_inputs)
