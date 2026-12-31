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
"""Unit tests for the text Trainer step lifecycle."""

import importlib
import sys
import unittest
from collections.abc import Iterator
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from hyper_parallel.data.batching import FixedBatchDataLoader, TokenBatchLoader, build_online_text_collate_fn
from hyper_parallel.data.distributed import DistributedDataLoader
from hyper_parallel.models.deepseek_v41.data.text_transform import DeepseekV41TextTransform
from hyper_parallel.trainer.config.resolver import resolve_component
from hyper_parallel.trainer.config.target import Target
from hyper_parallel.trainer.state import TrainerState
from hyper_parallel.trainer.config.data import ModelAssetsConfig
from hyper_parallel.trainer.config.monitor import DatasetMonitorConfig, MonitorConfig
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.components.losses.model_output import ModelOutputLoss
from hyper_parallel.trainer.runtime.loss_aggregation import count_loss_token
from tests.common.offline_trainer_plan import OfflineTrainerPlan


def _load_text_trainer() -> ModuleType:
    """Load TextTrainer without requiring the unrelated stateful dataloader dependency."""
    torchdata_module = ModuleType("torchdata")
    stateful_dataloader_module = ModuleType("torchdata.stateful_dataloader")
    stateful_dataloader_module.StatefulDataLoader = torch.utils.data.DataLoader
    with patch.dict(
            sys.modules,
            {
                "torchdata": torchdata_module,
                "torchdata.stateful_dataloader": stateful_dataloader_module,
            },
    ):
        trainer_module = importlib.import_module("hyper_parallel.trainer.text_trainer")
    return trainer_module


text_module = _load_text_trainer()
TextTrainer = text_module.TextTrainer


class TestTextTrainer(unittest.TestCase):
    """Verify text training streams prepared batches into callbacks."""

    @staticmethod
    def _train_until(loader, limit: int, state: TrainerState, *, plan=None, epoch_ends=0) -> list[int]:
        """Exercise the training loop and check the end hooks for this invocation."""
        trainer = TextTrainer.__new__(TextTrainer)
        if plan is None:
            plan = Mock(train_steps=43, train_epochs=(limit + 42) // 43)
            plan.train_steps_is_fallback = False
        trainer.base = Mock(state=state, train_dataloader=loader, train_iters=limit,
                            train_steps=plan.train_steps, train_epochs=plan.train_epochs)
        trainer.base.train_steps_is_fallback = plan.train_steps_is_fallback
        samples = []

        def update(iterator: Iterator[torch.Tensor]) -> None:
            """Consume one batch before counting an optimizer step."""
            samples.append(next(iterator).item())
            state.global_step += 1

        trainer.train_step = update
        with (
            patch("hyper_parallel.trainer.text_trainer.memory_profiler"),
            patch("hyper_parallel.trainer.text_trainer.print_device_mem_info"),
            patch("hyper_parallel.trainer.text_trainer.synchronize"),
        ):
            trainer.train()
        trainer.base.on_train_end.assert_called_once()
        if epoch_ends:
            trainer.base.on_epoch_end.assert_called_once()
        else:
            trainer.base.on_epoch_end.assert_not_called()
        return samples

    def test_resume_unsized_offline_loader(self) -> None:
        """Feature: Offline training without a known epoch length.
        Description: Recompute the fallback plan and restore the loader between runs.
        Expectation: Only actual exhaustion advances the epoch and triggers its end hook.
        """
        class UnsizedLoader(FixedBatchDataLoader):
            """Keep the real stateful cursor but expose no batch count."""

            __len__ = None

        state = TrainerState()
        cursor = None
        samples = []
        for limit, expected in ((3, (0, 3)), (4, (0, 4)), (6, (1, 5))):
            loader = UnsizedLoader(range(1, 6), batch_size=1)
            if cursor is not None:
                loader.load_state_dict(cursor)
            plan = OfflineTrainerPlan.build(loader, limit)
            self.assertEqual(plan.train_steps, limit)
            samples.extend(self._train_until(loader, limit, state, plan=plan, epoch_ends=expected[0]))
            self.assertEqual((state.epoch, state.global_step), expected)
            cursor = loader.state_dict()
        self.assertEqual(samples, [1, 2, 3, 4, 5])

    def test_resume_after_partial_epoch(self) -> None:
        """Feature: Resume ordinary training after a partial epoch.
        Description: Restore step three and the loader cursor into a fresh run targeting step four.
        Expectation: The fourth sample is consumed once and the epoch remains zero.
        """
        loader = FixedBatchDataLoader(range(1, 44), batch_size=1)
        state = TrainerState()
        samples = self._train_until(loader, 3, state)
        self.assertEqual((state.epoch, state.global_step), (0, 3))
        restored = FixedBatchDataLoader(range(1, 44), batch_size=1)
        restored.load_state_dict(loader.state_dict())
        resumed = TrainerState(epoch=state.epoch, global_step=state.global_step)
        samples.extend(self._train_until(restored, 4, resumed))
        continuous = self._train_until(FixedBatchDataLoader(range(1, 44), batch_size=1), 4, TrainerState())
        self.assertEqual(samples, continuous)
        self.assertEqual(samples, [1, 2, 3, 4])
        self.assertEqual((resumed.epoch, resumed.global_step), (0, 4))

    def test_epoch_progress_at_step_and_source_boundaries(self) -> None:
        """Feature: Epoch transitions for ordinary and balanced loaders.
        Description: Stop at a full epoch, in the next epoch, or when the source runs out.
        Expectation: Only source exhaustion or a complete ordinary epoch advances the cursor.
        """
        for balanced, available, limit, expected in (
                (False, 43, 43, (1, 43)),
                (False, 43, 46, (1, 46)),
                (False, 2, 5, (1, 2)),
                (True, 43, 3, (0, 3)),
                (True, 3, 5, (1, 5)),
                (True, 50, 43, (0, 43)),
        ):
            with self.subTest(balanced=balanced, available=available, limit=limit):
                if balanced:
                    loader = MagicMock(spec=DistributedDataLoader)
                    loader.__iter__.return_value = torch.arange(available)
                else:
                    loader = FixedBatchDataLoader(range(available), batch_size=1)
                state = TrainerState()
                self._train_until(loader, limit, state, epoch_ends=expected[0])
                self.assertEqual((state.epoch, state.global_step), expected)

    def test_loss_readout_follows_reduction_schedule(self) -> None:
        """Read reused eager scalars immediately and deferred graph outputs together at step end."""
        trainer = TextTrainer.__new__(TextTrainer)
        base = trainer.base = Mock(graph_compiler=None, graph_pipeline_enabled=False, num_micro_batches=2)
        base.model = torch.nn.Linear(1, 1)
        base.state.global_step = 0
        base.prepare_optimizer_step.return_value = (3.0, 0.5)
        trainer.on_step_begin = Mock()
        trainer.on_step_end = Mock()
        loss = torch.zeros(())
        metric = torch.zeros(())

        def run_micro(iterator):
            value = next(iterator)
            return loss.fill_(value), {"aux": metric.fill_(2 * value)}

        trainer.forward_backward_step = run_micro
        with patch.object(text_module, "synchronize"), \
                patch.object(text_module.memory_profiler, "step"), \
                patch.object(text_module, "_read_step_losses", wraps=text_module._read_step_losses) as read:
            result = trainer.train_step(iter([1.0, 2.0]))
            read.assert_not_called()
            base.prepare_optimizer_step.assert_called_once_with(3.0, {"aux": 6.0})
            self.assertEqual(result, {"loss": 3.0, "grad_norm": 0.5})

            base.graph_compiler = Mock(pass_config=SimpleNamespace(defer_shard_reduction=True))
            rows = [(torch.tensor(v), {"tokens": torch.tensor(2)}) for v in (2.0, 3.0)]
            trainer.forward_backward_step = next
            trainer.train_step(iter(rows))
            read.assert_called_once_with(rows)
            base.prepare_optimizer_step.assert_called_with(5.0, {"tokens": 4})

    def test_online_balance_preserves_native_rows_and_step_limits(self) -> None:
        """Feature: Online mapping data with native sampler balancing.
        Description: Collate a full row and a short row without document boundaries.
        Expectation: Both rows, shifted labels, padding and step limits are preserved.
        """
        trainer = TextTrainer.__new__(TextTrainer)
        base = trainer.base = BaseTrainer.__new__(BaseTrainer)
        base.mesh = SimpleNamespace(dp_size=2, tp_size=1, cp_size=1)
        base.data_transform = None
        base.config = SimpleNamespace(
            dataset=SimpleNamespace(data_config={"max_seq_len": 32768}),
            training=SimpleNamespace(epochs=1, max_steps=10, micro_batch_size=2, global_batch_size=64),
            dataloader=SimpleNamespace(
                load_balance={"balance_window_size": 3},
                get_batch=SimpleNamespace(callable=None, source_type="online"),
                collate_fn=SimpleNamespace(build=build_online_text_collate_fn),
            ),
        )
        trainer._build_collate_fn()
        base._compute_train_iters()
        self.assertEqual((base.train_iters, base.train_steps, base.num_micro_batches), (10, 10, 16))

        samples = [{"input_ids": torch.arange(n), "labels": torch.arange(1, n + 1)} for n in (32768, 4089)]
        batch = base.collate_fn(samples)
        self.assertNotIn("token_valid_mask", batch)
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 32768))
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 32768, 36857, 65536])
        for i, sample in enumerate(samples):
            for field in ("input_ids", "labels"):
                torch.testing.assert_close(batch[field][i, :sample[field].numel()], sample[field])
        self.assertTrue(torch.all(batch["labels"][1, 4089:] == -100))

    def test_required_mask_warns_on_explicit_opt_out(self) -> None:
        """The V4.1 collator must preserve both document and row padding even with load balancing."""
        trainer = TextTrainer.__new__(TextTrainer)

        def resolve_collator(**options):
            """Include the defaults filled by the YAML resolver."""
            return resolve_component(
                {"_target_": "hyper_parallel.data.batching.build_online_text_collate_fn", **options},
                annotation=Target, path="dataloader.collate_fn",
            )

        config = SimpleNamespace(
            dataset=SimpleNamespace(data_config={"max_seq_len": 4}),
            training=SimpleNamespace(global_batch_size=2, micro_batch_size=2),
            dataloader=SimpleNamespace(
                load_balance={},
                collate_fn=resolve_collator(emit_token_valid_mask=False),
            ),
        )
        trainer.base = SimpleNamespace(
            mesh=SimpleNamespace(dp_size=1, tp_size=2, cp_size=1), config=config,
            data_transform=DeepseekV41TextTransform(SimpleNamespace(eos_token_id=9), 4, sample_alignment_size=2),
        )
        with self.assertLogs("hyper_parallel.trainer.text_trainer", level="WARNING") as logs:
            trainer._build_collate_fn()
        self.assertIn("emit_token_valid_mask=false", logs.output[0])
        rows = [{"input_ids": torch.arange(n), "labels": torch.arange(n)} for n in (4, 2)]
        rows[0]["token_valid_mask"] = torch.tensor([True, True, True, False])
        expected = [[True, True, True, False], [True, True, False, False]]
        explicit_false = trainer.base.collate_fn(rows)
        self.assertEqual(explicit_false["token_valid_mask"].tolist(), expected)
        for options in ({}, {"emit_token_valid_mask": True}):
            config.dataloader.collate_fn = resolve_collator(**options)
            with self.assertNoLogs("hyper_parallel.trainer.text_trainer", level="WARNING"):
                trainer._build_collate_fn()
            torch.testing.assert_close(trainer.base.collate_fn(rows), explicit_false)

    def test_fixed_and_dynamic_loaders_preserve_full_and_short_rows(self) -> None:
        """Exercise both unbalanced loader paths with the two lengths from issue 43792."""
        samples = [{"input_ids": torch.arange(n), "labels": torch.arange(n)} for n in (32768, 4089)]
        collator = build_online_text_collate_fn(mesh_context=SimpleNamespace(tp_size=1, cp_size=1), max_seq_len=32768)
        for loader in (FixedBatchDataLoader(samples, batch_size=2, collate_fn=collator),
                       TokenBatchLoader(samples, batch_size=2, dp_world_size=1, collate_fn=collator,
                                        max_seq_len=32768, min_buffered_samples=1, repeat=False, drop_last=False)):
            with self.subTest(loader=type(loader).__name__):
                batch = next(iter(loader))
                self.assertEqual(tuple(batch["input_ids"].shape), (2, 32768))
                for index, sample in enumerate(samples):
                    length = sample["labels"].numel()
                    torch.testing.assert_close(batch["input_ids"][index, :length], sample["input_ids"])
                    torch.testing.assert_close(batch["labels"][index, :length], sample["labels"])
                    self.assertTrue(torch.all(batch["labels"][index, length:] == -100))
        self.assertFalse(collator.independent_rows)

    def test_fixed_text_packing_at_row_limit(self) -> None:
        """Exercise exact fit, overflow, and an oversized document with either padding policy."""
        for fixed_padding in (False, True):
            collate = build_online_text_collate_fn(pad_to_length=fixed_padding, max_seq_len=8)
            for lengths, expected_shape, boundaries in (
                    ((3, 5), (1, 8), [0, 3, 8]),
                    ((4, 5), (2, 8), [0, 4, 8, 13, 16]) if fixed_padding
                    else ((4, 5), (2, 5), [0, 4, 5, 10]),
            ):
                with self.subTest(fixed_padding=fixed_padding, lengths=lengths):
                    samples = [{"input_ids": torch.arange(n), "labels": torch.arange(n)} for n in lengths]
                    batch = next(iter(FixedBatchDataLoader(samples, batch_size=2, collate_fn=collate)))
                    self.assertEqual(tuple(batch["input_ids"].shape), expected_shape)
                    self.assertEqual(batch["cu_seq_lens"].tolist(), boundaries)
            sample = {"input_ids": torch.arange(9), "labels": torch.arange(9)}
            with self.assertRaisesRegex(ValueError, "exceeds"):
                next(iter(FixedBatchDataLoader([sample], batch_size=1, collate_fn=collate)))

    def test_default_loss_uses_aligned_trainer_token_count(self) -> None:
        """Feature: Packed supervision and the default loss use the same token count.
        Description: Exercise first-token-only, unshifted and empty local targets.
        Expectation: Postforward preserves valid CE and makes empty shards a connected zero.
        """
        trainer = BaseTrainer.__new__(BaseTrainer)
        trainer.loss_fn = ModelOutputLoss()
        trainer.mesh = SimpleNamespace(dp_cp_mesh=None, sequence_parallel=False, dp_size=1, cp_size=1)
        labels = torch.tensor([[2, -100, -100, -100]])
        for shifted, empty in ((True, False), (False, False), (True, True)):
            with self.subTest(shifted=shifted, empty=empty):
                targets = torch.full_like(labels, -100) if empty else labels
                loss_inputs = {"labels": targets}
                if shifted:
                    loss_inputs["shift_labels"] = targets
                aligned = targets if shifted else torch.nn.functional.pad(targets[..., 1:], (0, 1), value=-100)
                logits = torch.randn(1, 4, 8, requires_grad=True)
                raw_loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), aligned.flatten())
                counts = count_loss_token(loss_inputs)
                loss, _ = trainer.postforward(SimpleNamespace(loss=raw_loss), targets, current_token_counts=counts)
                loss.backward()
                if shifted and not empty:
                    torch.testing.assert_close(loss, raw_loss)
                    self.assertGreater(logits.grad.abs().sum().item(), 0)
                else:
                    torch.testing.assert_close(loss, torch.zeros_like(loss))
                    torch.testing.assert_close(logits.grad, torch.zeros_like(logits.grad))

    def test_template_logging_respects_monitor_switch(self) -> None:
        """Feature: Monitor template configuration.

        Description: Build text assets with the monitor and template switches.
        Expectation: Template logging requires both switches to be enabled.
        """
        self.assertFalse(DatasetMonitorConfig().log_first_rendered_template)
        for active, enabled in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(active=active, enabled=enabled):
                tokenizer = Mock(pretrained_model_name_or_path="/unused")
                assets = ModelAssetsConfig(chat_template="tokenizer", tokenizer=tokenizer)
                config = SimpleNamespace(
                    dataset=SimpleNamespace(model_assets=assets),
                    monitor=MonitorConfig(
                        enabled=active, datasets=DatasetMonitorConfig(log_first_rendered_template=enabled),
                    ),
                )
                trainer = TextTrainer.__new__(TextTrainer)
                trainer.base = SimpleNamespace(config=config, model_config=object())
                build = Mock()
                with patch.dict(TextTrainer._build_model_assets.__globals__, build_chat_template=build):
                    trainer._build_model_assets()
                build.assert_called_once_with(
                    "tokenizer", tokenizer.build.return_value,
                    chat_template_kwargs={}, log_first_rendered_template=active and enabled,
                )

    def test_forward_backward_dispatches_metric_hook_before_forward(self) -> None:
        """Send detached metric inputs before executing the model forward.

        Feature: Text Trainer micro-step callbacks.
        Description: Fetch one prepared batch and execute one forward-backward step.
        Expectation: Metric callback receives token metadata immediately before model execution.
        """
        events = []
        labels = torch.tensor([[1, 2, 3, 4], [5, 6, 7, -100]])
        model_inputs = {"input_ids": torch.ones(2, 4)}
        loss_inputs = {"labels": labels, "shift_labels": labels}

        def on_micro_step_begin(metric_inputs: dict[str, object]) -> None:
            """Record and validate the metric callback payload."""
            events.append("hook")
            token_count = int(metric_inputs["token_count"])
            self.assertEqual(token_count, 7, f"expected seven valid tokens, got={token_count}")

        def forward_backward_step(
                actual_model_inputs: dict[str, torch.Tensor],
                actual_loss_inputs: dict[str, torch.Tensor],
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            """Record model execution and validate forwarded batch identity."""
            events.append("forward")
            self.assertIs(
                actual_model_inputs,
                model_inputs,
                f"model input identity changed, got={actual_model_inputs!r}",
            )
            self.assertIs(
                actual_loss_inputs,
                loss_inputs,
                f"loss input identity changed, got={actual_loss_inputs!r}",
            )
            return torch.tensor(1.0), {"foundation_loss": torch.tensor(1.0)}

        def on_micro_step_end(metrics: dict[str, torch.Tensor]) -> None:
            """Record completion and verify the returned payload is forwarded unchanged."""
            events.append("end")
            self.assertEqual(float(metrics["foundation_loss"]), 1.0)

        base = SimpleNamespace(
            get_batch=Mock(return_value=(model_inputs, loss_inputs)),
            on_micro_step_begin=Mock(side_effect=on_micro_step_begin),
            on_micro_step_end=Mock(side_effect=on_micro_step_end),
            forward_backward_step=Mock(side_effect=forward_backward_step),
        )
        trainer = TextTrainer.__new__(TextTrainer)
        trainer.base = base

        loss, loss_dict = trainer.forward_backward_step(iter(()))

        self.assertEqual(events, ["hook", "forward", "end"], f"expected lifecycle hook order, got={events}")
        base.on_micro_step_end.assert_called_once_with(loss_dict)
        self.assertEqual(float(loss), 1.0, f"expected loss 1.0, got={float(loss)}")
        self.assertEqual(
            float(loss_dict["foundation_loss"]),
            1.0,
            f"expected foundation loss 1.0, got={float(loss_dict['foundation_loss'])}",
        )

    def test_base_micro_step_end_dispatches_state_payload_and_context(self) -> None:
        """The shared dispatcher forwards one unchanged payload to every registered callback."""
        base = BaseTrainer.__new__(BaseTrainer)
        base.state = object()
        callbacks = [Mock(), Mock()]
        base._callbacks = callbacks
        metrics = {"router_aux_loss": torch.tensor(0.25)}
        base.on_micro_step_end(metrics, micro_step=3)
        for callback in callbacks:
            callback.on_micro_step_end.assert_called_once_with(base.state, loss_dict=metrics, micro_step=3)
            self.assertIs(callback.on_micro_step_end.call_args.kwargs["loss_dict"], metrics)

    def test_failed_forward_backward_does_not_dispatch_micro_step_end(self) -> None:
        """A failed microstep propagates its error without emitting a completion event."""
        base = SimpleNamespace(
            get_batch=Mock(return_value=({"input_ids": torch.ones(1, 3)},
                                        {"labels": torch.tensor([[1, 2, 3]])})),
            on_micro_step_begin=Mock(),
            forward_backward_step=Mock(side_effect=RuntimeError("microstep failed")),
            on_micro_step_end=Mock(),
        )
        trainer = TextTrainer.__new__(TextTrainer)
        trainer.base = base
        with self.assertRaisesRegex(RuntimeError, "microstep failed"):
            trainer.forward_backward_step(iter(()))
        base.on_micro_step_begin.assert_called_once()
        base.on_micro_step_end.assert_not_called()




if __name__ == "__main__":
    unittest.main()
