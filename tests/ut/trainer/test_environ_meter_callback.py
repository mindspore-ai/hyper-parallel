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
"""Unit tests for Trainer environment and throughput metrics."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import hyper_parallel.trainer.callbacks.environ_meter_callback as environ_meter_module
from hyper_parallel.trainer.callbacks.environ_meter_callback import EnvironMeterCallback
from hyper_parallel.trainer.runtime.monitor.flops import transformer_blocks
from hyper_parallel.trainer.state import TrainerState


class _NoItemScalar:
    """Represent a device scalar whose host conversion is forbidden."""

    def detach(self) -> "_NoItemScalar":
        """Return a detached scalar view."""
        return self

    def clone(self) -> "_NoItemScalar":
        """Return an independently owned scalar."""
        return _NoItemScalar()

    def item(self) -> float:
        """Fail if metric collection synchronizes the scalar to the host."""
        raise AssertionError("micro-step metric collection must not call item()")


class TestEnvironMeterCallback(unittest.TestCase):
    """Verify token throughput uses streamed, prepared text batches."""

    @staticmethod
    def _build_trainer(mesh: object = None) -> SimpleNamespace:
        """Build the callback's minimal Trainer dependency surface."""
        return SimpleNamespace(
            mesh=mesh,
            model=torch.nn.Linear(1, 1),
            lr_scheduler=None,
            optimizer=SimpleNamespace(param_groups=[{"lr": 0.001}]),
        )

    @patch.object(environ_meter_module, "get_device_type", return_value="cpu")
    @patch.object(environ_meter_module, "get_world_size_safe", return_value=1)
    def test_monitor_switches_control_flops_for_dense_and_moe(self, mock_world: Mock, mock_device: Mock) -> None:
        """Feature: FLOPs controls. Description: Dense/MoE switch combinations. Expectation: Both switches required."""
        del mock_world, mock_device
        for experts in (0, 4):
            for enabled, log_tflops in ((False, True), (True, False), (True, True)):
                with self.subTest(experts=experts, monitor=enabled, log_tflops=log_tflops), \
                        patch.object(environ_meter_module.time, "perf_counter", side_effect=(10.0, 12.0)):
                    trainer = self._build_trainer()
                    trainer.config = SimpleNamespace(monitor=SimpleNamespace(enabled=True, log_tflops=True))
                    trainer.config.monitor.enabled = enabled
                    trainer.config.monitor.log_tflops = log_tflops
                    trainer.model_config = self._build_tflops_model_config()
                    trainer.model_config.num_experts = experts
                    trainer.monitor = Mock(enabled=enabled)
                    trainer.monitor.end_step.return_value = {}
                    callback = EnvironMeterCallback(trainer)
                    state = TrainerState(global_step=1)
                    callback.on_step_begin(state)
                    callback.on_micro_step_begin(state, {"input_ids": torch.ones(1, 4)})
                    callback.on_step_end(state, loss=1.0, loss_dict=None, grad_norm=0.5)
                    active = enabled and log_tflops
                    self.assertEqual("performance/tflops_per_device" in trainer.step_env_metrics, active)
                    self.assertEqual(trainer.monitor.record_flops.call_count, int(active))
                    if active:
                        self.assertGreater(trainer.step_env_metrics["performance/tflops_per_device"], 0)

    @patch.object(environ_meter_module, "get_device_type", return_value="cpu")
    @patch.object(environ_meter_module, "get_world_size_safe", return_value=1)
    def test_step_global_metrics_bypass_callback_reduction(self, mock_world: Mock, mock_device: Mock) -> None:
        """Do not reduce or microbatch-average the already weighted Indexer objective."""
        del mock_world, mock_device
        trainer = self._build_trainer()
        trainer.step_global_metrics = {"training/indexer_kl_loss": 0.125}
        meter = EnvironMeterCallback(trainer)
        state = TrainerState(global_step=2)
        meter.on_step_begin(state)
        with patch.object(meter, "_reduce", wraps=meter._reduce) as reduce:
            meter.on_step_end(state, loss=4., loss_dict={}, grad_norm=1.)
        self.assertEqual(trainer.step_train_metrics["training/indexer_kl_loss"], 0.125)
        self.assertEqual(trainer.step_env_metrics["training/indexer_kl_loss"], 0.125)
        self.assertNotIn(0.125, [call.args[0] for call in reduce.call_args_list])

    @patch.object(environ_meter_module, "get_device_type", return_value="cpu")
    @patch.object(environ_meter_module, "get_world_size_safe", return_value=1)
    def test_registered_metrics_average_observed_microbatches(self, mock_world: Mock, mock_device: Mock) -> None:
        """Average registered observations while preserving counts and training losses."""
        del mock_world, mock_device
        trainer = self._build_trainer()
        callback = EnvironMeterCallback(trainer, microbatch_mean_metrics=("router_aux_loss", "quality"))
        state = TrainerState(global_step=1)
        callback.on_step_begin(state)
        first_aux = torch.tensor(1.0, requires_grad=True)
        callback.on_micro_step_end(state, {"router_aux_loss": first_aux, "quality": 2.0, "token_count": 2})
        with torch.no_grad():
            first_aux.fill_(9.0)
        callback.on_micro_step_end(state, {})
        callback.on_micro_step_end(state, {"router_aux_loss": torch.tensor(3.0), "quality": 6.0, "token_count": 8})
        totals = {"router_aux_loss": 4.0, "quality": 8.0, "token_count": 10, "foundation_loss": 2.5}
        callback.on_step_end(state, loss=2.5, loss_dict=totals, grad_norm=1.0)
        expected = {"router_aux_loss": 2.0, "quality": 4.0, "token_count": 10.0, "foundation_loss": 2.5}
        observed = {name: trainer.step_env_metrics[f"training/{name}"] for name in expected}
        self.assertEqual(observed, expected, f"expected aggregation={expected}, got={observed}")
        means = vars(callback)["_local_mean_metrics"]
        self.assertEqual(means, {}, f"expected step-end scalar release, got={means}")

        callback.on_step_begin(state)
        callback.on_micro_step_end(state, {"router_aux_loss": torch.tensor(0.0)})
        callback.on_step_end(state, loss=1.0, loss_dict={"router_aux_loss": 0.0}, grad_norm=1.0)
        observed = trainer.step_env_metrics["training/router_aux_loss"]
        self.assertEqual(observed, 0.0, f"expected zero AUX on the next step, got={observed}")

        callback.on_step_begin(state)
        callback.on_step_end(state, loss=1.0, loss_dict={"router_aux_loss": 9.0}, grad_norm=1.0)
        observed = trainer.step_env_metrics["training/router_aux_loss"]
        self.assertEqual(observed, 9.0, f"expected supplied step value without observations, got={observed}")

    @patch.object(environ_meter_module, "get_device_type", return_value="cpu")
    @patch.object(environ_meter_module, "get_world_size_safe", return_value=1)
    @patch.object(environ_meter_module.time, "perf_counter", side_effect=(10.0, 12.0))
    def test_micro_step_publishes_nonzero_token_throughput(
            self,
            mock_time: Mock,
            mock_world_size: Mock,
            mock_device_type: Mock,
    ) -> None:
        """Publish the accumulated micro-step token count as throughput.

        Feature: Trainer throughput metrics.
        Description: Stream a prepared text micro-batch into the environment meter.
        Expectation: Step tokens and tokens per second are positive and scalar state is released.
        """
        del mock_time, mock_world_size, mock_device_type
        trainer = self._build_trainer()
        callback = EnvironMeterCallback(trainer)
        state = TrainerState(global_step=1, epoch=0)

        callback.on_step_begin(state)
        callback.on_micro_step_begin(
            state,
            {
                "input_ids": torch.ones(2, 4),
                "token_count": torch.tensor(6),
            },
        )
        callback.on_step_end(state, loss=1.0, loss_dict=None, grad_norm=0.5)

        metrics = trainer.step_env_metrics
        self.assertEqual(
            metrics["data/step_tokens"],
            6.0,
            f"expected six accumulated tokens, got={metrics['data/step_tokens']}",
        )
        self.assertEqual(
            metrics["performance/tokens_per_second"],
            3.0,
            f"expected three tokens per second, got={metrics['performance/tokens_per_second']}",
        )
        step_tokens = vars(callback)["_local_step_tokens"]
        self.assertIsNone(
            step_tokens,
            f"step token scalar must be released after publishing, got={step_tokens!r}",
        )

    def test_micro_step_avoids_host_conversion_and_step_begin_resets(self) -> None:
        """Keep device token scalars asynchronous and clear them at the next step.

        Feature: Environment meter memory lifecycle.
        Description: Accumulate a detached scalar that rejects host conversion and begin a new step.
        Expectation: Accumulation avoids item calls and the next step clears prior scalar state.
        """
        callback = EnvironMeterCallback(self._build_trainer(), microbatch_mean_metrics=("quality",))
        state = TrainerState(global_step=0, epoch=0)

        callback.on_step_begin(state)
        callback.on_micro_step_begin(
            state,
            {"token_count": _NoItemScalar()},
        )
        callback.on_micro_step_end(state, {"quality": _NoItemScalar()})

        step_tokens = vars(callback)["_local_step_tokens"]
        self.assertIsInstance(
            step_tokens,
            _NoItemScalar,
            f"expected detached scalar state, got={step_tokens!r}",
        )
        callback.on_step_begin(state)
        step_tokens = vars(callback)["_local_step_tokens"]
        self.assertIsNone(
            step_tokens,
            f"new step must release prior scalar state, got={step_tokens!r}",
        )

    @patch.object(environ_meter_module, "get_device_type", return_value="cpu")
    @patch.object(environ_meter_module, "get_world_size_safe", return_value=4)
    @patch.object(environ_meter_module, "all_reduce")
    @patch.object(environ_meter_module.time, "perf_counter", side_effect=(10.0, 12.0))
    def test_context_parallel_reduction_does_not_duplicate_samples(
            self,
            mock_time: Mock,
            mock_all_reduce: Mock,
            mock_world_size: Mock,
            mock_device_type: Mock,
    ) -> None:
        """Sum CP-sharded tokens while counting each logical sample once.

        Feature: Context-parallel throughput accounting.
        Description: Reduce local token and sample counts over a mocked DP+CP group.
        Expectation: Tokens sum across ranks while CP-replicated samples are counted once.
        """
        del mock_time, mock_world_size, mock_device_type
        mock_all_reduce.side_effect = lambda value, op, group: float(value) * 4 if op == "sum" else float(value)
        mesh = SimpleNamespace(dp_cp_mesh=None, cp_size=2)
        trainer = self._build_trainer(mesh=mesh)
        callback = EnvironMeterCallback(trainer)
        state = TrainerState(global_step=1, epoch=0)

        callback.on_step_begin(state)
        callback.on_micro_step_begin(
            state,
            {
                "input_ids": torch.ones(2, 4),
                "token_count": torch.tensor(6),
            },
        )
        callback.on_step_end(state, loss=1.0, loss_dict=None, grad_norm=0.5)

        metrics = trainer.step_env_metrics
        self.assertEqual(
            metrics["data/step_tokens"],
            24.0,
            f"expected tokens summed across DP+CP, got={metrics['data/step_tokens']}",
        )
        self.assertEqual(
            metrics["data/step_samples"],
            4.0,
            f"expected CP replicas removed from samples, got={metrics['data/step_samples']}",
        )

    @staticmethod
    def _build_tflops_model_config() -> SimpleNamespace:
        """Build a miniature Qwen3-MoE config so the estimator returns a value."""
        return SimpleNamespace(
            model_type="qwen3_moe",
            hidden_size=8,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            intermediate_size=16,
            moe_intermediate_size=4,
            num_experts=4,
            num_experts_per_tok=1,
            vocab_size=32,
            hidden_act="silu",
            mlp_only_layers=[],
            decoder_sparse_step=1,
        )

    @patch.object(environ_meter_module, "get_device_type", return_value="cpu")
    @patch.object(environ_meter_module, "get_world_size_safe", return_value=1)
    @patch.object(environ_meter_module.time, "perf_counter", side_effect=(10.0, 12.0))
    def test_tflops_metric_stays_opt_in(
            self,
            mock_time: Mock,
            mock_world_size: Mock,
            mock_device_type: Mock,
    ) -> None:
        """Keep the throughput metric absent unless the switch is enabled.

        Feature: Optional per-device TFLOP/s metrics.
        Description: Complete one step on a supported model with ``log_tflops`` unset.
        Expectation: No ``performance/tflops_per_device`` key is published.
        """
        del mock_time, mock_world_size, mock_device_type
        trainer = self._build_trainer()
        trainer.config = SimpleNamespace(training=SimpleNamespace())
        trainer.model_config = self._build_tflops_model_config()
        callback = EnvironMeterCallback(trainer)
        state = TrainerState(global_step=1, epoch=0)

        callback.on_step_begin(state)
        callback.on_micro_step_begin(
            state,
            {"input_ids": torch.ones(2, 4), "token_count": torch.tensor(6)},
        )
        callback.on_step_end(state, loss=1.0, loss_dict=None, grad_norm=0.5)

        metrics = trainer.step_env_metrics
        self.assertNotIn(
            "performance/tflops_per_device",
            metrics,
            f"tflops reporting must be opt-in, got keys={sorted(metrics)}",
        )

    @patch.object(environ_meter_module, "get_device_type", return_value="cpu")
    @patch.object(environ_meter_module, "get_world_size_safe", return_value=4)
    @patch.object(environ_meter_module, "all_reduce")
    @patch.object(environ_meter_module.time, "perf_counter", side_effect=(10.0, 12.0))
    def test_tflops_metric_divides_global_work_by_devices(
            self,
            mock_time: Mock,
            mock_all_reduce: Mock,
            mock_world_size: Mock,
            mock_device_type: Mock,
    ) -> None:
        """Publish cluster work per device using reduced input tokens and step time.

        Feature: Optional per-device TFLOP/s metrics.
        Description: Complete one step of a two-layer Qwen3-MoE across four mocked devices.
        Expectation: The metric equals step FLOPs / (step_time * world_size) / 1e12.
        """
        del mock_time, mock_world_size, mock_device_type
        mock_all_reduce.side_effect = lambda value, op, group: float(value) * 4 if op == "sum" else float(value)
        model_config = self._build_tflops_model_config()
        trainer = self._build_trainer()
        trainer.config = SimpleNamespace(monitor=SimpleNamespace(enabled=True, log_tflops=True))
        trainer.model_config = model_config
        callback = EnvironMeterCallback(trainer)
        state = TrainerState(global_step=1, epoch=0)

        callback.on_step_begin(state)
        callback.on_micro_step_begin(
            state,
            {"input_ids": torch.ones(2, 4), "token_count": torch.tensor(6)},
        )
        callback.on_step_end(state, loss=1.0, loss_dict=None, grad_norm=0.5)

        # ``input_ids`` covers 2*4 tokens whose two sequences are four long, so
        # each of the four ranks contributes (8, 32) before the DP+CP reduction.
        expected_flops = sum(transformer_blocks(model_config).estimate(4 * 8.0, 4 * 32.0).values())
        expected = expected_flops / (2.0 * 4) / 1e12
        metrics = trainer.step_env_metrics
        self.assertIn(
            "performance/tflops_per_device",
            metrics,
            f"enabled tflops reporting must publish a metric, got keys={sorted(metrics)}",
        )
        self.assertAlmostEqual(
            metrics["performance/tflops_per_device"],
            expected,
            delta=expected * 1e-9,
            msg=(
                "expected cluster work divided by step time and devices, "
                f"got={metrics['performance/tflops_per_device']}, expected={expected}"
            ),
        )

    @patch.object(environ_meter_module, "get_device_type", return_value="cpu")
    @patch.object(environ_meter_module, "get_world_size_safe", return_value=1)
    @patch.object(environ_meter_module, "all_reduce")
    @patch.object(environ_meter_module.time, "perf_counter", side_effect=(10.0, 12.0))
    def test_tflops_metric_counts_prompt_tokens_excluded_from_loss(
            self,
            mock_time: Mock,
            mock_all_reduce: Mock,
            mock_world_size: Mock,
            mock_device_type: Mock,
    ) -> None:
        """Charge FLOPs for masked prompt tokens that the loss token count drops.

        Feature: Optional per-device TFLOP/s metrics.
        Description: Feed one length-8 sequence whose loss token count is only 2.
        Expectation: FLOPs use all eight input tokens while throughput keeps the loss count.
        """
        del mock_time, mock_all_reduce, mock_world_size, mock_device_type
        model_config = self._build_tflops_model_config()
        trainer = self._build_trainer()
        trainer.config = SimpleNamespace(monitor=SimpleNamespace(enabled=True, log_tflops=True))
        trainer.model_config = model_config
        callback = EnvironMeterCallback(trainer)
        state = TrainerState(global_step=1, epoch=0)

        callback.on_step_begin(state)
        callback.on_micro_step_begin(
            state,
            {"input_ids": torch.ones(1, 8), "token_count": torch.tensor(2)},
        )
        callback.on_step_end(state, loss=1.0, loss_dict=None, grad_norm=0.5)

        expected = sum(transformer_blocks(model_config).estimate(8.0, 64.0).values()) / 2.0 / 1e12
        metrics = trainer.step_env_metrics
        self.assertAlmostEqual(
            metrics["performance/tflops_per_device"],
            expected,
            delta=expected * 1e-9,
            msg=(
                "prompt tokens masked out of the loss still consume model FLOPs, "
                f"got={metrics['performance/tflops_per_device']}, expected={expected}"
            ),
        )
        self.assertEqual(
            metrics["data/step_tokens"],
            2.0,
            f"loss token accounting must stay unchanged, got={metrics['data/step_tokens']}",
        )
        self.assertEqual(
            metrics["performance/tokens_per_second"],
            1.0,
            "tokens per second must keep using loss tokens, "
            f"got={metrics['performance/tokens_per_second']}",
        )

    @patch.object(environ_meter_module, "get_device_type", return_value="cpu")
    @patch.object(environ_meter_module, "get_world_size_safe", return_value=1)
    @patch.object(environ_meter_module, "all_reduce")
    @patch.object(environ_meter_module.time, "perf_counter", side_effect=(10.0, 12.0))
    def test_tflops_metric_accumulates_squared_sequence_lengths(
            self,
            mock_time: Mock,
            mock_all_reduce: Mock,
            mock_world_size: Mock,
            mock_device_type: Mock,
    ) -> None:
        """Accumulate every sequence's attention boundary instead of a mean length.

        Feature: Optional per-device TFLOP/s metrics.
        Description: Stream two micro-batches whose attention masks keep 4 and 2 tokens.
        Expectation: FLOPs use sum(S)=6 and sum(S**2)=20, above the mean-length value.
        """
        del mock_time, mock_all_reduce, mock_world_size, mock_device_type
        model_config = self._build_tflops_model_config()
        trainer = self._build_trainer()
        trainer.config = SimpleNamespace(monitor=SimpleNamespace(enabled=True, log_tflops=True))
        trainer.model_config = model_config
        callback = EnvironMeterCallback(trainer)
        state = TrainerState(global_step=1, epoch=0)

        callback.on_step_begin(state)
        callback.on_micro_step_begin(
            state,
            {
                "input_ids": torch.ones(1, 4),
                "attention_mask": torch.ones(1, 4, dtype=torch.int32),
            },
        )
        callback.on_micro_step_begin(
            state,
            {
                "input_ids": torch.ones(1, 4),
                "attention_mask": torch.tensor([[1, 1, 0, 0]], dtype=torch.int32),
            },
        )
        callback.on_step_end(state, loss=1.0, loss_dict=None, grad_norm=0.5)

        expected = sum(transformer_blocks(model_config).estimate(6.0, 20.0).values()) / 2.0 / 1e12
        mean_length_only = sum(transformer_blocks(model_config).estimate(6.0, 6.0 * 3.0).values()) / 2.0 / 1e12
        metrics = trainer.step_env_metrics
        self.assertAlmostEqual(
            metrics["performance/tflops_per_device"],
            expected,
            delta=expected * 1e-9,
            msg=(
                "expected sum(S**2) attention work, "
                f"got={metrics['performance/tflops_per_device']}, expected={expected}"
            ),
        )
        self.assertGreater(
            metrics["performance/tflops_per_device"],
            mean_length_only,
            "averaging the sequence lengths must underestimate attention work, "
            f"got={metrics['performance/tflops_per_device']} against {mean_length_only}",
        )

    @patch.object(environ_meter_module, "get_device_type", return_value="cpu")
    @patch.object(environ_meter_module, "get_world_size_safe", return_value=1)
    @patch.object(environ_meter_module.time, "perf_counter", side_effect=(10.0, 12.0))
    def test_tflops_metric_uses_packed_sequence_boundaries(
            self,
            mock_time: Mock,
            mock_world_size: Mock,
            mock_device_type: Mock,
    ) -> None:
        """Use ``cu_seq_lens`` boundaries when a row packs several sequences.

        Feature: Optional per-device TFLOP/s metrics.
        Description: Pack two sequences of length 2 and 4 into one length-6 row.
        Expectation: FLOPs use sum(S)=6 and sum(S**2)=20 instead of 6**2.
        """
        del mock_time, mock_world_size, mock_device_type
        model_config = self._build_tflops_model_config()
        trainer = self._build_trainer()
        trainer.config = SimpleNamespace(monitor=SimpleNamespace(enabled=True, log_tflops=True))
        trainer.model_config = model_config
        callback = EnvironMeterCallback(trainer)
        state = TrainerState(global_step=1, epoch=0)

        callback.on_step_begin(state)
        callback.on_micro_step_begin(
            state,
            {
                "input_ids": torch.ones(1, 6),
                "cu_seq_lens": torch.tensor([0, 2, 6], dtype=torch.int32),
            },
        )
        callback.on_step_end(state, loss=1.0, loss_dict=None, grad_norm=0.5)

        expected = sum(transformer_blocks(model_config).estimate(6.0, 20.0).values()) / 2.0 / 1e12
        metrics = trainer.step_env_metrics
        self.assertAlmostEqual(
            metrics["performance/tflops_per_device"],
            expected,
            delta=expected * 1e-9,
            msg=(
                "packed rows must charge each segment, "
                f"got={metrics['performance/tflops_per_device']}, expected={expected}"
            ),
        )

    @patch.object(environ_meter_module, "get_device_type", return_value="cpu")
    @patch.object(environ_meter_module, "get_world_size_safe", return_value=2)
    @patch.object(environ_meter_module, "all_reduce")
    @patch.object(environ_meter_module.time, "perf_counter", side_effect=(10.0, 12.0))
    def test_tflops_metric_preserves_packed_boundaries_under_context_parallelism(
            self,
            mock_time: Mock,
            mock_all_reduce: Mock,
            mock_world_size: Mock,
            mock_device_type: Mock,
    ) -> None:
        """Preserve global packed sequence squares after DP+CP reduction.

        Feature: Optional per-device TFLOP/s metrics.
        Description: CP=2 splits a packed row containing length-4 and length-8 sequences.
        Expectation: Global squared lengths remain 4**2 + 8**2 = 80, rather than 12**2.
        """
        del mock_time, mock_world_size, mock_device_type
        mock_all_reduce.side_effect = lambda value, op, group: float(value) * 2 if op == "sum" else float(value)
        model_config = self._build_tflops_model_config()
        mesh = SimpleNamespace(dp_cp_mesh=None, cp_size=2)
        trainer = self._build_trainer(mesh=mesh)
        trainer.config = SimpleNamespace(monitor=SimpleNamespace(enabled=True, log_tflops=True))
        trainer.model_config = model_config
        callback = EnvironMeterCallback(trainer)
        state = TrainerState(global_step=1, epoch=0)

        callback.on_step_begin(state)
        callback.on_micro_step_begin(
            state,
            {
                "input_ids": torch.ones(1, 6),
                # CP shards retain global packing boundaries.
                "cu_seq_lens": torch.tensor([0, 4, 12], dtype=torch.int32),
            },
        )
        callback.on_step_end(state, loss=1.0, loss_dict=None, grad_norm=0.5)

        expected = sum(transformer_blocks(model_config).estimate(12.0, 80.0).values()) / 2.0 / 2 / 1e12
        metrics = trainer.step_env_metrics
        self.assertAlmostEqual(
            metrics["performance/tflops_per_device"],
            expected,
            delta=expected * 1e-9,
            msg=(
                "context parallelism must restore the per-sequence square, "
                f"got={metrics['performance/tflops_per_device']}, expected={expected}"
            ),
        )

    @patch.object(environ_meter_module, "get_device_type", return_value="cpu")
    @patch.object(environ_meter_module, "get_world_size_safe", return_value=1)
    @patch.object(environ_meter_module.time, "perf_counter", side_effect=(10.0, 12.0))
    def test_tflops_metric_skips_unsupported_models(
            self,
            mock_time: Mock,
            mock_world_size: Mock,
            mock_device_type: Mock,
    ) -> None:
        """Skip models the estimator does not support instead of guessing.

        Feature: Optional per-device TFLOP/s metrics.
        Description: Enable ``log_tflops`` with missing structural model dimensions.
        Expectation: The step publishes no FLOPs metric.
        """
        del mock_time, mock_world_size, mock_device_type
        trainer = self._build_trainer()
        trainer.config = SimpleNamespace(monitor=SimpleNamespace(enabled=True, log_tflops=True))
        trainer.model_config = SimpleNamespace(model_type="llama")
        callback = EnvironMeterCallback(trainer)
        state = TrainerState(global_step=1, epoch=0)

        callback.on_step_begin(state)
        callback.on_micro_step_begin(
            state,
            {"input_ids": torch.ones(2, 4), "token_count": torch.tensor(6)},
        )
        callback.on_step_end(state, loss=1.0, loss_dict=None, grad_norm=0.5)

        metrics = trainer.step_env_metrics
        self.assertNotIn(
            "performance/tflops_per_device",
            metrics,
            f"unsupported models must not report FLOPs, got keys={sorted(metrics)}",
        )

    @patch.object(environ_meter_module, "get_device_type", return_value="cpu")
    @patch.object(environ_meter_module, "get_world_size_safe", return_value=1)
    @patch.object(environ_meter_module.time, "perf_counter", side_effect=(10.0, 12.0))
    def test_tflops_metric_ignores_empty_input_geometry(
            self,
            mock_time: Mock,
            mock_world_size: Mock,
            mock_device_type: Mock,
    ) -> None:
        """Treat a batch with no tokens as having no geometry to charge.

        Feature: Optional per-device TFLOP/s metrics.
        Description: Stream a micro-batch whose ``input_ids`` has an empty row.
        Expectation: Nothing is charged, so the step publishes no FLOPs metric.
        """
        del mock_time, mock_world_size, mock_device_type
        trainer = self._build_trainer()
        trainer.config = SimpleNamespace(monitor=SimpleNamespace(enabled=True, log_tflops=True))
        trainer.model_config = self._build_tflops_model_config()
        callback = EnvironMeterCallback(trainer)
        state = TrainerState(global_step=1, epoch=0)

        callback.on_step_begin(state)
        callback.on_micro_step_begin(state, {"input_ids": torch.ones(0, 4)})
        callback.on_step_end(state, loss=1.0, loss_dict=None, grad_norm=0.5)

        self.assertIsNone(
            getattr(callback, "_batch_input_geometry")({"input_ids": torch.ones(0, 4)}),
            "an empty input must not produce geometry",
        )
        metrics = trainer.step_env_metrics
        self.assertNotIn(
            "performance/tflops_per_device",
            metrics,
            f"a token-free step must not report FLOPs, got keys={sorted(metrics)}",
        )

    @patch.object(environ_meter_module, "get_device_type", return_value="cpu")
    @patch.object(environ_meter_module, "get_world_size_safe", return_value=1)
    @patch.object(environ_meter_module.time, "perf_counter", side_effect=(10.0, 12.0))
    def test_tflops_metric_requires_tokens(
            self,
            mock_time: Mock,
            mock_world_size: Mock,
            mock_device_type: Mock,
    ) -> None:
        """Avoid publishing a throughput for a step that consumed no tokens.

        Feature: Optional per-device TFLOP/s metrics.
        Description: Enable ``log_tflops`` and complete a step without any micro-batch.
        Expectation: The step publishes no FLOPs metric instead of zero or NaN.
        """
        del mock_time, mock_world_size, mock_device_type
        trainer = self._build_trainer()
        trainer.config = SimpleNamespace(monitor=SimpleNamespace(enabled=True, log_tflops=True))
        trainer.model_config = self._build_tflops_model_config()
        callback = EnvironMeterCallback(trainer)
        state = TrainerState(global_step=1, epoch=0)

        callback.on_step_begin(state)
        callback.on_step_end(state, loss=1.0, loss_dict=None, grad_norm=0.5)

        metrics = trainer.step_env_metrics
        self.assertNotIn(
            "performance/tflops_per_device",
            metrics,
            f"a token-free step must not report FLOPs, got keys={sorted(metrics)}",
        )


    @patch.object(environ_meter_module, "get_world_size_safe", return_value=1)
    @patch.object(environ_meter_module, "get_device_type", return_value="npu")
    def test_pp1_step_end_does_not_synchronize_device(self, mock_device_type: Mock, mock_world: Mock) -> None:
        """Keep the default PP1 metric callback free of device-level synchronization."""
        del mock_device_type, mock_world
        device = SimpleNamespace(
            synchronize=Mock(), max_memory_allocated=Mock(return_value=0), max_memory_reserved=Mock(return_value=0),
        )
        trainer = self._build_trainer(mesh=SimpleNamespace(pp_size=1, pp_mesh=None))
        callback = EnvironMeterCallback(trainer)
        state = TrainerState(global_step=1)
        with patch.object(environ_meter_module, "get_torch_device", return_value=device):
            callback.on_step_begin(state)
            callback.on_step_end(state, loss=1.0, loss_dict=None, grad_norm=0.5)
        device.synchronize.assert_not_called()

    @patch.object(environ_meter_module, "get_world_size_safe", return_value=1)
    @patch.object(environ_meter_module, "get_device_type", return_value="npu")
    def test_pp_step_end_synchronizes_device_once(self, mock_device_type: Mock, mock_world: Mock) -> None:
        """Bound cross-stage step timing with one device synchronization when PP is active."""
        del mock_device_type, mock_world
        device = SimpleNamespace(
            synchronize=Mock(), max_memory_allocated=Mock(return_value=0), max_memory_reserved=Mock(return_value=0),
        )
        mesh = SimpleNamespace(pp_size=2, pp_mesh=SimpleNamespace(get_group=Mock(return_value=object())))
        trainer = self._build_trainer(mesh=mesh)
        callback = EnvironMeterCallback(trainer)
        state = TrainerState(global_step=1)
        with patch.object(environ_meter_module, "get_torch_device", return_value=device):
            callback.on_step_begin(state)
            callback.on_step_end(state, loss=1.0, loss_dict=None, grad_norm=0.5)
        device.synchronize.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
