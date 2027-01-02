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
"""Unit tests for trainer lifecycle cleanup."""

import importlib
import io
import logging
import unittest
from contextlib import ExitStack, redirect_stderr
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call, patch

import torch

from hyper_parallel.models.deepseek_v41.deepseek_v41_spec import DeepseekV41HostState
from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.components.modules.linear import Linear, LowPrecisionLinear
from hyper_parallel.components.optim import AdamW, Muon, Sinkhorn
from hyper_parallel.components.quantization.config import LowPrecisionConfig
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.core.optimizer.optimizer import DEFER_REPLICA_PLANNING
from hyper_parallel.trainer.config.replacement import ReplacementTarget
from hyper_parallel.trainer.runtime import pipeline
from tests.common.mark_utils import arg_mark

base_module = importlib.import_module("hyper_parallel.trainer.base")


class TestBaseTrainerCallbacks(unittest.TestCase):
    """Checkpoint callback identity is shared by dispatch and recovery integration."""

    def test_replica_optimizer_defaults(self) -> None:
        """Activate replica sharding for dense or expert replication while preserving local training."""
        for builder, dense, expert, enabled, recovery, expected in (
                (AdamW, 1, False, True, False, False), (AdamW, 2, False, True, False, True),
                (Muon, 1, True, True, False, True), (Muon, 2, True, False, False, False),
                (Muon, 2, True, True, True, False), (Sinkhorn, 2, True, True, False, False),
                (object, 2, False, True, False, False)):
            with self.subTest(builder=builder, dense=dense, expert=expert, enabled=enabled, recovery=recovery):
                trainer = MagicMock()
                trainer.mesh.dp_replicate_size = dense
                trainer.mesh.vdp_replicate_size = 1
                trainer.mesh.fsdp_moe_mesh.mesh_dim_names = ("edp_replicate", "edp_shard") if expert else ()
                trainer.config.training.low_precision.enabled = False
                trainer.config.compile.selects_graph_compiler.return_value = False
                trainer.config.optimizer.replica_dedup = base_module.ReplicaDedupConfig(enabled=enabled)
                trainer.config.optimizer.fp32_main_params = False
                trainer.config.optimizer.swap.enabled = False
                target = trainer.config.optimizer.target
                target.callable = builder
                raw = target.build.return_value.get_optimizer.return_value
                target.build.side_effect = partial(self._check_planning, expected, target.build.return_value)
                with patch.object(base_module, "get_model_external_state", return_value=None), \
                        patch.object(base_module, "is_recovery_enabled", return_value=recovery), \
                        patch.object(base_module, "ShardedOptimizer") as wrapper:
                    base_module.BaseTrainer._build_optimizer(trainer)
                self.assertIs(trainer.optimizer, wrapper.return_value if expected else raw)

    def _check_planning(self, expected: bool, builder: Any, **_kwargs: Any) -> Any:
        self.assertIs(DEFER_REPLICA_PLANNING.get(), expected)
        return builder

    def test_fp32_graph_resume_defers_optimizer_binding(self) -> None:
        """Feature: FP32 master weights can resume after graph compilation.

        Description: Build an optimizer with FP32 masters and full checkpoint restore enabled.
        Expectation: Defer allocation to the graph binding hook instead of rejecting restore.
        """
        trainer = MagicMock()
        trainer.config.compile.selects_graph_compiler.return_value = True
        trainer.config.training.low_precision.enabled = False
        trainer.config.plan_overrides = ()
        trainer.config.optimizer.fp32_main_params = True
        trainer.config.optimizer.swap.enabled = False
        trainer.config.checkpoint.restore_from = "checkpoint"
        trainer.config.checkpoint.restore_optimizer = True
        raw = trainer.config.optimizer.target.build.return_value.get_optimizer.return_value
        with patch.object(base_module, "get_model_external_state", return_value=None), \
                patch.object(base_module, "Float16OptimizerWithFloat16Params") as wrap:
            base_module.BaseTrainer._build_optimizer(trainer)
        raw.defer_parameter_binding.assert_called_once_with()
        wrap.assert_called_once_with(raw, trainer.model)
        self.assertTrue(trainer._optimizer_needs_layouts)
        self.assertIs(trainer.optimizer, wrap.return_value)

    def test_step_loss_readout_preserves_python_sum_order(self) -> None:
        """Retain small contributions between large cancelling float32 terms and handle varying metric keys."""
        rows = [
            (torch.tensor(2.0 ** 30), {"a": torch.tensor(1.25)}),
            (torch.tensor([1.0]), {"b": torch.tensor(4.)}),
            (torch.tensor(-(2.0 ** 30)), {"a": torch.tensor([-2.0])}),
        ]
        trainer = MagicMock(model=torch.nn.Linear(1, 1), graph_pipeline_enabled=False, hsdp_model_parts=[])
        trainer.graph_compiler.pass_config.defer_shard_reduction = True
        trainer.config.fsdp_config = SimpleNamespace(dp_shard_size=2, requires_grad_sync=False)
        trainer.mesh.dp_replicate_size = 1
        for method in ("prepare_micro_step", "configure_fsdp_gradient_sync", "_configure_fsdp_gradient_sync"):
            setattr(trainer, method, partial(getattr(base_module.BaseTrainer, method), trainer))
        trainer.forward_backward_step.side_effect = rows
        trainer.prepare_optimizer_step.return_value = (1.0, 0.5)
        batches = [{"labels": torch.tensor([[1, 2]])} for _ in rows]
        with patch.object(base_module, "synchronize"), patch.object(base_module.memory_profiler, "step"), \
                patch.object(base_module, "_read_step_losses", wraps=base_module._read_step_losses) as read:
            base_module.BaseTrainer.train_step(trainer, iter([batches]))
        self.assertEqual(trainer.graph_compiler.set_microbatch.call_args_list, [call(i, 3) for i in range(3)])
        read.assert_called_once_with(rows)
        trainer.prepare_optimizer_step.assert_called_once_with(1.0, {"a": -0.75, "b": 4.0})

    def test_checkpoint_member_tracks_save_restore_and_disabled_modes(self) -> None:
        """Feature: Direct checkpoint callback access.

        Description: Initialize callbacks for save, export, restore-only and disabled configurations.
        Expectation: Active modes expose the dispatched instance; disabled mode has no checkpoint member.
        """
        for save, export, restore in ((False, False, None), (True, False, None),
                                     (False, True, None), (False, False, "checkpoint")):
            with self.subTest(save=save, export=export, restore=restore):
                trainer = SimpleNamespace(
                    mesh=SimpleNamespace(dp_cp_mesh=None, sequence_parallel=False),
                    model=object(),
                    config=SimpleNamespace(
                        checkpoint=SimpleNamespace(save_ckpt=save, save_hf_weights=export, restore_from=restore),
                        stress_detect=SimpleNamespace(op_stress_detect=SimpleNamespace(detection_interval=0)),
                    ),
                )
                with ExitStack() as stack:
                    for name in (
                        "MoEMonitorCallback", "EnvironMeterCallback", "LoggingCallback",
                        "EvaluateCallback", "GarbageCollectionCallback", "ProfilerCallback",
                    ):
                        stack.enter_context(patch.object(base_module, name))
                    checkpoint = stack.enter_context(patch.object(base_module, "CheckpointerCallback"))
                    base_module.BaseTrainer._init_callbacks(trainer)
                if save or export or restore is not None:
                    checkpoint.assert_called_once_with(trainer)
                    self.assertIs(trainer.checkpoint_callback, checkpoint.return_value)
                    self.assertEqual(trainer._callbacks.count(trainer.checkpoint_callback), 1)
                else:
                    checkpoint.assert_not_called()
                    self.assertFalse(hasattr(trainer, "checkpoint_callback"))


class TestQuantizedOptimizerConfig(unittest.TestCase):
    """Resolve persistent weights from configuration without building a model."""

    def test_cache_only_skips_persistent_weights(self) -> None:
        """Activations alone do not require FP32 masters, eager parameter conversion or graph weight buffers."""
        for graph in (False, True):
            with self.subTest(graph=graph), patch.object(base_module, "prepare_quantized_parameters") as prepare:
                trainer = MagicMock()
                trainer.model = torch.nn.Linear(8, 8, dtype=torch.bfloat16)
                trainer.config.training.low_precision = LowPrecisionConfig(
                    enabled=True, dtype_schemes={"swa_kv": {"act_format": "fp8_e4m3"}},
                )
                trainer.config.compile.selects_graph_compiler.return_value = graph
                trainer.config.optimizer.fp32_main_params = False
                trainer.config.optimizer.swap.enabled = False
                raw = trainer.config.optimizer.target.build.return_value.get_optimizer.return_value
                base_module.BaseTrainer._build_optimizer(trainer)
                prepare.assert_not_called()
                self.assertFalse(trainer._graph_quantized_weights)
                self.assertIs(trainer.optimizer, raw)

    def test_quantized_graph_defers_binding_without_replica_dedup(self) -> None:
        """Keep graph-owned FP32 masters when replica sharding is enabled by default."""
        trainer = MagicMock()
        trainer.mesh.dp_replicate_size = 2
        trainer.model = LowPrecisionLinear(64, 64, bias=False, strategy=MXFP8LinearStrategy()).bfloat16()
        trainer.config.training.low_precision = LowPrecisionConfig(enabled=True)
        trainer.config.compile.selects_graph_compiler.return_value = True
        trainer.config.optimizer.replica_dedup = base_module.ReplicaDedupConfig(enabled=True)
        trainer.config.optimizer.fp32_main_params = True
        trainer.config.optimizer.swap.enabled = False
        target = trainer.config.optimizer.target
        target.callable = Muon
        raw = target.build.return_value.get_optimizer.return_value
        with patch.object(base_module, "ShardedOptimizer") as sharded, \
                patch.object(base_module, "prepare_quantized_parameters") as prepare, \
                patch.object(base_module, "Float16OptimizerWithFloat16Params") as wrap:
            base_module.BaseTrainer._build_optimizer(trainer)
        sharded.assert_not_called()
        prepare.assert_not_called()
        raw.defer_parameter_binding.assert_called_once_with()
        wrap.assert_called_once_with(raw, trainer.model)
        self.assertTrue(trainer._graph_quantized_weights)
        self.assertTrue(trainer._optimizer_needs_layouts)
        self.assertIs(trainer.optimizer, wrap.return_value)

    def test_quantized_graph_rejects_missing_masters_before_optimizer_build(self) -> None:
        """Fail before allocating optimizer state for an invalid graph weight recipe."""
        trainer = MagicMock()
        trainer.config.training.low_precision = LowPrecisionConfig(enabled=True)
        trainer.config.compile.selects_graph_compiler.return_value = True
        trainer.config.optimizer.fp32_main_params = False
        trainer.model = LowPrecisionLinear(64, 64, bias=False, strategy=MXFP8LinearStrategy()).bfloat16()
        with self.assertRaisesRegex(ValueError, "fp32_main_params=true"):
            base_module.BaseTrainer._build_optimizer(trainer)
        trainer.config.optimizer.target.build.assert_not_called()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_quantization_selection(self) -> None:
        """Feature: Configuration-owned quantization selection.

        Description: Cover global, explicit replacement and conditional declarations.
        Expectation: Only active quantization declarations enable persistent weights.
        """
        target_path = "hyper_parallel.components.modules.Linear"
        ordinary = ReplacementTarget(Linear, target_path=target_path)
        named = ReplacementTarget(Linear, target_path=target_path, low_precision_dtype_scheme="dense")
        inline = ReplacementTarget(Linear, target_path=target_path, weight_format="hif8", act_format="hif8")
        for enabled, target, condition, expected in (
            (False, ordinary, None, False), (True, ordinary, None, True),
            (False, named, None, True), (False, inline, None, True),
            (False, named, "low_precision", False),
        ):
            with self.subTest(enabled=enabled, target=target, condition=condition):
                config = SimpleNamespace(
                    training=SimpleNamespace(low_precision=SimpleNamespace(enabled=enabled)),
                    plan_overrides=[SimpleNamespace(
                        when=condition, replace=SimpleNamespace(kind="module", implementation=target),
                    )],
                )
                self.assertEqual(base_module._uses_quantized_weights(config), expected)


class TestBaseTrainerCleanup(unittest.TestCase):
    """Tests for cleaning up the data iterator on exceptional exits."""

    def test_dataset_ownership_follows_loader_balance_block(self) -> None:
        """Feature: Dataset rank participation.
        Description: Build Dataset splits with absent, empty and populated loader balance settings.
        Expectation: The Trainer shares ownership context, enabling all ranks for an empty block too.
        """
        for options in (None, {}, {"metadata_mode": True}):
            with self.subTest(options=options):
                dataset = object()
                trainer = SimpleNamespace(
                    config=SimpleNamespace(
                        dataset=SimpleNamespace(build=MagicMock(return_value=(dataset, None, None))),
                        dataloader=SimpleNamespace(sampler_type="single", load_balance=options),
                        training=object(),
                    ),
                    data_transform=None, tokenizer=None, mesh=object(),
                )
                base_module.BaseTrainer._build_dataset(trainer)
                context = trainer.config.dataset.build.call_args.kwargs["dataloader_context"]
                self.assertIs(context, trainer.dataloader_context)
                self.assertEqual(context.tp_source_rank, 0 if options is None else None)
                self.assertIs(trainer.train_dataset, dataset)

    @staticmethod
    def _make_trainer() -> MagicMock:
        """Build the minimal trainer surface required by ``BaseTrainer.train``."""
        trainer = MagicMock()
        trainer.config = SimpleNamespace(
            dataloader=SimpleNamespace(
                use_background_prefetcher=True,
                drop_last=False,
            )
        )
        trainer.train_dataloader = object()
        trainer.local_rank = 0
        trainer.state = SimpleNamespace(global_step=0, epoch=0)
        trainer.train_iters = 1
        trainer.train_epochs = 1
        trainer.train_steps = 1
        return trainer

    def test_train_stops_data_iterator_when_training_or_callback_raises(self) -> None:
        """
        Feature: BaseTrainer lifecycle cleanup.
        Description: Raise from training and callback hooks while background prefetching is enabled.
        Expectation: The data iterator is stopped once and each original exception propagates unchanged.
        """
        for failure_hook in ("train_step", "on_epoch_end"):
            with self.subTest(failure_hook=failure_hook):
                trainer = self._make_trainer()
                data_iterator = MagicMock()
                expected_error = RuntimeError(f"{failure_hook} failed")
                getattr(trainer, failure_hook).side_effect = expected_error

                with patch.object(base_module, "HyperIter", return_value=data_iterator):
                    with self.assertRaises(RuntimeError) as error_context:
                        base_module.BaseTrainer.train(trainer)

                self.assertIs(error_context.exception, expected_error)
                data_iterator.stop.assert_called_once_with()


class TestHcclDeterminismSetup(unittest.TestCase):
    """Check that HCCL receives its reproducibility flag before group creation."""

    def test_hccl_flag_is_set_before_distributed_initialization(self) -> None:
        """The communicator must read the flag when it is initialized."""
        trainer = MagicMock()
        trainer.config.training.backend = "hccl"
        trainer.config.training.enable_full_determinism = True

        def check_initialization(*, backend: str) -> None:
            """Assert the HCCL flag is set before initialization, then stop."""
            self.assertEqual(backend, "hccl")
            self.assertEqual(base_module.os.environ["HCCL_DETERMINISTIC"], "true")
            raise RuntimeError("stop after preflight")

        with patch.dict(base_module.os.environ, {"HCCL_DETERMINISTIC": "false"}):
            with patch.object(base_module, "setup_logging"):
                with patch.object(base_module, "initialize_distributed", side_effect=check_initialization):
                    with self.assertRaisesRegex(RuntimeError, "stop after preflight"):
                        base_module.BaseTrainer._setup(trainer)


class TestStepOneOperatorBackends(unittest.TestCase):
    """Check the first optimizer-step report across ranks."""

    def test_rank_zero_prints_all_backend_triples_at_step_one(self) -> None:
        """Print deduplicated triples to stderr even at ERROR logging level."""
        trainer = base_module.BaseTrainer.__new__(base_module.BaseTrainer)
        trainer.state = SimpleNamespace(global_step=1)
        trainer._callbacks = []  # pylint: disable=protected-access
        local = (("rms_norm", "fp32_affine", "torch_npu"),)
        remote = (*local, ("rms_norm", "fp32_affine", "native"), ("swiglu", "standard", "native"))

        def gather(reports: list, usage: tuple) -> None:
            self.assertEqual(usage, local)
            reports[:] = [local, remote]

        self.addCleanup(base_module.logger.setLevel, base_module.logger.level)
        base_module.logger.setLevel(logging.ERROR)
        with (
            patch.object(base_module, "get_world_size_safe", return_value=2),
            patch.object(base_module, "get_global_rank_safe", return_value=0),
            patch.object(base_module.ops, "used_backends", return_value=local),
            patch.object(base_module.dist, "all_gather_object", side_effect=gather) as collective,
            redirect_stderr(io.StringIO()) as output,
        ):
            trainer.on_step_end()
            trainer.state.global_step = 2
            trainer.on_step_end()

        collective.assert_called_once()
        self.assertEqual(
            output.getvalue(),
            "Fused operator backends used in training step 1\n\n"
            "Op        Variant      Backend\n"
            "--------  -----------  ---------\n"
            "rms_norm  fp32_affine  native\n"
            "rms_norm  fp32_affine  torch_npu\n"
            "swiglu    standard     native\n",
        )

    def test_nonzero_rank_participates_with_empty_local_usage(self) -> None:
        """A rank with no local backend usage still participates in the step-one collective."""
        trainer = base_module.BaseTrainer.__new__(base_module.BaseTrainer)
        trainer.state = SimpleNamespace(global_step=1)
        trainer._callbacks = []  # pylint: disable=protected-access

        with (
            patch.object(base_module, "get_world_size_safe", return_value=2),
            patch.object(base_module, "get_global_rank_safe", return_value=1),
            patch.object(base_module.ops, "used_backends", return_value=()),
            patch.object(base_module.dist, "all_gather_object") as collective,
            redirect_stderr(io.StringIO()) as output,
        ):
            trainer.on_step_end()

        collective.assert_called_once_with([(), ()], ())
        self.assertEqual(output.getvalue(), "")


class TestBaseTrainerExternalState(unittest.TestCase):
    """Cover the host external-state branches of optimizer build and clip."""

    @staticmethod
    def _capture_build(captured: dict, built: Any) -> Any:
        """Return a build_optimizer stub that captures the wrap_dense hook."""
        def build_optimizer(optimizer_config: Any, *, wrap_dense: Any) -> Any:
            """Capture wrap_dense and return the prebuilt optimizer."""
            del optimizer_config
            captured["wrap_dense"] = wrap_dense
            return built
        return build_optimizer

    @staticmethod
    def _make_trainer(fp32_main_params: bool, swap_enabled: bool) -> MagicMock:
        """Build the minimal trainer surface for the external optimizer path."""
        trainer = MagicMock()
        trainer.config = SimpleNamespace(
            training=SimpleNamespace(low_precision=SimpleNamespace(enabled=False)),
            optimizer=SimpleNamespace(
                fp32_main_params=fp32_main_params,
                swap=SimpleNamespace(enabled=swap_enabled),
            )
        )
        return trainer

    def test_build_optimizer_delegates_to_external_state(self) -> None:
        """
        Feature: Host external-state optimizer wiring.
        Description: Build the optimizer for every fp32-main/swap combination.
        Expectation: The external state owns construction and wrap_dense applies
            the fp32 main-parameter and swap wrappers in order.
        """
        for fp32_main_params in (False, True):
            for swap_enabled in (False, True):
                with self.subTest(fp32_main_params=fp32_main_params, swap_enabled=swap_enabled):
                    trainer = self._make_trainer(fp32_main_params, swap_enabled)
                    external = MagicMock()
                    built = object()
                    captured = {}
                    external.build_optimizer.side_effect = self._capture_build(captured, built)
                    with patch.object(base_module, "get_model_external_state", return_value=external), \
                            patch.object(base_module, "Float16OptimizerWithFloat16Params",
                                         side_effect=lambda raw, model: ("fp32", raw)) as fp32_wrap, \
                            patch.object(base_module, "_attach_optimizer_swap",
                                         side_effect=lambda dense, swap: ("swap", dense)) as swap_wrap:
                        base_module.BaseTrainer._build_optimizer(trainer)
                        raw = object()
                        wrapped = captured["wrap_dense"](raw)

                    self.assertIs(trainer.optimizer, built)
                    expected = raw
                    if fp32_main_params:
                        expected = ("fp32", raw)
                        fp32_wrap.assert_called_once_with(raw, trainer.model)
                    else:
                        fp32_wrap.assert_not_called()
                    if swap_enabled:
                        expected = ("swap", expected)
                        swap_wrap.assert_called_once()
                    else:
                        swap_wrap.assert_not_called()
                    self.assertEqual(wrapped, expected)

    def test_clip_grad_norm_uses_external_norm(self) -> None:
        """
        Feature: Host external-state gradient clipping.
        Description: Run clipping with external state present.
        Expectation: The external preparation drives after_clip and its global norm is returned.
        """
        trainer = MagicMock()
        trainer.config.training.max_grad_norm = 1.0
        trainer.fsdp_runtime_diagnostics = None
        external = MagicMock()
        preparation = SimpleNamespace(post_clip_norm=0.5, global_norm=2.0)
        external.prepare_optimizer_step.return_value = preparation
        with patch.object(base_module, "get_model_external_state", return_value=external):
            result = base_module.BaseTrainer.clip_grad_norm(trainer)
        self.assertEqual(result, 2.0)
        external.prepare_optimizer_step.assert_called_once_with(max_norm=1.0, gradient_divisor=1.0)
        trainer.model_integration.after_clip.assert_called_once_with(0.5)


    def test_main_grad_normalizes_before_clipping(self) -> None:
        """Feature: FP32 main-gradient normalization.

        Description: Exercise main_grad with absent or stale ordinary gradients.
        Expectation: Clipping sees the scaled FP32 buffer; diagnostic metrics stay unchanged.
        """
        for ordinary_grad in (None, torch.tensor([[99.]], dtype=torch.bfloat16)):
            trainer = base_module.BaseTrainer.__new__(base_module.BaseTrainer)
            trainer.model = torch.nn.Linear(1, 1, bias=False, dtype=torch.bfloat16)
            trainer.model.weight.main_grad = torch.tensor([[1200.]])
            trainer.model.weight.grad = ordinary_grad
            trainer.mesh = SimpleNamespace(dp_cp_mesh=None)
            trainer.loss_names = ("foundation_loss",)
            trainer.step_token_counts = {"foundation_tokens": torch.tensor(600)}
            trainer.model.external_weight = torch.nn.Parameter(torch.tensor([0.]))
            trainer.model.external_weight.grad = torch.tensor([1200.])
            trainer.model._hp_external_state = SimpleNamespace(  # pylint: disable=protected-access
                parameters={"external_weight": trainer.model.external_weight},
            )
            trainer.clip_grad_norm = MagicMock(
                side_effect=lambda grad=trainer.model.weight.main_grad, **kwargs: grad.item(),
            )
            metrics = {"foundation_loss": 1200.0, "diagnostic": 7.0}
            self.assertEqual(trainer.prepare_optimizer_step(1200.0, metrics), (2.0, 2.0))
            self.assertEqual(metrics, {"foundation_loss": 2.0, "diagnostic": 7.0})
            trainer.clip_grad_norm.assert_called_once_with(gradient_divisor=600)
            torch.testing.assert_close(trainer.model.external_weight.grad, torch.tensor([1200.]))
            self.assertIs(trainer.model.weight.grad, ordinary_grad)
            if ordinary_grad is not None:
                torch.testing.assert_close(ordinary_grad, torch.tensor([[99.]], dtype=torch.bfloat16))


    def test_host_gradients_normalize_before_joint_clipping(self) -> None:
        """Feature: External gradient normalization.

        Description: Normalize dense and sparse gradients together, then apply joint clipping.
        Expectation: Normalization precedes the joint norm/clipping and each gradient is scaled once.
        """
        table = HostEngramTable(
            source_weight=torch.nn.Parameter(torch.empty((2, 1), device="meta")), logical_rows=2,
        )
        table.bind_planned_shard(vp_rank=0, vp_size=1)
        table.weight = torch.nn.Parameter(torch.zeros((2, 1)))
        model = torch.nn.Module()
        model.register_parameter("dense", torch.nn.Parameter(torch.zeros(1)))
        model.add_module("embed", table)
        model.dense.grad = torch.tensor([12.])
        for value in (4., 12.):
            table.append_rows(torch.tensor([0]), torch.tensor([[value]]))
        external = DeepseekV41HostState(model, {"embed": table}, None)
        external.optimizer = SimpleNamespace(state="ACCUMULATING")
        model._hp_external_state = external  # pylint: disable=protected-access
        trainer = base_module.BaseTrainer.__new__(base_module.BaseTrainer)
        trainer.model, trainer.device = model, torch.device("cpu")
        trainer.mesh = SimpleNamespace(dp_cp_mesh=None)
        trainer.config = SimpleNamespace(training=SimpleNamespace(max_grad_norm=2.5))
        trainer.model_integration = MagicMock()
        trainer.fsdp_runtime_diagnostics = None
        trainer.loss_names = ("foundation_loss",)
        trainer.begin_loss_step()
        trainer.step_token_counts = {"foundation_tokens": torch.tensor(4)}
        metrics = {"foundation_loss": 28., "diagnostic": 9.}
        loss, norm = trainer.prepare_optimizer_step(28., metrics)
        self.assertEqual(loss, 7.)
        self.assertEqual(metrics, {"foundation_loss": 7., "diagnostic": 9.})
        torch.testing.assert_close(norm, torch.tensor(5.))
        scale = (2.5 / (5. + 1.e-6)) / 4
        torch.testing.assert_close(model.dense.grad, torch.tensor([12. * scale]))
        torch.testing.assert_close(table.pending.values(), torch.tensor([[16. * scale]]))


class TestEagerPipelineRouting(unittest.TestCase):
    """Check swap propagation through the eager Trainer entry point."""

    def test_mpipe_replicated_vision_requires_adapter_support(self):
        """A model must handle full-image features on a sharded decoder sequence."""
        trainer = MagicMock()
        trainer.mesh = SimpleNamespace(dp_size=1, tp_size=2, cp_size=1, pp_mesh=MagicMock())
        trainer.model.parts = ()
        trainer.model.configure_mock(_hp_pipeline_partition=SimpleNamespace(mpipe=True))
        prefix = trainer.model.build_mpipe_preprocess.return_value = torch.nn.Identity()
        with self.assertRaisesRegex(ValueError, "encoder_parallel.enabled=true"):
            pipeline.TrainerPipeline(trainer)
        prefix.supports_mpipe_replicated_vision = True
        self.assertIs(pipeline.TrainerPipeline(trainer).preprocess, prefix)
        trainer.mesh.dp_size = 2
        with self.assertRaisesRegex(ValueError, "MPipe requires DP1"):
            pipeline.TrainerPipeline(trainer)

    @patch.object(pipeline.TrainerPipeline, "_finish_step")
    @patch.object(pipeline, "ScheduleMPipeTranspose")
    def test_mpipe_encoder_owner(self, schedule, finish_step):
        """Route both local and replay plans, then discard replica gradients after owner backward."""
        trainer = MagicMock(device="cpu")
        trainer.mesh = SimpleNamespace(pp_rank=1, dp_size=1, pp_mesh=MagicMock())
        trainer.model.configure_mock(parts=(), _hp_pipeline_partition=SimpleNamespace(mpipe=True))
        prefix = torch.nn.Linear(2, 2)
        prefix.prepare_mpipe_step = MagicMock()
        pixels = torch.ones(1, 2)
        prefix.take_inputs = MagicMock(return_value=(pixels,))
        runtime = SimpleNamespace(model=prefix)
        trainer.get_batch.batch_transport = pipeline.EncoderParallelBatchTransport(runtime=runtime)
        runner = schedule.return_value
        runner.owner_of.side_effect = [0, 1]
        runner.owner_backward = trainer.config.pipeline.owner_backward = True
        context = SimpleNamespace(arg_mbs=[(), ()], kwarg_mbs=[{}, {}])
        plans = [{"encoder_parallel_plan": object()} for _ in range(2)]

        def run():
            load = runner.register_custom_function.call_args.args[1]
            load(SimpleNamespace(micro_index=1), context)
            prefix(context.arg_mbs[1][0]).sum().backward()
            prefix.bias.main_grad, prefix.bias.grad = prefix.bias.grad, None
            return []

        runner.run.side_effect = run
        pipeline.TrainerPipeline(trainer).run(iter((plan, {}) for plan in plans), 2)
        finish_step.assert_called_once_with([], 2)
        prefix.prepare_mpipe_step.assert_called_once_with(plans, trainer.mesh)
        prefix.take_inputs.assert_called_once_with(plans[1])
        self.assertEqual(context.kwarg_mbs, plans)
        self.assertIs(context.arg_mbs[1][0], pixels)
        self.assertIsNone(prefix.weight.grad)
        self.assertIsNone(prefix.bias.main_grad)

    @patch.object(pipeline.TrainerPipeline, "_finish_step")
    @patch.object(pipeline, "_TrainerStage")
    def test_pipeline_swap(self, stage, finish_step):
        """One swapped chunk enables activation swap for the schedule."""
        trainer = MagicMock(device="cpu", graph_pipeline_enabled=False)
        trainer.mesh.dp_size = trainer.mesh.tp_size = trainer.mesh.cp_size = 1
        trainer.model.build_mpipe_preprocess.return_value = torch.nn.Identity()
        for name, constructor, flags in (
            ("1f1b", "Schedule1F1B", [True]),
            ("interleaved_1f1b", "ScheduleInterleaved1F1B", [False, True]),
            ("mpipe", "ScheduleMPipeTranspose", [True]),
            ("mpipe", "ScheduleMPipeTranspose", [False]),
        ):
            with self.subTest(schedule=name, swap=flags), patch.object(pipeline, constructor) as schedule:
                trainer.pipeline_runtime = None
                trainer.config.pipeline.schedule = name
                trainer.model.configure_mock(_hp_pipeline_partition=SimpleNamespace(mpipe=name == "mpipe"))
                trainer.model.parts = [MagicMock() for _ in flags]
                stage.side_effect = [MagicMock(has_activation_swap=flag) for flag in flags]
                base_module.BaseTrainer.pipeline_forward_backward(trainer, iter([({}, {})]), 1)
                self.assertIs(schedule.call_args.kwargs["swap"], any(flags))
                finish_step.assert_called_with(schedule.return_value.run.return_value, 1)


class TestGraphPipelineRouting(unittest.TestCase):
    """Route the pipeline step through the graph compiler's whole-step entry."""

    def test_graph_pipeline_enabled_tracks_compiler_pp(self) -> None:
        """The flag is true only while a graph compiler drives PP."""
        trainer = SimpleNamespace(
            graph_compiler=SimpleNamespace(pass_config=SimpleNamespace(pp_enabled=True))
        )
        self.assertTrue(base_module.BaseTrainer.graph_pipeline_enabled.fget(trainer))
        trainer.graph_compiler.pass_config.pp_enabled = False
        self.assertFalse(base_module.BaseTrainer.graph_pipeline_enabled.fget(trainer))
        del trainer.graph_compiler
        self.assertFalse(base_module.BaseTrainer.graph_pipeline_enabled.fget(trainer))

    def test_graph_pipeline_step_feeds_whole_step_entry_once(self) -> None:
        """Every microbatch is prepared once; one graph call runs the whole step."""
        loss = torch.tensor(12.0)
        loss_dict = {"foundation_loss": torch.tensor(12.0)}
        rows = [
            {"foundation_loss": torch.tensor(5.0)},
            {"foundation_loss": torch.tensor(7.0)},
        ]
        compiler = SimpleNamespace(
            pass_config=SimpleNamespace(pp_enabled=True),
            forward_backward_micro_batches=MagicMock(
                return_value=(loss, loss_dict, rows)
            ),
        )
        trainer = SimpleNamespace(
            graph_compiler=compiler,
            state=SimpleNamespace(),
            step_token_counts={},
            train_dataloader=SimpleNamespace(prefetch=MagicMock()),
            on_micro_step_begin=MagicMock(),
            on_micro_step_end=MagicMock(),
            preforward=MagicMock(side_effect=lambda batch: batch),
            _prepare_micro_batch=MagicMock(
                side_effect=lambda micro_batch, loss_inputs, graph_inputs, preforwarded: (
                    {"x": micro_batch["x"]},
                    loss_inputs["labels"],
                )
            ),
        )
        batches = iter([
            ({"x": torch.zeros(2)}, {"labels": torch.ones(2)}),
            ({"x": torch.ones(2)}, {"labels": torch.zeros(2)}),
        ])
        with patch.object(
            base_module,
            "count_loss_token",
            return_value={"foundation_tokens": torch.tensor(4)},
        ):
            loss_value, totals = base_module.BaseTrainer._graph_pipeline_forward_backward(
                trainer, batches, 2
            )

        self.assertEqual(loss_value, 12.0)
        self.assertEqual(totals, {"foundation_loss": 12.0})
        prepared = compiler.forward_backward_micro_batches.call_args.args[0]
        self.assertEqual(len(prepared), 2)
        for prepare_call in trainer._prepare_micro_batch.call_args_list:
            self.assertTrue(prepare_call.kwargs["graph_inputs"])
            self.assertTrue(
                prepare_call.kwargs["preforwarded"],
                "the whole-step path preforwards once and must not move twice",
            )
        self.assertEqual(trainer.on_micro_step_begin.call_count, 2)
        self.assertEqual(trainer.on_micro_step_end.call_count, 2)
        trainer.train_dataloader.prefetch.assert_called_once_with()

    def test_graph_pipeline_rejects_channel_loss_callback(self) -> None:
        """A per-microbatch channel context cannot wrap one whole-step graph call."""
        trainer = SimpleNamespace(
            channel_loss_callback=SimpleNamespace(),
            state=SimpleNamespace(),
        )
        with self.assertRaisesRegex(ValueError, "channel loss"):
            base_module.BaseTrainer._graph_pipeline_forward_backward(
                trainer, iter(()), 1
            )

    def test_graph_pp_registers_optimizer_prune_hook(self) -> None:
        """Feature: Graph PP optimizer checkpoint save.

        Description: Build a graph compiler for a pipeline-parallel trainer.
        Expectation: A post-compile hook aligns optimizer groups with the pruned model.
        """
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        trainer = SimpleNamespace(
            config=SimpleNamespace(
                compile=SimpleNamespace(selects_graph_compiler=lambda: True)
            ),
            model=model,
            _graph_train_fn=MagicMock(),
            device=torch.device("cpu"),
            mesh=MagicMock(),
            optimizer=optimizer,
        )
        compiler = MagicMock()
        compiler.pass_config.pp_enabled = True

        with patch("hyper_parallel.compile.compiler.GraphCompiler", return_value=compiler):
            base_module.BaseTrainer._build_graph_compiler(trainer)

        compiler.add_post_compile_hook.assert_called_once()
        compiler.add_post_compile_hook.call_args.args[0]()
        compiler.prune_optimizer_parameters.assert_called_once_with([optimizer])

    def test_graph_non_pp_does_not_register_optimizer_prune_hook(self) -> None:
        """Feature: Graph PP optimizer checkpoint save.

        Description: Build a graph compiler without pipeline parallelism.
        Expectation: No optimizer prune hook is registered when nothing is pruned.
        """
        model = torch.nn.Linear(2, 2)
        trainer = SimpleNamespace(
            config=SimpleNamespace(
                compile=SimpleNamespace(selects_graph_compiler=lambda: True)
            ),
            model=model,
            _graph_train_fn=MagicMock(),
            device=torch.device("cpu"),
            mesh=MagicMock(),
            optimizer=torch.optim.AdamW(model.parameters(), lr=0.1),
        )
        compiler = MagicMock()
        compiler.pass_config.pp_enabled = False

        with patch("hyper_parallel.compile.compiler.GraphCompiler", return_value=compiler):
            base_module.BaseTrainer._build_graph_compiler(trainer)

        compiler.add_post_compile_hook.assert_not_called()


if __name__ == "__main__":
    unittest.main()
