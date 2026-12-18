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
"""Unit tests for the primary LLM dry-run workflow."""
# pylint: disable=protected-access

import importlib.util
import logging
import os
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
from torch.nn import functional
from torch._subclasses.fake_tensor import FakeTensorMode

from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache
from hyper_parallel.models._transformers import model_builder
from hyper_parallel.tools.dryrun import __main__ as dryrun_main
from hyper_parallel.tools.dryrun import examples as dryrun_examples
from hyper_parallel.tools.dryrun.config import DryRunConfig, resolve_dryrun_config
from hyper_parallel.tools.dryrun.data_adapter import (
    DryRunBatchMocker,
    DryRunDataAdapter,
    DryRunTrainingBatch,
    collect_tensor_leaves,
    derive_tp_target_counts,
    serialize_batch_shapes,
)
from hyper_parallel.tools.dryrun.patches.models.moe import _MoERoutingPlans, _MoERoutingRuntime
from hyper_parallel.tools.dryrun.patches.trainer.distributed import fsdp_device_context
from hyper_parallel.tools.dryrun.patches.trainer.host_scalar import FakeHostScalarShim
from hyper_parallel.tools.dryrun.runner import HyperModelsDryRunRunner
from hyper_parallel.tools.dryrun.runtime import (
    DryRunRuntime,
    init_fake_process_group,
    resolve_target_device,
    select_simulation_device,
)
from hyper_parallel.tools.dryrun.simulation import simulate_device_runtime
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.config import (
    ActivationCheckpointConfig,
    DataLoaderConfig,
    OptimizerConfig,
    SelectiveCheckpointConfig,
    Target,
    TrainerConfig,
    TrainingConfig,
)
from hyper_parallel.trainer.config.parser import load_training_config


def _target(**kwargs: Any) -> dict[str, Any]:
    """Provide a callable placeholder for validation-only configurations."""
    return kwargs


def _config(dry_run: Optional[DryRunConfig] = None) -> TrainerConfig:
    """Build a minimal Trainer configuration for dry-run tests."""
    config = TrainerConfig(
        model=Target(_target, target_path="tests.model", path="unused"),
        dataloader=DataLoaderConfig(
            target=Target(_target, target_path="tests.dataloader"),
            get_batch=Target(_target, target_path="tests.get_batch", source_type="offline"),
        ),
        optimizer=OptimizerConfig(Target(_target, target_path="tests.optimizer")),
        training=TrainingConfig(train_iters=1, global_batch_size=1, micro_batch_size=1, backend="gloo"),
        dry_run=dry_run or DryRunConfig(),
    )
    config.checkpoint.save_ckpt = False
    return config


def _plans(mode: str = "balanced", **options: Any) -> _MoERoutingPlans:
    """Build routed-expert replay plans for one mode."""
    return _MoERoutingPlans(mode, **options)


class _TinyModel(torch.nn.Module):
    """Minimal differentiable model accepted by the dry-run micro-step."""

    def __init__(self) -> None:
        super().__init__()
        self.projection = torch.nn.Linear(4, 4)
        self.config = SimpleNamespace(vocab_size=4)

    def forward(self, inputs: torch.Tensor, use_cache: bool = False) -> Any:
        del use_cache
        return SimpleNamespace(loss=self.projection(inputs).square().mean())


class _KwargLoss(torch.nn.Module):
    """Trainer-compatible loss module reading the model-computed loss."""

    def forward(self, *, model_output: Any, labels: Any = None) -> torch.Tensor:
        del labels
        return model_output.loss


class _StubDataLoader(list):
    """Minimal list-backed dataloader supporting Trainer epoch hooks."""

    def set_epoch(self, epoch: int) -> None:
        """Accept epoch updates from TextTrainer.train."""
        del epoch


class TestDryRunConfiguration(unittest.TestCase):
    """Tests for dry-run validation and Trainer entrypoint routing."""

    def test_validate_accepts_accelerator_targets_without_redundant_switches(self):
        """Accept supported targets and verify redundant config switches are removed."""
        runtime = DryRunRuntime(rank=0, world_size=1, local_rank=0)
        for target_device in ("npu", "cuda"):
            with self.subTest(target_device=target_device):
                runner = HyperModelsDryRunRunner(
                    _config(DryRunConfig(target_device=target_device)),
                    runtime,
                )
                self.assertEqual(runner._validate_config().target_device, target_device)

        default_cfg = DryRunConfig()
        self.assertFalse(hasattr(default_cfg, "enabled"))
        self.assertFalse(hasattr(default_cfg, "steps"))
        self.assertFalse(hasattr(default_cfg, "snapshot"))
        self.assertEqual(default_cfg.rank_id, 0)
        self.assertFalse(hasattr(default_cfg, "world_size"))
        self.assertFalse(hasattr(default_cfg, "devices_per_node"))

    def test_validate_rejects_invalid_topology_and_unsupported_mutation(self):
        """Reject impossible parallel sizes and unsupported model mutation."""
        runtime = DryRunRuntime(rank=0, world_size=1, local_rank=0)
        config = _config()
        config.accelerator.ep_size = 2
        with self.assertRaisesRegex(ValueError, "expert domain size"):
            HyperModelsDryRunRunner(config, runtime)._validate_config()

        config = _config()
        config.peft = SimpleNamespace()
        with self.assertRaisesRegex(NotImplementedError, "PEFT"):
            HyperModelsDryRunRunner(config, runtime)._validate_config()

        config = _config()
        config.activation_checkpoint = ActivationCheckpointConfig(
            mode="selective",
            selective=SelectiveCheckpointConfig(swap={"self_attn": [0]}),
        )
        config.fsdp_config.enable_offload = True
        config.optimizer.swap.enabled = True
        HyperModelsDryRunRunner(config, runtime)._validate_config()

        config = _config()
        config.accelerator.pp_size = 2
        with self.assertRaisesRegex(NotImplementedError, "does not support pipeline parallelism"):
            HyperModelsDryRunRunner(config, DryRunRuntime(rank=0, world_size=2, local_rank=0))._validate_config()

    def test_validate_normalizes_yaml_mapping(self):
        """Normalize raw YAML dry_run mappings and read persistence from memory config."""
        runtime = DryRunRuntime(rank=0, world_size=1, local_rank=0)
        config = _config()
        config.dry_run = {
            "target_device": "npu",
            "rank_id": 0,
        }
        runner = HyperModelsDryRunRunner(config, runtime)
        dry_run = runner._validate_config()
        self.assertIsInstance(dry_run, DryRunConfig)
        self.assertIsNone(runner._snapshot_path(runtime))

        with self.assertRaisesRegex(ValueError, "dry_run.snapshot has been removed"):
            resolve_dryrun_config({"snapshot": {"path": None, "stack_depth": 0}})

        config.memory.enable = True
        config.memory.save_path = "outputs/dry_run"
        config.memory.dump_ranks = [0]
        self.assertEqual(
            runner._snapshot_path(runtime),
            "outputs/dry_run/rank_0/memory.pickle",
        )

        config.memory.dump_ranks = [1]
        self.assertIsNone(runner._snapshot_path(runtime))

        config.memory.dump_ranks = ["bad"]
        with self.assertRaisesRegex(ValueError, "memory.dump_ranks"):
            runner._snapshot_path(runtime)

        config.memory.dump_ranks = [0]
        config.memory.save_path = "   "
        with self.assertRaisesRegex(ValueError, "memory.save_path"):
            runner._snapshot_path(runtime)

    def test_validate_rejects_rank_outside_world_size(self):
        """Configured rank_id must exist inside the launched world size."""
        runtime = DryRunRuntime(rank=0, world_size=2, local_rank=0)
        config = _config(DryRunConfig(rank_id=2))
        with self.assertRaisesRegex(ValueError, "dry_run.rank_id"):
            HyperModelsDryRunRunner(config, runtime)._validate_config()

    def test_validate_rejects_a_rank_id_this_worker_does_not_play(self):
        """Driving the runner directly must not simulate another rank's shards."""
        runtime = DryRunRuntime(rank=0, world_size=8, local_rank=0)
        config = _config(DryRunConfig(rank_id=3))
        with self.assertRaisesRegex(ValueError, "is not the rank this worker plays"):
            HyperModelsDryRunRunner(config, runtime)._validate_config()

    def test_train_samples_use_the_base_trainer_step_conversion(self):
        """Resolve sample limits through BaseTrainer using the global batch size."""
        config = _config()
        config.training.train_iters = None
        config.training.train_samples = 32
        config.training.global_batch_size = 16
        base = BaseTrainer.__new__(BaseTrainer)
        base.config = config
        base.train_dataloader = [None, None]
        base.num_micro_batches = 1
        base._compute_train_iters()
        self.assertEqual(base.train_iters, 2)
        self.assertEqual(base.train_steps, 2)

    def test_config_rank_identity_validation(self):
        """The simulated rank defaults to 0 and is bounded by the launched world size."""
        cfg = DryRunConfig()
        cfg.validate(world_size=1)
        self.assertEqual(cfg.rank_id, 0)

        selected = DryRunConfig(rank_id=7)
        selected.validate(world_size=8)
        self.assertEqual(selected.rank_id, 7)

        with self.assertRaisesRegex(ValueError, "dry_run.rank_id"):
            DryRunConfig(rank_id=8).validate(world_size=8)
        with self.assertRaisesRegex(ValueError, "dry_run.rank_id"):
            DryRunConfig(rank_id=-1).validate()
        with self.assertRaisesRegex(ValueError, "WORLD_SIZE"):
            DryRunConfig().validate(world_size=0)

    def test_validate_target_and_requires_the_launcher(self):
        """The default target is npu and the CLI needs the launcher environment."""
        default_cfg = DryRunConfig()
        self.assertEqual(default_cfg.target_device, "npu")

        with patch(
            "hyper_parallel.trainer.config.parser.parse_training_args", return_value=_config()
        ), patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "torchrun"):
                dryrun_main.main()

    def test_cli_runs_only_the_configured_rank(self):
        """Under a per-rank launcher, only the configured rank invokes the runner."""
        cfg = _config(DryRunConfig(rank_id=3))
        runs = []

        class _FakeRunner:
            def __init__(self, config, runtime=None):
                self.config = config
                self.runtime = runtime

            def run(self):
                runs.append((self.runtime.rank, self.runtime.world_size, self.runtime.local_rank))

        with patch("hyper_parallel.trainer.config.parser.parse_training_args", return_value=cfg), \
                patch("hyper_parallel.tools.dryrun.HyperModelsDryRunRunner", _FakeRunner), \
                patch.object(sys, "argv", ["dryrun"]):
            with patch.dict(os.environ, {"RANK": "1", "WORLD_SIZE": "8", "LOCAL_RANK": "1"}, clear=True):
                dryrun_main.main()
            self.assertEqual(runs, [])
            with patch.dict(os.environ, {"RANK": "3", "WORLD_SIZE": "8", "LOCAL_RANK": "3"}, clear=True):
                dryrun_main.main()
        self.assertEqual(runs, [(3, 8, 3)])

    def test_cli_skips_an_unselected_rank_before_the_full_parser(self):
        """A rank read from the recipe exits without the parser or the training stack."""
        with tempfile.TemporaryDirectory() as tmp:
            recipe = Path(tmp) / "recipe.yaml"
            recipe.write_text("dry_run:\n  rank_id: 3\n", encoding="utf-8")
            with patch(
                "hyper_parallel.trainer.config.parser.parse_training_args",
                side_effect=AssertionError("the full parser must not run for a skipped rank"),
            ), patch.object(sys, "argv", ["dryrun", str(recipe)]), patch.dict(
                os.environ, {"RANK": "1", "WORLD_SIZE": "8", "LOCAL_RANK": "1"}, clear=True
            ):
                dryrun_main.main()

    def test_cli_rejects_a_rank_outside_the_launched_world_size(self):
        """The pre-import bound check fails instead of exiting 0 on every worker."""
        with tempfile.TemporaryDirectory() as tmp:
            recipe = Path(tmp) / "recipe.yaml"
            recipe.write_text("dry_run:\n  rank_id: 2\n", encoding="utf-8")
            with patch(
                "hyper_parallel.trainer.config.parser.parse_training_args",
                side_effect=AssertionError("the bound check must decide before the parser runs"),
            ), patch.object(sys, "argv", ["dryrun", str(recipe)]), patch.dict(
                os.environ, {"RANK": "0", "WORLD_SIZE": "2", "LOCAL_RANK": "0"}, clear=True
            ):
                with self.assertRaisesRegex(ValueError, "smaller than launcher world size"):
                    dryrun_main.main()

    def test_builtin_deepseek_v41_and_st_recipes_parse_cleanly(self):
        """Ensure shipped dry-run YAML recipes stay aligned with TrainerConfig schema."""
        example_yaml = Path(dryrun_examples.__file__).resolve().parent / "deepseek_v41.yaml"
        example_cfg = load_training_config(str(example_yaml))
        self.assertNotIn("steps", example_cfg.dry_run)
        self.assertNotIn("snapshot", example_cfg.dry_run)
        self.assertTrue(example_cfg.memory.enable)
        self.assertEqual(example_cfg.memory.save_path, "outputs/dryrun/deepseek_v41")
        self.assertEqual(example_cfg.training.epochs, 1)
        self.assertEqual(example_cfg.training.max_steps, 2)

        st_recipe = Path(__file__).resolve().parents[3] / "torch/tools/dryrun_sync_recipe.yaml"
        if not st_recipe.exists():
            return
        st_template = st_recipe.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            rendered = (
                st_template
                .replace("@MODEL_PATH@", tmp)
                .replace("@ENGRAM_PATH@", tmp)
                .replace("@DATA_PATH@", tmp)
                .replace("@OUTPUT_ROOT@", tmp)
                .replace("@CAPTURE_STEPS@", "3")
            )
            recipe_path = Path(tmp) / "st_recipe.yaml"
            recipe_path.write_text(rendered, encoding="utf-8")
            st_cfg = load_training_config(str(recipe_path))
        self.assertNotIn("steps", st_cfg.dry_run)
        self.assertNotIn("snapshot", st_cfg.dry_run)
        self.assertTrue(st_cfg.memory.enable)
        self.assertEqual(st_cfg.training.epochs, 1)
        self.assertEqual(st_cfg.training.max_steps, 3)


class TestDryRunModelAndData(unittest.TestCase):
    """Tests for meta-model creation and normal-data reuse."""

    def test_dry_run_builds_the_configured_target_with_distributed_setup(self):
        """Use arbitrary configured factories instead of reparsing Hugging Face paths."""
        captured = {}

        def from_config_factory(distributed_setup: Any = None, **kwargs: Any) -> torch.nn.Module:
            captured.update(kwargs)
            captured["distributed_setup"] = distributed_setup
            captured["deferred"] = getattr(model_builder, "is_model_materialization_deferred")()
            model = torch.nn.Linear(2, 2, device="meta")
            model.config = SimpleNamespace(vocab_size=8)
            return model

        config = _config()
        config.model = Target(
            from_config_factory,
            target_path="tests.from_config_factory",
            config_path="config-only-model",
        )
        setup = SimpleNamespace(marker="setup")
        model = HyperModelsDryRunRunner(config, DryRunRuntime(0, 1, 0))._build_target_model(setup)

        self.assertEqual(model.config.vocab_size, 8)
        self.assertIs(captured["distributed_setup"], setup)
        self.assertEqual(captured["config_path"], "config-only-model")
        self.assertTrue(captured["deferred"])
        self.assertFalse(getattr(model_builder, "is_model_materialization_deferred")())

    def test_data_adapter_counts_tokens_from_the_real_batch(self):
        """Adapt real CPU batches and derive counts before fake conversion."""
        labels = torch.tensor([[0, 1, -100, 3]])
        loss_mask = torch.tensor([[1, 1, 0, 1]])
        adapter = DryRunDataAdapter(
            next,
            vocab_size=4,
            tp_size=1,
            fake_mode=FakeTensorMode(allow_non_fake_inputs=True),
            device=torch.device("cpu"),
        )
        model_inputs, loss_inputs = adapter(iter([(
            {"input_ids": torch.tensor([[0, 1, 2, 3]])},
            {"labels": labels, "loss_mask": loss_mask},
        )]))

        self.assertEqual(adapter.current_batch.token_counts["foundation_tokens"], 2)
        self.assertEqual(model_inputs["input_ids"].shape, (1, 4))
        self.assertEqual(loss_inputs["labels"].shape, labels.shape)

    def test_batch_mocker_preserves_structure_and_tp_label_statistics(self):
        """Erase tensor values while retaining batch structure and label counts."""
        labels = torch.tensor([[0, 1, 6, -100]])
        loss_inputs = {
            "labels": labels,
            "loss_mask": torch.tensor([[1, 1, 0]]),
        }
        valid_count, owned = derive_tp_target_counts(loss_inputs, vocab_size=8, tp_size=2)

        with FakeTensorMode() as fake_mode:
            mocked = DryRunBatchMocker(fake_mode, torch.device("cpu")).mock({
                "tokens": torch.ones(1, 4, dtype=torch.int64),
                "nested": [torch.ones(2, dtype=torch.float32)],
            })

        self.assertEqual(valid_count, 2)
        self.assertEqual(owned, (1, 1))
        self.assertEqual(mocked["tokens"].shape, (1, 4))
        self.assertEqual(mocked["tokens"].dtype, torch.int64)
        self.assertEqual(mocked["nested"][0].shape, (2,))


class TestDryRunValueDependencies(unittest.TestCase):
    """Tests for value-dependent branches used by LLM dry-run."""

    def test_moe_routing_supports_balanced_and_explicit_loads(self):
        """Produce deterministic EP traffic for common routing profiles."""
        experts = SimpleNamespace(w1=None, w2=None, w3=None)
        module = SimpleNamespace(num_experts=4, top_k=2, experts=experts, gate=SimpleNamespace())

        balanced_plan = _plans().moe_routing_plan("mlp", module, 2, 0, 4, 2)
        self.assertEqual(balanced_plan.input_split_sizes, (4, 4))

        explicit_plan = _plans(
            "explicit",
            source_expert_loads=[[4, 4, 0, 0], [0, 0, 4, 4]],
        ).moe_routing_plan("mlp", module, 2, 1, 4, 2)
        self.assertEqual(explicit_plan.input_split_sizes, (0, 8))
        self.assertEqual(explicit_plan.output_split_sizes, (0, 8))

    def test_moe_routing_rejects_an_unknown_mode(self):
        """Reject routing modes the replay cannot represent."""
        with self.assertRaisesRegex(ValueError, "replay mode"):
            _plans("unknown")

    def test_local_moe_replay_accepts_model_specific_keyword_arguments(self):
        """Ignore keyword-only model context that does not change routed shapes."""
        module = torch.nn.Module()
        module.experts = SimpleNamespace(w1=None, w2=None, w3=None)
        module.gate = SimpleNamespace()
        model = torch.nn.Module()
        model.mlp = module
        runtime = _MoERoutingRuntime(
            _plans(),
            model,
            SimpleNamespace(ep_size=1, ep_rank=0),
        )
        expected = torch.empty(1, 2, 4)
        runtime._run_moe_forward = MagicMock(return_value=expected)

        self.assertEqual(runtime._ep_group_identity(), (1, 0))
        runtime.install()
        actual = module(torch.empty(1, 2, 4), input_ids=torch.ones(1, 2, dtype=torch.long))

        self.assertIs(actual, expected)
        runtime._run_moe_forward.assert_called_once()

    def test_eager_expert_replay_matches_per_expert_packed_swiglu(self):
        """Replay the non-grouped EP expert path with independent expert activations."""
        experts = SimpleNamespace(
            _ep_apply_gate=lambda gate_up: functional.silu(gate_up.chunk(2, dim=-1)[0])
            * gate_up.chunk(2, dim=-1)[1]
        )
        gate_up = torch.randn(2, 6, 4)
        down = torch.randn(2, 4, 3)
        values = torch.randn(5, 4)
        loads = (2, 3)

        actual = _MoERoutingRuntime._run_eager_experts(
            experts, "packed_gate_up", (gate_up, down), values, loads,
        )
        expected = []
        start = 0
        for expert, load in enumerate(loads):
            rows = values[start:start + load]
            packed = functional.linear(rows, gate_up[expert])  # pylint: disable=not-callable
            gate, up = packed.chunk(2, dim=-1)
            expected.append(
                functional.linear(functional.silu(gate) * up, down[expert])  # pylint: disable=not-callable
            )
            start += load

        torch.testing.assert_close(actual, torch.cat(expected))


class TestDryRunExecution(unittest.TestCase):
    """Tests for FakeTensor execution, memory accounting, and reporting."""

    def test_fake_step_runs_forward_backward_optimizer_and_builds_report(self):
        """Drive TextTrainer.train over an adapted real batch and report memory."""
        from hyper_parallel.trainer.runtime.model_integration import (  # pylint: disable=import-outside-toplevel
            DisabledModelIntegrationSession,
        )

        runner = HyperModelsDryRunRunner(_config(), DryRunRuntime(0, 1, 0))
        runner._simulation_device = "cpu"
        runner._target_device = "cuda"
        simulate_device_runtime(True)
        self.addCleanup(simulate_device_runtime, False)
        raw_batch = (
            {"inputs": torch.ones(1, 4)},
            {"labels": torch.zeros(1, 4, dtype=torch.long)},
        )

        with FakeTensorMode(allow_non_fake_inputs=True) as fake_mode:
            model = _TinyModel()
            base = BaseTrainer.__new__(BaseTrainer)
            base.config = runner.config
            base.local_rank = 0
            base.global_rank = 0
            base.world_size = 1
            base.device = torch.device("cpu")
            base.model = model
            base.model_config = model.config
            base.model_parts = [model]
            base.hsdp_model_parts = []
            base.mesh = SimpleNamespace(
                dp_size=1, dp_replicate_size=1, dp_shard_size=1, tp_size=1,
                cp_size=1, ep_size=1, pp_size=1, tp_rank=0, dp_rank=0,
                loss_parallel=False, sequence_parallel=False,
                dp_cp_mesh=None, device_mesh=None,
            )
            base.dp_cp_mesh = None
            base.device_mesh = None
            base.loss_fn = _KwargLoss()
            base.optimizer = torch.optim.SGD(model.parameters(), lr=0.1, foreach=False)
            base.lr_scheduler = None
            base.graph_compiler = None
            base.num_micro_batches = 1
            base.model_integration = DisabledModelIntegrationSession()
            base.fsdp_runtime_diagnostics = None
            base.train_dataloader = _StubDataLoader([raw_batch])
            base._dryrun_data_adapter = DryRunDataAdapter(
                next, vocab_size=4, tp_size=1, fake_mode=fake_mode, device=torch.device("cpu"),
            )
            base.get_batch = base._dryrun_data_adapter
            base._build_training_context()
            base._compute_train_iters()
            base._init_callbacks()
            report = runner._execute_step(base)

        self.assertEqual(report["metadata"]["num_micro_batches"], 1)
        self.assertEqual(report["metadata"]["parallel"]["dp"], 1)
        self.assertGreater(report["summary"]["peak_bytes"], 0)
        self.assertEqual(report["metadata"]["target_device"], "cuda")
        self.assertIs(type(report["metadata"]["torch_version"]), str)
        self.assertTrue(report["device_traces"][0])
        self.assertGreaterEqual(report["summary"]["current_bytes"], 96)
        self.assertLess(report["summary"]["current_bytes"], 512)
        self.assertNotIn("modules", report)
        self.assertNotIn("peak_breakdown_bytes", report["summary"])

    def test_data_adapter_updates_token_replay_for_each_batch(self):
        """Refresh TP token ownership and scalar shims from each consumed batch."""
        batches = [
            (
                {"inputs": torch.ones(1, 4)},
                {"shift_labels": torch.tensor([[1, -100, 2, -100]])},
            ),
            (
                {"inputs": torch.ones(1, 4)},
                {"shift_labels": torch.tensor([[1, 2, 3, -100]])},
            ),
        ]
        replayed_batches = [
            DryRunTrainingBatch({}, {}, {"foundation_tokens": 2}, 2, (1, 1)),
            DryRunTrainingBatch({}, {}, {"foundation_tokens": 3}, 3, (2, 1)),
        ]
        adapter = DryRunDataAdapter(
            next, vocab_size=4, tp_size=2, fake_mode=FakeTensorMode(), device=torch.device("cpu"),
        )
        adapter.tp_replay = MagicMock()
        adapter.scalar_shim = MagicMock()
        iterator = iter(batches)
        with patch("hyper_parallel.tools.dryrun.data_adapter.mock_training_batch", side_effect=replayed_batches):
            adapter(iterator)
            adapter(iterator)

        self.assertEqual(adapter.batch_count, 2)
        self.assertEqual(adapter.last_token_counts, {"foundation_tokens": 3})
        self.assertEqual(adapter.tp_replay.update.call_args_list, [
            unittest.mock.call(2, (1, 1)),
            unittest.mock.call(3, (2, 1)),
        ])
        self.assertEqual(adapter.scalar_shim.clear.call_count, 2)

    def _run_tiny_adamw(self, steps: int) -> dict[str, Any]:
        """Execute ``steps`` simulated steps with lazy AdamW optimizer state."""
        from hyper_parallel.trainer.runtime.model_integration import (  # pylint: disable=import-outside-toplevel
            DisabledModelIntegrationSession,
        )
        from hyper_parallel.core.optimizer.adamw import AdamW  # pylint: disable=import-outside-toplevel

        config = _config()
        config.training.train_iters = steps
        runner = HyperModelsDryRunRunner(config, DryRunRuntime(0, 1, 0))
        runner._simulation_device = "cpu"
        runner._target_device = "cuda"
        simulate_device_runtime(True)
        self.addCleanup(simulate_device_runtime, False)

        raw_batches = [
            (
                {"inputs": torch.ones(8, 4)},
                {"labels": torch.zeros(8, 4, dtype=torch.long)},
            )
            for _ in range(steps)
        ]
        with FakeTensorMode(allow_non_fake_inputs=True) as fake_mode:
            model = _TinyModel()
            base = BaseTrainer.__new__(BaseTrainer)
            base.config = runner.config
            base.local_rank = 0
            base.global_rank = 0
            base.world_size = 1
            base.device = torch.device("cpu")
            base.model = model
            base.model_config = model.config
            base.model_parts = [model]
            base.hsdp_model_parts = []
            base.mesh = SimpleNamespace(
                dp_size=1, dp_replicate_size=1, dp_shard_size=1, tp_size=1,
                cp_size=1, ep_size=1, pp_size=1, tp_rank=0, dp_rank=0,
                loss_parallel=False, sequence_parallel=False,
                dp_cp_mesh=None, device_mesh=None,
            )
            base.dp_cp_mesh = None
            base.device_mesh = None
            base.loss_fn = _KwargLoss()
            base.optimizer = AdamW(model.parameters(), lr=1e-3)
            base.lr_scheduler = None
            base.graph_compiler = None
            base.num_micro_batches = 1
            base.model_integration = DisabledModelIntegrationSession()
            base.fsdp_runtime_diagnostics = None
            base.train_dataloader = _StubDataLoader(raw_batches)
            base._dryrun_data_adapter = DryRunDataAdapter(
                next, vocab_size=4, tp_size=1, fake_mode=fake_mode, device=torch.device("cpu"),
            )
            base.get_batch = base._dryrun_data_adapter
            base._build_training_context()
            base._compute_train_iters()
            base._init_callbacks()
            return runner._execute_step(base)

    def test_multi_step_captures_lazy_optimizer_state_in_steady_state_peak(self):
        """Step 2 overlaps forward/backward peaks with Step 0's lazy AdamW states."""
        report_step1 = self._run_tiny_adamw(steps=1)
        report_step2 = self._run_tiny_adamw(steps=2)
        self.assertEqual(report_step1["metadata"]["steps"], 1)
        self.assertEqual(report_step2["metadata"]["steps"], 2)
        self.assertEqual(report_step2["metadata"]["batches_consumed"], 2)
        self.assertGreater(
            report_step2["summary"]["peak_bytes"],
            report_step1["summary"]["peak_bytes"],
        )

    def test_fake_host_scalar_shim_preserves_scalar_dtypes(self):
        """Integer and boolean FakeTensors return int/bool from .item() and .tolist()."""
        shim = FakeHostScalarShim()
        with FakeTensorMode(), shim:
            int_t = torch.empty((), dtype=torch.int64)
            vec_t = torch.empty((2,), dtype=torch.int64)
            bool_t = torch.empty((), dtype=torch.bool)
            float_t = torch.empty((), dtype=torch.float32)
            shim.register(int_t, 7)
            shim.register(bool_t, 1)
            shim.register(float_t, 2.5)
            int_val = int_t.item()
            bool_val = bool_t.item()
            float_val = float_t.item()
            vec_list = vec_t.tolist()
        self.assertIs(type(int_val), int)
        self.assertEqual(int_val, 7)
        self.assertIs(type(bool_val), bool)
        self.assertTrue(bool_val)
        self.assertIs(type(float_val), float)
        self.assertEqual(float_val, 2.5)
        self.assertEqual(vec_list, [0, 0])
        self.assertTrue(all(item.__class__ is int for item in vec_list))

    def test_trace_peak_bytes_includes_pre_window_resident_segments(self):
        """trace_peak_bytes adds pre-existing resident bytes inferred from segments."""
        st_file = Path(__file__).resolve().parents[3] / "torch/tools/dryrun_sync_common.py"
        if not st_file.exists():
            self.skipTest("tests/torch/tools/dryrun_sync_common.py is unavailable in UT-only bundle")
        spec = importlib.util.spec_from_file_location("dryrun_sync_common", st_file)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        dryrun_sync_common = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dryrun_sync_common)
        snapshot = {
            "segments": [{"active_size": 1000}],
            "device_traces": [[
                {"action": "alloc", "size": 500},
                {"action": "free_completed", "size": 500},
                {"action": "alloc", "size": 200},
            ]],
        }
        self.assertEqual(dryrun_sync_common.trace_peak_bytes(snapshot), 1300)
        self.assertEqual(
            dryrun_sync_common.device_memory_trend(snapshot, points=2),
            [
                {"position_percent": 50, "live_bytes": 800, "peak_bytes": 1300},
                {"position_percent": 100, "live_bytes": 1000, "peak_bytes": 1300},
            ],
        )


@dataclass
class _MetaBatchSample:
    """Dataclass fixture for collect_tensor_leaves and serialize_batch_shapes."""

    tensor: torch.Tensor
    note: str


class TestDryRunRunnerCoverage(unittest.TestCase):
    """Comprehensive unit tests for HyperModelsDryRunRunner and CLI entry."""

    def test_validate_config_and_topology_error_paths(self):
        """Exercise static validation errors across config, snapshot, rank, features, and topology."""
        rt = DryRunRuntime(rank=0, world_size=8, local_rank=0)

        with patch.object(torch, "__version__", "2.5.0"):
            with self.assertRaisesRegex(RuntimeError, "PyTorch >= 2.7"):
                HyperModelsDryRunRunner._check_torch_version()

        cfg = _config()
        cfg.dry_run = None
        self.assertIsInstance(HyperModelsDryRunRunner(cfg, rt)._validate_config(), DryRunConfig)

        cfg = _config()
        cfg.dry_run = {"unknown_field": 1}
        with self.assertRaisesRegex(ValueError, "Invalid dry_run"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.dry_run = "bad"
        with self.assertRaisesRegex(TypeError, "must resolve to a DryRunConfig"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.dry_run = {"snapshot": {"path": "outputs/dry_run"}}
        with self.assertRaisesRegex(ValueError, "dry_run.snapshot has been removed"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.dry_run.rank_id = -1
        with self.assertRaisesRegex(ValueError, "dry_run.rank_id"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.training.micro_batch_size = 0
        with self.assertRaisesRegex(ValueError, "micro_batch_size"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.activation_checkpoint = SimpleNamespace(mode="unsupported")
        with self.assertRaisesRegex(NotImplementedError, "activation checkpoint"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.hyper_offload.enable = True
        with self.assertRaisesRegex(NotImplementedError, "hyper_offload"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.fsdp_config.activation_checkpointing = True
        with self.assertRaisesRegex(NotImplementedError, "FSDP activation checkpointing"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.peft = object()
        with self.assertRaisesRegex(NotImplementedError, "PEFT"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.compile.enabled = True
        with self.assertRaisesRegex(NotImplementedError, "torch.compile"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.accelerator.pp_size = 2
        with self.assertRaisesRegex(NotImplementedError, "pipeline parallelism"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.dry_run.rank_id = 8
        with self.assertRaisesRegex(ValueError, "smaller than launcher world size"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.accelerator.tp_size = 0
        with self.assertRaisesRegex(ValueError, "positive integers"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.accelerator.tp_size = 3
        with self.assertRaisesRegex(ValueError, "not divisible by TP\\*CP\\*PP"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.fsdp_config.dp_shard_size = 3
        with self.assertRaisesRegex(ValueError, "dp_shard_size"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.accelerator.ep_size = 3
        with self.assertRaisesRegex(ValueError, "ep_size"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.fsdp_config.edp_shard_size = 3
        with self.assertRaisesRegex(ValueError, "edp_shard_size"):
            HyperModelsDryRunRunner(cfg, rt)._validate_config()

        cfg = _config()
        cfg.memory.enable = True
        cfg.memory.save_path = "/tmp/hp_dryrun_test_snap"
        HyperModelsDryRunRunner(cfg, rt)._validate_config()

    def test_device_resolution_and_simulation_device_selection(self):
        """Exercise resolve_target_device, select_simulation_device, and runtime.torch_device."""
        rt = DryRunRuntime(0, 1, 1)
        with patch("hyper_parallel.tools.dryrun.runtime.get_device_type", return_value="cuda"):
            self.assertEqual(resolve_target_device("invalid"), "cuda")
        with patch("hyper_parallel.tools.dryrun.runtime.get_device_type", return_value="cpu"):
            with self.assertRaisesRegex(RuntimeError, "requires dry_run.target_device"):
                resolve_target_device("invalid")

        with patch.object(torch.version, "cuda", None):
            self.assertEqual(select_simulation_device("cuda"), "cpu")

        with patch.object(torch.cuda, "current_device", return_value=0):
            # Card 0 comes from the backend, not from this worker's local rank (1).
            self.assertEqual(rt.torch_device("cuda"), torch.device("cuda", 0))
        self.assertEqual(rt.torch_device("cpu"), torch.device("cpu"))

    def test_fake_pg_mesh_build_prewarm_and_flat_buffer_helpers(self):
        """Exercise fake process group, distributed setup, materialization, and flat buffers."""
        cfg = _config()
        cfg.accelerator.tp_size = 2
        cfg.accelerator.cp_size = 2
        cfg.accelerator.ep_size = 2
        cfg.fsdp_config.dp_shard_size = 2
        cfg.fsdp_config.edp_shard_size = 2
        rt = DryRunRuntime(rank=0, world_size=8, local_rank=0)
        runner = HyperModelsDryRunRunner(cfg, rt)

        if dist.is_initialized():
            dist.destroy_process_group()
        # A preceding test may have cached this topology without process groups.
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)
        try:
            init_fake_process_group(rt)
            with self.assertRaisesRegex(RuntimeError, "already|before any process group"):
                init_fake_process_group(rt)
            setup = runner._build_distributed_setup(rt, "cpu")
            self.assertEqual(setup.mesh_context.dp_size, 2)
            self.assertEqual(setup.mesh_context.dp_replicate_size, 2)
            with fsdp_device_context(torch.device("cpu")):
                pass
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()

        plain_model = torch.nn.Linear(2, 2, device="meta")
        with FakeTensorMode(allow_non_fake_inputs=True):
            materialized = runner._materialize_fake_model(plain_model)
            self.assertTrue(hasattr(materialized.weight, "fake_mode"))
            materialized = runner._materialize_fake_model(materialized)
            self.assertTrue(hasattr(materialized.weight, "fake_mode"))

        bucket = MagicMock()
        param_group = SimpleNamespace(
            enable_zero_copy=True,
            _init_all_gather_buckets=MagicMock(),
            all_gather_buckets=[bucket],
            device=torch.device("cpu"),
        )
        hsdp_state = SimpleNamespace(lazy_init=MagicMock(), param_group=param_group)
        host_mod = torch.nn.Linear(2, 2)
        host_mod.hsdp_scheduler = SimpleNamespace(hsdp_state=hsdp_state)
        runner._initialize_flat_buffers(host_mod)
        hsdp_state.lazy_init.assert_called_once()
        param_group._init_all_gather_buckets.assert_called_once()
        bucket.init_flat_param_buffer.assert_called_once_with(torch.device("cpu"))

    def test_data_helpers_metadata_and_run_lifecycle(self):
        """Exercise metadata helpers and the single simulation lifecycle."""
        cfg = _config()
        rt = DryRunRuntime(rank=0, world_size=1, local_rank=0)
        runner = HyperModelsDryRunRunner(cfg, rt)

        sample = _MetaBatchSample(tensor=torch.ones(2, 3), note="ok")
        leaves = collect_tensor_leaves({"dc": sample, "seq": [torch.zeros(1), (torch.ones(2), 5)]})
        self.assertEqual(len(leaves), 3)
        meta = serialize_batch_shapes({"dc": sample, "seq": [torch.zeros(1), "txt"]})
        self.assertEqual(meta["dc"]["tensor"]["shape"], [2, 3])
        self.assertEqual(meta["dc"]["note"], "ok")
        self.assertEqual(meta["seq"][1], "txt")

        opt = MagicMock()
        opt.param_groups = [{"params": [torch.ones(2)]}]
        opt.state = {0: {"exp_avg": torch.zeros(2)}}
        base_stub = SimpleNamespace(
            model=torch.nn.Linear(2, 2),
            optimizer=SimpleNamespace(chained_optimizers=[opt]),
        )
        existing = list(runner._existing_tensors(base_stub))
        self.assertGreaterEqual(len(existing), 3)

        with patch("hyper_parallel.tools.dryrun.runner.fake_process_group", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "failed during distributed_setup: boom"):
                runner._run_simulation(rt, FakeTensorMode(), None)

        with (
            patch(
                "hyper_parallel.tools.dryrun.runner.fake_process_group",
                side_effect=NotImplementedError("op::missing"),
            ),
            patch("hyper_parallel.tools.dryrun.runner.unsupported_operator_hint", return_value="register op"),
        ):
            with self.assertRaisesRegex(RuntimeError, "register op"):
                runner._run_simulation(rt, FakeTensorMode(), None)

        with (
            patch("hyper_parallel.tools.dryrun.runner.resolve_target_device", return_value="npu"),
            patch("hyper_parallel.tools.dryrun.runner.select_simulation_device", return_value="cpu"),
            patch.object(runner, "_run_simulation", return_value={"summary": {"peak_bytes": 123}}) as simulate,
            patch("hyper_parallel.tools.dryrun.runtime.simulate_device_runtime"),
            patch("hyper_parallel.tools.dryrun.runtime.release_simulated_stream_holds") as mock_release,
        ):
            result = runner.run()
        self.assertEqual(result["summary"]["peak_bytes"], 123)
        simulate.assert_called_once()
        mock_release.assert_called_once()

    def test_cli_helpers_and_main_entry(self):
        """Exercise config resolution and main() under the launcher environment."""
        self.assertIsInstance(resolve_dryrun_config({}), DryRunConfig)
        self.assertIsInstance(resolve_dryrun_config(None), DryRunConfig)
        with self.assertRaisesRegex(TypeError, "mapping, or null"):
            resolve_dryrun_config("bad")
        with self.assertRaisesRegex(ValueError, "WORLD_SIZE"):
            DryRunConfig().validate(world_size=0)

        cfg = _config(DryRunConfig(rank_id=1))
        with (
            patch.dict(os.environ, {"RANK": "1", "WORLD_SIZE": "2", "LOCAL_RANK": "1"}, clear=True),
            patch("hyper_parallel.trainer.config.parser.parse_training_args", return_value=cfg),
            patch("hyper_parallel.tools.dryrun.HyperModelsDryRunRunner") as mock_runner_cls,
        ):
            mock_runner_cls.return_value.run.return_value = {"summary": {"peak_bytes": 1024}}
            dryrun_main.main()
            mock_runner_cls.return_value.run.assert_called_once()
            runtime = mock_runner_cls.call_args.args[1]
            self.assertEqual((runtime.rank, runtime.world_size, runtime.local_rank), (1, 2, 1))

    def test_runner_logger_enables_info(self):
        """The runner logger must accept INFO so the memory summary is visible."""
        from hyper_parallel.tools.dryrun import runner as runner_module

        self.assertTrue(runner_module.logger.isEnabledFor(logging.INFO))

    def test_run_simulation_logs_memory_summary_with_rank_and_step(self):
        """The simulation logs one trainer-format memory line with the run's step and ranks."""
        from hyper_parallel.tools.dryrun import runner as runner_module

        rt = DryRunRuntime(rank=2, world_size=8, local_rank=0)
        runner = HyperModelsDryRunRunner(_config(), rt)
        base = SimpleNamespace(
            state=SimpleNamespace(global_step=7),
            mesh=SimpleNamespace(tp_rank=1, dp_rank=3),
        )
        snapshot = {"summary": {"peak_bytes": 4096}}
        with (
            patch.object(runner_module, "logger") as mock_logger,
            patch.object(runner_module, "fake_process_group"),
            patch.object(runner_module, "normalize_distributed_setup_overrides"),
            patch.object(runner_module, "fsdp_device_context"),
            patch.object(runner, "_build_distributed_setup", return_value=SimpleNamespace()),
            patch.object(runner, "_build_target_model", return_value=MagicMock()),
            patch.object(runner, "_record_model_dtype"),
            patch.object(runner, "_materialize_fake_model", return_value=MagicMock()),
            patch.object(runner, "_prepare_base", return_value=base),
            patch.object(runner, "_execute_step", return_value=snapshot),
        ):
            result = runner._run_simulation(rt, FakeTensorMode(), None)

        self.assertEqual(result, snapshot)
        mock_logger.info.assert_called_once_with(
            "Memory usage step=7 global_rank=2 tp_rank=1 dp_rank=3 "
            "max_memory_reserved=4096 max_memory_allocated=4096"
        )


if __name__ == "__main__":
    unittest.main()
