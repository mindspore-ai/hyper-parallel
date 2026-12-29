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
"""CLI override contracts for the trainer config entry point.

The override layer spans :mod:`~hyper_parallel.trainer.config.parser` (token and
YAML-value parsing) and :mod:`~hyper_parallel.trainer.config.resolver` (typed
writes into the resolved config tree). These tests pin the user-visible
behaviour of ``--a.b=c`` overrides: annotation-driven coercion, the three write
paths (Target argument / mapping key / dataclass field), and the error messages
for bad tokens, unknown names and type mismatches.
"""

import tempfile
import unittest
from pathlib import Path
from typing import Dict, Optional

from hyper_parallel.trainer.config import MemoryConfig, ProfilingConfig
from hyper_parallel.trainer.config.monitor import ExpertMonitorConfig
from hyper_parallel.trainer.config.parser import parse_training_args
from hyper_parallel.trainer.config.resolver import ConfigResolutionError

from tests.common.mark_utils import arg_mark


def _sample_model(  # pylint: disable=unused-argument
    width: int,
    depth: int = 2,
    *,
    activation: str = "gelu",
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Model target whose parameters the override tests rewrite."""


def _sample_optimizer(  # pylint: disable=unused-argument
    learning_rate: float,
    *,
    clip: bool = False,
) -> None:
    """Optimizer target whose parameters the override tests rewrite."""


_SAMPLE_YAML = """
model:
  _target_: {module}._sample_model
  width: 8
  metadata:
    owner: default
optimizer:
  _target_: {module}._sample_optimizer
  learning_rate: 0.01
"""


class TestConfigOverrides(unittest.TestCase):
    """``--a.b=c`` overrides applied to a resolved trainer config."""

    def _parse(self, *overrides: str):
        """Write the sample YAML into a temporary directory and parse it."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "train.yaml"
            yaml_path.write_text(_SAMPLE_YAML.format(module=__name__), encoding="utf-8")
            return parse_training_args([str(yaml_path), *overrides])

    def test_manual_gc_overrides_in_either_order(self) -> None:
        """Feature: Manual GC configuration.
        Description: Supply the switch and both intervals in either CLI order.
        Expectation: Both commands resolve to the same valid policy.
        """
        options = ("--training.manual_gc=true", "--training.gc_steps=100", "--training.minor_gc_steps=5")
        for tokens in (options, options[::-1]):
            with self.subTest(tokens=tokens):
                training = self._parse(*tokens).training
                training.validate_gc()
                self.assertIs(training.manual_gc, True)
                self.assertEqual(training.gc_steps, 100)
                self.assertEqual(training.minor_gc_steps, 5)

    def test_cce_recipe(self) -> None:
        """Feature: Chunked cross entropy
        Description: Resolve optional CCE settings, serialize them and reject invalid combinations.
        Expectation: The trainer preserves valid policies and rejects an incompatible backend.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "cce.yaml"
            base = _SAMPLE_YAML.format(module=__name__)
            options = "ops:\n  chunked_cross_entropy: ascendc\ncce:\n"
            path.write_text(base + options + "  cache: 256MiB\n", encoding="utf-8")
            config = parse_training_args([str(path)])
            self.assertEqual(config.cce.projection(), (256 * 2**20, False))
            self.assertEqual(config.to_dict()["cce"], {"cache": "256MiB"})
            path.write_text(base + options + "  cache: full\n", encoding="utf-8")
            self.assertEqual(parse_training_args([str(path)]).cce.projection(), (0, True))
            for bad in ("cce:\n  cache: full\n", options + "  typo: 1\n", options + "  stage_weights: true\n",
                        options + "  cache: 0MiB\n", options + "  cache: 256MB\n", options + "  extended_grid: true\n"):
                with self.subTest(recipe=bad), self.assertRaises((ValueError, ConfigResolutionError)):
                    path.write_text(base + bad, encoding="utf-8")
                    parse_training_args([str(path)])
        self.assertEqual(self._parse().cce.projection(), (0, False))

    def test_dry_run_overrides_merge_before_validating(self) -> None:
        """Feature: Dry-run CLI override merge. Description: Apply rank/world overrides together.
        Expectation: Order-independent; no intermediate validation failure.
        """
        block = "dry_run:\n  rank_id: 3\n  world_size: 4\n"
        for tokens in (
            ("--dry_run.rank_id=5", "--dry_run.world_size=8"),
            ("--dry_run.world_size=8", "--dry_run.rank_id=5"),
        ):
            with self.subTest(tokens=tokens):
                with tempfile.TemporaryDirectory() as tmpdir:
                    yaml_path = Path(tmpdir) / "train.yaml"
                    yaml_path.write_text(
                        _SAMPLE_YAML.format(module=__name__) + block, encoding="utf-8"
                    )
                    config = parse_training_args([str(yaml_path), *tokens])
                self.assertEqual(
                    (config.dry_run.level, config.dry_run.rank_id, config.dry_run.world_size),
                    (1, 5, 8),
                )
                self.assertEqual(config._cli_overrides, list(tokens))

    def test_dry_run_cli_creation_and_returned_overrides(self) -> None:
        """Feature: Dry-run CLI creation. Description: Options before the recipe path.
        Expectation: Remaining overrides exclude the recipe positional.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "train.yaml"
            yaml_path.write_text(_SAMPLE_YAML.format(module=__name__), encoding="utf-8")
            config = parse_training_args([
                "--memory.enable=true",
                str(yaml_path),
                "--dry_run.rank_id=3",
                "--dry_run.world_size=4",
            ])
        self.assertEqual(
            (config.dry_run.level, config.dry_run.rank_id, config.dry_run.world_size),
            (1, 3, 4),
        )
        self.assertEqual(
            config._cli_overrides,
            ["--memory.enable=true", "--dry_run.rank_id=3", "--dry_run.world_size=4"],
        )

    def test_worker_recovery_defaults_and_overrides(self) -> None:
        """Resolve the nested recovery switch and Controller endpoint overrides."""
        config = self._parse()
        self.assertFalse(config.high_availability.worker_recovery.enable)
        self.assertTrue(config.high_availability.worker_recovery.mirror_metadata)
        config = self._parse(
            "--high_availability.worker_recovery.enable=true",
            "--high_availability.worker_recovery.controller_ip=127.0.0.1",
            "--high_availability.worker_recovery.controller_port=18000",
        )
        recovery = config.high_availability.worker_recovery
        self.assertTrue(recovery.enable)
        self.assertEqual(recovery.controller_ip, "127.0.0.1")
        self.assertEqual(recovery.controller_port, 18000)
        self.assertEqual(config.to_dict()["high_availability"]["worker_recovery"], {
            "enable": True, "controller_ip": "127.0.0.1", "controller_port": 18000,
            "mirror_metadata": True,
        })
        config = self._parse("--high_availability.worker_recovery.mirror_metadata=false")
        self.assertFalse(config.high_availability.worker_recovery.mirror_metadata)

    def test_worker_recovery_yaml(self) -> None:
        """Parse nested recovery YAML and preserve the default Controller port."""
        recovery_yaml = """high_availability:
  worker_recovery:
    enable: true
    controller_ip: 127.0.0.1
    mirror_metadata: false
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "train.yaml"
            yaml_path.write_text(
                _SAMPLE_YAML.format(module=__name__) + recovery_yaml, encoding="utf-8"
            )
            config = parse_training_args([str(yaml_path)])
        self.assertTrue(config.high_availability.worker_recovery.enable)
        self.assertFalse(config.high_availability.worker_recovery.mirror_metadata)
        self.assertEqual(config.high_availability.worker_recovery.controller_port, 8000)
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_interleaved_pipeline_checkpoint_options(self) -> None:
        """Feature: Checkpoint policy for an interleaved text Trainer.
        Description: Parse the pipeline schedule with DCP or with direct HF export.
        Expectation: DCP is accepted and incomplete stage-local HF export is rejected before launch.
        """
        options = ("--accelerator.pp_size=2", "--pipeline.schedule=interleaved_1f1b")
        config = self._parse(*options, "--checkpoint.save_ckpt=true")
        self.assertEqual(config.pipeline.local_stage_count, 2)
        with self.assertRaisesRegex(ValueError, "HF export"):
            self._parse(*options, "--checkpoint.save_hf_weights=true")

    def test_monitor_is_disabled_unless_explicitly_enabled(self) -> None:
        """Feature: Monitor defaults.

        Description: Parse an omitted or explicit monitoring switch.
        Expectation: Monitoring is opt-in.
        """
        config = self._parse()
        self.assertFalse(config.monitor.enabled)
        self.assertFalse(config.to_dict()["monitor"]["enabled"])
        self.assertTrue(self._parse("--monitor.enabled=true").monitor.enabled)
        self.assertFalse(self._parse("--monitor.enabled=false").monitor.enabled)

    def test_monitor_configuration_has_one_sampling_vocabulary(self) -> None:
        """Feature: Monitor YAML. Description: Typed overrides. Expectation: No duplicate cadence keys."""
        config = self._parse(
            "--monitor.local_loss=true", "--monitor.local_grad_norm=true", "--monitor.log_tflops=true",
            "--monitor.report_to=[console,wandb]", "--monitor.wandb.mode=offline",
            "--monitor.datasets.top_n_tokens=8", "--monitor.datasets.log_level=warn",
        )
        self.assertIs(config.monitor.local_loss, True)
        self.assertIs(config.monitor.local_grad_norm, True)
        self.assertNotIn("check_fsdp_runtime", config.to_dict()["monitor"])
        self.assertEqual(config.monitor.datasets.log_level, "warn")
        self.assertEqual(config.to_dict()["debug"], {"check_fsdp_runtime": False})
        self.assertNotIn("wandb", config.to_dict())
        self.assertTrue(config.monitor.log_tflops)
        self.assertNotIn("log_tflops", config.to_dict()["training"])
        self.assertEqual(config.monitor.wandb.mode, "offline")
        self.assertEqual(config.monitor.datasets.top_n_tokens, 8)
        self.assertIs(config.to_dict()["monitor"]["local_loss"], True)
        for override in ("--monitor.sinks=[console]", "--monitor.timing=true",
                         "--monitor.report_rank=[0,1]",
                         "--training.log_tflops=true", "--debug.check_nan_inf=true", "--debug.check_dataset=debug",
                         "--wandb.enabled=true", "--monitor.datasets.log_level=invalid",
                         "--monitor.check_fsdp_runtime=true", "--monitor.mfu=true",
                         "--monitor.logging_steps=2", "--monitor.sampler_steps=2",
                         "--monitor.local_loss.every_n_steps=2", "--monitor.moe.include_children=true",
                         "--monitor.local_loss.enabled=true", "--monitor.local_loss.sampler_steps=2",
                         "--monitor.local_grad_norm.enabled=true", "--monitor.local_grad_norm.sampler_steps=2",
                         "--monitor.local_loss={enabled: true}", "--monitor.local_grad_norm.modules=[]",
                         "--monitor.local_grad_norm.modules=[model.layers.0]"):
            with self.subTest(override=override), self.assertRaises(ConfigResolutionError):
                self._parse(override)

    def test_monitor_parameter_selector_and_writer_rank(self) -> None:
        """Parse bool, regex and regex-list selectors plus a single optional writer rank."""
        for value, expected in (("false", False), ("weight$", "weight$"), ("[weight$, bias$]", ["weight$", "bias$"])):
            with self.subTest(value=value):
                config = self._parse(f"--monitor.local_grad_norm={value}", "--monitor.report_rank=3")
                self.assertEqual(config.monitor.local_grad_norm, expected)
                self.assertEqual(config.monitor.report_rank, 3)
        self.assertIsNone(self._parse().monitor.report_rank)
        with self.assertRaisesRegex(ValueError, "monitor.report_to"):
            self._parse("--monitor.report_to=[jsonl]")
        for value in ("[]", "123", "['[']"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "local_grad_norm"):
                self._parse(f"--monitor.local_grad_norm={value}")

    def test_monitor_moe_layer_selection_configuration(self) -> None:
        """Layer selection defaults to all and accepts only unique non-negative integer IDs."""
        self.assertIsNone(self._parse().monitor.moe.layers)
        config = self._parse("--monitor.moe.layers=[0,5,10]")
        self.assertEqual(config.to_dict()["monitor"]["moe"]["layers"], [0, 5, 10])
        for layers in ([], [-1], [1, 1], [True], [1.5], "0,5", ["0"]):
            with self.subTest(layers=layers), self.assertRaisesRegex(ValueError, "monitor.moe.layers"):
                ExpertMonitorConfig(layers=layers)
        with self.assertRaisesRegex(ValueError, "sampler_steps"):
            ExpertMonitorConfig(sampler_steps=0)

    def test_reads_yaml_without_overrides(self) -> None:
        """YAML values survive, and the callable default is filled in."""
        config = self._parse()
        self.assertEqual(
            config.model.width, 8,
            msg=f"case: yaml_value_survives, width={config.model.width!r}")
        self.assertEqual(
            config.model.depth, 2,
            msg=f"case: callable_default_is_filled, depth={config.model.depth!r}")
        self.assertEqual(
            config.model.activation, "gelu",
            msg=f"case: keyword_default_is_filled, activation={config.model.activation!r}")

    def test_removed_activation_swap_root_field_is_rejected(self) -> None:
        """Standalone activation swap is no longer a Trainer configuration field."""
        for value in ("none", "attention"):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmpdir:
                yaml_path = Path(tmpdir) / "train.yaml"
                yaml_path.write_text(
                    _SAMPLE_YAML.format(module=__name__) + f"\nactivation_swap: {value}\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ConfigResolutionError, "activation_swap"):
                    parse_training_args([str(yaml_path)])

    def test_scalar_overrides_are_coerced(self) -> None:
        """Scalar overrides are coerced against the declared annotations."""
        config = self._parse("--model.width=16", "--model.depth=3", "--model.activation=silu")
        self.assertEqual(
            config.model.width, 16,
            msg=f"case: int_coercion, width={config.model.width!r}")
        self.assertEqual(
            config.model.depth, 3,
            msg=f"case: int_coercion_keyword_default, depth={config.model.depth!r}")
        self.assertEqual(
            config.model.activation, "silu",
            msg=f"case: str_coercion, activation={config.model.activation!r}")

    def test_profilers_share_enable_override(self) -> None:
        """Use the same switch for performance and memory profiling.

        Feature: Consistent profiler configuration switches.
        Description: Enable both profilers through CLI overrides.
        Expectation: Both enable fields are true and profiler.enabled is rejected.
        """
        config = self._parse("--profiler.enable=true", "--memory.enable=true")
        self.assertTrue(config.profiler.enable)
        self.assertTrue(config.memory.enable)
        with self.assertRaises(ConfigResolutionError):
            self._parse("--profiler.enabled=true")

    def test_profiler_warmup_yaml_and_override(self) -> None:
        """Resolve warmup steps from YAML and CLI overrides.

        Feature: Public profiler warmup configuration.
        Description: Read YAML warmup steps, then replace them through a dotted CLI override.
        Expectation: Both values reach the typed profiler configuration.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "train.yaml"
            yaml_path.write_text(
                _SAMPLE_YAML.format(module=__name__) + "\nprofiler:\n  start_step: 3\n  warmup_steps: 1\n",
                encoding="utf-8",
            )
            config = parse_training_args([str(yaml_path)])
            self.assertEqual(config.profiler.warmup_steps, 1)
            config = parse_training_args([str(yaml_path), "--profiler.warmup_steps=2"])
            self.assertEqual(config.profiler.warmup_steps, 2)

    def test_removed_profiler_options_are_rejected(self) -> None:
        """Reject removed options through every user configuration entry.

        Feature: Reduced profiler configuration surface.
        Description: Supply removed fields through Python constructors, YAML, and CLI overrides.
        Expectation: Each entry reports an unknown option before training starts.
        """
        options = (
            ("profiler", ProfilingConfig, "start_on_init", True),
            ("profiler", ProfilingConfig, "pipeline_stage_leaders", True),
            ("profiler", ProfilingConfig, "mstx", True),
            ("memory", MemoryConfig, "max_entries", 1000),
        )
        for section, config_type, name, value in options:
            with self.subTest(section=section, name=name):
                with self.assertRaisesRegex(TypeError, name):
                    config_type(**{name: value})
                with self.assertRaisesRegex(ConfigResolutionError, name):
                    self._parse(f"--{section}.{name}={str(value).lower()}")
                with tempfile.TemporaryDirectory() as tmpdir:
                    yaml_path = Path(tmpdir) / "train.yaml"
                    yaml_path.write_text(
                        _SAMPLE_YAML.format(module=__name__)
                        + f"\n{section}:\n  {name}: {str(value).lower()}\n",
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ConfigResolutionError, name):
                        parse_training_args([str(yaml_path)])

    def test_profiler_analysis_yaml_and_override(self) -> None:
        """Resolve nested analysis options from YAML and dotted CLI overrides.

        Feature: Public profiler analysis configuration.
        Description: Disable analysis in YAML, then enable asynchronous analysis through CLI.
        Expectation: Both sources populate the typed nested configuration.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "train.yaml"
            yaml_path.write_text(
                _SAMPLE_YAML.format(module=__name__)
                + "\nprofiler:\n  analysis:\n    enable: false\n    async_mode: false\n",
                encoding="utf-8",
            )
            config = parse_training_args([str(yaml_path)])
            self.assertFalse(config.profiler.analysis.enable)
            self.assertFalse(config.profiler.analysis.async_mode)
            config = parse_training_args([
                str(yaml_path), "--profiler.analysis.enable=true", "--profiler.analysis.async_mode=true",
            ])
            self.assertTrue(config.profiler.analysis.enable)
            self.assertTrue(config.profiler.analysis.async_mode)

    def test_optimizer_target_argument(self) -> None:
        """``--optimizer.<arg>`` reaches the optimizer target through the shorthand."""
        config = self._parse("--optimizer.learning_rate=0.5")
        self.assertEqual(
            config.optimizer.target.learning_rate, 0.5,
            msg=f"case: optimizer_target_shorthand, target={config.optimizer.target.to_dict()!r}")

    def test_type_mismatch_reports_annotation(self) -> None:
        """A value the annotation cannot accept fails at the override path."""
        with self.assertRaisesRegex(
            ConfigResolutionError,
            r"CLI\.model\.width: expected int, got str",
            msg="case: type_mismatch_reports_annotation",
        ):
            self._parse("--model.width=abc")

    def test_unknown_target_argument_suggests(self) -> None:
        """A misspelled target argument is reported with a suggestion."""
        with self.assertRaisesRegex(
            ConfigResolutionError,
            r"unknown target argument 'wdith'; did you mean 'width'\?",
            msg="case: unknown_target_argument_suggests",
        ):
            self._parse("--model.wdith=8")

    def test_nested_mapping_value(self) -> None:
        """An override below a mapping argument rewrites that key."""
        config = self._parse("--model.metadata.owner=tshu")
        self.assertEqual(
            config.model.metadata, {"owner": "tshu"},
            msg=f"case: nested_mapping_write, metadata={config.model.metadata!r}")

    def test_unknown_mapping_key(self) -> None:
        """Writing a key the mapping does not declare is rejected."""
        with self.assertRaisesRegex(
            ConfigResolutionError,
            r"unknown mapping key 'size'",
            msg="case: unknown_mapping_key",
        ):
            self._parse("--model.metadata.size=3")

    def test_unselected_component(self) -> None:
        """Overriding a component the YAML left unset is rejected."""
        with self.assertRaisesRegex(
            ConfigResolutionError,
            r"component was not selected",
            msg="case: unselected_component",
        ):
            self._parse("--dataset.foo=1")

    def test_unknown_root_field(self) -> None:
        """An unknown root field names the config type it was looked up on."""
        with self.assertRaisesRegex(
            ConfigResolutionError,
            r"unknown field 'nope' on TrainerConfig",
            msg="case: unknown_root_field",
        ):
            self._parse("--nope=1")

    def test_target_replacement_is_rejected(self) -> None:
        """``_target_`` cannot be rewritten through an override."""
        with self.assertRaisesRegex(
            ConfigResolutionError,
            r"changing _target_ through an override is not supported",
            msg="case: target_replacement_is_rejected",
        ):
            self._parse("--model._target_=other.callable")

    def test_bad_token(self) -> None:
        """A token that is not ``--field=value`` is rejected."""
        with self.assertRaisesRegex(
            ConfigResolutionError,
            r"expected a dotted override in '--field=value' form",
            msg="case: bad_token",
        ):
            self._parse("oops")

    def test_invalid_yaml_value(self) -> None:
        """A value that is not valid YAML is reported with the override path."""
        with self.assertRaisesRegex(
            ConfigResolutionError,
            r"invalid YAML value",
            msg="case: invalid_yaml_value",
        ):
            self._parse("--model.width=[unclosed")

    def test_dynamic_joint_graph(self) -> None:
        """Typed configuration enables the dynamic graph tracer."""
        config = self._parse(
            "--compile.enabled=true",
            "--compile.use_joint_graph=true",
            "--compile.dynamic=true",
        )
        self.assertTrue(config.compile.selects_graph_compiler())
        self.assertTrue(config.compile.dynamic)

    def test_ops_overrides_preserve_other_families(self) -> None:
        """Family overrides merge into selections and later values replace earlier ones."""
        config = self._parse("--ops.swiglu=native", "--ops.rms_norm=native", "--ops.swiglu=auto")
        self.assertEqual(config.ops, {"swiglu": "auto", "rms_norm": "native"})

    def test_invalid_ops_overrides_report_cli_path(self) -> None:
        """Invalid families, implementations and YAML value types identify their CLI key."""
        for token in ("--ops.unknown=native", "--ops.swiglu=unknown", "--ops.swiglu=null"):
            key = token.split("=", 1)[0][2:]
            with self.subTest(token=token), self.assertRaisesRegex(ConfigResolutionError, f"CLI.{key}"):
                self._parse(token)

    def test_duplicate_ops_yaml_keys_are_rejected(self) -> None:
        """Reject duplicate root ops mappings and repeated family keys before resolution."""
        cases = (("ops: {}\nops: {}\n", "duplicate ops mapping"),
                 ("ops:\n  swiglu: native\n  swiglu: auto\n", "duplicate family"))
        for selections, message in cases:
            with self.subTest(selections=selections), tempfile.TemporaryDirectory() as tmpdir:
                path = Path(tmpdir) / "train.yaml"
                path.write_text(_SAMPLE_YAML.format(module=__name__) + selections, encoding="utf-8")
                with self.assertRaisesRegex(ConfigResolutionError, message):
                    parse_training_args([str(path)])


if __name__ == "__main__":
    unittest.main()
