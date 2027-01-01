# Copyright 2026-2027 Huawei Technologies Co., Ltd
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
"""Training configuration entry point: a YAML file plus dotted CLI overrides."""

from __future__ import annotations

__all__ = [
    "parse_training_args",
]

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import yaml

from hyper_parallel.trainer.config.dry_run import DryRunConfig
from hyper_parallel.trainer.config.resolver import (
    ConfigResolutionError,
    replace_override_path,
    resolve_config,
)
from hyper_parallel.trainer.config.trainer import TrainerConfig


class _TrainingConfigLoader(yaml.SafeLoader):
    """Reject duplicate keys in the YAML ops mapping."""

    def get_single_data(self) -> object:
        """Construct one configuration document after checking for duplicate ops keys."""
        root = self.get_single_node()
        if root is None:
            return None
        if isinstance(root, yaml.MappingNode):
            ops_nodes = [value for key, value in root.value if isinstance(key, yaml.ScalarNode) and key.value == "ops"]
            if len(ops_nodes) > 1:
                raise ConfigResolutionError("$.ops", "duplicate ops mapping")
            if ops_nodes and isinstance(ops_nodes[0], yaml.MappingNode):
                seen = set()
                for key, _ in ops_nodes[0].value:
                    if isinstance(key, yaml.ScalarNode):
                        if key.value in seen:
                            raise ConfigResolutionError("$.ops", f"duplicate family {key.value!r}")
                        seen.add(key.value)
        return self.construct_document(root)


def _parse_override_tokens(tokens: Sequence[str]) -> list[tuple[str, str]]:
    """Split ``--field=value`` CLI tokens into validated paths and raw values."""
    parsed = []
    for token in tokens:
        if not token.startswith("--") or token == "--":
            raise ConfigResolutionError(
                "CLI", f"expected a dotted override in '--field=value' form, got {token!r}"
            )
        option = token[2:]
        if "=" not in option:
            raise ConfigResolutionError(
                "CLI", f"expected a dotted override in '--field=value' form, got {token!r}"
            )
        path, raw_value = option.split("=", 1)
        if not path or any(not part for part in path.split(".")):
            raise ConfigResolutionError("CLI", f"invalid override path {path!r}")
        parsed.append((path, raw_value))
    return parsed


def _apply_typed_overrides(
    config: TrainerConfig,
    overrides: Sequence[str],
) -> TrainerConfig:
    """Parse CLI override values and apply them to the resolved configuration."""
    config_with_overrides = config
    # ``dry_run`` is collected and applied once, after the other overrides, so
    # ``--dry_run.world_size=N --dry_run.rank_id=3`` does not depend on token
    # order and the block is validated once with all overrides in place.
    dry_run_fields: dict[str, object] = {}
    dry_run_source = ""
    for dot_path, raw_value in _parse_override_tokens(overrides):
        try:
            parsed_value = yaml.safe_load(raw_value)
        except yaml.YAMLError as exc:
            raise ConfigResolutionError(
                f"CLI.{dot_path}", f"invalid YAML value {raw_value!r}: {exc}"
            ) from exc
        parts = dot_path.split(".")
        if parts[0] == "dry_run" and len(parts) > 1:
            # ``--dry_run.rank_id=N`` on a recipe without a ``dry_run`` block:
            # one recipe file serves real runs and simulated runs. Every other
            # unset optional section keeps failing with "component was not
            # selected by the YAML".
            if len(parts) != 2 or parts[1] not in ("level", "rank_id", "world_size"):
                raise ConfigResolutionError(
                    f"CLI.{dot_path}",
                    f"unknown dry_run field {'.'.join(parts[1:])!r}: the block has "
                    "only level, rank_id and world_size",
                )
            dry_run_fields[parts[1]] = parsed_value
            dry_run_source = dot_path
            continue
        if len(parts) == 2 and parts[0] == "ops":
            selections = {**config_with_overrides.ops, parts[1]: parsed_value}
            try:
                config_with_overrides = replace(config_with_overrides, ops=selections)
            except ValueError as exc:
                raise ConfigResolutionError(f"CLI.{dot_path}", str(exc)) from exc
        else:
            config_with_overrides = replace_override_path(config_with_overrides, parts, parsed_value, path="")

    if not dry_run_fields:
        return config_with_overrides
    existing = config_with_overrides.dry_run
    if existing is None:
        merged_fields = dict(dry_run_fields)
    else:
        # Merge the block's existing values with every CLI override first and
        # construct once: rebuilding per token would validate intermediate
        # states (e.g. new rank_id against old world_size) and make the result
        # depend on token order.
        merged_fields = {
            "level": existing.level,
            "rank_id": existing.rank_id,
            "world_size": existing.world_size,
        }
        merged_fields.update(dry_run_fields)
    try:
        config_with_overrides = replace(
            config_with_overrides, dry_run=DryRunConfig(**merged_fields)
        )
    except ValueError as exc:
        raise ConfigResolutionError(f"CLI.{dry_run_source}", str(exc)) from exc
    return config_with_overrides


def _load_training_config(
    config_file: str | Path,
    cli_overrides: Sequence[str] = (),
) -> TrainerConfig:
    """Load a YAML configuration and apply CLI overrides."""
    config_path = Path(config_file)
    try:
        raw = yaml.load(config_path.read_text(encoding="utf-8"), Loader=_TrainingConfigLoader)
    except OSError as exc:
        raise ConfigResolutionError(config_path, f"could not read config file: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigResolutionError(config_path, f"invalid YAML: {exc}") from exc

    config = resolve_config(raw)
    config = _apply_typed_overrides(config, cli_overrides)
    model_options = getattr(config.model, "config_overrides", None)
    if config.training.enable_vl40_optimization or (
        isinstance(model_options, dict) and model_options.get("hp_vl40_fast_path") is True
    ):
        # Resolve the optional adapter only after all overrides, outside trainer initialization.
        from hyper_parallel.models.qwen3_5_moe.qwen3_5_moe_spec import (
            apply_vl40_optimization,
        )

        try:
            return apply_vl40_optimization(config)
        except ValueError as exc:
            raise ConfigResolutionError("training.enable_vl40_optimization", str(exc)) from exc
    return config


def parse_training_args(argv: Sequence[str] | None = None) -> TrainerConfig:
    """Parse a YAML configuration path and CLI overrides into a ``TrainerConfig``.

    Args:
        argv: Argument tokens excluding the program name. Uses ``sys.argv[1:]``
            when ``None``. The configuration path precedes any
            ``--field=value`` overrides.

    Returns:
        The resolved configuration with CLI overrides applied.

    Raises:
        ConfigResolutionError: The file cannot be read, or the YAML
            configuration or CLI overrides are invalid.
        SystemExit: Help is requested or required command-line arguments
            are missing.

    Example:
        config = parse_training_args(["train.yaml", "--accelerator.tp_size=4"])
    """
    parser = argparse.ArgumentParser(description="HyperParallel training config")
    parser.add_argument("config_file", help="Path to the YAML training config")
    args, overrides = parser.parse_known_args(argv)
    return load_training_config(args.config_file, overrides)


def load_training_config(
    config_file: str | Path,
    cli_overrides: Sequence[str] = (),
) -> TrainerConfig:
    """Load a training YAML into ``TrainerConfig``.

    Args:
        config_file: Path to the YAML training config.
        cli_overrides: Canonical ``--field=value`` dotted overrides.

    Returns:
        Resolved training configuration, carrying the resolved YAML path and
        remaining CLI overrides for callers that need the source of the
        configuration (codegen artifact layout, signature, dry-run dispatch).
    """
    config = _load_training_config(config_file, cli_overrides)
    config._yaml_path = str(Path(config_file).resolve())  # pylint: disable=protected-access
    setattr(config, "_cli_overrides", list(cli_overrides))
    return config
