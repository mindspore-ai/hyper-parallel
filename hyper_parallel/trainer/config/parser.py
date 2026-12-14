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

from hyper_parallel.trainer.config.resolver import (
    ConfigResolutionError,
    replace_override_path,
    resolve_config,
)
from hyper_parallel.trainer.config.trainer import TrainerConfig


class _TrainingConfigLoader(yaml.SafeLoader):
    """Reject duplicate keys in the YAML ops mapping."""

    @classmethod
    def parse(cls, text: str) -> object:
        """Use SafeLoader with the training-specific duplicate key checks."""
        loader = cls(text)
        try:
            return loader.get_single_data()
        finally:
            loader.dispose()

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
    for dot_path, raw_value in _parse_override_tokens(overrides):
        try:
            parsed_value = yaml.safe_load(raw_value)
        except yaml.YAMLError as exc:
            raise ConfigResolutionError(
                f"CLI.{dot_path}", f"invalid YAML value {raw_value!r}: {exc}"
            ) from exc
        parts = dot_path.split(".")
        if len(parts) == 2 and parts[0] == "ops":
            selections = {**config_with_overrides.ops, parts[1]: parsed_value}
            try:
                config_with_overrides = replace(config_with_overrides, ops=selections)
            except ValueError as exc:
                raise ConfigResolutionError(f"CLI.{dot_path}", str(exc)) from exc
        else:
            config_with_overrides = replace_override_path(config_with_overrides, parts, parsed_value, path="")
    return config_with_overrides


def _load_training_config(
    config_file: str | Path,
    cli_overrides: Sequence[str] = (),
) -> TrainerConfig:
    """Load a YAML configuration and apply CLI overrides."""
    config_path = Path(config_file)
    try:
        raw = _TrainingConfigLoader.parse(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigResolutionError(config_path, f"could not read config file: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigResolutionError(config_path, f"invalid YAML: {exc}") from exc

    config = resolve_config(raw)
    return _apply_typed_overrides(config, cli_overrides)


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
        Resolved training configuration, carrying the resolved YAML path for
        callers that need the source of the configuration (codegen artifact
        layout, signature).
    """
    config = _load_training_config(config_file, cli_overrides)
    config._yaml_path = str(Path(config_file).resolve())  # pylint: disable=protected-access
    return config
