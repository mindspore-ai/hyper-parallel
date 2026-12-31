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
"""Prepare offline GPT indices from the same YAML and overrides as training."""

import argparse
import logging
from pathlib import Path

import yaml

from hyper_parallel.data.offline.data_config import resolve_dataset_type
from hyper_parallel.data.offline.dataset import GPTDataset
from hyper_parallel.data.text.build_dataset import build_indexed_text_dataset
from hyper_parallel.trainer.config.data import DatasetConfig
from hyper_parallel.trainer.config.resolver import replace_override_path, resolve_component
from hyper_parallel.trainer.config.training import TrainingConfig


def prepare_cache(config_path: Path, overrides: list[str]) -> tuple[int, ...]:
    """Build persistent GPT and blend indices and return actual split lengths."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    # Resolve only data dependencies: model and operator targets may require accelerator libraries.
    dataset = resolve_component(raw.get("dataset"), annotation=DatasetConfig, path="$.dataset")
    training = resolve_component(raw.get("training", {}), annotation=TrainingConfig, path="$.training")
    model_path = raw.get("model", {}).get("pretrained_model_name_or_path")
    for token in overrides:
        option, separator, value = token.partition("=")
        if not option.startswith("--") or not separator:
            raise ValueError(f"Expected --field=value, got {token!r}")
        section, _, field = option[2:].partition(".")
        if section == "dataset":
            dataset = replace_override_path(dataset, field.split("."), yaml.safe_load(value), path=section)
        elif section == "training":
            training = replace_override_path(training, field.split("."), yaml.safe_load(value), path=section)
        elif option == "--model.pretrained_model_name_or_path":
            model_path = yaml.safe_load(value)
        else:
            raise ValueError(f"Unsupported cache preparation override: {option}")
    if dataset is None or dataset.target.callable is not build_indexed_text_dataset:
        raise ValueError("Cache preparation requires build_indexed_text_dataset")
    options = dataset.data_config
    if (options.get("mock_data") or options.get("is_instruction_dataset")
            or resolve_dataset_type(options["low_level_dataset"]) is not GPTDataset):
        raise ValueError("Cache preparation requires an offline GPTDataset")
    if not options.get("data_cache_path"):
        raise ValueError("Set dataset.data_config.data_cache_path to the same directory used for training")
    tokenizer = dataset.model_assets.build_tokenizer(model_path)
    splits = dataset.build(tokenizer=tokenizer, training_config=training)
    # A single lazy prefix materializes its indices on first length query.
    return tuple(len(split) if split is not None else 0 for split in splits)


def main() -> None:
    """Prepare all configured splits without initializing a model or process group."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Offline GPT training YAML")
    args, overrides = parser.parse_known_args()
    lengths = prepare_cache(args.config, overrides)
    logging.getLogger(__name__).info("Cache ready (train/valid/test lengths: %s)", lengths)


if __name__ == "__main__":
    main()
