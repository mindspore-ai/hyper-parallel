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
"""Launch native WALL-WM LoRA through the HyperParallel DiTTrainer."""

import argparse
import os
from pathlib import Path

import yaml

from hyper_parallel.trainer.config.resolver import resolve_config
from hyper_parallel.trainer.dit_trainer import DiTTrainer
from hyper_parallel.models.wall_wm.configuration_wall_wm import WallWMConfig


def main() -> None:
    """Resolve local assets before constructing the common Trainer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("train.yaml"))
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--dataset-config", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/wall_wm/checkpoints"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--dp-shard-size", type=int, default=4)
    parser.add_argument("--global-batch-size", type=int)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.dp_shard_size < 1:
        parser.error("steps and dp-shard-size must be positive")
    if not args.tokenizer.is_dir() or not args.dataset_config.is_file() or not args.data_root.is_dir():
        parser.error("tokenizer, dataset-config and data-root must exist locally; no assets are downloaded")
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_config = settings["model"]["config"]
    native_path = Path(model_config["train_config_path"])
    model_config["train_config_path"] = str((args.config.parent / native_path).resolve())
    model_config.setdefault("model_kwargs", {})["tokenizer_path"] = str(args.tokenizer.resolve())
    settings["dataset"].update(config_path=str(args.dataset_config.resolve()), data_root=str(args.data_root.resolve()))
    settings["checkpoint"].update(checkpoint_dir=str(args.output.resolve()),
                                  restore_from=str(args.resume.resolve()) if args.resume else None)
    settings["training"]["train_iters"] = args.steps
    if args.global_batch_size is not None:
        settings["training"]["global_batch_size"] = args.global_batch_size
    settings["fsdp_config"]["dp_shard_size"] = args.dp_shard_size
    config = resolve_config(settings)
    if int(os.environ.get("RANK", "0")) == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        snapshot = args.output / "run_config.yaml"
        if not snapshot.exists():
            snapshot.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        native_snapshot = args.output / "model_config.json"
        if not native_snapshot.exists():
            native = WallWMConfig.from_training_config(
                model_config["train_config_path"], model_kwargs=model_config.get("model_kwargs", {}),
            )
            native.to_json_file(native_snapshot, use_diff=False)
    DiTTrainer(config).train()


if __name__ == "__main__":
    main()
