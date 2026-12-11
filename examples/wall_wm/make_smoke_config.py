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
"""Generate a reproducible four-rank recipe with all 30 video/action layers."""

import argparse
from pathlib import Path

import yaml


def main() -> None:
    """Write an asset-local recipe for short training and checkpoint resume checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--dataset-config", type=Path, default=Path(__file__).with_name("data.yaml"))
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--full-size", action="store_true")
    args = parser.parse_args()
    example = Path(__file__).parent
    settings = yaml.safe_load((example / "train.yaml").read_text(encoding="utf-8"))
    native = settings["model"]["config"]
    native["train_config_path"] = str((example / "native_model.yaml").resolve())
    native["model_kwargs"] = {"tokenizer_path": str(args.tokenizer.resolve())}
    if not args.full_size:
        native["model_kwargs"].update(action_transformer_dim=64, random_init_config={
            "dit": {"dim": 96, "num_heads": 3, "ffn_dim": 256, "freq_dim": 32, "text_dim": 128},
            "text_encoder": {"dim": 128, "dim_attn": 128, "dim_ffn": 256, "num_heads": 4},
            "vae": {"dim": 8, "dec_dim": 8},
        })
    settings["training"]["train_iters"] = args.steps
    settings["dataset"].update(config_path=str(args.dataset_config.resolve()), data_root=str(args.data_root.resolve()))
    settings["checkpoint"].update(checkpoint_dir=str((args.output / "checkpoints").resolve()), save_steps=1,
                                  restore_from=str(args.resume.resolve()) if args.resume else None)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "train.yaml"
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    print(path.resolve())


if __name__ == "__main__":
    main()
