#!/usr/bin/env python3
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
"""Make independent diagnostic configs from complete, matching training recipes."""
import argparse
from pathlib import Path

import yaml


def prepare(reference: Path, hyper: Path, output: Path, steps: int) -> None:
    """Preserve model dimensions and optimizer recipe, aligning clocks and determinism."""
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f"{engine}.yaml").exists() for engine in ("reference", "hyper")):
        raise FileExistsError("Use a fresh output directory; existing configs are evidence")
    ref = yaml.safe_load(reference.read_text())
    ref["hyperparams"]["deterministic_algorithms"] = True
    ref["hyperparams"]["scheduler"]["num_training_steps"] = steps
    ref["distributed"]["use_amp"] = True
    ref["model"]["validation"]["val_every_n_steps"] = 100000000
    ref["model"]["save_steps"] = 100000000
    ref["logging"].update(save_interval=100000000, epoch_save_interval=100000000, gc_interval_steps=100)
    ref["checkpoint"]["save_path"] = str(output.resolve() / "reference/checkpoints")
    ref["debug"].update(show_time_details=False, enable_mfu=False, enable_gemm_mfu=False)
    hyp = yaml.safe_load(hyper.read_text())
    if (ref["hyperparams"]["scheduler"]["scheduler_type"] != "constant"
            or hyp["lr_scheduler"]["lr_decay_style"] != "constant"):
        raise ValueError("This replay records LR at different native hook boundaries and requires constant LR")
    hyp["training"].update(train_iters=steps, enable_full_determinism=True)
    hyp["checkpoint"].update(save_ckpt=False, checkpoint_dir=str(output.resolve() / "hyper/checkpoints"))
    for engine, config in (("reference", ref), ("hyper", hyp)):
        (output / f"{engine}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("hyper", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    prepare(args.reference, args.hyper, args.output, args.steps)
