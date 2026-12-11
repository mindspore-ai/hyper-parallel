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
"""Render standalone scientific plots from the paired diagnostic CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root: Path) -> None:
    """Show each trajectory beside its absolute difference without smoothing."""
    with (root / "comparison.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    steps = [int(row["step"]) for row in rows]
    figure, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for index, (label, field, error) in enumerate((("Mean loss", "loss", "loss_abs_diff"),
                                                ("Pre-clip gradient norm", "grad_norm", "grad_norm_abs_diff"))):
        axes[index, 0].plot(steps, [float(row[f"reference_{field}"]) for row in rows], label="Original DDP", linewidth=1.2)
        axes[index, 0].plot(steps, [float(row[f"hyper_{field}"]) for row in rows], label="HyperParallel FSDP", linewidth=1.2, linestyle="--")
        axes[index, 0].set_ylabel(label)
        axes[index, 0].legend()
        axes[index, 1].plot(steps, [float(row[error]) for row in rows], linewidth=1.0, color="tab:red")
        axes[index, 1].set_ylabel(f"Absolute difference ({field})")
    for axis in axes.flat:
        axis.set_xlabel("Optimizer step")
        axis.grid(alpha=0.25)
    figure.suptitle(f"WALL-WM: 4 NPUs, {len(rows)} paired steps, strict determinism enabled")
    figure.savefig(root / "comparison.png", dpi=180)
    figure.savefig(root / "comparison.svg")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    plot(parser.parse_args().root)
