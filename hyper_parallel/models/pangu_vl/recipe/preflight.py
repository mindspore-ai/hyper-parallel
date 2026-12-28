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
"""Estimate the minimum storage of the full model without materializing tensors."""

import argparse

import torch

from hyper_parallel.models.pangu_vl.configuration_pangu_vl import PanguVLConfig
from hyper_parallel.models.pangu_vl.modeling_pangu_vl import PanguVLForConditionalGeneration


def main() -> None:
    """Check aggregate BF16 storage and the PanGu A5 reference degrees."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", type=int, default=8)
    parser.add_argument("--gib-per-device", type=float, default=96)
    args = parser.parse_args()
    if args.devices <= 0 or args.gib_per_device <= 0:
        parser.error("Expected positive device count and capacity")
    with torch.device("meta"):
        model = PanguVLForConditionalGeneration(PanguVLConfig())
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tables = sum(layer.memory.embed.weight.numel() for layer in model.layers if layer.memory is not None)
    print(f"trainable={params} engram={tables} remaining={params - tables}")
    print("Ideal even sharding, excluding activations, workspaces, padding and communication")
    for name, size in (("BF16 weights", 2), ("weights + BF16 gradients", 4),
                       ("weights + gradients + two BF16 AdamW moments", 8)):
        per_device = params * size / 2**30 / args.devices
        print(f"{name}: {per_device:.2f} GiB/device")
    issues = [name for name, degree in (("CP8", 8), ("EP32", 32), ("embedding TP64", 64))
              if args.devices % degree]
    if issues:
        print(f"Incompatible reference degrees: {', '.join(issues)}")
    if params * 8 > args.devices * args.gib_per_device * 2**30:
        print("Insufficient aggregate HBM for the validation recipe without offload")
        raise SystemExit(1)
    if issues:
        raise SystemExit(1)
    print("Necessary capacity and divisibility checks passed. Runtime feasibility still requires validation.")


if __name__ == "__main__":
    main()
