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
"""Export a trusted local DCP model to one common CPU safetensors checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

from safetensors.torch import save_file
import torch

from hyper_parallel.core.distributed_checkpoint.api import load


def export(source: Path, output: Path) -> None:
    """Merge global model tensors only, leaving optimizer and step counters fresh."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / "common.safetensors"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    # DCP metadata is pickle: this command is only for an existing trusted local checkpoint.
    with (source / ".metadata").open("rb") as handle:
        metadata = pickle.load(handle)
    state = {key.removeprefix("model."): torch.empty(tuple(value.size),
             dtype=getattr(torch, str(value.properties.dtype).split(".")[-1]))
             for key, value in metadata.state_dict_metadata.items() if key.startswith("model.")}
    if not state:
        raise ValueError("DCP contains no model tensors")
    load({"model": state}, checkpoint_id=source, no_dist=True)
    save_file(state, str(path))
    with path.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    record = {"checkpoint": str(source.resolve()), "restore": "model_only_optimizer_reset",
              "sha256": sha, "num_tensors": len(state), "numel": sum(t.numel() for t in state.values()),
              "dtype": sorted({str(t.dtype) for t in state.values()})}
    (output / "common.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
