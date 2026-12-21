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
"""Verify a published Qwen4-MoE checkpoint index without allocating model weights."""

import argparse
import json
from pathlib import Path

import torch
from transformers import Qwen4MoeConfig

from hyper_parallel.models.qwen4_moe_exp.modeling_qwen4_moe import build_model
from hyper_parallel.models.registry import get_model_adapter


def main() -> None:
    """Compare every native key against the released sharded PLE layout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="HF config and shard index directory")
    directory = parser.parse_args().directory
    config = Qwen4MoeConfig.from_pretrained(directory, local_files_only=True)
    source = set(json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"])
    with torch.device("meta"):
        model = build_model(config)
    get_model_adapter(config.model_type).materialization(model)
    expected = set()
    for key in model.state_dict():
        if key.endswith(".ngram_embedding.weight"):
            prefix = key.removesuffix(".weight")
            expected.update(f"{prefix}.shard_{i}.weight" for i in range(config.text_config.split_ngram_parts))
        else:
            expected.add(key)
    mtp = {key for key in source if key.startswith("mtp.")}
    missing = expected - source
    extra = source - expected - mtp
    if missing or extra:
        raise ValueError(f"Missing keys: {sorted(missing)[:10]}, unexpected keys: {sorted(extra)[:10]}")
    print(f"Matched {len(expected)} checkpoint entries. Excluded {len(mtp)} MTP entries.")


if __name__ == "__main__":
    main()
