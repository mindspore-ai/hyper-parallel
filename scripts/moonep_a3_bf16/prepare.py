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
"""Resolve paths, check local assets and parse the actual run configuration."""
import json
import os
import sys
from inspect import signature

from pathlib import Path
from types import SimpleNamespace

import yaml

from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.config.parallelism import normalize_distributed_setup_overrides

src, dst = map(Path, sys.argv[1:])
d = yaml.safe_load(src.read_text())
if os.getenv("A3_CSA") == "bank":
    for rule in d["plan_overrides"]:
        if rule["match"] == "model.layers.*.self_attn":
            rule["replace"]["implementation"]["use_fused_ops"] = False
            print("A3_CSA=bank, explicit BF16 sparse attention with FP32 softmax")
cfg = d["model"]["config"]
assets = Path(os.getenv("ASSETS", cfg["config_path"])).resolve()
engram = Path(os.getenv("ENGRAM", cfg["engram_assets_path"])).resolve()
data = Path(os.getenv("DATA_ROOT", d["dataset"]["data_path"])).resolve()
for f in [assets / "config.json", assets / "tokenizer.json", assets / "tokenizer_config.json", engram]:
    if not f.is_file():
        raise FileNotFoundError(f)
if not next((data / "data").glob("train-*.parquet"), None):
    raise FileNotFoundError(data / "data/train-*.parquet")
a = json.loads((assets / "config.json").read_text())
t = a["text_config"]
if [t[k] for k in ("hidden_size", "moe_intermediate_size", "num_experts_per_tok", "num_attention_heads")] != [
    5120,
    2304,
    6,
    64,
]:
    raise ValueError("Wrong model assets")
cfg.update(config_path=str(assets), engram_assets_path=str(engram))
d["dataset"]["model_assets"]["config_path"] = str(assets)
d["dataset"]["data_path"] = str(data)
steps = int(os.getenv("STEPS", 20))
seq = int(os.getenv("SEQ", 32768))
profile = int(os.getenv("MOONEP_PROFILE_STEP", -1))
if steps < 1 or seq not in (8192, 16384, 32768) or not (profile == -1 or 1 <= profile <= steps):
    raise ValueError("Invalid steps, sequence length or profiler window")
isolated = os.getenv("A3_ISOLATED", "0")
if isolated not in ("0", "1"):
    raise ValueError("A3_ISOLATED must be 0 or 1")
if isolated == "1":
    d["dataloader"]["_target_"] = "scripts.moonep_superflickr.IsolatedSuperFlickrLoader"
overlap_home = os.getenv("A3_HOME_COPY", "0")
if overlap_home not in ("0", "1"):
    raise ValueError("A3_HOME_COPY must be 0 or 1")
if overlap_home == "1":
    if os.environ["A3_CASE"] not in ("nf", "moon"):
        raise ValueError("A3_HOME_COPY is an option for managed MoonEP")
    d["plan_overrides"][0]["replace"]["implementation"]["execution_options"]["overlap_home_copy"] = True
if os.environ["A3_CASE"] == "moon":
    from hyper_parallel.distributed.expert_parallel.moonep.runtime import CollectiveExpertBinding

    if "weight_transport" not in signature(CollectiveExpertBinding).parameters:
        raise RuntimeError("Check that HyperParallel is loaded from the current moonep-hp-plan checkout")
    opts = d["plan_overrides"][0]["replace"]["implementation"]["execution_options"]
    if (
        opts.get("replica_planner"),
        opts.get("weight_transport"),
        opts.get("placement_policy"),
        opts.get("precision"),
    ) != ("moonep", "hccl", "bounded", "bf16"):
        raise ValueError("moon requires BF16 MoonEPDevicePlanner with HCCL")
    opts["device_route_token_bound"] = seq // d["accelerator"]["cp_size"]
    gather_ids = os.getenv("A3_GATHER_IDS", "0")
    if gather_ids not in ("0", "1"):
        raise ValueError("A3_GATHER_IDS must be 0 or 1")
    if gather_ids == "1":
        opts["gather_physical_ids"] = True
    # Keep NF independent of the optional MegaMoE package.
    from hyper_multicore.experimental import MoonEPDevicePlanner, MoonEPReadinessPlanner

    variant = os.getenv("A3_PLAN", "device")
    defer = os.getenv("A3_DEFER", "1")
    factor = float(os.getenv("A3_FACTOR", opts["device_route_receive_factor"]))
    if not 1 <= factor <= 4 or abs(round(factor * 100) - factor * 100) > 1e-6:
        raise ValueError("A3_FACTOR must be in [1,4] and representable as an integer percentage")
    if variant not in ("device", "priced", "ready") or defer not in ("0", "1"):
        raise ValueError("Expected A3_PLAN=device|priced|ready, A3_DEFER=0|1, A3_FACTOR in [1,4]")
    opts.update(defer_replica_gradients=defer == "1", device_route_receive_factor=factor)
    if variant != "device":
        costs = [int(v) for v in os.getenv("A3_COST_ROWS", "1024,256,768").split(",")]
        if len(costs) != 3 or not all(0 <= v <= 2**30 for v in costs) or not any(costs):
            raise ValueError("Supply three nonnegative A3_COST_ROWS with at least one positive cost")
        opts["replica_cost_rows"] = costs
    if variant == "ready":
        overlap = int(os.getenv("A3_GRADIENT_OVERLAP_ROWS", "0"))
        if not 0 <= overlap <= 2**30:
            raise ValueError("Invalid A3_GRADIENT_OVERLAP_ROWS")
        opts.update(readiness_planner=True, gradient_overlap_rows=overlap)
    planner = MoonEPReadinessPlanner if variant == "ready" else MoonEPDevicePlanner
    print("A3 planner", planner.__name__, opts)
d["training"]["max_steps"] = steps
d["dataset"]["data_config"]["max_seq_len"] = seq
dst.write_text(yaml.safe_dump(d, sort_keys=False))
c = load_training_config(str(dst))
s = SimpleNamespace(mesh_context=c.accelerator, low_precision_config=c.training.low_precision)
normalize_distributed_setup_overrides(s, c)
for r in s.module_replacement_requests:
    print(r.match, r.target.__name__, r.kwargs)
    if any(r.kwargs.get(k) for k in ["linear_format", "weight_format", "act_format", "use_mxfp8", "quantized_linears"]):
        raise ValueError("Unexpected quantization")
