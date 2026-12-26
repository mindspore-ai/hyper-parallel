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
"""Summarize complete non-profiled 8-rank runs only."""
from pathlib import Path
from statistics import median
import json
import math
import sys

import yaml

for arg in sys.argv[1:]:
    d = Path(arg)
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    steps = cfg["training"]["max_steps"]
    seq = cfg["dataset"]["data_config"]["max_seq_len"]

    def read(name):
        return json.loads((d / name).read_text())

    ranks = [read(f"rank{i}.json") for i in range(8)]
    policies = [read(f"policy{i}.json") for i in range(8)]
    for rank in ranks:
        if [r["step"] for r in rank] != list(range(1, steps + 1)):
            raise ValueError(f"Incomplete steps {d}")
        for r in rank:
            if r["profiled"] or not all(math.isfinite(r[k]) for k in ("ms", "loss", "grad_norm")) or r["ms"] <= 0:
                raise ValueError(f"Profiled or invalid step {d} {r}")
    out = dict(
        run=d.name,
        steps=steps,
        seq=seq,
        policy0=policies[0],
        peak_GiB=round(max(r["peak_bytes"] for rank in ranks for r in rank) / 2**30, 3),
        loss_first_last=[ranks[0][i]["loss"] for i in (0, -1)],
        grad_norm_first_last=[ranks[0][i]["grad_norm"] for i in (0, -1)],
    )
    if d.name.startswith("hot.") and not all(x["placements"] for x in policies):
        out["warning"] = "HotReplica submissions not confirmed on every rank"
    if d.name.startswith("moon."):
        opts = cfg["plan_overrides"][0]["replace"]["implementation"]["execution_options"]
        planner = "MoonEPReadinessPlanner" if opts.get("readiness_planner") else "MoonEPDevicePlanner"
        variant = "ready" if opts.get("readiness_planner") else "priced" if opts.get("replica_cost_rows") else "device"
        for policy in policies:
            if (
                policy.get("variant") != variant
                or policy.get("weight_transport") != opts["weight_transport"]
                or policy.get("receive_factor") != opts["device_route_receive_factor"]
                or policy.get("defer_replica_gradients") != opts["defer_replica_gradients"]
                or policy.get("costs") != opts.get("replica_cost_rows")
                or policy.get("gradient_overlap_rows") != opts.get("gradient_overlap_rows", 0)
            ):
                raise ValueError(f"MoonEP runtime options differ from config in {d}")
            if (
                policy.get("planner") != planner
                or policy.get("device_plan_calls") != steps * 16
                or policy.get("observed_plans") != steps * 16
            ):
                raise ValueError(f"Planner dispatch or call count mismatch in {d}")
            if policy["deferred_returns"] and not opts["defer_replica_gradients"]:
                raise ValueError(f"Unexpected deferred gradient return in {d}")
        if not all(policy["plans_with_guests"] for policy in policies):
            out["warning"] = "No replica placement confirmed on every rank"
        elif opts["defer_replica_gradients"] and not all(policy["deferred_returns"] for policy in policies):
            out["warning"] = "Deferred gradient return not observed on every rank"
    if steps >= 20:
        slow = [max(row, key=lambda r: r["ms"]) for row in list(zip(*ranks))[5:]]
        times = [r["ms"] for r in slow]
        for phase in ("forward_ms", "backward_ms"):
            out["median_" + phase] = round(median(sum(m[phase] for m in r["microbatches"]) for r in slow), 3)
        out.update(
            median_ms=round(median(times), 3),
            p95_ms=round(sorted(times)[math.ceil(0.95 * len(times)) - 1], 3),
            packed_slots_s=round(2 * seq * 1000 / median(times), 1),
        )
    print(json.dumps(out, ensure_ascii=False))
