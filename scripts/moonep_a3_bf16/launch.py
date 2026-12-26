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
"""A3 experiment only. Keep framework sources unmodified."""
import os
import json
from scripts.benchmark_moonep_vlm import (
    BenchmarkTrainer,
    parse_training_args,
    EPMegaGroupedExperts,
    MoonEPGroupedExperts,
)
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_mega_grouped_experts import _MegaExpertsRuntime

case = os.environ["A3_CASE"]
stats = dict(configured=0)
placement_stats = []


def configure(self, group):
    from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, SwiGLUParameters
    from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeTuningOptions

    if self.executor is not None:
        return
    c = self.config
    if self.hot_options or c.routing_weight_mode != "output" or self.tuning["dispatch_mode"] != "push":
        raise ValueError("Expected unquantized output-weighted BF16 Push")
    planner = HotReplicaPlanner(replica_slots_per_rank=2) if case == "hot" else None
    self.executor = MegaMoeExperts(
        hidden_size=c.hidden_size,
        intermediate_size=c.intermediate_size,
        num_experts=c.num_experts,
        top_k=c.top_k,
        ep_group=group,
        precision="bf16",
        activation=SwiGLUParameters(clamp_limit=c.swiglu_limit or None),
        numerics_options=MegaMoeNumericsOptions(partial_weight_grad_dtype="float32", apply_probs_before_fc2=False),
        tuning_options=MegaMoeTuningOptions(**self.tuning, expert_placement=planner),
    )
    stats["configured"] += 1


class A3Trainer(BenchmarkTrainer):
    def on_train_begin(self):
        super().on_train_begin()
        if len(self.experts) != 8 or self.base.num_micro_batches != 2:
            raise RuntimeError("Expected eight MoE layers and two microbatches")
        for m in self.experts:
            c = m.config
            if (c.hidden_size, c.intermediate_size, c.num_experts, c.top_k) != (5120, 2304, 16, 6):
                raise RuntimeError(str(c))
            if case in ("moon", "nf"):
                expected = "megamoe_managed" if case == "moon" else "collective_managed"
                if not isinstance(m, MoonEPGroupedExperts) or m.precision != "bf16" or m.execution_backend != expected:
                    raise RuntimeError("Wrong MoonEP backend")
            elif not isinstance(m, EPMegaGroupedExperts):
                raise RuntimeError("Expected EPMegaGroupedExperts")
        if case == "moon":
            for m in self.experts:
                opts = m.execution_options
                if (opts.get("replica_planner"), opts.get("weight_transport"), opts.get("placement_policy")) != (
                    "moonep",
                    "hccl",
                    "bounded",
                ):
                    raise RuntimeError("Unexpected A3 planner or weight transport")
            stats.update(
                weight_transport="hccl",
                variant=os.getenv("A3_PLAN", "device"),
                receive_factor=opts["device_route_receive_factor"],
                defer_replica_gradients=opts["defer_replica_gradients"],
                costs=opts.get("replica_cost_rows"),
                gradient_overlap_rows=opts.get("gradient_overlap_rows", 0),
            )
        print("A3_CASE", case, self.rank, stats, flush=True)

    def on_train_end(self):
        if case == "hot":
            for key in (
                "invocations",
                "placement_candidates",
                "placements",
                "heap_rejections",
                "protocol_rejections",
                "route_replays",
                "route_replay_misses",
            ):
                stats[key] = sum(record.get(key, 0) for record in placement_stats)
        (self.output / f"policy{self.rank}.json").write_text(json.dumps(stats))
        super().on_train_end()
        if case == "moon" and stats.get("device_plan_calls", 0) != self.current * 2 * len(self.experts):
            raise RuntimeError(f"Expected one planner call per original forward, got {stats}")
        if case == "moon":
            expected = "MoonEPReadinessPlanner" if stats["variant"] == "ready" else "MoonEPDevicePlanner"
            if stats.get("planner") != expected or stats["observed_plans"] != stats["device_plan_calls"]:
                raise RuntimeError(f"Planner dispatch mismatch: {stats}")
        if case in ("mega", "hot") and not stats["configured"]:
            raise RuntimeError("A3 experiment adapter not invoked")


if __name__ == "__main__":
    if case in ("mega", "hot"):
        _MegaExpertsRuntime.configure = configure
    if case == "moon":
        from hyper_multicore.torch import ops
        from hyper_parallel.distributed.expert_parallel.moonep import megamoe_execution as adapter
        from hyper_parallel.distributed.expert_parallel.moonep import runtime
        from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import ExternalMoonPlanner
        from hyper_multicore.modules.mega_moe.hot_replica.planner.readiness import ReadinessSchedule

        stats.update(observed_plans=0, plans_with_guests=0, guest_rows=0, deferred_returns=0, no_incoming=0)
        original_plan = runtime.current_k64
        original_return = MoonEPGroupedExperts._defer_return

        def observe_placement(executor, ids, planner, home, priority):
            """Count actual bound schedules and existing host results without extra D2H."""
            if isinstance(planner, ReadinessSchedule):
                name = "MoonEPReadinessPlanner"
            elif isinstance(planner, ExternalMoonPlanner):
                name = "MoonEPDevicePlanner"
            else:
                raise RuntimeError(f"Unexpected bound planner {type(planner)}")
            if stats.setdefault("planner", name) != name:
                raise RuntimeError("Mixed planners in A3 run")
            result = original_plan(executor, ids, planner, home, priority)
            stats["observed_plans"] += 1
            stats["plans_with_guests"] += int(bool(result[0]))
            stats["guest_rows"] += len(result[0])
            return result

        def observe_return(self, state, params, delivery):
            """Count actual deferred exchanges and sender-only or empty participants."""
            stats["deferred_returns"] += 1
            stats["no_incoming"] += int(not delivery.plan.send_slots)
            return original_return(self, state, params, delivery)

        runtime.current_k64 = observe_placement
        MoonEPGroupedExperts._defer_return = observe_return
        submit = ops.moonep_device_plan

        def observe_device_plan(*args, **kwargs):
            result = submit(*args, **kwargs)
            stats["device_plan_calls"] = stats.get("device_plan_calls", 0) + 1
            return result

        def reject_legacy(*args, **kwargs):
            raise RuntimeError("Unexpected balanced planning in the MoonEPDevicePlanner experiment")

        ops.moonep_device_plan = observe_device_plan
        adapter.MegaMoeExecution.build_token_plan = reject_legacy
    if case == "hot":
        from hyper_multicore.modules.mega_moe.hot_replica.bf16.resources import PlacementResources

        initialize = PlacementResources.__init__

        def observe(self, *args, **kwargs):
            initialize(self, *args, **kwargs)
            placement_stats.append(self.statistics)

        PlacementResources.__init__ = observe
    A3Trainer(parse_training_args()).train()
