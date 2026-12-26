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
from typing import Any
from scripts.moonep_a3_bf16 import bank_attention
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
hot_rows = []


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
        self.fetch_by_micro = []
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
                gather_physical_ids=opts.get("gather_physical_ids", False),
                defer_replica_gradients=opts["defer_replica_gradients"],
                costs=opts.get("replica_cost_rows"),
                gradient_overlap_rows=opts.get("gradient_overlap_rows", 0),
            )
        print("A3_CASE", case, self.rank, stats, flush=True)

    def on_micro_step_begin(self, micro_batch: dict[str, Any]) -> None:
        """Keep host input time separate from the device event interval."""
        before = self.wait_ms
        super().on_micro_step_begin(micro_batch)
        self.fetch_by_micro.append(self.wait_ms - before)

    def on_train_end(self):
        if self.measure_phases:
            phases = (mb for row in self.samples for mb in row["microbatches"])
            for mb, fetch in zip(phases, self.fetch_by_micro, strict=True):
                mb["fetch_ms"] = fetch
        if case == "moon" and self.rank == 0 and placement_stats:
            tables = [{"guests": guests, "counts": counts.tolist()} for guests, counts in placement_stats]
            (self.output / "placement.json").write_text(json.dumps(tables))
        if case == "hot":
            if hot_rows:
                (self.output / "hot_admission.json").write_text(json.dumps(hot_rows))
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
        if os.getenv("A3_HOME_COPY") == "1" and not stats.get("early_home_copies", 0):
            raise RuntimeError("No BF16 home copy was staged before routing")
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
    if os.getenv("A3_CSA") == "bank":
        bank_attention.install()
    if os.getenv("A3_HOME_COPY") == "1":
        from hyper_parallel.distributed.expert_parallel.moonep.expert_parameters import CollectiveExpertParameterResources

        stage = CollectiveExpertParameterResources.stage_home_for_routing
        stats.update(early_home_copies=0)

        def observe_home(self, executor, key):
            """Count successful early preparations without device synchronization."""
            stage(self, executor, key)
            stats["early_home_copies"] += int(self._routing_home is not None)

        CollectiveExpertParameterResources.stage_home_for_routing = observe_home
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
            if executor.rank == 0 and os.getenv("A3_TABLES") == "1":
                placement_stats.append((result[0], result[2]))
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
        if os.getenv("A3_TABLES") == "1" and os.environ["RANK"] == "0":
            from hyper_multicore.experimental import HotReplicaPlanner

            policy = HotReplicaPlanner._policy
            bind = PlacementResources.bind

            def admission(hidden_size, intermediate_size, cube_cores, training, transport_engine, peak, total, ranks, percent):
                """Record host decisions without reading any device tensor."""
                result = policy(hidden_size, intermediate_size, cube_cores, training, transport_engine, peak, total, ranks, percent)
                hot_rows.append(dict(peak=int(peak), total=int(total), keep=bool(result[2]),
                                     limit=None if result[1] is None else int(result[1])))
                return result

            def observe_binding(self, hidden, placement, **kwargs):
                """Count the experts assigned to guest slots in each admitted policy."""
                result = bind(self, hidden, placement, **kwargs)
                if result is not None and hot_rows and placement.copies_by_rank is not None:
                    hot_rows[-1]["guests"] = sum(int(e >= 0) for row in placement.copies_by_rank for e in row)
                return result

            HotReplicaPlanner._policy = staticmethod(admission)
            PlacementResources.bind = observe_binding
    A3Trainer(parse_training_args()).train()
