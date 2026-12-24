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
"""Static capture and runtime capture use the same residency planning pipeline."""

import copy
import unittest
from unittest.mock import patch

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyper_parallel.auto_parallel.hyper_offload import OffloadBackend, OffloadConfig
from hyper_parallel.auto_parallel.hyper_offload.compilation.graph_adapter import GraphPlanningInput
from hyper_parallel.auto_parallel.hyper_offload.ir.schedule import ResidencyActionType
from hyper_parallel.auto_parallel.hyper_offload.planning.peak import PeakResidencyPlanner
from hyper_parallel.auto_parallel.hyper_offload.planning import peak as peak_module


def make_graphs(device="cpu"):
    """Create a forward peak and backward headroom using only tensor metadata."""
    with FakeTensorMode():
        source_value = torch.empty(262144, device=device)
        activation = torch.empty_like(source_value)
        scratch_value = torch.empty(4 * 262144, device=device)
        scalar = torch.empty((), device=device)
        gradient = torch.empty_like(source_value)
        # Deliberately distinct placeholder storage tests canonicalization.
        backward_value = torch.empty_like(source_value)
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    source.meta["val"] = source_value
    saved = graph.call_function(torch.ops.aten.sin.default, (source,))
    saved.meta["val"] = activation
    used = graph.call_function(torch.ops.aten.sum.default, (saved,))
    used.meta["val"] = scalar
    gap = graph.call_function(torch.ops.aten.neg.default, (used,))
    gap.meta["val"] = scalar
    scratch = graph.call_function(torch.ops.aten.zeros.default, ([4 * 262144],))
    scratch.meta["val"] = scratch_value
    reduced = graph.call_function(torch.ops.aten.sum.default, (scratch,))
    reduced.meta["val"] = scalar
    graph.output((reduced, saved))
    forward = torch.fx.GraphModule({}, graph)
    graph = torch.fx.Graph()
    placeholder = graph.placeholder(saved.name)
    placeholder.meta["val"] = backward_value
    independent = graph.call_function(torch.ops.aten.zeros.default, ([262144],))
    independent.meta["val"] = gradient
    reduced = graph.call_function(torch.ops.aten.sum.default, (independent,))
    reduced.meta["val"] = scalar
    result = graph.call_function(torch.ops.aten.cos.default, (placeholder,))
    result.meta["val"] = gradient
    graph.output((result,))
    return forward, torch.fx.GraphModule({}, graph)


def transfers(schedule, kind, pre=False):
    """Read action positions by storage id from the shared schedule IR."""
    table = schedule.pre if pre else schedule.post
    return {action.storage_id: index for index, actions in table.items()
            for action in actions if action.kind == kind}


class TestGraphPlanningInput(unittest.TestCase):
    """No graph execution is needed for capture, planning or mask decisions."""

    def test_canonical_saved_storage_and_shared_mask(self):
        """Canonicalize saved storage and reuse the shared planner without mutating its trace."""
        forward, backward = make_graphs()
        captured = GraphPlanningInput.build(forward, backward, 1, 4 * 1024**2, 8 * 1024**2)
        self.assertEqual(len(captured.saved), 1)
        self.assertEqual(captured.trace.ops[1].name, "sin.default")
        sid, binding = next(iter(captured.saved.items()))
        original = copy.deepcopy(captured.trace)
        masked = PeakResidencyPlanner().build(captured.trace)
        ordinary = PeakResidencyPlanner(enable_communication_masking=False).build(captured.trace)
        self.assertEqual(captured.trace, original)
        kind = ResidencyActionType
        # The current shared planner keeps saved-tensor restores at the
        # backward boundary so FX never restores before backward inputs exist.
        self.assertEqual(transfers(masked, kind.COPY_H2D, pre=True)[sid], binding.first_backward)
        self.assertEqual(transfers(ordinary, kind.COPY_H2D, pre=True)[sid], binding.first_backward)
        self.assertEqual(transfers(masked, kind.COPY_D2H)[sid], binding.last_forward)
        self.assertEqual(transfers(ordinary, kind.COPY_D2H)[sid], binding.last_forward)
        # Cloning the same IR to model the runtime-capture frontend must produce
        # exactly the same schedule, not a separately implemented mask policy.
        self.assertEqual(masked, PeakResidencyPlanner().build(original))
        accesses = [access for op in captured.trace.ops for access in op.accesses
                    if access.storage_id == sid and access.op_id >= captured.backward_start]
        self.assertTrue(accesses)

    def test_lowering_obeys_shared_schedule_positions(self):
        """Place transfers and mandatory releases at the shared schedule boundaries."""
        for masking in (False, True):
            with self.subTest(masking=masking):
                forward, backward = make_graphs("cuda:0")
                original_forward = list(forward.graph.nodes)
                original_backward = list(backward.graph.nodes)
                backend = OffloadBackend(OffloadConfig(
                    max_resident_activation_mb=4,
                    planner=PeakResidencyPlanner(enable_communication_masking=masking),
                ))
                plan = backend.offload_pass.run(forward, backward, 1)
                kind = ResidencyActionType
                copy_index = next(iter(transfers(plan.schedule, kind.COPY_D2H).values()))
                reload = next(iter(transfers(plan.schedule, kind.COPY_H2D, pre=True).values()))
                fw_nodes = list(forward.graph.nodes)
                bw_nodes = list(backward.graph.nodes)
                offload = next(node for node in fw_nodes if "graph_offload" in str(node.target))
                prefetch = next(node for node in bw_nodes
                                if str(node.target) == "hyper_offload.graph_prefetch.default")
                self.assertEqual(fw_nodes[fw_nodes.index(offload) - 1], original_forward[copy_index])
                next_real = next(node for node in bw_nodes[bw_nodes.index(prefetch) + 1:]
                                 if node in original_backward)
                self.assertEqual(next_real, original_backward[reload - len(original_forward)])
                retires = [node for node in fw_nodes if "graph_retire" in str(node.target)]
                self.assertTrue(any(node.kwargs["blocking"] for node in retires))
                self.assertTrue(all(node.kwargs["blocking"] for node in retires))
                forward.graph.eliminate_dead_code()
                self.assertTrue(all(node in forward.graph.nodes for node in retires))

    def test_pressure_guards_mutate_only_fresh_zero_sized_control_tokens(self):
        """Do not invalidate views returned by custom autograd functions."""
        forward, backward = make_graphs("cuda:0")
        inputs = {node for module in (forward, backward) for node in module.graph.nodes
                  if node.op == "placeholder"}
        backend = OffloadBackend(OffloadConfig(max_resident_activation_mb=4), compiler="aot_eager")

        plan = backend.offload_pass.run(forward, backward, 1)

        for module in (forward, backward):
            guards = [node for node in module.graph.nodes if "graph_memory_guard" in str(node.target)]
            self.assertTrue(guards)
            tokens = {node.args[0] for node in guards}
            self.assertEqual(len(tokens), 1)
            token = next(iter(tokens))
            self.assertNotIn(token, inputs)
            self.assertEqual(token.target, torch.ops.aten.empty.memory_format)
            self.assertEqual(token.meta["val"].numel(), 0)
            for guard in guards:
                self.assertLessEqual(guard.args[1], guard.args[2])
            module.graph.eliminate_dead_code()
            self.assertTrue(all(node in module.graph.nodes for node in guards))
        retires = [node for node in forward.graph.nodes if "graph_retire" in str(node.target)]
        self.assertTrue(retires)
        self.assertTrue(all(node.kwargs["resident_bytes"] >= 0 for node in retires))
        self.assertTrue(all(node.kwargs["resident_bytes"] <= node.kwargs["budget_bytes"] for node in retires))
        self.assertGreaterEqual(plan.resident_peak_bytes, 4 * 1024**2)

    def test_common_host_limit_and_capability_restrictions(self):
        forward, backward = make_graphs()
        backend = OffloadBackend(OffloadConfig(max_resident_activation_mb=0,
                                               max_offload_activation_mb=0))
        captured, schedule, _ = backend.offload_pass._plan(forward, backward, 1)
        self.assertEqual(transfers(schedule, ResidencyActionType.COPY_D2H), {})
        self.assertEqual(captured.host_limit_bytes, 0)

    def test_static_missing_timing_preserves_memory_mask(self):
        forward, backward = make_graphs()
        captured = GraphPlanningInput.build(forward, backward, 1, 4 * 1024**2, 8 * 1024**2)
        self.assertTrue(all(op.duration_ms == 0 for op in captured.trace.ops))
        baseline = PeakResidencyPlanner().build(captured.trace)
        captured.trace.h2d_bandwidth_gbps = 1
        captured.trace.d2h_bandwidth_gbps = 1
        self.assertEqual(baseline, PeakResidencyPlanner().build(captured.trace))

    def test_timing_refinement_uses_shared_functions(self):
        """Use shared communication masking and lifetime limits when timing data is available."""
        forward, backward = make_graphs()
        captured = GraphPlanningInput.build(forward, backward, 1, 4 * 1024**2, 8 * 1024**2)
        for op in captured.trace.ops:
            op.duration_ms = 1.0
        captured.trace.d2h_bandwidth_gbps = 1024
        captured.trace.h2d_bandwidth_gbps = 1024
        with patch.object(peak_module, "mask_communications", wraps=peak_module.mask_communications) as mask, \
                patch.object(peak_module, "limit_prefetch_advance",
                             wraps=peak_module.limit_prefetch_advance) as prefetch, \
                patch.object(peak_module, "limit_release_delay", wraps=peak_module.limit_release_delay) as release:
            schedule = PeakResidencyPlanner().build(captured.trace)
        mask.assert_called_once()
        prefetch.assert_called_once()
        release.assert_called_once()
        self.assertTrue(transfers(schedule, ResidencyActionType.COPY_D2H))

    def test_shared_host_budget_can_select_a_smaller_affordable_gap(self):
        forward, backward = make_graphs()
        backend = OffloadBackend(OffloadConfig(max_resident_activation_mb=0,
                                               max_offload_activation_mb=1))
        captured, schedule, _ = backend.offload_pass._plan(forward, backward, 1)
        selected = transfers(schedule, ResidencyActionType.COPY_D2H)
        self.assertLessEqual(sum(captured.trace.storage_sizes[sid] for sid in selected),
                             captured.host_limit_bytes)

    def test_custom_planner_cannot_exceed_graph_capabilities(self):
        """Reject a custom planner that selects storage outside supported FX lifetimes."""
        class InvalidPlanner:
            def build(self, trace):
                schedule = PeakResidencyPlanner().build(trace)
                copies = transfers(schedule, ResidencyActionType.COPY_D2H)
                sid = next(iter(copies))
                for op_id, actions in list(schedule.pre.items()):
                    schedule.pre[op_id] = [action for action in actions
                                           if action.kind != ResidencyActionType.COPY_H2D]
                schedule.add_pre(0, ResidencyActionType.COPY_H2D, sid)
                return schedule

        forward, backward = make_graphs()
        backend = OffloadBackend(OffloadConfig(max_resident_activation_mb=4, planner=InvalidPlanner()))
        plan = backend.offload_pass.run(forward, backward, 1)
        self.assertTrue(plan.selected)
