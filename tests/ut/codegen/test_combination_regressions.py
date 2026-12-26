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
"""Regression tests for codegen parallel-strategy combination boundaries."""

import unittest
from types import SimpleNamespace
from unittest import mock

from torch import nn

from hyper_parallel.codegen.planner_overlay import (
    CodegenShardingPlanner,
    use_codegen_planner_overlay,
)
from hyper_parallel.components.modules import AttentionResidual
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.planner import _LEAF_SEGMENT_GUARD, ShardingPlanner
from hyper_parallel.distributed.mesh import LogicalDeviceMesh
from hyper_parallel.distributed.tensor_parallel.param_role import ParamRole
from hyper_parallel.models._transformers import auto_model, model_builder


class TestPlannerCombinationBoundaries(unittest.TestCase):
    """Codegen additions remain outside the native planner."""

    def test_fsdp_execution_is_disabled_and_restored_on_failure(self):
        """Logical setup retains policy without creating a runtime manager."""
        original = model_builder._instantiate_fsdp2
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with use_codegen_planner_overlay():
                self.assertIsNone(model_builder._instantiate_fsdp2(config=object()))
                raise RuntimeError("stop")
        self.assertIs(model_builder._instantiate_fsdp2, original)

    def test_root_backtrack_scatters_to_each_parameter_owner(self):
        """Keep unknown owners explicit in the codegen overlay.

        Feature: codegen planner isolation
        Description: Group replicated parameters owned by two unknown visual modules.
        Expectation: Codegen preserves both owners without patching the native class.
        """
        roles = {
            "visual.stem.weight": ParamRole.REPLICATED,
            "visual.neck.weight": ParamRole.REPLICATED,
        }
        groups = CodegenShardingPlanner()._group_by_boundary(roles)
        self.assertEqual(groups["visual.stem"], [("visual.stem.weight", ParamRole.REPLICATED)])
        self.assertEqual(groups["visual.neck"], [("visual.neck.weight", ParamRole.REPLICATED)])

    def test_replicated_fallback_uses_relative_paths_and_yields_to_override(self):
        """Keep replicated fallback codegen-only and respect overrides.

        Feature: codegen replicated metadata
        Description: Build fallback metadata for a replicated weight and overridden bias.
        Expectation: Only the relative weight path appears in the generated specification.
        """
        model = nn.Module()
        model.visual = nn.Linear(4, 4)
        parameters = dict(model.named_parameters())
        group = [
            ("visual.weight", ParamRole.REPLICATED),
            ("visual.bias", ParamRole.BIAS),
        ]
        self.assertFalse(hasattr(ShardingPlanner, "_build_replicated_fallback_spec"))
        spec = CodegenShardingPlanner._build_replicated_fallback_spec(
            "visual", group, parameters, {"visual.bias"},
        )
        self.assertEqual(set(spec.params), {"weight"})
        self.assertFalse(spec.is_boundary)
        self.assertTrue(all(value.is_replicate() for value in spec.params["weight"].values()))

    def test_megatron_swiglu_leaves_merge_upward(self):
        """Interpret Megatron SwiGLU leaves only in codegen.

        Feature: codegen boundary discovery
        Description: Inspect linear_fc1 and linear_fc2 boundary inference.
        Expectation: Native guards stay unchanged and the overlay merges both upward.
        """
        self.assertNotIn("linear_fc1", _LEAF_SEGMENT_GUARD)
        self.assertNotIn("linear_fc2", _LEAF_SEGMENT_GUARD)
        planner = CodegenShardingPlanner()
        fc1 = [("model.mlp.linear_fc1.weight", ParamRole.FUSED_GATE_UP)]
        fc2 = [("model.mlp.linear_fc2.weight", ParamRole.ROWWISE)]
        self.assertEqual(planner._infer_boundary_type("model.mlp.linear_fc1", fc1), "unknown")
        self.assertEqual(planner._infer_boundary_type("model.mlp.linear_fc2", fc2), "unknown")

    def test_overlay_upgrades_and_restores_only_the_codegen_build(self):
        """Scope the planner factory override to codegen.

        Feature: codegen planner isolation
        Description: Create a planner inside the overlay and inspect the factory afterward.
        Expectation: The planner is upgraded temporarily and the original factory is restored.
        """
        native_planner = ShardingPlanner()
        factory = mock.Mock(return_value=(native_planner, None))
        with mock.patch.object(auto_model, "instantiate_infrastructure", factory):
            with use_codegen_planner_overlay():
                planner, _ = auto_model.instantiate_infrastructure()
                self.assertIsInstance(planner, CodegenShardingPlanner)
            self.assertIs(auto_model.instantiate_infrastructure, factory)


class TestModelShardingRules(unittest.TestCase):
    """Model-owned policies cover multimodal and Kimi-specific parameters."""

    def test_kimi_attn_res_family_placements(self):
        """All 17 residuals own replicated parameters and share the sequence layout of their inputs."""
        config = SimpleNamespace(hidden_size=4, rms_norm_eps=1e-5)
        context = {"tp_size": 2, "cp_size": 2, "sequence_parallel": True}
        model = nn.Module()
        model.layers = nn.ModuleList([
            nn.ModuleDict({name: AttentionResidual(config=config, context=context)
                           for name in ("self_attention_res", "mlp_res")})
            for _ in range(8)
        ])
        model.output_attn_res = AttentionResidual(config=config, context=context)
        mesh = LogicalDeviceMesh(("dp", "cp", "tp"), (1, 2, 2))
        specs = CodegenShardingPlanner().plan(model, mesh, **context).modules
        self.assertEqual(len(specs), 17)
        for spec in specs.values():
            self.assertEqual(set(spec.params), {"projection", "norm_weight"})
            for axis in ("cp", "tp"):
                self.assertEqual(spec.params["projection"][axis], Replicate())
                self.assertEqual(spec.params["norm_weight"][axis], Replicate())
                self.assertEqual(spec.in_src["history"][axis], Shard(1))
                self.assertEqual(spec.out_dst["output"][axis], Shard(1))


if __name__ == "__main__":
    unittest.main()
