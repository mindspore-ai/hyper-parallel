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
"""Planner coverage for storage-shared parameters (tied embeddings).

``named_parameters()`` deduplicates by identity, so a boundary spec that owns
only ``lm_head.weight`` would silently hide ``embed_tokens.weight`` and the
applier would leave the two names pointing at different objects after
unwrapping. ``ShardingPlanner._retain_parameter_aliases`` closes that gap; the
tests below pin its three decisions:

* a module-owned name becomes the canonical alias target;
* identical placements are accepted and kept, conflicting ones fail fast;
* unrelated parameters never enter ``plan.parameter_aliases``.
"""

import unittest

from torch import nn

from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.plan import ShardingPlan
from hyper_parallel.distributed.recipe_spec import TP, ModuleShardingSpec


class _TiedModel(nn.Module):
    """Minimal decoder shell whose output head shares the embedding storage."""

    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 4)
        self.lm_head = nn.Linear(4, 8, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        self.norm = nn.Linear(4, 4, bias=False)


def _boundary(param_names: tuple[str, ...], dim: int) -> ModuleShardingSpec:
    """Build a parameter-only boundary spec sharding ``weight`` on ``dim``."""
    params = {name: {TP: Shard(dim)} for name in param_names}
    return ModuleShardingSpec(params=params, in_src={}, in_dst={}, is_boundary=False)


class TestRetainParameterAliases(unittest.TestCase):
    """Keep tied parameters aliased after per-boundary sharding."""

    def test_module_owned_name_becomes_canonical(self):
        """Feature: the sharded sibling owns the alias, not the skipped copy.

        Description: Only ``embed_tokens`` declares a placement, mirroring a
        family spec that never mentions ``lm_head``.
        Expectation: ``lm_head.weight`` is recorded as an alias of
        ``embed_tokens.weight`` so the applier re-points it after unwrapping.
        """
        model = _TiedModel()
        plan = ShardingPlan(
            modules={"embed_tokens": _boundary(("weight",), 0)},
            mesh_dim_names=("tp",),
        )

        ShardingPlanner._retain_parameter_aliases(plan, model)

        self.assertEqual(plan.parameter_aliases, [("embed_tokens.weight", "lm_head.weight")])
        self.assertIs(model.lm_head.weight, model.embed_tokens.weight)

    def test_identical_placements_are_accepted(self):
        """Feature: declared siblings with one layout stay aliased.

        Description: Both boundaries shard the shared storage on dim 0.
        Expectation: No conflict is reported and the alias survives.
        """
        model = _TiedModel()
        plan = ShardingPlan(
            modules={
                "embed_tokens": _boundary(("weight",), 0),
                "lm_head": _boundary(("weight",), 0),
            },
            mesh_dim_names=("tp",),
            parameter_aliases=[("embed_tokens.weight", "lm_head.weight")],
        )

        ShardingPlanner._retain_parameter_aliases(plan, model)

        self.assertEqual(plan.parameter_aliases, [("embed_tokens.weight", "lm_head.weight")])

    def test_conflicting_placements_fail_fast(self):
        """Feature: one storage cannot be sharded two ways.

        Description: ``embed_tokens`` shards dim 0 while ``lm_head`` shards dim 1.
        Expectation: A ``ValueError`` names both aliases and both layouts.
        """
        model = _TiedModel()
        plan = ShardingPlan(
            modules={
                "embed_tokens": _boundary(("weight",), 0),
                "lm_head": _boundary(("weight",), 1),
            },
            mesh_dim_names=("tp",),
        )

        with self.assertRaises(ValueError) as raised:
            ShardingPlanner._retain_parameter_aliases(plan, model)

        message = str(raised.exception)
        self.assertIn("embed_tokens.weight", message)
        self.assertIn("lm_head.weight", message)
        self.assertIn("conflicting placements", message)

    def test_unshared_parameters_are_not_aliased(self):
        """Feature: only storage duplicates produce aliases.

        Description: ``norm.weight`` is an independent parameter.
        Expectation: It never appears in ``plan.parameter_aliases``.
        """
        model = _TiedModel()
        plan = ShardingPlan(
            modules={
                "embed_tokens": _boundary(("weight",), 0),
                "norm": _boundary(("weight",), 0),
            },
            mesh_dim_names=("tp",),
        )

        ShardingPlanner._retain_parameter_aliases(plan, model)

        aliased = {name for pair in plan.parameter_aliases for name in pair}
        self.assertEqual(aliased, {"embed_tokens.weight", "lm_head.weight"})
        self.assertNotIn("norm.weight", aliased)
        self.assertEqual(len(model.embed_tokens.weight.shape), 2)


if __name__ == "__main__":
    unittest.main()
