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
"""Acceptance of the documented user API without fixture registration calls."""

import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from examples.torch.module_family import CausalAttention, DecoderConfig, FamilyDecoder, GroupedExperts
from hyper_parallel.components.modules.module_family import _record_family_layouts, get_module_family
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache, init_device_mesh
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed.module_binding import validate_parallel_module
from hyper_parallel.distributed.plan import ShardingPlan
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models import HyperAutoModelForCausalLM
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
class TestPublicModuleFamilyExample(unittest.TestCase):
    """Exercise final public construction, real math and ordinary optimization."""

    def setUp(self) -> None:
        """Keep model initialization from changing other tests' RNG streams."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def test_import_and_repeated_public_construction(self) -> None:
        """Feature: User imports install model-owned family declarations.
        Description: Build twice through the public facade without register/prepare calls.
        Expectation: Both models train and every owned weight receives finite gradients.
        """
        self.assertIsNotNone(get_module_family(CausalAttention))
        self.assertIsNotNone(get_module_family(GroupedExperts))
        auto = importlib.import_module("hyper_parallel.models._transformers.auto_model")
        with patch.object(auto, "_current_device", return_value=torch.device("cpu")):
            for _ in range(2):
                model = HyperAutoModelForCausalLM.from_config(
                    DecoderConfig(top_k=4), model_factory=FamilyDecoder, torch_dtype=torch.float32)
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
                inputs = torch.randn(2, 4, 8, requires_grad=True)
                before = {name: value.detach().clone() for name, value in model.named_parameters()}
                outputs = model(inputs)
                self.assertEqual(tuple(outputs.shape), (2, 4, 8))
                outputs.square().mean().backward()
                self.assertTrue(torch.isfinite(inputs.grad).all())
                for param in model.parameters():
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
                optimizer.step()
                self.assertTrue(any(not torch.equal(value, before[name])
                                    for name, value in model.named_parameters()))

    def test_local_stages_and_causal_mask(self) -> None:
        """Feature: Ordinary members compute real algorithms with identity transport.
        Description: Alter future tokens and compare the unchanged causal prefix.
        Expectation: No collective is entered and the first token output is unchanged.
        """
        model = FamilyDecoder(DecoderConfig())
        inputs = torch.randn(2, 4, 8)
        changed = inputs.clone()
        changed[:, 1:] += 100
        with patch("torch.distributed.all_to_all_single", side_effect=AssertionError("collective")), \
                patch("torch.distributed.all_gather", side_effect=AssertionError("collective")):
            torch.testing.assert_close(model(inputs)[:, :1], model(changed)[:, :1])

    def test_ep_replan_checks_logical_and_local_expert_counts(self) -> None:
        """An EP2 member owns two of four experts only after its layout is applied."""
        context = SimpleNamespace(axis_sizes={"ep": 2, "tp": 1})
        for applied, global_rows, local_rows, valid in (
            (False, 4, 4, True), (False, 4, 2, False), (True, 4, 2, True),
            (True, 8, 2, False), (True, 4, 1, False), (True, 4, 4, False),
        ):
            with self.subTest(applied=applied, logical=global_rows, local=local_rows):
                module, spec = self._ep_member(applied, global_rows)
                for name, parameter in list(module.named_parameters()):
                    setattr(module, name, torch.nn.Parameter(parameter[:local_rows]))
                if valid:
                    validate_parallel_module(module, module.parallel_module_spec(), spec, context)
                else:
                    with self.assertRaisesRegex(ValueError, "ownership"):
                        validate_parallel_module(module, module.parallel_module_spec(), spec, context)

    def test_ep_only_keeps_complete_expert_matrices(self) -> None:
        """Pure EP may divide expert rows, but cannot remove columns from an expert."""
        context = SimpleNamespace(axis_sizes={"ep": 2, "tp": 1})
        module, spec = self._ep_member(True, 4)
        module.gate_up = torch.nn.Parameter(module.gate_up[:2])
        module.down = torch.nn.Parameter(module.down[:2, :, :-1])
        with self.assertRaisesRegex(ValueError, "inner shape"):
            validate_parallel_module(module, module.parallel_module_spec(), spec, context)

    def test_ep_replan_checks_dtensor_local_rows(self) -> None:
        """A retained DTensor has global shape, and a replica cannot stand in for an EP shard."""
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("ep",), rank_list=(0, 1), init_backend=False)
        context = SimpleNamespace(axis_sizes={"ep": 2, "tp": 1})
        module, spec = self._ep_member(True, 4)
        for name, parameter in list(module.named_parameters()):
            local = parameter.detach()[:2]
            setattr(module, name, torch.nn.Parameter(DTensor.from_local(local, mesh, (Shard(0),))))
        validate_parallel_module(module, module.parallel_module_spec(), spec, context)
        replica = DTensor.from_local(torch.empty(tuple(module.down.shape)), mesh, (Replicate(),))
        module.down = torch.nn.Parameter(replica)
        with self.assertRaisesRegex(ValueError, "ownership"):
            validate_parallel_module(module, module.parallel_module_spec(), spec, context)

    @staticmethod
    def _ep_member(applied: bool, global_rows: int) -> tuple[torch.nn.Module, ModuleShardingSpec]:
        """Record the same relative layout that a mesh-owned example carries into outer planning."""
        module = GroupedExperts(config=DecoderConfig(), context={"ep_size": 2})
        shapes = {name: (global_rows, *param.shape[1:]) for name, param in module.named_parameters()}
        spec = ModuleShardingSpec(params={name: {"ep": Shard(0)} for name in shapes},
                                  in_src={}, in_dst={}, is_boundary=False)
        plan = ShardingPlan(modules={"": spec}, mesh_dim_names=("ep",))
        _record_family_layouts(module, plan, None, shapes, None, applied=applied)
        return module, spec

    def test_invalid_ep_routes_fail_before_dispatch(self) -> None:
        """Reject mismatched token and top-k dimensions before starting an exchange."""
        experts = GroupedExperts(config=DecoderConfig(), context={"ep_size": 2})
        hidden = torch.randn(2, 8)
        with self.assertRaisesRegex(ValueError, "routes"):
            experts(hidden.unsqueeze(0), torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1))
        for ids, weights in (((2,), (2,)), ((2, 2), (1, 4)), ((1, 2), (1, 2)), ((2, 0), (2, 0))):
            with self.subTest(ids=ids, weights=weights), self.assertRaisesRegex(ValueError, "routes"):
                experts(hidden, torch.zeros(ids, dtype=torch.long), torch.ones(weights))

    def test_invalid_dimensions_fail_before_construction(self) -> None:
        """Feature: Public model config validates the structural contract.
        Description: Supply invalid head division and expert selection counts.
        Expectation: Invalid structures fail with useful ValueError messages.
        """
        for kwargs in ({"hidden_size": 7}, {"top_k": 5}, {"num_experts": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DecoderConfig(**kwargs)
