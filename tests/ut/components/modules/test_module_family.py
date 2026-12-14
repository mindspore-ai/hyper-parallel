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
"""Numerical and lifecycle acceptance of direct and deferred family construction."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Any, Mapping
import unittest
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.components.modules import module_family as registry
from hyper_parallel.components.modules.common.rms_norm import (
    OffsetRMSNorm, RMSNorm, RMSNormModule,
)
from hyper_parallel.components.modules.module_family import (
    FamilyRequest, ResolvedFamily, build_family, collect_family_modules, get_family_build_info, validate_family_context,
)
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.trainer.config.replacement import ReplacementTarget
from tests.common.mark_utils import arg_mark
from tests.common.module_family_fixtures import (
    LinearConfig, LinearFamily, LocalLinear, MegaLinear, ParallelLinear, register_linear_family,
)


def BackendLinear(
    *, config: LinearConfig | None = None, module: nn.Module | None = None, module_fqn: str = "",
    context: Mapping[str, Any] | None = None, backend: str = "torch",
) -> nn.Module:
    """Test that backend is an ordinary target selector consumed before construction."""
    return build_family(BackendLinear, config=config, module=module, module_fqn=module_fqn,
                        context=context, backend=backend)


def TunedLinear(
    *, config: LinearConfig | None = None, module: nn.Module | None = None, module_fqn: str = "",
    context: Mapping[str, Any] | None = None, workspace_size: int = 64,
) -> nn.Module:
    """Expose a public option consumed only by the parallel member."""
    return build_family(TunedLinear, config=config, module=module, module_fqn=module_fqn,
                        context=context, workspace_size=workspace_size)


class TunedParallelLinear(ParallelLinear):
    """Accept an implementation-specific option without changing ordinary members."""

    def __init__(
        self, *, config: LinearConfig | None = None, module: nn.Module | None = None, module_fqn: str = "",
        context: Mapping[str, Any] | None = None, workspace_size: int = 64,
    ) -> None:
        """Record the tuning option while retaining the shared parameter contract."""
        super().__init__(config=config, module=module, module_fqn=module_fqn, context=context)
        self.workspace_size = workspace_size


class ParallelRMSNormModule(RMSNormModule):
    """Alternate RMSNorm member for testing reconstruction from explicit dimensions."""


class TestModuleFamilyArguments(unittest.TestCase):
    """Build and prepare families whose public contract uses explicit dimensions."""

    def setUp(self) -> None:
        """Restore family declarations after each test's variant changes."""
        registry_patch = patch.dict(registry._FAMILIES)
        registry_patch.start()
        self.addCleanup(registry_patch.stop)

    def test_explicit_dimensions_construct_public_norm_families(self) -> None:
        """Both public norm factories accept their member's constructor keywords."""
        for factory, width_name, initial in ((RMSNorm, "hidden_size", 1.0), (OffsetRMSNorm, "dim", 0.0)):
            with self.subTest(factory=factory.__name__):
                member = factory(eps=1e-4, **{width_name: 8})
                info = get_family_build_info(member)
                self.assertEqual(member.hidden_size, 8)
                self.assertEqual(member.eps, 1e-4)
                torch.testing.assert_close(member.weight, torch.full((8,), initial))
                self.assertEqual(info.origin, "direct")
                self.assertIsNone(info.config_snapshot)
                self.assertEqual(info.request.kwargs, {width_name: 8, "eps": 1e-4})
                self.assertTrue(getattr(member, "_hp_reset_after_materialization", False))

    def test_saved_request_and_registered_name_accept_dimensions(self) -> None:
        """The shared builder supports explicit arguments through every target form."""
        request = FamilyRequest(RMSNorm, {"hidden_size": 8, "eps": 1e-4})
        for member in (build_family(request), build_family("rms_norm", hidden_size=8, eps=1e-4)):
            self.assertEqual(member.hidden_size, 8)
            self.assertEqual(member.eps, 1e-4)
            self.assertEqual(get_family_build_info(member).origin, "direct")

    def test_preparation_reconstructs_dimensions_and_preserves_parameters(self) -> None:
        """A topology change rebuilds a direct member from its saved scalar arguments."""
        declaration = registry.get_module_family(RMSNorm)
        del registry._FAMILIES[id(RMSNorm)]
        registry.register_module_family(replace(
            declaration,
            variants={**declaration.variants, "parallel": f"{__name__}.ParallelRMSNormModule"},
            parallel_axis="ep",
            variant_rules=(registry.VariantRule({"parallel": True}, "parallel"),),
        ))
        for device in ("cpu", "meta"):
            with self.subTest(device=device), torch.device(device):
                member = RMSNorm(hidden_size=8, eps=1e-4).eval()
                member.weight.requires_grad_(False)
                model = nn.Module()
                model.norm = member
                model.alias = member
            context = {"ep_size": 2}
            with patch("torch.distributed.new_group") as groups:
                prepared, _ = prepare_model_components(model, context)
            self.assertIs(type(prepared.norm), ParallelRMSNormModule)
            self.assertIs(prepared.norm, prepared.alias)
            self.assertIs(prepared.norm.weight, member.weight)
            self.assertEqual(prepared.norm.eps, 1e-4)
            self.assertFalse(prepared.norm.training)
            self.assertFalse(prepared.norm.weight.requires_grad)
            self.assertEqual(get_family_build_info(prepared.norm).origin, "direct")
            self.assertIs(prepare_model_components(model, context)[0].norm, prepared.norm)
            groups.assert_not_called()


class TestModuleFamilyConstruction(unittest.TestCase):
    """Exercise real construction and autograd; no distributed setup is needed."""

    @staticmethod
    def _validate_options(
        validated: list[dict[str, Any]], *, config: LinearConfig | None, module: nn.Module | None,
        context: Mapping[str, Any], member: ResolvedFamily,
    ) -> None:
        """Record and validate tuning options before member construction."""
        del config, module, context
        validated.append(dict(member.arguments))
        if member.arguments.get("workspace_size", 64) <= 0:
            raise ValueError("workspace_size must be positive")

    def setUp(self) -> None:
        """Keep the process registry and random generator unchanged for other suites."""
        registry_patch = patch.dict(registry._FAMILIES, clear=True)
        registry_patch.start()
        self.addCleanup(registry_patch.stop)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        register_linear_family()

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_topology_axes_select_classes_without_public_flags(self) -> None:
        """
        Feature: Multiple context-derived topology conditions.
        Description: Select a TP or EP implementation from runtime sizes without adding user-facing selectors.
        Expectation: Each topology selects the declared class; invalid declarations and public TP flags fail.
        """
        declaration = replace(
            registry.get_module_family(LinearFamily), name="topology_linear", baseline=TunedLinear,
            selector_specs={}, topology_axes=("tp",),
            variant_rules=(
                registry.VariantRule({"parallel": False, "tp": True}, "mega"),
                registry.VariantRule({"parallel": True, "tp": False}, "parallel"),
                registry.VariantRule({"parallel": True, "tp": True}, "parallel"),
            ),
        )
        registry.register_module_family(declaration)
        for tp, ep, expected in ((1, 1, LocalLinear), (2, 1, MegaLinear),
                                 (1, 2, ParallelLinear), (2, 2, ParallelLinear)):
            with self.subTest(tp=tp, ep=ep):
                candidate = TunedLinear(config=LinearConfig(), context={"tp_size": tp, "ep_size": ep})
                self.assertIs(type(candidate), expected)
        with self.assertRaisesRegex(TypeError, "unknown replacement arguments"):
            FamilyRequest(TunedLinear, {"tp": True})
        registry._FAMILIES.pop(id(TunedLinear))
        for axes in (("invalid",), ("tp", "tp")):
            with self.subTest(axes=axes), self.assertRaisesRegex(ValueError, "topology_axes"):
                registry.register_module_family(replace(declaration, topology_axes=axes))
        with self.assertRaisesRegex(ValueError, "invalid selector name"):
            registry.register_module_family(replace(
                declaration, selector_specs={"tp": registry.SelectorSpec(bool, False)},
            ))
        invalid_rule = registry.VariantRule({"parallel": False, "tp": 2}, "mega")
        with self.assertRaisesRegex(TypeError, "derived topology conditions"):
            registry.register_module_family(replace(declaration, variant_rules=(invalid_rule,)))

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_direct_and_source_share_math_and_parameter_contract(self):
        """
        Feature: One family for direct and source construction.
        Description: Equivalent weights preserve outputs, input gradients, and frozen parameter semantics.
        Expectation: Both origins expose the same mathematical operation and target state keys.
        """
        direct = LinearFamily(config=LinearConfig())
        source = nn.Linear(4, 3)
        source.load_state_dict(direct.state_dict())
        source.bias.requires_grad_(False)
        source.eval()
        converted = LinearFamily(module=source)
        self.assertIs(converted.weight, source.weight)
        self.assertFalse(converted.bias.requires_grad)
        self.assertFalse(converted.training)
        x = torch.randn(5, 4, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        torch.testing.assert_close(direct(x), converted(y))
        direct(x).sum().backward()
        converted(y).sum().backward()
        torch.testing.assert_close(x.grad, y.grad)
        self.assertEqual(set(direct.state_dict()), set(converted.state_dict()))
        self.assertEqual(get_family_build_info(direct).origin, "direct")
        self.assertEqual(get_family_build_info(converted).origin, "replacement")

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_context_selects_once_for_each_reused_target(self):
        """
        Feature: Topology-dependent selection is deferred.
        Description: One target configuration is safely reused by independent jobs.
        Expectation: Local and parallel jobs create different concrete classes without mutating the request.
        """
        target = ReplacementTarget(LinearFamily, target_path="tests.common.module_family_fixtures.LinearFamily")
        self.assertIs(target.callable, LinearFamily)
        source = nn.Linear(4, 3)
        local = target.build(module=source, context={"ep_size": 1})
        parallel = target.build(module=source, context={"ep_size": 4})
        self.assertIs(type(local), LocalLinear)
        self.assertIs(type(parallel), ParallelLinear)
        self.assertEqual(target.to_dict(), {"_target_": "tests.common.module_family_fixtures.LinearFamily"})
        self.assertIs(type(LinearFamily(config=LinearConfig(), kernel="megakernel")), MegaLinear)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_member_specific_options_are_validated_before_signature_projection(self) -> None:
        """Feature: Member-specific public options.
        Description: Validate direct/deferred requests before projecting constructor arguments.
        Expectation: Applicable options arrive unchanged; invalid options and typos raise.
        """
        validated = []

        registry.register_module_family(registry.ModuleFamily(
            name="tuned_linear", baseline=TunedLinear,
            variants={"local": "tests.common.module_family_fixtures.LocalLinear",
                      "parallel": f"{__name__}.TunedParallelLinear"},
            default_variant="local", parallel_axis="ep",
            variant_rules=(registry.VariantRule({"parallel": True}, "parallel"),),
            validate=partial(self._validate_options, validated),
        ))
        for size, expected in ((1, LocalLinear), (2, TunedParallelLinear)):
            for workspace_size in (64, 128):
                with self.subTest(ep_size=size, workspace_size=workspace_size):
                    context = {"ep_size": size}
                    direct = TunedLinear(config=LinearConfig(), context=context, workspace_size=workspace_size)
                    source = nn.Linear(4, 3)
                    source.load_state_dict(direct.state_dict())
                    target = ReplacementTarget(TunedLinear, target_path=f"{__name__}.TunedLinear",
                                               workspace_size=workspace_size)
                    converted = target.build(module=source, context=context)
                    for candidate in (direct, converted):
                        self.assertIs(type(candidate), expected)
                        if size > 1:
                            self.assertEqual(candidate.workspace_size, workspace_size)
                        else:
                            self.assertFalse(hasattr(candidate, "workspace_size"))
                    self.assertEqual(validated[-2:], [{"workspace_size": workspace_size}] * 2)
                    self.assertIs(converted.weight, source.weight)
                    torch.testing.assert_close(direct(torch.ones(2, 4)), converted(torch.ones(2, 4)))
        with self.assertRaisesRegex(ValueError, "workspace_size must be positive"):
            TunedLinear(config=LinearConfig(), workspace_size=0)
        with self.assertRaisesRegex(TypeError, "unknown replacement arguments"):
            ReplacementTarget(TunedLinear, target_path=f"{__name__}.TunedLinear", workspace_siz=64)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_backend_target_argument_selects_the_concrete_module(self):
        """
        Feature: Backend uses the same target-argument selection as kernel and precision.
        Description: Select concrete classes through direct construction and replacement in local and EP jobs.
        Expectation: Both entries select the declared class without forwarding a backend label to its constructor.
        """
        declaration = registry.get_module_family(LinearFamily)
        registry.register_module_family(replace(
            declaration, name="backend_linear", baseline=BackendLinear,
            selector_specs={"backend": registry.SelectorSpec(str, "torch")},
            variant_rules=(
                registry.VariantRule({"backend": "torch", "parallel": True}, "parallel"),
                registry.VariantRule({"backend": "alternate", "parallel": False}, "mega"),
                registry.VariantRule({"backend": "alternate", "parallel": True}, "mega"),
            ),
        ))
        for size, backend, expected in ((1, "torch", LocalLinear), (2, "torch", ParallelLinear),
                                        (1, "alternate", MegaLinear), (2, "alternate", MegaLinear)):
            with self.subTest(ep_size=size, backend=backend):
                direct = BackendLinear(config=LinearConfig(), backend=backend, context={"ep_size": size})
                source = nn.Linear(4, 3)
                source.load_state_dict(direct.state_dict())
                target = ReplacementTarget(BackendLinear, target_path=f"{__name__}.BackendLinear", backend=backend)
                converted = target.build(module=source, context={"ep_size": size})
                self.assertIs(type(direct), expected)
                self.assertIs(type(converted), expected)
                self.assertIs(converted.weight, source.weight)
                torch.testing.assert_close(direct(torch.ones(2, 4)), converted(torch.ones(2, 4)))
                self.assertEqual(get_family_build_info(direct).resolved.arguments, {"backend": backend})
        with self.assertRaisesRegex(ValueError, "unsupported selector combination"):
            BackendLinear(config=LinearConfig(), backend="missing")
        with self.assertRaisesRegex(ValueError, "unsupported selector combination"):
            LinearFamily(config=LinearConfig(), precision="unimplemented")

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_meta_construction_allocates_no_communication(self):
        """
        Feature: Meta-first direct construction.
        Description: Final member selection precedes materialization and runtime resource binding.
        Expectation: Meta parameters have complete logical shapes and no process group is created.
        """
        with patch("torch.distributed.new_group") as new_group, torch.device("meta"):
            model = LinearFamily(config=LinearConfig(), context={"ep_size": 2})
        self.assertIs(type(model), ParallelLinear)
        self.assertEqual(tuple(model.weight.shape), (3, 4))
        self.assertTrue(model.weight.is_meta)
        new_group.assert_not_called()

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_invalid_construction_and_unprepared_context_fail(self):
        """
        Feature: Family validation checks the effective preparation context.
        Description: Invalid construction and an unprepared local member are rejected.
        Expectation: A context mismatch requests model preparation before parameter layout.
        """
        with self.assertRaisesRegex(ValueError, "exactly one"):
            LinearFamily()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            LinearFamily(config=LinearConfig(), module=nn.Linear(4, 3))
        with self.assertRaisesRegex(TypeError, "unknown"):
            FamilyRequest(LinearFamily, {"context": {"ep_size": 9}})
        model = nn.Sequential(LinearFamily(config=LinearConfig()))
        with self.assertRaisesRegex(ValueError, "prepare_model_components"):
            validate_family_context(model, {"ep_size": 2})
        with self.assertRaisesRegex(ValueError, "ep_size is required"):
            LinearFamily(config=LinearConfig(), context={"ep": True})

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_boundaries_preserve_aliases_and_effective_target_selectors(self):
        """
        Feature: Reproducible family metadata.
        Description: Shared module paths and target arguments remain visible on the effective member.
        Expectation: One boundary owns both aliases and a target argument selects its concrete constructor directly.
        """
        model = nn.Module()
        model.first = LinearFamily(config=LinearConfig())
        model.second = model.first
        boundaries = collect_family_modules(model)
        self.assertEqual(len(boundaries), 1)
        boundary = boundaries[0]
        self.assertEqual(boundary.fqns, ("first", "second"))
        self.assertIs(boundary.info.resolved.constructor, LocalLinear)
        self.assertEqual(boundary.info.resolved.selectors["kernel"], "default")
        newer = nn.Module()
        newer.first = LinearFamily(config=LinearConfig(), kernel="megakernel")
        newer.second = newer.first
        updated_boundaries = collect_family_modules(newer)
        self.assertEqual(len(updated_boundaries), 1)
        updated = updated_boundaries[0]
        self.assertEqual(updated.fqns, boundary.fqns)
        self.assertIs(updated.info.resolved.constructor, MegaLinear)
        self.assertEqual(updated.info.resolved.selectors["kernel"], "megakernel")
