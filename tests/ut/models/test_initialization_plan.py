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
"""Whole-model policies across materialization, member selection and checkpoint imports."""

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch import nn

from hyper_parallel.components.modules import module_family as families
from hyper_parallel.components.modules import initialization as init_rules
from hyper_parallel.compile.graph_shard_init import GraphInitShard
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache, init_device_mesh
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.dtensor.placement_types import Partial, Shard
from hyper_parallel.models._transformers.model_builder import (
    _initialize_model_weights, _materialize_and_load_model, _to_empty_preserving_nonpersistent_buffers,
    apply_model_infrastructure,
)
from hyper_parallel.models._transformers.checkpoint_loader import load_pretrained_weights
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.external_state import ExternalMaterializationResult
from hyper_parallel.models.initialization import InitializationPolicy, initialize_planned_state, prepare_initialization
from hyper_parallel.models.module_build import attach_build_context, build_module_context
from hyper_parallel.models.replacement import ModuleReplacementRequest
from tests.common.module_family_fixtures import LinearConfig, LinearFamily, ParallelLinear, register_linear_family


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)
        self.decay = nn.Parameter(torch.empty(4))
        self.conv = nn.Conv1d(4, 4, 2)
        self.special = nn.Conv1d(4, 4, 2, bias=False)

    @staticmethod
    def initialization_rules():
        return {"decay": init_rules.uniform(a=1, b=16, take_log=True), "special.weight": init_rules.zeros()}


class _Model(nn.Module):
    all_tied_weights_keys = {"head.weight": "embed.weight"}

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 4, padding_idx=1)
        self.block = _Block()
        self.head = nn.Linear(4, 16, bias=False)
        self.draft = nn.Linear(4, 4)
        self.register_buffer("counter", torch.empty(1, dtype=torch.long))

    def tie_weights(self, *, recompute_mapping):
        if recompute_mapping:
            raise AssertionError("Expected the static alias mapping")
        self.head.weight = self.embed.weight

    def get_parameter_or_buffer(self, name):
        return self.get_parameter(name)

    def initialize_weights(self):
        raise AssertionError("The legacy callback must never run on a planned model")


def _build(*, checkpoint=None):
    with torch.device("meta"):
        model = _Model()
    policy = InitializationPolicy(
        weight_std=0.017, source_rules={"block.proj.bias": init_rules.constant(value=5)},
        overrides={"counter": init_rules.zeros(), "draft.bias": init_rules.constant(value=-2)},
    )
    spec = ModelAdapterSpec("Fixture", "fixture", initialization=lambda _: policy)
    attach_build_context(model, build_module_context(model_spec=spec))
    return apply_model_infrastructure(
        model, is_meta_device=True, device=torch.device("cpu"),
        load_base_model=checkpoint is not None, pretrained_path=checkpoint,
    )


class TestInitialization(unittest.TestCase):
    """Check decisions against actual values rather than initialization flags."""

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(19)

    def test_builder_rebinds_tied_weights_and_replays_once(self):
        """Changing storage must not change decisions or consume an extra tied draw."""
        model = _build()
        self.assertIs(model.embed.weight, model.head.weight)
        self.assertEqual(model.counter.item(), 0)
        self.assertTrue(model.block.proj.bias.eq(5).all())
        self.assertTrue(model.block.special.weight.eq(0).all())
        self.assertFalse(model.block.conv.weight.eq(0).all())
        self.assertTrue(model.block.decay.ge(0).all() and model.block.decay.lt(math.log(16)).all())
        self.assertTrue(model.embed.weight[1].eq(0).all())
        saved = {key: value.clone() for key, value in model.state_dict().items()}
        end_rng = torch.get_rng_state()
        _to_empty_preserving_nonpersistent_buffers(model, torch.device("cpu"))
        torch.manual_seed(19)
        _initialize_model_weights(model)
        self.assertTrue(torch.equal(end_rng, torch.get_rng_state()))
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, saved[key]), key)
        report = vars(model)["_hp_initialization_report"]
        self.assertEqual(len(report), len(saved) - 1)
        self.assertIn(("embed.weight", "head.weight"), [item.names for item in report])

    def test_preflight_is_read_only_on_conflict_or_missing_rule(self):
        """A late conflict or bare parameter fails before any weight or RNG mutation."""
        model = _Model()
        model.tie_weights(recompute_mapping=False)
        original = model.embed.weight.clone()
        rng = torch.get_rng_state()
        for declarations, message in (
            ({}, "counter"),
            ({"embed.weight": init_rules.ones(), "head.weight": init_rules.zeros()}, "aliases"),
            ({"counter": init_rules.normal(std=1)}, "floating-point"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                prepare_initialization(model, InitializationPolicy(weight_std=0.02, overrides=declarations))
                initialize_planned_state(model)
            self.assertTrue(torch.equal(original, model.embed.weight))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_real_weights_survive_source_adoption(self):
        """A prepared policy applies to fresh storage only."""
        with patch.dict("hyper_parallel.components.modules.module_family._FAMILIES", clear=True):
            register_linear_family()
            model = nn.Sequential(nn.Linear(4, 3))
            source = model[0].weight
            saved = source.detach().clone()
            spec = ModelAdapterSpec("Fixture", "fixture", initialization=lambda _: InitializationPolicy(
                overrides={"0.weight": init_rules.constant(value=5), "0.bias": init_rules.constant(value=2)},
            ))
            request = ModuleReplacementRequest(match=("0",), target=LinearFamily)
            attach_build_context(model, dict(build_module_context(model_spec=spec),
                                             module_replacement_requests=(request,)))
            model = apply_model_infrastructure(model, is_meta_device=False, device=torch.device("cpu"))
            self.assertIs(model[0].weight, source)
            self.assertTrue(torch.equal(source, saved))
            self.assertNotIn("_hp_initialization_report", vars(model))

    def test_disjoint_storage_and_external_owner(self):
        """Disjoint flat views are distinct and the external owner keeps its value."""
        model = nn.Module()
        storage = torch.full((8,), -1.0)
        model.first = nn.Parameter(storage[:4])
        model.second = nn.Parameter(storage[4:])
        vars(model)["_hp_external_state"] = SimpleNamespace(parameters={"first": model.first})
        prepare_initialization(model, InitializationPolicy(overrides={"second": init_rules.constant(value=2)}))
        initialize_planned_state(model)
        self.assertEqual(storage.tolist(), [-1] * 4 + [2] * 4)
        model.second = nn.Parameter(storage[3:])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            initialize_planned_state(model)

    def test_invalid_declarations(self):
        """Invalid rule values, types and stale target names must be rejected."""
        for factory, kwargs in (
            (init_rules.constant, {"value": math.inf}),
            (init_rules.normal, {"std": -1}),
            (init_rules.normal, {"mean": math.nan}),
            (init_rules.uniform, {"a": 1, "b": 1}),
            (init_rules.uniform, {"a": 0, "b": 10, "take_log": True}),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                factory(**kwargs)
        for factory in (init_rules.normal, init_rules.uniform, init_rules.constant, init_rules.custom):
            with self.subTest(factory=factory), self.assertRaises(TypeError):
                factory(1)
        with self.assertRaisesRegex(ValueError, "padding"):
            embedding = nn.Embedding(4, 4)
            embedding.padding_idx = 4
            prepare_initialization(embedding, InitializationPolicy(weight_std=0.02))
            initialize_planned_state(embedding)
        with self.assertRaisesRegex(TypeError, "InitializationPolicy"):
            prepare_initialization(nn.Module(), None)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            prepare_initialization(nn.Module(), InitializationPolicy(overrides={"x": init_rules.ones()}))
        with self.assertRaisesRegex(TypeError, "weight"):
            prepare_initialization(nn.Linear(2, 2), InitializationPolicy(overrides={"weight": 0}))
        with torch.device("meta"):
            model = nn.Linear(2, 2)
        prepare_initialization(model, InitializationPolicy(weight_std=0.1))
        with self.assertRaisesRegex(ValueError, "materialized"):
            initialize_planned_state(model)

    def test_checkpoint_import_requires_exact_actions(self):
        """A real partial import preserves or fills only explicitly missing state."""
        source = _build()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.safetensors")
            state = {k: v.clone() for k, v in source.state_dict().items() if k != "head.weight"}
            save_file(state, path)
            rng = torch.get_rng_state()
            model = _build(checkpoint=path)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertIs(model.embed.weight, model.head.weight)
            for key, value in state.items():
                self.assertTrue(torch.equal(value, model.state_dict()[key]), key)

            state = {k: v for k, v in state.items() if not k.startswith("draft.")}
            save_file(state, path)
            with self.assertRaisesRegex(RuntimeError, "draft"):
                load_pretrained_weights(model, path)
            with self.assertRaisesRegex(ValueError, "strict=False"):
                load_pretrained_weights(model, path, missing_actions={})
            with self.assertRaisesRegex(ValueError, "explicit"):
                load_pretrained_weights(model, path, strict=False)
            model.draft.weight.detach().fill_(7)
            model.draft.bias.detach().fill_(math.nan)
            model.block.proj.weight.detach().zero_()
            actions = {"draft.weight": "preserve", "draft.bias": "initialize"}
            report = load_pretrained_weights(model, path, strict=False, missing_actions=actions)
            self.assertEqual(set(report.missing_keys), set(actions))
            self.assertTrue(model.draft.weight.eq(7).all())
            self.assertTrue(model.draft.bias.eq(-2).all())
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            _to_empty_preserving_nonpersistent_buffers(model, torch.device("cpu"))
            for param in model.parameters():
                param.detach().fill_(math.nan)
            load_pretrained_weights(model, path, strict=False, missing_actions=dict.fromkeys(actions, "initialize"))
            self.assertTrue(model.draft.weight.isfinite().all() and model.draft.bias.eq(-2).all())
            for key, value in state.items():
                self.assertTrue(torch.equal(value, model.state_dict()[key]), key)

    def test_normal_matches_torch_and_custom_runs_once_per_alias_group(self):
        """Named parameters match torch.nn.init. Tied aliases share a deferred write and padding."""
        model = nn.Module()
        model.embed = nn.Embedding(6, 4, padding_idx=3)
        model.head = nn.Linear(4, 6)
        model.head.weight = model.embed.weight
        calls = []

        def fill(weight):
            self.assertFalse(torch.is_grad_enabled())
            calls.append(weight.shape)
            weight.fill_(7)

        shared = init_rules.custom(fill)
        rules = {"embed.weight": shared, "head.weight": shared, "head.bias": init_rules.normal(mean=3, std=0.1)}
        prepare_initialization(model, InitializationPolicy(overrides=rules))
        self.assertFalse(calls)
        rng = torch.get_rng_state()
        initialize_planned_state(model)
        self.assertEqual(calls, [(6, 4)])
        expected = torch.full_like(model.head.weight, 7)
        expected[3].zero_()
        self.assertTrue(torch.equal(model.head.weight, expected))
        torch.set_rng_state(rng)
        bias = nn.init.normal_(torch.empty_like(model.head.bias), mean=3, std=0.1)
        self.assertTrue(torch.equal(model.head.bias, bias))
        rules["head.weight"] = init_rules.custom(nn.init.ones_)
        prepare_initialization(model, InitializationPolicy(overrides=rules))
        with self.assertRaisesRegex(ValueError, "aliases"):
            initialize_planned_state(model)
        model.other = nn.Embedding(6, 4, padding_idx=2)
        model.other.weight = model.embed.weight
        prepare_initialization(model, InitializationPolicy(weight_std=0.01))
        with self.assertRaisesRegex(ValueError, "Conflicting embedding padding"):
            initialize_planned_state(model)

    def test_custom_preserves_loaded_and_retained_weights(self):
        """Only the explicitly missing target may run a custom PyTorch initializer."""
        model = nn.Linear(4, 4)
        policy = InitializationPolicy(overrides={
            "weight": init_rules.custom(nn.init.eye_),
            "bias": init_rules.custom(nn.init.zeros_),
        })
        prepare_initialization(model, policy)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.safetensors")
            save_file({"bias": torch.full((4,), 5.0)}, path)
            load_pretrained_weights(model, path, strict=False, missing_actions={"weight": "initialize"})
            self.assertTrue(torch.equal(model.weight, torch.eye(4)))
            self.assertTrue(model.bias.eq(5).all())
            model.weight.detach().fill_(2)
            load_pretrained_weights(model, path, strict=False, missing_actions={"weight": "preserve"})
            self.assertTrue(model.weight.eq(2).all())

    def test_custom_rejects_invalid_writes(self):
        """Reject replacement tensors, layout changes and callbacks that leave storage untouched."""
        for fn, message in ((torch.zeros_like, "original tensor"), (lambda w: None, "in place"),
                            (lambda w: w.transpose_(0, 1), "layout")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                model = nn.Linear(4, 4, bias=False)
                prepare_initialization(model, InitializationPolicy(overrides={"weight": init_rules.custom(fn)}))
                initialize_planned_state(model)

    def test_custom_requires_explicit_dtensor_support(self):
        """Reject unsafe callbacks before any writes and pass the DTensor itself to opted-in code."""
        self.addCleanup(clear_device_mesh_cache)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",), rank_list=(0, 1), init_backend=False)
        model = nn.Module()
        model.first = nn.Parameter(torch.ones(2))
        model.second = nn.Parameter(DTensor.from_local(torch.full((4,), 5.0), mesh, [Shard(0)]))

        def fill(weight):
            self.assertIsInstance(weight, DTensor)
            self.assertEqual(weight.shape, (8,))
            return weight.fill_(3)

        rules = {"first": init_rules.zeros(), "second": init_rules.custom(fill)}
        prepare_initialization(model, InitializationPolicy(overrides=rules))
        with self.assertRaisesRegex(ValueError, "second.*DTensor"):
            initialize_planned_state(model)
        self.assertTrue(model.first.eq(1).all())
        self.assertTrue(model.second.to_local().eq(5).all())
        rules["second"] = init_rules.custom(fill, supports_dtensor=True)
        prepare_initialization(model, InitializationPolicy(overrides=rules))
        initialize_planned_state(model)
        self.assertTrue(model.second.to_local().eq(3).all())

    def test_external_state_is_excluded_from_checkpoint_and_reset(self):
        """The external provider exclusively owns the table even if the file also has it."""
        model = nn.Linear(4, 2, device="meta")
        prepare_initialization(model, InitializationPolicy(weight_std=0.02))

        def materialize(_context):
            external.owned = model.weight
            model.weight.detach().fill_(7)
            return ExternalMaterializationResult(frozenset({"weight"}), frozenset({"weight"}))

        class External:
            owned = None

            @property
            def parameters(self):
                return {"weight": self.owned}

            def check_identities(self):
                if self.owned is not model.weight:
                    raise AssertionError("External tensor was replaced")

        external = External()
        external.materialize = materialize
        vars(model)["_hp_external_state"] = external
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.safetensors")
            save_file({"weight": torch.ones(2, 4), "bias": torch.full((2,), 3.0)}, path)
            _materialize_and_load_model(
                model, is_meta_device=True, device=torch.device("cpu"),
                load_base_model=True, pretrained_path=path, weights_mapping=None,
            )
            self.assertTrue(model.weight.eq(7).all() and model.bias.eq(3).all())
            load_pretrained_weights(model, path)
            self.assertTrue(model.weight.eq(7).all())

    def test_graph_shards_clear_only_owned_padding(self):
        """A global padding index can be outside this rank's physical allocation."""
        self.addCleanup(clear_device_mesh_cache)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",), rank_list=(0, 1), init_backend=False)
        for rank in (0, 1):
            with self.subTest(rank=rank), patch.object(type(mesh), "rank", rank):
                layout = Layout.from_device_mesh(mesh)([Shard(0, uneven_shard=True)])
                layout.placement_to_tensor_map(2)
                layout.set_tensor_meta((5, 4), (4, 1), torch.float32)
                model = nn.Embedding(5, 4, padding_idx=4, device="meta")
                prepare_initialization(model, InitializationPolicy(weight_std=0.02))
                model.weight = nn.Parameter(torch.empty(3, 4, device="meta"))
                vars(model)["_graph_init_shards"] = {"weight": GraphInitShard((5, 4), (4, 1), 2, rank, (0, 1), layout)}
                _materialize_and_load_model(
                    model, is_meta_device=True, device=torch.device("cpu"),
                    load_base_model=False, pretrained_path=None, weights_mapping=None,
                )
                self.assertNotIsInstance(model.weight, DTensor)
                self.assertFalse(model.weight[0].eq(0).all())
                self.assertEqual(model.weight.eq(0).all(dim=1).tolist(), [False, rank == 1, rank == 1])

    def test_partial_layout_is_rejected_before_writes(self):
        """A Partial placement requires a reduction and has no unique local initial value."""
        self.addCleanup(clear_device_mesh_cache)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",), rank_list=(0, 1), init_backend=False)
        model = nn.Module()
        model.value = nn.Parameter(DTensor.from_local(torch.full((4,), 5.0), mesh, [Partial()]))
        prepare_initialization(model, InitializationPolicy(overrides={"value": init_rules.zeros()}))
        with self.assertRaisesRegex(ValueError, "non-partial"):
            initialize_planned_state(model)
        self.assertTrue(model.value.to_local().eq(5).all())

    def test_family_promotion_and_source_semantics(self):
        """Use the same defaults for a promoted direct member and a replaced linear."""
        with patch.dict("hyper_parallel.components.modules.module_family._FAMILIES", clear=True) as registry:
            register_linear_family(axis="cp")
            family = families.get_module_family(LinearFamily)
            registry.clear()
            with self.assertRaisesRegex(TypeError, "initialization"):
                families.register_module_family(replace(family, initialization=1))
            defaults = {"weight": init_rules.constant(value=2), "bias": init_rules.ones()}
            families.register_module_family(replace(family, initialization=lambda _: defaults))
            with torch.device("meta"):
                model = nn.Module()
                model.native = LinearFamily(config=LinearConfig())
                model.adopted = nn.Linear(4, 3)

            def policy(source):
                self.assertIsInstance(source.adopted, nn.Linear)
                return InitializationPolicy(source_rules={"adopted.weight": init_rules.constant(value=3)},
                                            overrides={"adopted.bias": init_rules.constant(value=4)})

            spec = ModelAdapterSpec("Fixture", "fixture", initialization=policy)
            request = ModuleReplacementRequest(match=("adopted",), target=LinearFamily)
            context = dict(build_module_context(model_spec=spec), cp=True, cp_size=2,
                           module_replacement_requests=(request,))
            attach_build_context(model, context)
            model = apply_model_infrastructure(model, is_meta_device=True, device=torch.device("cpu"))
            self.assertIsInstance(model.native, ParallelLinear)
            self.assertIsInstance(model.adopted, ParallelLinear)
            self.assertTrue(model.native.weight.eq(2).all() and model.native.bias.eq(1).all())
            self.assertTrue(model.adopted.weight.eq(3).all() and model.adopted.bias.eq(4).all())
