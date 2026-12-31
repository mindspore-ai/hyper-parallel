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

"""MLP and shared-expert production construction parity."""
import unittest
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import DefaultDeviceType, checkpoint
from examples.torch.module_family.config import SwiGLUMLPConfig, SharedExpertConfig
from hyper_parallel.components.checkpoint import ConcatenateWithSections

from hyper_parallel.components.modules import (
    MLP, SharedExpert, SharedExpertModule, get_family_build_info,
)
from hyper_parallel.components.modules.mlp.mlp_family import mlp_sharding, validate_mlp_layout
from hyper_parallel.components.modules.module_family import FamilyShardingContext
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.mesh import LogicalDeviceMesh
from hyper_parallel.models.build_context import context_with_config
from hyper_parallel.models.module_build import construct_family_model, prepare_model_components
from hyper_parallel.models.replacement import ModuleReplacementSpec


class SourceMLP(nn.Module):
    """Independent separate-projection SwiGLU reference."""

    def __init__(self, bias: bool = True, device: str = "cpu", dtype: torch.dtype = torch.float32) -> None:
        """Create source projections with a shared dtype and device."""
        super().__init__()
        self.config = SimpleNamespace(hidden_act="silu")
        self.gate_proj = nn.Linear(16, 32, bias=bias, device=device, dtype=dtype)
        self.up_proj = nn.Linear(16, 32, bias=bias, device=device, dtype=dtype)
        self.down_proj = nn.Linear(32, 16, bias=bias, device=device, dtype=dtype)

    def compute(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the independent source expression."""
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Preserve the MLP source keyword."""
        return self.compute(x)


class SourceShared(SourceMLP):
    """Shared expert source keyword contract."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply source math with shared-expert keyword."""
        return self.compute(hidden_states)


def check_parity(factory: Callable, source_type: type[nn.Module], device: str = "cpu",
                 dtype: torch.dtype = torch.float32, bias: bool = True) -> None:
    """Compare real replacement, gradients, one update and checkpoint state."""
    source = source_type(device=device, dtype=dtype, bias=bias)
    reference = source_type(device=device, dtype=dtype, bias=bias)
    reference.load_state_dict(source.state_dict())
    model = nn.Sequential(source)
    context = {"module_replacements": (ModuleReplacementSpec(("0",), factory),)}
    model, _ = prepare_model_components(model, context)
    if factory is MLP:
        for name in ("gate_proj", "up_proj", "down_proj"):
            assert getattr(model[0], name) is getattr(source, name), (
                f"Projection identity changed: name={name}, actual={getattr(model[0], name)}, "
                f"expected={getattr(source, name)}"
            )
    else:
        torch.testing.assert_close(model[0].linear_fc1.weight,
                                   torch.cat((reference.gate_proj.weight, reference.up_proj.weight)))
        assert model[0].linear_fc2.weight is source.down_proj.weight, (
            f"Down weight identity changed: actual={model[0].linear_fc2.weight}, "
            f"expected={source.down_proj.weight}"
        )
    x = torch.randn(4, 16, device=device, dtype=dtype, requires_grad=True)
    rx = x.detach().clone().requires_grad_()
    upstream = torch.randn_like(x)
    actual, expected = model(x), reference(rx)
    tolerance = {"atol": 2e-5, "rtol": 2e-4} if dtype == torch.float32 else {"atol": 0.02, "rtol": 0.02}
    torch.testing.assert_close(actual, expected, **tolerance)
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(x.grad, rx.grad, **tolerance)
    for name in ("weight", "bias"):
        if name == "bias" and not bias:
            continue
        if factory is MLP:
            for projection in ("gate_proj", "up_proj", "down_proj"):
                torch.testing.assert_close(getattr(getattr(model[0], projection), name).grad,
                                           getattr(getattr(reference, projection), name).grad, **tolerance)
        else:
            torch.testing.assert_close(getattr(model[0].linear_fc1, name).grad,
                                       torch.cat((getattr(reference.gate_proj, name).grad,
                                                  getattr(reference.up_proj, name).grad)), **tolerance)
            torch.testing.assert_close(getattr(model[0].linear_fc2, name).grad,
                                       getattr(reference.down_proj, name).grad, **tolerance)
    for module in (model, reference):
        torch.optim.SGD(module.parameters(), lr=0.01, foreach=False).step()
    torch.testing.assert_close(model(x.detach()), reference(rx.detach()), **tolerance)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    torch.testing.assert_close(model(x.detach()), reference(rx.detach()), **tolerance)
    prepare_model_components(model, context)


class TestMLPFamily(unittest.TestCase):
    """CPU coverage for actual family members."""

    def setUp(self) -> None:
        """Keep CPU recomputation independent of the registered accelerator default."""
        self.addCleanup(DefaultDeviceType.set_device_type, DefaultDeviceType.get_device_type())
        DefaultDeviceType.set_device_type("cpu")

    def test_shared_rejects_mismatched_projection_dtypes(self) -> None:
        """Feature: Shared-expert source validation.
        Description: Replace a source whose up projection has a different dtype.
        Expectation: Construction rejects mixed dtypes before packing parameters.
        """
        source = SourceShared()
        source.up_proj.bfloat16()
        with self.assertRaisesRegex(ValueError, "projections must share device and dtype"):
            SharedExpert(module=source)

    def test_model_owned_config(self) -> None:
        """Feature: Model-owned module family configuration.
        Description: Validate dimensions and explicit global depth without example config dependencies.
        Expectation: Both families execute valid projections and reject invalid dimensions.
        """
        for factory in (MLP, SharedExpert):
            with self.subTest(factory=factory.__name__):
                config = SimpleNamespace(hidden_size=8, intermediate_size=16, bias=False,
                                         return_bias_tuple=False, num_layers=1, hidden_act="silu")
                member = factory(config=config)
                self.assertEqual(member(torch.randn(2, 8)).shape, (2, 8))
                config.intermediate_size = 0
                with self.assertRaises(ValueError):
                    factory(config=config)
        with self.assertRaises(TypeError):
            SharedExpert(config=SimpleNamespace(hidden_size=8, intermediate_size=16,
                                                      bias=False, return_bias_tuple=1))

    def test_replacement_parity(self) -> None:
        """Feature: MLP and shared expert module family.
        Description: Preserve loaded projections through actual model preparation.
        Expectation: Loaded projections, outputs, gradients and one optimizer update match the source.
        """
        for factory, source in ((MLP, SourceMLP), (SharedExpert, SourceShared)):
            for bias in (False, True):
                with self.subTest(factory=factory.__name__, bias=bias):
                    check_parity(factory, source, bias=bias)

    def test_shared_expert_activation_dtype_is_scoped_to_its_family(self) -> None:
        """Apply the SharedExpert option in both construction paths without changing MLP precision."""
        options = {"shared_expert": {"activation_dtype": "float32"}}
        config = SimpleNamespace(**vars(SharedExpertConfig(8, 12)), optimized_modules=options)
        for factory, expected in ((MLP, "input"), (SharedExpert, "float32")):
            with self.subTest(factory=factory.__name__):
                direct = factory(config=config)
                actual = direct.activation_dtype
                self.assertEqual(actual, expected, f"Expected direct dtype {expected}, got {actual}")
                model = nn.Sequential(SourceMLP())
                model.config = config
                rules = {"module_replacements": (ModuleReplacementSpec(("0",), factory),)}
                model, _ = prepare_model_components(model, rules)
                actual = model[0].activation_dtype
                self.assertEqual(actual, expected, f"Expected replacement dtype {expected}, got {actual}")

    def test_shared_expert_inherits_root_layout_before_initialization(self) -> None:
        """A model factory can build SharedExpert with the root layout and reuse its weights at preparation."""
        root_config = SimpleNamespace(optimized_modules={"shared_expert": {"preserve_source_layout": True}})
        child_config = SharedExpertConfig(4, 8, num_layers=4)
        context = {}

        def factory(config: SimpleNamespace) -> nn.Module:
            """Build a child using only its local dimensions."""
            root = nn.Module()
            root.config = config
            root.layer = SharedExpert(child_config)
            return root

        root = construct_family_model(factory, root_config, context=context)
        layer = root.layer
        weights = dict(layer.named_parameters())
        expected = {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}
        self.assertEqual(set(weights), expected, f"Expected separate weights {expected}, got {set(weights)}")
        root, _ = prepare_model_components(root, context)
        self.assertIs(root.layer, layer, f"Expected the original layer {id(layer)}, got {id(root.layer)}")
        for name, weight in root.layer.named_parameters():
            self.assertIs(weight, weights[name], f"Expected original {name} {id(weights[name])}, got {id(weight)}")

    def test_shared_expert_inherits_nested_layout_before_initialization(self) -> None:
        """The root selects the layout and the nearest owner supplies the omitted clipping limit."""
        root = nn.Module()
        root.config = SimpleNamespace(optimized_modules={"shared_expert": {"preserve_source_layout": False}})
        root.block = nn.Module()
        root.block.config = SimpleNamespace(optimized_modules={
            "shared_expert": {"preserve_source_layout": True, "swiglu_limit": 0.5},
        })
        context = context_with_config({}, root.config)
        owner = context_with_config(context, root.block.config)
        root.block.layer = SharedExpert(SharedExpertConfig(4, 8, num_layers=4), context=owner)
        layer = root.block.layer
        weights = dict(layer.named_parameters())
        self.assertEqual(set(weights), {"linear_fc1.weight", "linear_fc2.weight"})
        self.assertEqual(layer.swiglu_limit, 0.5)

        root, _ = prepare_model_components(root, context)
        self.assertIs(root.block.layer, layer)
        for name, weight in root.block.layer.named_parameters():
            self.assertIs(weight, weights[name])

    def test_shared_expert_keeps_matching_implicit_options(self) -> None:
        """Late settings matching the existing projections and activation must retain the original layer."""
        root = nn.Module()
        root.block = nn.Module()
        root.block.config = SimpleNamespace(optimized_modules={"shared_expert": {
            "preserve_source_layout": False, "activation_dtype": "input", "swiglu_limit": 0,
        }})
        layer = SharedExpert(SharedExpertConfig(4, 8, num_layers=4))
        root.block.layer = layer
        weight = layer.linear_fc1.weight
        root, _ = prepare_model_components(root, {})
        self.assertIs(root.block.layer, layer)
        self.assertIs(root.block.layer.linear_fc1.weight, weight)

    def test_shared_expert_rejects_layout_discovered_after_construction(self) -> None:
        """Report the missing owner context before attempting to adopt incompatible projections."""
        root = nn.Module()
        root.block = nn.Module()
        root.block.config = SimpleNamespace(optimized_modules={"shared_expert": {"preserve_source_layout": True}})
        root.block.layer = SharedExpert(SharedExpertConfig(4, 8, num_layers=4))
        with self.assertRaisesRegex(ValueError, r"block\.layer.*preserve_source_layout.*None.*True"):
            prepare_model_components(root, {})

    def test_fused_shared_identity_and_bias(self) -> None:
        """Feature: MLP and shared expert module family.
        Description: Already fused shared sources retain projections and output-bias tuples.
        Expectation: Replacement keeps projection identity and preserves tensor or output/bias return values.
        """
        source = SharedExpert(config=SharedExpertConfig(16, 32, True, True))
        with patch.object(
            SharedExpertModule, "__init__", autospec=True, side_effect=SharedExpertModule.__init__,
        ) as initialize:
            candidate = SharedExpert(module=source)
        initialize.assert_called_once()
        self.assertIs(candidate.linear_fc1, source.linear_fc1)
        self.assertIs(candidate.linear_fc2, source.linear_fc2)
        x = torch.randn(2, 16)
        left, bias = candidate(x)
        right, expected_bias = source(x)
        torch.testing.assert_close(left, right)
        self.assertIs(bias, expected_bias)
        self.assertEqual(candidate.make_transforms(), [])
        tensor_source = SharedExpert(config=SharedExpertConfig(16, 32))
        tensor_candidate = SharedExpert(module=tensor_source)
        self.assertIsInstance(tensor_candidate(x), torch.Tensor)
        torch.testing.assert_close(tensor_candidate(x), tensor_source(x))

    def test_freezing_and_recomputation(self) -> None:
        """Feature: MLP and shared expert module family.
        Description: Separate MLP and packed shared projections keep freezing and recompute the same gradients.
        Expectation: Frozen projections remain frozen and checkpoint replay produces the same input gradients.
        """
        for factory, source_type in ((MLP, SourceMLP), (SharedExpert, SourceShared)):
            source = source_type()
            source.eval()
            source.gate_proj.requires_grad_(False)
            source.up_proj.requires_grad_(False)
            candidate = factory(module=source)
            self.assertFalse(candidate.training)
            projection = candidate.gate_proj if factory is MLP else candidate.linear_fc1
            self.assertFalse(projection.weight.requires_grad)
            x = torch.randn(2, 16, requires_grad=True)
            y = x.detach().clone().requires_grad_()
            candidate(x).sum().backward()
            checkpoint(candidate, y, use_reentrant=False).sum().backward()
            torch.testing.assert_close(x.grad, y.grad)

    def test_packed_checkpoint_sections(self) -> None:
        """Feature: MLP and shared expert module family.
        Description: The declared packing operation reverses both weight and bias sections.
        Expectation: Packing and its inverse preserve all source weight and bias values.
        """
        source = SourceMLP()
        for name in ("weight", "bias"):
            operation = ConcatenateWithSections((32, 32))
            values = {"gate": getattr(source.gate_proj, name), "up": getattr(source.up_proj, name)}
            packed = operation.convert(values, ["gate", "up"], ["packed"])
            restored = operation.reverse_op.convert(packed, ["packed"], ["gate", "up"])
            for key, value in values.items():
                torch.testing.assert_close(restored[key], value)

    def test_direct_meta_and_tuple(self) -> None:
        """Feature: MLP and shared expert module family.
        Description: Direct and meta construction preserve explicit return protocols.
        Expectation: Materialized direct members execute and preserve the configured output protocol.
        """
        for factory, config in (
            (MLP, SwiGLUMLPConfig(16, 32)),
            (SharedExpert, SharedExpertConfig(16, 32)),
            (SharedExpert, SharedExpertConfig(16, 32, True, True)),
        ):
            with self.subTest(config=config):
                with torch.device("meta"):
                    member = factory(config=config)
                member.to_empty(device="cpu")
                member.reset_parameters()
                output = member(torch.randn(2, 16))
                if isinstance(config, SharedExpertConfig) and config.return_bias_tuple:
                    self.assertIsInstance(output, tuple)
                    self.assertEqual(output[1].shape, (16,))
                else:
                    self.assertEqual(output.shape, (2, 16))
                self.assertEqual(get_family_build_info(member).origin, "direct")

    def test_invalid_config(self) -> None:
        """Feature: MLP and shared expert module family.
        Description: Reject ambiguous dimensions and conflicting construction sources.
        Expectation: Invalid dimensions and conflicting construction sources raise ValueError.
        """
        for size in (0, -1, True, 1.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                SwiGLUMLPConfig(size, 32)
        with self.assertRaises(ValueError):
            MLP(config=SwiGLUMLPConfig(16, 32), module=SourceMLP())

    def test_shared_x_source_keyword(self) -> None:
        """Feature: MLP and shared expert module family.
        Description: The equivalent x input spelling is accepted without weakening matching.
        Expectation: Both keyword spellings produce the same result and duplicate inputs are rejected.
        """
        model = nn.Sequential(SourceMLP())
        context = {"module_replacements": (ModuleReplacementSpec(("0",), SharedExpert),)}
        model, _ = prepare_model_components(model, context)
        x = torch.randn(2, 16)
        torch.testing.assert_close(model[0](x=x), model[0](hidden_states=x))
        with self.assertRaises(ValueError):
            model[0](x=x, hidden_states=x)


class TestMLPSharding(unittest.TestCase):
    """Check the whole MLP family owns parameters without child family metadata."""

    @staticmethod
    def _member(bias: bool = True) -> nn.Module:
        with torch.device("meta"):
            return MLP(config=SwiGLUMLPConfig(16, 32, bias))

    @staticmethod
    def _context(module: nn.Module) -> FamilyShardingContext:
        return FamilyShardingContext(
            mesh_dim_names=("tp", "cp"), axis_sizes={"tp": 2, "cp": 2}, sequence_parallel=True,
            parameter_shapes={name: tuple(parameter.shape) for name, parameter in module.named_parameters()},
        )

    def test_family_owns_parameters_biases_and_token_ports(self) -> None:
        """Feature: Whole-MLP sharding ownership.
        Description: Build a TP/CP sequence-parallel layout with and without biases.
        Expectation: Gate/up rows and down columns share one partial output boundary.
        """
        for bias in (False, True):
            module = self._member(bias)
            context = self._context(module)
            layout = mlp_sharding(module=module, module_fqn="", member=None, context=context)
            self.assertEqual(set(layout.params), set(dict(module.named_parameters())))
            for name in ("gate_proj", "up_proj", "down_proj"):
                info = get_family_build_info(module.get_submodule(name))
                self.assertEqual(info.origin, "direct")
                self.assertEqual(info.resolved.family.name, "linear")
                self.assertEqual(info.resolved.variant, "local")
                self.assertIsNone(info.resolved.family.sharding)
                self.assertIsNone(info.layout)
                self.assertEqual(layout.params[f"{name}.weight"],
                                 {"tp": Shard(1 if name == "down_proj" else 0), "cp": Replicate()})
                if bias:
                    self.assertEqual(layout.params[f"{name}.bias"],
                                     {"tp": Replicate() if name == "down_proj" else Shard(0), "cp": Replicate()})
            self.assertEqual(layout.in_src, {name: {"tp": Shard(1), "cp": Shard(1)}
                                            for name in ("hidden_states", "x")})
            self.assertEqual(layout.in_dst, {name: {"tp": Replicate(), "cp": Shard(1)}
                                            for name in ("hidden_states", "x")})
            self.assertEqual(layout.out_src, {"output": {"tp": Partial(), "cp": Shard(1)}})
            self.assertEqual(layout.out_dst, {"output": {"tp": Shard(1), "cp": Shard(1)}})
            validate_mlp_layout(module=module, sharding=layout, context=context)

    def test_planner_defers_down_bias_once_at_mlp_boundary(self) -> None:
        """Feature: MLP output bias reduction.
        Description: Plan a biased MLP with tensor parallelism.
        Expectation: The planner defers only down bias until after the output reduction.
        """
        module = self._member()
        plan = ShardingPlanner().plan(module, LogicalDeviceMesh(("tp",), (2,)), tp_size=2)
        self.assertEqual(set(plan.modules), {""})
        self.assertEqual(getattr(plan.modules[""], "_deferred_bias_params"), ("down_proj.bias",))

    def test_unknown_parameters_fail_instead_of_inheriting_a_layout(self) -> None:
        """Feature: Complete MLP parameter ownership.
        Description: Add a parameter without a declared projection role.
        Expectation: Layout construction rejects the unknown parameter.
        """
        module = self._member()
        module.register_parameter("extra_scale", nn.Parameter(torch.ones(1, device="meta")))
        with self.assertRaisesRegex(ValueError, "extra_scale.*no declared sharding role"):
            mlp_sharding(module=module, module_fqn="", member=None, context=self._context(module))

    def test_invalid_parameter_overrides_and_alias_layouts_are_rejected(self) -> None:
        """Feature: MLP layout validation.
        Description: Override down weight placement or one input alias independently.
        Expectation: Validation rejects incompatible parameters and inconsistent aliases.
        """
        module = self._member()
        context = self._context(module)
        layout = mlp_sharding(module=module, module_fqn="", member=None, context=context)
        layout.params["down_proj.weight"]["tp"] = Replicate()
        with self.assertRaises(ValueError):
            validate_mlp_layout(module=module, sharding=layout, context=context)
        layout = mlp_sharding(module=module, module_fqn="", member=None, context=context)
        layout.in_src["x"]["tp"] = Replicate()
        with self.assertRaisesRegex(ValueError, "aliases must use the same layout"):
            validate_mlp_layout(module=module, sharding=layout, context=context)

    def test_source_identity_freezing_ties_and_math_are_preserved(self) -> None:
        """Feature: Separate MLP source ownership.
        Description: Replace a source with tied weights and an independently frozen bias.
        Expectation: Parameter identities, freezing, state names and outputs remain intact.
        """
        source = SourceMLP()
        source.up_proj.weight = source.gate_proj.weight
        source.up_proj.bias.requires_grad_(False)
        parameters = dict(source.named_parameters())
        expected = source(torch.ones(2, 3, 16))
        member = MLP(module=source)
        for name, parameter in member.named_parameters():
            self.assertIs(parameter, parameters[name])
        self.assertIs(member.up_proj.weight, member.gate_proj.weight)
        self.assertFalse(member.up_proj.bias.requires_grad)
        self.assertFalse(hasattr(member, "bind_parallel"))
        self.assertFalse(hasattr(member, "_tp_mesh"))
        torch.testing.assert_close(member(torch.ones(2, 3, 16)), expected)
        self.assertEqual(member.make_transforms(), [])

    def test_tp_rejects_nondivisible_intermediate_size(self) -> None:
        """Feature: Balanced MLP tensor parallelism.
        Description: Plan an intermediate width that cannot divide evenly across TP ranks.
        Expectation: Planning rejects the unsupported width before materialization.
        """
        module = MLP(config=SwiGLUMLPConfig(16, 31))
        with self.assertRaisesRegex(ValueError, "intermediate size must be divisible"):
            ShardingPlanner().plan(module, LogicalDeviceMesh(("tp",), (2,)), tp_size=2)
