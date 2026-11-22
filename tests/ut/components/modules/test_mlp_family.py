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
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from torch import nn
from torch.utils.checkpoint import DefaultDeviceType, checkpoint
from examples.torch.module_family.config import SwiGLUMLPConfig, SharedExpertConfig
from hyper_parallel.components.checkpoint import ConcatenateWithSections
from hyper_parallel.components.checkpoint.huggingface_checkpointer import HuggingFaceCheckpointer
from hyper_parallel.components.checkpoint.weight_conversion import revert_weight_conversion

from hyper_parallel.components.modules import (
    SwiGLUMLP, SharedExpert, get_family_build_info,
)
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.models.replacement import ModuleReplacementSpec
from tests.common.mark_utils import arg_mark


class SourceMLP(nn.Module):
    """Independent separate-projection SwiGLU reference."""

    def __init__(self, bias=True, device="cpu", dtype=torch.float32):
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


class PackedSource(nn.Module):
    """Checkpoint source exposing either historical packed key convention."""

    def __init__(self, names: tuple[str, str]) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_act="silu")
        self.names = names
        self.add_module(names[0], nn.Linear(16, 64))
        self.add_module(names[1], nn.Linear(32, 16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the packed reference before transforming its weights."""
        gate, up = self.get_submodule(self.names[0])(x).chunk(2, dim=-1)
        return self.get_submodule(self.names[1])(torch.nn.functional.silu(gate) * up)


def check_parity(factory: Callable, source_type: type[nn.Module], device: str = "cpu",
                 dtype: torch.dtype = torch.float32, bias: bool = True) -> None:
    """Compare real replacement, gradients, one update and checkpoint state."""
    source = source_type(device=device, dtype=dtype, bias=bias)
    reference = source_type(device=device, dtype=dtype, bias=bias)
    reference.load_state_dict(source.state_dict())
    model = nn.Sequential(source)
    context = {"module_replacements": (ModuleReplacementSpec(("0",), factory),)}
    model, _ = prepare_model_components(model, context)
    adopted = model[0]
    if factory is SwiGLUMLP:
        for name in ("gate_proj", "up_proj", "down_proj"):
            assert getattr(adopted, name) is getattr(source, name)
    else:
        torch.testing.assert_close(adopted.linear_fc1.weight,
                                   torch.cat((reference.gate_proj.weight, reference.up_proj.weight)))
        assert adopted.linear_fc2.weight is source.down_proj.weight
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
        if factory is SwiGLUMLP:
            for projection in ("gate_proj", "up_proj", "down_proj"):
                torch.testing.assert_close(getattr(getattr(adopted, projection), name).grad,
                                           getattr(getattr(reference, projection), name).grad, **tolerance)
        else:
            torch.testing.assert_close(getattr(adopted.linear_fc1, name).grad,
                                       torch.cat((getattr(reference.gate_proj, name).grad,
                                                  getattr(reference.up_proj, name).grad)), **tolerance)
            torch.testing.assert_close(getattr(adopted.linear_fc2, name).grad,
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

    def test_packed_replacement_and_checkpoint_roundtrip(self) -> None:
        """Split each historical checkpoint layout during live replacement and both loader paths."""
        x = torch.randn(3, 16)
        for names in (("linear_fc1", "linear_fc2"), ("w1", "w2")):
            for loader in ("legacy", "dcp"):
                with self.subTest(names=names, loader=loader), tempfile.TemporaryDirectory() as directory:
                    source = PackedSource(names)
                    source.get_submodule(names[0]).requires_grad_(False)
                    model = nn.Sequential(source)
                    packed_state = {key: value.clone() for key, value in model.state_dict().items()}
                    expected = source(x)
                    context = {"module_replacements": (ModuleReplacementSpec(("0",), SwiGLUMLP),)}
                    model, mapping = prepare_model_components(model, context)
                    member = model[0]
                    self.assertFalse(member.gate_proj.weight.requires_grad)
                    self.assertFalse(member.up_proj.bias.requires_grad)
                    self.assertNotEqual(member.gate_proj.weight.untyped_storage().data_ptr(),
                                        member.up_proj.weight.untyped_storage().data_ptr())
                    torch.testing.assert_close(model(x), expected)
                    save_file(packed_state, str(Path(directory) / "model.safetensors"))
                    with torch.no_grad():
                        for parameter in member.parameters():
                            parameter.zero_()
                    report = HuggingFaceCheckpointer(loader=loader, weights_mapping=mapping).load(
                        directory, {"model": model}, strict_model=True,
                    )["load_report"]
                    self.assertEqual(len(report.loaded_keys), 6)
                    torch.testing.assert_close(model(x), expected)
                    model.config = source.config
                    exported = revert_weight_conversion(model, dict(model.state_dict()))
                    self.assertEqual(exported.keys(), packed_state.keys())
                    for key, value in packed_state.items():
                        torch.testing.assert_close(exported[key], value, rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_model_owned_config(self) -> None:
        """Feature: Model-owned module family configuration.
        Description: Validate dimensions and explicit global depth without example config dependencies.
        Expectation: Both families execute valid projections and reject invalid dimensions.
        """
        for factory in (SwiGLUMLP, SharedExpert):
            with self.subTest(factory=factory.__name__):
                config = SimpleNamespace(hidden_size=8, intermediate_size=16, bias=False,
                                         return_bias_tuple=False, num_layers=1)
                member = factory(config=config)
                self.assertEqual(member(torch.randn(2, 8)).shape, (2, 8))
                config.intermediate_size = 0
                with self.assertRaises(ValueError):
                    factory(config=config)
        with self.assertRaises(TypeError):
            SharedExpert(config=SimpleNamespace(hidden_size=8, intermediate_size=16,
                                                      bias=False, return_bias_tuple=1))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_replacement_parity(self) -> None:
        """Feature: MLP and shared expert module family.
        Description: Preserve loaded projections through actual model preparation.
        Expectation: Loaded projections, outputs, gradients and one optimizer update match the source.
        """
        for factory, source in ((SwiGLUMLP, SourceMLP), (SharedExpert, SourceShared)):
            for bias in (False, True):
                with self.subTest(factory=factory.__name__, bias=bias):
                    check_parity(factory, source, bias=bias)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_fused_shared_identity_and_bias(self) -> None:
        """Feature: MLP and shared expert module family.
        Description: Already fused shared sources retain projections and output-bias tuples.
        Expectation: Replacement keeps projection identity and preserves tensor or output/bias return values.
        """
        source = SharedExpert(config=SharedExpertConfig(16, 32, True, True))
        candidate = SharedExpert(module=source)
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

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_freezing_and_recomputation(self) -> None:
        """Feature: MLP and shared expert module family.
        Description: Packed projections keep freezing and recompute the same gradients.
        Expectation: Frozen projections remain frozen and checkpoint replay produces the same input gradients.
        """
        for factory, source_type in ((SwiGLUMLP, SourceMLP), (SharedExpert, SourceShared)):
            source = source_type()
            source.eval()
            source.gate_proj.requires_grad_(False)
            source.up_proj.requires_grad_(False)
            candidate = factory(module=source)
            self.assertFalse(candidate.training)
            if factory is SwiGLUMLP:
                self.assertFalse(candidate.gate_proj.weight.requires_grad)
                self.assertFalse(candidate.up_proj.weight.requires_grad)
            else:
                self.assertFalse(candidate.linear_fc1.weight.requires_grad)
            x = torch.randn(2, 16, requires_grad=True)
            y = x.detach().clone().requires_grad_()
            candidate(x).sum().backward()
            checkpoint(candidate, y, use_reentrant=False).sum().backward()
            torch.testing.assert_close(x.grad, y.grad)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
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

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_direct_meta_and_tuple(self) -> None:
        """Feature: MLP and shared expert module family.
        Description: Direct and meta construction preserve explicit return protocols.
        Expectation: Materialized direct members execute and preserve the configured output protocol.
        """
        for factory, config in (
            (SwiGLUMLP, SwiGLUMLPConfig(16, 32)),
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

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_invalid_config(self) -> None:
        """Feature: MLP and shared expert module family.
        Description: Reject ambiguous dimensions and conflicting construction sources.
        Expectation: Invalid dimensions and conflicting construction sources raise ValueError.
        """
        for size in (0, -1, True, 1.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                SwiGLUMLPConfig(size, 32)
        with self.assertRaises(ValueError):
            SwiGLUMLP(config=SwiGLUMLPConfig(16, 32), module=SourceMLP())

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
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
