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
"""Independent algorithm and lifecycle acceptance for additional local families."""
# Torch builtins are exposed as descriptors in some local type stubs.
# pylint: disable=not-callable
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from examples.torch.module_family.config import (
    MegaMhcConfig, SpatialMergeProjectorConfig, RotaryEmbeddingConfig,
    SwiGLUMLPConfig, SharedExpertConfig, GateConfig, EngramConfig,
)
from hyper_parallel.components.modules import (
    MegaMhc, SpatialMergeProjector, RotaryEmbedding, RMSNorm, OffsetRMSNorm,
    MLP, SharedExpert, Gate, Engram, get_family_build_info,
)
from hyper_parallel.components.modules.moe.router import GateModule
from hyper_parallel.components.modules.mhc.mega_mhc import MegaMhcModule, FusedMegaMhcModule
from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41VisionAligner
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.models.replacement import ModuleReplacementSpec
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from tests.common.mark_utils import arg_mark
from tests.common.rms_norm_reference import rms_norm_reference


class TestAdditionalFamilies(unittest.TestCase):
    """Compare independent formulas, source state and family replacement boundaries."""

    def test_spatial_projector_rejects_invalid_config_and_source(self) -> None:
        """Validate spatial dimensions and require compatible linear projections when adopting a source."""
        with self.assertRaisesRegex(ValueError, "input_size must be a positive integer"):
            SpatialMergeProjector(SpatialMergeProjectorConfig(0, 5, 5))
        with self.assertRaisesRegex(TypeError, "bias must be bool"):
            SpatialMergeProjector(SpatialMergeProjectorConfig(3, 5, 5, bias=1))
        with self.assertRaisesRegex(ValueError, "downsample_ratio must be a positive integer"):
            SpatialMergeProjector(SpatialMergeProjectorConfig(3, 5, 5, downsample_ratio=0))
        source = SpatialMergeProjector(SpatialMergeProjectorConfig(3, 5, 5))
        source.w2 = nn.Identity()
        with self.assertRaisesRegex(TypeError, "requires w1/w2 linear projections"):
            SpatialMergeProjector(module=source)
        source.w2 = nn.Linear(6, 5)
        with self.assertRaisesRegex(ValueError, "projector dimensions do not match"):
            SpatialMergeProjector(module=source)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_spatial_source_padding_grad_and_restore(self):
        """Feature: Additional families.
        Description: Odd grids preserve channel/row/column ordering, loaded state and gradients.
        Expectation: Spatial source padding grad and restore.
        """
        source = DeepseekV41VisionAligner(SimpleNamespace(
            v41_vision_downsample_ratio=2, v41_vision_hidden_size=3, hidden_size=5))
        source.eval()
        member = SpatialMergeProjector(module=source)
        self.assertIs(member.w1.weight, source.w1.weight)
        self.assertFalse(member.training)
        inputs = torch.randn(15, 3, requires_grad=True)
        reference_inputs = inputs.detach().clone().requires_grad_()
        grid = F.pad(reference_inputs.reshape(3, 5, 3).permute(2, 0, 1), (0, 1, 0, 1))
        patches = torch.stack([grid[:, row:row + 2, col:col + 2].reshape(-1)
                               for row in (0, 2) for col in (0, 2, 4)])
        expected = source.w2(F.gelu(source.w1(patches)))
        actual = member(inputs, 3, 5)
        torch.testing.assert_close(actual, expected)
        gradients = torch.autograd.grad(actual.sum(), (inputs, *member.parameters()))
        targets = torch.autograd.grad(expected.sum(), (reference_inputs, *source.parameters()))
        for gradient, target in zip(gradients, targets):
            torch.testing.assert_close(gradient, target)
        restored = SpatialMergeProjector(config=SpatialMergeProjectorConfig(3, 5, 5))
        restored.load_state_dict(member.state_dict())
        torch.testing.assert_close(restored(inputs, 3, 5), actual)
        with torch.device("meta"):
            meta = SpatialMergeProjector(config=SpatialMergeProjectorConfig(3, 5, 5))
        meta.to_empty(device="cpu")
        for child in meta.modules():
            if isinstance(child, nn.Linear):
                child.reset_parameters()
        self.assertTrue(torch.isfinite(meta(inputs, 3, 5)).all())

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_rotary_scaling_axes_and_stateless_dynamic(self):
        """Feature: Additional families.
        Description: Frequency equations and sectioned positions agree without request-history state.
        Expectation: Rotary scaling axes and stateless dynamic.
        """
        x = torch.empty(1, 4, 8)
        positions = torch.tensor([[0, 1, 3, 7]])
        for rope_type in ("default", "linear", "dynamic"):
            with self.subTest(rope_type=rope_type):
                config = RotaryEmbeddingConfig(8, factor=2, rope_type=rope_type, max_position_embeddings=4)
                member = RotaryEmbedding(config=config)
                base = 10000.0 * (3 ** (8 / 6)) if rope_type == "dynamic" else 10000.0
                frequency = base ** (-torch.arange(0, 8, 2).float() / 8)
                if rope_type == "linear":
                    frequency /= 2
                angles = positions.unsqueeze(-1) * frequency
                expected = torch.cat((angles, angles), -1)
                actual = member(x, positions, sequence_length=8)
                torch.testing.assert_close(actual[0], expected.cos())
                torch.testing.assert_close(actual[1], expected.sin())
                member(x, positions, sequence_length=32)
                torch.testing.assert_close(member(x, positions, sequence_length=8)[0], actual[0])
                self.assertEqual(member.state_dict(), {})
        multi = RotaryEmbedding(config=RotaryEmbeddingConfig(8, mrope_section=(1, 1, 2)))
        axes = torch.stack((positions, positions + 1, positions + 2))
        frequency = 10000.0 ** (-torch.arange(0, 8, 2).float() / 8)
        chosen = torch.cat((axes[0, ..., None] * frequency[:1], axes[1, ..., None] * frequency[1:2],
                            axes[2, ..., None] * frequency[2:]), -1)
        torch.testing.assert_close(multi(x, axes)[0], torch.cat((chosen, chosen), -1).cos())
        source = RotaryEmbedding(config=RotaryEmbeddingConfig(8))
        adopted = RotaryEmbedding(module=source)
        self.assertIs(adopted.inv_freq, source.inv_freq)
        frequency = source.inv_freq.clone()
        source.bfloat16()
        self.assertEqual(source.inv_freq.dtype, torch.float32)
        torch.testing.assert_close(source.inv_freq, frequency, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            RotaryEmbedding(config=RotaryEmbeddingConfig(8, rope_type="yarn"))
        with torch.device("meta"):
            meta = RotaryEmbedding(config=RotaryEmbeddingConfig(8))
        meta.to_empty(device="cpu")
        rebuild_materialized_state(meta, MaterializationContext("random_init", torch.device("cpu")))
        torch.testing.assert_close(meta(x, positions)[0], source(x, positions)[0])

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_mhc_reference_grad_state_and_source(self):
        """Feature: Additional families.
        Description: Shifted pre/post mapping orientation and all parameter gradients match a separate reference.
        Expectation: Mhc reference grad state and source.
        """
        member = MegaMhc(config=MegaMhcConfig(8, num_iters=3))
        reference = MegaMhcModule(config=MegaMhcConfig(8, num_iters=3))
        reference.load_state_dict(member.state_dict())
        state = (torch.randn(2, 8), torch.randn(2, 4, 8), torch.rand(2, 4),
                 torch.rand(2, 4), torch.rand(2, 4, 4))
        state = tuple(tensor.requires_grad_() for tensor in state)
        independent = tuple(tensor.detach().clone().requires_grad_() for tensor in state)
        output, residual, old_pre, old_post, old_mix = independent
        updated = torch.stack([sum(old_mix[:, j, i, None] * residual[:, j] for j in range(4))
                               + old_post[:, i, None] * output for i in range(4)], 1)
        # Account for epsilon in RMS rather than using a norm-only approximation.
        normalized = updated.flatten(1) / (updated.square().mean((1, 2), keepdim=False) + 1e-6).sqrt()[:, None]
        logits = F.linear(normalized, reference.phi)
        pre = torch.sigmoid(logits[:, :4] * reference.alpha[0] + reference.bias[:4]) + 1e-6
        post = 2 * torch.sigmoid(logits[:, 4:8] * reference.alpha[1] + reference.bias[4:8])
        mix = (logits[:, 8:] * reference.alpha[2] + reference.bias[8:]).reshape(2, 4, 4).softmax(-1) + 1e-6
        mix = mix / (mix.sum(1, keepdim=True) + 1e-6)
        for _ in range(2):
            mix = mix / (mix.sum(2, keepdim=True) + 1e-6)
            mix = mix / (mix.sum(1, keepdim=True) + 1e-6)
        block = sum(old_pre[:, i, None] * updated[:, i] for i in range(4))
        block = block / (block.square().mean(-1, keepdim=True) + 1e-6).sqrt() * reference.norm_weight.float()
        expected = (updated, pre, post, mix, block)
        actual = member(*state)
        for result, target in zip(actual, expected):
            torch.testing.assert_close(result, target)
        sum(value.square().sum() for value in actual).backward()
        sum(value.square().sum() for value in expected).backward()
        for parameter, ref_parameter in zip(member.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, ref_parameter.grad, atol=3e-5, rtol=3e-5)
        for value, ref_value in zip(state, independent):
            torch.testing.assert_close(value.grad, ref_value.grad, atol=3e-5, rtol=3e-5)
        adopted = MegaMhc(module=member)
        self.assertIs(adopted.phi, member.phi)
        fused_config = SimpleNamespace(**vars(MegaMhcConfig(128)), optimized_modules={"mega_mhc": {"backend": "fused"}})
        with self.assertRaises(ValueError):
            MegaMhc(module=member, context={"module_configs": (fused_config,)})
        fused = MegaMhc(config=fused_config)
        self.assertIsInstance(fused, FusedMegaMhcModule)
        restored = MegaMhc(config=MegaMhcConfig(8, num_iters=3))
        restored.load_state_dict(member.state_dict())
        for result, target in zip(restored(*state), actual):
            torch.testing.assert_close(result, target)
        member.bfloat16()
        self.assertEqual(member.phi.dtype, torch.float32)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_eager_norm_and_clamped_mlp_shared(self):
        """Feature: Additional families.
        Description: A Torch kernel stand-in verifies norm dtype and gradients alongside native clamped MLPs.
        Expectation: Normalization contracts and clamped MLP/shared components match independent formulas.
        """
        for member in (RMSNorm(hidden_size=8, eps=1e-5), OffsetRMSNorm(dim=8, eps=1e-5)):
            x = torch.randn(2, 8, dtype=torch.bfloat16, requires_grad=True)
            expected = (x.float() / (x.float().square().mean(-1, keepdim=True) + 1e-5).sqrt()).to(x.dtype)
            with patch("hyper_parallel.components.modules.common.rms_norm._rms_norm",
                       side_effect=rms_norm_reference):
                torch.testing.assert_close(member(x), expected)
                member(x).sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
        for factory, config in ((MLP, SwiGLUMLPConfig(4, 6, swiglu_limit=0.2)),
                                (SharedExpert, SharedExpertConfig(4, 6, swiglu_limit=0.2))):
            member = factory(config=config)
            x = torch.randn(3, 4, requires_grad=True)
            if factory is MLP:
                gate, up = F.linear(x, member.gate_proj.weight).float(), F.linear(x, member.up_proj.weight).float()
                down_weight = member.down_proj.weight
            else:
                gate, up = F.linear(x, member.linear_fc1.weight).float().chunk(2, -1)
                down_weight = member.linear_fc2.weight
            expected = F.linear(F.silu(gate.clamp(max=0.2)) * up.clamp(-0.2, 0.2), down_weight)
            torch.testing.assert_close(member(x), expected)
            member(x).sum().backward()
            self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in member.parameters()))
            if factory is MLP:
                adopted = MLP(module=member)
                self.assertIs(adopted.gate_proj.weight, member.gate_proj.weight)
                self.assertIs(adopted.up_proj.weight, member.up_proj.weight)
                self.assertIs(adopted.down_proj.weight, member.down_proj.weight)
                self.assertEqual(adopted.make_transforms(), [])

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_router_replacement_and_metadata(self):
        """Feature: Additional families.
        Description: Only public factories declare replacement; model bias is supplied at each call.
        Expectation: Router replacement and metadata.
        """
        source = GateModule(config=GateConfig(4, 6, top_k=2))
        model = nn.Sequential(source)
        model, _ = prepare_model_components(model, {"module_replacements": (
            ModuleReplacementSpec(("0",), Gate),)})
        self.assertIs(model[0].weight, source.weight)
        x, bias = torch.randn(3, 4), torch.rand(6)
        for actual, expected in zip(model[0](x, bias), source(x, bias)):
            torch.testing.assert_close(actual, expected)
        direct = Gate(config=GateConfig(4, 6, top_k=2))
        self.assertIsNotNone(get_family_build_info(direct))
        for concrete in (MegaMhcModule, FusedMegaMhcModule, type(model[0])):
            self.assertFalse(getattr(concrete, "_hp_module_replacement", False))
        self.assertTrue(getattr(Gate, "_hp_module_replacement", False))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_host_table_sparse_step_and_restore(self):
        """Feature: Additional families.
        Description: Host lookup coalesces repeated rows and resumes an optimizer step from saved state.
        Expectation: Host table sparse step and restore.
        """
        initial = torch.randn(12, 3)
        initial[11:].zero_()
        table = HostEngramTable(source_weight=nn.Parameter(torch.empty(12, 3, device="meta")), logical_rows=11)
        table.bind_planned_shard(vp_rank=0, vp_size=1)
        torch.utils.swap_tensors(table.weight, nn.Parameter(initial.clone()))
        reference = nn.Embedding.from_pretrained(initial.clone(), freeze=False, sparse=True)
        optimizer = torch.optim.SGD(table.parameters(), lr=0.1, momentum=0.9, foreach=False)
        ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1, momentum=0.9, foreach=False)
        ids = torch.tensor([1, 3, 1, 7])
        table(ids).square().sum().backward()
        reference(ids).square().sum().backward()
        table.pending = table.coalesce_pending()
        table.install_grad()
        optimizer.step()
        ref_optimizer.step()
        torch.testing.assert_close(table.weight, reference.weight)
        saved_model, saved_optimizer = deepcopy(table.state_dict()), deepcopy(optimizer.state_dict())
        self.assertEqual(saved_model["weight"].shape, (11, 3))
        restored = HostEngramTable(source_weight=nn.Parameter(torch.empty(12, 3, device="meta")), logical_rows=11)
        restored.bind_planned_shard(vp_rank=0, vp_size=1)
        torch.utils.swap_tensors(restored.weight, nn.Parameter(torch.zeros_like(initial)))
        restored.load_state_dict(saved_model)
        torch.testing.assert_close(restored.weight[11:], torch.zeros_like(initial[11:]), rtol=0, atol=0)
        resumed = torch.optim.SGD(restored.parameters(), lr=0.1, momentum=0.9, foreach=False)
        resumed.load_state_dict(saved_optimizer)
        for current, opt in ((table, optimizer), (restored, resumed)):
            current.clear_step()
            opt.zero_grad(set_to_none=True)
            current(ids).sum().backward()
            current.pending = current.coalesce_pending()
            current.install_grad()
            opt.step()
        torch.testing.assert_close(table.weight, restored.weight)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_host_family_direct_and_source(self):
        """Feature: Additional families.
        Description: Direct Host construction defers the full table and preserves dense fusion state.
        Expectation: Host family direct and source.
        """
        assets = {"layer_ids": [0], "max_ngram_size": 2, "num_heads": 2,
                  "token_map": list(range(6)), "pad_token_id": 0,
                  "primes": [[[5, 7]]], "multipliers": [[1, 3]]}
        config = EngramConfig(assets, 0, 4, 1, 3, padded_num_embeddings=16)
        host = Engram(SimpleNamespace(**vars(config), engram_storage_backend="host"), 0)
        self.assertTrue(host.embed.weight.is_meta)
        self.assertEqual(host.embed.weight.dtype, torch.float32)
        self.assertEqual(host.wkv.weight.device.type, "cpu")
        source = Engram(module=host)
        self.assertIs(source.embed, host.embed)
        self.assertFalse(getattr(type(host), "_hp_module_replacement", False))
        host.embed.bind_planned_shard(vp_rank=0, vp_size=1)
        torch.utils.swap_tensors(host.embed.weight, nn.Parameter(torch.randn(16, 3)))
        hidden = torch.randn(1, 3, 1, 4)
        ids = torch.tensor([[1, 2, 3]])
        actual = host(hidden, ids)
        parallel = host.parallel_forward(hidden, ids, vp_group=None, vp_rank=0, vp_size=1)
        torch.testing.assert_close(parallel, actual)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_packed_mlp_source_requires_conversion(self):
        """Feature: Additional families.
        Description: The separate MLP contract requires explicit conversion of packed model weights.
        Expectation: Packed sources fail construction with the missing projection names.
        """
        source = nn.Module()
        source.w1, source.w2 = nn.Linear(4, 12), nn.Linear(6, 4)
        source.config = SimpleNamespace(hidden_act="silu")
        source.swiglu_limit = 0.3
        source.eval()
        with self.assertRaisesRegex(TypeError, "source module is missing.*gate_proj.*up_proj.*down_proj"):
            MLP(module=source)
