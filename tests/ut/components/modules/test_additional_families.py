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

import torch
from torch import nn
from torch.nn import functional as F

from examples.torch.module_family.config import (
    EngramConfig, GateConfig, MegaMhcConfig, RMSNormConfig, RotaryEmbeddingConfig, SharedExpertConfig,
    SpatialMergeProjectorConfig, SwiGLUMLPConfig
)
from hyper_parallel.components.modules import (
    Engram, Gate, MegaMhc, OffsetRMSNorm, RMSNorm, RotaryEmbedding, SharedExpert, SpatialMergeProjector, SwiGLUMLP,
    get_family_build_info
)
from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.components.modules.mhc.mega_mhc import FusedMegaMhcModule, MegaMhcModule
from hyper_parallel.components.modules.moe.router import GateModule
from hyper_parallel.components.modules.vision.spatial_patch_projection import SpatialPatchProjection
from hyper_parallel.models.deepseek_v41.vision import DeepseekV41VisionAligner
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.models.replacement import ModuleReplacementSpec
from tests.common.mark_utils import arg_mark


class TestAdditionalFamilies(unittest.TestCase):
    """Compare independent formulas, source state and family replacement boundaries."""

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
        with self.assertRaises(ValueError):
            MegaMhc(module=member, backend="fused")
        fused = MegaMhc(config=MegaMhcConfig(128), backend="fused")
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
        Description: Ordinary norm and clamped activation retain dtype and gradient contracts.
        Expectation: Eager norm and clamped mlp shared.
        """
        for factory in (RMSNorm, OffsetRMSNorm):
            member = factory(config=RMSNormConfig(8))
            x = torch.randn(2, 8, dtype=torch.bfloat16, requires_grad=True)
            expected = (x.float() / (x.float().square().mean(-1, keepdim=True) + 1e-5).sqrt()).to(x.dtype)
            torch.testing.assert_close(member(x), expected)
            member(x).sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
        for factory, config in ((SwiGLUMLP, SwiGLUMLPConfig(4, 6, swiglu_limit=0.2)),
                                (SharedExpert, SharedExpertConfig(4, 6, swiglu_limit=0.2))):
            member = factory(config=config)
            x = torch.randn(3, 4, requires_grad=True)
            if factory is SwiGLUMLP:
                gate, up = member.gate_proj(x), member.up_proj(x)
                first, down = member.gate_proj, member.down_proj
                adopted = SwiGLUMLP(module=member)
                self.assertIs(adopted.gate_proj.weight, member.gate_proj.weight)
                self.assertEqual(adopted.make_transforms(), [])
            else:
                gate, up = F.linear(x, member.linear_fc1.weight).chunk(2, -1)
                first, down = member.linear_fc1, member.linear_fc2
            expected = F.linear(F.silu(gate.clamp(max=0.2)) * up.clamp(-0.2, 0.2), down.weight)
            torch.testing.assert_close(member(x), expected)
            member(x).sum().backward()
            self.assertTrue(torch.isfinite(first.weight.grad).all())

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
        table = HostEngramTable(source_weight=nn.Parameter(torch.empty(12, 3, device="meta")), logical_rows=11)
        table.bind_planned_shard(ep_rank=0, ep_size=1)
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
        restored = HostEngramTable(source_weight=nn.Parameter(torch.empty(12, 3, device="meta")), logical_rows=11)
        restored.bind_planned_shard(ep_rank=0, ep_size=1)
        torch.utils.swap_tensors(restored.weight, nn.Parameter(torch.zeros_like(initial)))
        restored.load_state_dict(saved_model)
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
        host = Engram(config=config, engram_storage_backend="host")
        self.assertTrue(host.embed.weight.is_meta)
        self.assertEqual(host.embed.weight.dtype, torch.float32)
        self.assertEqual(host.wkv.weight.device.type, "cpu")
        source = Engram(module=host, engram_storage_backend="host")
        self.assertIs(source.embed, host.embed)
        self.assertFalse(getattr(type(host), "_hp_module_replacement", False))
        host.embed.bind_planned_shard(ep_rank=0, ep_size=1)
        torch.utils.swap_tensors(host.embed.weight, nn.Parameter(torch.randn(16, 3)))
        hidden = torch.randn(1, 3, 1, 4)
        ids = torch.tensor([[1, 2, 3]])
        actual = host(hidden, ids)
        parallel = host.parallel_forward(hidden, ids, ep_group=None, ep_rank=0, ep_size=1)
        torch.testing.assert_close(parallel, actual)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_packed_mlp_source_and_clamp(self):
        """Feature: Additional families.
        Description: Convert a packed source with clamped activation.
        Expectation: Gate/up become independent parameters, and down keeps source identity.
        """
        source = nn.Module()
        source.w1, source.w2 = nn.Linear(4, 12), nn.Linear(6, 4)
        source.swiglu_limit = 0.3
        source.eval()
        member = SwiGLUMLP(module=source)
        x = torch.randn(2, 4)
        gate, up = source.w1(x).float().chunk(2, -1)
        expected = source.w2(F.silu(gate.clamp(max=0.3)) * up.clamp(-0.3, 0.3))
        torch.testing.assert_close(member(x), expected)
        gate_weight, up_weight = source.w1.weight.chunk(2, dim=0)
        torch.testing.assert_close(member.gate_proj.weight, gate_weight)
        torch.testing.assert_close(member.up_proj.weight, up_weight)
        self.assertIs(member.down_proj.weight, source.w2.weight)
        self.assertFalse(member.training)
        self.assertEqual(len(member.make_transforms()), 4)


class _PostProjection(nn.Module):
    """Independent reference with the released grouped-media projection order."""

    def __init__(self) -> None:
        super().__init__()
        self.hidden_size = 32
        self.proj = nn.Sequential(nn.Linear(32, 32, bias=False), nn.GELU(), nn.Linear(32, 12, bias=False))
        self.post_norm = nn.RMSNorm(12, eps=1e-5)

    def forward(self, x: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        lengths = [item.shape[0] for item in x]
        packed = torch.cat([item.reshape(item.shape[0], -1) for item in x])
        return self.post_norm(self.proj(packed)).split(lengths)


class TestSpatialPatchProjection(unittest.TestCase):
    """Verify complete grouped-media computation and preservation of source initialization."""

    def test_source_projection_values_and_gradients(self) -> None:
        """Feature: Post-normalized spatial projection.
        Description: Use variable media lengths and both floating dtypes with independent reference equations.
        Expectation: Output, input/parameter gradients, source keys and source tensor identities are preserved.
        """
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                source = _PostProjection().to(dtype)
                adopted = deepcopy(source)
                target = SpatialPatchProjection(module=adopted)
                identities = dict(adopted.named_parameters())
                for name, parameter in target.named_parameters():
                    self.assertIs(parameter, identities[name])
                inputs = [torch.randn(length, 4, 8, dtype=dtype, requires_grad=True) for length in (3, 2)]
                cloned = [item.detach().clone().requires_grad_() for item in inputs]
                expected, actual = source(inputs), target(x=cloned)
                for left, right in zip(expected, actual):
                    torch.testing.assert_close(left, right, atol=0, rtol=0)
                sum(item.float().square().sum() for item in expected).backward()
                sum(item.float().square().sum() for item in actual).backward()
                for left, right in zip(inputs, cloned):
                    torch.testing.assert_close(left.grad, right.grad, atol=0, rtol=0)
                for left, right in zip(source.parameters(), target.parameters()):
                    torch.testing.assert_close(left.grad, right.grad, atol=0, rtol=0)
                before = {name: value.clone() for name, value in target.state_dict().items()}
                target.reset_parameters()
                for name, value in target.state_dict().items():
                    torch.testing.assert_close(value, before[name], atol=0, rtol=0)
