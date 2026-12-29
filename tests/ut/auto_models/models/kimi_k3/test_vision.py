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
"""K3 vision attention, temporal embeddings and grouped patch projection."""
import pytest
import torch
from torch.nn import functional as F

from hyper_parallel.models.kimi_k3.components import vision as vision_module
from hyper_parallel.models.kimi_k3.components.spatial_patch_projection import SpatialPatchProjection
from hyper_parallel.models.kimi_k3.components.vision import MoonViTEncoderLayer, TemporalVisionTransformer


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_vision_rms_norm(k3_config, dtype):
    """Match the original torch RMSNorm for low-variance inputs and non-unit checkpoint scales."""
    tower = TemporalVisionTransformer(config=k3_config)
    encoder = tower.encoder
    norms = [norm for block in encoder.blocks for norm in (block.norm0, block.norm1)]
    norms.append(encoder.final_layernorm)
    for norm in norms:
        assert isinstance(norm, torch.nn.RMSNorm), f"Expected torch.nn.RMSNorm, got {type(norm)}"
        assert norm.eps is None, f"Expected default RMSNorm epsilon, got {norm.eps}"
        with torch.no_grad():
            norm.weight.zero_()
    tower.reset_parameters()
    for norm in norms:
        torch.testing.assert_close(norm.weight, torch.ones_like(norm.weight))
    source = torch.nn.RMSNorm(16, dtype=dtype)
    with torch.no_grad():
        source.weight.copy_(torch.linspace(0.9, 1.2, 16))
    norm = encoder.blocks[0].norm0.to(dtype)
    norm.load_state_dict(source.state_dict(), strict=True)
    states = torch.linspace(-1e-3, 1e-3, 64, dtype=dtype).view(4, 16).requires_grad_()
    actual, expected = norm(states), source(states)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.linspace(-1, 1, 64, dtype=dtype).view_as(states)
    torch.testing.assert_close(torch.autograd.grad(actual, (states, norm.weight), grad),
                               torch.autograd.grad(expected, (states, source.weight), grad), rtol=0, atol=0)


def test_vision_backends(k3_config, monkeypatch):
    """Preserve clip boundaries and gradients through the released vt_* fields and projection."""
    vision = k3_config.vision_config
    vision.text_hidden_size = 32
    tower = TemporalVisionTransformer(config=vision)
    eager = TemporalVisionTransformer(config=vision, attention_backend="eager")
    eager.load_state_dict(tower.state_dict())
    assert tower.encoder.blocks[0].attn_implementation == "sdpa", "Missing vision override"
    assert eager.encoder.blocks[0].attn_implementation == "eager", "Explicit backend should take precedence"
    assert not hasattr(vision, "hidden_size"), "Vision config mutated"
    pixels = torch.randn(64, 3, 2, 2, requires_grad=True)
    grid = torch.tensor([[3, 4, 4], [1, 4, 4]])
    with pytest.raises(ValueError, match="patch size"):
        tower(pixels[:, :, :1], grid)
    with pytest.raises(ValueError, match="patch count"):
        tower(pixels[:-1], grid)
    calls = []
    attention = vision_module.vision_attention

    def record_clip(query, key, value):
        calls.append(query.size(2))
        return attention(query, key, value)

    monkeypatch.setattr(vision_module, "vision_attention", record_clip)
    features = tower(pixels, grid)
    reference = eager(pixels, grid)
    assert calls == [48, 16], f"Expected one HP attention call per clip, got {calls}"
    torch.testing.assert_close(features, reference)
    projector = SpatialPatchProjection(config=k3_config)
    result = torch.cat(projector(features))
    assert result.shape == (8, 32), f"Unexpected projected shape {result.shape}"
    upstream = torch.randn_like(result)
    actual_grads = torch.autograd.grad(result, (pixels, *tower.parameters()), upstream)
    expected_grads = torch.autograd.grad(torch.cat(projector(reference)), (pixels, *eager.parameters()), upstream)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError, match="attention backend"):
        MoonViTEncoderLayer(2, 16, 32, attn_implementation="unknown")


def test_vision_time_table_respects_compute_dtype(k3_config):
    """An FP32 nonpersistent time table must not upcast three-frame BF16 activations."""
    patch_embed = TemporalVisionTransformer(config=k3_config.vision_config).patch_embed
    positions = patch_embed.pos_emb
    positions.weight = torch.nn.Parameter(positions.weight.detach().bfloat16())
    patch_embed.proj.bfloat16()
    pixels = torch.randn(48, 3, 2, 2)
    hidden = patch_embed.proj(pixels.bfloat16()).flatten(1)
    result = patch_embed(pixels, torch.tensor([[3, 4, 4]]))
    expected = positions.weight.reshape(1, 16, 16) + positions.time_weight[:3].bfloat16()
    torch.testing.assert_close(result, hidden + expected.reshape_as(hidden), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_spatial_projection(k3_config, dtype):
    """Check split lengths, checkpoint keys and gradients against the post-normalized projection."""
    vision = k3_config.vision_config
    vision.text_hidden_size = 12
    projector = SpatialPatchProjection(config=vision).to(dtype)
    params = dict(projector.named_parameters())
    assert set(params) == {"proj.0.weight", "proj.2.weight", "post_norm.weight"}, f"Got {params.keys()}"
    clips = [torch.randn(n, 4, 16, dtype=dtype, requires_grad=True) for n in (3, 2)]
    packed = torch.cat(clips).flatten(1)
    hidden = torch.nn.GELU()(packed @ params["proj.0.weight"].T)
    projected = hidden @ params["proj.2.weight"].T
    expected = F.rms_norm(projected, (12,), params["post_norm.weight"], vision.projector_ln_eps)
    actual = projector(clips)
    torch.testing.assert_close(actual, expected.split([3, 2]), atol=0, rtol=0)
    inputs = (*clips, *params.values())
    torch.testing.assert_close(torch.autograd.grad(torch.cat(actual).float().square().sum(), inputs),
                               torch.autograd.grad(expected.float().square().sum(), inputs), rtol=0, atol=0)
    with torch.no_grad():
        projector.post_norm.weight.zero_()
    projector.reset_parameters()
    torch.testing.assert_close(projector.post_norm.weight, torch.ones_like(projector.post_norm.weight))


def test_unsupported_projector(k3_config):
    """Reject incompatible layouts before allocating weights."""
    k3_config.vision_config.mm_projector_type = "other"
    with pytest.raises(ValueError, match="Unsupported spatial patch projector"):
        SpatialPatchProjection(config=k3_config)
