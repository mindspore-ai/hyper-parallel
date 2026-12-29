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
"""Regression tests for K3 encoder boundaries, checkpoint keys and routing."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hyper_parallel.distributed.encoder_parallel.contracts import EncoderWorkItem
from hyper_parallel.distributed.encoder_parallel.planning import DecoderSequenceLayout, build_segments
from hyper_parallel.distributed.encoder_parallel.runtime import (
    validate_attention_replacement, validate_ulysses_head_divisibility,
)
from hyper_parallel.models.kimi_k3.components.encoder_parallel import (
    merge_encoder_features, merge_mpipe_features, pack_mpipe_features,
)
from hyper_parallel.models.kimi_k3.components.vision import TemporalVisionTransformer
from hyper_parallel.models.kimi_k3.kimi_k3_spec import MODEL_SPEC


@pytest.fixture(name="model")
def _model(k3_config) -> nn.Module:
    """Use distinct vision and projected head widths as in the cropped recipe."""
    config = k3_config.vision_config
    config.vt_num_hidden_layers = 2
    config.qkv_hidden_size = 24
    result = nn.Module()
    result.vision_tower = TemporalVisionTransformer(config=config)
    result.mm_projector = nn.Identity()
    return result


def test_vision_direct_provenance_and_keys(model):
    """Accept exactly the declared direct family modules, with unchanged linear parameter keys."""
    spec = MODEL_SPEC.encoder_parallel()
    names = validate_attention_replacement(model, spec)
    assert names == {f"vision_tower.encoder.blocks.{i}.attn" for i in range(2)}
    state = model.state_dict()
    for name in names:
        block = name.removesuffix(".attn")
        assert state[f"{block}.wqkv.weight"].shape == (72, 16)
        assert state[f"{block}.wo.weight"].shape == (16, 24)
        assert not any(k.startswith(name + ".") for k in state)
    model.vision_tower.encoder.blocks[1].attn.module_fqn = "wrong.path"
    with pytest.raises(RuntimeError, match="incomplete vision attention"):
        validate_attention_replacement(model, spec)


def test_encoder_shard_payload(model):
    """An entire clip spans two ranks and the second image starts after its last frame."""
    spec = MODEL_SPEC.encoder_parallel()
    bridge = spec.bind(model)
    pixels = torch.randn(48, 3, 2, 2)
    batch = {"pixel_values": pixels, "image_grid_thw": torch.tensor([[2, 4, 4], [1, 4, 4]]),
             "image_token_starts": torch.tensor([3, 11])}
    items = bridge.parse_images(batch)
    assert [(x.payload_start, x.payload_stop, x.output_rows) for x in items] == [(0, 32, 4), (32, 48, 4)]
    parts = build_segments(items, 1, 2)
    torch.testing.assert_close(bridge.pack_payload(batch, parts), torch.cat((pixels[16:32], pixels[40:48])))
    assert bridge.parse_images({}) == ()
    with pytest.raises(ValueError, match="requires pixel_values"):
        bridge.parse_images({"image_grid_thw": batch["image_grid_thw"]})
    with pytest.raises(ValueError, match="non-overlapping"):
        bridge.parse_images(dict(batch, image_token_starts=torch.tensor([3, 5])))
    with pytest.raises(ValueError, match="patch count"):
        bridge.parse_images(dict(batch, pixel_values=pixels[:-1]))
    with pytest.raises(ValueError, match="head divisibility"):
        validate_ulysses_head_divisibility(encoder_cp_size=4, head_counts=bridge.head_counts,
                                           attention_pattern=spec.attention_pattern, model=model)


def test_partial_features_and_zero_dependency():
    """Partial records can arrive out of order and preserve the send-only backward edge."""
    item = EncoderWorkItem(0, 0, 64, 16, 24, 16, 0, 64, {"thw": (1, 8, 8)}, feature_row_start=8)
    later = EncoderWorkItem(1, 0, 4, 1, 44, 1, 64, 68, {"thw": (1, 2, 2)})
    first = torch.randn(8, 3, requires_grad=True)
    last = torch.randn(1, 3, requires_grad=True)
    text = torch.randn(1, 16, 3, requires_grad=True)
    dependency = torch.randn(2, requires_grad=True)
    out = merge_encoder_features(text, [(later, last), (item, first)], 32, dependency.sum() * 0.0)
    expected = torch.cat([first, text[0, 8:12], last, text[0, 13:]])
    torch.testing.assert_close(out[0], expected)
    out.sum().backward()
    torch.testing.assert_close(first.grad, torch.ones_like(first))
    torch.testing.assert_close(last.grad, torch.ones_like(last))
    torch.testing.assert_close(dependency.grad, torch.zeros_like(dependency))
    assert torch.count_nonzero(text.grad[:, :8]) == 0
    dependency.grad = None
    merge_encoder_features(text, [], 32, dependency.sum() * 0.0).sum().backward()
    torch.testing.assert_close(dependency.grad, torch.zeros_like(dependency))


@pytest.mark.parametrize("rank", [0, 1])
def test_mpipe_decoder_rows_and_backward(rank):
    """Compare compact PP payloads with direct fusion, including a send-only CP participant."""
    mesh = SimpleNamespace(cp_size=2, cp_rank=rank, tp_size=1, tp_rank=0, sequence_parallel=False)
    layout = DecoderSequenceLayout.build(mesh_context=mesh, cp_local_length=8)
    image = EncoderWorkItem(0, 0, 16, 4, 6, 4, 0, 16, {"thw": (1, 4, 4)})
    features = torch.randn(4, 3, requires_grad=True)
    text = torch.randn(1, 8, 3)
    anchor = torch.zeros((), requires_grad=True)
    plan = SimpleNamespace(decoder_layout=layout, buckets=((image,),),
                           encode_and_route=lambda _: ([(image, features)], anchor))
    packed = pack_mpipe_features(plan, torch.empty(0), 3)
    assert packed.shape == (2, 3)
    actual = merge_mpipe_features(text, plan, packed)
    expected = merge_encoder_features(text, [(image, features)], layout.global_start, anchor)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    torch.testing.assert_close(features.grad, torch.ones_like(features) * (torch.arange(4)[:, None] // 2 == rank))

    anchor.grad = None
    plan.buckets = ((),)
    plan.encode_and_route = lambda _: ([], anchor)
    empty = pack_mpipe_features(plan, torch.empty(0), 3)
    fused = merge_mpipe_features(text, plan, empty)
    torch.testing.assert_close(fused, text)
    fused.sum().backward()
    torch.testing.assert_close(anchor.grad, torch.zeros_like(anchor))
