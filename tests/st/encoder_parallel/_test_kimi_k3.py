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
"""K3 leader projection and temporal Ulysses reference checks with real Gloo collectives."""

from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.distributed.encoder_parallel.config import EncoderParallelConfig
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderLocalInputs
from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelRuntime
from hyper_parallel.models.kimi_k3.components.encoder_parallel import (
    get_kimi_k3_encoder_parallel_spec, merge_encoder_features,
)
from hyper_parallel.models.kimi_k3.components.spatial_patch_projection import SpatialPatchProjection
from hyper_parallel.models.kimi_k3.components.vision import TemporalVisionTransformer


def _make_model():
    """Build a small temporal vision tower with its decoder projection."""
    config = SimpleNamespace(
        vt_hidden_size=16, vt_num_hidden_layers=2, vt_num_attention_heads=2, vt_intermediate_size=32,
        qkv_hidden_size=24, patch_size=2, merge_kernel_size=(2, 2), merge_type="sd2_tpool",
        norm_type="rmsnorm", attn_bias=False, linear_bias=False, patch_embed_proj_bias=False,
        attn_implementation="sdpa",
        pos_emb_type="divided_fixed", init_pos_emb_height=4, init_pos_emb_width=4, init_pos_emb_time=4,
        mm_projector_type="patchmergerv2", mm_hidden_size=16, text_hidden_size=32, projector_ln_eps=1e-5,
    )
    model = nn.Module()
    model.vision_tower = TemporalVisionTransformer(config=config)
    model.mm_projector = SpatialPatchProjection(config=config)
    return model


def _check_batch(runtime, grid, starts):
    """Compare routed embeddings and their gradients with an unsharded vision pass."""
    model = runtime.model
    start = 32 * dist.get_rank()
    pixels = torch.randn(sum(t * h * w for t, h, w in grid), 3, 2, 2)
    grid = torch.tensor(grid)
    batch = {"input_ids": torch.zeros(1, 32, dtype=torch.long), "image_grid_thw": grid,
             "image_token_starts": torch.tensor(starts), "pixel_values": pixels}
    upstream = torch.randn(1, 64, 32)
    text = torch.randn_like(upstream, requires_grad=True)
    model.zero_grad(set_to_none=True)
    features = model.mm_projector(model.vision_tower(pixels, grid))
    reference = text.clone()
    for offset, feature in zip(starts, features):
        reference[:, offset:offset + len(feature)] = feature
    reference.backward(upstream)
    expected = [p.grad.detach().clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
    local = runtime.bridge.pack_payload(batch, plan.local_segments)
    records, anchor = plan.encode_and_route(EncoderLocalInputs(local))
    local_text = text[:, start:start + 32].detach().requires_grad_()
    candidate = merge_encoder_features(local_text, records, start, anchor)
    torch.testing.assert_close(candidate, reference[:, start:start + 32], atol=1e-5, rtol=1e-5)
    candidate.backward(upstream[:, start:start + 32])
    torch.testing.assert_close(local_text.grad, text.grad[:, start:start + 32])
    for (name, param), target in zip(model.named_parameters(), expected):
        assert param.grad is not None, f"missing gradient for {name} on rank {dist.get_rank()}"
        dist.all_reduce(param.grad)
        torch.testing.assert_close(param.grad, target, atol=2e-4, rtol=2e-4, msg=lambda msg, key=name: f"{key}: {msg}")


def test_kimi_k3_vision_parallel():
    """Exercise an empty bucket, a remote-only image and reordered temporal clips crossing CP."""
    dist.init_process_group("gloo")
    try:
        torch.manual_seed(73)
        mesh = init_device_mesh("cpu", (1, 2, 1), mesh_dim_names=("dp", "cp", "tp"),
                                rank_list=(0, 1), init_backend=True)
        context = SimpleNamespace(device_mesh=mesh, cp_size=2, tp_size=1, cp_rank=dist.get_rank(), tp_rank=0,
                                  pp_size=1, sequence_parallel=False, loss_parallel=False)
        model = _make_model()
        for degree, packed in ((1, False), (2, False), (2, True)):
            runtime = EncoderParallelRuntime(
                config=EncoderParallelConfig(enabled=True, encoder_cp_size=degree, packed_attention=packed),
                mesh_context=context, model=model, spec=get_kimi_k3_encoder_parallel_spec(),
                execution_options={},
            )
            _check_batch(runtime, [(1, 4, 4)], [40])
            _check_batch(runtime, [(1, 4, 4), (2, 6, 8), (1, 2, 4)], [1, 26, 45])
    finally:
        dist.destroy_process_group()
