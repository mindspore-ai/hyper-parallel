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
"""Check stage ownership and differentiable K3 history without remote model assets."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hyper_parallel.models.kimi_k3.kimi_k3_spec import MODEL_SPEC
from hyper_parallel.models.kimi_k3.modeling_kimi_k3 import KimiLinearModel
from hyper_parallel.models.pipeline import PipelineConfig, partition_model


class _Layer(nn.Module):
    """Produce a new block every two layers and consume history at the next cut."""

    def __init__(self, index):
        super().__init__()
        self.is_linear_attn = index % 2 == 0
        self.proj = nn.Linear(4, 4, bias=False)

    def forward(
        self, hidden: torch.Tensor, *, block_residual: torch.Tensor, packed_sequence_info: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accumulate the four-dimensional history consumed by the next test layer."""
        assert packed_sequence_info == (0, 2, 4)
        prefix = self.proj(hidden) + block_residual.sum(2)
        if self.is_linear_attn:
            block_residual = torch.cat((block_residual, hidden.unsqueeze(2)), dim=2)
        return prefix, block_residual


class _Decoder(KimiLinearModel):
    """Use the production loop with deterministic, inexpensive layer bodies."""

    def __init__(self):
        super().__init__(SimpleNamespace(
            vocab_size=16, hidden_size=4, num_hidden_layers=0, pad_token_id=None,
            rms_norm_eps=1e-6, attn_res_block_size=2,
        ))
        self.layers = nn.ModuleList(_Layer(i) for i in range(4))


def _model():
    model = nn.Module()
    model.config = SimpleNamespace(model_type="kimi_k3", architectures=[MODEL_SPEC.architecture])
    model.language_model = nn.Module()
    model.language_model.model = _Decoder()
    model.language_model.lm_head = nn.Linear(4, 16, bias=False)
    model.vision_tower = nn.Module()
    model.vision_tower.encoder = nn.Module()
    model.vision_tower.encoder.blocks = nn.ModuleList([nn.Linear(4, 4)])
    model.mm_projector = nn.Linear(4, 4)
    return model


@pytest.mark.parametrize("points", [[2], [1, 3]])
def test_k3_pipeline_history_and_endpoints(points):
    """Compare every active parameter across cuts inside and between residual blocks."""
    torch.manual_seed(912)
    original = _model()
    ids = torch.arange(8).reshape(2, 4)
    fields = {"packed_sequence_info": (0, 2, 4)}
    decoder = original.language_model.model
    hidden = decoder.embed_tokens(ids)
    history = hidden.new_zeros(2, 4, 0, 4)
    for layer in decoder.layers:
        hidden, history = layer(hidden, block_residual=history, **fields)
    blocks = torch.cat((history, hidden.unsqueeze(2)), dim=2).flatten(0, 1)
    residual = decoder.output_attn_res
    # Exercise nonuniform block weights and their gradients across stage boundaries.
    with torch.no_grad():
        residual.projection.uniform_(-0.1, 0.1)
    keys = blocks * torch.rsqrt(blocks.square().mean(-1, keepdim=True) + residual.eps)
    scores = (keys * (residual.norm_weight * residual.projection.squeeze(0))).sum(-1)
    combined = torch.matmul(scores.softmax(-1).unsqueeze(1), blocks).view_as(hidden)
    expected = original.language_model.lm_head(decoder.norm(combined))
    expected.square().sum().backward()
    inputs, stages = (), []
    for rank in range(len(points) + 1):
        stage = deepcopy(original)
        stage.zero_grad(set_to_none=True)
        stages.append(stage)
        mesh = SimpleNamespace(pp_rank=rank, pp_size=len(points) + 1)
        partition_model(stage, mesh, PipelineConfig(split_points=points))
        local = stage.language_model.model
        assert bool(MODEL_SPEC.fsdp_wrap_modules(stage)) == (rank == 0)
        assert bool(MODEL_SPEC.fsdp_excluded_subtrees(stage)) == (rank == 0)
        assert (local.embed_tokens is not None) == (rank == 0)
        assert (local.output_attn_res is not None) == (rank == len(points))
        assert (stage.language_model.lm_head is not None) == (rank == len(points))
        inputs = local(input_ids=ids if not rank else None, pipeline_inputs=inputs, **fields)
        if rank < len(points):
            assert len(inputs) == 2 and all(t.requires_grad for t in inputs)
            assert inputs[1].shape == (8, (points[rank] + 1) // 2, 4)
    actual = stages[-1].language_model.lm_head(inputs.last_hidden_state)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    parameters = [(name, param) for stage in stages for name, param in stage.named_parameters()]
    assert len(parameters) == len(dict(original.named_parameters()))
    assert dict(parameters).keys() == dict(original.named_parameters()).keys()
    for name, param in parameters:
        torch.testing.assert_close(param.grad, original.get_parameter(name).grad)


def test_k3_pipeline_rejects_missing_history():
    """A boundary with just the prefix cannot reproduce the source backward."""
    model = _model()
    partition_model(model, SimpleNamespace(pp_rank=1, pp_size=2))
    with pytest.raises(ValueError, match="requires 2 activation tensors"):
        model.language_model.model(pipeline_inputs=(torch.randn(1, 4, 4),))
