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
"""Tests for model-owned Kimi remote-source compatibility."""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from transformers.utils import generic

from hyper_parallel.models.kimi_k3.source_compat import (
    configure_attention_residual_backend,
    kimi_fla_source_import_compat,
    prepare_attention_residual_protocol,
    prepare_model_import,
)


class _SourceLanguageModel:
    def __init__(self):
        pass


class _SourceCausalLM:
    def __init__(self):
        pass


class _SourceKimiModel:
    def __init__(self):
        pass


class _SourceNorm(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = 1e-6


class _AttentionResidualHarness(nn.Module):
    """Invoke the model-owned residual hook through functional parameter views."""

    def __init__(self, application, projection, norm):
        super().__init__()
        self.application = application
        self.projection = projection
        self.norm = norm

    def forward(self, prefix, history):
        return self.application(prefix, history, self.projection, self.norm)


def _source_attention_residual(prefix, history, projection, norm):
    """Mirror the pinned source Attention Residual formula as a parity oracle."""
    values = torch.cat((history, prefix.unsqueeze(1)), dim=1).float()
    normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + norm.variance_epsilon)
    score_weight = norm.weight.float() * projection.weight.squeeze(0).float()
    probabilities = (normalized * score_weight).sum(-1).softmax(-1).unsqueeze(1)
    return torch.matmul(probabilities, values).squeeze(1).to(prefix.dtype)


def test_kimi_output_recorder_compat_installs_only_when_missing():
    """Install the Kimi descriptor only when Transformers does not provide it."""
    sentinel = object()
    original = getattr(generic, "OutputRecorder", sentinel)
    if original is not sentinel:
        delattr(generic, "OutputRecorder")
    try:
        prepare_model_import()
        installed = generic.OutputRecorder
        recorder = installed(dict, index=2)

        prepare_model_import()

        assert generic.OutputRecorder is installed
        assert recorder.target_class is dict
        assert recorder.index == 2
    finally:
        if original is sentinel:
            delattr(generic, "OutputRecorder")
        else:
            generic.OutputRecorder = original


def test_kimi_fla_source_import_compat_is_scoped_and_preserves_state_contracts():
    """Expose source constructor APIs without importing optional Triton kernels."""
    module_names = (
        "fla",
        "fla.modules",
        "fla.ops",
        "fla.ops.kda",
        "fla.ops.utils",
        "fla.ops.utils.index",
        "fla.utils",
    )
    before = {name: sys.modules.get(name) for name in module_names}

    with kimi_fla_source_import_compat():
        source_modules = importlib.import_module("fla.modules")
        source_kda = importlib.import_module("fla.ops.kda")

        convolution = source_modules.ShortConvolution(hidden_size=8, kernel_size=4, activation="silu")
        norm = source_modules.FusedRMSNormGated(hidden_size=4, eps=1e-6, activation="sigmoid")
        assert convolution.weight.shape == (8, 1, 4)
        assert norm.weight.shape == (4,)
        with torch.no_grad():
            output, state = convolution(torch.ones(1, 5, 8))
        assert output.shape == (1, 5, 8)
        assert state is None
        with pytest.raises(RuntimeError, match="must be replaced"):
            source_kda.chunk_kda()

    after = {name: sys.modules.get(name) for name in module_names}
    assert after == before


def test_kimi_attention_residual_reuses_shared_math_and_preserves_gradients():
    """Bind source-owned AttnRes parameters to the shared functional implementation."""
    namespace = _SourceKimiModel.__init__.__globals__
    names = {
        "KimiLinearForCausalLM": _SourceCausalLM,
        "KimiLinearModel": _SourceLanguageModel,
        "_apply_attn_res": _source_attention_residual,
    }
    with patch.dict(namespace, names):
        prepare_attention_residual_protocol(_SourceKimiModel)
        shared = namespace["_apply_attn_res"]
        prepare_attention_residual_protocol(_SourceKimiModel)
        assert namespace["_apply_attn_res"] is shared

        torch.manual_seed(17)
        prefix = torch.randn(4, 6)
        history = torch.randn(4, 3, 6)
        source_projection = nn.Linear(6, 1, bias=False)
        source_norm = _SourceNorm(6)
        shared_projection = nn.Linear(6, 1, bias=False)
        shared_norm = _SourceNorm(6)
        source_model = nn.Module()
        source_model.self_attention_res_proj = shared_projection
        source_model.output_attn_res_proj = nn.Linear(6, 1, bias=False)
        config = SimpleNamespace(text_config=SimpleNamespace(attn_res_block_size=2, attn_res_backend="eager"))
        configure_attention_residual_backend(source_model, config)
        shared_projection.load_state_dict(source_projection.state_dict())
        shared_norm.load_state_dict(source_norm.state_dict())

        harness = _AttentionResidualHarness(shared, shared_projection, shared_norm)
        functional_output = torch.func.functional_call(
            harness,
            {
                "projection.weight": shared_projection.weight.detach().bfloat16(),
                "norm.weight": shared_norm.weight.detach().bfloat16(),
            },
            (prefix, history),
        )
        assert functional_output.shape == prefix.shape
        assert torch.isfinite(functional_output).all()

        source_inputs = [prefix.clone().requires_grad_(), history.clone().requires_grad_()]
        shared_inputs = [prefix.clone().requires_grad_(), history.clone().requires_grad_()]
        source_output = _source_attention_residual(*source_inputs, source_projection, source_norm)
        shared_output = shared(*shared_inputs, shared_projection, shared_norm)
        source_gradients = torch.autograd.grad(
            source_output.sum(), (*source_inputs, source_projection.weight, source_norm.weight)
        )
        shared_gradients = torch.autograd.grad(
            shared_output.sum(), (*shared_inputs, shared_projection.weight, shared_norm.weight)
        )

    torch.testing.assert_close(shared_output, source_output)
    for actual, expected in zip(shared_gradients, source_gradients):
        torch.testing.assert_close(actual, expected)
