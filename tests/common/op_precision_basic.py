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
"""Independent precision fixtures for basic operators."""

from __future__ import annotations

import torch

from hyper_parallel.components import ops as operators
from tests.common.op_precision import PrecisionCase
from tests.common.op_precision_inputs import Inputs


def _rms(x, weight, eps=1e-5):
    values = x.double() if x.dtype == torch.float64 else x.float()
    denominator = values.norm(dim=-1, keepdim=True).square() / x.shape[-1] + eps
    return (values / denominator.sqrt() * weight.to(values.dtype)).to(x.dtype)


def _swiglu(x, dim=-1):
    gate, up = torch.tensor_split(x, 2, dim=dim)
    values = gate.double() if gate.dtype == torch.float64 else gate.float()
    return (values * values.sigmoid()).to(gate.dtype) * up


def _clamped(x, up, limit):
    gate, up = x.float(), up.float()
    if limit > 0:
        gate, up = gate.clamp(max=limit), up.clamp(min=-limit, max=limit)
    return gate * gate.sigmoid() * up


def _rope(x, cos, sin):
    width = cos.shape[-1]
    half = width // 2
    first, second = x[..., :half], x[..., half:width]
    rotated = torch.cat((first * cos[..., :half] - second * sin[..., :half],
                         second * cos[..., half:] + first * sin[..., half:]), dim=-1)
    return torch.cat((rotated, x[..., width:]), dim=-1)


def _interleaved(x, key, cos, sin, *, unsqueeze_dim=1):
    """Independently rotate adjacent query and key pairs with a preserved tail."""
    width = cos.shape[-1]
    if cos.ndim == 2:
        cos, sin = cos[None], sin[None]
    cosine, sine = cos[..., :width // 2].unsqueeze(unsqueeze_dim), sin[..., :width // 2].unsqueeze(unsqueeze_dim)
    results = []
    for tensor in (x, key):
        real, imaginary = tensor[..., :width:2], tensor[..., 1:width:2]
        results.append(torch.cat((real * cosine - imaginary * sine, imaginary * cosine + real * sine,
                                  tensor[..., width:]), dim=-1))
    return tuple(results)


def _mhc(x, residual, h_post, h_res, num_stream):
    """Mix residual streams with shared promoted inputs for independent VJP checks."""
    # Share promoted leaves across stream formulas so their VJPs accumulate before
    # restoring the input dtype, rather than rounding each stream gradient separately.
    values = x.to(torch.promote_types(x.dtype, h_post.dtype))
    streams = residual.to(torch.promote_types(residual.dtype, h_res.dtype)).unflatten(-1, (num_stream, x.shape[-1]))
    outputs = [
        h_post[..., target, None] * values
        + sum(h_res[..., source, target, None] * streams[..., source, :] for source in range(num_stream))
        for target in range(num_stream)
    ]
    return torch.cat(outputs, dim=-1).to(x.dtype)


def _sinkhorn(x, sinkhorn_iters=20, eps=1e-6):
    weights = (x - x.amax(-1, keepdim=True)).exp()
    value = weights / weights.sum(-1, keepdim=True) + eps
    for iteration in range(sinkhorn_iters):
        if iteration:
            value = value / (value.sum(-1, keepdim=True) + eps)
        value = value / (value.sum(-2, keepdim=True) + eps)
    return value


def _interleaved_single(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, unsqueeze_dim: int = 1,
) -> torch.Tensor:
    """Reuse the independent rotation oracle for its first branch."""
    return _interleaved(x, x, cos, sin, unsqueeze_dim=unsqueeze_dim)[0]


def pointwise_cases(dtype: torch.dtype, hardware: bool = False) -> list[PrecisionCase]:
    """Cover normalization, activations, both RoPE layouts and mHC mixing."""
    inputs = Inputs(dtype)
    cases = []
    for variant, operation in (("standard", operators.rms_norm), ("fp32_affine", operators.rms_norm_fp32_affine)):
        for name, magnitude in (("regular", 1.0), ("near_zero", 1e-5), ("zero", 0.0)):
            cases.append(PrecisionCase("rms_norm", variant, name, operation, _rms,
                                       (inputs.tensor(2, 5, 128, scale=magnitude),
                                        inputs.tensor(128, dtype=torch.float32 if variant == "fp32_affine" else dtype)),
                                       {"eps": 1e-6}, dtype))
    cases.append(PrecisionCase("swiglu", "standard", "last_dim", operators.swiglu, _swiglu,
                               (inputs.tensor(2, 5, 128, scale=2.0),), precision_dtype=dtype))
    cases.append(PrecisionCase("swiglu", "standard", "nonlast_dim", operators.swiglu, _swiglu,
                               (inputs.tensor(2, 128, 5),), {"dim": 1}, dtype))
    cases.append(PrecisionCase("swiglu", "standard", "saturated_gate", operators.swiglu, _swiglu,
                               (inputs.tensor(2, 5, 128, scale=12.0),), precision_dtype=dtype))
    for limit in (0.0, 1.25):
        cases.append(PrecisionCase("swiglu", "clamped_fp32", f"limit_{limit}", operators.swiglu_clamped, _clamped,
                                   (inputs.tensor(2, 5, 64, scale=3.0), inputs.tensor(2, 5, 64, scale=3.0), limit),
                                   precision_dtype=dtype))
    angles = inputs.tensor(1, 5, 16, grad=False, scale=1.0).repeat(1, 1, 2)
    cos, sin = angles.cos(), angles.sin()
    query, key = inputs.tensor(2, 4, 5, 64), inputs.tensor(2, 2, 5, 64)
    cases.append(PrecisionCase("rope", "half", "partial_tail", operators.rope, _rope,
                               (query, cos[:, None], sin[:, None]), precision_dtype=dtype))
    cases.append(PrecisionCase("rope", "interleaved", "partial_tail", operators.rope_interleaved, _interleaved,
                               (query, key, cos, sin), precision_dtype=dtype))
    for name, frequencies in (("full_rotation", 64), ("identity", 0)):
        angles = inputs.tensor(1, 5, frequencies // 2, grad=False, scale=1.0).repeat(1, 1, 2)
        cases.append(PrecisionCase("rope", "half", name, operators.rope, _rope,
                                   (query, angles.cos()[:, None], angles.sin()[:, None]), precision_dtype=dtype))
        cases.append(PrecisionCase("rope", "interleaved", name, operators.rope_interleaved, _interleaved,
                                   (query, key, angles.cos(), angles.sin()), precision_dtype=dtype))
    cases.append(PrecisionCase("rope", "interleaved", "sequence_first_partial", operators.rope_interleaved,
                               _interleaved, (query.transpose(1, 2), key.transpose(1, 2), cos, sin),
                               {"unsqueeze_dim": 2}, dtype))
    for name, width, axis in (("partial_tail", 32, 1), ("full_rotation", 64, 1),
                              ("identity", 0, 1), ("sequence_first_partial", 32, 2)):
        angles = inputs.tensor(1, 5, width // 2, grad=False).repeat(1, 1, 2)
        states = query if axis == 1 else query.transpose(1, 2)
        cases.append(PrecisionCase("rope", "interleaved_single", name, operators.rope_interleaved_single,
                                   _interleaved_single, (states, angles.cos(), angles.sin()),
                                   {"unsqueeze_dim": axis}, dtype))
    # Omni post requires a per-stream hidden width of at least 384.
    post_width = 512 if hardware else 128
    cases.append(PrecisionCase("mhc_post", "standard", "fp32_coefficients", operators.mhc_post, _mhc,
                               (inputs.tensor(2, 5, post_width), inputs.tensor(2, 5, 4 * post_width),
                                inputs.tensor(2, 5, 4, dtype=torch.float32),
                                inputs.tensor(2, 5, 4, 4, dtype=torch.float32), 4), precision_dtype=dtype))
    cases.append(PrecisionCase("sinkhorn", "standard", "twenty_iterations", operators.sinkhorn, _sinkhorn,
                               (inputs.tensor(2, 5, 4, 4, dtype=torch.float32),), precision_dtype=torch.float32))
    return cases


def _situ(gate, up, beta=1.0, linear_beta=None):
    gate32, up32 = gate.float(), up.float()
    if linear_beta is not None and linear_beta > 0:
        up32 = torch.tanh(up32 / linear_beta) * linear_beta
    return (torch.tanh(gate32 / beta) * beta * gate32.sigmoid() * up32).to(gate.dtype)


def _packed_situ(packed, beta=1.0, linear_beta=None):
    width = packed.shape[-1] // 2
    return _situ(packed[..., :width], packed[..., width:], beta, linear_beta)


def _block_residuals(prefix, history, projection, norm_weight, *, norm_eps):
    values = torch.cat((history, prefix[:, None]), dim=1)
    states = values.float()
    denominator = (states.square().sum(-1, keepdim=True) / states.shape[-1] + norm_eps).sqrt()
    scores = ((states / denominator) * norm_weight.float() * projection.float().reshape(-1)).sum(-1)
    return (scores.softmax(-1)[..., None] * states).sum(1).to(values.dtype)


def _gated_residual(x, w_down, w_up, w_gate=None, *, channels=4, gamma=None, eps=1e-6):
    """Compute the FP32 reference for residual mixing and optional injection weights."""
    width = x.shape[-1] // channels
    branches = x.float().reshape(*x.shape[:-1], channels, width)
    rms = (branches.square().sum(-1, keepdim=True) / width + eps).sqrt()
    flat = (branches / rms).flatten(-2)
    if gamma is not None:
        flat = flat * (gamma.float() + 1)
    down = (flat @ w_down.float().T) / channels
    gates = ((down * down.sigmoid()) @ w_up.float().T).sigmoid()
    mixed = (gates * flat).reshape_as(branches).sum(-2) / channels
    injection = None if w_gate is None else (2 * ((flat @ w_gate.float().T) / channels).sigmoid()).to(x.dtype)
    return mixed.to(x.dtype), injection


def situ_cases(dtype: torch.dtype, hardware: bool = False) -> list[PrecisionCase]:
    """Cover both gate layouts, noncontiguous inputs, saturation and small derivatives."""
    inputs = Inputs(dtype)
    width = 256 if hardware else 16
    cases = []
    for name, scale, settings in (("saturation", 3.0, {"beta": 4.0, "linear_beta": 25.0}),
                                  ("small", 1e-4, {})):
        packed = inputs.tensor(2, 5, 2 * width, scale=scale).transpose(0, 1)
        cases.append(PrecisionCase("situ", "standard", name, operators.situ, _situ,
                                   packed.chunk(2, dim=-1), settings, dtype))
        cases.append(PrecisionCase("situ", "packed", name, operators.situ_packed, _packed_situ,
                                   (packed,), settings, dtype))
    return cases


def block_residual_cases(dtype: torch.dtype, hardware: bool = False) -> list[PrecisionCase]:
    """Check both projection layouts, mixed precision and empty histories."""
    inputs = Inputs(dtype)
    tokens, width = (64, 2048) if hardware else (8, 16)
    cases = []
    for name, count, shape, parameter_dtype in (("vector", 3, (width,), dtype),
                                                ("row_fp32", 2, (1, width), torch.float32),
                                                ("no_history", 0, (width,), dtype)):
        args = (inputs.tensor(tokens, width), inputs.tensor(tokens, count, width),
                inputs.tensor(*shape, dtype=parameter_dtype), inputs.tensor(width, dtype=parameter_dtype))
        cases.append(PrecisionCase("block_attention_residuals", "standard", name, operators.block_attention_residuals,
                                   _block_residuals, args, {"norm_eps": 1e-6}, dtype))
    return cases


def gated_residual_cases(dtype: torch.dtype, hardware: bool = False) -> list[PrecisionCase]:
    """Check optional normalization and injection parameters with identical quantized inputs."""
    inputs = Inputs(dtype)
    width, rank = (2048, 128) if hardware else (64, 8)
    cases = []
    for inject in (False, True):
        gate = inputs.tensor(4, width, scale=width ** -0.5) if inject else None
        gamma = inputs.tensor(width, dtype=torch.float32, scale=0.01) if inject else None
        args = (inputs.tensor(2, 4, width), inputs.tensor(rank, width, scale=width ** -0.5),
                inputs.tensor(width, rank, scale=rank ** -0.5), gate)
        cases.append(PrecisionCase("gated_residual", "standard", f"inject_{inject}", operators.gated_residual,
                                   _gated_residual, args, {"gamma": gamma}, dtype))
    return cases


def _linear_ce(x, labels, weight, chunk_size=1024, ignore_index=-100):
    """Evaluate the full objective from the log partition and the selected logit."""
    del chunk_size
    logits = (x @ weight.t()).float()
    mask = labels.ne(ignore_index)
    target = labels.masked_fill(~mask, 0).unsqueeze(-1)
    losses = torch.logsumexp(logits, -1) - logits.gather(-1, target).squeeze(-1)
    return losses.masked_fill(~mask, 0).sum()


def chunk_loss_cases(dtype: torch.dtype, hardware: bool = False) -> list[PrecisionCase]:
    """Exercise irregular tails, ignored rows and small gradients with independent labels.

    Args:
        dtype: Floating-point input type.
        hardware: Use larger device cases with tile tails.
    """
    inputs = Inputs(dtype)
    seq, hidden, vocab = (257, 128, 1031) if hardware else (13, 16, 31)
    cases = []
    for name, magnitude in (("tail", 0.2), ("small", 1e-3), ("all_ignored", 0.2)):
        labels = torch.arange(seq * 2).view(2, seq) % vocab
        labels[:, ::3] = -77
        labels[-1, -1] = vocab - 1
        if name == "all_ignored":
            labels.fill_(-77)
        args = (inputs.tensor(2, seq, hidden, scale=magnitude), labels,
                inputs.tensor(vocab, hidden, scale=magnitude))
        cases.append(PrecisionCase("chunked_cross_entropy", "standard", name, operators.chunked_cross_entropy,
                                   _linear_ce, args, {"ignore_index": -77, "chunk_size": seq - 1}, dtype))
    return cases
