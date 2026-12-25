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
"""Module acceptance: independent formulas, all VJPs, checkpoint state and one SGD step."""

# Torch's builtin linear has no callable signature in the installed pylint stubs.
# pylint: disable=not-callable

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
import logging
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import DefaultDeviceType, checkpoint

from hyper_parallel.components.functional.mhc_post import mhc_post
from hyper_parallel.components.functional.rms_norm import rms_norm
from hyper_parallel.components.functional.rotary_embedding import (
    apply_rotary_pos_emb, apply_rotary_pos_emb_interleave,
    apply_rotary_pos_emb_single, apply_rotary_pos_emb_single_freqs,
)
from hyper_parallel.components.functional.sinkhorn import sinkhorn, sinkhorn_knopps
from hyper_parallel.components.functional.swiglu import swiglu, swiglu_activation
from hyper_parallel.components.modules import AttentionResidual, GatedResidual, MHCPost, PipelinedMhc, MLP
from hyper_parallel.components.modules.common.rms_norm import RMSNormModule, OffsetRMSNormModule
from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import (
    apply_gqa_position,
)
from hyper_parallel.components.modules.attention.multi_latent_attention.multi_latent_attention import apply_mla_rope
from hyper_parallel.components.modules import SharedExpert
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig, GroupedExpertsModule,
)
from hyper_parallel.components.modules.moe.router import MegaGateModule
from hyper_parallel.components.ops import ops
from hyper_parallel.models.deepseek_v41.components.vision_attention import DeepseekV41VisionRMSNorm
from tests.common.op_precision import PrecisionCase, Tolerance, assert_precision
from tests.common.op_precision_basic import _block_residuals, _gated_residual, _situ
from tests.common.op_precision_inputs import Inputs
from tests.common.op_precision_suite import precision_cases


@dataclass(frozen=True)
class ModulePrecisionCase:
    """A real production member and a source-order reference over its checkpoint state."""

    name: str
    module: nn.Module
    reference: Callable[..., Any]
    args: tuple[torch.Tensor, ...]
    variants: tuple[tuple[str, str], ...]
    dtype: torch.dtype
    expert_parameters: tuple[str, ...] = ()


# AscendC stores the GDN chunk matrix in BF16. Cancellation across tokens
# amplifies small differences in the two decay reductions.
# KDA rounds Aqk and U before the final matmul. Allow the measured output
# drift and isolated projection VJP errors, keeping the VJP L2 limit at 1%.
_ASCENDC_BF16_LIMITS = {
    "gdn": {
        "grad.layer.dt_bias": Tolerance(8e-3, 2e-2, 1.6e-2),
        "grad.layer.A_log": Tolerance(8e-3, 2e-2, 1.6e-2),
    },
    "kda": {
        "output.0": Tolerance(2e-3, 1e-2, 6e-3),
        "grad.layer.k_proj.weight": Tolerance(1.6e-2, 2e-2, 1e-2),
        "grad.layer.o_proj.weight": Tolerance(1.6e-2, 2e-2, 1e-2),
    },
}


def _module_limits(case: ModulePrecisionCase, device: str, selections: Mapping[str, str]) -> Mapping[str, Tolerance]:
    """Scope rounding allowances to the measured BF16 NPU variants and backends."""
    if case.dtype != torch.bfloat16 or str(device).partition(":")[0] != "npu":
        return {}
    if case.name in ("dsa_warmup_True", "dsa_warmup_False"):
        limits = {}
        variants = dict(case.variants)
        if (selections.get("deepseek_sparse_attention") == "cann"
                and variants.get("deepseek_sparse_attention") == "absorbed_with_stats"):
            # BF16 sparse attention rounding propagates through both projections and the input VJP.
            # After the relative allowance, isolated errors reach 0.01463. Keep the 1% L2 bound.
            for name in ("layer.linear_qkv.weight", "layer.o_proj.weight", "input.0"):
                limits[f"grad.{name}"] = Tolerance(1.6e-2, 2e-2, 1e-2)
        if (selections.get("dsa_indexer_kl") == "cann"
                and variants.get("dsa_indexer_kl") in ("packed_dense_teacher", "packed_sparse_teacher")):
            # The zero-initialized bias inherits the fused KL gradient's relative error after SGD.
            # A 3.73e-9 difference gives 0.67% L2. Tighten the absolute bound for this tiny update.
            limits["update.layer.indexer.k_norm.bias"] = Tolerance(5e-9, 1e-2, 8e-3)
        return limits
    if ((case.name, "zero_state") not in case.variants
            or selections.get(case.name) != "ascendc"
            or selections.get("causal_conv1d") not in ("native", "ascendc")):
        return {}
    limits = _ASCENDC_BF16_LIMITS.get(case.name, {})
    if case.name == "kda" and selections["causal_conv1d"] == "ascendc":
        # Rounding in both fused VJPs also reaches Q/V and the V convolution.
        # Reuse the projection pointwise bound while keeping the 1% L2 check.
        projection = limits["grad.layer.k_proj.weight"]
        return {**limits, "grad.layer.q_proj.weight": projection, "grad.layer.v_proj.weight": projection,
                "grad.layer.v_conv1d.weight": projection}
    return limits


def _rms(module, x):
    values = x.float()
    normalized = values / (values.square().sum(-1, keepdim=True) / x.shape[-1] + module.eps).sqrt()
    scale = 1 + module.weight.float() if isinstance(module, OffsetRMSNormModule) else module.weight
    return (scale.float() * normalized).to(x.dtype)


def _mlp(module, x):
    gate = F.linear(x, module.gate_proj.weight, module.gate_proj.bias)
    up = F.linear(x, module.up_proj.weight, module.up_proj.bias)
    if module.activation_dtype == "float32":
        gate, up = gate.float(), up.float()
    if module.swiglu_limit > 0:
        gate = gate.clamp(max=module.swiglu_limit)
        up = up.clamp(-module.swiglu_limit, module.swiglu_limit)
    activated = (F.silu(gate) * up).to(x.dtype)
    return F.linear(activated, module.down_proj.weight, module.down_proj.bias)


def _situ_mlp(module, x):
    gate = F.linear(x, module.gate_proj.weight)
    up = F.linear(x, module.up_proj.weight)
    hidden = _situ(gate, up, module.act_fn.beta, module.act_fn.linear_beta)
    return F.linear(hidden, module.down_proj.weight)


def _attention_residual(module, prefix, history):
    result = _block_residuals(prefix.flatten(0, 1), history.flatten(0, 1), module.projection,
                              module.norm_weight, norm_eps=module.eps)
    return result.reshape_as(prefix)


def _gated_mixer(module, x):
    mixed, injection = _gated_residual(x, module.input_mix_weight_down.weight, module.input_mix_weight_up.weight,
                                       module.block_inject_weight.weight, channels=module.hc_count,
                                       gamma=module.hc_norm.weight, eps=module.hc_norm.eps)
    return mixed, x, injection


def _residual_and_situ_cases(dtype: torch.dtype, hardware: bool) -> list[ModulePrecisionCase]:
    """Use complete hidden rows and training-compatible block counts on Ascend."""
    inputs = Inputs(dtype)
    width = 128 if hardware else 8
    config = SimpleNamespace(hidden_size=width, intermediate_size=2 * width, hidden_act="situ",
                             activation_situ_beta=4.0, activation_situ_linear_beta=25.0)
    mlp = MLP(config=config).to(dtype=dtype)
    tokens, hidden = (64, 2048) if hardware else (6, 16)
    attention = AttentionResidual(config=SimpleNamespace(hidden_size=hidden, rms_norm_eps=1e-6))
    nn.init.normal_(attention.projection, std=0.02)
    branch_width, rank = (512, 128) if hardware else (16, 8)
    mixer_config = SimpleNamespace(hidden_size=branch_width, hc_lowrank=rank, hc_count=4)
    mixer = GatedResidual(config=mixer_config).to(dtype=dtype)
    return [
        ModulePrecisionCase("situ_mlp", mlp, _situ_mlp, (inputs.tensor(2, 5, width),), (("situ", "packed"),), dtype),
        ModulePrecisionCase("block_attention_residuals", attention, _attention_residual,
                            (inputs.tensor(2, tokens // 2, hidden), inputs.tensor(2, tokens // 2, 3, hidden)),
                            (("block_attention_residuals", "standard"),), dtype),
        ModulePrecisionCase("gated_residual", mixer, _gated_mixer, (inputs.tensor(2, 4, 4 * branch_width),),
                            (("gated_residual", "standard"),), dtype),
    ]


def _post(module, x, residual, post, combine):
    streams = residual.unflatten(-1, (module.num_stream, x.shape[-1]))
    mixed = torch.einsum("bsij,bsih->bsjh", combine, streams.to(combine.dtype))
    return (mixed + post[..., None] * x[..., None, :]).flatten(2).to(x.dtype)


def _pipelined(module, x):
    """Compute reference mHC routing weights with explicit Sinkhorn iterations."""
    flat = x.flatten(2).float()
    norm = flat / (flat.square().mean(-1, keepdim=True) + module.input_norm.eps).sqrt()
    mixed = F.linear(norm * module.input_norm.weight, module.fn.float())
    count = module.hc_mult
    pre, post, residual = (mixed * torch.cat((module.scale[0].expand(count), module.scale[1].expand(count),
                                            module.scale[2].expand(count * count))) + module.base).split(
                                                (count, count, count * count), -1)
    matrix = residual.unflatten(-1, (count, count))
    matrix = (matrix - matrix.amax(-1, keepdim=True)).exp()
    matrix = matrix / matrix.sum(-1, keepdim=True) + module.hc_eps
    matrix = matrix / (matrix.sum(-2, keepdim=True) + module.hc_eps)
    for _ in range(module.hc_sinkhorn_iters - 1):
        matrix = matrix / (matrix.sum(-1, keepdim=True) + module.hc_eps)
        matrix = matrix / (matrix.sum(-2, keepdim=True) + module.hc_eps)
    return pre.sigmoid() + module.hc_eps, 2 * post.sigmoid(), matrix


def module_precision_cases(dtype: torch.dtype, *, hardware: bool = False) -> list[ModulePrecisionCase]:
    """Build deterministic basic modules without changing the caller's random state."""
    inputs = Inputs(dtype)
    cases = []
    width = 128 if hardware else 8
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7201)
        for offset in (False, True):
            member = (OffsetRMSNormModule if offset else RMSNormModule)(hidden_size=width)
            nn.init.uniform_(member.weight, 0.1, 0.9)
            variant = "fp32_affine" if offset else "standard"
            cases.append(ModulePrecisionCase(f"rms_{offset}", member, _rms,
                                             (inputs.tensor(2, 5, width),), (("rms_norm", variant),), dtype))
        vision = DeepseekV41VisionRMSNorm(width)
        nn.init.uniform_(vision.weight, 0.1, 0.9)
        cases.append(ModulePrecisionCase("vision_rms", vision, _rms, (inputs.tensor(2, 5, width),),
                                         (("rms_norm", "fp32_affine"),), dtype))
        for limit, activation_dtype in ((0.0, "input"), (0.0, "float32"), (0.25, "float32"), (0.25, "input")):
            settings = SimpleNamespace(hidden_size=width, intermediate_size=2 * width, hidden_act="silu", bias=True,
                                       swiglu_limit=limit, activation_dtype=activation_dtype,
                                       num_layers=1, init_method_std=0.1, return_bias_tuple=False)
            member = MLP(config=settings).to(dtype=dtype)
            variant = "clamped_fp32" if activation_dtype == "float32" else "standard"
            cases.append(ModulePrecisionCase(f"mlp_{limit}_{activation_dtype}", member, _mlp,
                                             (inputs.tensor(2, 5, width),), (("swiglu", variant),), dtype))
        for mode in ("before_fc2", "output"):
            for empty in (False, True):
                member = GroupedExpertsModule(config=GroupedExpertsConfig(
                    4, width, 2 * width, routing_weight_mode=mode, num_layers=1, init_method_std=0.1,
                )).to(dtype=dtype)
                ids = torch.tensor([[2, 0], [0, 2], [2, 0]])[:0 if empty else 3]
                cases.append(ModulePrecisionCase(f"experts_{mode}_empty_{empty}", member, _experts,
                                                 (inputs.tensor(ids.shape[0], width), ids,
                                                  inputs.tensor(ids.shape[0], 2, dtype=torch.float32)),
                                                 (("grouped_matmul", "standard"), ("swiglu", "standard"))
                                                 + (("moe_token_permute", "standard"),
                                                    ("moe_token_unpermute", "standard")),
                                                 dtype, ("gate_up_proj", "down_proj")))
        post = MHCPost(config=SimpleNamespace(num_stream=4))
        # Omni post requires a per-stream hidden width of at least 384.
        post_width = 512 if hardware else width
        cases.append(ModulePrecisionCase("mhc_post", post, _post,
                                         (inputs.tensor(2, 5, post_width), inputs.tensor(2, 5, 4 * post_width),
                                          inputs.tensor(2, 5, 4, dtype=torch.float32),
                                          inputs.tensor(2, 5, 4, 4, dtype=torch.float32)),
                                         (("mhc_post", "standard"),), dtype))
        settings = SimpleNamespace(num_stream=4, hidden_size=width, sinkhorn_iters=20, hc_eps=1e-6, norm_eps=1e-6)
        cases.append(ModulePrecisionCase("pipelined_mhc", PipelinedMhc(config=settings), _pipelined,
                                         (inputs.tensor(2, 5, 4, width),), (("sinkhorn", "standard"),), dtype))
        router_width = 256 if hardware else width
        settings = SimpleNamespace(hidden_size=router_width, num_experts=128 if hardware else 6,
                                   top_k=8 if hardware else 2,
                                   scoring_func="sqrtsoftplus", routed_scaling_factor=1.7,
                                   vision_enabled=True, initializer_range=0.1)
        router = MegaGateModule(config=settings).to(dtype=dtype)
        with torch.no_grad():
            router.bias.copy_(torch.linspace(-8, 8, router.num_experts))
            router.bias_vl.copy_(-router.bias)
        cases.append(ModulePrecisionCase("mega_gate", router, _router,
                                         (inputs.tensor(2, 5, router_width), torch.arange(10).reshape(2, 5) % 2 == 0),
                                         (("moe_router", "deepseek_v41"),), dtype))
        for activation_dtype in ("input", "float32"):
            settings = SimpleNamespace(hidden_size=width, intermediate_size=2 * width, bias=True,
                                       swiglu_limit=0.0, activation_dtype=activation_dtype,
                                       num_layers=1, init_method_std=0.1, return_bias_tuple=False)
            member = SharedExpert(config=settings).to(dtype=dtype)
            variant = "clamped_fp32" if activation_dtype == "float32" else "standard"
            cases.append(ModulePrecisionCase(f"shared_{activation_dtype}", member, _shared,
                                             (inputs.tensor(2, 5, width),), (("swiglu", variant),), dtype))
        cases.extend(_residual_and_situ_cases(dtype, hardware))
    return cases


def _experts(module, x, indices, weights, *, activation=None):
    """Evaluate routed experts in token order without permutation or grouped GEMM."""
    flat = x.reshape(-1, x.shape[-1])
    output = flat * 0 + (module.gate_up_proj[:0].sum() + module.down_proj[:0].sum() + weights.sum() * 0)
    for expert in range(module.config.num_experts):
        tokens, slots = torch.where(indices == expert)
        gate, up = F.linear(flat[tokens], module.gate_up_proj[expert]).chunk(2, -1)
        if module.config.swiglu_limit is not None:
            bound = module.config.swiglu_limit
            gate = gate.float().clamp(max=bound)
            up = up.float().clamp(-bound, bound)
        hidden = (activation(gate, up) if activation is not None else F.silu(gate) * up).to(x.dtype)
        probabilities = weights[tokens, slots, None]
        if module.config.routing_weight_mode == "before_fc2":
            hidden = (hidden * probabilities).to(hidden.dtype)
        values = F.linear(hidden, module.down_proj[expert])
        if module.config.routing_weight_mode == "output":
            values = values * probabilities.to(values.dtype)
        output = output.index_add(0, tokens, values)
    return output.reshape_as(x)


def _router(module, x, image_mask):
    logits = F.linear(x.reshape(-1, x.shape[-1]).float(), module.weight.float())
    scores = torch.logaddexp(logits, torch.zeros_like(logits)).sqrt()
    bias = torch.where(image_mask.reshape(-1, 1), module.bias_vl, module.bias)
    indices = (scores + bias).topk(module.top_k, sorted=False).indices
    weights = scores.gather(-1, indices)
    return logits, weights / (weights.sum(-1, keepdim=True) + 1e-20) * module.routed_scaling_factor, indices


def _shared(module, x):
    """Evaluate the shared expert with explicit bias and activation handling."""
    fc1, bias = module.linear_fc1(x)
    if bias is not None:
        fc1 = fc1 + bias
    gate, up = fc1.chunk(2, -1)
    if module.activation_dtype == "float32":
        gate, up = gate.float(), up.float()
    if module.swiglu_limit > 0:
        gate, up = gate.clamp(max=module.swiglu_limit), up.clamp(-module.swiglu_limit, module.swiglu_limit)
    result, bias = module.linear_fc2((F.silu(gate) * up).to(x.dtype))
    return result if bias is None else result + bias


def _flatten(outputs):
    return tuple(outputs) if isinstance(outputs, (tuple, list)) else (outputs,)


@contextmanager
def _checkpoint_device(device_type):
    """Keep CPU checkpoint recomputation independent of accelerator defaults."""
    previous = DefaultDeviceType.get_device_type()
    DefaultDeviceType.set_device_type(device_type)
    try:
        yield
    finally:
        DefaultDeviceType.set_device_type(previous)


def _evaluate(case, module, args, reference, recompute):
    """Collect outputs and gradients while checking input and state preservation."""
    run_args = tuple(arg.detach().clone().requires_grad_(arg.requires_grad) for arg in args)
    saved_args = tuple(arg.detach().clone() for arg in run_args)
    parameters = dict(module.named_parameters())
    saved = {name: value.detach().clone() for name, value in module.state_dict().items()}
    operation = (lambda *values: case.reference(module, *values)) if reference else module
    with _checkpoint_device(run_args[0].device.type):
        outputs = _flatten(checkpoint(operation, *run_args, use_reentrant=False) if recompute else operation(*run_args))
        generator = torch.Generator().manual_seed(9203)
        upstream = [torch.randn(output.shape, generator=generator).to(output.device) for output in outputs
                    if output.is_floating_point() and output.requires_grad]
        terms = [output.float().mul(gradient).sum() for output, gradient in zip(
            (value for value in outputs if value.is_floating_point() and value.requires_grad), upstream)]
        sum(terms).backward()
        for name, value in module.state_dict().items():
            torch.testing.assert_close(value, saved[name], rtol=0, atol=0)
        for value, original in zip(run_args, saved_args):
            torch.testing.assert_close(value, original, rtol=0, atol=0)
        gradients = {name: parameter.grad for name, parameter in parameters.items()}
        gradients.update({f"input.{index}": value.grad for index, value in enumerate(run_args) if value.requires_grad})
        if parameters:
            torch.optim.SGD(parameters.values(), lr=0.03125, foreach=False, fused=False).step()
        return outputs, gradients, dict(module.state_dict())


def _copy_member(module: nn.Module) -> nn.Module:
    # Family provenance contains immutable mapping proxies; share metadata, never tensor state.
    metadata = [getattr(child, "_hp_family_build_info", None) for child in module.modules()]
    return deepcopy(module, {id(value): value for value in metadata if value is not None})


def check_module_case(
    case: ModulePrecisionCase, *, selections: Mapping[str, str] | None = None, device: str = "cpu",
    recompute: bool = False, compile_module: bool = False, expected_backends: Mapping[str, str] | None = None,
) -> None:
    """Check outputs, every input/parameter VJP, unused experts, one update and state reload.

    Native runs compare to source-order formulas. Fused runs compare to same-device
    native. Backend configuration stays unchanged through backward and is always restored.
    expected_backends supplies concrete hits for omitted or auto selections.
    """
    previous = ops.get_backends()
    native = {family: "native" for family, _ in case.variants}
    selections = native if selections is None else dict(selections)
    expected_module = _copy_member(case.module).to(device)
    actual_module = _copy_member(case.module).to(device)
    args = tuple(arg.to(device) for arg in case.args)
    try:
        ops.set_backends(native)
        expected = _evaluate(case, expected_module, args, selections == native, False)
        ops.set_backends(selections)
        if recompute:
            # Validate optional kernels before checkpoint installs saved-tensor hooks.
            _evaluate(case, _copy_member(case.module).to(device), args, False, False)
            ops.set_backends(selections)
        target = torch.compile(actual_module, backend="aot_eager") if compile_module else actual_module
        actual = _evaluate(case, target, args, False, recompute)
        used = ops.used_backends()
        logging.getLogger(__name__).info("%s: selections=%s, used=%s", case.name, selections, used)
        for family, variant in case.variants:
            required = (family, variant, (expected_backends or selections).get(family, "native"))
            if required not in used:
                raise AssertionError(f"{case.name}: used={used}, expected={required}")
        limits = _module_limits(case, device, expected_backends or selections)
        if len(actual[0]) != len(expected[0]):
            raise AssertionError(f"{case.name}: outputs={len(actual[0])}, expected={len(expected[0])}")
        for index, (value, reference) in enumerate(zip(actual[0], expected[0])):
            if value.requires_grad != reference.requires_grad:
                raise AssertionError(f"{case.name}: requires_grad={value.requires_grad}, "
                                     f"expected={reference.requires_grad}")
            assert_precision(value, reference, dtype=case.dtype, label=f"{case.name}/output.{index}",
                             tolerance=limits.get(f"output.{index}"))
        for name, reference in expected[1].items():
            actual_name = f"_orig_mod.{name}" if compile_module and not name.startswith("input.") else name
            value = actual[1][actual_name]
            if (value is None) != (reference is None):
                raise AssertionError(f"{case.name}/{name}: actual={value}, expected={reference}")
            if value is not None:
                assert_precision(value, reference, dtype=case.dtype, backward=True, label=f"{case.name}/{name}",
                                 tolerance=limits.get(f"grad.{name}"))
                if name in case.expert_parameters:
                    for expert, (left, right) in enumerate(zip(value, reference)):
                        assert_precision(left, right, dtype=case.dtype, backward=True, label=f"{name}/expert.{expert}")
        state = {name.removeprefix("_orig_mod."): value for name, value in actual[2].items()}
        for name, value in state.items():
            assert_precision(value, expected[2][name], dtype=case.dtype, label=f"{case.name}/update/{name}",
                             tolerance=limits.get(f"update.{name}"))
        restored = _copy_member(case.module).to(device)
        restored.load_state_dict(state, strict=True)
        for value, reference in zip(_flatten(restored(*args)), _flatten(actual_module(*args))):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
    finally:
        ops.set_backends(previous)


def _position_call(x, cos, sin, *, helper, interleaved):
    return helper(x, (cos, sin), interleaved=interleaved)


def _position_reference(x, cos, sin, *, interleaved):
    """Apply reference rotary position mixing to the rotated prefix."""
    width = cos.shape[-1]
    if not width:
        return x
    prefix, tail = x[..., :width], x[..., width:]
    if interleaved:
        even, odd = prefix[..., ::2], prefix[..., 1::2]
        cosine, sine = cos[..., :width // 2].unsqueeze(2), sin[..., :width // 2].unsqueeze(2)
        result = torch.cat((even * cosine - odd * sine, odd * cosine + even * sine), -1)
    else:
        left, right = prefix.chunk(2, -1)
        result = prefix * cos.unsqueeze(2) + torch.cat((-right, left), -1) * sin.unsqueeze(2)
    return torch.cat((result, tail), -1)


def position_precision_cases(dtype: torch.dtype) -> list[PrecisionCase]:
    """Exercise actual GQA/MLA position adapters, including partial and identity rotations."""
    inputs = Inputs(dtype)
    result = []
    for helper in (apply_gqa_position, apply_mla_rope):
        for interleaved in (False, True):
            for width in (0, 64, 128):
                angles = inputs.tensor(1, 5, width // 2, grad=False).repeat(1, 1, 2)
                operation = partial(_position_call, helper=helper, interleaved=interleaved)
                reference = partial(_position_reference, interleaved=interleaved)
                result.append(PrecisionCase(
                    "rope", "interleaved_single" if interleaved else "half", f"{helper.__name__}_{interleaved}_{width}",
                    operation, reference, (inputs.tensor(2, 5, 3, 128), angles.cos(), angles.sin()),
                    precision_dtype=dtype,
                ))
    return result


def _clamped_activation(gate, up, limit):
    return swiglu_activation(gate, up, limit=limit, activation_dtype="float32")


def _legacy_rope_reference(x, cos, sin, *, interleaved=False):
    """Rotate the active prefix independently while preserving the unrotated tail."""
    width = cos.shape[-1]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    while cos.ndim < x.ndim:
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    prefix = x[..., :width]
    if interleaved:
        even, odd = prefix[..., ::2], prefix[..., 1::2]
        rotated = torch.stack((-odd, even), -1).flatten(-2)
    else:
        first, second = prefix.chunk(2, -1)
        rotated = torch.cat((-second, first), -1)
    return torch.cat((prefix * cos + rotated * sin, x[..., width:]), -1)


def _half_pair_reference(query, key, cos, sin, *, unsqueeze_dim=1):
    if cos.ndim == 2:
        cos, sin = cos[None], sin[None]
    return tuple(_legacy_rope_reference(x, cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim))
                 for x in (query, key))


def _frequency_reference(x, frequencies, rotary_interleaved=False):
    return _legacy_rope_reference(x, frequencies.cos(), frequencies.sin(), interleaved=rotary_interleaved)


def functional_precision_cases(dtype: torch.dtype, *, hardware: bool = False) -> list[PrecisionCase]:
    """Cover compatibility entry points with independent formulas and concrete dispatch checks."""
    entries = {
        "rms_norm": (("standard", rms_norm),),
        "swiglu": (("standard", swiglu), ("clamped_fp32", _clamped_activation)),
        "mhc_post": (("standard", mhc_post),),
        "sinkhorn": (("standard", sinkhorn), ("standard", sinkhorn_knopps)),
        "rope": (("interleaved", apply_rotary_pos_emb_interleave),),
    }
    result = []
    for family, functions in entries.items():
        for case in precision_cases(family, dtype, hardware=hardware):
            for variant, operation in functions:
                if case.variant == variant:
                    result.append(replace(case, name=f"{operation.__name__}_{case.name}", operation=operation))
    inputs = Inputs(dtype)
    for width in (0, 64, 128):
        query, key = inputs.tensor(2, 3, 5, 128), inputs.tensor(2, 1, 5, 128)
        angles = inputs.tensor(1, 5, width, grad=False)
        result.append(PrecisionCase(
            "rope", "half", f"half_pair_{width}", apply_rotary_pos_emb, _half_pair_reference,
            (query, key, angles.cos(), angles.sin()), precision_dtype=dtype,
        ))
        for interleaved in (False, True):
            for fused in (False, True):
                states = inputs.tensor(5, 2, 3, 128)
                frequencies = inputs.tensor(5, 2, width, grad=False)
                result.append(PrecisionCase(
                    "rope", "half", f"legacy_single_{width}_{interleaved}_{fused}",
                    apply_rotary_pos_emb_single, _single_reference,
                    (states, frequencies.cos(), frequencies.sin()),
                    {"rotary_interleaved": interleaved, "use_fused_rotary_pos_emb": fused}, dtype,
                ))
            result.append(PrecisionCase(
                "rope", "half", f"legacy_freqs_{width}_{interleaved}",
                apply_rotary_pos_emb_single_freqs, _frequency_reference, (states, frequencies),
                {"rotary_interleaved": interleaved}, dtype,
            ))
    return result


def _single_reference(x, cos, sin, rotary_interleaved=False, use_fused_rotary_pos_emb=False):
    del use_fused_rotary_pos_emb
    return _legacy_rope_reference(x, cos, sin, interleaved=rotary_interleaved)
