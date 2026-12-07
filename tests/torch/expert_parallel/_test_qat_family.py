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
"""A5 comparison of Family-selected QAT against the unmodified strategy path."""

import copy
import json
from typing import Any

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components.quantization.functional.base_gmm_func import _GroupedLinearFunction
from hyper_parallel.components.quantization.functional.strategy_factory import build_low_precision_strategy
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.trainer.config.resolver import replace_override_path
from tests.common.grouped_experts_family import TinyMoE, family_config, replace_experts
from tests.torch.expert_parallel._test_family_mxfp8_local import CountingMXOps, _device
from tests.common.qat_family import install_family, qat_config


def _run(fake, block_size, weight_format, act_format="mxfp8"):
    """Compare ten local expert training steps against the existing strategy."""
    from hyper_parallel.trainer.config.resolver import resolve_config  # pylint: disable=import-outside-toplevel

    _device()
    torch.manual_seed(971)
    raw = family_config(low_precision_dtype_scheme="experts").to_dict()
    raw["training"]["low_precision"] = {
        "dtype_schemes": {
            "experts": {
                "weight_format": weight_format,
                "act_format": act_format,
                "is_fake_quantize": fake,
                "block_size": block_size,
            },
        },
    }
    config = resolve_config(raw)
    model = TinyMoE(dtype=torch.bfloat16).to("npu")
    install_family(model, config)
    expert = model.mlp.experts
    actual_weights = (expert.gate_up_proj, expert.down_proj)
    reference_weights = nn.ParameterList([
        nn.Parameter(p.detach().clone()) for p in actual_weights
    ])
    policy = config.training.low_precision.resolve_dtype_scheme("experts")
    strategy = build_low_precision_strategy(policy, tile_shapes=tuple(tuple(p.shape) for p in reference_weights))
    assert type(expert.grouped_linear) is type(strategy)
    calls = []
    original = expert.grouped_linear.grouped_matmul

    def observed(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record actual strategy dispatch without replacing the device operation."""
        calls.append(kwargs["layout"])
        return original(*args, **kwargs)

    expert.grouped_linear.grouped_matmul = observed
    optimizer = torch.optim.SGD(expert.parameters(), lr=0.01)
    reference_optimizer = torch.optim.SGD(reference_weights.parameters(), lr=0.01)
    groups = torch.tensor([16, 0, 16, 32], device="npu", dtype=torch.int64)
    inputs = torch.randn(64, 128, device="npu", dtype=torch.bfloat16)
    initial = [p.detach().clone() for p in actual_weights]
    losses = []
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        actual_input = inputs.detach().clone().requires_grad_()
        expected_input = inputs.detach().clone().requires_grad_()
        actual = expert.forward_expert_major(actual_input, groups)
        projected = _GroupedLinearFunction.apply(expected_input, reference_weights[0], groups, strategy, 1)
        gate, up = projected.chunk(2, -1)
        expected = _GroupedLinearFunction.apply(F.silu(gate) * up, reference_weights[1], groups, strategy, 1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        loss = actual.float().square().sum()
        expected_loss = expected.float().square().sum()
        loss.backward()
        expected_loss.backward()
        torch.testing.assert_close(actual_input.grad, expected_input.grad, rtol=0, atol=0)
        for actual_weight, expected_weight in zip(actual_weights, reference_weights):
            torch.testing.assert_close(actual_weight.grad, expected_weight.grad, rtol=0, atol=0)
        optimizer.step()
        reference_optimizer.step()
        for actual_weight, expected_weight in zip(actual_weights, reference_weights):
            torch.testing.assert_close(actual_weight, expected_weight, rtol=0, atol=0)
        assert torch.isfinite(loss)
        losses.append(loss.item())
    assert all(not torch.equal(a, b) for a, b in zip(initial, actual_weights))
    assert {"NN", "NT", "TN"}.issubset(calls)
    print(json.dumps({"fake": fake, "block_size": block_size, "weight_format": weight_format,
                      "strategy": type(strategy).__name__, "steps": 10, "gmm_calls": len(calls),
                      "losses": losses, "reference": "exact outputs, input/weight gradients and updates"}), flush=True)


@pytest.mark.parametrize("fake,block_size,weight_format,act_format", [
    (False, 32, "mxfp8", "mxfp8"),
    (False, 32, "mxfp4", "mxfp8"),
    (True, 32, "mxfp4", "mxfp8"),
    (False, 32, "hif8", "hif8"),
])
def test_qat_family(fake: bool, block_size: int, weight_format: str, act_format: str) -> None:
    """Compare identical groups and reduction order through both real device paths.

    Args:
        fake: Select fake rather than native quantization.
        block_size: Number of elements sharing a quantization scale.
        weight_format: Weight format selected by the catalog entry.
        act_format: Activation format selected by the catalog entry.
    """
    _run(fake, block_size, weight_format, act_format)


@pytest.mark.parametrize(
    "scheme_name,scheme_cfg",
    [
        ("w8a8", {"weight_format": "mxfp8", "act_format": "mxfp8"}),
        ("w4a8", {"weight_format": "mxfp4", "act_format": "mxfp8", "is_fake_quantize": False}),
        ("fake_w4a8", {"weight_format": "mxfp4", "act_format": "mxfp8", "is_fake_quantize": True}),
        ("hif8", {"weight_format": "hif8", "act_format": "hif8"}),
    ],
)
def test_family_meta_init_and_loaded_weights(scheme_name: str, scheme_cfg: dict) -> None:
    """Verify unified ModuleFamily replacement under meta random-init and loaded-weight flows on A5."""
    from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext  # pylint: disable=import-outside-toplevel
    from hyper_parallel.models._transformers.model_builder import (  # pylint: disable=import-outside-toplevel
        apply_model_infrastructure, instantiate_infrastructure,
    )
    from hyper_parallel.trainer.config.parallelism import (  # pylint: disable=import-outside-toplevel
        normalize_distributed_setup_overrides,
    )
    from hyper_parallel.trainer.config.resolver import resolve_config  # pylint: disable=import-outside-toplevel

    device, _ = _device()
    raw = family_config(low_precision_dtype_scheme="experts").to_dict()
    raw["training"]["low_precision"] = {"dtype_schemes": {"experts": scheme_cfg}}
    cfg = resolve_config(raw)

    # Flow 1: meta construction -> ModuleFamily replacement -> materialize -> random init -> train
    with torch.device("meta"):
        meta_model = TinyMoE(device="meta", dtype=torch.bfloat16)
        meta_model.config.initializer_range = 0.025
    mesh = MeshContext()
    setup = DistributedSetup(mesh_context=mesh, low_precision_config=cfg.training.low_precision)
    normalize_distributed_setup_overrides(setup, cfg)
    planner, fsdp_mgr = instantiate_infrastructure(setup, device)
    meta_model = apply_model_infrastructure(
        meta_model, mesh=mesh, sharding_planner=planner, fsdp2_manager=fsdp_mgr,
        distributed_setup=setup, device=device, is_meta_device=True, load_base_model=False,
    )
    meta_expert = meta_model.mlp.experts
    assert not meta_expert.gate_up_proj.is_meta
    assert torch.isfinite(meta_expert.gate_up_proj).all() and meta_expert.gate_up_proj.abs().sum() > 0
    opt1 = torch.optim.SGD(meta_expert.parameters(), lr=0.01)
    x1 = torch.randn(32, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    idx1 = torch.tensor([[i % 4, (i + 1) % 4] for i in range(32)], device=device)
    w1 = torch.full((32, 2), 0.5, device=device, dtype=torch.bfloat16)
    loss1 = meta_expert(x1, idx1, w1).float().square().mean()
    loss1.backward()
    assert torch.isfinite(loss1) and torch.isfinite(x1.grad).all()
    opt1.step()

    # Flow 2: loaded weights -> ModuleFamily replacement -> train & save/load resume without resetting weights
    loaded = TinyMoE(dtype=torch.bfloat16).to(device)
    saved_gate_up = loaded.mlp.experts.gate_up_proj.detach().clone()
    loaded = apply_model_infrastructure(
        loaded, mesh=mesh, sharding_planner=planner, fsdp2_manager=fsdp_mgr,
        distributed_setup=setup, device=device, load_base_model=True,
    )
    loaded_expert = loaded.mlp.experts
    torch.testing.assert_close(loaded_expert.gate_up_proj, saved_gate_up, rtol=0, atol=0)
    x2 = torch.randn(32, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    loss2 = loaded_expert(x2, idx1, w1).float().square().mean()
    loss2.backward()
    assert torch.isfinite(loss2) and torch.isfinite(x2.grad).all()
    ckpt = copy.deepcopy(loaded_expert.state_dict())
    resumed = TinyMoE(dtype=torch.bfloat16).to(device)
    resumed = apply_model_infrastructure(
        resumed, mesh=mesh, sharding_planner=planner, fsdp2_manager=fsdp_mgr,
        distributed_setup=setup, device=device, load_base_model=True,
    )
    resumed.mlp.experts.load_state_dict(ckpt)
    torch.testing.assert_close(resumed.mlp.experts(x2.detach(), idx1, w1),
                               loaded_expert(x2.detach(), idx1, w1), rtol=0, atol=0)
    print(json.dumps({"family_scheme": scheme_name, "meta_loss": round(loss1.item(), 6),
                      "loaded_loss": round(loss2.item(), 6)}), flush=True)


def test_scheme_fused_mxfp8() -> None:
    """The named W8 scheme and fusion flag preserve the existing routed fused path."""
    _, backend = _device()
    torch.manual_seed(793)
    model = TinyMoE(dtype=torch.bfloat16).to("npu")
    reference = copy.deepcopy(model)
    config = qat_config(weight_format="mxfp8")
    config.plan_overrides[0] = replace_override_path(
        config.plan_overrides[0], ["replace", "implementation", "fused"], True, path="plan_overrides[0]")
    install_family(model, config)
    replace_experts(reference, family_config(use_mxfp8=True, use_fused_mxfp8=True))
    ops = CountingMXOps(backend)
    model.mlp.experts.quantizer = MXFP8Quantizer(npu_ops=ops)
    indices = torch.tensor([[i % 4, (i + 1) % 4] for i in range(64)], device="npu")
    scores = torch.tensor([[.25, .75]] * 64, device="npu", dtype=torch.bfloat16)
    for current in (model, reference):
        current.mlp.gate.indices, current.mlp.gate.scores = indices, scores
    inputs = torch.randn(1, 64, 128, device="npu", dtype=torch.bfloat16)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    initial = model.mlp.experts.gate_up_proj.detach().clone()
    losses = []
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        actual_input = inputs.detach().clone().requires_grad_()
        expected_input = inputs.detach().clone().requires_grad_()
        output, expected = model(actual_input), reference(expected_input)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        loss, reference_loss = output.float().square().sum(), expected.float().square().sum()
        loss.backward()
        reference_loss.backward()
        torch.testing.assert_close(actual_input.grad, expected_input.grad, rtol=0, atol=0)
        for weight, expected_weight in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(weight.grad, expected_weight.grad, rtol=0, atol=0)
        optimizer.step()
        reference_optimizer.step()
        for weight, expected_weight in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(weight, expected_weight, rtol=0, atol=0)
        assert torch.isfinite(loss)
        losses.append(loss.item())
    assert not torch.equal(initial, model.mlp.experts.gate_up_proj)
    assert ops.fused_forward == ops.fused_backward == 10
    assert len(ops.calls) == 60
    print(json.dumps({"scheme_fused_mxfp8": True, "steps": 10, "fusion_calls": [10, 10],
                      "gmm_calls": len(ops.calls), "losses": losses,
                      "reference": "exact outputs, input/weight gradients and updates"}), flush=True)
