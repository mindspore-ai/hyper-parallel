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
"""Opt-in Ascend 950 regression for the interacting V4.1 operator families."""

from copy import deepcopy
import os
from pathlib import Path

import pytest
import torch
import torch_npu

from hyper_parallel.components.ops import ops, sinkhorn
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM
from tests.common.deepseek_v41_pipeline import make_config
from tests.common.op_precision import assert_precision


_BASE = dict.fromkeys((
    "rms_norm", "attention", "dsa_indexer", "dsa_indexer_kl", "deepseek_sparse_attention",
    "mhc_pre", "mhc_post", "sinkhorn", "engram", "moe_router", "rope", "grouped_matmul",
    "moe_token_permute", "moe_token_unpermute",
), "native")
_BASE["swiglu"] = "torch_npu"
_TILE = {"mhc_pre": "split_mixes", "sinkhorn": "standard", "engram": "gate", "swiglu": "clamped_fp32"}


def _model(directory, depth=4):
    """Build the seeded model while retaining declared FP32 parameters."""
    config = make_config(str(directory))
    config.hidden_size = 256
    config.moe_intermediate_size = 128
    config.index_topk = 16
    if depth == 4:
        config.num_hidden_layers = 4
        config.layer_types = config.layer_types[:4]
        config.mlp_layer_types = config.mlp_layer_types[:4]
        config.v41_compress_ratios = [0, 0, 2, 2]
        config.v41_kv_source_layer_ids = [2]
        config.v41_index_source_layer_ids = [2]
        config.v41_candidate_source_layer_id = -1
        config.v41_engram_layer_ids = [1]
        config.num_kv_shared_layers = 0
    assert config.num_hidden_layers == depth
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1697)
        model = DeepseekV41ForCausalLM(config).train()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".position_bias"):
                parameter.zero_()
        for module in model.modules():
            retain = getattr(module, "fp32_parameter_names", ())
            for name, parameter in module.named_parameters(recurse=False):
                if name not in retain:
                    parameter.data = parameter.data.to(torch.bfloat16)
    return model


def _step(model, optimizer, settings, ids):
    """Run one SGD step and capture the expert sets selected by each layer."""
    ops.set_backends(settings)
    routes = []

    def record(module, inputs, result):
        """Compare expert sets independently of top-k output order."""
        del module, inputs
        routes.append(result[2].detach().cpu().sort(dim=-1).values)

    handles = [module.register_forward_hook(record) for module in model.modules()
               if type(module).__name__ in ("DeepseekV41GateModule", "DeepseekV41MegaGateModule")]
    try:
        optimizer.zero_grad(set_to_none=True)
        result = model(input_ids=ids, labels=ids, use_cache=False)
        result.loss.backward()
        optimizer.step()
    finally:
        for handle in handles:
            handle.remove()
    assert len(routes) == model.config.num_hidden_layers
    return result.loss.detach(), result.logits.detach(), torch.stack(routes)


def _compare_step(models, optimizers, ids, step):
    """Compare routing, outputs, gradients and parameters after one paired step."""
    reference = _step(models[0], optimizers[0], _BASE, ids)
    actual = _step(models[1], optimizers[1], _BASE | dict.fromkeys(_TILE, "tile_kernels"), ids)
    for family, variant in _TILE.items():
        assert (family, variant, "tile_kernels") in ops.used_backends()
    torch.testing.assert_close(actual[2], reference[2], rtol=0, atol=0, msg=f"step {step} routes")
    for label, value, target in zip(("loss", "logits"), actual[:2], reference[:2]):
        assert_precision(value, target, dtype=torch.bfloat16, label=f"step {step} {label}")
    expected = dict(models[0].named_parameters())
    for name, parameter in models[1].named_parameters():
        target = expected[name]
        assert (parameter.grad is None) == (target.grad is None), name
        if target.grad is not None:
            assert_precision(parameter.grad, target.grad, dtype=torch.bfloat16, backward=True,
                             label=f"step {step} {name}.grad")
        assert_precision(parameter, target, dtype=torch.bfloat16, label=f"step {step} {name}")


@pytest.mark.parametrize("depth", [4, 40])
def test_ascend_950_v41_training(tmp_path: Path, depth: int) -> None:
    """Compare five deterministic BF16 training steps from identical synthetic weights."""
    api = torch_npu.npu
    api.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    assert api.get_device_name().startswith(("Ascend950", "Ascend910_95"))
    previous = ops.get_backends()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    hf32 = api.matmul.allow_hf32, api.conv.allow_hf32
    try:
        torch.use_deterministic_algorithms(True)
        api.matmul.allow_hf32 = api.conv.allow_hf32 = False
        source = _model(tmp_path, depth)
        models = [deepcopy(source).to("npu") for _ in range(2)]
        optimizers = [torch.optim.SGD(model.parameters(), lr=0.01, foreach=False) for model in models]
        generator = torch.Generator().manual_seed(1697)
        for step in range(5):
            ids = torch.randint(1, 64, (1, 64), generator=generator).to("npu")
            _compare_step(models, optimizers, ids, step)
    finally:
        ops.set_backends(previous)
        api.matmul.allow_hf32, api.conv.allow_hf32 = hf32
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


@pytest.mark.parametrize("count", [10, 64, 2049])
def test_ascend_950_sinkhorn_gradient(count: int) -> None:
    """Catch rounding drift before it can change a later step's expert choices."""
    api = torch_npu.npu
    api.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    assert api.get_device_name().startswith(("Ascend950", "Ascend910_95"))
    generator = torch.Generator().manual_seed(1697)
    logits = torch.randn(count, 4, 4, generator=generator).to("npu").requires_grad_()
    gradient = torch.randn(count, 4, 4, generator=generator).to("npu")
    previous = ops.get_backends()
    try:
        ops.set_backends({"sinkhorn": "native"})
        reference = sinkhorn(logits)
        ops.set_backends({"sinkhorn": "tile_kernels"})
        actual = sinkhorn(logits)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        expected_grad, = torch.autograd.grad(reference, logits, gradient)
        actual_grad, = torch.autograd.grad(actual, logits, gradient)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
    finally:
        ops.set_backends(previous)
