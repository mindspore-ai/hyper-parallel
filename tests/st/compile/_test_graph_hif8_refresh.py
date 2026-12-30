# Copyright 2027 Huawei Technologies Co., Ltd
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
"""Check HiF8 graph refresh with real Gloo scale reductions and packed gathers."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import fx, nn

from hyper_parallel.compile import mxfp8
from hyper_parallel.components.modules.linear import LowPrecisionLinear
from hyper_parallel.components.quantization.functional.hifloat8_linear_func import (
    HiFloat8LinearStrategy,
)
from hyper_parallel.components.quantization.quantizers.hifloat8 import (
    INPUT_WEIGHT_FORMAT_MAX,
    HiFloat8Quantizer,
)


def _dynamic_quant(value, *, dst_type_max, quant_mode):
    """Expose the shared maximum and make stale data on an unchanged rank observable."""
    assert quant_mode == "pertensor", f"Expected pertensor, got {quant_mode}"
    maximum = value.abs().amax().float().reshape(1)
    return (value.float() * dst_type_max / maximum).round().to(torch.int8), maximum


def _lower_weights():
    ops = SimpleNamespace(dynamic_quant=_dynamic_quant)
    quantizer = HiFloat8Quantizer(fp8_max=INPUT_WEIGHT_FORMAT_MAX, npu_ops=ops)
    strategy = HiFloat8LinearStrategy(weight_quantizer=quantizer)
    model = nn.ModuleDict({key: LowPrecisionLinear(4, 4, bias=False, strategy=strategy) for key in ("a", "b")})
    weights = mxfp8.GraphMXFP8Weights(model.bfloat16())
    graph = fx.Graph()
    args = [graph.placeholder(key) for key in model]
    outputs = []
    for (name, param), arg in zip(model.named_parameters(), args):
        param.set_(torch.ones((2, 4), dtype=torch.bfloat16))
        gather = graph.call_function(torch.ops._c10d_functional.all_gather_into_tensor,
                                     (arg, 2, dist.group.WORLD.group_name))
        gather.meta.update(param_name=name, comm_type="fsdp_all_gather")
        wait = graph.call_function(torch.ops._c10d_functional.wait_tensor, (gather,))
        outputs.append(graph.call_function(_dynamic_quant, (wait,),
                                           {"quant_mode": "pertensor", "dst_type_max": quantizer.fp8_max}))
    graph.output(tuple(outputs))
    gm = fx.GraphModule(model, graph)
    with patch.object(mxfp8, "_HIF8", str(_dynamic_quant)):
        weights.lower(gm, model, [name for name, _ in model.named_parameters()])
    return model, weights, gm


def _check_refresh(update_b: bool) -> None:
    model, weights, gm = _lower_weights()
    if dist.get_rank() == 0:
        model["a"].weight.fill_(5)
    elif update_b:
        model["b"].weight.fill_(9)
    weights.refresh()
    (data_a, scale_a), (data_b, scale_b) = gm(*model.parameters())
    torch.testing.assert_close(scale_a, torch.tensor([5.0]))
    torch.testing.assert_close(scale_b, torch.tensor([9.0 if update_b else 1.0]))
    # Each rank contributes two rows. The unchanged half must also adopt the new scale.
    torch.testing.assert_close(data_a, torch.tensor([15, 15, 3, 3], dtype=torch.int8)[:, None].expand(4, 4))
    rows_b = [2, 2, 15, 15] if update_b else [15] * 4
    torch.testing.assert_close(data_b, torch.tensor(rows_b, dtype=torch.int8)[:, None].expand(4, 4))


@torch.no_grad()
def test_graph_hif8_refresh() -> None:
    """Different dirty weights must not cross-match MAX, nor can a clean rank skip it."""
    dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    try:
        _check_refresh(update_b=True)
        _check_refresh(update_b=False)
    finally:
        dist.destroy_process_group()
