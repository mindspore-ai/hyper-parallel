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
"""Independent learned compression fixtures for CPU and CANN precision checks."""

import torch

from hyper_parallel.components.ops import csa2_compressor
from tests.common.op_precision import PrecisionCase
from tests.common.op_precision_cases import Inputs


def _reference(x, wkv, wgate, ratio):
    shape = (x.shape[0], x.shape[1] // ratio, ratio, wkv.shape[0])
    values = torch.einsum("bsh,dh->bsd", x, wkv).reshape(shape)
    logits = torch.einsum("bsh,dh->bsd", x, wgate).reshape(shape).float()
    exponentials = (logits - logits.amax(dim=2, keepdim=True)).exp()
    weights = (exponentials / exponentials.sum(dim=2, keepdim=True)).to(x.dtype)
    return (weights * values).sum(dim=2)


def compressor_cases(dtype: torch.dtype, hardware: bool = False) -> list[PrecisionCase]:
    """Cover complete groups, batch isolation and an empty query owner.

    Args:
        dtype: Shared input and weight dtype.
        hardware: Use projection sizes supported by the actual CANN kernel.

    Returns:
        Independent forward and gradient comparison cases.
    """
    inputs = Inputs(dtype)
    hidden, dim = (1024, 128) if hardware else (16, 8)
    shapes = [(1, 32, hidden, dim), (2, 16, hidden, dim), (1, 0, hidden, dim)]
    if hardware and dtype == torch.bfloat16:
        shapes.append((1, 4096, 5120, 512))
    return [PrecisionCase(
        family="csa2_compressor", variant="standard", name=f"b{batch}_s{length}_h{hidden}",
        operation=csa2_compressor, reference=_reference,
        args=(inputs.tensor(batch, length, hidden),
              inputs.tensor(dim, hidden, scale=hidden**-0.5), inputs.tensor(dim, hidden, scale=hidden**-0.5), 2),
        precision_dtype=dtype,
    ) for batch, length, hidden, dim in shapes]
