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
"""FP32 four-stream Sinkhorn normalization for Ascend 950 training.

Each 64-lane vector covers four independent matrices. XOR pairs lanes
within each matrix in the same order as the eager NPU reductions.
"""
import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


@tilelang.jit
def _normalize(soft, upstream, output, steps: int, epsilon: float, cores: int, backward: bool):
    """Normalize softmax probabilities or recompute the same states for their gradient."""
    n = T.dynamic("n")
    soft: T.Tensor[(n, 16), T.float32]
    upstream: T.Tensor[(n, 16), T.float32]
    output: T.Tensor[(n, 16), T.float32]
    with T.Kernel(cores) as core:
        inputs = T.alloc_shared((4, 16), T.float32)
        gradients = T.alloc_shared((4, 16), T.float32)
        result = T.alloc_shared((4, 16), T.float32)
        values = T.alloc_shared((steps, 64), T.float32)
        divisors = T.alloc_shared((steps, 64), T.float32)
        if backward:
            T.annotate_buffer_versions({inputs: 2, gradients: 2, result: 2})
        else:
            T.annotate_buffer_versions({inputs: 2, result: 2})
        for block in T.Persistent([T.ceildiv(n, 4)], cores, core, num_stages=2):
            T.copy(soft[block * 4, 0], inputs)
            if backward:
                T.copy(upstream[block * 4, 0], gradients)
            with T.SimdVF():
                mask = S.pset(32)
                idx = S.vci(T.int32(0), T.int32)
                row1 = S.vxor(idx, S.vdup(T.int32(1), T.int32, mask), mask)
                row2 = S.vxor(idx, S.vdup(T.int32(2), T.int32, mask), mask)
                col1 = S.vxor(idx, S.vdup(T.int32(8), T.int32, mask), mask)
                col2 = S.vxor(idx, S.vdup(T.int32(4), T.int32, mask), mask)
                cur = S.alloc_var(T.float32)
                cur = S.vadds(S.vld(inputs[0, 0]), T.float32(epsilon), mask)
                for i in range(steps):
                    if i % 2 == 0:
                        cols = S.vadd(cur, S.vselr(cur, col1), mask)
                        den = S.vadds(S.vadd(cols, S.vselr(cols, col2), mask), T.float32(epsilon), mask)
                        cur = S.vdiv(cur, den, mask)
                        if backward:
                            S.vsts(divisors[i, 0], den, mask)
                    else:
                        rows = S.vadd(cur, S.vselr(cur, row1), mask)
                        scale = S.vadds(S.vadd(rows, S.vselr(rows, row2), mask), T.float32(epsilon), mask)
                        cur = S.vdiv(cur, scale, mask)
                        if backward:
                            S.vsts(divisors[i, 0], scale, mask)
                    if backward:
                        S.vsts(values[i, 0], cur, mask)
                if backward:
                    S.mem_bar("VST_VLD")
                    grad = S.alloc_var(T.float32)
                    grad = S.vld(gradients[0, 0])
                    for j in range(steps):
                        divisor = S.vld(divisors[steps - 1 - j, 0])
                        value = S.vld(values[steps - 1 - j, 0])
                        # Preserve division backward rounding before reducing the broadcast gradient.
                        product = S.vmul(grad, S.vdiv(value, divisor, mask), mask)
                        if j % 2 == 0:
                            p = S.vadd(product, S.vselr(product, col1), mask)
                            grad = S.vsub(S.vdiv(grad, divisor, mask), S.vadd(p, S.vselr(p, col2), mask), mask)
                        else:
                            q = S.vadd(product, S.vselr(product, row1), mask)
                            grad = S.vsub(S.vdiv(grad, divisor, mask), S.vadd(q, S.vselr(q, row2), mask), mask)
                    S.vsts(result[0, 0], grad, mask)
                else:
                    S.vsts(result[0, 0], cur, mask)
            T.copy(result, output[block * 4, 0])
