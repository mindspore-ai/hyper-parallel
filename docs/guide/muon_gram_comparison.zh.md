# Muon Gram Newton–Schulz 实现对照

HyperParallel 的 `ns_algorithm="gram"` 对齐 Dao-AILab v0.1.6 的
`GramNewtonSchulz` PyTorch 路径。对非方阵执行五步且在第 2 步后重启时，
两边都做 4 次矩形 GEMM 和 14 次方阵 GEMM。
[本地源码](../../hyper_parallel/core/optimizer/muon.py) ·
[上游核心源码](https://github.com/Dao-AILab/gram-newton-schulz/blob/v0.1.6/gram_newton_schulz/gram_newton_schulz.py#L25-L68)

## HyperParallel 核心源码

`zeropower_via_newtonschulz5` 将步数、系数设置和 epsilon 传给
`_gram_newton_schulz`。Gram 分支保持输入矩阵方向，以实际执行的系数序列分段。
下面是归一化、分段和段内迭代的源码。

```python
def _gram_ns_segment(
        mat_x: torch.Tensor,
        identity: torch.Tensor,
        step_coeffs: Sequence[Tuple[float, float, float]],
) -> torch.Tensor:
    """Accumulate one segment in Gram space, then apply it to the matrix."""
    tall = mat_x.size(-2) > mat_x.size(-1)
    gram = mat_x.mT @ mat_x if tall else mat_x @ mat_x.mT
    factor = None
    for index, (coeff_a, coeff_b, coeff_c) in enumerate(step_coeffs):
        polynomial = torch.baddbmm(gram, gram, gram, beta=coeff_b, alpha=coeff_c)
        if factor is None:
            factor = polynomial + coeff_a * identity
        else:
            factor = torch.baddbmm(factor, factor, polynomial, beta=coeff_a)
        if index + 1 < len(step_coeffs):
            gram_times_factor = torch.baddbmm(gram, gram, polynomial, beta=coeff_a)
            gram = torch.baddbmm(gram_times_factor, polynomial, gram_times_factor, beta=coeff_a)
    return mat_x @ factor if tall else factor @ mat_x


def _gram_newton_schulz(
        ns_inputs: torch.Tensor,
        steps: int,
        ns_variant: str,
        epsilon: float,
        ns_coefficients: Optional[Sequence[Tuple[float, float, float]]],
        *,
        gram_newton_schulz_reset_iterations: Optional[Sequence[int]],
) -> torch.Tensor:
    """Use the Dao-AILab Torch recurrence and restore the input shape and dtype."""
    step_coeffs = _resolve_ns_coefficients(steps, ns_variant, ns_coefficients)
    if not step_coeffs or ns_inputs.numel() == 0:
        return ns_inputs / (ns_inputs.norm(dim=(-2, -1), keepdim=True) + epsilon)

    shape = ns_inputs.shape
    rows, cols = shape[-2:]
    mat_x = ns_inputs.reshape(-1, rows, cols).float()
    mat_x = (mat_x / (mat_x.norm(dim=(-2, -1), keepdim=True) + epsilon)).half()
    if rows == cols:
        # The upstream Gram entry point uses its FP16 standard recurrence for squares.
        for coeff_a, coeff_b, coeff_c in step_coeffs:
            gram = mat_x @ mat_x.mT
            polynomial = torch.baddbmm(gram, gram, gram, beta=coeff_b, alpha=coeff_c)
            mat_x = torch.baddbmm(mat_x, polynomial, mat_x, beta=coeff_a)
    else:
        reset_steps = {2} if gram_newton_schulz_reset_iterations is None else set(gram_newton_schulz_reset_iterations)
        segment_ends = [step for step in range(1, len(step_coeffs)) if step in reset_steps]
        segment_ends.append(len(step_coeffs))
        identity = torch.eye(min(rows, cols), dtype=mat_x.dtype, device=mat_x.device)
        identity = identity.expand(mat_x.size(0), -1, -1).contiguous()
        start = 0
        for end in segment_ends:
            mat_x = _gram_ns_segment(mat_x, identity, step_coeffs[start:end])
            start = end
    return mat_x.to(ns_inputs.dtype).reshape(shape)
```

## Dao-AILab 核心实现

上游的 `_make_compiled_gram` 在一个迭代循环中处理重启。下面两行展示段内多项式和累积因子
更新的原始调用。第二行用于段内第一步之后的步骤。
[上游源码](https://github.com/Dao-AILab/gram-newton-schulz/blob/v0.1.6/gram_newton_schulz/gram_newton_schulz.py#L29-L64)

```python
Z = ops.sym_baddbmm(R, R, C=R, alpha=c, beta=b)
Q = ops.sym_baddbmm(Q, Z, C=Q, beta=a)
```

下面的伪代码按矩阵公式展开上游整个 Gram 路径，展示代码中各次乘法的位置。

```text
按每个矩阵单独归一化，计算使用 FP32，归一化结果转换为 FP16
高矩阵取 Gram(X) = Xᵀ @ X，投影 Apply(X, Q) = X @ Q
宽矩阵取 Gram(X) = X @ Xᵀ，投影 Apply(X, Q) = Q @ X

R ← Gram(X)
Q ← I
对每步系数 (a, b, c)：
    如果应在当前步前重启：
        X ← Apply(X, Q)
        R ← Gram(X)
        Q ← I

    P ← aI + bR + cR²
    Q ← Q @ P
    如果本段还有下一步：
        R ← P @ (R @ P)

返回 Apply(X, Q)，恢复输入形状和 dtype
```

源码在段内第一步直接令 `Q = P`，省去与单位阵相乘。两边都省去段末的 `R` 更新。
本地 `polynomial` 对应上游 `Z = bR + cR²`，`factor` 对应 `Q`，
`gram_times_factor` 对应上游 `RZ = R(aI + Z)`。

## 行为与配置差异

| 项目 | HyperParallel 原生 Gram | Dao-AILab `GramNewtonSchulz` |
| --- | --- | --- |
| 选用 Gram | 启用后，非方阵走 Gram，方阵走 FP16 标准迭代 | 同左 |
| 重启 | 默认第 2 步后，可配置，空序列关闭重启 | 同左 |
| 默认系数 | `asym5`，实际沿用 Muon 参数组的配置 | `POLAR_EXPRESS_COEFFICIENTS`，可显式传入与 `asym5` 相同的 `YOU_COEFFICIENTS` |
| 默认 epsilon | `1e-10` | `1e-7` |
| 计算精度 | FP32 归一化、FP16 迭代，返回时恢复输入 dtype | 同左 |
| 高矩阵 | 保持输入方向，直接用右乘 | 同左 |
| GEMM 和编译 | 直接调用 PyTorch 矩阵乘法和 `torch.baddbmm` | PyTorch 或 Quack，对称内核启用后要求短边至少 256，类默认启用 `torch.compile` |
| 高维批次 | 使用 `reshape` 展平批次维 | 使用 `view` 展平批次维 |
| 零步或空输入 | 返回归一化结果，沿用 HyperParallel 的输入语义 | 上游接口按有迭代系数的矩阵批次设计 |

[上游类与分支选择](https://github.com/Dao-AILab/gram-newton-schulz/blob/v0.1.6/gram_newton_schulz/gram_newton_schulz.py#L106-L179) ·
[上游系数表](https://github.com/Dao-AILab/gram-newton-schulz/blob/v0.1.6/gram_newton_schulz/coefficients.py)

## 同配置调用示例

下面两次调用使用同一份 BF16 数据、同一系数、同一 epsilon 和同一重启位置。
上游使用普通 PyTorch 算子并关闭编译。相对 L2 以同一输入的 FP32 标准迭代为参考，
同时记录两份 Gram 输出之间的差异。

```python
import torch
from gram_newton_schulz import GramNewtonSchulz, YOU_COEFFICIENTS

from hyper_parallel.core.optimizer.muon import zeropower_via_newtonschulz5

generator = torch.Generator().manual_seed(42)
inputs = torch.randn(128, 512, generator=generator).bfloat16()
epsilon = 1e-10

local = zeropower_via_newtonschulz5(
    inputs, 5, epsilon=epsilon, ns_algorithm="gram",
    gram_newton_schulz_reset_iterations=[2],
)
upstream = GramNewtonSchulz(
    ns_coefficients=YOU_COEFFICIENTS,
    ns_epsilon=epsilon,
    gram_newton_schulz_reset_iterations=[2],
    ns_use_kernels=False,
    compile_kwargs=None,
)(inputs)
reference = zeropower_via_newtonschulz5(inputs.float(), 5, epsilon=epsilon)


def relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Return the error norm relative to the reference norm."""
    actual, expected = actual.float(), expected.float()
    return ((actual - expected).norm() / expected.norm()).item()


print("HyperParallel vs FP32", relative_l2(local, reference))
print("Dao-AILab vs FP32", relative_l2(upstream, reference))
print("HyperParallel vs Dao-AILab", relative_l2(local, upstream))
```

仓库里的 `muon_ns_backend="gram"` 和 `"gram_quack"` 通过适配器调用同一个上游包。
配置 HyperParallel 内置实现时使用 `muon_kwargs={"ns_algorithm": "gram"}`。
[Muon 配置指南](optimizer.zh.md)
