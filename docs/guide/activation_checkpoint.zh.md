# Activation Checkpoint / Swap 使用指南

[English](activation_checkpoint.md) | **简体中文**

HyperParallel 提供灵活的激活内存优化机制，包括选择性重计算（Activation Checkpoint）和激活 Swap（将中间激活 offload 到 CPU，反向时 prefetch 回来），支持两者协同配置。

## 核心概念

| 机制 | 原理 | 内存节省 | 计算开销 |
|------|------|----------|----------|
| Activation Checkpoint | 正向时不保存中间激活，反向时重计算 | 大（不存储激活） | 有（反向多一次正向计算） |
| Activation Swap | 正向时将激活 offload 到 CPU，反向时 prefetch 回来 | 大（不占用 NPU HBM） | 低（异步 DMA 传输） |
| 协同配置 | 对计算密集层用 checkpoint，对传输密集层用 swap | 最大化 | 最优化 |

## 接口概览

| 接口 | 说明 |
|------|------|
| `checkpoint` | 函数式激活重计算；默认 non-reentrant 支持 policy_fn、swap_inputs、context_fn |
| `swap` | 函数式激活 swap，不重计算，仅 offload/prefetch |
| `checkpoint_wrapper` | 模块级 checkpoint 装饰器；可设置 `use_reentrant=True` |
| `checkpoint_exclude_wrapper` | checkpoint 内跳过重计算指定区域（正向执行一次） |
| `swap_wrapper` | 模块级 swap 装饰器 |
| `swap_tensor_wrapper` | 单 tensor swap 装饰器 |
| `CheckpointPolicy` | 重计算策略枚举：MUST_SAVE / PREFER_SAVE / MUST_RECOMPUTE / PREFER_RECOMPUTE / MUST_SWAP |
| `SwapManager` | Swap 分组管理器（单例） |

---

## 使用方式

### 1. 函数式 checkpoint

```python
from hyper_parallel.core.activation_memory import checkpoint, CheckpointPolicy

# 基础使用：将 model.layer 包装为 checkpoint 区域，x 是传给 model.layer 的输入
output = checkpoint(model.layer, x)

# 带 policy_fn：选择性保存 / 卸载 / 重计算
def my_policy(ctx, op, *args, **kwargs):
    # 返回 MUST_SAVE 表示保存该算子的输出；返回 MUST_SWAP 表示卸载该算子的输出到 HOST 侧；返回 MUST_RECOMPUTE 表示反向时重计算。
    op_name_attr = getattr(op, "name", None)
    op_name = op_name_attr() if callable(op_name_attr) else (op_name_attr or str(op))
    if op_name in {"LayerNormExt", "aten.addmm.default"}:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.MUST_RECOMPUTE

output = checkpoint(model.layer, x, policy_fn=my_policy)

# 带 swap_inputs：checkpoint 区域保存的输入也 offload 到 CPU
output = checkpoint(model.layer, x, swap_inputs=True)

# 带 context_fn：为正向和重计算阶段分别提供上下文管理器
def context_fn():
    return forward_context(), recompute_context()

output = checkpoint(model.layer, x, context_fn=context_fn)

# 控制是否在产生全部 backward 所需 tensor 后提前停止重计算
output = checkpoint(model.layer, x, early_stop=True)   # 默认值，减少无效尾部计算
output = checkpoint(model.layer, x, early_stop=False)  # 完整执行整个重计算区域
```

默认 `use_reentrant=False` 使用 HyperParallel 的 non-reentrant 实现；`early_stop` 只通过
Hyper 的单次调用关键字或配置字典控制：

```python
checkpoint_kwargs = {"early_stop": False, "preserve_rng_state": True}
output = checkpoint(model.layer, x, **checkpoint_kwargs)
```

外层的 `torch.utils.checkpoint.set_checkpoint_early_stop()` 不会覆盖 Hyper eager checkpoint 的参数。
`checkpoint_wrapper(model.layer, early_stop=False)` 使用相同规则。图编译状态暂时回退到 Torch 原生
non-reentrant checkpoint；完整的 compile/context_fn 组合适配不在当前版本范围内。

### Reentrant checkpoint 与排除重计算区域

Torch eager 下可将 `use_reentrant=True` 传给 `checkpoint` 或 `checkpoint_wrapper`。
`checkpoint_exclude_wrapper` 标记区域在首次 forward 执行并保存必要输出与反向图；checkpoint
replay 会复用该区域的输出，不再执行其 forward：

```python
from hyper_parallel.core.activation_memory import checkpoint_wrapper, checkpoint_exclude_wrapper

# 在被 checkpoint 的模块内部调用 excluded；其参数仍由父模块持有。
model.block.expensive = checkpoint_exclude_wrapper(model.block.expensive)
model.block = checkpoint_wrapper(model.block, use_reentrant=True)
```

排除区域始终缓存输出；设置 `swap=True` 时可依照当前 swap group 卸载输出及不可从重算输入恢复的
内部激活，重算输入仍通过配方恢复。`group_swap` 与 `cpu_pool` 可配置在 exclude wrapper 上；
reentrant checkpoint 本身支持 `preserve_rng_state` 和可调用的 `context_fn`，但其外层不支持
`policy_fn`、`swap_inputs`、`group_swap`、`cpu_pool`、非默认 `early_stop`、`debug`、
`determinism_check` 或 `torch.compile`；上述组合会报错。不要嵌套 reentrant checkpoint。

PP stage 的普通 backward 可以使用 reentrant checkpoint；stage 自动管理分阶段作用域，用户无需手动绑定。
`ScheduleInterleaved1F1B(overlap_b_f=True, enable_dxdw_split=True)` 的 dx/dw 分离
在非 FSDP/HSDP stage 中按微批保留 replay 状态：dx 阶段只传输入梯度，dw 阶段再计算参数梯度，
两阶段共用一次 replay。reentrant + PP split + FSDP/HSDP 以及
`retain_backward_graph=True` 不支持并会显式报错；不使用 PP split 的普通 FSDP 路径不受此限制。
不在 PP stage 的分阶段作用域内时，`autograd.grad` 即使只请求输入梯度，reentrant 内部仍可能
累积闭包捕获参数的梯度；需要完整的目标限定求导能力时使用 non-reentrant。
当前实现不承诺高阶梯度或任意嵌套 checkpoint 支持。
PP reentrant stage 假定运行期间参数对象保持不变；不支持动态替换参数对象。

### 2. 函数式 swap

```python
from hyper_parallel.core.activation_memory import swap, CheckpointPolicy, SwapManager

# 基础使用：将所有中间激活 swap 到 CPU
output = swap(model.layer, x)

# 带 policy_fn：选择性 swap
def swap_policy(target):
    if target.is_small_op:
        return CheckpointPolicy.MUST_SAVE  # 小 tensor 不 swap
    return CheckpointPolicy.MUST_SWAP  # 其余 swap

output = swap(model.layer, x, policy_fn=swap_policy)

# 使用 swap 功能时，需要注册层间的 offload / prefetch 关系（可以不是相邻层）
SwapManager().set_forward_prefetch_layer(model.layers[i], model.layers[i + 1])
```

### 3. 声明式接口

```python
from hyper_parallel.core.activation_memory import (
    CheckpointPolicy,
    SwapManager,
    checkpoint_exclude_wrapper,
    checkpoint_wrapper,
    swap_wrapper,
)

# 以下示例展示不同用法；不要对同一个模块重复嵌套 wrapper。

# 用 checkpoint_wrapper 替换模块：该模块每次 forward 都会进入 checkpoint 区域
model.layers[0] = checkpoint_wrapper(model.layers[0])

# checkpoint_wrapper 支持与 checkpoint 相同的关键字参数，例如 policy_fn、swap_inputs、group_swap
def recompute_policy(ctx, op, *args, **kwargs):
    return CheckpointPolicy.MUST_RECOMPUTE

model.layers[1] = checkpoint_wrapper(model.layers[1], policy_fn=recompute_policy)

# SAVE 区域始终缓存输出；swap=True 时可将输出和不可重建的内部激活卸载到 CPU。
model.expensive_a = checkpoint_exclude_wrapper(
    model.expensive_a,
    swap=True,
    group_swap=True,
)
model.expensive_b = checkpoint_exclude_wrapper(model.expensive_b)
SwapManager().set_forward_prefetch_layer(model.expensive_a, model.expensive_b)

# 外层没有 active checkpoint 时 checkpoint_exclude_wrapper 完全透传，swap 配置不生效。

# 用 swap_wrapper 替换模块：模块 forward 中保存的中间激活会按策略 offload 到 CPU
def tensor_swap_policy(tensor):
    if tensor.numel() < 1024:
        return CheckpointPolicy.MUST_SAVE  # 小 tensor 保留在设备侧
    return CheckpointPolicy.MUST_SWAP

model.layers[2] = swap_wrapper(model.layers[2], policy_fn=tensor_swap_policy)

# 组合使用：从尚未包装过的模型开始，对不同层选择一种 wrapper
for i, layer in enumerate(model.layers):
    if i % 2 == 0:
        model.layers[i] = checkpoint_wrapper(layer)
    else:
        model.layers[i] = swap_wrapper(layer)

# 使用 swap 功能时，需要注册层间的 offload / prefetch 关系（可以不是相邻层）
SwapManager().set_forward_prefetch_layer(model.layers[i], model.layers[i + 1])

# checkpoint_wrapper 和 swap_wrapper 既可以包裹 nn.Module / Cell，也可以包裹普通 func。
# 包裹 func 时，返回值仍然是可调用对象，调用方式与原函数保持一致。
def block_func(x):
    return model.block(x)

ckpt_block_func = checkpoint_wrapper(block_func)
swap_block_func = swap_wrapper(block_func)

ckpt_output = ckpt_block_func(x)
swap_output = swap_block_func(x)
```

### 4. 单 tensor 卸载

`swap_tensor_wrapper` 适用于只想卸载某几个明确的大激活 tensor。它需要在模块的 `forward` / `construct` 内部调用，会把其中符合条件的 tensor 注册到当前 swap group 中，等待后续 offload / prefetch 调度。

```python
import torch.nn as nn

from hyper_parallel.core.activation_memory import SwapManager, swap_tensor_wrapper

class TransformerBlock(nn.Module):
    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        attn_out = swap_tensor_wrapper(attn_out, tag="attn_out")

        x = x + attn_out
        x = self.norm1(x)
        x = swap_tensor_wrapper(x, tag="norm1_out")

        x = x + self.ffn(x)
        return self.norm2(x)

# 使用 swap_tensor_wrapper 时，同样需要注册层间的 offload / prefetch 关系（可以不是相邻层）
SwapManager().set_forward_prefetch_layer(model.layers[i], model.layers[i + 1])
```

---

## 与其他并行策略组合

### FSDP + Activation Checkpoint / Activation Swap

```python
from hyper_parallel import fully_shard, init_device_mesh
from hyper_parallel.core.activation_memory import checkpoint_wrapper

mesh = init_device_mesh("npu", (dp_size,), mesh_dim_names=("dp",))

# 先对需要的子模块应用 checkpoint_wrapper 或 swap_wrapper，使 wrapper 位于 FSDP 边界内部
model.transformer.layer = checkpoint_wrapper(model.transformer.layer)

# 再应用 FSDP，让 FSDP 包住已经 checkpoint 的模块
model = fully_shard(model, mesh=mesh)
```

### TP + Activation Checkpoint / Activation Swap

```python
from hyper_parallel import ColwiseParallel, RowwiseParallel, parallelize_module, init_device_mesh
from hyper_parallel.core.activation_memory import SwapManager, swap_wrapper

tp_mesh = init_device_mesh("npu", (tp_size,), mesh_dim_names=("tp",))

# 先应用 TP
parallelize_module(model, tp_mesh, tp_plan)

# 再对需要的层或子模块应用 checkpoint_wrapper 或 swap_wrapper
for i, layer in enumerate(model.layers):
    model.layers[i].attn = swap_wrapper(layer.attn)

# 使用 swap 时，需要注册层间的 offload / prefetch 关系（可以不是相邻层）
SwapManager().set_forward_prefetch_layer(model.layers[i], model.layers[i + 1])
```

---

## 性能建议

1. **小 tensor 不要 swap**：swap 的 DMA 启动开销对于小 tensor（如 bias）可能超过收益，用 `policy_fn` 过滤
2. **优先对大激活层使用 swap**：Attention 输出、MLP 中间激活等大 tensor 最适合 swap
3. **Checkpoint vs Swap 选择**：
   - 计算密集层（如 softmax）：用 checkpoint，重计算开销可接受
   - 内存密集层（如大型 MLP）：用 swap，DMA 传输开销更低
4. **协同配置**：混合使用 checkpoint 和 swap 可最大化内存节省并最小化计算/传输开销

## GraphCompiler 自动激活卸载

将下列顶层字段合入 TextTrainer 配方。移除 `activation_checkpoint` 即可关闭重计算。
将 `auto_offload.enable` 设为默认值 `false`，可保留相同编译设置进行对照。

```yaml
compile:
  enabled: true
  use_joint_graph: true
  dynamic: true
  fsdp_allgather_prefetch: false
  fsdp_overlap_grad_reduce: false
activation_checkpoint:
  mode: full
auto_offload:
  enable: true
  max_resident_activation_mb: 64
  max_offload_activation_mb: 512
```

两个预算均为每个 rank 的正整数，单位为 MiB。示例降低了设备驻留目标以触发搬运。
默认设备目标为 1024 MiB，只针对受管激活。当前算子的输入、外部存储、原地写入和无可靠上界的动态张量
可能使显存占用超过目标。主机硬上限默认为 65536 MiB，计入按分配粒度向上取整的锁页缓冲、缓存和在途拷贝。
改图前按需预留，无法预留的区间保留在设备上。部署时需考虑同机所有 rank 和其他锁页内存使用者。

关闭编译时 Trainer 使用 Eager 会话。原生 FX 在重计算之后、FSDP 之前规划卸载。
请使用 PP1、CP1 和默认规划器，不设置自定义后端，不开启 DVM 或 ACLGraph，
显式关闭两个默认开启的 FSDP 重叠开关。所有重计算模式都需移除 `full.exclude_region.swap`
和 `selective.swap`。开启编译但不使用联合图时，Trainer 不支持自动卸载。
DiTTrainer 不构建联合图，会在初始化训练环境前拒绝联合图与自动卸载同时开启的配置。
使用 DiTTrainer 时请设置 `compile.enabled: false` 或 `auto_offload.enable: false`。

每次 `forward_backward` 后可读取 `compiler.auto_offload_stats`，查看最终区间数 `selected`、
运行时单向有效字节数 `planned_bytes`、实际提交次数 `d2h` 和 `h2d`、字节数 `d2h_bytes` 和
`h2d_bytes`、锁页池峰值字节数 `host_peak` 及活动记录数 `in_flight`。
空计划的传输次数为零，`host_peak` 仍计入同一设备上其他存活图持有的缓冲。编译日志会列出跳过原因。

各 rank 须按相同顺序编译并回放，集合通信发起次数须一致。任一 rank 有卸载计划时，
编译器会在首次通信前、搬运后的下一次通信前和回放结束时通过分布式 Store 交换状态。
这会增加主机协调开销，张量规约保持不变。搬运失败时，全组在下一次通信前停止。
分布式执行失败后请重建 Trainer。停用图时调用 `compiler.close()`，等待在途搬运完成并释放预留空间。

同一进程的缓存图共享主机槽位。回放、预留和关闭操作串行执行。在回放钩子中递归调用这些操作
会触发 `RuntimeError`。请在钩子返回后关闭其他图。使用模拟进程组的一级试运行保留本地搬运，
由于没有真实对端，跳过 Store 协调。

分布式回放失败后，图在搬运完成后释放预留空间，并保留计数供排查。训练异常退出时，
Trainer 在本地关闭卸载图，不等待其他 rank 进入屏障。单进程直接调用编译器时，可在可恢复的
拷贝错误后重试。流同步失败时，受影响的缓冲仍计入预算，直到同步成功。
