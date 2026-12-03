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
5. **`save`（`checkpoint_exclude_wrapper`）边界设计**：
   - 声明式 `exclude_region.save` 以 `nn.Module` 为配置粒度；仅对重计算开销显著的重算子才拆分为独立子 `nn.Module` 暴露给外界，轻量级算子直接跟随外层重算更省显存；
   - `recompute -> save` 边界来自输入的激活可通过外层重放重建而免于保存，因此应把 `cast`、`.contiguous()` 等会分配新张量的预处理留在 `save` 外部，让输入直接喂入核心算子；
   - `save` 区域的输出会被保留至反向，应在返回前转为目标激活精度并裁剪不必要的附加输出，使保留体积尽可能小。

---

## 共享状态写入与重计算适配

当被重计算的层之间存在跨层共享状态写入/读取时，反向传播会按逆序重放各层前向，直接复用或原地修改共享容器会破坏依赖或阻止显存释放。适配时应遵循以下规则：

1. **避免原地修改共享容器，采用不可变传递或按源层索引隔离**：
   - **不可变前缀传递（以 `AttentionResidual` 为例）**：跨层传递已完成块的 `history` 时，使用不可变 `tuple` 拼接（`blocks = blocks + (prefix,)`），不要用可变 `list.append(prefix)`。这样每一层的 checkpoint 只捕获到当前层为止的前缀，反向经过下游消费层后，后续 block 张量即可按 LIFO 顺序及时释放。
   - **按 `source_layer` 键控的每轮独立状态（以 `CSA2` 为例）**：在 `SharedCompressedAttentionState`（`hyper_parallel/components/modules/attention/compressed_sparse_attention2/compressed_sparse_attention2.py`）中，每次模型 `forward` 新建状态对象，并按生产者层号存储共享激活（如 `compressed_kv_by_source[source_layer]`、`index_key_by_source[source_layer]`），而不是共用单个可覆盖字段，保证多个 Full/Reindex 组与后续重放消费互不踩踏。
2. **在重放阶段屏蔽重复写入（`is_recomputing()`）**：
   - `publish_*` 写入接口应检测 `hyper_parallel.core.activation_memory.recompute_state.is_recomputing()`；当处于重计算重放时直接跳过写入（`return False`），让被重放的消费者继续读取首次前向发布的、带完整 autograd 图的张量，避免版本冲突或图断裂（参考 `CSA2` 的 `publish_compressed_kv` / `publish_topk_indices`）。
3. **只对不可重放或离散决策边界做局部排除，避免整块取消重算**：
   - 对会跨重放保持一致的离散选择（例如 Top-K 索引）或不可重放的生产者，仅在最小边界接入 `checkpoint_exclude_wrapper`：如 `CSA2` 通过模型级后置钩子 `configure_deepseek_v41_activation_checkpointing` 调用 `indexer.enable_selection_exclude()`，仅固定 `indexer._select_tokens` 的离散 Top-K 输出，而投影等其余计算仍正常参与层内重计算；而像 `AttentionResidual` 这类纯局部无共享写入的轻量模块，则无需单独配置 `save`，直接跟随外层重计算即可。
4. **注意重放时的跨卡通信对称性**：
   - 若重计算区域内部包含跨卡集合通信，需在 `checkpoint_wrapper` 上确认不会因 `early_stop=True` 导致不同 rank 提前终止重放而出现集合通信次数不一致（必要时显式设置 `early_stop=False`）。
