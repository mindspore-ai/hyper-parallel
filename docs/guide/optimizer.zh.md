# Optimizer 使用指南

[English](optimizer.md) | **简体中文**

HyperParallel 提供 Muon+AdamW 链式优化器和学习率调度器，支持分片优化器与 FSDP/HSDP 集成。

## 核心概念

| 优化器 | 说明 | 适用场景 |
|--------|------|----------|
| AdamW | 标准 AdamW 优化器 | 通用训练 |
| Muon | Momentum-based optimizer | 大模型训练 |
| ChainedOptimizer | Muon+AdamW 链式组合 | 混合参数组训练 |

Muon 优化器针对特定参数组（如 embedding、projection 层）使用 momentum-based 更新策略，其余参数使用 AdamW，实现混合优化。

## 接口概览

| 接口 | 说明 |
|------|------|
| `AdamW` | 标准 AdamW 优化器 |
| `Muon` | Momentum-based 优化器 |
| `ChainedOptimizer` | 链式优化器（Muon+AdamW 组合） |
| `get_hyper_optimizer` | 优化器工厂函数 |
| `ReplicaDedupConfig` | 配置各复制域的去冗余规模、通信掩盖和 Flat 分桶 |
| `build_sharded_optimizer` | 在独立训练循环中构建去冗余优化器 |

---

## 基础使用

### 1. 使用 get_hyper_optimizer 创建链式优化器

```python
from hyper_parallel.core.optimizer import get_hyper_optimizer

optimizer = get_hyper_optimizer(
    model=model,
    muon_params=muon_param_groups,   # Muon 参数组
    adamw_params=adamw_param_groups,  # AdamW 参数组
    muon_kwargs={"lr": 0.02, "momentum": 0.95},
    adamw_kwargs={"lr": 3e-4, "weight_decay": 0.1},
)
```

`get_hyper_optimizer` 内部创建 Muon 和 AdamW 实例，并用 `ChainedOptimizer` 将它们组合。参数分组：

- `muon_params`：Muon 优化的参数组（通常为大型 projection 参数）
- `adamw_params`：AdamW 优化的参数组（通常为 embedding、bias 等参数）
- 任一参数组为空列表时，对应优化器不创建

### 2. 参数分组示例

```python
# 将模型参数分为 Muon 和 AdamW 两组
muon_params = []
adamw_params = []

for name, param in model.named_parameters():
    if not param.requires_grad:
        continue
    # 大型 projection 层用 Muon
    if any(key in name for key in ["q_proj", "k_proj", "v_proj", "o_proj",
                                    "gate_proj", "up_proj", "down_proj"]):
        muon_params.append(param)
    else:
        # embedding、bias、norm 等用 AdamW
        adamw_params.append(param)

optimizer = get_hyper_optimizer(
    model=model,
    muon_params=muon_params,
    adamw_params=adamw_params,
    muon_kwargs={"lr": 0.02, "momentum": 0.95},
    adamw_kwargs={"lr": 3e-4, "weight_decay": 0.1},
)
```

### 3. 训练循环

```python
for epoch in range(num_epochs):
    for batch in dataloader:
        output = model(batch)
        loss = criterion(output)
        loss.backward()

        # ChainedOptimizer 自动处理两个优化器的 step
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
```

---

## 分片优化器（FSDP/HSDP 集成）

FSDP 切分模型参数后，优化器只处理本卡分片。HSDP 还会在多张卡上复制同一分片。独立训练循环可用 `build_sharded_optimizer` 在这些副本间分摊主权重和优化器状态。

```python
import torch
from hyper_parallel import fully_shard, init_device_mesh
from hyper_parallel.core.optimizer import OptimizerLeaf, build_sharded_optimizer

mesh = init_device_mesh("npu", (replica_size, shard_size), mesh_dim_names=("replicate", "shard"))
model = fully_shard(model, mesh=mesh)
params = [p for p in model.parameters() if p.requires_grad]
leaf = OptimizerLeaf(torch.optim.AdamW, [{"params": params, "lr": 1e-4}])
optimizer = build_sharded_optimizer(
    model, {"adamw": leaf},
    replica_dedup={"dedup_size": {"dense": -1}, "overlap_dedup_gather": True},
)
```

---

### 在 HSDP 复制域分摊主权重与状态

Trainer 默认对带复制轴的 AdamW 和 Muon（含 Muon + AdamW）启用 `optimizer.replica_dedup`。Sinkhorn 等尚未接入的构建器沿用各自的更新方式。没有复制域或启用了优化器 swap、持久量化权重或在线进程恢复时，Trainer 也沿用原路径。

下面的 Trainer 片段适用于同时包含 Muon 和 AdamW 参数的模型。HSDP 已经沿 shard 轴切分参数，优化器再沿复制轴分摊 FP32 主权重和状态。模型布局、梯度归约和裁剪保持不变。

```yaml
fsdp_config:
  mix_precision:
    reduce_dtype: float32
optimizer:
  _target_: hyper_parallel.components.optim.Muon
  fp32_main_params: true
  muon_config:
    muon_lr: 3.0e-5
    muon_overlap_shard_comm: true
  adamw_config:
    adamw_lr: 1.0e-5
  replica_dedup:
    enabled: true
    dedup_size:
      dense: -1
      expert: -1
      vocab: -1
    overlap_dedup_gather: true
    bucket_size_mib: 128
checkpoint:
  save_optimizer: true
  restore_optimizer: true
  partial_load_mode: none
  dcp_consistency_check: true
```

只需覆盖与默认值不同的字段。对照通信掩盖的收益时，保持 `dedup_size`、`bucket_size_mib` 和 `muon_overlap_shard_comm` 不变，仅将 `overlap_dedup_gather` 设为 `false`。此时仍按原计划分摊更新，整条优化器链更新完成后同步权重。将 `enabled` 设为 `false` 时各副本独立更新。独立 Muon 保留 shard 轴计算和通信，复制域去冗余由外层统一处理。

#### 按复制域设置优化器去冗余组大小

FSDP 沿 shard 轴切分模型权重。对同一权重分片，优化器沿 replicate 轴将副本分组，每组共同维护一套优化器状态和可选的 FP32 主权重。

三个字段均可省略，默认值 `-1` 表示该域的全部副本组成一组。例如某个专家权重已经切成 8 个分片，每个分片有 4 个副本。以下配置将这 4 个副本分为两组，每组 2 个副本。模型仍有 8 个分片，普通域和词表域保持默认配置。

```yaml
optimizer:
  replica_dedup:
    dedup_size:
      expert: 2
```

| 字段 | 适用的权重 | 对应复制轴 |
| --- | --- | --- |
| `dedup_size.dense` | 普通 FSDP 权重 | `fsdp_replicate` 或兼容的普通复制轴 |
| `dedup_size.expert` | 专家 EFSDP 权重 | `edp_replicate` |
| `dedup_size.vocab` | 使用独立词表并行布局的权重 | `vdp_replicate` |

- 按参数的实际复制轴选取配置。同一个优化器可以管理多个域。未使用独立词表布局的 embedding 跟随普通 FSDP。没有复制轴的参数在本地更新。
- 去冗余组大小 R 指每组的副本数。除 `-1` 外，R 必须是该轴副本数 P 的正因数。R=1 时各卡独立更新。模型分片和梯度归约范围保持不变。
- 显存充足且更新后同步受跨节点带宽限制时，可尝试缩小 R。P=8 时设置 `dedup_size.dense=4` 会保留两套分布式状态，每卡平均状态和更新量翻倍。只有复制轴上每连续 4 个 rank 位于同一节点时，更新后的同步才留在节点内。
- Muon 保留 `hsdp_replica_count=N`，也接受 `hsdp_replicate_count`，N 为正整数。Trainer 在 `optimizer.muon_config` 中使用对应的 `muon_hsdp_replica_count` 或 `muon_hsdp_replicate_count`。绑定布局时，`ShardedOptimizer` 对整条链上的每个参数（含 AdamW）按实际复制轴大小 P 推导分组大小 R。单独使用 Muon 时该参数不生效。
- 各域显式设置的 `dedup_size` 优先，正整数直接指定 R，显式 `-1` 表示 R=P。只有未填写的域使用 `R = min(N, P)`，未提供 N 时使用 R=P。R 必须整除 P。例如 N=2，普通、专家、词表域的 P 分别为 8、2、4。只配置 N 时，R 分别为 2、2、2。再配置 `dedup_size: {dense: 4, expert: 1}` 后，R 变为 4、1、2。
- DCP 从每个参数的有效 R 推导该复制轴上的状态副本数 `P / R`。开启一致性检查时会校验这些副本。保存时相同分块只写一份，恢复时按目标布局重新推导 R。

独立 Python 入口也接受相同结构，如 `build_sharded_optimizer(model, leaves, replica_dedup={"dedup_size": {"expert": 2}})`。

#### 更新和通信

- 优化器在接入时确定参数分配策略。Muon 使用 Whole，按整参数分配并保留矩阵运算所需的 shard 通信。HP 和 Torch AdamW、稠密 SGD 使用 Flat，按连续区间分配。原生 FP32 参数直接使用模型存储。关闭 `fp32_main_params` 时只分摊状态。
- 每步只更新一次本卡负责且有梯度的参数。副本同步使用模型精度，Flat 用 AllGather，Whole 用广播。
- `overlap_dedup_gather` 默认为 true。在 CUDA 或 NPU 动态图训练中，副本同步在独立流上执行，可与同一步内后续独立更新并发。图模式参数视图、CPU 和未声明分阶段能力的自定义策略工厂沿用同步更新。Muon 的 `muon_overlap_shard_comm` 仍独立控制 shard 域流水线。
- 每个独立阶段或叶更新后即可提交副本同步。存在优化器 step 钩子或自定义更新回调时，等整条链完成后再提交。Whole 按窗口和来源副本广播。Flat 直接使用规划的桶和偏移，非均匀切分时补齐发送缓冲并只回填有效区间。
- `OptimizerPipeline` 为每个叶划分最多四个阶段，逐阶段调用原生 `step()` 并提交同步。Whole 保留完整窗口。Flat 在本地区间第一次发送前只更新一次，即使该区间跨多个桶。所有 rank 按相同顺序提交，包括本地空阶段。各阶段共享逻辑状态，组步数只推进一次，DCP 和调度器不依赖阶段数。Muon 阶段内合并更新可能带来浮点差异。各 rank 应一致地注册钩子。
- 第三方优化器可通过 `ShardingPolicy(..., supports_staged_step=True)` 声明支持。默认关闭。要求更新独立、按需创建状态、保留参数身份与组顺序，空组同样推进组步数。第三方 FSDP 提供复制组与已归约梯度后，通信可与后续阶段并发。无需给第三方 FSDP 增加读取钩子。
- `bucket_size_mib` 默认 128 MiB，仅限制 Flat 单次 AllGather 在每卡聚合后的输出，包含非均匀切分的填充。每卡发送缓冲上限为该值除以更新子组大小 R，另占显存。R=4 时，每卡最多发送 32 MiB，接收结果最多 128 MiB。Whole 单次广播默认最多传输 256 MiB。更大的本地分片会分多次广播，归属副本不变。
- 大型稠密权重可跨多个桶。每卡只更新所拥有的连续区间一次，按桶分段传输。调整桶大小不改变优化器状态或 DCP 分片。Host Engram 表使用独立的 CPU SparseAdam。
- Trainer 和独立训练循环均调用 `optimizer.step()`。返回前，调用流等待本步所有副本写入，随后可在该流上直接读取权重、更新 EMA 或保存断点。
- 独立循环应在 HSDP 包装后构建优化器。下面假设已初始化进程组，`model` 和 `restored_model` 具有相同的布局。调用方负责在 step 前完成梯度同步、反缩放、裁剪和全局一致的跳步判断。各副本对梯度是否为 None 必须有一致结论。普通张量保持本地更新，可通过 `replica_groups={参数名: 进程组}` 指定复制域。布局有多个候选复制轴时需要显式消歧。

```python
import torch
from hyper_parallel.core import distributed_checkpoint as dcp
from hyper_parallel.core.optimizer import OptimizerLeaf, build_sharded_optimizer

def make_optimizer(model):
    params = [p for p in model.parameters() if p.requires_grad]
    leaf = OptimizerLeaf(torch.optim.AdamW, [{"params": params, "lr": 1e-4}])
    return build_sharded_optimizer(model, {"adamw": leaf}, fp32_main_params=True)

optimizer = make_optimizer(model)
optimizer.zero_grad()
loss_fn(model(inputs), targets).backward()
optimizer.step()
dcp.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint_id=path)

restored = make_optimizer(restored_model)
target = {"model": restored_model.state_dict(), "optimizer": restored.load_template()}
dcp.load(target, checkpoint_id=path)
restored_model.load_state_dict(target["model"])
restored.load_state_dict(target["optimizer"])
```

所有 rank 共同调用 HP DCP。优化器字典只含本地视图，DCP 按原参数名和全局块选写，多个子组共用一份逻辑数据。无需在保存前聚合 FP32 主权重。异步保存用 `dcp.async_save`，在退出或使用检查点前等待 `persist_completion.result()`。精确续训还需恢复调度器、数据进度和随机数状态。缺少主权重或必要状态时严格恢复会报错。仅恢复模型后可调用 `reload_model_params()` 重新初始化主权重。

内置优化器和第三方优化器通过同一套 [`ShardingPolicy`](../api/api_reference.zh.md#optimizerpipeline-和-shardingpolicy) 描述去冗余行为。不同参数组需要不同的状态时，可传入 `states(group)` 函数。例如，SGD 只为启用动量的参数组声明 `momentum_buffer`。

第三方优化器通过 `OptimizerLeaf(factory, groups, policy)` 声明能力。工厂接收本地组，须接受空参数列表。`ShardingPolicy` 的 `states` 按状态名映射到 `StateSpec.like_parameter()`、`scalar_per_parameter(dtype)` 或 `custom(dtype=..., allocate=..., project=...)`。自定义投影须返回与本地状态同形并携带 DCP `chunk_info` 的张量。只有各元素独立更新时才能声明 flat。跨参数统计和特殊通信须由适配器实现。当前不支持在这条路径组合优化器 swap、持久量化权重、在线进程恢复、交错或不规则分片，以及需要重新执行前向的 closure。

## gradient scaling factor + clip_grad

```python
from hyper_parallel import fully_shard, init_device_mesh

mesh = init_device_mesh("npu", (dp_size,), mesh_dim_names=("dp",))
model = fully_shard(model, mesh=mesh)

# 设置梯度缩放因子
model.set_gradient_scaling_factor(scale_factor=0.5)

# clip_grad 增强：对齐 clip_grad_norm_ reduction 与各 grad 的 process group
# 确保在混合并行场景下 clip_grad 正确工作
```

---

## 性能建议

1. **Muon 参数选择**：通常将大型 projection 层参数分配给 Muon，embedding/bias/norm 分配给 AdamW
2. **学习率配置**：Muon lr 通常比 AdamW lr 大（如 0.02 vs 3e-4）
3. **warmup**：建议使用 warmup_steps，从 0 线性增加到目标 lr
4. **weight_decay**：AdamW 的 weight_decay 建议设为 0.1
5. **与 FSDP 配合**：FSDP 下优化器状态自动分片，无需额外配置

## Sinkhorn and DeepSeek-V4.1 head-wise Muon

`hyper_parallel.core.optimizer.sinkhorn.Sinkhorn` is an independent
`torch.optim.Optimizer`. It maintains FP32 momentum and balances dense 2D
updates using row/column statistics. It has no weight decay. `steps` must be
positive and odd; `correction` multiplies the configured learning rate.

For distributed parameters, Sinkhorn reduces statistics along the mesh axes
that shard the corresponding matrix dimension. Replicated axes do not
participate in these reductions. Each HSDP replica retains its own momentum;
there is no replica ownership or parameter broadcast. Gradients must already
be reduced, and all shards of a matrix must agree on gradient presence.
Sparse gradients and Partial parameter/gradient layouts are unsupported.

The existing factory accepts optional keyword-only `sinkhorn_params` and
`sinkhorn_kwargs`, alongside the existing Muon and AdamW arguments:

```python
optimizer = get_hyper_optimizer(
    model,
    muon_params=matrix_params,
    adamw_params=scalar_params,
    sinkhorn_params=embedding_params,
    sinkhorn_kwargs={"lr": 2.6e-4},
)
```

The YAML builder `hyper_parallel.components.optim.Sinkhorn` partitions
trainable parameters by identity: embeddings and output heads go to Sinkhorn,
other matrices to Muon, and remaining parameters to AdamW. Normalization
parameters use AdamW regardless of dimensionality. Each optimizer config may
supply `param_patterns` to override routing; conflicting selectors across tied
aliases are rejected. `sinkhorn_config.param_groups` supplies nonoverlapping
pattern-selected overrides, such as a different embedding learning rate.
Frozen parameters and `excluded_param_ids` are excluded. Host sparse tables
must remain excluded and managed by their existing sparse optimizer.

This new builder applies AdamW decay to normalization weights by default;
biases, ordinary scalar/vector parameters and explicitly named scales do not
decay. `no_decay_params` overrides those exclusions. Existing AdamW and Muon
builders retain their original defaults.

DeepSeek-V4.1 supplies its own callback through
`hyper_parallel.models.deepseek_v41.adapter.optim.headwise_muon.build_reshape_fn`.
It takes `attention_head_dim` and `indexer_head_dim` and returns a callable for
Muon's existing `reshape_fn` option. The callback produces shared-storage head
views for attention `q_b_proj`/`kv_proj` and indexer `q_b_proj`/`wk`; other
parameters use the original matrix shape. Widths must match the actual model,
including cropped models. No head-wise options are added to the core Muon API.

See the [text example](../../examples/training_demo/deepseek_v41/train_deepseek_v41_online.yaml)
and [VLM example](../../examples/training_demo/deepseek_v41/train_deepseek_v41_vlm_online.yaml)
for nested callback configuration and Engram parameter groups. The examples
configure optimizer hyperparameters; they do not reproduce the report's full
training schedule. Resume with the same optimizer partition and head layout.

## 可选 Gram Newton-Schulz 后端

通过 `muon_ns_backend` 选择带 Quack 加速的 Gram NS：

```python
optimizer = get_hyper_optimizer(
    model, muon_params, adamw_params,
    muon_ns_backend="gram_quack",
)
```

| `muon_ns_backend` | 执行路径 |
| --- | --- |
| `native`（默认） | 使用原生 Muon NS 或已配置的 `zeropower_fn`。 |
| `gram` | 在 CPU 和 CUDA 上使用上游 Torch 算子。 |
| `gram_quack` | 在 Hopper／Blackwell CUDA 上对符合条件的矩阵使用 Quack，CPU 和其他 CUDA 设备走 `gram` 路径。 |

两个 Gram 选项均依赖 `gram-newton-schulz`，支持 CPU 和 CUDA 输入。
传入 NPU 张量会报设备错误，依赖加载、编译或执行失败也会直接报错。

工厂从实际生效的 Muon 参数组读取配置，包含默认值、`muon_kwargs` 和参数组覆盖值，
自动沿用 `legacy`、`asym5` 或 `custom` 系数及 epsilon，并绑定各组所需的最长迭代序列。
各组步数可以不同，但系数前缀必须一致、epsilon 必须相同；不兼容配置或同时传入
`zeropower_fn` 时会报错。没有 Muon 参数时不会加载可选依赖。自动构造使用默认
restart `(2,)` 并关闭编译。可以通过下方的手动工厂自定义 restart、kernel 选择和编译。

Muon 通过 `zeropower_fn` 接收计算回调，也可以经
`get_hyper_optimizer(..., muon_kwargs={"zeropower_fn": callback, ...})` 传入。
使用 `hyper_parallel.components.functional.make_gram_newton_schulz` 适配
Dao-AILab 的可选 Gram NS 包，安装及完整示例见
[functional 文档](../../hyper_parallel/components/functional/README.md#gram-newton-schulz-for-muon)。

工厂显式绑定系数、正数 epsilon 和 restart 位置；Muon 使用 `ns_variant="custom"`
并传入同一份系数及 epsilon。现有回调只接收 `steps`，不接收参数组的系数和 epsilon，
因此各组必须共用绑定配置，步数可以不同。仅在明确选择该后端时创建回调，其他场景
保留 `zeropower_fn=None`。显式选择后端后的错误直接抛出。

上游使用 FP32 归一化、FP16 迭代，与当前 Muon 通常采用的 BF16 NS 路径存在数值差异。
需要针对实际负载验证更新精度和训练收敛，并将预热后性能与首次编译耗时分开测量。
恢复 checkpoint 前，需要使用相同后端及 NS 配置重建回调。加载优化器参数组不会重新
绑定回调，也不会恢复编译缓存。
