# MoE 模块与训练特性

本页说明新的 `Gate`、`GroupedExperts` 和共享专家如何组合。
专家接口和张量约定见 [GroupedExperts 模块说明](grouped_experts/README.md)。
仅替换专家不会自动替换原生 gate；gate 的替换需在配置中单独声明。
下面介绍公共 Gate 的开关语义；模型接入新 Gate 时须传入模型级训练配置。
`Gate(..., megakernel=True)` 选择 MegaGate（兼容 `implementation="mega"`）。公共模块可直接接管
具有兼容路由配置、`weight`、`bias` 和可选 `bias_vl` 的原生路由器，保留参数身份和 checkpoint 名称。
已有 `tokens_per_expert[E]` 或 `[2,E]` 计数保持原形状；两行计数分别记录文本和图像的实际派发。
默认辅助损失使用无偏 scores 的 TopK，保留 V4.1 原生口径；开启 fix-router 后使用最终派发 IDs。
这些兼容逻辑由公共 module 实现，无需在模型 adapter 中增加接口。
旧 Router 仍按各模型自己的参数映射和实现执行。
仅替换 `mlp.experts` 不会把旧 router 的训练逻辑迁移过来。

## 职责与文件位置

| 职责 | 实现位置 | 职责 |
| --- | --- | --- |
| Gate | [moe/router.py](router.py) | logits、learned TopK、fix-router；返回 logits/weights/实际 IDs |
| 训练状态 | [GateModule](router.py) | `aux_loss` / `seq_aux_loss` / `global_aux_loss`、选择 bias、mask/sequence metadata、并行资源绑定 |
| 负载均衡公式 | [losses/aux_loss.py](../../losses/aux_loss.py) | `load_balancing_loss`、`sequence_load_balancing_loss`、`global_load_balancing_loss` |
| 负载与更新 | [moe_utils.py](moe_utils.py) | backward 计数、跨层合并同步、step bias 更新 |
| 指标与更新 | [MoEMonitorCallback](../../../trainer/callbacks/moe_monitor_callback.py) | 微批前向后跨层合并指标归约，optimizer step 后更新 bias 并重置全局计数 |
| 共享专家 | [shared_expert.py](shared_expert.py)、[shared_expert_overlap.py](shared_expert_overlap.py) | 共享计算与普通 EP dispatch 的组合 |

旧 `modules/gate.py`、`router.py`、`shared_expert.py`、`moe_utils.py` 已删除。
路由统一为 `moe/router.py` 中的一个 `Gate` family，普通和 MegaGate 分别是 `local`、`mega` 成员。
`GateModule` 直接管理训练状态，不再使用 `RouterTrainingMixin` 或单独的 `router_training.py`。
统一返回 `logits、weights、indices`；需要当前派发计数时可对 `indices` 使用 `torch.bincount`。
旧 MoE 示例中的独立 Router 保留；各模型的分组选择等原生路由计算保持原有路径。
用户继续从 `hyper_parallel.components.modules` 导入公开模块。新组件不依赖 Trainer；独立循环可直接调用同步更新函数。
V4.1 的 adapter 继续传递模态 mask；替换后的公共 Gate 管理双行计数、偏置更新及 aux-loss。
原生 gate 的调用接口和更新时机保持不变。

## 开关与执行顺序

以下路由训练字段位于 `model` 配置下，彼此同级；不要放入 `GroupedExperts` 的 `plan_overrides.replace.implementation` 中。
独立使用 Gate 时，也可在传给 `Gate(config=...)` 的配置对象中设置：

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `moe_router_force_load_balancing` | `False` | 保留 learned weights，替换实际派发 IDs |
| `moe_router_load_balancing_type` | `"seq_aux_loss"` | 负载均衡类型，支持单个字符串或列表（对齐 Megatron）：`"none"`、`"aux_loss"`、`"seq_aux_loss"`、`"global_aux_loss"` |
| `moe_aux_loss_coeff` | `0.0` | 辅助负载均衡损失系数，支持单个浮点数或与 `moe_router_load_balancing_type` 等长的列表；0 关闭 |
| `moe_router_enable_expert_bias` | `moe_router_bias_update_rate > 0` | 独立开启/关闭 aux-loss-free 专家偏置（支持 `enable=True, rate=0` 冻结偏置） |
| `moe_router_bias_update_rate` | `0.0` | aux-loss-free step 更新幅度；0 不更新 |

这些是 Megatron 的 Python 配置字段；对应 CLI 参数分别为 `--moe-router-force-load-balancing`、
`--moe-router-load-balancing-type`、`--moe-aux-loss-coeff`、`--moe-router-enable-expert-bias`、
`--moe-router-bias-update-rate`。本仓 YAML 使用下划线字段。
强制均衡沿用 HP 的确定性派发规则。辅助损失的计算方式见下文。

新配置统一使用以上名称；历史短名称和 `router_*` 字段作为读取兼容，
同一配置对象同时包含新旧字段时，以新字段为准。
HF 的 `router_aux_loss_coef` 属于 enclosing model 的原生 loss，不作为新 sequence aux-loss 的隐式启用系数。
两个系数默认均为 0；这保留 Megatron 参数名称，同时使本仓的新训练特性默认关闭。

系数须为有限非负数，开关须为 bool。构造 context 的 `module_configs`
按最近 owner 到根的顺序提供配置，优先于单独的路由维度配置。

```text
projection → 无偏 scores → 加 correction bias 选 learned IDs → 取 learned weights
                ↓                                      ↓
        默认 aux-loss 用 TopK(scores)       fix-router（开启时只替换 IDs）
                                                       ↓
                            最终 IDs → backward 负载计数 → experts dispatch
                                ↓
                     开启 fix-router 时用于 aux-loss
```

Gate 的权重归一化和 scaling 顺序保持不变。
correction bias 不进入最终 weights。fix-router 也不重新从固定专家位置 gather weights。
默认 aux-loss 使用 `topk(scores)` 的 IDs，忽略选择 bias；开启 fix-router 时改用最终派发 IDs。
aux-loss-free 的负载计数始终使用真正送给专家的 IDs，包括选择 bias 和 fix-router 的效果。
固定路由改变训练算法，只适合负载/通信实验；训练精度对照应关闭它。

### fix-router

[balanced_expert_indices](router.py) 沿用已有 owner-major 均匀目的模式。
全局专家数 `E`、物理 EP owner 数 `P`、`C=E/P`，flatten slot `s` 的目的为：

```text
(s % P) * C + (s // P) % C
```

例如 `E=8,P=4` 为 `0,2,4,6,1,3,5,7`。要求 `P` 整除 `E`。
绑定时 `P` 从现有 EP mesh 取得，包含 TP-extend-EP；未绑定的单卡组件按 `P=1`。

### aux-loss（`aux_loss` / `seq_aux_loss` / `global_aux_loss`）

三种辅助损失的计算公式对齐 Megatron-LM（[Router](https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/megatron/core/transformer/moe/router.py#L663-L859) 和 [Switch 损失](https://github.com/NVIDIA/Megatron-LM/blob/9c48e9786aed7a7bfe1e716d8af14d9507b379d2/megatron/core/transformer/moe/moe_utils.py#L153-L192)），包括变长序列和变长微批。
本版本直接使用新公式，未保留旧的变长归一化选项。模型沿用原有系数时，变长输入的辅助梯度可能改变。

设专家数为 `E`，每个 token 选取 `K` 个专家，`C` 为专家分配次数，`S` 为当前有效 token 的归一化路由概率之和。
每个 Switch 项为 `E × sum(C × S) / (K × T²)`，其中分母使用的 `T` 至少为 1。全掩码输入的损失和梯度均为零。

| 类型 | 分配计数与概率 | 归一化长度 |
| --- | --- | --- |
| `aux_loss` | 当前微批内按专家统计 | 当前微批有效 token 数 |
| `seq_aux_loss` | 分别计算每条序列的 Switch 项，求和后除以批大小 `B` | 所有序列共用 `max(整批有效 token 数 // B, 1)`，向下取整 |
| `global_aux_loss` | 本步累计全局专家计数除以已处理微批数 `ga_steps`，配合当前微批的全局概率和 | 当前微批跨 DP 和 token 分片的有效 token 数 |

`token_mask=True` 表示有效 token。Router 与 Megatron 一样按物理 batch 行计算 `seq_aux_loss`，全部被 mask 的行仍计入 `B`。
`[T, H]` 和 `[1, T, H]` 都按一行计算。即使一行打包了多篇文档，`sequence_ids` 和 `num_sequences` 也不会拆分该行。
要对多个样本分别计算，请保留 `[B, S, H]` 的 batch 维，沿序列分片的各 rank 必须保持相同的行数和行顺序。
直接调用 `global_load_balancing_loss(..., top_k=K)` 时须显式提供 `top_k`。

例如两个专家、`K=1`，所有有效 token 的路由概率均为 `[0.8, 0.2]`，都选专家 0。
同一批两条序列有效长度为 3 和 1 时，`seq_aux_loss` 为 2.0。两个微批依次有 3 和 1 个有效 token 时，第二个微批的 `global_aux_loss` 为 3.2。以上均未乘系数。

### 指标同步

Gate 前向归约训练需要的专家计数，保留与计算图分离的局部监控值。Trainer 在每个微批的 `postforward` 中调用
`MoEMonitorCallback.sync_aux_loss_metrics()`，按实际通信组组合、设备和数据类型跨层打包，每个桶沿每个统计轴归约一次。
`aux_loss` 与 `seq_aux_loss` 可共用 CP、TP 桶，`global_aux_loss` 还包含 DP。相同输入重复读取指标不会发起通信。

独立训练中，如需分布式指标，请在所有参与 rank 上于前向后、下一次前向前调用该方法。仅在打印日志的 rank 上调用会导致通信不匹配。
有待归约项时，`gate.last_aux_loss` 暂为 `None`。同步后，`last_aux_losses` 按类型提供各自统计域的完整未加权指标，`last_aux_loss` 为它们的和。
无分片时可直接读取。不需要监控的独立循环可省略指标同步。

辅助梯度由 `aux_loss_auto_scale(weights, loss, coeff=coeff, scale_reduce_groups=...)` 注入，**不要将监控值再加到训练损失**。
同一微步中，`aux_loss_scale_context` 按通信组组合缓存反向标量倍率，避免逐层重复归约。

### 激活重算与适用范围

在 eager 模式下，用 HyperParallel 的 `checkpoint` 或 `checkpoint_wrapper` 包装包含 Gate 的 block。
支持 `use_reentrant=False` 和 `use_reentrant=True`。每个 block 调用一次 Gate，采用一个 `aux_loss_scale_context`，执行一次反向传播。
可以在同一 Gate 上组合多种辅助损失，也可以对多个独立 block 分别启用重算。

- 普通 Gate 在路由排除区外将输入转为 FP32。重放可以重新生成该输入，避免为 Router 单独保留整份 FP32 输入激活。
- Gate 和 MegaGate 内部使用 [checkpoint_exclude_wrapper](../../../core/activation_memory/api.py) 保存路由结果。投影、派发 TopK、辅助损失 TopK、计数和指标记录均只执行一次。重放复用原始前向的专家 ID 和权重，梯度通过排除区保留的计算图回传。
- MegaGate 保留输入 dtype，继续通过 `moe_router` 选择后端。重算策略不改变融合算子的输入契约。
- 公共辅助损失缩放函数仍通过 `get_resource()` 保存缩放状态引用，使参与重算的 Attention Indexer 在反向工作线程中取得主任务的实际倍率。

当前负载均衡适配有以下限制。

- 不支持流水线并行（PP）、同一 block 调用多个 Gate 或重复调用同一个 Gate。请按层分别包装。
- 不支持嵌套 checkpoint、嵌套排除区域或同一前向多次重放，包括分离求输入与权重梯度（dX/dW）以及保留计算图后分次求导。
  不要将 Gate 单独列入 `selective.recompute`。路由已内置排除，请勿在外层对 Gate 再配置 `exclude_region.save`、`exclude_region.swap` 或手动套用排除包装。
- 公共 Gate 和 MegaGate 采用普通 TopK，不提供分组路由。需要分组选择的模型应沿用模型原有的路由实现。

### aux-loss-free

公共 Gate 使用 FP32 `bias[E]` 作为选择状态，不参与 optimizer 梯度。
`tokens_per_expert[E]` 为 int64、非持久化计数。替换源提供 `[2,E]` 时，按 `image_mask` 分别记录文本和图像，
并更新 `bias` 与可选 `bias_vl`；没有图像 mask 时计入文本行。
在公共 eager Trainer 管理的原始训练前向中，Gate 按最终 Top-K 专家 ID 和有效 token 掩码直接累计到计数器。
每次选择记一次，权重大小、梯度是否为零以及后续是否使用该分支都不改变计数。推理、无梯度探测和 HP checkpoint 重放不重复计数。
这里衡量路由选择次数，无法推断专家内核是否实际执行。例如自定义模型只用 logits 构造损失时，已选中的专家仍计入偏置统计，
但挂在 weights 上的辅助梯度不会触发。普通 MoE 将 weights 和 indices 一起交给 experts，统计结果与原流程一致。
没有调用 `begin_microbatch()` 的独立 Gate、PP 及编译路径仍在 weights 参与反向时累计。
每个逻辑 optimizer step 完成后按以下公式更新偏置。

```text
bias += rate * sign(total_assignments - E * expert_assignments)
```

随后清零计数，全零计数不更新。恢复 checkpoint 时保留 bias、重建零计数。

V4.1 在模型 adapter 中保留 `tokens_per_expert[2,E]`（文本、图像）以及 `bias` / `bias_vl`。
模型将文本、图像映射到独立计数区间，用同一个公共负载累计函数处理 `token_mask`，再调用模型侧的
`update_modality_bias`，由它分别复用 `update_router_bias` 更新两套偏置；缺失模态不更新。
公共训练状态不读取 `v41_vision_enabled`。
MegaGate 原有 `vision_enabled` / `image_mask` 融合算子接口保留，模态分别更新仍由模型负责。

```python
from hyper_parallel.components.modules.moe.moe_utils import update_router_bias
from hyper_parallel.models.deepseek_v41.adapter.aux_loss import update_modality_bias

update_router_bias(bias, counts, rate)  # 普通场景：counts[E]
update_modality_bias(bias, modality_counts, rate, vision_bias=bias_vl)  # V4.1：counts[2,E]
```

两个函数都只更新偏置；同步和 step 后计数清零仍由原调用流程负责。

## 每个微批前向末尾的辅助损失计数

Text/VLM Trainer 的 eager、PP=1 训练会自动应用以下优化，无须修改 YAML。
流水线、编译模式以及单独执行反向的 DiT 保持原有路径。

公共 Gate 和 MegaGate 会合并跨 rank 分区的
`aux_loss`、`seq_aux_loss` 和 `global_aux_loss`。每层保留本地概率和、分派计数。
每个微批前向结束时，按设备、有序通信域组合打包各层计数，每个通信轴做一次 SUM。
例如 20 层共用 CP 时，20 次计数归约变为 1 次。若同时跨 CP 和 TP 分区，每个轴各做 1 次。
全局损失含额外 DP 轴时单独打包。反向使用归约后的计数作为本地概率和的导数权重，
已有的 `_AuxLossAutoScaler` 直接连接可导的本地概率和，按主损失倍率和配置系数注入梯度。
日志使用独立的未加权数值。归约后，每层将多种目标求和，再对本微批有指标的层取平均。
标准 Trainer 的 `training/router_aux_loss` 按本步有指标的微批取算术平均，零值参与计算，未调用的层不沿用上一微批的结果。
该指标不加入主损失。指标归约与反向倍率的缓存归约独立保留。
组为空时走原计算。所有 rank 的 Gate 调用次序和统计形状必须一致。

HyperParallel checkpoint 已将路由主体排除在重算之外，输入转换仍可重算。
旧模型自带的 router 和返回 router logits 后计算的整模型损失保持原有行为。
计数完成前请勿读取分布式指标或在模型内部发起反向。

辅助损失的计数在每个微批前向结束时归约，反向需要使用其结果。
专家偏置使用实际分派，只在最后一个微批前向后提前发起归约，优化器更新后才等待并写回。
两种统计独立启用，关闭其中一项不影响另一项。

## 与并行、FSDP 的组合

新 Gate 自己声明完整复制参数、无额外 token 边界和 `bind_parallel` 协议。
family 的布局提供者只声明所有权；公共 binder 自动调用 `GateModule.bind_parallel`，
在该方法中直接绑定既有 mesh 和统计 group，不创建新组。

| 内容 | 汇总范围 |
| --- | --- |
| `aux_loss` / `seq_aux_loss` | CP，以及实际切分 token 的 TP；不混合不同 DP 样本 |
| `global_aux_loss` | DP、CP，以及实际切分 token 的 TP，并在梯度累积微批间累积、step 末清零 |
| `loss-free` step 负载计数 | DP、CP，以及实际切分 token 的 TP（`MoEMonitorCallback` 按形状跨层 `stack` 合并为单次 all-reduce） |
| EP payload | 不再作为一个额外统计轴，避免与 DP/TP 重叠计数 |

SP 或 TP-extend-EP 使用 TP token 切片；传入完整 token metadata 时按相同 TP rank 对齐。
已是本地 shape 的 metadata 原样使用。`sequence_partition_groups=None` 使用绑定值，显式 tuple 可覆盖。
源 token 统计在 dispatch 前完成；不手工 unshard，不改变训练主流程的 FSDP 预取。

## 构造与使用

模型整改后的配置形式保留为：

```yaml
model:
  # 保留原模型 target；该模型须先完成新 Gate 的代码接入
  moe_aux_loss_coeff: 0.0001
  moe_router_bias_update_rate: 0.001
  moe_router_force_load_balancing: false

plan_overrides:
  - match: 'model.layers.*.mlp.experts'
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.GroupedExperts
        megakernel: false
        moonep: false
```

模型在构造新 Gate 时传递模型级 config，维度和原有 routing 语义由模型自己映射：

```python
from types import SimpleNamespace
from hyper_parallel.components.modules import Gate

routing_config = SimpleNamespace(
    hidden_size=model_config.hidden_size,
    num_experts=model_config.num_experts,
    top_k=model_config.num_experts_per_tok,
    scoring_func='sigmoid',
    routed_scaling_factor=1.0,
    normalize_topk=True,
    initializer_range=0.02,
)
self.gate = Gate(config=routing_config, context={'module_configs': (model_config,)})
```

这部分属于后续模型整改；本次不为旧模型追加替换父层 forward 的 adapter。
单组件用户也可直接在 `routing_config` 中设置上述 `moe_*` 字段，不需要上层 config 或 Trainer。

自定义训练循环应为每个微批创建一个 `aux_loss_scale_context()`，让所有层和重算块共享它，直到该微批反向结束。
在主损失加权前调用 `bind_aux_loss_scale(loss)`。不要跨微批复用上下文，否则可能沿用上一微批的倍率。
省略上下文或逐层创建上下文会使分片辅助损失逐层归约反向倍率。例如 8 层各使用相同的 CP、TP 两个组时，
`seq_aux_loss` 每微批的反向标量归约会从 2 次增加到 16 次。监控回调不负责缓存反向倍率。

独立训练循环（`router` / `experts` 已构造并按需绑定）：

```python
from hyper_parallel.components.losses.aux_loss import aux_loss_scale_context, bind_aux_loss_scale
from hyper_parallel.trainer.callbacks.moe_monitor_callback import MoEMonitorCallback

monitor = MoEMonitorCallback(router)  # 多层训练时传入整个模型，在循环外构造一次
optimizer.zero_grad()
for hidden in microbatches:
    with aux_loss_scale_context():
        _, weights, ids = router(hidden)
        output = experts(hidden, ids, weights)
        loss = criterion(output)
        bind_aux_loss_scale(loss)
        monitor.sync_aux_loss_metrics()
        metric = monitor.last_mean_aux_loss
        (loss / len(microbatches)).backward()
optimizer.step()
monitor.on_step_end()
```

每次参数更新后调用一次 `on_step_end()`，统一同步偏置和重置 `global_aux_loss` 计数。
也可注册 optimizer post-hook，或手动调用 `sync_and_update_expert_bias(router)` 后再执行 `router.reset_global_aux_loss_tracker()`。
三种步末调度方式只选一种。

非流水线的 eager Trainer 会自动对已绑定统计组、启用偏置更新的公共 Gate 和 MegaGate 使用异步同步。
最后一个微批先完成 Aux 计数和指标的同步归约，再打包各层已经累积完整的整步专家计数。
相同通信域、设备和类型的各层共用一次归约，完整正交轴优先复用 WORLD 或已有的 DP×CP 组。
其他布局保留逐轴依赖，最后一个轴异步发起。优化器更新后才等待并写回偏置。
图模式、流水线、未绑定的路由器和自定义统计逻辑保留步末同步。

异步通信只持有一份打包的计数缓冲区。所有桶等待成功后才更新偏置，失败时丢弃结果。
`guard_router_step` 只包裹 Base、Text 和 VLM 的整步入口，在训练失败时排空通信并清零路由状态。
独立调用 `prepare_micro_step()` 和 `forward_backward_step()` 的自定义循环需要在放弃本步时调用 `moe_monitor.abort_router_step()`。
每个 Gate 实例在一个原始微批内只能调用一次。循环复用同一 Gate 的模型会在第二次调用时报错。
请使用 HyperParallel 的 checkpoint。原生 `torch.utils.checkpoint(use_reentrant=True)` 的前向在 no_grad 下执行，不支持此优化。

## 共享专家的双阶段通信掩盖

新专家族默认 `overlap_shared_expert=True`。开关传给 EPContext；MoonEPContext 直接继承 EPContext。
模型的 forward、路由接口以及 dispatch/combine 入参保持原有形式，不再传入计算回调。

```yaml
plan_overrides:
  - match: 'model.layers.*.mlp.experts'
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.GroupedExperts
        megakernel: false
        moonep: false
        overlap_shared_expert: true
```

公共 `bind_parallel_modules` 在布局后、激活包装/FSDP 前绑定同一 MoE 下的 SharedExpert 成员。
绑定仅借用共享模块，不复制参数、不改 checkpoint 名称、不改写模型 forward。
MoE 的原始调用仍是 `routed = self.experts(...)`，随后 `shared = self.shared_experts(hidden_states)`。

```text
MoE pre-hook 保存本次原始 tokens
→ counts 交换
→ dispatch 发起异步 payload all-to-all → shared(..., stage="fc1")
→ 接收端 permute / routed GMM
→ combine 发起异步 payload all-to-all → shared(..., stage="fc2")
→ 来源端 unpermute
→ 模型正常调用 shared_experts，消费本次已计算结果
→ 原有 shared gating / mask / merge
→ MoE post-hook 清理状态
```

**FC1 掩盖 dispatch，FC2 掩盖 combine**。counts 交换保持原流程。
两个阶段均使用共享模块的正常调用，保留其 FSDP hooks；最后取结果时不再执行第三次共享 forward 或 gather。
不手工 unshard、不保存权重副本。共享 FC1 的中间结果在 FC2 后释放；最终输出在模型消费后移出缓存。
调用状态通过 ContextVar 隔离，正常退出和异常退出均清理，不跨 microbatch 复用。
共享专家先于 routed experts 执行时保留原来的串行顺序。

SharedExpert 复用 `stage="fc1"`、`stage="fc2"`：FC1 返回激活后的 `[..., I]`，FC2 返回原有 Tensor
或 `(output, bias)`。激活、bias 和 dtype 顺序沿用完整 forward，原有共享门控与合并仍由模型执行。
未迁移的原生共享模块没有此协议时保留串行路径，不猜测其激活或投影语义。
EP=1、没有共享专家以及 MegaKernel 成员均不启用这套分阶段调度。
后端没有非均匀异步交换时仍沿用同步 fallback，不保证实际掩盖收益。

完整 MoE 的 Torch/Hyper checkpoint 会重新建立本次状态。
只 checkpoint experts 的非重入场景使用 Hyper checkpoint 的已有 invocation resource 保存原始共享输入的 shape，
在 replay 时从恢复的 experts 输入重建阶段，不额外保留原始激活。直接使用 Torch checkpoint 包住 experts 时应提供
相应 recompute context，或覆盖整个 MoE。
只 checkpoint experts 的重入场景在 no-grad 前向中保留串行共享计算，避免共享专家丢失梯度。
FC1/FC2 抛错时等待该阶段已发起的 payload，再传递原异常。

独立组件无需 Trainer，可在包装 FSDP 前调用
`ep_context.bind_shared_expert(moe_module, moe_module.shared_experts, moe_module.experts)`；不需要修改模型 forward。

SharedExpert 随机初始化对齐 Megatron MLP：FC1 使用 `N(0, init_method_std)`，FC2 使用
`N(0, init_method_std / sqrt(2 * num_layers))`，默认 `init_method_std=0.02`，bias 清零。
全局层数由构建器通过 `context["num_layers"]` 传入；独立使用时在配置中提供 `num_layers`
或 `num_hidden_layers`。示例单层配置显式使用 `num_layers=1`。
该规则只用于随机初始化，采用已有模块或加载 checkpoint 不会重置已加载的投影。
保留 separate 源布局且未配置 clamp/FP32 激活时，共享 FC1 直接执行源 `act_fn(gate_proj(x)) * up_proj(x)`。

## 验证边界

CPU UT 检查新 Gate 的真实路由统计、aux 梯度、mask、累积、checkpoint、统计组、
兼容导入与共享分支调度，保留旧模型 aux-loss 回归。
NPU 通信与 GMM 的 EP+FSDP 二进制精度、10/1000 step 训练和性能验收需要另行实机完成；
CPU 替身通过不代表这些验收已经完成。

## `moe_utils` 的职责

`router_sharding` 是本次新增，原 Gate 注册没有这项布局声明；旧模型主要使用模型外层切分模板。
它声明 Gate 的全部参数在计算轴复制，不创建 token 重新分布边界，FSDP 存储切分仍由主流程负责。
Gate 通过 `bind_parallel` 绑定并行信息。

| 方法 | 输入和输出 | 用途 |
| --- | --- | --- |
| `local_router_metadata` | 全局或本地 mask/sample IDs → 本地 token 元数据 | 将 TP 切片前的元数据与当前 router token 对齐 |
| `router_sharding` | 最终 module → `ModuleShardingSpec` | 声明复制参数与非通信边界 |
| `validate_router_layout` | module、最终 sharding → 校验结果 | 防止用户覆盖为不完整参数所有权或额外 token 边界 |
| `_AccumulateRouterLoad` | weights、微批 counts、累加器 → 原 weights | 非受管路径在反向时累计一次 |
| `accumulate_router_load` | 实际 IDs、mask、weights → 保留梯度的 weights | 按最终 ID 累计 `[E]` 或 `[2,E]`，受管前向直接写入 |
| `update_router_bias` | bias、全局整数 counts、rate → 原位更新 | 按低于/高于均值的符号更新选择偏置，兼容 DTensor |
| `sync_and_update_expert_bias` | router、既有统计 group → 更新并清零 | optimizer step 后汇总唯一统计轴，调用 router 的更新方法 |

`routing_scores`、TopK 选择、`balanced_expert_indices` 统一放在 `router.py`；序列辅助损失在
`components/losses/aux_loss.py`；监控与 optimizer hook 在 `trainer/callbacks/moe_monitor_callback.py`。
工具文件不负责专家计算、dispatch/combine，也不重复规约已经覆盖的 EP group。

## 集合通信 MoonEP

```yaml
plan_overrides:
  - match: "model.layers.*.mlp.experts"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.GroupedExperts
        megakernel: false
        moonep: true
        moonep_replica_capacity: null  # 默认 E/EP；0 表示不允许远端副本
```

EP>1 选择 `MoonEPGroupedExperts`；EP=1 提醒并回退普通 GroupedExperts。`megakernel` 和 `moonep`
不能同时开启。capacity 是每个 rank 可执行的不同远端专家数量，不是 token 丢弃容量。
不足以容纳规划时明确报错，不丢 token、不静默改变路由。

调用链为：算法第一次 fused permute → 全局整数计数规划 → 必要权重副本 all-to-all →
slot dispatch → 接收端第二次 fused permute → 原 `compute_experts` → owner unpermute →
返回 all-to-all → 算法最终 unpermute/top-k 合并。共享 FC1/FC2 分别进入相同的 dispatch/combine 窗口。
两种 `routing_weight_mode` 均保持原来的概率应用位置，逻辑专家 ID 不随物理执行位置改变。

只交换本次实际需要的完整专家矩阵；临时 Tensor 的可微 all-to-all 和 index-select adjoint 将梯度加回
home 参数，之后才由原 FSDP/optimizer 消费。没有临时 Parameter、手工 unshard 或跨微批缓存。
规划保存在本次 forward 的局部字典中；checkpoint replay 根据相同路由计数确定性重建。

本版本参考 [PR #1485](https://github.com/mindspore-ai/hyper-parallel/pull/1485)、
[MoonEP/FSDP 分支](https://github.com/yaoyifanx/hyper-parallel/tree/moonep_with_fsdp_native_overlap_20261109)、
[官方规划参考](https://github.com/MoonshotAI/MoonEP/blob/master/tests/planning_reference.py) 和
[Kimi-K3 报告 §5.2.1、附录 E](https://arxiv.org/html/2607.24653v2)。默认容量采用 E/EP，保留最小迁移候选与
whole-deficit 回退；使用全部 home 行加本次需要的 remote 行作为计算表。

本次只实现基础集合通信：没有去冗余、跨调用预取、额外通信组或官方零拷贝融合通信。
整数直方图需要一次设备到 CPU 的规划同步；常规 autograd 会保留本次计算所需的临时权重，
未接入参考分支的全层共享副本内存池。动态划分专家 token 会改变权重梯度求和分组，
因此不能承诺 BF16 参数梯度与普通 EP 二进制相同；需按真实硬件的前反向与训练曲线分别验收。
旧模型的原生 gate 保留；只替换 experts 不会使新 Gate 的训练特性自动生效。
