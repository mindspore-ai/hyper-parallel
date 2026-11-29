# FSDP接入低精方案设计

## 1. 当前范围

本文逐步补充 HyperParallel 的 FSDP 低精方案，当前覆盖**优化器回写、FSDP 低精分片聚合，以及浮点检查点的保存与续训兼容**。
实现开关为 `fsdp_config.mxfp8_param_gather`，默认关闭；依赖 PR #1668 的统一 GroupedExperts 接口。

目标是将权重量化从前向执行过程移到优化器更新之后，为后续减少重复量化、复用存储和通信计算重叠提供条件。
本阶段统一使用 BF16 作为 MXFP8 量化输入；FP32 更新权重先临时转成 BF16，BF16 更新权重直接量化。
激活和梯度的低精计算不在本节展开。

## 2. 参数含义与当前代码

本文的“优化器权重”指优化器实际更新的参数，不包含 Adam 的动量、方差等优化器状态。
“原模型权重”指接入常驻 MXFP8 表示之前的模型参数；接入后，参与量化的模型计算权重将改为 MXFP8 表示。
除特别说明外，以下权重均指 FSDP 的本地分片。

| 配置 | 含义 |
| --- | --- |
| `optimizer.fp32_main_params` | 是否为 BF16/FP16 模型参数创建独立 FP32 主权重；模型参数已经是 FP32 时直接使用原参数，不重复创建 |
| `model_init_dtype` | 模型加载、物化后的参数类型覆盖配置，支持 `float32`、`bfloat16`、`float16`；为 `null` 时保留加载或初始化得到的类型 |
| `fsdp_config.mix_precision.param_dtype` | 当前普通浮点路径中 all-gather 输入及聚合后计算参数的类型，不决定优化器更新权重的类型 |

应按参数实际类型判断场景，不能只看 `model_init_dtype` 是否设置。
当前 Trainer 要求 `fp32_main_params=true` 时 `reduce_dtype='float32'`，并拒绝未开启 FP32 主权重的 FP16 模型参数更新。
下文按开关与原模型类型列出六种配置，其中关闭主权重且模型为 FP16 的组合不支持。

相关代码：

- [优化器构建](../hyper_parallel/trainer/base.py)：`Trainer._build_optimizer()` 在开启主权重或常驻 MXFP8 时添加优化器包装；关闭主权重时不提升更新精度。
- [主权重与回写](../hyper_parallel/components/optim/mixed_precision_optimizer.py)：
  `Float16OptimizerWithFloat16Params._build_model_and_main_param_groups()` 创建或复用更新权重；
  `step_with_ready_grads()` 先执行内部优化器，再调用 `_copy_main_params_to_model_params()`。
- [模型类型处理](../hyper_parallel/models/_transformers/model_builder.py)：`apply_model_init_dtype()` 和 `_validate_optimize_dtype()`。
- [Trainer 配置校验](../hyper_parallel/trainer/config/trainer.py)：检查 FP32 主权重与梯度归约类型的组合。
- [FSDP 聚合输入](../hyper_parallel/core/fully_shard/hsdp_param.py)：`HSDPParamV2.all_gather_inputs` 从模型分片取数，并按 `param_dtype` 转换。

低精计算中的 `quantize_weight()` 对普通浮点权重保留原量化行为，对常驻 MXFP8 返回共享物理存储的计算视图，不重复量化。
参考 [Linear 流程](../hyper_parallel/components/quantization/functional/base_linear_func.py)
和 [GroupedLinear 流程](../hyper_parallel/components/quantization/functional/base_gmm_func.py)。

### 2.1 MXFP8 与 `param_dtype` 的关系

接入 MXFP8 后，FSDP 按参数是否参与量化选择聚合路径：

| 参数类别 | 聚合规则 |
| --- | --- |
| 未量化参数 | 继续按 `param_dtype` 转换和聚合；为 `None` 时沿用原参数类型 |
| MXFP8 参数 | 聚合低精数据及 scale，保留各自的物理表示，不执行普通的 `.to(param_dtype)` 转换 |

同一模型中的两类参数分别遵循上述规则。MXFP8 参数的物理通信格式由量化表示决定，
不能仅根据 `param_dtype` 或包装对象的逻辑 `dtype` 决定通信载荷类型。

本方案使用 BF16 作为量化输入，不要求 `param_dtype` 必须为 BF16，也不将 `None` 强制解析为 BF16。
不因显式配置 `param_dtype=FP32/FP16` 就禁止启用 MXFP8；MXFP8 保留原逻辑类型，前向输入输出仍遵循低精算子接口；原生计算类型组合需在支持硬件上验证。

### 2.2 Hyper 与 PanGu 的类型组合及回写对比

以下仅比较当前标准 FSDP 构建路径。先看不开低精时的行为，模型类型指常驻模型分片类型，不是 `param_dtype`：

| 优化器权重 | 模型权重 | Hyper：配置、更新对象与回写 | PanGu：更新对象与回写 |
| --- | --- | --- | --- |
| FP32 | FP32 | 主权重开或关均可；更新共用 FP32；不复制回写 | 更新共用 FP32；不复制回写 |
| FP32 | BF16 | 主权重开；更新独立 FP32 主权重；回写 BF16 | 更新独立 FP32 主权重；回写 BF16 |
| FP32 | FP16 | 主权重开；更新独立 FP32 主权重；回写 FP16 | 更新独立 FP32 主权重；回写 FP16 |
| BF16 | BF16 | 主权重关；更新共用 BF16；无回写步骤 | 不提供这种组合；BF16 模型会创建 FP32 主权重 |
| BF16 | FP32 | 不提供这种组合 | 不提供这种组合 |
| BF16 | FP16 | 不提供这种组合 | 不提供这种组合 |
| FP16 | FP32 | 不提供这种组合 | 不提供这种组合 |
| FP16 | BF16 | 不提供这种组合 | 不提供这种组合 |
| FP16 | FP16 | Trainer 校验拒绝，要求开启 FP32 主权重 | 混合精度路径创建 FP32 主权重，不直接更新 FP16 |

“不复制回写”需区分：共用 FP32 且经过混合精度包装器时，回写函数仍被调用，但该参数不在回写分组中；
Hyper 关闭主权重或 PanGu 使用纯 FP32 优化器包装时，没有该回写步骤。
PanGu 的 `bf16_optimizer_states` 只控制动量、方差等状态，主权重仍为 FP32。

接入常驻 MXFP8 后，参与量化的模型参数与浮点更新参数分开，统一需要更新后的低精回写：

| 低精场景 | PanGu 已核实的 FSDP 路径 | Hyper 接入行为 |
| --- | --- | --- |
| FP32 更新权重 + MXFP8 模型权重 | 已有；进入 `copy_()` 回写，触发 BF16 转换和量化 | 统一进入回写路径，刷新 MXFP8 |
| BF16 更新权重 + MXFP8 模型权重 | 当前标准路径不提供 | 主权重关；更新保留的 BF16，再回写量化，不额外创建 FP32 主权重 |

其中 PanGu 已核实的低精路径由 BF16 模型参数转换为 MXFP8，不代表任意原 FP32/FP16 模型配置均已支持低精。
PanGu 代码依据：`PanGu/optimizer/optimizer.py` 的参数分组与 `_copy_main_params_to_model_params()`，
以及 `PanGu/models/low_precision/tensor/quantized_tensor.py` 的 `copy_()` 分派。

## 3. 六种配置与低精挂载方式

统一原则：**保留优化器实际更新的浮点权重，由接入后的 `model_param` 持有 MXFP8 数据及 scale。**

| 场景 | `fp32_main_params` | 原模型类型 | 量化来源与路径 | 接入后的常驻权重 |
| --- | --- | --- | --- | --- |
| 1 | 开 | FP32 | 原共用 FP32 → 临时 BF16 → MXFP8 | 保留 FP32，新增 MXFP8 |
| 2 | 开 | BF16 | FP32 `main_param` → 临时 BF16 → MXFP8 | 保留 FP32 主权重，MXFP8 替代原 BF16 |
| 3 | 开 | FP16 | FP32 `main_param` → 临时 BF16 → MXFP8 | 保留 FP32 主权重，MXFP8 替代原 FP16 |
| 4 | 关 | FP32 | 原模型 FP32 → 临时 BF16 → MXFP8 | 保留 FP32，新增 MXFP8 |
| 5 | 关 | BF16 | 原模型 BF16 → MXFP8 | 保留 BF16 更新权重，新增 MXFP8 |
| 6 | 关 | FP16 | 当前配置校验报错，不支持 | — |

### 3.1 对象挂载关系

选中量化的模型计算参数改用 MXFP8 包装对象，FSDP 的 `sharded_param` 持有这个对象。
这里的 `model_param` 指接入后的低精模型参数，原浮点更新参数继续由底层优化器的参数组持有：

```text
model_param（MXFP8 包装对象）
    ├── row_data / col_data   → 低精权重存储
    ├── row_scale / col_scale → scale 存储
    └── main_param           → 浮点更新权重（FP32 或 BF16）

底层优化器 param_groups → 浮点更新权重
```

场景 1 的 `main_param` 使用共享原 FP32 存储的独立参数对象，不复制 FP32 数据。
场景 4、5 没有原有的混合精度包装器，同样使用回写包装器建立模型参数与更新参数的映射；
场景 5 保持 BF16 更新，不创建 FP32 主权重。多个引用指向同一参数时，不会额外复制其存储。

### 3.2 存储分配与释放

按接入低精前，优化器更新权重与模型权重是否共用存储决定处理方式：

| 原来的关系 | 接入 MXFP8 后的处理 |
| --- | --- |
| 独立 FP32 主权重 + BF16/FP16 模型权重（场景 2、3） | 保留 FP32 主权重，用 MXFP8 替换原模型表示，释放旧 BF16/FP16 模型存储 |
| 共用一份 FP32（场景 1、4） | 保留 FP32 供优化器更新，额外分配 MXFP8 模型存储 |
| 共用一份 BF16（场景 5） | 保留 BF16 供优化器更新，额外分配 MXFP8 模型存储 |

“覆盖 BF16/FP16”指替换模型参数表示并释放旧存储，不是将原内存直接原地改成 MXFP8。
场景 2、3 需先建立或恢复 FP32 主权重，再切换模型表示，并清理 FSDP、模型及包装器对旧存储的引用。

**MXFP8 存储在初始化或转换阶段分配，回写时只刷新其中的 data 和 scale，跨步复用，不每步重新分配。**
临时 BF16 在量化消费完成后释放；场景 3 直接走 FP32 → BF16，不经过 FP16 中间结果。

转换期间旧模型存储与 MXFP8 可能短暂共存。最终显存需计入低精方向数据及 scale，不能简单按减半计算。
物理表示参考 [MXFP8Tensor](../hyper_parallel/components/quantization/tensor/mxfp8_tensor.py)。

## 4. 优化器接入方式

统一使用更新后的回写机制，关联浮点更新参数、低精模型参数、参数名称及分片布局，覆盖主权重开关两条路径。
AdamW、Muon 继续更新参数组中的浮点权重；回写时，选中量化的参数刷新 MXFP8，其他参数沿用原行为。
低精目标的 `copy_()` 语义包含 BF16 输入准备、量化和 data/scale 刷新，由 `MXFP8Quantizer.quantize_and_update()` 实现。

```text
保留的浮点更新权重 → 优化器更新 → 回写量化 → MXFP8 模型权重
```

实现入口为 [prepare_mxfp8_optimizer()](../hyper_parallel/components/optim/mxfp8_parameters.py)：

1. **初始化**：先创建或恢复浮点更新权重，再生成首次前向所需的 MXFP8；不能从低精反量化初始化主权重。
   当前优化器在 FSDP 构建后创建，参数替换需同步 FSDP 内部引用，在优化器创建后、首次 FSDP 前向前安装常驻低精分片。
2. **场景 1**：当前 `_copy_main_params_to_model_params()` 不遍历 `fp32_from_fp32_groups`，需将选中量化的共用 FP32 参数纳入低精回写。
3. **场景 2、3**：将选中参数的 BF16/FP16 回写替换为 MXFP8 刷新，未量化参数保留现有回写。
4. **场景 4、5**：没有原有的 `Float16OptimizerWithFloat16Params` 包装器，也须接入统一回写机制；不改变浮点更新权重类型。
5. **梯度与引用**：梯度映射到浮点更新权重，匹配设备、形状、DeviceMesh 和 placements；
   可复用 `_gradient_for_param()` 的约束与 [ChainedOptimizer](../hyper_parallel/core/optimizer/optimizer.py) 的重绑定机制，
   并重建优化器按参数对象缓存的元数据。

梯度累积期间不重复量化未更新的权重；跳过更新时保留旧 MXFP8。
`step()` 返回 `None` 不代表跳步，不能将它作为更新成功标志。

### 4.1 空分片与通信 padding

量化输入取优化器更新参数的有效本地张量，如 `to_local_if_dtensor(update_param.data)`，不取 FSDP 的通信 padding buffer。
以 `[32,H,K]` 专家权重沿第 0 维分到 64 个 rank 为例：

| shard rank | 有效本地权重 | 普通浮点路径的通信存储 | 量化处理 |
| --- | --- | --- | --- |
| 0～31 | `[1,H,K]` | `[1,H,K]`，有效数据 | 正常量化 |
| 32～63 | `[0,H,K]`，空分片 | `[1,H,K]`，零填充 | 跳过量化，记录空低精分片 |

- 以本地张量的 `numel() == 0` 判断空分片，不检查权重数值是否全零；有效权重即使全零也正常量化。
  不直接使用 DTensor 的全局元素数量判断本地是否为空。
- 部分 padding 场景只量化有效权重视图，不量化通信占位数据。
- 空分片 rank 仍参与约定的集体通信；所需 data/scale 占位由 FSDP 适配逻辑准备，恢复完整参数时排除占位部分。

## 5. FSDP 聚合与参数重建

参考 PanGu 的 `fsdp_pre_all_gather()` / `fsdp_post_all_gather()` 接口及配套 FSDP 实现，
同时修改低精参数与 FSDP 两侧；普通参数继续使用原单载荷路径。

### 5.1 普通参数与低精参数分支

在 FSDP 参数初始化时，检查 DTensor 内部的本地参数表示是否显式支持低精 FSDP 接口，并记录分支标识。
不能仅按 `dtype` 判断，MXFP8 包装对象的逻辑类型不等于其物理 data/scale 类型。

| 修改位置 | 普通参数 | MXFP8 参数 |
| --- | --- | --- |
| `all_gather_inputs` | 保留现有取数与 `param_dtype` 转换 | 调用 pre 接口，取出所需 data/scale，跳过普通类型转换 |
| `_get_unsharded_param_data()` | 保留单载荷聚合 | 遍历全部物理载荷，分别准备输出 buffer、发起 all-gather 并保存所有通信句柄 |
| `wait_for_unshard()` | 等待现有通信 | 等待全部所需 data/scale 通信完成，再重建参数 |
| `init_unsharded_param()` | 从普通 buffer 创建完整参数视图 | 调用 post 接口，组装或刷新完整 MXFP8 参数 |

[HSDPParamV2](../hyper_parallel/core/fully_shard/hsdp_param.py) 已增加低精分支，按固定顺序聚合
`row_data`、`row_scale`、`col_data`、`col_scale`，等待全部载荷后重建，普通路径仍为单 buffer。

### 5.2 接口职责与执行顺序

低精参数负责载荷选择、格式元数据及 MXFP8 重建；FSDP 负责 buffer、集体通信、等待及完整参数生命周期。
接口示意沿用 PanGu 的命名：

```python
inputs, metadata = local_param.fsdp_pre_all_gather(context)
# FSDP 分别聚合 inputs 中的物理张量，并等待所有通信完成。
full_param = local_param.fsdp_post_all_gather(
    outputs, metadata, out=existing_full_param
)
```

首版 `context` 提供完整形状、补齐后的分片形状、切分轴和参数名称；元数据记录物理形状与有效范围。
每个载荷保留自己的物理类型、形状及有效范围，所有 rank 使用一致的载荷顺序；空分片与 padding 按 §4.1 处理。

```text
本地 MXFP8 分片 → pre 拆出 data/scale → 分别 all-gather
    → 等待全部载荷 → post 重建完整 MXFP8 → 前向/反向使用
    → 按 FSDP 策略 reshard，释放完整表示，保留常驻本地分片
```

聚合后不反量化、不重新量化；完整参数对象保持稳定，重复 unshard 时通过 `out` 刷新对应表示。
已有 FSDP 预取仍通过同一 unshard 流程工作，多载荷路径须避免重复发起通信，并等待所有相关句柄。
梯度仍按逻辑权重形状进入浮点更新路径，data/scale 不作为独立可训练参数。

### 5.3 方向、分片与通信融合边界

- **方向选择**：PanGu 前向在 reshard 时按算子选一个方向，反向或前向保留完整参数时聚合双方向。
  Hyper 首版前后向均聚合双方向，避免重用计算视图时缺失方向；按阶段精简载荷留待后续优化。
- **分片布局**：data 与 scale 必须按量化块及布局规则对应，不能按普通浮点字节范围任意切分；
  本地重新量化后的布局须能正确重建完整表示。首版仅支持 `Shard(0)`；二维分片起点按 64 行对齐，三维权重按完整专家切分，H/K 须为 32 的倍数。
- **通信融合**：当前 [融合桶](../hyper_parallel/core/fully_shard/param_group.py) 要求通信类型一致，
  MXFP8 data/scale 需按实际物理类型组织通信，并保留载荷到参数的映射。
  不能直接沿用普通参数的单一类型桶；PanGu 的上述扩展路径也未支持通信融合，Hyper 首版要求 `comm_fusion=false`，不接入普通参数融合桶。

PanGu 参考位置：`PanGu/models/low_precision/tensor/hs_mxfp8_tensor.py`、
`PanGu/models/low_precision/fsdp_adapter.py`，以及其仓库内
`PanGu/hyper_parallel/platform/torch/fully_shard/extension.py` 与 `param.py`。
接口与实现逻辑可参考，当前 Hyper 继续使用原生 Torch，不引入其平台分发层。

## 6. 存储复用与性能约束

- 当前 [MXFP8Quantizer.quantize()](../hyper_parallel/components/quantization/quantizers/mxfp8.py) 返回新对象，
  回写生成临时量化结果并复制进常驻 data/scale，保持参数对象和目标存储稳定。
- 临时 BF16 按参数或受控批次生成并及时释放，避免全模型同时保留；前向消费前须确保数据及 scale 全部就绪。
- 前向中的 `update_usage()` 会清理方向数据，需区分常驻存储与计算视图，避免误清理仍需复用的数据。
- 执行顺序固定为：全部浮点权重更新 → 全部量化权重刷新 → 下一轮前向。
  本方案不做优化器更新或量化与下一轮前向的交叠；该顺序不要求额外增加全设备同步。
  FSDP 的层间 all-gather 预取可独立使用，但不用于隐藏优化器中的量化耗时。

## 7. 权重保存与续训

### 7.1 保持浮点保存内容，恢复后重建 MXFP8

开启低精后，检查点仍保持原模型权重的键名、形状、类型及模型/优化器内容划分，**不将 MXFP8 data/scale 写入权重文件**。
对已替换为 MXFP8 的模型参数，保存时从保留的浮点更新权重生成对应的浮点模型权重：

| 接入前的权重关系 | 模型权重的保存来源 | 优化器侧权重保存 |
| --- | --- | --- |
| FP32 主权重 + BF16 模型（场景 2） | FP32 主权重直接转 BF16 | 继续保存独立 FP32 主权重 |
| FP32 主权重 + FP16 模型（场景 3） | FP32 主权重直接转 FP16，不经过 BF16 | 继续保存独立 FP32 主权重 |
| 共用 FP32（场景 1、4） | 保留的 FP32 更新权重 | 沿用原规则，不重复保存共用权重 |
| 共用 BF16（场景 5） | 保留的 BF16 更新权重 | 沿用原规则，不创建 FP32 主权重 |

未量化参数、优化器动量/方差及训练状态沿用现有保存规则；保存用的 BF16/FP16 临时生成，无需恢复常驻模型副本。
共用场景的保存内容不变，但模型已注册 MXFP8，保存入口仍需映射到原浮点更新权重；
不能假设普通优化器状态字典会自动保存参数值。
参考 [检查点保存与加载入口](../hyper_parallel/trainer/callbacks/checkpoint_callback.py)
和 [FP32 主权重状态](../hyper_parallel/components/optim/mixed_precision_optimizer.py)。

磁盘格式保持一致，内部加载流程须适配低精表示：

```text
恢复浮点模型权重、优化器更新权重及优化器状态
    → 从恢复后的浮点更新权重回写量化，重建 MXFP8
    → 恢复首步所需训练状态，执行续训前向
```

不得用 MXFP8 反量化结果恢复更新权重，也不能用浮点模型副本覆盖已恢复的精确 FP32 主权重。
场景 3 重建时仍走 FP32 主权重 → BF16 → MXFP8，不走已保存的 FP16 模型权重 → BF16 → MXFP8，避免额外舍入。
量化配置、分片布局及 data/scale 重建一致性与 RNG、数据位置、调度器等训练状态共同纳入续训验证。

### 7.2 续训首步 loss 验收

在相同测试条件下，两组实验分别比较各自的不中断训练与保存后恢复训练的对应首步 loss：

| 不开低精的续训基线 | 开启低精后的要求 |
| --- | --- |
| 首步 loss 误差为 0 | 必须保持误差为 0，不能破坏原有续训一致性 |
| 已存在非零误差 | 暂不要求误差为 0；记录基线差异和复现条件，作为遗留问题交由相关人员分析，同时检查低精是否引入新增问题 |

CPU 算子替身下已验证五种有效配置：双进程真实聚合、新建模型恢复后首步 loss 和后续一次更新均为 0 误差。
这仅验证 FSDP/优化器/检查点数据流，原生 MXFP8 算子的续训精度仍需在支持硬件上验收。

## 8. 配置与验证边界

```yaml
fsdp_config:
  mxfp8_param_gather: true
  comm_fusion: false
  enable_offload: false
```

同时按现有模块替换配置选择原生 `mxfp8`、`fused_mxfp8` 或采用 `MXFP8GroupedLinear` 的 W8A8 专家模块；本开关不负责选择模块或量化格式。
首版支持统一 GroupedExperts 与静态 EP 的专家权重；MoonEP 副本迁移、参数 CPU offload、通信融合、编译参数视图和外置优化器显式报错。
MXFP4、HiF8 等模块仍沿用原前向量化路径，不纳入常驻 MXFP8 选择范围。

- UT 覆盖五种精度组合、Muon/AdamW 回写、存储释放与复用、普通参数混用、无梯度跳过刷新、空分片及检查点格式。
- 双进程 Gloo ST 验证真实四载荷聚合、前后向、检查点新建恢复后的首步 loss 和下一次参数更新。
- 以上测试的原生量化与矩阵核由 CPU 替身替换，不代表原生 NPU MXFP8 数值或性能验收通过。
- 后续需在支持 MXFP8 的 NPU 上比较关闭/开启低精各自的续训基线，并验证原生双轴 scale、EP、融合 SwiGLU 及训练吞吐。
