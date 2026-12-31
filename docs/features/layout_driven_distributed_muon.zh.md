# 布局驱动的分布式 Muon

| 项目 | 说明 |
| --- | --- |
| 设计对象 | 在 DTensor 参数上实现与完整逻辑矩阵一致的 Muon 更新，并按副本与分片布局分配状态、计算和通信 |
| 核对基线 | `master@9c601cfe1a9c`。默认串行路径及可选 `overlap_shard_comm` 均在范围内 |
| 代码维护范围 | `core/optimizer` 属于 `core` 维护范围（`@yangzhenzhang02`）。实现贡献者见第 3 节 |
| 状态 | 已合入能力的设计回溯，供评审。技术动机与归类方法见 [FSDP 技术报告 §6](https://arxiv.org/html/2609.21594v1#S6.SS3) |

## 1. 目标与外部接口

Muon 对动量形成的矩阵做 Newton–Schulz（NS）迭代。同一个参数在不同并行策略下可以是完整矩阵、专家子集或矩阵的一部分。若沿矩阵内部切分，分别在每个本地分片上做 NS 会改变结果。若只是把不同专家分到不同卡，把它们全部聚到同一卡又浪费带宽。设计目标是保留逻辑矩阵的更新语义，只在需要跨 rank 的维度通信，并让重复副本少存一份动量、少做一次矩阵运算。

| 入口 | 默认及作用 |
| --- | --- |
| `Muon(params, ...)` | `lr=0.02`、`weight_decay=0.1`、`momentum=0.95`、`nesterov=True`、`momentum_mode="legacy"` |
| NS 数值配置 | `ns_steps=5`、`ns_variant="asym5"`、`matched_adamw_rms=0.2`。系数由迭代轮数与变体选择。比较时应固定 |
| `hsdp_replica_count` | 默认 `None`，根据布局及本机可见设备数推导副本子组大小。显式值改变每份动量的覆盖范围 |
| `overlap_shard_comm` | 默认 `False`。直接构造时传入，或通过 `get_hyper_optimizer` 的 `muon_kwargs` 传入。参与通信的 rank 应使用相同设置 |

下面示例中的 `matrix_params` 已筛选为使用 Muon 的二维矩阵或专家矩阵批次，梯度由训练并行策略归约完成。将 `overlap_shard_comm` 改为 `False` 即可在同一布局上建立串行基线。

```python
from hyper_parallel.core.optimizer import Muon

optimizer = Muon(matrix_params, hsdp_replica_count=2, overlap_shard_comm=True)
loss.backward()
optimizer.step()
optimizer.zero_grad()
```

## 2. 从逻辑矩阵到一次更新

### 2.1 为什么需要整矩阵

对默认标量动量系数 β，令 G 为本步梯度、M 为上一步动量。在 `legacy`、Nesterov 开启时，先得 `M′ = βM + G`，再取 `U = G + βM′`。实现为有效参数保留本地动量，将 U 转为 NS 输入。给定每个逻辑矩阵，若行数大于列数先转置，然后以矩阵范数加 ε 归一化。每轮用该轮系数计算

$$
A = XX^\mathsf{T}, \qquad X \leftarrow aX + (bA + cA^2)X .
$$

结束后恢复原方向。对普通 `m × n` 矩阵，默认更新尺度为 `0.2 × sqrt(max(m,n))`。权重应用解耦衰减和带学习率的更新。使用自定义变换或动量模式时，应以该配置对应的参考实现为准。同一矩阵的两行可产生非零内积。下面的 Gram 矩阵在非对角线上为 1，说明沿行切开的两个 rank 仅看本地输入就会漏项。

```pycon
>>> rows = [(1, 0), (1, 1)]
>>> [[sum(a*b for a, b in zip(x, y)) for y in rows] for x in rows]
[[1, 1], [1, 2]]

```

### 2.2 布局分类与通信域

`ParamLayoutSpec` 记录张量阶数、每条分片网格轴所切的张量维、以及副本网格轴。先把负维号归一化，再判断是否切到最后两维。`CommDomainKey` 区分实际网格和进程组的 rank 域，结合布局归类。两个形状相同但成员不同的 mesh 不能共发一个 collective。参数记录保留稳定索引，避免因本地遍历或梯度到达顺序不同而选出不同 owner。

| 全局形状与 placement | 本地是否有完整逻辑矩阵 | 每步路径 |
| --- | --- | --- |
| 普通 `[M,N]` 或仅 `Replicate()` | 是 | 本地 NS。存在副本去重时由指定副本维护动量、更新并广播参数 |
| `[E,M,N]` 按 `Shard(0)` 切专家 | 是，每个本地专家仍有完整 `M × N` | 对本地专家批量 NS，无需为矩阵正交化收集其他专家 |
| `[M,N]` 按 `Shard(0)` 或 `Shard(1)` | 否 | 沿分片域收集 NS 输入，指定坐标做整矩阵 NS，分发更新并切回原分片 |
| `(Replicate(), Shard(0))` 作用于 `[M,N]` | 每个副本含一整套分片 | 先选持有动量的副本坐标，再在该副本的分片组里选计算坐标 |

### 2.3 在四个 rank 上区分两种 owner 与两种广播

设网格为 `[[0,1],[2,3]]`，两行是副本，两列常驻同一类行分片。矩阵 W 形状为 `[5,4]`，rank 0、2 持前三行，rank 1、3 持后两行，副本子组大小为 2。以下以某参数恰好分到副本坐标 0、计算坐标 0 为例。另一个参数可以分给不同坐标。

| 时点 | rank 0 | rank 1 | rank 2、3 |
| --- | --- | --- | --- |
| 开始 `step` | 用本地梯度更新前三行动量 | 用本地梯度更新后两行动量 | 本参数由另一副本持有动量 |
| 分片组 AllGather | 获得完整 `[5,4]` 的 NS 输入 | 提供后两行，参与相同集合通信 | 不属于这次 owner 副本的分片组 |
| NS 和分片写回 | 计算一次整矩阵更新。取前三行更新本地权重 | 收到更新后取后两行，更新本地权重 | 等待对应权重分片 |
| 副本广播结束 | 将更新后的前三行发给 2 | 将更新后的后两行发给 3 | 收到更新后的本地权重，下一步前向与 owner 副本一致 |

副本 owner 解决“谁持有这个参数的动量”。分片计算 owner 解决“谁做这个矩阵的 NS”。分片组分发的是**更新量**。副本组最后分发的是**更新后的权重**。`build_owner_by_size` 按参数元素数降序处理，相同大小以参数索引排序。每次选累计工作量最少的坐标，平局按坐标排序。这样在相同输入顺序下所有 rank 能重建同一计划，也避免所有大矩阵集中到一个坐标。

不均匀分片通过 `ParamShardStageMeta` 保存各 rank 形状、`split_sizes` 和对齐形状。示例中可按三行通信，去掉第二片的一行 padding 后才组成五行矩阵。写回必须按 `[3,2]` 的真实长度切片。若有多个切分轴，沿收集顺序的逆序逐级切回。静态通信列表里本地没有对应 NS 输入时，`build_pad_ns_inputs` 以该分片形状构造零占位，保持组内调用顺序一致。

### 2.4 串行、通信重叠与显存预算

串行路径依次完成一批的收集、NS、分片更新分发和写回。开启 `overlap_shard_comm` 后，兼容的相邻批次可以让下一批的 AllGather 与当前批次 NS 重叠，并在等待更新广播时安排可执行的本地矩阵工作。写回前等待所依赖的通信，`step` 返回前排空副本广播。设备、分片组或副本组变化会切断同一段流水。

```mermaid
flowchart TD
    L["分组并计划同形状批次"] --> Q{"单一有效分片轴，且设备、回调允许重叠？"}
    Q -->|否| S["串行收集、NS、分发、切回"]
    Q -->|是| G["发起本批 AllGather"]
    G --> C["等待本批输入，启动下一批收集并计算本批 NS"]
    C --> B["分发更新，利用等待窗口处理可执行的本地矩阵"]
    B --> W["等更新就绪，按原布局写回"]
    S --> R["向副本同步已更新的权重"]
    W --> R
    R --> E["排空在途广播，结束 step"]
```

合入讨论给出了三批连续任务在调用流与通信流上的逐段示意，可与 profiler 的 AllGather、NS、广播和写回事件对应。实现以最多两个在途分片批次交错推进。[PR 作者的中文调度说明](../../../../pull/1689#issuecomment-7272199795) · [对应的时序图](https://raw.githubusercontent.com/townwish4git/hyper-parallel/1fad674a65946f0fe72710128974da148f44067f/muon-step-timeline.png)

这条流水针对 CUDA/NPU 上恰有一个有效分片轴的兼容分组。自定义 `momentum_update_fn` 或 `post_update_fn` 时保留顺序执行。自定义 NS 变换若依赖跨参数回调顺序，应选用串行。按元素预算拆分批次只能限制计划规模。完整矩阵、NS 中间矩阵及同时在途的收发缓冲叠加后仍可能 OOM。

### 2.5 副本子组和检查点

显式 `hsdp_replica_count=1` 使各副本各自维护动量、独立更新。值等于副本轴大小时可沿整个轴去重。目标子组小于原组时要求能整除原组。自动模式按已排序的 rank 构造子组，部署时需核对成员是否确在同机。缩小子组可减少跨机权重广播，同时会增加优化器状态副本。各子组依赖相同的已归约梯度保持权重一致。[副本分组实现](../../hyper_parallel/core/optimizer/optimizer.py)

完整状态保存或加载会使非 owner 临时获得动量。在检查点消费者成功取得独立快照后，回调只对受支持的原生 Muon 清理已同步的非 owner 状态。同步保存须等保存成功，异步保存须先取得独立张量快照。失败时保留现场，owner 动量、无归属记录及其他优化器状态应保留。恢复后的验证点是“下一步权重与连续训练一致”。进程级恢复还需核对替代 rank 是否有完整优化器状态。[Issue #1482](../../../../issues/1482) · [PR #1483](../../../../pull/1483) · [进程级恢复 RFC #1180](../../../../issues/1180)

## 3. 实现位置与合入依据

| 文件 | 核心职责 |
| --- | --- |
| [sharding_category.py](../../hyper_parallel/core/optimizer/sharding_category.py) | `extract_param_shard_spec` 解读 placements，`ParamLayoutSpec.is_last2d_sharded` 判定矩阵完整性，`build_owner_by_size` 分配坐标 |
| [muon.py](../../hyper_parallel/core/optimizer/muon.py) | `Muon.step` 调度动量、串行/重叠路径及写回。`zeropower_via_newtonschulz5` 给出参考数值路径 |
| [muon_shard.py](../../hyper_parallel/core/optimizer/muon_shard.py) | `build_pad_ns_inputs` 统一通信列表输入，`chunk_update_by_layout` 按原始布局切回 |
| [optimizer.py](../../hyper_parallel/core/optimizer/optimizer.py) · [checkpoint_callback.py](../../hyper_parallel/trainer/callbacks/checkpoint_callback.py) | `AsyncReplicateBroadcaster` 管理副本广播等待。检查点回调在消费完成后回收临时状态 |

| 合入日期 | 提交人 | 已合入的设计决策及来源 |
| --- | --- | --- |
| 2026-06-11、06-22、07-21 | `huilan_li` | 首批加入分布式 Muon 与布局分类，随后扩展 HSDP，并将分片重组和写回独立到 `muon_shard.py`。[GitCode !783](../../../../commit/d5c139201bc07f08bdcfa06a824591b27fa44c45) · [!809](../../../../commit/770955aeee5a9debbf893cd8d57a58234c506e11) · [!904](../../../../commit/c71980f466238ba3bbbf94ade18b5b2a6722646e) |
| 2026-11-09 | `xingleixu123` | 完整检查点使用结束后清理非 owner 的临时动量。issue 给出了残留引用和恢复后的复现条件。[PR #1483](../../../../pull/1483) · [Issue #1482](../../../../issues/1482) |
| 2026-11-16、11-23 | `townwish4git`、`xiaoyuxing-010818` | Issue #1531 讨论副本去重开关。#1532 合入的是既有 `hsdp_replica_count` 的文档。其后的 #1443 改变了显式值的处理，本文采用当前主干语义。[Issue #1531](../../../../issues/1531) · [PR #1532](../../../../pull/1532) · [PR #1443](../../../../pull/1443) |
| 2026-12-02 | `townwish4git` | 合入单分片轴的可选流水和本地批次填充。issue 规定了开关一致性、串行回退以及数值和性能对照要求。[PR #1689](../../../../pull/1689) · [Issue #1688](../../../../issues/1688) |

## 4. 使用边界与故障定位

布局分类支持 Shard 与 Replicate。读到未归约的 Partial 等 placement 时会报错。所有参与者应保持参数顺序、优化器组、网格及通信选项一致。若单步权重出现差异，可依次对比 owner 的输入动量、去 padding 的整矩阵、NS 输出、写回后的本地分片，最后再比较副本权重。这能区分正交化误差、分片顺序错误和副本广播未完成。首步通过而断点恢复后偏离，应优先比对 owner 分配和恢复的动量。

## 5. 验证报告

### 5.1 功能

从 `pytest -q tests/ut/core/optimizer/test_muon.py` 检查布局与配置，再分别运行 `pytest -q tests/torch/optimizer/test_muon_e2e.py::test_muon_e2e_fsdp_overlap_2p` 和 `pytest -q tests/torch/optimizer/test_muon_e2e.py::test_muon_e2e_hsdp_overlap_4p`。两卡用例覆盖非默认调用流，四卡用例覆盖双层所有权。恢复场景使用保存点前连续训练与恢复后相同步数的对照。Gram 算例可用 `python3 -m doctest docs/features/layout_driven_distributed_muon.zh.md` 重放。[多卡入口](../../tests/torch/optimizer/test_muon_e2e.py) · [检查点入口](../../tests/torch/auto_models/optimizer/test_muon_checkpoint_resume.py)

### 5.2 精度

[PR #1689](../../../../pull/1689) 记录版本 `1b92100b` 在 2/4/8 张 910B 上通过 FSDP 重叠、HSDP 重叠及混合分片用例，并记录 50 个 UT 和 14 个子测试通过。复验以相同 NS 系数、参数初值和固定非零梯度对比整矩阵、分布式串行与分布式重叠三路的逐步权重、owner 动量及跨副本一致性。混合精度下采用对应参考用例的逐张量容差。模型级默认用相同数据顺序做 1000 步成对训练，以 loss MAE ≤ 0.02 或 MRE ≤ 2% 判定，另看 grad norm 和断点后的首步。本次在 macOS arm64、Python 3.9.6 复核了 2 条 Gram 矩阵算例语句，未重新执行设备训练。[验收规则](../../.agent/rules/precision-acceptance.md)

### 5.3 性能

PR #1689 的八张 910B3 历史对照采用单 `Shard(0)`、固定 BF16 梯度、2 步预热和 7 步计时，每步设备同步后取最慢 rank，再取中位数。Qwen3.5 4B 的完整 `Muon.step` 由 **356.5 降至 228.1 ms**，峰值由 **3.712 升至 3.954 GiB/卡**。相同方法下 0.8B 由 **73.5 增至 78.0 ms**。两组结果均采自计算流调整前的实现，小模型也说明流水有启动成本。PR 明确标注 `1b92100b` 仍待按相同方法重测。本次没有主干设备实测。[原始表格、软件版本及测量方法](../../../../pull/1689)

## 6. 依赖与兼容性

要求 DTensor 布局能还原全局矩阵，且调用 `step` 前梯度已完成所需的数据并行同步。分片组和副本组复用作业的 DeviceMesh。训练若改变 mesh、状态分组或副本子组大小，恢复时需验证动量重分布。单参数替代实现、Swap 封装及自定义回调应分别验证其状态所有权与执行顺序。

## 7. 变更记录

| 日期 | 设计修订 |
| --- | --- |
| 2026-12-04 | 补充矩阵语义、四 rank 不均匀分片算例、两层所有权、流水启用边界、检查点交接和性能版本归属。 |
