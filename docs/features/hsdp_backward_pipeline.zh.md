# HSDP 跨层反向通信流水

| 项目 | 说明 |
| --- | --- |
| 设计对象 | 同一 FSDP 模块树在反向中如何提交、等待和交付梯度，以及 PP 接管收尾时的约定 |
| 核对基线 | `master@9c601cfe1a9c`，默认 `comm_fusion=False`、`reduce_interval=1` |
| 代码维护范围 | `core/fully_shard`（`@mxysfive`）、`core/pipeline_parallel`（`@lichen666`） |
| 状态 | 已合入能力的设计回溯，供评审。集中说明通信时序。网格与归约数学见[两级通信设计](fsdp_hsdp_topology_communication.zh.md) |

## 1. 目标与外部接口

层 A 生成梯度后可以立即启动分片组 ReduceScatter（RS）。层 B 的反向只依赖前向保存的量和上游激活梯度，通常可以在 A 的梯度通信期间计算。若 A 当场等待其全部 RS 和副本 AllReduce（AR），跨层重叠机会就消失了。反过来，若整棵树到最后才等待，完整梯度和通信输出会同时驻留。调度器把“发起 RS”“允许消费该 RS”和“优化器可见”设为三个不同的时点。[技术报告 §5.3–5.4](https://arxiv.org/html/2609.21594v1#S5.SS3)

| 接口或策略 | 谁配置、何时生效 | 行为 |
| --- | --- | --- |
| `root.set_reduce_comm_interval(N)` | 先 `fully_shard`，再在根模块首次前向前调用 | 正整数，默认 1。每经过 N 个进入该队列的非融合反向单元，最早一项达到等待点 |
| `set_requires_gradient_sync(False)` | 梯度累积策略按微批设置 | 保留未分片累积梯度，本次跳过 RS/AR。需要时仍可重新分片权重 |
| `set_requires_all_reduce(False)` | 已开启梯度同步、希望推迟副本归约时使用 | 可先执行 RS。多副本保留部分分片。恢复 AR 后才能向优化器交付全局结果 |
| PP 延迟收尾 | PP 控制器在一次运行的 `begin` 到 `finalize` 期间接管 | 只支持 `N=1`。阶段所有权、微批计数和完成条件由 PP 维护 |

N 计数的是 FSDP 反向单元。若一个单元包装多个算子，它仍只占一个位置。表中“跳过梯度同步”和“仅延迟副本 AR”占用的显存、以及后续需要补做的操作不同。

以下是普通 HSDP 的两微批累积窗口。例中已完成非融合包装，`loss_for` 返回每个等大微批的平均 loss。第一微批只推迟副本 AR，第二微批正常同步。该例的两个微批都使用相同参数。条件分支和 PP 收尾见第 2.3 节。

```python
model.set_reduce_comm_interval(2)  # 首次前向之前
optimizer.zero_grad()
for index, microbatch in enumerate((batch_a, batch_b)):
    model.set_requires_all_reduce(index == 1)
    (loss_for(model, microbatch) / 2).backward()
optimizer.step()
```

## 2. 队列、时序与交付

### 2.1 一棵树共享哪些状态

首次前向初始化后，子模块使用根的 `HSDPSchedulerContext`。若每层独立维护队列，层 B 就无法等待层 A，重复调用同一模块也可能把上一次使用的缓冲区过早释放。

| 状态或数据 | 写入者 | 消费时点及释放条件 |
| --- | --- | --- |
| `pre_reduce_scatter_params` | 当前单元把本次无需立即 AR 的参数列表入队 | 取出最早单元，等 RS，合入分片。单副本当场交付，多副本留下 `reduce_partial_output` |
| `pre_all_reduce_groups` | 当前单元为立即需要副本归约的参数分桶并入队 | 与前一队列一一对应。先等各参数 RS、完成必要的来源布局 SUM，随后桶内分片可发 AR |
| `pending_all_reduce_groups` | 已提交副本 AR 的桶 | 普通模式由根收尾等待，PP 由阶段边界等待。等待后拆出每个参数的有效分片 |
| `reduce_partial_output` | 该参数早先微批已完成的 RS | 后续微批可就地累加。副本 AR 提交前并入其桶。消费完成后解除引用 |

进入非融合队列的反向单元即使没有可归约梯度，也会在两个 FIFO 放入对应的空槽。空槽维持等待间隔，同时避免“用 B 的开关解释 A 的梯度”。关闭整单元梯度同步的路径会提前返回。已有的优化器分片梯度跨微批保留，不属于任一通信队列。

### 2.2 正常时序与最后两个单元

`post_backward` 先处理该单元的梯度累积，再按策略重新分片权重。队列达到 N 时，先等最早一个单元的 RS。随后提交**当前**单元的 RS，再为刚才就绪的旧单元提交异步 AR。这样后续层既可与当前 RS 重叠，也可与更早层的副本 AR 重叠。下表按实际反向到达顺序 A、B、C、D 排列，取 N=2，各单元均需副本 AR。

| 事件 | 本事件先等待 | 新提交 | 返回后仍在 RS 队列 |
| --- | --- | --- | --- |
| A 的 post-backward | 无 | RS(A) | A |
| B 的 post-backward | 无 | RS(B) | A、B |
| C 的 post-backward | RS(A) | RS(C)，随后 AR(A) | B、C |
| D 的 post-backward | RS(B) | RS(D)，随后 AR(B) | C、D |
| 根收尾 | 依次等 RS(C)、RS(D) | 提交余下 AR。再等待在途 AR、拆分并写回 | 空 |

N=1 时在 B 等 A。N 大于本次单元数时，RS 的首次等待可能落在收尾。N 只是最大 RS 等待距离，不能据此推断所有副本 AR 均已结束，或显存只会保留 N 个缓冲。以下可运行的小例把 B 设成空槽，C 仍然需要等 A。列表中的 `None` 表示经过一个调度位置但没有 RS 可等待。

```pycon
>>> from collections import deque
>>> pending, retired = deque(), []
>>> for unit in ("A", None, "C", "D"):
...     if len(pending) == 2:
...         retired.append(pending.popleft())
...     pending.append(unit)
>>> retired, list(pending)
(['A', None], ['C', 'D'])

```

### 2.3 普通根回调与 PP 条件分支

普通根回调遍历树，补发未触发常规 post-hook 单元的归约，处理已预取却未使用的参数，再排空剩余 RS、等待 AR 并交付梯度。开启 `defer_grad_finalize` 时，根回调仍处理漏触发的单元和预取。梯度的最终等待与交付移到 PP。两处同时收尾会重复累加，二者均跳过则丢梯度。

```mermaid
sequenceDiagram
    participant M as 微批反向
    participant P as PP 控制器
    participant R as 分片组
    participant A as 副本组
    M->>R: 微批 0、1 使用可选投影，分别提交 RS
    R-->>P: 保留该参数的部分梯度
    M->>P: 微批 2、3 跳过投影，阶段反向完成
    P->>R: 排空旧 RS 并提交剩余完整梯度，再排空
    P->>P: 扫描尚有部分梯度的参数，按组和 dtype 分桶
    P->>A: 提交剩余 AR
    A-->>P: 等待完成，交付分片梯度，恢复阶段配置
```

[PR #1822](../../../../pull/1822) 的反例为 `PP=2, R=2, S=2`、1F1B、四个微批。可选投影只参与前两个微批，最后一个微批没有新 RS 触发它的副本 AR。旧实现在阶段重置时丢掉该投影的部分梯度，常驻路径的梯度正常。修复将检查条件改为“参数还有已完成 RS 的部分梯度”。例如两个副本分别暂存 `1+2` 和 `3+4`，阶段结束时 SUM 必须得到 10。末微批是否执行该参数不改变这项贡献。全部微批都未使用的参数不会因此得到虚构的更新。

### 2.4 调度选择与代价

非融合路径可以独立调整 N。较大的 N 容忍较长的 RS，但需要同时保留更多工作句柄、输入或输出缓冲。N=1 尽早回收。`comm_fusion=True` 的桶有独立的等待、复用时序。融合根配置 N>1 会告警并回退到 1。PP 需在阶段间交接尾部通信，发现 `N!=1` 会拒绝启动。激活重计算、同层重复调用或乱序预取会改变回调到达次序，必须以实际单元事件判断所有权。

## 3. 实现位置与合入依据

| 查阅入口 | 关键职责 |
| --- | --- |
| [api.py](../../hyper_parallel/core/fully_shard/api.py) 的 `set_reduce_comm_interval` | 校验正整数（排除布尔值）、首次前向边界和融合回退 |
| [hsdp_state.py](../../hyper_parallel/core/fully_shard/hsdp_state.py) 的 `post_backward`、`issue_prev_fused_all_reduce` | 顺序推进两个 FIFO、就地合并早先部分结果、把已提交的副本 AR 登记到根上下文 |
| [hsdp_scheduler.py](../../hyper_parallel/core/fully_shard/hsdp_scheduler.py) 的 `HSDPSchedulerContext`、`_root_backward_hook` | 上下文共享、无钩子单元补发、根收尾、有效梯度交付 |
| [fsdp_comm_controller.py](../../hyper_parallel/core/pipeline_parallel/fsdp_comm_controller.py) 的 `finalize`、`_reduce_remaining_replica_grads` | 校验所有微批完成、提交遗留分片、等待并写回、恢复阶段原配置 |

| 合入日期 | 提交人 | 已合入的设计决策及来源 |
| --- | --- | --- |
| 2026-05-19 | `yao_yf` | 逐单元推进 RS，把前一单元的副本 AR 放入在途队列。[GitCode !635 的主干合并提交](../../../../commit/910831bdf8f8baa3ec83a287c46e5207cfd7efc1) |
| 2026-06-18 | `Meng107` | 根回调负责排空未完成的归约，覆盖只包装子模块的用法。[GitCode !864 的主干合并提交](../../../../commit/74deece5203e9302aa52e1f3b8f83fe0ab1fa131) |
| 2026-11-17 | `mxysfive` | 按副本数决定部分梯度的寿命，并引入树级 RS 等待间隔。issue 给出缓冲区滞留场景，PR 给出队列、早交付和梯度累积的回归证据。[PR #1554](../../../../pull/1554) · [Issue #1436](../../../../issues/1436) |
| 2026-11-24、12-03 | `mxysfive` | PP 的 ZeRO-2/3 策略接管收尾。后续修复补齐条件分支在末微批缺席时的副本归约。RFC 包含阶段职责、时序图和验证条件。[RFC #1105](../../../../issues/1105) · [PR #1571](../../../../pull/1571) · [PR #1822](../../../../pull/1822) |
| 2026-12-04 | `zhangming700` | 重置迭代状态时兼容从未生成完整参数的单元，保留优化器已持有的分片梯度。[PR #1823](../../../../pull/1823) |

## 4. 使用边界与故障定位

- 出现显存跨微批增长，检查 RS 槽是否已清空、`reduce_partial_output` 是否仍持有旧 storage，以及 `.grad` 是否已拥有该分片。只看当前队列长度会漏掉参数上的引用。
- 出现挂起，先逐 rank 比对分片组和副本组的集合通信顺序。条件分支用例应区分各 rank 一致跳过某层和同组 rank 各自走不同的通信路径。后者还需要模型保证组内调用一致。
- PP 会拒绝未完成所有微批反向、仍有独立权重反向未结束、或上次运行留有未完成工作的状态。排障时保留阶段、微批、参数和未完成队列，避免先清理状态而掩盖源头。

## 5. 验证报告

### 5.1 功能

运行 `pytest -q tests/ut/core/fully_shard/test_state.py` 验证间隔、空槽和等待顺序。运行 `pytest -q tests/torch/pipeline_parallel/test_pp_composite.py::test_pp_hsdp_conditional_gradients` 验证八 rank 条件投影。单独使用 `python3 -m doctest docs/features/hsdp_backward_pipeline.zh.md` 可复核上面的空槽算例。每个有效局部分片应交付恰好一次，收尾后在途队列为空，已交付梯度仍可由优化器读取。[队列 UT](../../tests/ut/core/fully_shard/test_state.py) · [PP 多卡入口](../../tests/torch/pipeline_parallel/test_pp_composite.py)

### 5.2 精度

PR #1822 的历史独立对照使用八张 Ascend 910B3 和相同权重、按 rank 固定的输入。原生 PyTorch 2.14 FSDP2、修复后的 HyperParallel 分别与 dense FP32 比较，含嵌套包装时最大梯度绝对误差均在 `9.54e-7` 内。独立对照使用 AVG，仓内新增系统测试另用 SUM。复验应单独取条件投影与常驻投影的分片，检查是否存在梯度、值和累积次数，不宜只以 loss 判断。该修复的主干合入点为 `5672d1f1d`。本次在 macOS arm64、Python 3.9.6 复核了 4 条队列算例语句，未重跑八卡或成对长训。模型验收默认比较 1000 步 loss MAE ≤ 0.02 或 MRE ≤ 2%，另记录 grad norm 和恢复后的第一步。[PR 验证记录](../../../../pull/1822) · [精度验收规则](../../.agent/rules/precision-acceptance.md)

### 5.3 性能与显存

PR #1554 的显存 A/B 隔离了梯度累积。两张 910B3、FP32、非融合 FSDP、SUM，16 个 block，hidden=2048、序列长度 32、本地 batch=2、四个 loss chunk、三个累积微批。预热一轮后测下一轮。关闭跟踪器时，每 rank 的 allocated 峰值由 **5.15 降至 4.01 GiB**，reserved 由 **6.38 降至 4.88 GiB**。它衡量的是及时交付和释放部分梯度的收益。该实验没有隔离 N 值对吞吐的影响。[原始配置、表格及跟踪记录](../../../../pull/1554)

比较 N=1 与 N=2 时，保持拓扑、内核、累积微批及重计算不变，分别记录最慢 rank 的迭代时间、RS 等待时间、根部等待尾长、峰值 allocated/reserved。结合 profiler 区分“当前 RS 已发出”和“当前 RS 已完成”。本次没有新增这组设备对照数据。

## 6. 依赖与兼容性

依赖 autograd 根回调、每棵包装树独立的调度上下文以及通信后端的异步工作句柄。PP 依赖阶段拥有独立的 FSDP 状态并在收尾时完成所有计算回调。在修改同步开关、预取或重新分片策略时，应一并运行普通根收尾和 PP 收尾两组回归。

## 7. 变更记录

| 日期 | 设计修订 |
| --- | --- |
| 2026-12-04 | 对照主干和 PP 修复还原队列契约、N=2 时间线、末微批跳过参数的反例及可复现的验证入口。 |
