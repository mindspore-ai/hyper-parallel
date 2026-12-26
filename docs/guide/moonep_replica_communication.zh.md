# MoonEP 副本通信与 MegaMoE 多卡联合调度

2026-12-25 · 设计评审稿 · 代码基准 HyperParallel `9e67731`、HyperMulticore `edb1336`。第 2 节来自历史整网采样，第 3 节描述当时的代码，第 4 节以后为设计建议。本文保留当时的方案和数据。最新实现及验证范围见 [A3 BF16 整网交接手册](../../scripts/moonep_a3_bf16/README.md)。

## 1. 结论与决策

**建议让规划器输出稀疏的有向副本边，让计算按实际依赖消费权重。保留 A2AV 作为传输后端。** 一条边表示某个版本的专家权重从哪张卡到哪张卡、放在哪个槽、最晚什么时候要用。它既可以由目标卡直接读，也可以和其他边合成一次变长集合通信。两种实现可以用同一份规划做对照。

**Planner 和搬运留在 MoonEP 外层，仍能做跨卡联合规划。** 目前已经拥有当层全 EP 的来源计数，能同时估算权重、Dispatch、计算和 Combine 的负载。难点在执行接口。外层只能看到整份权重就绪时，提前送到的部分数据很难被核内利用。建议 MegaMoE 先暴露任务时间与消费顺序，随后按实测需要支持分组就绪。副本搬运始终由 MoonEP 发起，FSDP 只提供生命周期回调。

| 数据流 | 建议默认路径 | 换路径的条件 |
| --- | --- | --- |
| A5 MXFP8 前向权重 | 可映射边继续用 peer read，其他边合并走 HCCL | 先排查本地发布与统计的依赖。只在缺失映射的边上比较显式收发 |
| A3 BF16 前向权重 | 保留打包 A2AV，先量出控制回读和整表等待 | 同一布局下，稀疏收发能更早释放关键任务且整网有收益时再启用 |
| 反向专用权重 | 优先保留微批清单与按反向消费顺序预取 | 只对已证实来不及的边试提前发送或独立读取，限制驻留量 |
| 副本参数梯度 | 满足条件时保留 EP × EFS 融合 A2AV | 只有端到端数据支持才拆分，必须包含最终分片归并成本 |

### 为什么单换通信 API 可能完全无效

假设卡 7 的本地专家可以在 20 µs 开始算，耗时 70 µs。两个副本分别在 40、100 µs 就绪，各算 20 µs。假设串行计算、输入已到、通信能独立推进，暂不计其他开销。

| 消费方式 | 时间线 | 完成时间 |
| --- | --- | ---: |
| 全表等待，A2AV 或多笔 P2P 汇合后统一交付 | 等到 100，算本地 70，再算两个副本 40 | 210 µs |
| 本地先算，所有副本一起交付 | 20–90 算本地，等 10，再算两个副本 | 140 µs |
| 每个副本独立就绪 | 20–90 算本地，90–110 算第一个，110–130 算第二个 | 130 µs |

这个例子里，允许本地先算能拿回 70 µs，进一步细分只多拿回 10 µs。若第一个副本的 token 到 110 µs 才到，细分的收益还会消失。实际还要看卡 7 的结果是否决定其他卡结束时间。**应先验证消费者能提前做多少有用工作，再决定是否为逐边完成付出代价。**

## 2. 双机实测给出的优先级

原始目录为工作区 `hyper/moonep_benchmark/network/overnight_20261222/profile_16p_1222/`。比较 `mx.yaml` 和 `hot.yaml`，A5 双机 16 卡，EP16、CP8、EFS1，16 专家，每卡一个原专家和一个副本槽，Top6，H=5120，I=2304，序列长 32768，8 层 LLM，微批大小 1，全局批大小 4，每步两个微批。历史 MoonEP 配置名为 `k64_peer`，接收系数 1.3。当前入口见第 3 节。两方案没有锁定相同的物理分配和容量策略。这组数据能定位现象，不能证明当前提交或 A3 的性能，也没有覆盖跨 EFS 梯度归并。

### 2.1 整网和专家区间分别看

`validated.json` 的第 4–19 步每步取 16 卡最慢值，再对 16 步求均值。差值统一为 MoonEP 减 HotReplica，耗时为 ms。

| 指标 | MoonEP | HotReplica | 差值 |
| --- | ---: | ---: | ---: |
| 整步均值 | 1602.30 | 1596.56 | +5.74，约 +0.36% |
| 整步中位数 | 1602.92 | 1595.17 | +7.75 |
| 峰值 allocated，GiB | 34.13 | 36.58 | −2.45 |

两组步耗时标准差约 13.30 和 15.77 ms。单轮数据不足以判定稳定胜负。以下单独分析第 20 步第 2 个微批，每卡先累计同类层，再取 16 卡均值。只在同卡上相减，避免直接比较两台服务器的绝对时间。

| 区间 | MoonEP | HotReplica | 差值 |
| --- | ---: | ---: | ---: |
| 8 次原始前向，路由 TopK 结束至 MegaMoE 核开始 | 47.299 | 37.780 | +9.519 |
| 8 次原始前向，核开始至核结束 | 49.878 | 53.280 | −3.402 |
| 同一批前向，TopK 结束至核结束 | 97.177 | 91.059 | +6.118 |
| 5 次重算，仅核内 | 26.129 | 25.115 | +1.014 |
| 8 次反向，仅核内 | 55.359 | 58.539 | −3.180 |

前两行相邻，可以合成第三行。其余行缺少核外区间，不能据此推算整步。尤其不能把单个微批的 +6.118 ms 与另一组步骤的 +5.74 ms 直接对应。HotReplica 的核内包含自身副本工作，MoonEP 的核外承担一部分工作，单看核时长容易误判。

### 2.2 哪几层值得先查

复查两组共 32 份原始 SQLite。F0 到 F7 按原始前向的调用顺序从零编号。下表为 16 卡均值，单位 ms，末列由未舍入值相减。

| 层 | MoonEP 入核前 | Hot 入核前 | MoonEP 整段 | Hot 整段 | 整段差值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| F0 | 12.930 | 10.048 | 20.095 | 20.538 | −0.442 |
| F1 | 5.353 | 4.205 | 12.844 | 13.687 | −0.843 |
| F2 | 6.366 | 6.703 | 12.801 | 12.387 | +0.414 |
| F3 | 4.844 | 3.263 | 12.000 | 8.814 | +3.186 |
| F4 | 5.103 | 3.343 | 10.782 | 8.767 | +2.015 |
| F5 | 4.152 | 3.327 | 9.643 | 9.118 | +0.526 |
| F6 | 4.525 | 3.548 | 9.381 | 8.806 | +0.575 |
| F7 | 4.027 | 3.343 | 9.631 | 8.944 | +0.687 |

F3、F4 合计慢约 5.20 ms，占这次前向净差约 85%。这只是分层差值的算术贡献。F0 入核前多花约 2.88 ms，整段反而快约 0.44 ms，适合作为对照，检验优化是否只是把等待移进核内。

### 2.3 前向 A2AV 假说与时间线不符

检查 `COMMUNICATION_OP` 中 `rankSize=16` 且名称匹配 `hcom_alltoall%` 的记录。MoonEP 每卡有 16 条，**16 张卡的第一条都在各自 F7 核退出之后**。128 个前向 TopK 到入核窗口中交叠数为零。HotReplica 该筛选下为零。此结论只覆盖上述记录，无法排除映射读取、其他通信域或核内通信。针对这份样本，删除前向 EP16 A2AV 没有直接可删的时间段。

进一步按每卡事件顺序拆解 MoonEP 的 47.299 ms。每个窗口都恰有一条 EP16 AllGather 完整落在 TopK 结束与 `ReplicaPrefixes` 开始之间。

| 连续区间 | 8 层累计均值，ms | 能确定的事实 |
| --- | ---: | --- |
| TopK 结束 → AllGather 开始 | 32.594 | 占约 69%，包括此间所有任务、排队及等待，尚未分离发布依赖 |
| AllGather 开始 → 结束 | 4.225 | 包含可能的对端迟到，不能视为纯传输 |
| AllGather 结束 → ReplicaPrefixes 开始 | 0.325 | 两个设备事件之间的间隔 |
| ReplicaPrefixes 开始 → RenderReplicaSource 结束 | 0.237 | 这两个标记覆盖的规划区间，未包含全部路由准备 |
| RenderReplicaSource 结束 → 大表 IndexSelect 开始 | 1.773 | 需要补充流依赖和发射时间 |
| 大表 IndexSelect 执行 | 2.092 | 输出形状含 `8910,8192`，与物理权重聚集相符，包括本地数据与填充，不能当作纯远端带宽时间 |
| IndexSelect 结束 → MegaMoE 开始 | 6.053 | 仅 F0 就占 4.689 ms |

**32.594 ms 是调查范围，不能当作可优化收益。** HotReplica 在相同筛选下没有对应的 EP16 AllGather 边界，双方共享的准备工作也会落在这个区间。要对照路由 ID 可用、计数就绪、权重发布完成、主机提交和设备真正执行这五个时刻。

### 2.4 核内是否一直在等慢卡

`profile_comparison.json` 的外部入核离散度按每台服务器逐层计算“本机最晚开始减本机平均开始”，累计后对两台取均值。前向为 8.800 对 1.225 ms。它描述服务器内到达差异，不能代替跨机最慢卡时间。内部 profiler 只采了 rank 0、4、8、12，同类事件取时间并集，避免重复算并行任务。

- 前向 ReadyHandshake 为 13.036 对 13.889 ms，重算和反向该项分别多约 1.363、0.904 ms。F0 前向握手少约 2.686 ms，F3 多约 1.953 ms。部分卡提前进入握手，可能同时在做可重叠的工作。
- 核内 Dispatch 与 Combine 的并集，前向约 14.11 对 14.59 ms，反向约 24.84 对 24.89 ms。两种方案仍要运送 token，拆出副本通信不会自动缩短这段。
- 整个采样微批内，MoonEP 外部 UINT8、FP32 AllToAll 类事件按权重、梯度归类后，平均并集约 14.18、16.74 ms。扣除与计算重叠的区间后剩约 0.37、2.94 ms。这里没有计入 peer read，也看不到带宽争用引起的计算变慢。两个剩余值既不能相加当收益，也不能作为收益上限。

因此优先追踪 F3、F4 的最后一个前置依赖及其下游任务，用 F0 验证等待是否转移。现有采样无法唯一确定慢在哪一张卡、哪条权重边。

## 3. 当前两仓怎样协作

### 3.1 从路由到第一块计算

1. MoonEP 在 [绑定规划器](../../hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L222) 后，用[当前微批计数](../../hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L272)调用 [MoonEPDevicePlanner](https://github.com/yaoyifanx/hyper-multicore/blob/edb1336e8e38e7a3abc67e9a6b64cc1c0acfccc1/hyper_multicore/modules/mega_moe/hot_replica/mx_fixed_route.py#L147)。收集的是来源卡 × 逻辑专家的计数，来源卡本地排序与统计通信可以并行。没有依赖上一微批的热点预测。
2. [Shed](https://github.com/yaoyifanx/hyper-multicore/blob/edb1336e8e38e7a3abc67e9a6b64cc1c0acfccc1/hyper_multicore/ops/common/mega_moe/moon_device_plan.h#L140) 找最重卡，从其保留行数最多的专家切出一段。候选先检查余量、空槽、可达性、切分约束，再优先一次解超载，比较服务器方向峰值、跨机与否等。这里的峰值按迁移次数估算。[链路重排](../../hyper_parallel/distributed/expert_parallel/moonep/routing/replica_links.py#L41) 还能在约束下交换落点。现有规划已经看全 EP，尚未预测哪一批 token 会被哪一笔权重阻塞。
3. A5 的 [_bind_peer](../../hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L582) 提交本地量化权重的发布。[统计提交](../../hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L125) 先等本卡 `published`，再发起计数 AllGather。这样表决完成同时证明全体已发布。[双缓冲发布](../../hyper_parallel/distributed/expert_parallel/moonep/peer_weights.py#L213) 还依赖下一次发布栅栏保护旧读者。**此时发布的是本地原专家，实际副本落点尚未确定。**
4. 规划完成后，权重流等路由事件，执行[映射读取](../../hyper_parallel/distributed/expert_parallel/moonep/peer_weights.py#L286)或[混合读取](../../hyper_parallel/distributed/expert_parallel/moonep/peer_weights.py#L224)。全映射时可直接使用设备槽位。混合或缺失映射时需要 `HostControl` 提取分片信息，同时可以生成物理 ID。混合路径需要等缺失边的 HCCL 结果再组装。全映射仍有本地打包、索引读取、物理表写入和就绪等待。
5. [权重租约](../../hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L398)交给 [MXFP8 前向](https://github.com/yaoyifanx/hyper-multicore/blob/edb1336e8e38e7a3abc67e9a6b64cc1c0acfccc1/hyper_multicore/modules/mega_moe/backends/mxfp8/autograd.py#L197)或 [BF16 前向](https://github.com/yaoyifanx/hyper-multicore/blob/edb1336e8e38e7a3abc67e9a6b64cc1c0acfccc1/hyper_multicore/modules/mega_moe/backends/bf16/autograd.py#L700)。[权重取得](../../hyper_parallel/distributed/expert_parallel/moonep/expert_parameters.py#L477)在消费流上等当前所需的物理表或轴。这个依赖会把与迟到副本无关的工作也挡在启动前。流等待并不等于 CPU 阻塞。
6. 核内还有[调用代际握手](https://github.com/yaoyifanx/hyper-multicore/blob/edb1336e8e38e7a3abc67e9a6b64cc1c0acfccc1/hyper_multicore/ops/common/mega_moe/invocation_protocol.h#L15)和[执行调度](https://github.com/yaoyifanx/hyper-multicore/blob/edb1336e8e38e7a3abc67e9a6b64cc1c0acfccc1/hyper_multicore/ops/common/mega_moe/mxfp8_worker.h#L131)。握手保护共享空间和本次调用的协议状态，可与部分本地准备重叠。它不负责证明某张卡的外部副本已写完。已有[副本就绪机制](https://github.com/yaoyifanx/hyper-multicore/blob/edb1336e8e38e7a3abc67e9a6b64cc1c0acfccc1/hyper_multicore/ops/common/mega_moe/replica_weight_ready.h#L104)展示了原专家直接用、副本按槽和投影检查代际的思路。外部生产者的地址、可见性和生命周期仍需单独对接验证。

当前 A5 全映射前向的主要依赖如下。箭头代表必须先满足的条件，同一行的任务未必占用同一条流。

```text
FSDP hook → 本地权重准备 → 量化与发布 ──────┐
Router → TopK → 直方图与有效性检查 ─────────┴→ EP 统计 → 设备规划 ┬→ 物理 ID ─────┐
                                                                └→ 聚集权重 → ready ┴→ 入核
入核 → 调用握手、Dispatch、分块计算、Combine → 本卡输出
```

这解释了为什么“Dispatch 要等权重”在当前路径上成立。入口把二者串起来了。从数据关系看，发送 token 需要物理路由、缓冲区和调用协议可用。目的卡做第一块 GMM 时才必须有该块对应的权重和输入。若核内允许提前接收，还要给等权重的 token 留出有界空间，防止它们占满队列。

### 3.2 A3、反向和 NF 的边界

- A3 BF16 的 [current_k64](../../hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L287) 把计数、槽位、配额合并回读，CPU 压紧分片并准备显式路由表。[权重交换](../../hyper_parallel/distributed/expert_parallel/moonep/expert_parameters.py#L585)打包两份权重，[调用准备](https://github.com/yaoyifanx/hyper-multicore/blob/edb1336e8e38e7a3abc67e9a6b64cc1c0acfccc1/hyper_multicore/modules/mega_moe/invocation.py#L124)还涉及显式表填充与上传。改成主机逐条 send/recv 仍要知道目的卡和长度，无法自动消除这次回读。应单独记录控制 D2H、CPU 处理、表 H2D 和权重到达。
- A5 即便前向走 peer，[微批清单与反向预取](../../hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L637)仍会为反向轴调用 [exchange_mxfp8_axis](../../hyper_parallel/distributed/expert_parallel/moonep/expert_parameters.py#L502)。[交换初始化](../../hyper_parallel/distributed/expert_parallel/moonep/expert_parameters.py#L37)与稳态需要分开看。不能把整个微批的权重 A2AV 都算到前向。
- 反向中的 dA 需要 W2，dX 需要 W1，dW2 和 dW1 主要依赖激活与上游梯度。实际释放顺序还受重算影响，见 [MegaMoE 设计](https://github.com/yaoyifanx/hyper-multicore/blob/edb1336e8e38e7a3abc67e9a6b64cc1c0acfccc1/docs/design/mega_moe_design.md#L45)。若重算先用到 W1，就不能简单固定成“先发 W2”。对每个轴取重算和反向中最早的实际消费点。
- [副本梯度交付](../../hyper_parallel/distributed/expert_parallel/moonep/gradient_exchange.py#L221)可能直接发往多个最终分片拥有者。EFS 跨超节点时，前向可读性无法证明梯度路径也可读。遵守 [梯度交换设计](moonep_gradient_exchange.md) 中的同步步、梯度累积和回退条件。NF 只复用 MoonEP 的边描述、聚合、统计、清单和正确性检查，保持独立于 HyperMulticore。

## 4. A2AV、显式收发和远端读取怎样取舍

| 机制 | 谁要参与 | 消费端通常能看到什么 | 主要成本或风险 |
| --- | --- | --- | --- |
| 动态 A2AV | 同一通信组按一致顺序提交，空卡也要遵守协议 | 当前封装的一次完成事件 | CPU 分片控制、同组发起顺序、合批中的慢边 |
| 成对 send/recv | 发送和接收双方匹配 | 每笔或每批完成状态，取决于后端和流 | 主机下发、匹配顺序、首尾小包、串行流上队头阻塞 |
| 已映射远端读 | 源端先发布并保持存活，目标按地址读 | 可以按批记录事件，当前大表读取仍整批交付 | 映射能力、共享出口热点、发布与回收、内存可见性 |
| 固定容量交换 | 预先确定边和上限 | 固定批次完成 | 省去动态长度控制的同时增加填充字节和缓冲区 |

A2AV 的零长度边不携带有效权重负载。集合参与不等于每对卡都传一份权重，也不能据此推断每次完成都等价于全局 barrier。实际依赖由通信实现、流顺序和消费者等待位置共同决定。相反，即使每笔都是 P2P，最后用一个事件汇合，慢边仍会卡住入口。多个读者同时从同一张卡取同一专家时，单边读也会竞争相同出口。

**选择规则**。规划统一输出逻辑边，运输层按可达性、目的卡、消费批次、布局及通信域合并。先比较同一来源和目的之间的首个关键批次与其余批次，避免直接拆成每个专家每个张量一笔消息。若全部批次都要在同一时刻用，合并更合理。若只有一条早到边能释放大量计算，且后端能独立推进，就优先给这条边单独完成信号。用实际的启动开销、争用和可释放计算量确定拆分点。

### 4.1 一个副本会带来多少流量

按两个投影共 `3HI` 个元素估算，忽略对齐、量化 scale、协议头及重复布局。上述模型每个专家有 35,389,440 个元素。单份 BF16 为 67.5 MiB，MXFP8 数据约 33.75 MiB，FP32 全梯度为 135 MiB。若前后向各传一个独立布局，按两次实际负载计。分片归并还要按每条边计算，不能把 135 MiB 乘给每个分片。

举例，假设 Dispatch 与 Combine 均按每行 H 个 BF16 元素传输，512 行从跨机往返变成完全本地，只节约 10 MiB。若需要额外跨机搬一次完整 BF16 权重，单看这条链路的总字节会增加。若它解除了最忙卡的计算长尾，并且权重在空闲时段传完，整层仍可能更快。实际 MXFP8 传输必须使用真实布局重新计量。**这也是不强制副本留在机内、不只追求最少副本数的原因。**

## 5. 规划器在核外，怎样联合考虑全体卡

### 5.1 哪些可以现在做，哪些需要核内支持

给定当前层来源计数 `C[s,e]`、逻辑专家归属 `owner[e]`、目标槽位和分配 `x[s,e,d]`，可以推导以下三张表。

- 权重边由 `owner[e] → d` 决定。同一个目的槽的一份权重可服务多个来源，不能按来源重复计费。
- Dispatch 边从 `s → d`，行数为 `sum_e x[s,e,d]`。Combine 逻辑上反向返回，按真实合并、去重和载荷格式计费。来源卡可能和权重卡完全不同。
- 每卡每专家计算量为 `sum_s x[s,e,d]`，还需计入分块末尾填充、投影切换与并行度。相同行数拆成很多小专家，耗时可能不同。

只给每专家总数会丢掉来源信息。当前来源计数足以按现有顺序和切分规则重建候选的来源区间，但无法精确恢复 token 共现、核内分块到达顺序和瞬时链路争用。先用区间交集估计变化量，不在每层物化完整三维张量。只有实测表明估计误差改变了关键选择，才增加更细的摘要。

### 5.2 用最后完成时间评价候选

给每个计算块 b 建立依赖。`D[b]` 表示该块所需来源数据全部到齐的时刻，`W1[b]`、`W2[b]` 表示相应投影可用时刻，`Q` 表示执行资源最早可用时刻。以下是估算模型，实际以核内任务粒度为准。

```text
D[b]      = max(该块依赖的各来源分片完成时刻)
F1_end[b] = max(D[b], W1[b], Q1[b]) + GMM1_time[b]
F2_end[b] = max(activation_end[b], W2[b], Q2[b]) + GMM2_time[b]
out[s]    = max(来源 s 需要的各结果返回并归并的完成时刻)
T_layer   = max_s out[s]
```

当前整表等待的模拟要在入口加上整表 ready。只有新接口能真正提前启动时，才按块使用上式。权重晚到对某一块直接造成的局部等待为 `max(0, W1[b] − max(D[b], Q1[b]))`。若还有别的块可运行，这段局部等待可能完全被盖住。通过固定其他条件、仅令这条边提前，再重算 `T_layer` 来估计实际收益。避免将各卡、各阶段独立的最大耗时相加。

每条传输边都映射到可能共享的卡出口、入口、服务器方向带宽及跨超节点链路。对同一资源上同时活跃的 W、Dispatch、Combine、反向权重与梯度按并发实测服务率估时。未知物理路径时用服务器方向队列做代理，明确预测误差。整层耗时至少受最慢依赖链和各共享资源工作量除以可用服务率约束，两类下界取最大值。模型不承诺找到全局最优解。

### 5.3 回到连续四层都发给 rank 7 的例子

若每层的读、计算、归并都已结束，下一层才占用同一入口，则前面三层已经传完的字节不会阻塞第四层。强行改发 rank 6 可能让更多 token 跨机。若 rank 7 还有上一层未完成的预取或梯度任务，下一笔边从该资源真正可用时开始估算。即使网络已空闲，也应把 rank 7 上一层输出偏晚造成的本层最早启动时间纳入模型。

例如 rank 7 入口还忙 60 µs，副本需传 40 µs，目标块输入在 70 µs 到，则权重会额外挡住 30 µs。rank 6 空闲，传输需 55 µs，同样输入在 70 µs 到，则权重等待为零。若改发 rank 6 导致输入改在 120 µs 到，rank 7 反而更早可算。最终还需比较回程和其他卡完成时间。**跨层只继承未完成工作与实际依赖。已完成流量不累计惩罚，也不拿旧路由预测新热点。**

### 5.4 通用规划算法建议

1. 先按现有路径得到合法基线。检查来源守恒、逻辑专家一致、物理槽唯一、可达性、切分粒度、各卡接收容量和实际内存预算。容量使用运行时与 MegaMoE 一致的整数上限，分别验证路由上限和物理缓冲区。若原布局合法，保留零迁移候选。
2. 只对估计的关键卡和热点专家枚举少量替代目的、切分点、等负载交换。保留既有方案。候选预算由设备侧实测规划耗时确定，兼容不同 EP、专家数、TopK、槽位和拓扑。没有机内强制偏好。
3. 只重算受影响的来源区间、权重边和共享资源队列。先按预计全卡完成时间排序，近似并列时依次选择峰值链路占用小、迁移字节少、稳定编号靠前的方案。计入规划自身增加的关键路径成本。第一版只在离线回放中运行复杂模拟。
4. 在线采用全组一致的拓扑和离线标定表，使用确定性整数评分。各卡私有时间戳只能用于诊断，直接参与决策会让不同卡算出不同收发清单。动态队列信息需要能从共同计划推导，或随现有统计包一致交换。禁止为每个候选额外同步或回读。
5. 如果改进失败，沿用已验证的合法基线。若基线也不合法，全组在提交不匹配通信前统一失败，报告容量、槽位和不可达原因。启发式没找到解不代表数学上无解。小规模用穷举校验可行率，区分真实无解与搜索遗漏。未经容量检查不能回退到原始路由。

## 6. 推荐实施顺序和接口边界

### P0　先证明哪条依赖在挡住下一项任务

只在诊断运行打开采样。同一条记录携带 step、micro、layer、原始前向或重算或反向、rank、调用代际、槽位与投影。标出以下时刻。

| 位置 | 采集点 | 要回答的问题 |
| --- | --- | --- |
| MoonEP 本地准备 | FSDP 回调、原权重可用、量化结束、预发布命中或失效、正式发布 | 是否发布太晚，还是路由统计自身太晚 |
| 控制与传输 | 计数可用、发布等待前后、AllGather 提交和设备开始结束、规划完成、物理 ID 就绪、每批读写完成 | 是哪张卡拖住表决，主机是否来得及提交，哪条边最后完成 |
| MegaMoE | 权重 acquire 前后、入核、握手、首末 Dispatch、输入块就绪、GMM 可运行和实际运行、末次 Combine | 慢在权重、输入、调度资源，还是回程 |
| 反向 | 清单可用、每层预取发起、首次实际消费、梯度分片完成、最终归并 | 哪笔通信和当前层争用，延后会不会拖慢反向 |

先以同卡流事件构造偏序，跨卡用同一个消息或任务编号连接生产与消费。跨机比较绝对时刻前校准偏移和漂移，报告误差。若误差超过待解释差值，只报告同卡区间和可证明的先后关系。所有卡采轻量事件，核内全量追踪用短窗口轮换，另跑无 profiler 对照。禁止在热路径逐层调用主机同步来取时间。

对发布依赖先看 `max(0, 本地发布完成 − 本地计数就绪)`，再查该卡是否决定全组统计完成。即便某卡局部等了很久，只要另一个必要参与者更晚到，消除前者等待也未必让全组提前。

### P1　优先尝试不改 MegaMoE 消费接口的优化

- 复用现有 FSDP 回调提供的时机，让 MoonEP 在合法租约内提前量化、打包并预放本地权重。统计预放命中率，跳层、重算或未命中时按真实调用顺序提交。路由仍取当前微批。若发布本来就早于计数，停止在此方向加复杂度。
- 对有证据的发布长尾，试将计数表决与权重发布解耦。先发计数，让规划与本地发布重叠。第一版可另设组级发布确认，读取前等待确认，同时验证旧缓冲区回收。只有新增确认成本低于节省时间才保留。更细版本由目标只等所需源的发布代际。
- 独立检查物理 ID 渲染、权重聚集与调用准备能否在不同流并行。保留已有重叠，避免再次串行化。若 F0 的主要成本只发生在初始化，单列冷启动，不把它外推到每一层。
- 反向清单继续批量收集。利用上一轮同形状测得的传输服务时间和本轮已知消费顺序，将预取排到仍能赶上消费的最晚安全时刻。先调预取深度，再考虑拆轴。遇到带宽争用时同时检查当前层完成时间和后续反向尾部。

**不能直接删掉 `wait_event(published)`。** 原来的表决同时承担发布可见性与缓冲区复用保护。拆开后需要证明远端读发生在数据和 scale 写完之后，旧空间重写发生在全部实际读者结束之后。本地流记录的事件本身无法替代跨卡可见性保证。

### P2　只在整表等待确实阻塞有用工作时引入分组就绪

下表是建议契约，字段名只用于讨论。保留整表接口作为兼容路径，先按原专家和所有副本分两组，再评估按槽位与投影细分。

| 接口 | 生产者 → 消费者 | 最少信息 |
| --- | --- | --- |
| `RoutePlan` | MoonEPDevicePlanner → MoonEP | 来源配额、目标槽、逻辑专家、可行标记、版本 |
| `TransferBatch` | MoonEP → 传输后端 | 来源与目的、布局与有效长度、映射或 HCCL、批次、最早消费次序 |
| `WeightLease` | MoonEP → MegaMoE | 稳定的本地地址、布局、scale、代际、分组就绪信息、整表回退能力 |
| `ConsumptionTrace` | MegaMoE → 离线分析 | 各批次首用、等待原因、最后读完时间。在线仅使用预先约定的静态能力和必要的释放信号 |

先分离原专家存储与副本写入范围。若当前索引操作同时重写整张表，必须先让本地部分稳定，不能在同一地址并发读写。允许 Dispatch 在路由及协议就绪后进入，优先调度输入和权重都齐的块，未就绪块进入有界待处理队列。保留公平性，避免一直跳过晚到块。若现有核只能在启动前等流事件，在核前加入第二个 wait 仍然无法实现核内分组消费。

**上线前必须证明通信可以独立推进。** 若常驻计算核占满资源，在核内轮询等待排在它后面的拷贝、HCCL 或标志写入，可能形成死锁。必须验证生产者有独立执行资源、写入顺序和可见性保证，且无跨流循环依赖。无法保证时退回整表等待。用延迟生产者、空槽、连续重用和跨机慢卡做压力测试。超时用于诊断与全组终止，不能在部分 rank 已提交后单边切换协议。

每次读写绑定调用代际、缓冲区、权重版本、槽位、投影和布局。数据与 scale 必须同代发布。源端等所有读者拷贝完成才能重写发布区，目标端等最后一次计算读取后才能复用物理表。重算沿用原逻辑映射并验证对应权重版本。无需 FSDP 理解副本拓扑，也无需在 MegaKernel 内加入副本搬运。

### P3　用真实轨迹校准候选评分

先回放 P0 的逐卡轨迹，比较当前策略与第 5 节候选。按整段完成时间检验预测的快慢顺序，单独保留其他微批和不同拓扑做验证。只有排序稳定、收益大于在线额外开销，才把简化评分放进现有设备规划路径。以共同的物理路由为输入先验证运输层，再允许规划变化。这样才能区分更好的落点与更好的重叠。整个方案不要求新增独立 AscendC 交付件。

## 7. 让实验能够否定方案

### 7.1 用两组变量分离传输收益与调度收益

先固定相同逻辑路由、物理槽、分片、精度、量化布局和预取深度，使用相同输入序列。映射可用的 A5 比较 A2AV 和 peer，无法映射时另做 A2AV 和匹配收发对照，不能把两类拓扑混为一组。

| 组别 | 权重传输 | 计算依赖 | 要验证的判断 |
| --- | --- | --- | --- |
| A | 聚合 A2AV | 整表 | 聚合基线 |
| B | 直接读取或匹配收发 | 整表 | B 对 A 隔离传输与控制成本 |
| C | 聚合 A2AV | 原专家先算，副本整批就绪 | C 对 A 量出集合通信仍能释放的计算 |
| D | 与 B 相同 | 与 C 相同 | D 对 B 测调度，D 对 C 测换传输 |
| E | 与 D 相同 | 逐槽或逐投影 | E 对 D 判断细分是否值得 |

A、B 在当前接口上先做等价性核对。C 至 E 需要新消费能力。若 C 与 D 相当，优先保留简单且覆盖广的后端。若 B 优于 A 而 D 与 C 持平，说明传输收益已被计算覆盖。若入核更早但输出不变，检查握手、缺输入、队列占用和网络争用，停止仅追求入核提前。

### 7.2 整网验收

1. 先复现 A5 双机 EP16，再覆盖单机、跨机同超节点、部分不可映射、跨超节点以及 EFS 大于 1。A3 BF16 独立跑基线。保持数据、模型、亲和性、训练步数、重算、优化器、路由上限与软件版本一致。HotReplica 用原生最优合法配置对照，同时记录实际接收峰值和内存差异。
2. 覆盖近似均匀、单热点、多热点、层间热点交替、同一来源多副本、零流量参与者、接收系数 1.2、1.3、1.5 和不可行输入。固定容量时记录每卡实际行数、填充、接收缓冲区及峰值显存。严禁以放宽上限或丢 token 换速度。
3. 先逐层比较逻辑 token 与分数、来源守恒、物理 ID 逆映射、权重与 scale 字节、每份梯度归属。相同打包布局应逐字节一致。再对照输出、输入梯度、专家梯度、优化器更新及多步 loss。低精度按相同精度基线的重复误差和仓库现有容差验收。覆盖梯度累积、同步步、重算、双缓冲复用和长时间运行。
4. 建议至少三轮交替顺序运行，充分预热，每组每轮至少 100 个稳定步，单列初始化和异常。主指标为每步全卡最大耗时的中位数、P95 和有效 tokens/s。对相同输入按连续步分块估计配对差值置信区间。若区间仍跨零，结论写为无法确定收益。报告最慢卡与整层尾部，分开记录 profiler 的扰动。
5. 新方案先胜过同版本 MoonEP 基线，再独立与 HotReplica 比较。建议仅在正确性通过、无新增超限、耗时差置信区间支持改善且 P95 无稳定恶化时默认启用。跨机收益取决于释放的关键等待能否超过新增共享链路争用，不能从 EP 规模直接推出。

## 附录　复查历史采样

在上述实验目录中，`validate.py` 与 `validated.json` 对应稳定步，`analyze16.py` 与 `profile_comparison.json` 对应内外 profiler。下面的只读脚本复算第 2.2、2.3 节，保存为 `inspect_moonep.py` 后执行 `python3 inspect_moonep.py . /tmp/moonep_windows.csv`。脚本按该次 trace 的顺序和形状识别算子，切换模型或 profiler 版本后须重新校验标记。它不从算子名推断因果。

<details>
<summary>展开 Python 脚本</summary>

```python
from pathlib import Path
import csv, sqlite3, statistics as st, sys
root=Path(sys.argv[1])
rows=[]
for tag in ('mx','hot'):
    paths=sorted((root/'results'/tag).glob('node*/profile/*/ASCEND*/ascend_pytorch_profiler_*.db'))
    assert len(paths)==16
    for path in paths:
        rank=int(path.stem.split('_')[-1])
        db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
        def task(pattern):
            return db.execute('''select t.startNs,t.endNs from COMPUTE_TASK_INFO c
                join TASK t using(globalTaskId) join STRING_IDS s on s.id=c.name
                where s.value like ? order by t.startNs''',(pattern,)).fetchall()
        gates=task('aclnnTopkV2%')
        kernels=task('HyperMegaMoeMxfp8%')
        assert len(kernels)==21 and len(gates)==26,(rank,len(gates),len(kernels))
        comm=db.execute("""select startNs,endNs,dataType from COMMUNICATION_OP o
            join STRING_IDS s on s.id=o.opName where s.value like 'hcom_alltoall%'
            and rankSize=16 order by startNs""").fetchall()
        if tag=='mx':
            pre=task('%ReplicaPrefixes%')
            post=task('%RenderReplicaSource%')
            reads=db.execute("""select t.startNs,t.endNs from COMPUTE_TASK_INFO c join TASK t using(globalTaskId)
               join STRING_IDS s on s.id=c.name join STRING_IDS so on so.id=c.outputShapes
               where s.value like 'aclnnIndexSelect%' and so.value like '%8910,8192%' order by t.startNs""").fetchall()
            assert len(pre)==len(post)==len(reads)==8,(rank,len(pre),len(post),len(reads))
            ag=db.execute("select startNs,endNs from COMMUNICATION_OP o join STRING_IDS s on s.id=o.opName where s.value like 'hcom_allGather%' and rankSize=16 order by startNs").fetchall()
        db.close()
        for i in range(8):
            gate=gates[2*i+1][1]
            start,end=kernels[i]
            assert (i==0 or kernels[i-1][1]<=gate) and gate<start<end
            hits=sum(a<start and b>gate for a,b,_ in comm)
            segments=dict.fromkeys(('to_ag','ag','to_pre','plan','to_read','read','after'),None)
            if tag=='mx':
                matches=[(a,b) for a,b in ag if gate<=a<=b<=pre[i][0]]
                assert len(matches)==1,(rank,i,len(matches),len(ag))
                cuts=[gate,*matches[0],pre[i][0],post[i][1],reads[i][0],reads[i][1],start]
                assert cuts==sorted(cuts),(rank,i,cuts)
                segments=dict(zip(segments,[(b-a)/1e6 for a,b in zip(cuts,cuts[1:])]))
            rows.append(dict(**segments,tag=tag,rank=rank,layer=i,gap=(start-gate)/1e6,raw=(end-start)/1e6,
                             span=(end-gate)/1e6,ep16_hits=hits,ep16_total=len(comm),
                             all_before_exit=sum(a<kernels[7][1] for a,b,_ in comm)))
assert len(set((r['tag'],r['rank'],r['layer']) for r in rows))==256
for t in ('mx','hot'):
    group=[r for r in rows if r['tag']==t]
    print(t,'gap,raw,span',*[sum(r[k] for r in group)/16 for k in ('gap','raw','span')])
    print('hits',sum(r['ep16_hits'] for r in group),'total/rank',set(r['ep16_total'] for r in group),
          'before F7 end',set(r['all_before_exit'] for r in group))
    for i in range(8):
        print(t,i,*[round(st.mean(r[k] for r in group if r['layer']==i),4) for k in ('gap','raw','span')])
with open(sys.argv[2],'w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

for k in ('to_ag','ag','to_pre','plan','to_read','read','after'):
 print(k, round(sum(r[k] for r in rows if r['tag']=='mx')/16,4), [round(st.mean(r[k] for r in rows if r['tag']=='mx' and r['layer']==i),3) for i in range(8)])
```

</details>
