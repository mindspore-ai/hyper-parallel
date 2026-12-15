# MoonEP 专家梯度通信设计

在支持的配置下，MoonEP 的 NF 和 MegaMoE 默认把副本梯度回传和 EFS ReduceScatter 合并为一次 HCCL AllToAllV。每个同步反向的专家层把原始专家和副本的梯度切片直接发给最终持有分片的 rank。接收端用 FP32 求和，把分片和完成事件交给 FSDP。这样省去了先回传副本、再启动 ReduceScatter 的串行依赖，不需要在 MegaMoE 内核里额外腾出计算时间来掩盖通信。

## 默认选择和回退

- `collective_managed` 和 `megamoe_managed` 在 EP 大于 1、副本容量大于 0、EFS 为 2 时自动检查布局。两个专家参数都要参与训练，按 FP32 规约，并沿专家轴以外的维度均匀切分。直达路径自动使用 FP32 原始梯度累加缓冲。
- 如需对照原有两段路径，在所有参与 rank 上统一设置 `execution_options={"direct_gradient_exchange": False}`。显式关闭 `gradient_accumulation_fusion` 或布局不满足条件时也保留原处理。两段路径在有副本时先在 EP 组回传并合并副本梯度，再按需在 EFS 组执行 ReduceScatter。no-sync 微步只回传副本，等同步步再做分片规约。
- 第一次前向恢复参数后，服务通过 EP 和 EFS 各一次小规模设备 AllGather 核对实际 rank 顺序。相同进程组的层共用交换对象，同一作业内复用通信组。每个 HSDP 副本的通信平面相互独立。仍可在 FSDP 包装后、第一次前向前调用 `set_expert_gradient_exchange` 指定交换对象。
- “一次”只统计每层同步反向的专家梯度数据交换。前向路由计数、token 通信、副本权重分发和 HSDP 副本间 AllReduce 各自保留。普通 MegaMoE 和 `collective_autograd` 不经过这个选择逻辑。

## 当前实现

- [MegaMoE](../../hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py) 请求原生 FP32 `dW1` 和 `dW2`。副本行保持 FP32 直到回传和归并结束。使用普通参数梯度容器时，归并完成后按容器 dtype 写入。
- NF 和 MegaMoE 复用同一个 FSDP 梯度 Hook。BF16 训练时，NF 的普通 K 轴分组 GMM 产出 BF16 副本梯度，`npu_grouped_matmul_add_` 直接把原始专家梯度写入 FP32 缓冲。在 A3 和 CANN 9.1 上，普通 GMM 的 BF16 输入要求 BF16 输出。 [NF 梯度调用链](../../hyper_parallel/distributed/expert_parallel/moonep/expert_parameters.py)
- [HyperParallel 通信封装](../../hyper_parallel/distributed/expert_parallel/moonep/gradient_exchange.py) 提供 `ExpertGradientExchange`。`AllToAllExpertGradientExchange` 在整个 EP × EFS 平面提交一次数据 AllToAllV，再按目标专家行在本地用 FP32 累加。MegaMoE 使用 FP32 数据类型。NF 的副本梯度为 BF16 时，AllToAllV 使用 BF16 数据类型，原始专家分片及其缩放系数按位放入双倍 BF16 槽位，接收后恢复 FP32 视图。每个 HSDP 副本使用自己的平面。
- 直达路径复用前向的路由计数 AllGather 和 HostControl。启用直达时，原有的计数交换覆盖 EP × EFS 平面，各 EFS 坐标仍独立运行原来的 EP 分配规则。NF 用现有张量分配器生成另一 EFS 坐标的副本行掩码，随原 Plan 控制包一起回传。MegaMoE 的设备路径用原生分配器生成两组副本，Host 路径在已回传的计数表上编译两份分配。反向由原前向 Plan 取得接收行和 splits。
- 设 `p` 是源 EP rank，`o` 是原始专家所在 EP rank，`i` 是源 EFS 坐标，`j` 是分片目标。对消息 `(p,i) → (o,j)`，副本行数是原 `Plan_i.weight_recv[p][o]`，也等于 `Plan_i.weight_send[o][p]`。每行改用 EFS 切片的元素数，接收端按对应的 `send_slots[o][p]` 累加。若 `p=o` 且 `i≠j`，额外发送原始专家分片。缩放系数可在前向后设置，因此源 EFS rank 把每参数一个 FP32 系数附在其固定的原始梯度分片末尾，随同一次数据 AllToAllV 传输。

### MegaMoE 工作区容量预留

GLM 的 push 路径用两个初始容量计算对称堆。VeOmni 在建模时读取 `VEOMNI_MOONEP_INITIAL_TOKEN_CAPACITY` 和 `VEOMNI_MOONEP_INITIAL_RECEIVE_CAPACITY`，并由 HyperParallel 传给 MegaMoE。本次取值为 14080 和 97280，均按 128 行对齐。
启用容量配置需要 HyperMulticore 的 `MegaMoeTuningOptions` 提供对应字段。A3 的设备侧路由 Plan 由 HyperParallel 的原生扩展生成。该扩展接受全 EP 计数，输出物理专家路由及副本权重和梯度的收发清单。MegaMoE 消费设备计数和已回读的容量摘要。

在已加载 CANN 环境的 A3 上运行 `bash build.sh --moonep-plan`，可将扩展打进 HyperParallel wheel。从源码运行时，将 `HYPER_PARALLEL_NATIVE_OUTPUT_ROOT` 指向 `build/native/payload/hyper_parallel`。扩展缺失、设备不受支持或路由表超出 UB 容量时，使用 Host Plan。

| 预留项 | 含义 | 对应缓冲 |
| --- | --- | --- |
| source token 容量 14080 | 每个 EP 源 rank 在路由展开前的物理 token 容量 | TopK 为 8 时，路由结果缓冲按 `14080 × 8 = 112640` 行规划 |
| receive row 容量 97280 | 单个专家执行 rank 从整个 EP 组接收的 token-to-expert 行容量 | push 专家接收缓冲按 97280 行规划，同一个 token 命中多个专家会贡献多行 |

实际 dispatch 和 combine 仍按每步真实 token 数和路由执行。接收容量跟热点分布有关，需要和源容量分开估算。达到容量后，下一次超限会按组内最大负载重算布局。若现有对称堆不足，重建涉及组内停用旧缓冲、重建 SHMEM 及重绑工作区。预留把这部分开销移到首次初始化，代价是为峰值负载保留 HBM。两个容量都充足时，后续层和 step 可以复用工作区。

## 算子契约

HyperParallel 持有实际进程组、Mesh 顺序和 FSDP 分片布局。直达交换由 FSDP 的 `fsdp_reduce_gradients` 触发，使用两组原始专家 FP32 累加缓冲、当前 microbatch 的副本梯度、路由、分片描述和原有缩放系数。每个参数的分片描述给出形状、stride、转置、分片维度、padding 和在最终平坦输出中的偏移。这个偏移与 FSDP 消费和 HSDP AR 的缓冲布局一致。

后端的 `reduce` 返回 `(output, sizes, completion)`。`N = sum(sizes)` 是最终分片的元素数，`output` 是连续 FP32 的 `[N]`，包括完整 EFS 组对应位置的贡献。完成对象的 `wait()` 在消费流建立设备依赖。HyperParallel 将共享完成对象和参数分片视图交给 FSDP。FSDP 原有的消费点执行全 EFS 的 AVG 除法，HSDP 副本 AllReduce 随后使用原副本组。

### 通信量

设 EFS 组大小为 `S`，单 rank 最终输出分片的 FP32 字节数为 `O`，该 rank 代算并需要回传的有效 FP32 副本梯度总字节数为 `G`。以下按每 rank 的梯度 payload 发送量计算，本地读取、协议头、控制包和 HSDP AR 单独计量。

| 路径 | 原始专家部分 | 副本部分 | 逻辑发送量 |
| --- | --- | --- | --- |
| 副本 AllToAllV + EFS RS | EFS 环式 RS 在 `S-1` 轮各发送一份大小为 `O` 的块 | 完整有效副本先发到原始专家所在 rank | `(S-1) × O + G` |
| 直达 AllToAllV + 本地求和 | 原始专家梯度切成 `S` 份，本地读一份，其余直发 | 每个有效副本切成 `S` 份，每个目标分片收到其中一份 | `(S-1) × O + G` |

同 dtype、路由和分片布局下，两条路径的逻辑梯度 payload 相同。以 HSDP 的 EP4 × EFS2、128 专家、`H=4096`、`I=1408` 为例，每个完整 FP32 副本的 gate/up 和 down 共 66 MiB，`O=1056 MiB`。若本 rank 代算两个副本，两种路径都发送 `1056 + 2 × 66 = 1188 MiB`。EFS2 直达路径的固定原始梯度包另含两个 FP32 系数，共 8 B。前向原有的计数交换范围扩大，控制流量和另一 EFS 分配的计算成本需要单独计量。实际延迟受链路、peer 数、rank 到达差和接收端归并影响。

NF 场景中的 `O` 仍按 FP32 计字节，`G` 按副本的 BF16 计字节。沿用上面的两个副本示例时，NF 的逻辑发送量为 `1056 + 2 × 33 = 1122 MiB`。若一条副本消息的 BF16 元素数为奇数，补一个元素以保持同一缓冲内的 FP32 分片地址对齐。

## SHMEM 梯度交换设计记录

A3 16 卡 NF 的历史穿刺中，SHMEM 交换耗时中位数为 19.855 ms，HCCL 为 43.260 ms。20 步对照的稳定步耗时分别为 2.715 s 和 2.703 s。梯度交换原型已从代码中移除。以下保留跨超通信量估算和协议设计。

跨超需要另算 RoCE 字节。设 `S=C×L`，各超节点的 EP 组完整落在本域，分片大小一样。全平面逐源直达跨超约发送 `(C-1) × L × O + (C-1)/C × G`。同一个 SHMEM 调度若先把本域对同一目标的贡献变成一个部分和，跨域理想发送量为每 rank `(C-1) × O`。例如 EFS4 分在两个超节点、每超节点两个 EFS rank，逐源直达跨超发送 `2O + G/2`，算子内部按域合并可降到 `O`。这两种策略由同一个 SHMEM 算子规划。EP 本身跨超或拓扑不规则时，按每条发送描述的源域、目的域和有效长度聚合字节数。

### SHMEM 传输协议

1. 在初始化时从实际 rank 表求相互可达的 PE 以及对称堆和信号地址。所有参与者对后端选择达成一致。前向 Plan 在 Device 上保存 `副本槽 → 原始专家 EP 坐标、本地专家行`，按相同的前向序号交给反向。NF 可从设备几何的有效专家列表生成，原生 MegaMoE 在 render 输出中生成。发送方按静态分片描述生成目的地址，接收方用设备描述和完成信号知道每个块的来源。
2. 原始专家只发属于其他 EFS 槽的切片，本槽直接读本地累加缓冲。副本按目标 EFS 分片分块。每个任务携带源 EFS 坐标、专家行、参数编号、偏移和长度。零贡献仍发布结束通知，只发有效数据，padding 在目标补齐。按 peer 聚合小块，分别统计原始专家梯度、副本梯度和控制字节。
3. 使用每源独立的槽位和完成序号，发送 worker 在数据对端可见后发布 ready，接收并规约后返还 credit。RoCE 路径向 SDK 提交注册的对称窗口内地址及偏移，由 SDK 做对端地址换算，MTE 则用它自身的 peer 映射。数据和通知采用同一有序提交链，跨队列的发布显式等待对应传输完成。每个 peer/QP 由固定 worker 提交和 quiet。接收端按输出块分配唯一归并 worker，用固定源 rank 和副本顺序做 FP32 累加。预分配有界槽位，发送和接收都能持续推进，避免某个 peer 的等待堵塞其他 peer 的通知。分片可读和输入可回收分别跟踪，FSDP 订阅分片完成事件。
4. 精度顺序按源 EFS 坐标分别执行 `原始梯度 + 按顺序加入副本 → FP32 缩放`，然后求 EFS SUM。缩放系数来自持有该源 EFS 坐标原始专家梯度的 rank，目标端在完成该源坐标的归并后应用。穿刺用 FP32 `addcmul_` 合并远端缩放后的部分和，按 FP32 容差逐元素对照参考。正式内核如需复现乘加各自的舍入，就分别执行乘和加。改变求和顺序时与独立 FP32 参考比较误差，保持 AVG 的分母和 HSDP AR 语义。

### A3 和 A5 的能力与接入

| 平台 | 域内数据面 | 跨超数据面与依据 |
| --- | --- | --- |
| A3 | 有直达映射的 peer 使用 MTE，其他域内链路按实际能力选择 | 引入设备侧 SHMEM RoCE。LongCat 在 16 个 `Ascend910_9382` 逻辑 NPU 上做了单节点强制 RoCE 验证。可以借鉴它的注册地址、peer/QP 归属、ready/credit/done 和容量协议 |
| A5（Ascend 950PR/950DT） | 同一套基于 peer 能力的 MTE/RoCE 选路 | 使用匹配 SDK 和 RNIC 的 SHMEM RoCE。CANN SHMEM 记录了 HNS_1825 RDMA 能力，昇腾也公布了 A5 基于 1825 的跨机 RDMA |

LongCat 参考分支用设备侧 RoCE 搬运 dispatch、combine 和 dX，其副本权重与副本 dW 使用 P2P 路径。MoonEP 借用传输与完成协议，在接收端按 EFS 分片做 FP32 规约。LongCat 的 16 卡记录来自 rebase 前的版本，真正的双超节点和 A5 MoonEP 梯度规约都需要各自的验收。 [LongCat RDMA 验证](https://github.com/zhangfeiran/hyper-multicore/blob/feat/longcat-adaption/examples/longcat_flash/RDMA_VALIDATION.md) · [CANN SHMEM 版本说明](https://gitcode.com/cann/shmem/blob/master/README_en.md) · [昇腾 A5 跨机 RDMA 公告](https://www.hiascend.com/productbulletins/detail/830)

HyperMulticore 的 RoCE 接入维护一张 `global rank → SHMEM PE → peer transport` 表，并在初始化时于完整梯度通信域一致确认超节点 ID、RNIC 和可注册对称窗口、传输引擎及协议版本。优先复用与 MegaMoE 兼容的进程级 SHMEM Root。Root 需要覆盖 EP、EFS 以及域间传输涉及的所有 PE，否则使用可用的 HCCL 路径。能力由真实链路和初始化握手决定。同域 peer 优先选高速链路，跨域或缺少该链路的 peer 使用可达的 RoCE。全 RoCE 用于单独验收传输协议。EP 跨超时，MegaMoE 的 token dispatch、combine、dX 也要接通混合数据面，原始专家权重搬运继续用其受支持的路径。通信已提交后若出现跨域故障，按统一错误处理收敛，后端切换放在下一次完整初始化。

### 全平面 SHMEM 调度

SHMEM 根据 `aclshmemi_get_state()->topo_list[peer]` 读取从本 PE 到目标 PE 的能力。字段在设备侧按匹配 SDK 的能力常量解释。下面是参考分支使用的位值及其选路。同一个通信平面的 rank 使用同一模式，构建计划前检查所有必需 peer。

| Peer 能力 | 位掩码 | `mte_roce` | `roce` |
| --- | --- | --- | --- |
| 自己 | — | 本地 MTE | 本地 MTE |
| 仅支持 MTE | `0x01` | MTE | 初始化失败 |
| 仅支持 RoCE | `0x02` | RoCE | RoCE |
| 同时支持 MTE 和 RoCE | `0x03` | MTE | RoCE |
| 两者均不可达 | `0x00` | 初始化失败 | 初始化失败 |

每条发送描述指向实际的 `(原始专家 EP 坐标, 目的 EFS 分片)`，保留源 EFS 坐标、专家行和缩放边界。SHMEM 将描述映射到实际 PE，逐 peer 选引擎。接收端由唯一 worker 对目标块执行 FP32 归并，并在收到所有预期贡献后发布最终完成。EP 和 EFS 可各自跨超，使用同一套分片语义。

正式内核由发送侧用本 EP 的前向 Plan 生成发送描述，在设备侧随数据发布实际块数和目的偏移。接收侧根据每源描述和完成信号消费有效行，固定 EFS 分片的大小由静态分片布局给出。全平面的 Host splits 专用于 PyTorch AllToAllV 穿刺。

如直达使 RoCE 字节过多，可在同一 SHMEM 计划内先合并同域贡献，再按目标分片经 RoCE 发送部分和。对每个源 EFS 坐标，原始专家和其副本贡献先归并、再应用该源的缩放系数，随后按域累计已缩放的部分和。任何改动求和顺序的计划都需要单独验精度。即使某个域的贡献缺失，各块也按预期来源和轮次完成。FSDP 端始终收到最终 `[N]` 的输出。

### FSDP 时序和交付条件

```text
主计算流    dW 就绪 ─ Hook 提交 ─ Router 反向 ─ 后续反向 ──────────→
SHMEM 算子              └─ MTE / RoCE 分块传输和归并 ─ 最终分片完成
FSDP 消费                                                 └─ AVG / HSDP AR
```

设计中，Hook 把输出视图和共享完成对象登记到现有 FSDP 队列。HyperParallel 编排专家梯度交换，SHMEM 后端负责 PE 选择和缓冲生命周期。分块流水时，最终事件覆盖所有输出块。这个交付契约与现有 AllToAllV 直达路径一致。

验收先在 A3、A5 分别做真实双超节点的定向 Put/Get 和完成信号测试，核验 peer 实际走 RoCE，同时覆盖混合域内高速链路。再用同一份 FP32 梯度和路由，以现有两段路径为基线，对比 SHMEM 逐源直达和算子内按域合并。至少覆盖无副本、热点副本、EP 域内而 EFS 跨超、仅 HSDP AR 跨超，以及跨超 EP 的布局。比较逐参数梯度、最慢 rank 的步时、分片 ready 和 Router 的交集、跨超 payload 和 RNIC 计数、分配器重试、预留显存与对称堆峰值。
