# 从一个热点专家看懂 MoonEP 怎样调用 HyperMulticore

这份走读以 [8 卡 MXFP8 配置](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/training_config_moonep_8p_peer.yaml#L92) 为主线。先跟着专家 5 走完一个微批，再看第 7 节的逐文件索引。文中的代码链接固定在 HyperMulticore `e15aa3d` 和 HyperParallel `6407b92`，方便分支继续演进后核对。覆盖范围是 HyperMulticore 自 [共同基线到本次代码提交](https://github.com/yaoyifanx/hyper-multicore/compare/d781e332ea2c4cd797fc0ca81ba6a803f07e40d7...e15aa3ddac1662839c2079ab68840bc3a68f7ca9) 的全部 31 个改动文件。

## 1. 先分清谁做决定，谁搬数据

假设专家 5 在卡 2 上，今天这批数据有很多 token 选中了它。卡 6 有空位，可以分担一部分。整个改动要解决的是让卡 6 拿到正确的参数、收到恰好分给它的 token，最后把算出的梯度加回专家 5。

| 问题 | 由谁回答 | 读代码时看什么 |
| --- | --- | --- |
| 一个 token 该选哪几个专家，分数是多少？ | 模型的 Router | [专家层入口](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/components/modules/moe/grouped_experts/ep/moonep_grouped_experts.py#L176) 收到逻辑 ID 和分数。后续只改执行地点。 |
| 要在哪些卡放副本，各来源卡各发多少行？ | HyperParallel 收集当前层计数，调用 HyperMulticore 的独立规划器 | [绑定规划器](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L222) → [执行规划](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/hot_replica/mx_fixed_route.py#L147) → [Build](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/ops/common/mega_moe/moon_device_plan.h#L250)。只输出表格。 |
| 什么时候准备权重，哪些卡要读？ | HyperParallel 的 MoonEP | [FSDP 预取回调](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/components/modules/moe/grouped_experts/ep/moonep_grouped_experts.py#L609) 传递时机，[_bind_peer](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L568) 决定发布、读取或发起集合通信。 |
| 谁把 token 发到执行卡、做两次专家矩阵乘、把结果合回去？ | HyperMulticore 的 MegaMoE | [run_forward](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L364) 把物理 ID、原始分数和权重接口一起交给 [MegaMoeExperts.forward](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/module.py#L864)。 |
| 临时副本的梯度最终归谁？ | HyperParallel 的 MoonEP 和 FSDP | [gradients](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L431) 分开本地与副本梯度，[fsdp_reduce_gradients](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/components/modules/moe/grouped_experts/ep/moonep_grouped_experts.py#L554) 交付原参数分片。 |

**最易混淆的是三种通信。** 权重从卡 2 到卡 6，token 可能从卡 1 到卡 6，结果再回卡 1。反向时，卡 6 对专家 5 算出的参数梯度还要归并到原参数。第一种和最后一种由 MoonEP 安排，token 往返由 MegaMoE 完成。把副本迁出 MegaMoE 后，外部通信仍占时间和带宽。

## 2. 拿一张具体的表走一遍

用从 0 开始的 EP 组内编号。16 个逻辑专家均分给 8 卡，每卡 2 个原专家（home），另留 2 个副本位置（guest）。一个物理 ID 就是 `目标卡 × 4 + 卡内位置`。卡内位置 0、1 放原专家，2、3 放临时副本。[创建引擎](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L233) 时传入 32 个物理位置，优化器仍只维护 16 个逻辑专家的参数。

只看专家 5。假设卡 0 有 100 个选择落在它上面，卡 1 有 92 个，其余来源为零。假设全局规划决定原卡做 128 行，卡 6 分担 64 行。下面是一个合法切分示例，实际选哪张卡还依赖其他专家的负载。

| 来源 | Router 选中专家 5 的行数 | 发给卡 2 的位置 1，物理 ID 9 | 发给卡 6 的位置 2，物理 ID 26 |
| --- | ---: | ---: | ---: |
| 卡 0 | 100 | 100 | 0 |
| 卡 1 | 92 | 28 | 64 |
| 合计 | 192 | 128 | 64 |

1. 输入 `counts_by_source` 为 `[8,16]`。第 5 列的前两项为 100、92。每行统计一个来源的全部 Top-K 选择，所以一枚 Top-6 token 算六行。
2. [规划结果](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/hot_replica/mx_fixed_route.py#L118) 包含 `copies_by_rank[6,0] = 5` 和 `dispatch_counts`。后者形状为 `[8,32]`，表中的 28 和 64 分别位于 `[1,9]` 和 `[1,26]`。副本表只记录 guest，配额表同时包含 home 和 guest。
3. [device_slots](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L316) 压紧有效副本，连同配额一起换序。[device_ids](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L351) 用原专家优先、再按目标卡排序的规则给选择编号。卡 1 的 92 次选择里，按原顺序前 28 次改成 9，余下 64 次改成 26。最后散回原来的 token 和 Top-K 位置，分数无需跟着重新排序。
4. 卡 6 的第一个副本位置要放专家 5 的权重。反向对同一份参数有两份贡献，EFS1 时应得到 `dW5 = dW9 + dW26`（省略训练框架的统一缩放）。**换了 ID 却没同步换权重，或者返回梯度时用错位置，形状都可能正确，训练却会算错。**

## 3. 从 YAML 跟到设备规划器

### 3.1 选择实际走的分支

| 配置 | 规划和权重路径 | 建议用来检查 |
| --- | --- | --- |
| [peer，EP8](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/training_config_moonep_8p_peer.yaml#L92) | `megamoe_managed + bounded + k64_peer`。独立设备规划，尝试直接读取前向权重。 | 本文主线。看设备 ID、延后发送的反向权重和微批清单。 |
| [k64](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/training_config_moonep_8p_k64.yaml#L95) | 同一个独立设备规划器。逐层取回控制表，HCCL 按清单发权重。 | 直读开关前后的主机等待与通信时机。 |
| [bounded](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/training_config_moonep_8p_bounded.yaml#L95) | 未指定设备规划器，走 [主机分配](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L61)。 | 区分有负载上限与在设备上做规划。 |
| [EP4 × EFS2](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/training_config_moonep_8p_ep4_efs2.yaml#L95) | EP 内选择副本，满足条件时借助另一个 EFS 分片的清单归并梯度。 | 不能从 EP8 × EFS1 的运行推断跨分片交换已生效。 |
| [NF 双缓存](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/training_config_moonep_8p_nf_dual.yaml#L97) | `collective_managed + balanced`，由 [collective 路径](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L706) 执行。 | 复用 MoonEP 的权重管理、预取、梯度交付等公共逻辑。NF 专家路径不导入 HyperMulticore 的规划器或引擎。 |

[首次配置核对](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L326) 检查各层、各卡的运行方式、参数和分组。仅 MegaMoE 路径加载适配器。设备分支为副本通信建组，核对 rank 顺序，收集拓扑，绑定一次规划器。**绑定时传 16 个逻辑专家，创建 MegaMoE 时传 32 个物理位置。** 这两处同名的 `num_experts` 不能互换。

### 3.2 每层输入来自当前微批

[_plan_k64](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L272) 发起 EP 计数 AllGather，在等待结果的同时对本地选择做稳定排序。排序只依赖本地 ID。各卡拿到同一份计数后，核对每个来源的实际行数。无效输入会被屏蔽并沿错误路径拒绝。提前量化本地权重并不依赖对下一批热点的预测。

沿着一次调用往下读就能看到 Python 与设备代码的边界。

1. [MoonEPDevicePlanner.bind_device](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/hot_replica/planner/moonep.py#L59) 接受 EP 大小、逻辑专家数、Top-K、每卡副本数、源 token 上界、接收倍率和节点标签。它与同文件上方要求 Top8 的 `MoonEPPlanner` 是两个入口。[HotReplicaPlanner.bind_device](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/hot_replica/planner/hot_replica.py#L79) 也能独立调用，当前 YAML 没选它。
2. [_packet](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/hot_replica/mx_fixed_route.py#L105) 检查设备、INT32 类型和计数形状，在每行前加三列 `[0, 本来源 token 数, 0]`，复用已有的输入格式。[Python 算子封装](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/torch/ops.py#L1190) 进入 [PyTorch 注册](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/torch/csrc/mega_moe_utilities.cpp#L827)，选择 [kExternalMoon](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/ops/common/mega_moe/replica_planning.h#L293)。这个入口只返回配额和副本表，没有在内核里发送权重或梯度。
3. [Build](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/ops/common/mega_moe/moon_device_plan.h#L250) 计算放置。[plan](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/hot_replica/mx_fixed_route.py#L147) 去掉输出前三列。HP 用本卡的配额生成 ID，其他卡按同一份规划决定各自权重。这里的 **K64 指专家行区间的内部切点按 64 行对齐**。最后一个区间可以有尾数。模型 Top-6 可以使用它。

### 3.3 为什么可能有卡没满，仍然给另一张卡放副本

- [Shed](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/ops/common/mega_moe/moon_device_plan.h#L143) 先找超过上限最多的卡，再找这张卡保留行数最多的专家。候选目的地要有空位、能放下对齐后的区间、允许这条边。优先一次消除超额，再比较新增副本后最忙节点的单方向跨机收发数、是否跨机、可搬行数和目的卡负载。因此不会硬性限定在机内。
- [Rebalance](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/ops/common/mega_moe/moon_device_plan.h#L55) 继续调整已有副本分到的行数。两张卡即便总行数一样，一张卡的工作若集中在一个大专家上，尾部仍可能更长。[Transfer](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/ops/common/mega_moe/moon_device_plan.h#L36) 用“总行数加最大专家行数”估算压力，找双方代价接近的位置再对齐。[RefineUnused](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/ops/common/mega_moe/moon_device_plan.h#L83) 还会尝试利用未参与的卡，限制跨机方向峰值。
- 若第一轮放不下，[Balance](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/ops/common/mega_moe/moon_device_plan.h#L209) 重新做供需匹配，按原专家优先重建区间，逐项检查可达性、槽数和行数。它允许曾经送出任务的卡也接收任务。两轮都失败就清空部分结果，在首个位置写 `-2`。普通空位是 `-1`。搜索失败只表示本算法没找到合格方案。
- HP 还可在 [ReplicaLinks.select](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/replica_links.py#L41) 比较少量安全的整列交换。它保护原有负载峰值和长尾估计，保留多副本等不适宜交换的计划。副本大小相同时，用最忙节点的单向副本数近似通信压力，再看跨机总量。**该指标没有测实时链路带宽，也没有证明全局最优。**


## 4. 1.3 同时影响规划和显存，为什么有两个数字

[配置](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/training_config_moonep_8p_peer.yaml#L99) 的 `device_route_receive_factor` 经过 [同一个适配器](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L222) 传给两个使用者。一个决定这次能接多少工作，另一个决定事先留多少空间。以每卡都达到 4096 个 token、Top-6 为例。

| 算什么 | 算法 | 结果 |
| --- | --- | ---: |
| 平均每卡选择行数 | 8 × 4096 × 6 ÷ 8 | 24576 |
| 此批规划可接收的最大行数 | 向上取整 24576 × 1.30 | 31949 |
| MegaMoE 初始接收预留 | 把上面的结果向上对齐到 128 行 | 32000 |

多出的 51 行是缓冲对齐空间。规划器仍要守住 31949 行。各卡输入长短不一时，规划依据是**本批所有来源的真实选择行数之和**，预留依据是配置的源端上界。[设备路由容量](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/spec.py#L177) 还按每个 token 在一张目的卡最多能命中多少个不同物理位置限制容量，并检查 INT32 偏移。[初始预留](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/spec.py#L211) 允许显式指定下限，[资源初始化](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/resources.py#L326) 使各卡的工作区约定保持一致。

用不同倍率复核，同一批输入下 1.20 对应上限 29492、对齐后 29568，1.50 对应 36864、对齐后仍为 36864。倍率按整数百分比编码，步长为 0.01。收紧倍率可能需要更多副本，也可能找不到符合槽位、对齐和可达性约束的方案。放宽倍率可能增大缓冲和最慢卡的工作量。该上限只管路由行数，权重双缓存、梯度、激活和其他工作区仍会占显存。

**何时读回失败状态？** [requires_status_check](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/hot_replica/mx_fixed_route.py#L138) 给出一个充分条件。所有规划边都允许、每卡副本位不少于原专家数，且 `本卡选择行数 × (百分数 − 100) ≥ 6300 × 每卡原专家数 × EP` 时，留出的空间足以覆盖对齐误差。6300 来自每段最多 63 行的误差乘 100。当前例子左右两边为 737280 和 100800。满足条件可跳过 [status.item()](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L382)。短序列、少槽或受限边可能需要读回；若状态失败，peer 路径在读取副本前报错。普通 `k64` 路径会校验回传表。没有自动提高倍率或丢弃 token 的逻辑。

独立规划的 [几何检查](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/hot_replica/mx_fixed_route.py#L77) 要求 EP 在 2 到 4095 之间，专家能均分，Top-K 不超过逻辑专家数，容量和偏移可表示。原生入口还会检查设备片上缓冲（UB）。这个范围只说明接口检查，可运行规模还受硬件、算子和 HP 分组条件约束。

## 5. 前向和反向怎样交接

### 5.1 能提前做哪一步

沿用第 2 节的例子，只画卡 1 分到卡 6 的那 64 行。箭头代表数据依赖，长度不代表实测耗时。

```mermaid
flowchart TD
    A["卡 2 量化并发布前向权重"] --> B["汇总本层计数并规划副本"]
    R["Router 选中逻辑专家 5"] --> B
    B --> C["卡 6 读专家 5 的权重"]
    B --> D["卡 1 生成物理 ID 26 并发送 token"]
    C --> E["卡 6 计算 64 行"]
    D --> E
    E --> F["结果回卡 1"]
    B --> G["各层副本表组成微批清单"]
    G --> H["卡 2 发反向权重布局"]
    H --> I["卡 6 计算反向"]
    F --> J["卡 1 发回输出梯度"]
    J --> I
    I --> K["参数梯度归并到专家 5"]
```

| 时机 | 已知信息与工作 | 必须等什么 |
| --- | --- | --- |
| FSDP 提交参数预取 | [notify_fsdp_prefetch](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L493) 获知参数将就绪，MoonEP 可在依赖满足后 [量化本卡原专家](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/expert_parameters.py#L380)，准备两个方向的布局。 | 参数可读。此时尚不知道本层热点。 |
| Router 给出 ID | [stage / publish](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/peer_weights.py#L201) 以交替缓冲发布本卡权重。[提交计数](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L125) 把发布事件放在正确的流顺序中。 | 发布和路由统计必须遵守相同组内顺序。 |
| 副本表出来 | [_bind_peer](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L568) 在通信流准备前向列布局，同时可在计算流生成物理 ID。反向行布局留在 `pending_rows`。 | 前向目标副本在本层规划后才确定，无法靠本轮统计提前知道。 |
| 专家算子开始读 | [acquire](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L390) 等到相应布局就绪，[MXFP8 前向](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/backends/mxfp8/autograd.py#L193) 借用权重并在 `finally` 中释放。 | 需要正确版本的权重和对应的物理 ID。 |
| FSDP 反向预取回调 | [反向预取分支](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L514) 在开关允许、命中栈顶层且清单已就绪时，可以先发第一层反向权重。 | 用事件查询判断是否就绪，清单尚未就绪时跳过，不在回调里等。 |
| 真正进入反向 | [begin_backward](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L424) 在取出保存张量之前调用 [admit_backward](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L294)，为当前层及反向顺序的下一层尝试 [_prefetch_row](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L670)。 | 已有实际计划，且当前调用仍在有效执行栈顶。没有待发送行布局时直接返回。 |

延后的是**反向计算要再次使用的权重**。它们沿原卡到副本卡的方向走。若预取回调已提交，本层再次检查时不会重复发送。参数梯度要等反向计算产出之后，才沿返回方向发送。把这两项都叫“反向通信”容易在 profiler 里认错。

### 5.2 直接读、混合和回退

[ep_topology](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/peer_weights.py#L20) 交换主机名和超节点 ID。HP 将节点标签传给规划器，当前 [绑定代码](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L222) 没有把不可直读的链路从规划候选中删除。跨服务器同超节点、Fabric 可用且映射成功时可以直读。缺失超节点 ID 不能据此授权跨机读取。通信方式由实际映射结果决定。

| 方式 | 权重怎么到位 | 控制信息在哪里等 |
| --- | --- | --- |
| 全部可直读 | [read](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/peer_weights.py#L286) 根据设备上的副本位置读取已经发布的权重。 | 常规配置跳过逐层 HCCL 权重分片表回读。发布事件与读取完成事件仍约束设备执行。 |
| 部分可读 | [read_mixed](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/peer_weights.py#L224) 只为缺失的边建立 HCCL 发送计划，按相同槽序组装。 | [HostControl](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L590) 取回本层副本位置，生成可变长收发清单。 |
| 无法建立映射 | [exchange_mxfp8_axis](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/expert_parameters.py#L501) 用 HCCL 交换需要的权重。 | 同样要拿到本层清单。该回退发生在通信方式选择阶段，运行中任意通信错误都不能当作可安全重试。 |
| 显式选择 `k64` | [current_k64](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L287) 一边生成物理 ID，一边把计数、副本和配额送到主机。 | `pending.wait()` 后检查计数守恒、容量和槽位，再按计划发权重。 |

peer 路径把各层副本表按层号堆起来，[_submit_manifest](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L623) 异步送往主机。需要 EFS2 直达梯度并且当前微批同步时，还要交换另一半清单。[_resolve_manifest](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L642) 第一次真正需要它时执行 `tolist()`，随后反向权重和梯度共用解析结果。这样能合并多层等待，仍有微批级主机同步。初始化的配置核对、拓扑收集、紧约束状态检查及混合路径的逐层等待另计。流上的 `wait_event` 只建立设备先后关系，直接把它算成 CPU 阻塞会高估等待。

### 5.3 为什么 MegaMoE 要增加 prepared 接口

下面是 [bind_physical_ids](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L279) 和 [run_forward](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L364) 的简化关系，省略了运行时保存和异常处理。

```python
prepared = PreparedExpertInvocation(physical_ids, None, None)
prepared.weight_binding = _ManagedWeights(runtime, key, home_count)
output = engine(hidden, prepared.virtual_ids, scores,
                expert_weights=owner_weights, prepared=prepared)
```

- `virtual_ids` 在这个接口里装的是已经映射好的物理 ID。第二个参数为 `None` 表示 bounded MXFP8 Push 直接在设备构建路由元数据。第三个参数稍后绑定，负责告诉引擎去哪拿权重、梯度交给谁。
- 另一种调用会传显式的物理计数。[prepare](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/invocation.py#L94) 支持 CPU 计数，或设备计数加每来源七项的主机摘要。[early_prepare](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L329) 可以在等待控制表时提前准备 Push 的工作缓冲。[消费时](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/invocation.py#L82) 核对工作区、流和大小，只用一次。不要把这条可选路径的收益计入上面的 `k64_peer`。
- [forward](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/module.py#L864) 限定外部调用的组合，避免外部已做放置时内部再规划一次。原始权重保留在自动求导图上，临时的物理权重表只在需要时借用。不同层、调用次序、版本通过 [执行键](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L184) 分开。检查点重算时沿用本次前向的计划和前向布局，[is_replaying 判断](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L390) 防止把重算当作真正的反向取错布局。
- [exact_physical](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/backends/mxfp8/execution.py#L717) 让符合条件的外管执行按本次元数据容量准备计划和事件计数，避免沿用曾经扩大的整个工作区。这里的容量仍可能是对齐后的上界，不能理解成恰好等于实际行数。

### 5.4 梯度为什么要先清零，又为什么有时不能清

如果卡 6 的第二个副本位上一步有任务、这一步为空，空组可能没有矩阵乘写入。读到旧梯度就会污染本步结果。[MXFP8 反向](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/backends/mxfp8/execution.py#L890) 只在外管物理执行、非直接写入、无共享权重、FP32 局部梯度且没有 wave 的组合下先清零 `dw1/dw2`。[描述符](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/tasks/gmm_mxfp8.py#L118) 告诉 [底层 GMM](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/ops/common/mega_moe/contracts/mx_gmm_descriptor.h#L82) 这些输出已经清零。直接累加已有梯度的缓冲绝不能无条件清零，否则会丢失前几个微批的贡献。

[自动求导](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/backends/mxfp8/autograd.py#L227) 取得输入梯度、分数梯度和两块权重梯度。[_ManagedWeights.gradients](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L431) 只处理权重部分，先截取活跃位置，再分开 home 和 guest。启用累加时把 home 加入已有缓冲，guest 交给 [publish_expert_gradients](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/components/modules/moe/grouped_experts/ep/moonep_grouped_experts.py#L372)。没有 FSDP 梯度接收者时，走独立的返回原卡路径。

- **EFS1** 下，副本贡献按原专家归并。**EFS2** 且布局、精度和同步条件满足时，[AllToAllExpertGradientExchange._run](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/gradient_exchange.py#L221) 把原专家和副本梯度按最终分片打包，每层在 EP × EFS 平面做一次可变长 AllToAll。接收方按专家位置做 FP32 累加。
- `no_sync` 微批先在 EP 内返回副本贡献。未满足直达条件时保留分步归并和按需 ReduceScatter。前向能直读权重并不代表反向能跨超节点直读梯度。分片、缩放和最终归约见 [梯度通信设计](moonep_gradient_exchange.md)。

## 6. 改代码或看 profiler 时，先核对这几件事

| 看见什么 | 先检查哪里 | 应当成立的条件 |
| --- | --- | --- |
| 某个专家的结果不一致 | [物理 ID](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L351)、[权重视图](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/expert_parameters.py#L476)、[梯度归并](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/components/modules/moe/grouped_experts/ep/moonep_grouped_experts.py#L415) | 每个来源的同一逻辑专家在所有物理位置上的配额和等于原计数。ID、权重和梯度使用同一位置顺序。 |
| 更小倍率报错 | [失败状态](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/hot_replica/mx_fixed_route.py#L138)、[第二轮分配](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/ops/common/mega_moe/moon_device_plan.h#L209) | 区分非法输入、容量不够、槽位不够与算法未找到方案。不要把失败标记当空位。 |
| MegaMoE 内部时间差不多 | [本层进入之前](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L568) 与 [权重就绪](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L390) | 同时比较各卡进入时间、最慢卡接收行数、最大专家行数及 token 通信。引擎内部仍有 dispatch、矩阵乘和 combine。 |
| 前向看起来更快，整步没有改善 | [清单等待](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L642)、[反向权重](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L670)、[梯度交付](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/components/modules/moe/grouped_experts/ep/moonep_grouped_experts.py#L554) | 对齐同一微批的时间线，看最慢卡末尾仍暴露多少等待。多个流上重叠的耗时不能直接相加。 |

这里描述的是代码能说明的依赖关系。判断是否快于 HotReplicate，还需固定模型、输入、绑核和拓扑，比较相同有效步的整步时间及跨卡时间线。

## 7. HyperMulticore 全部 31 个文件与 HyperParallel 的对应关系

按代码差异的路径顺序编号。左侧直接跳到 HyperMulticore 的相关实现，右侧跳到 HyperParallel 的使用位置。构建文件、说明和单测列的是它们服务的调用点。点击同名文件时可按表中的后端区分。


### 文档

| 序号 | HyperMulticore 文件 | 具体变化 | HyperParallel 对应关系 |
| --- | --- | --- | --- |
| 1 | [docs/design/mega_moe_design.md](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/docs/design/mega_moe_design.md#L342) | 说明外管 | [megamoe_execution.py L431](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L431) FP32 权重梯度的清零责任。 HP 接收分开的原专家和副本梯度，依赖空组不会带入旧值。 |
| 2 | [docs/hot_replica.md](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/docs/hot_replica.md#L110) | 补充独立 | [megamoe_execution.py L222](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L222) HotReplica K64 规划接口。 对照阅读。HP 这里导入的是 MoonEPDevicePlanner，两个接口不要混用。 |
| 3 | [docs/mega_moe.md](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/docs/mega_moe.md#L695) | 增加外部物理路由、参数归属和独立规划示例，另见 | [megamoe_execution.py L364](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L364) [外管调用说明](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/docs/mega_moe.md#L211)。 对应 engine 的 prepared 参数和原始权重。 |

### Python 接口和执行

| 序号 | HyperMulticore 文件 | 具体变化 | HyperParallel 对应关系 |
| --- | --- | --- | --- |
| 4 | [__init__.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/__init__.py#L43) | 在包顶层按需导出 | [megamoe_execution.py L279](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L279) PreparedExpertInvocation。 适配器用它把物理 ID 和稍后绑定的权重接口放到一起。 |
| 5 | [experimental/__init__.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/experimental/__init__.py#L25) | 在 | [megamoe_execution.py L222](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L222) experimental 导出 MoonEPDevicePlanner。 只在选择设备规划时导入。 |
| 6 | [experimental/_mega_moe.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/experimental/_mega_moe.py#L156) | 为调优选项补充源 | [megamoe_execution.py L239](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L239) token 和接收行两个初始容量字段，传入底层配置。 HP 据上界、Top-K 和倍率填初值，也支持显式预留。 |
| 7 | [backends/bf16/autograd.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/backends/bf16/autograd.py#L744) | BF16 | [megamoe_execution.py L390](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L390) 自动求导保留原参数的梯度边，反向借当前权重，转交梯度及结束或失败通知。 对应同一管理对象的 BF16 分支，主例的 MXFP8 不走此文件。 |
| 8 | [backends/bf16/execution.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/backends/bf16/execution.py#L47) | BF16 | [megamoe_execution.py L419](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L419) 执行区分外部权重与内建副本，通知前向完成。 无需反向时 HP 可释放本次执行，避免留下旧记录。 |
| 9 | [backends/mxfp8/autograd.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/backends/mxfp8/autograd.py#L193) | MXFP8 | [megamoe_execution.py L424](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L424) 自动求导在前反向借用物理权重，读保存张量前通知反向，交付梯度并释放。 触发 HP 的反向预取、重算判断和梯度接收。 |
| 10 | [backends/mxfp8/backend.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/backends/mxfp8/backend.py#L201) | MXFP8 | [megamoe_execution.py L329](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L329) 后端允许提前准备 indexed Push 缓冲与执行计划，还缓存已清零版本的描述符。 显式计数路径可提前准备，主例只使用适用的后端执行逻辑。 |
| 11 | [backends/mxfp8/execution.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/backends/mxfp8/execution.py#L717) | 按外管元数据容量安排前反向和事件计数，为特定 | [megamoe_execution.py L364](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L364) FP32 梯度选择预清零。 引擎内部执行，HP 无需自己维护事件计数和内核描述符。 |
| 12 | [hot_replica/mx_fixed_route.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/hot_replica/mx_fixed_route.py#L131) | 封装 | [bounded.py L272](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L272) K64 输入、设备调用、配额、负载和失败状态。 HP 提交各来源计数，取回配额和副本，按需检查状态。 |
| 13 | [hot_replica/planner/hot_replica.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/hot_replica/planner/hot_replica.py#L79) | 给 | [megamoe_execution.py L222](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L222) HotReplicaPlanner 增加独立 bind_device。 兼容入口。当前 HP 调用此处的 MoonEP 版本，没有直接调用这个类。 |
| 14 | [hot_replica/planner/moonep.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/hot_replica/planner/moonep.py#L59) | 新增独立 | [megamoe_execution.py L222](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L222) MoonEPDevicePlanner，复用几何检查并选择外部规划实现。 HP 在初始化时传入拓扑、逻辑专家数和预算。 |
| 15 | [invocation.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/invocation.py#L61) | 定义 | [megamoe_execution.py L279](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L279) PreparedExpertInvocation，保存 ID、可选计数、权重对象及可复用元数据。 bounded 传入空计数，显式计数路径另走 prepare。 |
| 16 | [module.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/module.py#L864) | 增加 | [megamoe_execution.py L364](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L364) prepared 入参、互斥检查、物理路由执行和可选的提前准备接口。 HP 把原参数和物理 ID 一起送进同一个引擎。 |
| 17 | [resources.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/resources.py#L326) | 将初始接收容量纳入资源约定。 | [megamoe_execution.py L239](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L239) HP 的同组 rank 需要使用一致的预留配置。 |
| 18 | [spec.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/spec.py#L211) | 将初始接收行下限纳入容量和堆布局计算。 | [megamoe_execution.py L245](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L245) HP 分开提供源 token 数和接收行数，便于控制首次扩容。 |

### 设备实现、描述符和构建

| 序号 | HyperMulticore 文件 | 具体变化 | HyperParallel 对应关系 |
| --- | --- | --- | --- |
| 19 | [contracts/mx_gmm_descriptor.h](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/ops/common/mega_moe/contracts/mx_gmm_descriptor.h#L87) | 底层允许动态分组、输出预清零的 | [megamoe_execution.py L263](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L263) FP32 TN 权重梯度描述符。 HP 请求 FP32 局部权重梯度，具体模式由后端选择。 |
| 20 | [moon_device_plan.h](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/ops/common/mega_moe/moon_device_plan.h#L250) | 新增设备规划主体，包含消峰、调整长尾、重建与失败标记。 | [bounded.py L279](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L279) HP 调 planner.plan 后使用结果，不在 Python 重写这套搜索。 |
| 21 | [replica_planning.h](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/ops/common/mega_moe/replica_planning.h#L293) | 在已有设备规划分派中加入 | [bounded.py L279](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L279) kExternalMoon，复用区间写出。 由独立设备接口间接到达，原内置策略仍保留。 |
| 22 | [tasks/gmm_mxfp8.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/tasks/gmm_mxfp8.py#L118) | 复制并修改 | [megamoe_execution.py L431](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L431) dW 描述符的预清零标志，保留原描述符给其他模式。 HP 收到的是后端算出的梯度，调用者不用改描述符。 |
| 23 | [torch/CMakeLists.txt](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/torch/CMakeLists.txt#L103) | 补齐三个规划头文件的构建依赖，改头文件后可触发重编。 | [megamoe_execution.py L222](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L222) 构建期依赖。只更新 Python 包源码可能仍加载旧的原生实现。 |
| 24 | [torch/csrc/mega_moe_utilities.cpp](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/torch/csrc/mega_moe_utilities.cpp#L815) | 注册 | [bounded.py L279](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L279) moonep_device_plan，检查形状和片上空间，外部模式只生成配额和副本。 HP 随后自己生成物理 ID，无需这一步额外创建完整 token 元数据。 |
| 25 | [torch/ops.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/torch/ops.py#L1190) | 提供 | [bounded.py L279](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L279) torch.ops 的 Python 封装。 由 ExternalMoonPlanner.plan 间接使用，HP 无需手工组装原生参数。 |

### 回归测试

| 序号 | HyperMulticore 文件 | 具体变化 | HyperParallel 对应关系 |
| --- | --- | --- | --- |
| 26 | [hot_replica/moon_plan_test.cpp](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/tests/ut/hot_replica/moon_plan_test.cpp#L98) | C++ | [bounded.py L377](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py#L377) 测试覆盖多种 EP、热点、对齐、受限链路和失败情形。 保护 HP 所依赖的行数守恒、容量和失败语义。 |
| 27 | [hot_replica/test_moonep.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/tests/ut/hot_replica/test_moonep.py#L137) | 覆盖独立 | [megamoe_execution.py L222](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L222) K64 与外部 MoonEP 的多种 Top-K、输入和状态检查。 对应绑定参数及是否需要读取失败状态。 |
| 28 | [test_autograd.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/tests/ut/modules/mega_moe/test_autograd.py#L242) | BF16 | [megamoe_execution.py L390](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L390) 测试检查借用当前权重和物理梯度交付。 对应 acquire、release 和 gradients 回调次序。 |
| 29 | [test_module.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/tests/ut/modules/mega_moe/test_module.py#L85) | 模块测试覆盖外部绑定、拒绝冲突配置及容量约定。 | [megamoe_execution.py L364](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L364) 对应 HP 的 prepared 调用和引擎初始化。 |
| 30 | [test_mxfp8_root_lifecycle.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/tests/ut/modules/mega_moe/test_mxfp8_root_lifecycle.py#L112) | 覆盖显式计数、容量越界、外管 | [megamoe_execution.py L390](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L390) MXFP8 权重与梯度、过期缓冲失效。 对应权重生命周期和提前准备的单次消费。 |
| 31 | [test_mxfp8_selective.py](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/tests/ut/modules/mega_moe/test_mxfp8_selective.py#L588) | 检查只有符合条件的外管 | [megamoe_execution.py L431](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L431) FP32 局部梯度会预清零，排除直接写入。 保护 HP 已累加的梯度不被错误覆盖。 |

## 8. 怎样验证自己的理解

按依赖顺序看四次提交，分别是 [cb51778 外部接管专家执行](https://github.com/yaoyifanx/hyper-multicore/commit/cb51778ba7d46d523a3883d6c3797ec09b521666)、[b423364 A5 适配](https://github.com/yaoyifanx/hyper-multicore/commit/b42336409452196bcb0b164d39dca34d23e1dbf3)、[b6d6810 独立 K64 接口](https://github.com/yaoyifanx/hyper-multicore/commit/b6d68104b1fe43c87bcc2089f84852df3d739ed9)、[e15aa3d 拓扑感知的 MoonEP 规划](https://github.com/yaoyifanx/hyper-multicore/commit/e15aa3ddac1662839c2079ab68840bc3a68f7ca9)。想在编辑器中单步阅读，可在 HyperMulticore 仓库用 CodeTour 打开 [12 步源码导航](https://github.com/yaoyifanx/hyper-multicore/blob/moonep-hp-plan/.tours/moonep.tour)。若只想先看懂主链，依次打开 [绑定](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L222)、[规划](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/ops/common/mega_moe/moon_device_plan.h#L250)、[权重与 ID](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/runtime.py#L568)、[执行](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py#L364)、[反向](https://github.com/yaoyifanx/hyper-multicore/blob/e15aa3ddac1662839c2079ab68840bc3a68f7ca9/hyper_multicore/modules/mega_moe/backends/mxfp8/autograd.py#L227) 和 [梯度归并](https://github.com/yaoyifanx/hyper-parallel/blob/6407b92ca345a6033dc96aef0bf2185be81468a7/hyper_parallel/components/modules/moe/grouped_experts/ep/moonep_grouped_experts.py#L554) 即可。

以下命令在已安装工程测试依赖的 Bash 环境运行，两个仓库位于同一父目录。C++ 测试用主机模拟张量校验规划规则。它能检查分配结果，不能替代 A5 上的核函数、跨卡传输或整网精度测试。

```bash
cd hyper-multicore
python -m pytest -q tests/ut/hot_replica/test_moonep.py \
  tests/ut/modules/mega_moe/{test_autograd,test_module,test_mxfp8_root_lifecycle,test_mxfp8_selective}.py
build_dir=$(mktemp -d)
g++ -std=c++17 -O2 -Ihyper_multicore/ops/common \
  tests/ut/hot_replica/moon_plan_test.cpp -o "$build_dir/moon-plan"
"$build_dir/moon-plan"
cd ../hyper-parallel
python -m pytest -q tests/ut/distributed/expert_parallel
```

整网核对时，可固定 Router 的 ID 与分数，先把物理 ID 映回逻辑专家，逐来源检查计数，再核对前向输出、输入梯度、分数梯度和归并后的两块参数梯度。把“上一批热点变成下一批空位”和“开启检查点重算”列为单独用例，前者容易暴露残留梯度，后者容易暴露权重版本或布局错误。
