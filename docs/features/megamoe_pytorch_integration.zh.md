# MegaMoE 融合专家层的 PyTorch 接入

| 项目 | 说明 |
| --- | --- |
| 设计对象 | PyTorch 专家模块族如何把 token、路由和权重交给 HyperMulticore MegaMoE，并保留模型数值、分片与检查点语义 |
| 核对基线 | `master@9c601cfe1a9c`。通用 `EPMegaGroupedExperts` 与早期 DeepSeek-V4.1 模型适配的证据分别标明 |
| 代码维护范围 | `components/modules`（`@yaoyifanx`、`@zhouyaqiang37`）。内核与早期模型适配的贡献者见第 3 节 |
| 状态 | 已合入能力的设计回溯，供评审。芯片调度依据 [MoE 技术报告 §4](https://arxiv.org/html/2605.23764v2#S4) |

## 1. 目标与外部接口

一次专家并行（EP）前向需要把 token 分发到专家所在 rank，做两次投影和一次激活，再把各专家贡献送回来源 token。分开执行时，专家可能等整批分发完成，通信也可能等整批专家计算结束。MegaMoE 把这段计算与通信交给融合后端，使已就绪的数据块可以先算。适配层负责防止重复路由或加权，每次前向读取本次恢复的权重，并确保反向完成后才复用工作区。

公共入口 `GroupedExperts(config=... 或 module=..., mesh=..., megakernel=True)` 接受显式配置或来源专家模块。来源模块保留两个 packed 参数，调用方照常传入模型 router 生成的最终路由。`megakernel` 默认关闭。与 `moonep=True` 互斥。选择 Mega 且 EP>1 时构建 `EPMegaGroupedExperts`。EP=1 时工厂告警并回退到本地 grouped GEMM。接口与协议见[模块族说明](../../hyper_parallel/components/modules/moe/grouped_experts/README.md)。

| 输入/输出 | 形状与含义 | 谁负责 |
| --- | --- | --- |
| `hidden_states` | `[...,H]`，前导维展开后共有 T 个本地 token | 模型提供。输出恢复相同前导维与 H |
| `topk_ids`、`topk_weights` | 各为 `[T,K]`。每个位置对应全局专家 ID 及其最终路由权重。K 与构建配置一致 | router 负责 top-k、归一化或模型特有缩放。ID 不可微，权重可微 |
| `gate_up_proj`、`down_proj` | 全局 `[E,2I,H]`、`[E,H,I]`。前者第二维前半为 gate、后半为 up。EP 按连续专家 `Shard(0)` | 专家模块注册为参数，FSDP 按需恢复。融合后端每次调用借用当前本地张量 |
| 返回值 | 所有 K 个路由贡献按来源 token 合回 `[...,H]` | 内核负责 routed experts。共享专家、残差及 router 辅助损失继续由外层处理 |

下面沿用作业已建立的 `mesh`。示例假设模型外层按第 2.4 节完成 EP 绑定、真实参数加载以及设备与 dtype 转换。全程沿用模型提供的三个输入，权重由专家模块持有。

```python
from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.components.modules.megakernel_utils import close_module_runtimes, prepare_module_runtimes
from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig

config = GroupedExpertsConfig(num_experts=8, hidden_size=1024, intermediate_size=2048, num_layers=24, top_k=2)
experts = GroupedExperts(config=config, mesh=mesh, megakernel=True)
# 由模型构建器在包装并加载真实权重后执行以下步骤
prepare_module_runtimes(experts)
output = experts(hidden_states, topk_ids, topk_weights)
loss_for(output).backward()
close_module_runtimes(experts)  # 最后一次反向结束后
```

## 2. 路由、芯片执行与资源生命周期

### 2.1 单个 slot 的前向和反向

令 t 为来源 token，j 为 top-k 槽位，e 为该槽的全局专家，p 为路由权重。先做 `(g,u) = split(x[t] @ W_gate_up[e].T)`，再算 `h = SiLU(g) * u`。当 `swiglu_limit=L>0` 时，gate 在 SiLU 前做上限截断，up 在乘法前做 `[-L,L]` 的对称截断。该限幅按 FP32 语义处理。有限的非正 L 会告警并关闭限幅。Mega 接口仅接受支持的 SwiGLU 配置。

| 路由权重模式 | 单槽贡献 | 集成时需要保留的语义 |
| --- | --- | --- |
| `before_fc2`（配置默认） | `(p * h) @ W_down[e].T` | 后端接收概率并在第二次投影前使用。返回来源时只对 K 槽求和 |
| `output`（HF packed 来源） | `p * (h @ W_down[e].T)` | 保留来源模型在专家输出处加权的顺序。全程每槽只乘一次 p |

无偏置、实数运算下两个表达式相等，BF16 舍入位置不同。验收应按模型原模式构造逐专家参考。对 `output` 模式，若上游梯度为 dY，则单槽对 p 的梯度是专家输出与 dY 的内积，对专家输出的梯度是 `p × dY`。同一 token 来自不同专家的输入梯度要加回原 token。对 `before_fc2` 应按它自己的乘法位置反传。只比较最终输出会漏掉路由权重断梯度、专家梯度记到错误 owner 等问题。

### 2.2 两个 EP rank 的不均衡路由算例

E=4、K=2。rank 0 持有专家 0、1，rank 1 持有专家 2、3。rank 0 上两个 token 的 ID 分别为 `(0,2)`、`(3,2)`，rank 1 上一个 token 的 ID 为 `(1,2)`。总共三个来源 token、六个 slot。按专家的接收量为 `[1,1,3,1]`，按目的 rank 为 `[2,4]`。rank 1 只有一个来源 token，却要处理四项专家工作，接收容量不能只按本地 T 估算。

让专家 e 输出标量 `e+1`，用二进制可精确表示的权重演示 combine。结果依照来源 token 的原顺序返回。把接收队列中相邻的两个结果直接相加，或外层再乘一次权重，都得不到下面的答案。

```pycon
>>> routes = [(0, 2), (3, 2), (1, 2)]
>>> weights = [(0.25, 0.75), (0.5, 0.5), (0.75, 0.25)]
>>> [sum(row.count(e) for row in routes) for e in range(4)]
[1, 1, 3, 1]
>>> [sum(p*(e+1) for e, p in zip(ids, probs)) for ids, probs in zip(routes, weights)]
[2.5, 3.5, 2.25]

```

### 2.3 从芯片设计到 Python 调用边界

报告按 tile 建立数据依赖。Vector 核（AIV）推进细粒度传输及向量工作，Cube 核（AIC）执行矩阵乘。当一组 token 的输入已就绪时即可启动相应的 FC1。激活结果就绪后，FC2 才能消费。结果返回必须等待对应输出分块完成。其他 token 的通信与这些计算可以并行。反向同样需要调度通信、输入梯度和权重梯度。模型适配层通过单次融合调用传入完整语义，由后端维护芯片上的依赖和同步。[技术报告 §4.1–4.4](https://arxiv.org/html/2605.23764v2#S4.SS4)

| 传输选择 | 设计取舍 | 验收重点 |
| --- | --- | --- |
| `push`（默认） | 来源把路由数据写入目的 rank 接收区。热点可能超过初始容量，早期设计在同一 EP root 协调扩容后继续该步 | 保留全部 slot。分别记录首次扩容的延迟与稳态耗时、每 rank 接收高水位 |
| `pull` | 来源保存要发送的数据，由目的 rank 按路由读取，可按实际接收量安排空间 | 对相同 IDs、权重和输入，结果及梯度应与 push 一致。按后端约束使用容量参数 |

PR #940 的架构图给出了多源通信争用的情形。不同来源若同时向一个目的 rank 发送，会争用同一链路。按目的 rank 重排就绪的通信 tile 可以错开流量，保持同一 slot 的专家归属和求和位置。扩容属于整个 EP root 的资源动作，释放旧对称区前须确认所有在途使用者。发现未登记的分配时应先拒绝重建。主仓适配层借用相同 EP 组，由后端执行这两项操作。[合入时的架构设计](https://github.com/zhangfeiran/hyper-parallel/blob/d192ff09729329e27870708ae8af6820054fb36a/hyper_parallel/core/multicore/docs/architecture.md) · [SHMEM 生命周期设计](https://github.com/zhangfeiran/hyper-parallel/blob/d192ff09729329e27870708ae8af6820054fb36a/hyper_parallel/core/multicore/docs/shmem.md)

通用接口把 `dispatch_mode`、`initial_capacity_factor`、`capacity_growth_factor` 传给后端 tuning 配置。历史动态 token 设计还提供有上限的模型适配路径，要求不同 rank 可不等长、空来源也参与组内通信。每次调用的计划需保留到其反向结束。模型适配的 `max_local_num_tokens` 与通用模块族公开参数应分别核对。[容量设计 #1147](../../../../issues/1147) · [动态 token 设计 #1209](../../../../issues/1209)

### 2.4 并行绑定、FSDP 与工作区

```mermaid
sequenceDiagram
    participant M as 模型构建与运行
    participant E as 专家模块
    participant F as FSDP
    participant K as 融合执行器
    M->>E: 选择后端、采用已有参数、绑定作业 EP 组
    M->>F: 包装、加载真实权重并完成 dtype 转换
    M->>E: prepare_module_runtimes
    E->>K: 创建无参数执行器，兼容顺序层共享工作区
    F-->>E: 本次前向的专家权重已恢复
    E->>K: 原始 token、路由、当前 gate_up 和 down
    K-->>M: 返回来源顺序的 routed 输出
    M->>K: 完成最后一次反向后释放执行资源
```

1. **绑定。** `bind_parallel` 从实际 mesh 的 EP 轴获取现有进程组。权重仅沿专家维分布。该成员使用融合的 token 级协议，外层不再插入普通 EP 的 permute/dispatch/combine。重复绑定其他进程组会报错。
2. **准备。** 在 FSDP 包装、权重 materialize/load 和最终 dtype 转换完成后、首次前向前调用 `prepare_module_runtimes(model)`。分组键含成员类型、EP 组、完整专家配置、设备、dtype 和 tuning。透明 wrapper 按方法实际所属对象去重，避免同一资源准备两次。
3. **运行。** 执行器须没有已注册模型参数。如后端返回带参数的执行器，适配器关闭它并报错。每次前向重新取得模块当前的 `gate_up_proj`、`down_proj`，DTensor 取有效本地张量传给内核。这使 FSDP 本次恢复的视图、参数名和优化器引用保持一致。
4. **释放或回滚。** 兼容的顺序层可共享临时工作区。组内配置或共享失败时，关闭本次新创建的执行器。最后一轮前向和反向均结束后调用 `close_module_runtimes(model)`。尚在途的反向、并发模型调用不能同时复用同一片可写工作区。

## 3. 实现位置与合入依据

| 层次 | 文件与关键入口 |
| --- | --- |
| 模块族构造与布局 | [grouped_experts_family.py](../../hyper_parallel/components/modules/moe/grouped_experts/grouped_experts_family.py) 与[模块族协议](../../hyper_parallel/components/modules/moe/grouped_experts/README.md)，定义 local/EP/Mega 选择和权重约定 |
| 通用 Mega 成员 | [ep_mega_grouped_experts.py](../../hyper_parallel/components/modules/moe/grouped_experts/ep/ep_mega_grouped_experts.py) 中的 `bind_parallel`、`prepare_runtime_group`、`forward` 和 `_MegaExpertsRuntime.configure` |
| 资源编排与模型适配 | [megakernel_utils.py](../../hyper_parallel/components/modules/megakernel_utils.py) 的 `prepare_module_runtimes`、`close_module_runtimes`。[DeepSeek-V4.1 适配](../../hyper_parallel/models/deepseek_v41/adapter/distributed/megamoe.py) |

| 合入日期 | 提交人 | 已合入的设计决策及来源 |
| --- | --- | --- |
| 2026-10-15、10-19 | `zhangfeiran` | 早期内核和模型适配引入 push/pull、按需扩容与有上限的动态 token。两个 issue 分别给出热点路由、不同 rank 输入长度的验收场景。[PR #940](../../../../pull/940) · [Issue #1147](../../../../issues/1147) · [PR #985](../../../../pull/985) · [Issue #1209](../../../../issues/1209) |
| 2026-11-17、11-23 | `forever-moe` | 主仓切换为独立安装的 HyperMulticore。模型适配随后切换到显式激活配置，保留原有 SwiGLU 限幅语义。[PR #1535](../../../../pull/1535) · [PR #1656](../../../../pull/1656) |
| 2026-11-21、11-24 | `Er1ckPang` | RFC 定义了三张输入张量以及模型、专家、通信和 FSDP 的所有权。#1594 建立模块族边界，#1644 将 MegaKernel 接入该边界，并约定准备时机和工作区共享条件。[RFC #1593](../../../../issues/1593) · [PR #1594](../../../../pull/1594) · [PR #1644](../../../../pull/1644) |

## 4. 使用边界与故障定位

当前通用融合路径面向 Ascend NPU、BF16、eager 执行。要求 PP=1、专家内部 TP=1。dense TP>1 时要求 EP>1 且开启 sequence parallel。K 在构建时确定并与每次调用宽度匹配。当前成员不提供共享专家重叠，图捕获也不在已验证范围。若重复 prepare、EP 组变化、激活不受支持或布局不符合期望，应在构造、绑定或前向入口定位，不要在进入内核后根据数值猜测原因。

排查数值偏差可在同一组权重上固定 ids，依次核对每个专家 token 数、slot 到源 token 的映射、限幅位置、概率在哪一步相乘，以及两组权重的本地专家区间。只在第二个微批失败时，应检查 FSDP 是否换了权重视图、两个在途调用是否错误共享资源。

## 5. 验证报告

### 5.1 功能

运行 `pytest -q tests/ut/components/modules/test_ep_mega_grouped_experts.py` 检查协议。该组使用替身执行器，可检验工厂选择、参数身份、转发当前权重、共享失败回滚以及未 prepare 的报错。真实设备用例 `pytest -q tests/torch/multicore/test_deepseek_v41_megamoe.py::test_deepseek_v41_megamoe` 覆盖 DeepSeek-V4.1 模型适配 EP8/E48 的 push、pull 与动态 token。二者验证的层次不同。路由算例可用 `python3 -m doctest docs/features/megamoe_pytorch_integration.zh.md` 重放。[通用接口 UT](../../tests/ut/components/modules/test_ep_mega_grouped_experts.py) · [设备入口](../../tests/torch/multicore/test_deepseek_v41_megamoe.py)

### 5.2 精度

[PR #1656](../../../../pull/1656) 记录在 910B3 单卡对 17 和 129 个 token 完成输出及梯度对照，专项套件 39 个测试、178 个子测试通过。该结果属于模型适配及其激活配置迁移。通用成员的设备验收应固定输入、路由和参数，用逐专家 BF16/FP32 参考分别比对输出、输入梯度、gate/up 权重梯度、down 权重梯度及 top-k 权重梯度。覆盖均衡、单专家热点、空来源与两个权重模式。模型训练另按相同数据、种子及优化器默认比较 1000 步 loss MAE ≤ 0.02 或 MRE ≤ 2%，同时核对 grad norm。激活配置修复的主干合入点为 `cfb208dc2`。本次在 macOS arm64、Python 3.9.6 复核了 4 条路由算例语句，尚无本次修订对应的通用成员多卡实测或模型长训结果。[精度验收规则](../../.agent/rules/precision-acceptance.md)

### 5.3 性能

基线采用普通 EP grouped experts，候选为 Mega push/pull。固定 E、K、EP、H、I、dtype 和同一批实际路由，分别在均衡和热点输入上比较。预热与首次扩容分开记录，统计各 rank 接收量、最慢 rank 从 dispatch 到 combine 的前/反向耗时、完整训练步耗时和每卡峰值显存。报告 §5 的均衡通信实验与自然路由的端到端实验有不同分母。两者都不能直接代表当前 Python 通用成员的性能。早期集成 PR 另载一次专家层前向加反向的 A/B，3 步预热、5 步测量，普通实现 61.644 ms、MegaMoE 58.908 ms。该结果仅反映当时的一轮层级对照。本次未取得在当前通用成员上的成对测量值。[早期设备实测](../../../../pull/940) · [报告评测方法](https://arxiv.org/html/2605.23764v2#S5)

## 6. 依赖与兼容性

融合执行依赖独立安装的 HyperMulticore，其 `MegaMoeExperts` 需支持外传 `expert_weights`、无参数执行器、`SwiGLUParameters` 及共享/释放执行资源的接口。只有选中 Mega 成员才延迟导入该依赖。依赖升级后应核对限幅及概率位置、checkpoint 中的两个 packed 参数名、FSDP 包装后的权重身份，再运行设备对照。[依赖拆分 PR #1535](../../../../pull/1535) · [激活 API 迁移 PR #1656](../../../../pull/1656)

## 7. 变更记录

| 日期 | 设计修订 |
| --- | --- |
| 2026-12-04 | 补充 token/slot 接口、可微权重语义、不均衡路由算例、芯片与模块边界、资源回滚、历史设备结果及当前验收缺口。 |
