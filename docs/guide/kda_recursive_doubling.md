# KDA 递归倍增与 Ulysses 混合上下文并行

Kimi Delta Attention（KDA）可以将各序列片段的状态写成仿射摘要 `S + M @ h`。
递归倍增（Recursive Doubling，RD）按距离1、2、4等合成相邻区间，
用对数级通信阶段代替 P2P 的逐片段传递。区间必须保持原有 token 顺序。

本功能建立在 [KDA 混合上下文并行](kda_context_parallel.md) 的完整模块族入口上。
可以单独使用 RD，也可以先通过 Ulysses 交换 token/head，再对每个 head 分片执行 RD。
本地 prepare、S/M/G、FLA h/dhu 及投影/卷积沿用公共实现，改变的是状态交换与调用缓存。
默认 state_cp_method 仍为 p2p；RD 需要显式选择。

## 配置

```yaml
ops:
  kda: triton_ascend
  causal_conv1d: native
plan_overrides:
  - match: "*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.KimiDeltaAttention
        state_backend: triton
        state_cp_method: recursive_doubling
        ulysses_degree: 2
```

match 是实际 KDA 模块完整路径，不加 `.forward`；混合其他注意力类型时需要收窄范围。
配置迁移和参数所有权见 [模块族说明](linear_attention_module_families.md)。
ulysses_degree=1 表示纯 RD，大于1表示 Ulysses×RD；它必须整除总 CP 大小以及 query/value head 数。
RD 不使用 allgather_group_size，该参数保持默认1。局部融合计算固定64-token chunk。

例如总 CP=8、Ulysses=2，自然 rank 顺序下 U 组为 [0,1]、[2,3]、[4,5]、[6,7]，
两个 RD 组分别为 [0,2,4,6] 和 [1,3,5,7]。本地 core 处理两倍 token 和半数 head，
输出再通过 Ulysses 恢复原始 token 分片。ShortConv halo 仍沿原始序列邻居交换；
A_log/dt_bias 按 U 的 head 分片使用。输入切分和模型参数梯度归约由训练框架负责。

## 组内分发与组间扫描

在上例模块参数中设置下列选项，可让同组 rank 分担不同 head 的状态递推。它们只交换摘要和入口状态。
Ulysses 的 token 交换仍在前面单独执行。

```yaml
ulysses_degree: 1
state_cp_method: recursive_doubling
summary_group_size: 8
summary_exchange: alltoall
```

设 Ulysses 后状态域大小为 R，组宽为 g。g 默认 1，沿用平坦协议。g 大于 1 时必须整除 R。
KDA 的 Triton 与 Ascend C、GDN 的 Triton 均可选择组间 RD 或 AllGather。GDN Ascend C 支持组间 AllGather。
`allgather_group_size` 只用于组内收集、组间由单个成员传递状态的 `grouped_allgather_p2p`，这里保持默认 1。

以 CP16、Ulysses 1、g=8、本地 96 个 value head 为例，假设同机 rank 连续排列，每机 8 卡。
框架按状态域中的顺序切组，实际机内外位置取决于设备映射。

1. 每个 rank 计算本地摘要。默认组内 AllToAll 使每个成员拿到来自 8 个片段的同一组 12 个 head。
   选择 `summary_exchange: allgather` 会先在每个成员上收集完整的 8 份摘要，再取自己负责的 head。
   本地 head 数不整除 g 时按连续区间分配，空分片成员仍参与组内交换。
2. 同一 head 分片在组间按时间顺序扫描，例如 rank 0 与 8、1 与 9。
   RD 按组距 1、2、4 等直接构造排他前缀，覆盖到文档起点的消息只发常数项，无需相邻交接。
   选择 `state_cp_method: allgather` 会收集同一 head 分片的各组出口，再扫描与本组入口同文档的前驱。
   g=R 时没有组间通信，Triton 从零入口一次递推出所有组员的入口。
3. 组间通信提交后可构造组内前 g−1 个前缀映射，再代入组入口。g=2 时没有独立的前缀矩阵乘法。
   最后由组内 AllToAll 送回每个 rank 所有 head 的入口状态。能否与通信重叠取决于实际调度。
4. 反向保持 head 归属，按相反的序列方向传播状态梯度。分层 Triton 只在入口能影响出口且有消费者时
   保存一份本地 M，反向使用 G 和 M 的转置。Ascend C 使用原生 G/N。

TND 组间发送看尾文档，接收看首文档，组内 reset 保留新文档的常数项并切断跨文档转移。
整组都没有状态依赖时可省略组内两次交换。组间 AllGather 仍须由同一非空 head 分片上的所有组参与。

对于均分 head 的单长文档，一份完整状态为 W 时，RD 每方向最多 `ceil(log2(R/g))` 轮，
每条消息为 W/g 或 2W/g。默认两次组内 AllToAll 每卡合计接收其他成员的 `3W × (g−1)/g` 数据。
组内 AllGather 仅收集摘要就需要 `2W × g` 的接收缓冲区。多个分片可能共享链路，应用时还需计入
组内合成、打包和恢复布局的开销。

## 平坦 Triton RD 的前反向与缓存

前向各 rank 生成 S/M，按距离递增合成有序区间，最后通过相邻交接得到 exclusive 输入状态。
反向使用本地 G，并逆序执行前向扫描的伴随操作，应用各阶段保存的 M 转置。
前向非末轮消息包含 S/M，末轮、相邻交接和反向消息只包含一份状态。

TND 输入按照 [packed 序列契约](linear_attention_tnd_cp.md) 提供全局文档边界。
每次调用根据 Ulysses 后的序列区间生成不可变 reset 计划：只保留真实文档依赖所需的
通信和合成，跳过空轮、无消费者的 S/M 生产及无用的 M 副本。反向沿被保留的前向图执行伴随。
有效轮次、收发对象和下一份 M 的消费者在计划创建时确定，前后向读取同一份不可变调度；
相同文档布局可复用有容量上限的 CPU 计划缓存，不共享设备张量或在途调用状态。
计划复用既有通信组，不按 batch 动态建组，也不按数值大小近似截断依赖。
没有出口消费者的 rank 仍可能接收入状态并发送入口状态梯度，不能退出整个通信协议。

协议对象只保存通信元数据。每次 forward 返回独立的转移矩阵缓存，
由该调用的 autograd 上下文保存，支持多次 forward 在途、倒序 backward 和非重入 checkpoint。
AG/分组协议使用同一个缓存接口，但只保留本地 M；RD 保留所需的各轮 M。
缓存保持紧凑存储，不因一个连续视图而保留整块生产者工作区。
所有 rank 仍须以一致顺序执行通信；独立缓存不意味着可以任意重排调用顺序。

矩阵乘法及合成顺序沿用缓存 RD，打包、加法和紧凑矩阵写出使用点式融合 kernel。
S 和 M 均为128列，沿末维拼接后的256列是内部消息布局，不是额外的256维 head 限制。
点式 kernel 的行分块大小与 token chunk 大小是两个独立参数。
不使用低精度通信、低秩近似或历史截断。

## 支持范围

- Ascend NPU/HCCL、BF16、K=V128、lower-bounded gate、各 rank 等长连续非空序列。
  K/V 维度约束来自当前公共融合 KDA 的 S/M/G 与 h/dhu 接口；RD 扫描算法本身不要求128维。
  融合计算使用64-token chunk；dense 序列和 TND 文档片段的尾块均可不足64个 token。
- 有序的一维状态 CP mesh，支持保留 WORLD root 的 DP×CP 子mesh；全局 rank 可以不连续。
  mesh 逻辑顺序必须与通信组的 slot 顺序和 token 顺序一致。
- 当前为 eager 通信执行；支持上述 TND 契约，不包含图捕获、NCCL、推理缓存或 TP×CP。
- 平坦 RD 使用 `torch.distributed.batch_isend_irecv`。分层 RD 组间使用独立的 `irecv` 与 `isend`，允许无边的组跳过通信。
  框架不按精确版本或设备型号选择私有通信 API。异步操作全部等待完成后才消费或释放缓冲区。

## 平坦 Triton RD 的时间与显存取舍

设总 CP 为 P、Ulysses 为 U、状态 CP 为 R=P/U，
单份 FP32 状态大小 `W_U = B × (H/U) × 128 × 128 × 4` 字节。
R>1时每方向有 ceil(log2 R) 个倍增阶段和一次 exclusive 交接；R=1走本地 KDA。
这是单长文档的上界；TND reset 计划会删除没有消费者的阶段和消息。

| 项目 | P2P | 缓存 RD |
|------|-----|---------|
| 状态依赖深度 | O(R) | O(log R) |
| 状态组全部通信/合成工作 | O(R) | O(R log R) |
| 最坏 rank 每调用转移缓存 | O(W_U) | O(W_U log R) |

B1/H96/K=V128、无 U 时，一份状态6MiB，CP8最坏 rank 转移缓存18MiB，CP256为48MiB。
CP256/U2时状态组128、每份状态3MiB、最大缓存21MiB；U4时分别为64、1.5MiB、9MiB。
这些数值不含通信工作区、模型激活、编译器workspace及多层在途调用。

RD 阶段少不保证整层更快：前向消息更大，M 合成增加计算；并发通信、摘要就绪时间和轮间交接也影响尾部。
U 增大会减少状态字节及RD轮数，但增加本地递推长度、降低head并行度并引入token级AllToAll。
选型应比较同数值配置下最慢 rank 的整层时间及实际峰值显存，不能只比较log R和R。

## 数值语义

S 与固定 FLA Ascend h 的零入口结果配对，G 与 dhu 的零末端梯度结果配对；
M 显式形成每个 chunk 的转移并以 FP32 合成。RD 与其他方式共用这些本地算子。
浮点结合顺序不同仍可能产生差异；原生非零状态 dhu 的低精度反馈也并非严格仿射。
因此固定摘要的独立 FP64 检查、整层同输入比较和缓存生命周期检查分别验证不同的性质，不能相互替代。
