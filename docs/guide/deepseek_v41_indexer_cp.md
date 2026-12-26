# DeepSeek V4.1 Indexer 负载均衡与 CP 通信

## 适用范围

本功能在 `CompressedSparseAttention2` 中重新分配普通因果 Indexer 的 TopK **选择任务**。
主 attention、teacher、KL 和输出保持原 Q owner；Indexer 参数仍通过 owner 上的 KL 更新。
支持压缩率 1/2、Full/Reindex/Reuse，以及单文档和自然长度的 packed 文档。

启用均衡需要 CP>1、TP=1，attention 接收 `[1, local_T, ...]` token 流和等长连续 Q 分片，
所有 rank 使用同一份文档边界及配置。这里约束的是模型入口布局，不是原始数据的样本数；
若数据 micro-batch 为 B>1，需要在 CP 切分之前完成 packed 展平并合并文档边界。
r2 按每篇文档独立构造完整压缩块，文档边界和 local Q 可以为奇数；尾部不足一块的 token 仍参与 raw attention。
跨 CP 的完整块由最后一个 token 所在 rank 持有，各 rank 的 compressed K 行数可不同或为零。
不添加 token 或跨文档组块。后训练 candidate pool 不支持任务均衡。
顶层 `ops` 和均衡选项独立。显式选择 `cann` 时需要安装对应算子，输入不满足要求会报错。

## 配置

原生模型直接构造公共模块族，使用作业已有 mesh；不添加方法替换或新的通信组：

```python
from hyper_parallel.components.modules import CompressedSparseAttention2

attention = CompressedSparseAttention2(
    config=config, layer_idx=layer_idx, mesh=mesh,
    main_kv_comm="all_to_all_v",
    index_k_comm="all_to_all_v",
    indexer_load_balance="greedy", indexer_balance_block_size=2048,
)
```

已有模型的整模块替换可使用下面的 Trainer 配置；`plan_overrides` 是模型接入入口，
模块族内部按 mesh 选择 CP 实现，不再配置旧的 `*.self_attn.forward` wrapper。
类型过滤放在 `replace.source_type`，而非旧顶层 `module_type`。

```yaml
ops:
  dsa_indexer: cann
  deepseek_sparse_attention: cann
  dsa_indexer_kl: cann
plan_overrides:
  - match: "model.layers.*.self_attn"
    replace:
      kind: module
      source_type: hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.DeepseekV41Attention
      implementation:
        _target_: hyper_parallel.components.modules.CompressedSparseAttention2
        main_kv_comm: all_to_all_v
        index_k_comm: all_to_all_v
        indexer_load_balance: greedy
        indexer_balance_block_size: 2048
```

| 选项 | 默认值 | 作用 |
|---|---|---|
| `indexer_load_balance` | `none` | `none`、`zigzag`、`greedy`、`hybrid` |
| `indexer_balance_block_size` | greedy/hybrid 下为 `2048` | 每个完整调度块的 Q 行数，需为正整数。仅末轮余量按行均分。none/zigzag 必须省略 |
| `indexer_zigzag_min_length` | 不设置 | hybrid 必填的长文档阈值，单位为原始 token；其他模式必须省略 |
| `main_kv_comm` | `all_gather` | main compressed KV 使用 `all_gather` 或文档因果前缀 `all_to_all_v` |
| `index_k_comm` | `all_gather` | Index K 独立选择 `all_gather` 或文档因果前缀 `all_to_all_v` |

CSA2 family 根据已有 mesh 选择本地或 CP 实现，绑定框架提供的通信资源。
不再配置旧的 `*.self_attn.forward` CP wrapper 或 `tp_divide_attrs: [num_groups]`。

`hybrid` 示例：设置 `indexer_load_balance: hybrid`、`indexer_balance_block_size: 2048`、
`indexer_zigzag_min_length: 65536`。这里的阈值仅为配置示例，应按文档分布测量后选取。
没有第二个最小 zigzag 片段阈值。

SWA raw KV 固定使用 all-to-all-v halo，没有 AG 配置选项。Index K 默认使用可微 all-gather；
`index_k_comm: all_to_all_v` 则分发 worker 选择与 owner KL 所需文档因果前缀的并集。
开启均衡时，选择专用的 K 行没有梯度，反向仅回传 owner KL 所需区间；
保留受限反向路由，在 K owner 上用 FP32 缓冲累加 BF16/FP16 梯度后转换一次。
未开启均衡时，选择与 owner KL 的需求相同，使用公共可微 A2AV 和普通打包自动反向，
保持输入 dtype，不额外引入 FP32 owner 缓冲。
自然文档的 AG 临时补齐通信容量后去掉空槽；main A2AV 按实际 owner K 行数分发。
普通浮点 main KV 使用公共可微 A2AV：打包、local bypass 和拼接保留自动反向，
通信及打包梯度沿用输入 dtype。量化缓存仍使用原有整数载荷/浮点梯度桥接路径。
公共异步 all-gather 的反向通过 SUM reduce-scatter 返回 owner 的梯度，保留原 dtype 和 SUM 缩放语义。
不同通信路径的求和顺序可能不同，即使都使用 BF16，也不承诺训练更新后 TopK 逐位一致；
验收区分固定权重的前向等价、梯度对高精度求和参考的误差，以及同一路径的重计算一致性。

## 任务划分

- **zigzag** 按原文档长度划出 `2 * CP` 个等长主体片段，余数留在开头。
  每卡获得一对头尾片段，所有文档的开头余数合并后按行均分。
- **greedy** 把所有文档放入同一个池，按下述方法分配等长块。
- **hybrid** 对达到阈值且足够分出头尾对的长文档保留 zigzag 主体。
  这些文档的开头余数与其余文档一起入池，分配时计入每卡已有工作量。

令块长为 `B`。每篇入池文档的不足一块部分留在开头，后续按 `B` 行切整块。
短文档和开头余数按长度降序拼接，每 `B` 行组成一个调度块，最后全池至多余下 `B - 1` 行。
这里只拼接区间描述。跨文档的块保留每段的文档编号和位置，打分时各段仍使用各自的因果 K 前缀。
块的估算工作量为所有行的 `floor((q + 1) / ratio)` 之和，`q` 从原文档的 0 开始。

若每卡还需 `C = m * B + r` 行，且 `0 <= r < B`，就给每卡恰好 `m` 个完整块。
完整块数除以 CP 的余数记为 `s`。规划器预留估算工作量最大的 `s` 块用于末轮，
其余块按工作量降序整块分给尚有名额、累计工作量最少的卡。
预留块与全池末尾零散行合计 `CP * r` 行，虚拟拼接后每 `r` 行切一份，较重的份分给较轻的卡。
当 `r = 0` 时没有末轮。每卡接收恰好原 local Q 行，无需补零或按单个 token 排序。
分配结束后按原文档坐标合并同卡相邻区间。等行数仍可能有不同的计算量和通信量。

例如文档长度为 `[32768, 10240, 8192]`，CP8，阈值为 16384，块长为 2048。
第一篇给每卡固定 4096 行。后两篇共 9 个完整块，预留最重的一块，
另 8 块每卡一个。预留块均分成 8 份，每卡再取 256 行，最终每卡 6400 行。

## 前向和反向流程

1. 从全局文档边界生成可缓存的任务及通信路由。每个 rank 独立得到同一任务分配，
   据原 owner 连续分片计算发送行、接收行、本地旁路行和 TopK 返回行。
2. owner 由 hidden 生成低秩 `qr` 和 Indexer weights；以 `no_grad` 分发 qr、weights、原位置 cos/sin。
   相同 dtype 的字段合并发送，不降低 RoPE 精度；属于本 rank 的行直接旁路。
3. Full 层由 compressor latent 投影 Index K 并发起 AG 或前缀 A2AV，再发起 main KV 通信及主 Q 投影。
   worker 收到 qr 后重新投影 Index Q，使用文档局部因果范围执行 LI；Reindex 复用已有 Index K。
4. TopK ID 通过逆向路由返回原 owner，其间执行 owner 的可微 Index Q 投影。
   owner 的 Index Q/weights 与共享 Index K 保留 KL 的参数梯度。
5. owner 用原来的 Q 布局执行 teacher、KL、SWA+main attention、输出投影。
   均衡只改变选择任务位置，不移动 KL 和主 attention 的训练布局。

```mermaid
flowchart LR
    H[owner hidden] --> QR[qr / weights / 原位置 RoPE]
    QR --> SEND[输入 A2AV + 本地旁路]
    SEND --> WQ[worker 重投影 Index Q]
    H --> COMP[compressor latent]
    COMP --> IK[Index K 投影与 AG / A2AV]
    IK --> LI[文档因果 LI / TopK]
    WQ --> LI
    LI --> RET[TopK 返回 owner]
    QR --> OQ[owner 可微 Index Q]
    OQ --> KL[teacher / KL]
    RET --> KL
    COMP --> MK[main KV AG 或前缀 A2AV]
    MK --> ATTN[owner 主 attention]
    RET --> ATTN
    H --> RAW[SWA raw KV halo A2AV]
    RAW --> ATTN
```

Index K 和 main KV 在同一 CP group 上按一致顺序启动；异步接口提供可重叠的独立计算窗口，
并不保证通信一定完全被隐藏。真正消费收到的数据之前必须 wait。
Full 层先发起选择输入分发，再发起 Index K 通信、main KV 通信；worker 投影和 LI 完成后才发起 TopK 返回。
main KV 若仍占用串行通信队列，会推迟 TopK 返回；不能根据小 CP 的重叠情况推断大 CP 下没有等待。
TopK 返回期间执行的是 KL 必需的 owner 投影；额外的 worker 投影在 LI 前，不能覆盖同一批 TopK 返回。
Reindex 复用共享 bank，不产生新的 Index K/main KV 通信。自然文档跨 rank 压缩另有块起点 RoPE 与投影值的边界交换。
worker 投影保留原 owner 的 GEMM 行数，尾块仅在无梯度投影中 padding，padding 行不进入 LI。
重计算通过已有 checkpoint exclusion 缓存离散选择及其通信结果，避免重复消费异步 handle。

main KV 前缀从本 rank 首个相关文档起点到本地 Q 分片末尾，只包含相关文档的因果前缀；
通过 compact key offset 供 attention 和 KL 解释原 TopK ID。compact K 按各文档完整块数累加，
raw 文档起点独立保存，不能由 K ID 乘压缩率反推。各层共享同一个 source bank 及其 offset。
SWA halo 则只收集本 rank 开头窗口缺少的同文档 raw KV，窗口不跨文档。
两类 A2AV 反向均反转路由并将多个 consumer 的梯度 SUM 到原 owner，本地梯度先复制再累加，避免改写上游梯度别名。

## 测量建议

先固定输入、参数、算子和 main KV 配置，对比 none/zigzag/greedy/hybrid 的 TopK、输出和梯度；
再分别测选择路径与整层前后向。长文档的 LI 扫描不均衡更明显，碎文档节省的绝对 LI 时间可能不足以覆盖
qr 分发、worker 重投影、TopK 返回以及重复 K 前缀打包成本。
不要将 LI 单算子收益等同于整层或整模型收益。

TopK 的并列分数没有跨调用形状的稳定 ID 顺序保证。即使 worker 的 Q/K/weights 完全相同，
BSND/TND 或不同任务片段形状仍可能选择不同的等分 key，进而影响后续层和优化器更新。
重计算复用的是本次前向已选定的 ID；它不承诺不同均衡模式之间的 TopK 逐位相同。
在 Ascend 上验证逐位一致性时，两组应从相同初始状态使用相同的确定性级别。
普通确定性下仍可能发生同分换点。可在验证环境中对照 Torch-NPU Level 3，
同时检查 TopK 槽位、梯度和优化器状态。规划器不会修改进程的确定性设置。

## 可选的每批主机计划

默认不需要修改数据管线。CSA2 的各阶段按需调用有界路由缓存。
`CPBatchPlan` 提供可选的集中准备接口：将当前 batch 的真实文档长度、CP 配置及各压缩率的
不可变路由绑定在一起，供同批多个共享层复用。它只保存主机整数、区间、split 和任务描述，
不保存激活、通信 handle 或本步输出。不同 micro-batch 的计划可以同时存活。

```python
from hyper_parallel.distributed.context_parallel.batch_plan import (
    CPBatchPlanConfig, prepare_cp_batch,
)

plan = prepare_cp_batch(document_lengths, CPBatchPlanConfig(
    size=cp_size, rank=cp_rank, ratios=(0, 1, 2), windows=(128,),
    mode="greedy", block_size=2048,
    index_k_comm="all_to_all_v", main_kv_comm="all_to_all_v",
))
# 调用模型时将该对象作为 cp_batch_plan 传入，随 kwargs 交给 CSA2。
```

压缩率、窗口、通信和均衡配置必须与消费者一致；不匹配的文档边界、CP 拓扑或配置会报错。
设备地址和 metadata 仍在执行线程按需准备。本接口不创建后台线程，也不接管 Trainer、
DataLoader 或 checkpoint 游标；Trainer CPU 预取将单独整理。

## 适用组合

Index K A2AV 当前面向普通因果选择，candidate pool 与量化 Index K cache 不在该路径的支持范围。
原有量化缓存 AG 路径保持不变。通信与均衡均为显式配置，不按 CP 大小或通信字节比自动启用。
