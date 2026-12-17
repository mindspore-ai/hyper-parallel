# KDA / GDN 模块族与上下文并行

KDA 与 Gated DeltaNet（GDN）采用完整层的模块族入口。普通成员负责投影、卷积、gate、状态递推、
输出 norm 和投影；CP 成员复用普通成员的 `forward`，只覆盖需要通信的计算阶段。
本地算子由 `backend` 选择，卷积由独立的 `conv_backend` 选择。

## 配置方式

配置匹配的是**模块路径**，不再是 `.forward` 方法。只匹配实际的线性注意力层，不能把同名的
full-attention 层替换为 KDA/GDN。以下是配置增量，CP 总大小仍由训练的并行配置决定。

KDA 的 Ulysses × RD：

```yaml
plan_overrides:
  - match: "model.layers.0.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.KimiDeltaAttention
        backend: triton
        conv_backend: eager
        ulysses_degree: 2
        state_cp_method: recursive_doubling
```

GDN 的状态 P2P：

```yaml
plan_overrides:
  - match: "model.layers.0.linear_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.GatedDeltaNet
        backend: triton
        conv_backend: eager
        ulysses_degree: 1
```

纯 Ulysses 使用 `ulysses_degree: null`，可同时设置 `conv_backend: triton` 或 `ascendc`。
`null` 的含义是绑定时使用整个 CP 域，且采用先交换 token/head、再做本地卷积的调度。
KDA 中显式的整数 `ulysses_degree=P` 则保留状态 CP 入口的调度：先沿原序列交换 halo 和卷积，
再做 AllToAll，状态域退化为 1。二者都没有跨卡状态递推，但卷积位置和默认后端并不相同。

不设置 `when: cp` 时，同一模块请求在 CP1 选择普通成员，在 CP>1 选择 CP 成员。
若只希望更改 CP 作业而保留来源模型的 CP1 实现，可加 `when: cp`。
选择新模块后应移除该模块上的旧 CP method wrapper，不能让两者同时拥有通信。

## 参数和当前能力

| 选项 | 含义 |
|---|---|
| `backend` | `eager`、`triton`、`ascendc`；新模块工厂默认 `eager`，训练配置应明确指定。 |
| `conv_backend` | 独立选择卷积；建议显式配置，避免把 core 后端和卷积性能混在一起比较。 |
| `input_layout` | `BSH` 或 `TH`；用于声明外部 token 分片轴，分别为 1 和 0。flat packed 输入配置 `TH`。 |
| `chunk_size` | 默认 64。融合后端要求 64；eager 可显式使用其他正整数。不是通信包长。 |
| `ulysses_degree` | 正整数或 `null`；CP>1 时整数必须整除总 CP；`TP × Ulysses` 必须整除 query/value head 数。 |
| `state_cp_method` | KDA：`p2p`、`allgather`、`alltoallv`、`grouped_allgather_p2p`、`recursive_doubling`；GDN Triton：同上述五种；GDN Ascend C：`p2p`、`allgather`。 |
| `p2p_head_chunks` | Ascend C 状态 P2P 的包数，默认 1；不切分 Prepare 和摘要生产。 |
| `reuse_cp_state_on_recompute` | 默认 `false`。在 HyperParallel 外层 checkpoint 中保留本次真实入口 H，重放时跳过已支持状态协议的前向摘要与状态通信；正常反向不变。 |
| `allgather_group_size` | 分组 AG 专用（KDA 或 Triton GDN），必须整除状态域大小；其他协议保持 1。 |

| 算法与后端 | 当前 CP 能力 |
|---|---|
| KDA eager | 本地、纯 Ulysses（含状态域退化为 1 的情形） |
| KDA Triton / Ascend C | P2P、AG、分组 AG＋P2P、RD，以及现有 Ulysses 混合 |
| GDN eager | 本地、纯 Ulysses |
| GDN Triton | 本地、纯 Ulysses、P2P、AG、分组 AG＋P2P、RD、稀疏 TND AllToAllV，及其 Ulysses 混合 |
| GDN Ascend C | 本地、纯 Ulysses、P2P、AG，以及 Ulysses＋P2P/AG |

模块族支持按 head 的 TP，并复用框架的 SP 边界。GDN 的 CP 能力仍限于上表，
GDN 的 RD、分组 AG 和稀疏 AllToAllV 当前限 Triton；稀疏方案在 dense 输入退化为 AG。训练成员不支持推理状态缓存。
本次 KDA 的 TP/SP 验收范围为 Q/K/V 同头数；GDN 按配置读取 key/value heads，
不固定为两倍；Ascend C 和 FLA Triton 保留紧凑 GVA，只有 eager 在 core 前展开 Q/K。底层算子的其他形状限制仍然适用。
Ascend C KDA/GDN 及 FLA Triton GDN 的 dense 状态 CP 在 core 入口将本地 batch 打包为 `[1,B*T,H,D]`，
用 `cu_seqlens=[0,T,...,B*T]` 分隔独立样本；输出和 token 梯度恢复为原来的 batch 形状。
head 数、GDN 的紧凑 GVA 比例和各样本的跨 rank 分片关系保持不变，卷积仍保留原 batch。
S/M 按每个样本输出；公开 release 的 G/N 只处理一个窗口，因此逐样本指定窗口，复用 packed 输入。
P2P 保留 `[B,H,128,128]` 状态；AG 一次收集后逐样本调用原生 merge，不合并 batch 与 head。
单次 merge 的 256-head 限制仅沿真实 head 维分批处理。重算保存每个样本的真实入口；
已有连续 TND 分片仍只保留需要跨 rank 继承的首片段入口，不能将两种局部布局混同。
显式选择后端时缺少依赖或能力会报错，不自动切换到另一后端。

省略卷积选项时，为兼容原调度：普通成员和纯 Ulysses 跟随 `backend`；KDA 状态/混合入口的
Triton/eager 默认 eager 卷积，Ascend C 默认 Ascend C 卷积；GDN P2P 默认 eager 卷积。

Triton KDA/GDN 使用未修改的 FLA `v0.6.0` release。
Ascend C KDA/GDN 使用同一份未修改的 fla-npu `26.10.0+feature` release；安装、运行时和接口要求见
[functional 后端说明](../../hyper_parallel/components/functional/README.md#linear-attention-backends)。

## KDA 算子内部重计算

Ascend C KDA 与 Triton 采用对应的保存/重建流程：前向不长期保留 W/U、门控中间量和 h/v_new，
正常 backward 使用 `chunk_kda_bwd_recompute` 重建 WY，再从保存的真实入口 H 重新执行本地 h。
Q/K 归一化辅助量、有效 beta 和 Aqk/Akk 仍保存；不是重新执行整个层，也不重新通信状态。
本地、纯 Ulysses 和状态 CP 共用该流程，不新增算子重计算开关。
GDN Ascend C 保持原生保存策略；FLA Triton 保存规范化 Q/K、V、累计 gate、beta、A、norm 辅助量和入口状态，反向局部重建 W/U 与 h/v_new。

## 外层重计算保留 CP 入口

KDA 的 Triton/Ascend C 状态协议、FLA Triton GDN 的 P2P、AllGather、RD、分组 AG＋P2P、
稀疏 TND AllToAllV，以及 Ascend C GDN 的 P2P/AllGather/AllToAllV，
可以设置 `reuse_cp_state_on_recompute: true`，
与训练的 `activation_checkpoint.mode: full` 配合使用。上述 GDN 协议也支持 Ulysses 混合。
该选项不改变本地算子的保存/重建策略。
它是 attention 模块的布尔选项，放在模块替换的 `implementation` 下，默认关闭；
名称强调“外层重算时复用 CP 状态”，避免将其误解为推理缓存或所有激活的缓存。

```yaml
activation_checkpoint:
  mode: full
plan_overrides:
  - match: "*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.KimiDeltaAttention
        backend: ascendc
        state_cp_method: p2p
        ulysses_degree: 1
        reuse_cp_state_on_recompute: true
```

`match` 需对应模型的实际 attention 路径；GDN 替换成 `GatedDeltaNet`，协议也可选择 `allgather`。

原始前向仍正常生成摘要并通信，得到本次调用真实的 FP32 入口 H。缓存复制该入口，
不引用可被异步收发覆盖的缓冲区。重放时仍执行投影、卷积、Prepare、本地状态递推与输出，
只省去前向 S/M 和状态协议；正常 backward 的 G/N、状态梯度通信完整保留。
因此无需将整个 core 排除出外层 checkpoint。卷积 halo、Ulysses 和 TP 通信不在本选项的消除范围内。

缓存由框架的每次 checkpoint 调用持有，并按区域内的调用顺序消费；不保存在共享模块上。
重放会核对模块、通信协议、通信组、形状和文档区间，退出或异常时释放资源。没有外层 checkpoint 时不产生此缓存。
B1、H96、K=V128 的一份入口为 6 MiB；多个层或微批次同时在途时需按实际调用数累计。

已验证的是普通非重入 checkpoint：单次 backward、多层、同一区域重复调用、
多个在途微批次及逆序 backward；dense B2 的 Kimi/Qwen Trainer 覆盖 FSDP、梯度累加和 FP32 AdamW。
KDA/GDN 的 B2 Ulysses2＋P2P/AG 及两个独立 CP2 子组也已验证，重放不重复状态通信。
重复 backward 消费已清理资源时会明确报错。嵌套/重入 checkpoint、编译捕获和 TP/SP 组合
尚未取得本选项的验收资格；不能据现有 CP 能力推断缓存优化已经覆盖所有组合。
FLA Triton GDN 的 RD、分组 AG 和稀疏 AllToAllV 也已覆盖 CP4 dense B2/packed/reset、
多层及两个在途调用、丢弃计算图和异常释放；CP8 完整 GDN 层覆盖 U2＋RD、U2＋AG2＋P2P2、
U2＋稀疏交换，在相同数据和 AdamW 状态下，开关缓存的输出、梯度及实际更新逐位一致。
这是入口缓存开关的同协议比较，不是不同协议与未切分整序列的逐位等价声明。
KDA Triton 重放还需恢复原前向保存的转移矩阵：P2P/AG 保存本地 M，RD 保存实际参与轮次的转移。
它们与 H0 一起归当前 checkpoint 调用所有；RD 的这部分保留量随活跃轮数增长，不能按一份 H0 估算。
该扩展已覆盖 CP4、本地 4K、dense B2/非对齐 packed/reset、两个在途调用逆序 backward；
上述更大规模 Trainer 结果仅适用于原有已验收路径，不代表新扩展也完成了同一套 Trainer 验收。

### GDN Triton 的本地 M 复用

GDN Triton 默认保留可复用的本地 M，无需增加 YAML 配置；
反向使用 Mᵀ 并只启动 FLA 摘要 kernel 中 G 对应的计算块。
启用 `reuse_cp_state_on_recompute` 时，重放恢复 H0 和本次调用的 M，正常反向仍通信。
B 个独立样本、HV 个 value heads、K128 时，每份本地缓存为 `B*HV*128*128*4` 字节。
不保存 gathered M，消息槽位和通信量不变；收益来自省掉 N 的生成，不能解释为通信量减半。

只有前后属于同一文档且转移有消费者的窗口复用 M。首文档在本 rank 结束时，反向只产生 G，
N 槽位清零；首尾不同文档时不能拿尾文档 M 替代首文档 N。Mᵀ 与独立 N 的浮点计算顺序不同，
因此与独立生成 N 的实现比较时不承诺逐位一致；H0 重放开关在相同本地算术下应逐位一致。
公开 Ascend C 反向摘要接口固定生成 G/N，仍采用独立反向转移生产，不混入 Triton summary。

## TP 与 SP

TP 将完整注意力 heads 分配给不同 rank，CP 划分 token 区间。二者是独立的 mesh 轴。
若同时使用 Ulysses，其 head 交换在 TP 已拥有的 heads 内执行：

- 每个 TP rank 拥有 `H / TP` 个 heads。
- 每个 Ulysses 计算分片再拥有 `H / (TP × U)` 个 heads，局部序列长度增加为原来的 `U` 倍。
- 必须分别检查 query/key heads 和 value heads 的整除关系；GDN 的 GVA 比例保持不变。

`sequence_parallel` 使用训练配置中的公共开关，不增加 KDA/GDN 专用的 SP 选项。
SP 关闭时，模块输入在 TP 组内复制，输出投影的部分和由公共边界 AllReduce。
SP 开启时，公共边界先 AllGather token 分片，再执行按 head 的完整注意力，最后 ReduceScatter 输出。
模块内部不重复实现这些通信。

```mermaid
flowchart LR
    A[SP token 分片] --> B[公共 TP AllGather]
    B --> C[本 TP rank 的完整 heads]
    C --> D[现有 Ulysses / 状态 CP]
    D --> E[按输入通道切分的输出投影]
    E --> F[公共 TP ReduceScatter]
    F --> G[SP token 分片]
```

KDA 的 Q/K/V、head gate、depthwise 卷积按输出通道切分，输出投影按输入通道切分。
低秩 gate 的第一层和逐 head 共享的 norm 参数复制，第二层按 head 切分。
共享参数的 TP 梯度累加由现有 source-layout/FSDP 机制完成。

GDN 的原始 Qwen QKV 权重按 `[全部 Q, 全部 K, 全部 V]` 排列，不能直接均分连续行。
本模块复用 GQA 的 `InterleaveQKV`，改为按 key-head 分组：
`[Q0, K0, V0, V1, Q1, K1, V2, V3, ...]`（以每个 key head 对应两个 value heads 为例）。
卷积权重和 bias 使用相同排列，因此每个 TP/Ulysses 分片取得配套的 Q、K、V 和卷积参数。
这是通道重排，不改变文档边界、状态递推或 GVA 关系。

GDN 的比例 `r = linear_num_value_heads / linear_num_key_heads` 由模型配置决定，
不是固定的 2，也不要求是 2 的幂。每组一般形式为 `[Q[i], K[i], V[i*r], ..., V[i*r+r-1]]`，
组宽为 `2 * head_k_dim + r * head_v_dim`。QKV、卷积、gate 和输出投影共同保持完整组的归属；
TP/Ulysses 分片后比例不变；Ascend C 与 FLA Triton core 直接消费紧凑 Q/K，eager 在 core 前按 `r` 展开。
当前要求 value heads 是 key heads 的正整数倍，
并且 `TP × Ulysses` 分别整除 key/value heads，不是只检查 value heads 的整除关系。

例如 Qwen3.5 的官方配置并不统一：

| 模型示例 | GDN Q/K heads | GDN V heads | 比例 r |
|---|---:|---:|---:|
| [2B](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json) | 16 | 16 | 1 |
| [4B](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json) | 16 | 32 | 2 |
| [27B](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/config.json) | 16 | 48 | 3 |
| [122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/blob/main/config.json) | 16 | 64 | 4 |

以上读取的是 `linear_num_key_heads` / `linear_num_value_heads`；同一配置中的
`num_attention_heads` / `num_key_value_heads` 属于 full-attention，不能用它们推导 GDN 分片。

从来源模块构造时转换已有权重；`make_transforms()` 声明相同的 checkpoint 转换及其逆变换，
加载/导出来源 checkpoint 必须走框架转换流程。模块自身的 `state_dict` 使用分组后的内部布局，
不能把同名的原始 Qwen QKV/卷积张量直接塞入。
本地成员晋升 CP 成员保持分组后的参数对象，转换使用保存的全局 head 数，不随 TP 缩减。
与其他参数表示转换一样，模块替换应先于 optimizer 构建。已有内部 checkpoint 若采用旧的
QKV 行顺序，不能仅凭参数同名、同形状认定可直接恢复。

TND 的数据管线先确定完整 CP token 区间，再在 TP 组内广播 `input_ids`；SP 切分发生在 hidden
激活边界。因此文档元数据描述完整 CP 区间，attention 在公共 AllGather 后消费它。
`BSH` 的 token 轴为 1，flat `TH` 为 0，两者必须与 `input_layout` 一致。

## TND 与模型适配

支持 `[B,S,H]`、packed `[1,T,H]` 和 flat `[T,H]`。CP rank 仍拥有等长、连续、非空的 token 区间。
`cu_seq_lens` / `cu_seqlens` 或 `packed_sequence_info` 表示全局文档边界，不把 CP 切口当作 reset。
Ulysses 后重新推导本地片段边界；不会通过拼接局部 offsets 人为新增 reset。
详细契约见 [TND CP](linear_attention_tnd_cp.md)。

dense 状态 CP 的融合卷积同样保留收到的 halo：沿 token 维拼接各 batch 自己的历史，
卷积后裁掉历史前缀对应的输出，梯度通过原有 halo 通信返回。普通 dense 输入不需要伪造
packed 文档元数据；batch 样本保持独立，CP 切口不能被当作新文档。

当 Qwen 来源 decoder 的线性分支不转发文档元数据时，packed 作业需要下面的 decoder
元数据转发规则。新版来源若已原生向 mixer 转发 `**kwargs`，可省略此规则。它只是保留来源 decoder 的 residual/MLP 流程并转发本次调用的文档信息，
不是第二个 CP 执行器：

```yaml
plan_overrides:
  - match: "model.layers.0.linear_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.GatedDeltaNet
        backend: triton
        conv_backend: eager
  - match: "model.layers.0.forward"
    params: {}  # decoder 无直接参数；声明仅转发元数据的边界
    replace:
      kind: method
      implementation:
        _target_: hyper_parallel.models.qwen3_5.components.linear_attention_decoder.qwen3_5_linear_attention_decoder_wrapper
```

只匹配线性 decoder，不能无区别替换 full-attention decoder。Kimi/Qwen 的 runtime input adapter
仍负责把数据管道的紧凑累计长度转换为每次调用的不可变元数据。

## 架构和生命周期

```mermaid
flowchart TD
    A[模型配置或已有模块参数] --> B[KimiDeltaAttention / GatedDeltaNet 工厂]
    B --> C{逻辑 CP 大小}
    C -->|1| D[普通成员]
    C -->|大于 1| E[CP 成员]
    D --> F[同一个完整层 forward]
    E --> F
    G[Planner 与 Mesh] --> H[bind_parallel 绑定 CPContext]
    H --> E
    F --> I[投影 / 卷积 / gate]
    I --> J[可覆盖的 attention pipeline]
    J --> K[显式 functional 后端]
    J --> L[halo / AllToAll / 状态协议]
    K --> M[norm / 输出投影]
    L --> M
```

- `components/modules/attention/kimi_delta_attention/`：完整本地层和族工厂独立。`cp_kimi_delta_attention.py` 集中层级 CP 调度、mesh 拆分、AG/分组协议，以及 Triton 和 Ascend C 各自的状态 autograd；`cp_recursive_doubling.py` 保留 RD 计划和执行。
- `components/modules/attention/gated_delta_net/`：完整本地层、族工厂和 `cp_gated_delta_net.py`；Ulysses/状态协议的层级调度，以及 Triton 和 Ascend C 各自的状态 autograd 在同一个 CP 文件中。
- `components/modules/attention/linear_attention_utils/`：`layer_adapter.py` 负责来源参数与输入适配，`parallel_layout.py` 负责公共 TP/SP token 边界，各算法族声明参数的 head 归属，`cp_convolution.py` 包含 Q/K/V halo 打包、相邻 rank 交换及本地卷积调度。`sequence_layout.py` 集中文档区间、状态槽位、局部文档执行和 chunk 索引；它只依赖 Torch 与标准库，供 functional、模块族及模型 runtime 共同使用。
- `components/functional/`：每个算法使用公共数学入口、Triton、Ascend C 三个文件。公共入口包含 eager 及简单状态 apply，Triton 文件包含本地阶段和 summary/merge 前端，KDA 的必要自研 kernels 保留在 `_triton/`；GDN 不再保存一套上游 kernel 副本。本地卷积独立；这些文件不持有通信组、不执行跨卡通信。
- `distributed/context_parallel/collectives.py`：保留公共 Tensor 交换原语；因果卷积专用的邻居选择归 `linear_attention_utils/cp_convolution.py`。
- `models/qwen3_5/components/linear_attention_decoder.py`：将本次调用的文档边界透传给 Qwen 线性注意力 decoder 内的 GDN，不负责数据打包或算法后端选择。

构造模块时只记录逻辑选项；绑定时借用 CP mesh、创建已有协议对象与子组。每次前向的 H、M、G、
收发 buffer 和 autograd cache 属于该调用，不挂到共享协议对象上。RD 的 reset 剪枝、无消费者
省摘要、紧凑转移缓存和元数据复用保持原有规则。

KDA 采用来源参数对象；GDN 仅为 QKV 投影和卷积的行排列转换创建新参数，其余参数仍采用来源对象。
参数名和 `requires_grad` 保留，不增加 `module.` 前缀；GDN 的可逆转换见下节。
普通成员晋升为 CP 成员不重复转换、不重新初始化权重。参数归约由框架 DP/FSDP 和源布局规则负责，
CP 协议不额外归约权重梯度。
已绑定通信资源或应用布局的成员不能直接 `deepcopy`；应复制未绑定权重或通过 checkpoint 重建。

Triton RD 反向复用前向 M；Ascend C 仍按原生 G/N 合同执行反向 scan。目录和阶段统一不意味着
更换算术顺序或把 N 当成 M 的转置。跨协议/后端的有限精度差异不属于本次结构迁移的数值保证。

## 旧接口迁移

旧 `components.modules.kimi_delta_attention` / `gated_delta_net` 重导出、LayerCP/CoreCP wrapper、
`TritonGDN` primitive 替换及 `gdn_ulysses` 方法拦截已删除。模块从
`hyper_parallel.components.modules` 导入，数学函数从 `components.functional` 的对应实现导入。
旧方法替换配置需迁移为上述完整模块替换，不能继续使用旧 wrapper 路径。

重复的 eager state-P2P 分布式实现已删除；eager 保留本地数学参考与纯 Ulysses。状态 CP 显式选择
已支持的 Triton/Ascend C 后端，不会静默把 eager 切换为融合后端。

`KimiDeltaAttention` 现在是模块族工厂，具体类型为 `KimiDeltaAttentionModule` 或
`CPKimiDeltaAttentionModule`。类型判断和继承应使用具体普通类，不应对工厂使用 `isinstance`。
GDN 对应 `GatedDeltaNetModule` / `CPGatedDeltaNetModule`。

### 本地数学与协议的边界

`gated_delta_net_triton.py` 和 `kimi_delta_attention_triton.py` 集中相应后端的本地阶段及摘要入口；
KDA 的 FLA 适配也在后者，不再单列 `kimi_delta_attention_fla_adapter.py`。纯 Torch 状态 apply
归各算法的公共数学文件。KDA 和 GDN 保留各自已有的 autocast 与舍入行为；只有实际选择相应
融合路径时才加载可选依赖，缺失时明确报错。

公共 `sequence_layout.py` 是无模块初始化和通信副作用的基础依赖。逐文档 eager 调用只消费
局部 offsets；原生 KDA/GDN 共用主机 offsets 和 chunk 索引构造，设备 offsets 仍由原生入口
明确拒绝，避免新增隐式主机同步。CP 区间和真实 reset 的判定仍由模块层使用，不传给底层通信原语。

Ascend C 的 prepare、forward finalize、backward prepare/finalize 由本地入口与 CP 驱动复用。
CP 驱动负责注入 H/dHT、执行通信和保存每次调用的资源；后端阶段保留自己的 layout、保存张量和
反向合同。Triton 复用缓存的前向 M，Ascend C 使用原生反向 G/N，不能把 N 默认为 M 的转置。
两个后端的状态 autograd 按算法集中在各自 CP 文件；可选原生包仍在实际选择后端时加载。
KDA/GDN 共用的原生状态传输和重算入口缓存由 `linear_attention_utils/cp_state_exchange.py` 管理。

### Ulysses 拓扑与卷积位置

拓扑统一为 `CP = ulysses_size × state_size`。`state_size=1` 直接调用本地 core，
不构造状态通信执行器。卷积位置是独立的内部调度，保持既有行为：

- `ulysses_degree=None`：先交换投影结果，再对局部 heads 卷积。
- KDA 的整数 U 配置：先在原 CP token 分片上执行 halo 卷积，再交换 heads；即使 U 等于 CP 大小也保留此顺序。

独立的 `conv_backend`、checkpoint 参数名及每调用缓存生命周期均保留。
GDN 的 Triton 状态路径支持下述五种协议；Ascend C 支持 P2P/AG/稀疏 AllToAllV 及其 Ulysses 组合。
FLA Triton GDN 复用既有状态传输工厂创建 RD、分组 AG 和稀疏 AllToAllV；
仅复用通信与规划，不调用 KDA 的 S/G kernel。GDN 生成自己的 G，符合本地 M 复用条件的 rank
以 Mᵀ 填入 N 槽；其余窗口按消费者需要生成 N。RD 沿逆向文档依赖直接扫描该反向转移，不再次转置 N。

### Qwen 完整文本模型的 packed mask

完整 Qwen 文本模型还需避免 HF 根据本地 CP 输入重复构造 attention mask。
选择所有 GDN/gated-GQA 模块族后，为文本模型安装 `qwen3_5_packed_model_wrapper`，
让下游根据全局文档边界处理因果关系与文档隔离。配置和限制见
[TND CP 指南](linear_attention_tnd_cp.md#qwen-完整文本模型的-packed-mask)。
