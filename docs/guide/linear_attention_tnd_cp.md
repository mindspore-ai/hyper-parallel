# KDA / Gated DeltaNet 的 TND 上下文并行

TND 将多个独立文档的 token 连续拼接。文档边界必须同时约束 ShortConv、状态递推及反向状态梯度；
仅改变张量形状或向最终 attention 算子传入长度，不能防止前面的卷积混入其他文档。

## 支持范围

| 层与执行方式 | TND 支持 |
|---|---|
| KDA 本地层、纯 Ulysses | 支持 eager 参考与 Triton-Ascend；状态 P2P 使用 Triton-Ascend |
| KDA AllGather、分组 AllGather + P2P、Recursive Doubling | 支持；使用 Triton-Ascend |
| KDA Ulysses + P2P / AllGather / 分组 AllGather + P2P / RD | 支持；保持原有并行配置入口 |
| GDN 本地层、纯 Ulysses | 支持 eager 参考与 Triton-Ascend；状态 P2P 使用 Triton-Ascend |
| KDA / GDN 本地算子、纯 Ulysses | 可选 Ascend C；各后端的算子能力与限制见下文及 KDA 指南 |
| GDN 状态 P2P、AllGather 及其 Ulysses 混合 | 支持 Triton-Ascend 与 Ascend C，保留紧凑 GVA 和真实文档 reset |
| GDN RD、分组 AG＋P2P 及其 Ulysses 混合 | 支持 FLA Triton |
| GDN 稀疏 AllToAllV 及其 Ulysses 组合 | 支持 FLA Triton/Ascend C；使用真实文档依赖，dense 输入使用 AG |
| KDA P2P、AllGather、分组 AllGather + P2P 及其 Ulysses 混合 | 另支持 Ascend C；原生摘要和独立反向接口要求见 [KDA 指南](kda_context_parallel.md#ascend-c-state-p2p-allgather-rd-and-hybrids) |

层入口接受 `[T, hidden_size]` 或 `[1, T, hidden_size]`，输出保持输入维数。
投影后的算子接受 `[T, H, D]` 或 `[1, T, H, D]`。TND 的批维为 1；多个文档由累计长度表示。
所有 CP rank 按时间顺序持有等长、连续、非空的 token 区间。
可在已有 DP×CP mesh 的 CP 子域中执行，不要求全局 rank 连续。Ulysses 仍要求相关 head 数能被其大小整除。

Triton 融合路径沿用 BF16 输入、FP32 gate / 状态、K=V=128 和 chunk_size=64 约束；
Ascend C 的原生接口 dtype 与转换见 KDA 指南及下文。
TND 的真实文档和局部片段不必是 64 的倍数；Triton 摘要显式零填充尾块，Ascend C 由原生接口处理文档尾块。
未提供 TND 元数据时保留定长路径；定长序列末尾同样允许不足64的 chunk。

此入口不覆盖 zigzag 分片、不等长或空 rank、推理缓存，以及任意 `seq_idx` 或
Megatron `packed_seq_params` 的自动转换。GDN 的可选无 gate 分支也不属于本特性。
混合模型中的 full-attention 层仍需要单独配置支持同一 TND 分片方式的后端；仅替换线性注意力层不足以
使整个模型支持 TND。

## 文档边界与局部片段

完整模块族的 `cu_seq_lens` 表示**当前 CP 组完整 token 流**的累计长度，包含开头的 0 和总长度。
例如 CP4、每 rank 4096 token：

```python
output = layer(local_hidden, cu_seq_lens=(0, 6145, 12288, 16383, 16384))
```

第二个 rank 的区间为 `[4096, 8192)`，局部累计长度为 `(0, 2049, 4096)`：
第一段继续前一 rank 的文档，第二段从真实文档边界重新开始。CP 切口本身不是文档 reset。

模型级别接受 `cu_seq_lens`、`cu_seqlens`、`cu_seq_lens_q/k`，多个别名同时出现时必须一致。
已有批处理 adapter 可以提前构造 `PackedSequenceInfo`，以 `packed_sequence_info` 传入，避免逐层读取
设备上的累计长度。对象保存不可变的全局边界和本地位置，按设备、chunk 大小缓存只读内核索引。
不要在调用后改写其设备索引张量。

直接调用 `chunk_kda` / `chunk_gated_delta_rule` 时，`cu_seqlens` 则是**传入算子这一段 token**的局部累计长度；
不要将这个底层契约与模型级全局边界混用。Ulysses 后的局部边界由原始全局区间重新推导，不能直接拼接
各 rank 的局部累计长度，否则会把人工 CP 切口误当成文档开始。

边界必须严格递增。若数据管道为对齐增加尾部 padding，应将它声明为独立的非空末尾样本，并在数据管道中
屏蔽对应 loss；不能将 padding 混入最后一个真实文档，或仅传递一个含 0 的 attention_mask 来代替文档边界。
跨文档 labels、position_ids 和 loss_mask 继续由数据管道负责。

## 配置

KDA 沿用 [KDA 上下文并行](kda_context_parallel.md) 的模块族、`state_cp_method`、`ulysses_degree` 和
`allgather_group_size`。TND 不增加一套 CP 方法，也不在每个 batch 创建通信组。
例如 CP8 的 U2 + 组内 AG2 + 组间 P2P：

```yaml
plan_overrides:
  - match: "model.layers.0.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.KimiDeltaAttention
        backend: triton
        conv_backend: eager
        state_cp_method: grouped_allgather_p2p
        ulysses_degree: 2
        allgather_group_size: 2
```

`replace.kind: module` 使用实际模块 FQN 的 glob，不加 `.forward`。以上具体层名只是示例；
应为模型里的所有 KDA 层配置相应规则，
不能把它应用到同名的 full-attention 层。

在 `TextParallelBatch` 的现有配置中增加模型 runtime adapter：

```yaml
dataloader:
  get_batch:
    _target_: hyper_parallel.data.batching.TextParallelBatch
    source_type: online
    attention_mode: compressed
    runtime_input_adapter:
      _target_: hyper_parallel.models.kimi_k3.adapter.data.runtime.KimiK3PackedRuntime
```

这里展示的是配置增量，token packing、并行大小和 full-attention 后端仍使用模型自己的训练配置。
`attention_mode: compressed` 保留紧凑累计长度而不创建平方大小的 dense mask，并不选择或实现 full attention。
Qwen3.5 使用 `hyper_parallel.models.qwen3_5.components.packed_runtime.Qwen35PackedRuntime`。
这两个 adapter 从全局 `cu_seq_lens` 和当前 CP 坐标构造元数据，并保留供 full-attention 层消费的全局长度别名。

Qwen3.5 来源 decoder 若未向 mixer 转发文档元数据，需要下面的显式转发规则；
已原生转发 `**kwargs` 的新版 decoder 可省略该规则。mixer 选择完整 GDN 模块族，decoder wrapper 只转发元数据：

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
  - match: "model.layers.0.forward"
    params: {}  # decoder 无直接参数；声明仅转发元数据的边界
    replace:
      kind: method
      implementation:
        _target_: hyper_parallel.models.qwen3_5.components.linear_attention_decoder.qwen3_5_linear_attention_decoder_wrapper
```

纯 Ulysses 将 mixer 的 `ulysses_degree` 设为 `null`，卷积通过 `conv_backend` 显式选择。
CP1 自动选择普通 GDN 成员，无需 packed-local wrapper。decoder wrapper 只能匹配线性 decoder；
不能无区别覆盖 full-attention 层。flat `[T,H]` 的模块布局需要 `input_layout: TH`。
更多构造和迁移说明见 [模块族说明](linear_attention_module_families.md)。

## 纯 Ulysses 的后端选择

KDA 与 GDN 通过同一个模块族选择本地/CP 成员；`backend` 选择 attention core，
独立的 `conv_backend` 选择卷积。定长 dense 与 packed 共用配置：

```python
from hyper_parallel.components.modules import KimiDeltaAttention, GatedDeltaNet

# mesh_context is the training job MeshContext with a built device_mesh.

kda_layer = KimiDeltaAttention(
    module=original_kda_layer, mesh=mesh_context, backend="triton",
    conv_backend="triton", ulysses_degree=None,
)
gdn_layer = GatedDeltaNet(
    module=original_gdn_layer, mesh=mesh_context, backend="triton",
    conv_backend="triton", ulysses_degree=None,
)
```

`eager` 使用 Torch 参考实现；`triton` 使用 FLA 的注意力与卷积算子，需要兼容的
FLA / Triton-Ascend 环境。`ascendc` 使用 fla-npu 的注意力与卷积入口。
显式选择的后端不做静默回退。
融合卷积要求 stride=1、dilation=1、depthwise 因果零填充和 SiLU。

Dense 卷积保留 `[B,S,C]` 的 batch 隔离；packed 由同一公共适配传递真实文档 offsets，
并保留已有 halo/reset 语义。各调用独立保存反向所需张量和元数据，不共享可写工作区。

## 状态交换与生命周期

局部前向摘要 S 只描述最后一个文档片段的零初态输出；反向摘要 G 只描述第一个片段的零终态梯度。
如果本 rank 内存在真实 reset，入口状态对出口的有效转移为零，不能用末片段 M 的转置替代首片段的反向关系。

- Triton P2P：真实文档边界恰好落在 rank 切口时，两侧成对跳过状态收发；内部 reset 允许先发送独立的 S/G，
  再在本地实际需要入口状态的消费者处等待。仍使用初始化时创建的 CP 通信组。
- KDA Triton AllGather / 分组 AllGather：用显式零转移表示 reset，保留原有正向、逆向有序扫描。每个在途调用仅保存
  本地 M；收集的 S/M 不跨前反向保留。反向重新收集本地 G/M。
- KDA Triton Recursive Doubling：根据真实文档边界构造不可变的逐调用计划，只执行有消费者的倍增收发与合成，
  backward 沿同一计划的反向边消费必要转移缓存。Ulysses 后先重建文档区间，再沿 state 子域规划。
  尾文档不延续到下一状态 rank 时不生产 S；只有入口会影响该出口时才生产 M。头文档延续时仍需 G，
  所以 rank 内部 reset 不等于整张卡都无需通信。没有活跃倍增轮的 rank 跳过 S/M 打包；计划不创建新通信组。
- GDN Triton：默认复用符合条件的同一文档本地 M，反向产生 G 并使用 Mᵀ，
  不跨 reset 复用末片段转移。详见 [本地 M 与入口缓存](linear_attention_module_families.md#gdn-triton-的本地-m-复用)。
- Ascend C KDA/GDN：前向生成 S/M、反向重新生成 G/N，不跨前反向缓存 M。普通 P2P 跳过真实文档边界，
  分组路径用零转移隔离 reset；具体接口精度、布局和生命周期见 KDA 指南。
- ShortConv：保留既有 halo 交换，按全局文档边界屏蔽越界 tap；该 mask 同时阻断越界的反向梯度。
- backward：仅在内核调用处将紧凑入口状态、出口梯度展开到局部片段槽位，元数据和本地 M 由各自 autograd
  调用持有。不同 microbatch、反序 backward 和非重入 checkpoint 不共享可写通信缓冲区。

剪枝只依据真实文档边界和消费者，不依据矩阵数值大小，不改变保留计算的合成或舍入顺序。
同一元数据计划可以只读复用，各次调用的状态张量和反向缓存仍独立持有；没有活跃边不代表可以跳过本地 KDA。

Triton AG 保存的本地 M 不随文档数量线性增长；RD 缓存随实际参与轮数增长。原生 varlen 内核的临时状态槽、chunk 索引、conv 中间量和 AG 临时缓冲区
仍有各自成本；不能将“仅保存一份 M”解释为整层峰值恒定。

## 数值语义

本特性要求不同文档之间的导数严格为零，并保持同一 CP 配置在重算和多个在途调用下的一致性。
FP64 / eager 对照用于检查分段、halo 和通信语义；NPU 对照还需覆盖实际低精度内核及反向。

RD 可通过既有 `state_cp_method: recursive_doubling` 选择，`allgather_group_size` 必须为 1。
当前限制为 Triton-Ascend、固定 K=V128、等长连续分片；不扩展 GDN 的协议范围。
此组合沿用 dense RD 的有限精度合成顺序，不承诺不同协议逐位一致。RD 需显式选择；
多文档 reset 用例与单篇跨域长文档须分别验收，当前不据此启用自动协议选择或宣称完整模型训练收敛。

KDA 状态摘要沿用已有的有限精度数值契约；GDN 的 G 将每个 chunk 的有符号更新先相减、再加到状态，
与同库原生 dhu 的舍入位置配对。此处实数公式不变，定长 GDN 也使用这一配对顺序。带 BF16 舍入的原生状态反馈不是严格仿射程序，因此换 CP 切分或
比较仿射摘要与整文档原生递推时，不承诺逐位一致。本文档不把历史小模型多步实验等同于完整模型训练收敛验收。

## 底层 GDN 状态算子的可选输入

GDN 前向状态算子同时包含 key-gate 的布局和地址修复：`gk` 在入口转成与 kernel 一致的 head-major
布局，packed 分支使用全局 token 长度和文档起点寻址；`g=None`、`save_new_value=False` 不再操作空对象。
这项修复不改变本文常规 scalar-gate GDN 的递推算术，也不扩大公开训练接口：仅 key-gate 的完整 backward
尚未在本特性中获得支持，不能根据前向可用推断整条训练路径可用。

## GDN 的 Ascend C 后端

Qwen3.5 本地、纯 Ulysses、状态 P2P / AllGather 及 Ulysses＋状态混合可选择 `backend: ascendc`；
ShortConv 通过独立的 `conv_backend` 选择。
TND 的 decoder metadata wrapper 不变，CP1 由普通模块族成员执行。
依赖与公开算子接口见 [functional 说明](../../hyper_parallel/components/functional/README.md#linear-attention-backends)。

```yaml
plan_overrides:
  - match: "model.layers.0.linear_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.GatedDeltaNet
        backend: ascendc
        conv_backend: ascendc
        ulysses_degree: null
```

模块传入紧凑 GVA 的原始 Q/K、有效 log-decay 与 sigmoid(beta)。Q/K 归一化由原生算子及其
配对反向完成；标量 gate 变换和模块的 beta sigmoid 保留在外层 autograd 中。
本地/纯 Ulysses 沿用公开完整前反向入口，保存的 Q/K 保持 BNSD，避免布局往返。
连续 V 复用原存储；非连续 QKV 切片保留已转换的 V，避免保存一个 view 却延长整份 QKV 的生命周期。
文档 offsets 按调用保存，末块无需 64 对齐。

状态 CP 使用同一个 release 的 Prepare、FwdH、FwdO、Dhu、Finalize 和 S/M、G/N 原语。
它复用 KDA 的状态传输实现；不重复 Q/K 到 value-head 数，也不在 native 包中打补丁。
配置增量如下，`ulysses_degree: 1` 表示使用整个 CP 轴做状态并行：

```yaml
implementation:
  _target_: hyper_parallel.components.modules.GatedDeltaNet
  backend: ascendc
  conv_backend: eager
  ulysses_degree: 1
  state_cp_method: allgather  # 或 p2p
```

普通 P2P 可设置 `p2p_head_chunks`（默认 1）只对状态 apply/收发分包；Prepare、S/M、G/N 仍处理
全部本地 heads。AG 不接受此分包选项；分包数不超过 TP/Ulysses 后的本地 value heads。

在 CP4 下，将上例 `ulysses_degree` 改为 2 即为 U2＋P2P2 / AG2；CP8 下同样配置为 U2＋状态4。
Ulysses 组包含相邻的序列 rank，外层状态组包含持有相同 head 分片的 rank；
例如 CP4 的 U 组为 `[0,1]`、`[2,3]`，状态组为 `[0,2]`、`[1,3]`。
卷积先在原始 token 分片上处理 halo，再交换 Q/K/V 和 gate/beta；状态计算后逆向 AllToAll 恢复 token 布局。
交换后的真实文档区间重新推导，不将原 rank 切口当成 reset。GVA 比例不变且不复制 Q/K；
TP×U 必须分别整除 Q/K 和 V heads。通信组在绑定阶段创建，逐 batch 不重建。
Ascend C GDN 可选择 P2P/AG/`alltoallv`。使用 `backend: triton` 时，GDN 还可选择
`recursive_doubling`、`grouped_allgather_p2p`，同样可组合 Ulysses。
分组方案通过 `allgather_group_size` 指定组宽；`alltoallv` 在 TND 中只交换相关文档的摘要，
dense 输入按普通 AllGather 执行。上述 Triton GDN 协议均支持普通外层 checkpoint，
也可启用 `reuse_cp_state_on_recompute`，跳过重放时的前向摘要和状态通信；正常反向不变。
状态 CP 的 dense 输入支持 `[B,T,H,128]`，packed TND 的物理 B 仍为1；Q/K/V 为 BF16，
gate/beta 为有效标量，Hv 必须是 Hq 的正整数倍。dense batch 在 Prepare 前按 token 打包，
通过局部 `cu_seqlens` 分隔样本；通信状态保留样本轴，输出和 token 梯度恢复原 batch 形状。
状态及摘要 apply 保持 FP32；Ascend C Dhu 的 dHT 输入按其公开 ABI 转为 BF16，
Triton 则保持 FLA 的状态梯度输入合同。

Ascend C 状态 CP 保存本地 h/v_new 供反向使用，释放无后续消费者的 U。
FLA Triton 从保存的输入、A 与真实入口状态在正常反向中重建 W/U、h/v_new；这一步不重放状态通信。
不同调用独立持有元数据和发送缓冲区。外层 checkpoint 默认重放前向状态协议，
显式开启入口缓存后省去该重放；halo、Ulysses 和 TP 通信仍按原调度执行。

当前不对外提供任意初态/最终态梯度 API，也不支持 double backward。
显式后端不做静默回退。融合卷积要求宽度 2/3/4、通道数被 16 整除，输入、权重和 bias 同为 BF16
或 FP16；不隐式降低参数精度。卷积后端与状态协议彼此独立。

TP/SP 的 token 布局和模型元数据约定见 [KDA/GDN 模块族](linear_attention_module_families.md)。

### Qwen 完整文本模型的 packed mask

在完整 Qwen3.5 文本模型中，仅转发 `cu_seq_lens` 还不够：HF 会从本地 CP 输入
另外生成显式 mask，与使用全局文档边界的 GQA CP 接口冲突。为全部 GDN/GQA 层选择
支持 packed 的模块族后，在文本模型入口增加下面的规则：

```yaml
plan_overrides:
  - match: "model.forward"
    params: {}
    replace:
      kind: method
      implementation:
        _target_: hyper_parallel.models.qwen3_5.components.linear_attention_decoder.qwen3_5_packed_model_wrapper
```

该适配只在显式收到 `packed_sequence_info` 时让 HF 使用两类 attention 的空 mask 映射，
由模块族基于全局文档边界处理因果关系与文档隔离。它不删除文档边界、不忽略用户传入的
任意 mask；显式 mask 或 recurrent cache 与此训练路径并用会报错。普通非 packed 调用保持原样。
`model.forward` 对应文本 CausalLM 的实际路径，其他模型嵌套应使用其真实 FQN。
