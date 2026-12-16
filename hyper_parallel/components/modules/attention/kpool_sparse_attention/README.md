# KPool 稀疏注意力

KPool 使用 NoPE MLA；indexer 用 gate 和位置参数池化路由 K。full 层生成路由，shared 层复用路由并保留自己的 attention 参数。
池化用于选块；主 attention 读取选中块的原始 token KV，以及当前可见的未满块尾部。
融合路径复用 `functional/sparse_flash_mla.py` 的官方算子入口和设备检测，
原始 token 路由使用独立的 `_IndexedSparseFlashMla` 包装；CSA2 的压缩 KV 前反向路径保持独立。

## 使用

`KPoolSparseAttention` 是模块族入口，支持从 `config` 构造或复用 HF `module` 的参数。
`cp_size=1` 选择 local 成员，`cp_size>1` 选择 local-Q/global-KV 的 AllGather 成员。
模型的默认替换由 `glm5_3_flash_spec.py` 提供。
完整 Trainer 示例见[模型配置](../../../../models/glm5_3_flash/README.md)。

```yaml
ops:
  pooled_indexer: native
  block_sparse_mla: native
  sparse_block_teacher: native
  pooled_indexer_kl: native
```

上述后端可分别切换为 `cann`，依赖对应的 ops-transformer 扩展。
显式选中融合后端时，缺少算子或不支持的输入会报错，不会静默回退。
`native` 提供直接 PyTorch 参考，`cann` 用于融合训练；设备、dtype 和维度支持范围由实际算子报告。

## 并行与选块

```yaml
accelerator:
  tp_size: 2
  cp_size: 2
  sequence_parallel: false
```

TP 切分主 attention 的头，indexer 与池化参数保持复制；Q heads 需整除 `tp_size`；吸收式 MLA 的单份 latent KV bank 保持复制。
TP 内先合并 teacher 的未归一化块概率，再计算 KL。输入、输出的 TP/SP 重排复用公共 DTensor 边界。
CP 与 TP 使用各自的通信组；SP 通过 `sequence_parallel` 开启。

内部 `topk` 表示原始 token 的预算，与模型配置 `index_topk` 对应。
完整块数为 `topk // pool_size`，当前未满块的可见 tail 另行加入。
例如 `topk=4096, pool_size=64` 表示最多 64 个完整块，加至多 63 个 tail token。

## 数据与训练

- 输入支持 `[B,S,H]` 或展平的 `[T,H]`。
- packed 文档连续排列，使用累计结束位置 `actual_seq_len`，或以 0 开头的 `cu_seq_lens`。
  也接受公共 `PackedAttentionRuntime` 的 `cu_seq_lens_q/k`；它们描述同一份全局文档边界。
- 文档内部不插 padding；池化只取各文档的完整块，未满块作为因果 tail 参与主 attention。
  路由张量中的 `-1` 表示未使用的选中项，不是输入 token padding。
- 主 attention 返回输出和 LSE。teacher 依据实际 attention Q/K 与 LSE，把 token 概率汇总到块并停止梯度。
  KL 只训练 indexer；通过公共 `aux_loss_auto_scale` 注入反向，不改变前向 LM loss 数值。
- GLM 稀疏训练配方设置 `sparse_block_teacher: cann`，要求 `SparseFlashMlaSoftmaxL1Norm` 和对应的 metadata 算子。
  Q/K 使用相同的 FP16 或 BF16 类型，头维 512，Q 头数为 1 至 128，KV 头数为 1，LSE 为 FP32。
  每次对全部本地 Q 调用一次稀疏 L1Norm。普通输入使用 BSND，变长或 CP 前缀使用 TND 和文档内索引。
  临时 token 索引和概率的大小与本地 Q 行数及 TopK 的乘积成正比。省略此项时使用 `native`。
- KL 与 CSA2 一样按本地 query 数取均值，通过已有辅助损失机制训练 indexer。
  LM loss、标签及监督 mask 沿用原模型和公共 Trainer，不新增专用处理。

CP 在源 rank 完成 indexer 池化，再与主 attention 的原始 KV／latent bank 合并为一次 AllGather。
跨 rank 的池化块复用 CSA2 的边界交换；B2 和 packed 下按文档边界分配完整块。
尚未实现 Ulysses/混合 CP 或选择性 A2Av。
当前支持零 dropout 的训练路径，不支持 KV cache 和自定义 mask；任意带洞/左 padding 输入不在此接口范围。
完整模型的 packed 接入只覆盖 indexed-attention 文本层，混合循环层、PLE 和多模态分片需分别验证。

## 重计算与前向覆盖

模块族参数 `overlap: true` 可让联合 KV/pooled-bank AG 覆盖主 Q 的 down/up/吸收投影和 index Q/weights，默认关闭。
收集完成后才选块和执行 attention；反向仍复用原 SUM ReduceScatter，不表示新增了反向覆盖。
full 层的 `pool_size=1` 保留同步路径；shared 层可用本层 Q 覆盖本层 KV AG。

需要保存 teacher 时，复用已有 activation checkpoint 配置，无需新增缓存开关：

```yaml
activation_checkpoint:
  mode: full
  full:
    recompute_layer: [0, 1, 2]
    exclude_region:
      save:
        self_attn.indexer.teacher: [0, 2]
```

将 `save` 换成 `swap`，使用框架的跨层 CPU offload/预取；最后一个 swap 组保留在设备。
层号以启动日志为准，多模态模型的全局编号可能包含视觉层。GLM 只选择有 indexer 的 full 层。
缓存仅包含 detached teacher，不保留主 Q/K 或 KL 的预计算梯度；不同层、微批和训练步不共用 teacher。
该配置使用框架默认的 non-reentrant checkpoint 和 RNG 保护；不用于 reentrant teacher 缓存。

## 文件

| 文件 | 作用 |
| --- | --- |
| `kpool_sparse_attention.py` | 投影、attention、KL 接线和输出投影 |
| `kpool_indexer.py` | 模型专用 indexer 投影与池化 |
| `cp_kpool_sparse_attention.py` | CP 的 KV 交换与文档前缀，以及 TP teacher 聚合 |
| `kpool_sparse_attention_family.py` | family 选择和布局契约 |

文档块索引复用 CSA2 的 `DocumentBlockPlan`，紧凑 Q/K 长度复用 `CSATNDPlan`。
无参数的 `indexer.teacher` 生命周期边界复用 `modules/common/pooled_teacher.py`；
teacher 与 KL 的后端实现位于 `components/ops/impl/pooled_indexer_kl.py`；
它们与 CSA2/DSA 共享辅助损失接入方式，但块级 teacher 不等同于 CSA2 的压缩 token teacher。

## 算子与 metadata

GLM 的 `block_sparse_mla.py` 只转换原始 token 路由并选择后端；融合前反向复用已有
`functional/sparse_flash_mla.py`。它与 CSA2 使用同一官方算子加载入口；
CSA2 传滑窗和压缩 KV，GLM 传选中原始 token 的 indices/counts，因此 metadata 的模式字段不同。
packed/CP 复用 `CSATNDPlan` 的独立 Q/K 累计长度；不新增框架外的 metadata 生成规则。

默认替换只匹配 HF 稀疏 attention 类型，保留混合模型中的 recurrent 层。
混合 recurrent＋稀疏模型当前要求 CP1；其跨卡状态传递和 packed reset 尚未实现。
这里的 full/shared 指主干层的离散路由共享，不代表已经实现 MTP 分支共享或原始量化权重加载。

`native` 参考保留源模型的候选范围：QSA 对当前可见块做 TopK，GLM 对整文档块打分并屏蔽未来块。
并列分数的具体块集合仍取决于设备的 TopK 实现；融合后端和 BF16 近边界路由不保证逐项一致。
