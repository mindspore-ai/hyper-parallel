# DSV4.1 GraphCompiler 动态形状训练问题复核

2026-12-29 · [历史问题表](./README.md) · [本次训练配方](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/compile/examples/dsv41_graph/train_demo_graph_muon.yaml) · [模型与数据资源](../../../hyper_parallel/compile/examples/dsv41_graph/assets/README.md)

**最短复现**　八卡 Muon 配方已经设了 `compile.dynamic: true`。保留固定补齐时，4096 长度完成 3 个优化步。保持模型、并行和数据不变，把 `dataloader.collate_fn.pad_to_length` 改成 `false`，第 1 步累积的第 2 个微批中，DP0 的序长从 4094 变为 4096，报 `Graph input shape/stride violates the traced shape guards`。两个微批都是 16 个 Query 块，不能归因于跨块。

**当前规避方式**　Online packing 同时设置 `pad_to_length: true` 和 `emit_token_valid_mask: true`。在序长上限 512 下，八卡原尺寸完成 5/5 步，四卡缩小模型完成 8/8 步。这样可以让文档数、边界和有效 token 数继续变化，但固定了物理序长。单独设置其中一项仍有失败用例。

**统计口径**　共 34 次原生入口训练，覆盖 2、4、8 卡。27 次动态联合图中，10 次跑完，15 次因输入结构或形状变化失败，另有 1 次违反文档对齐约束、1 次遇到分组矩阵乘法捕获限制。另跑 1 次静态联合图和 6 次 Eager 对照。按触发条件归并为 **5 类回放问题**，把 2 类非变长专属限制单列。每次训练只计一次，含定向复现和诊断版本对照，不能据此估计实际训练的失败概率。

## 问题表

表中 S 是打包和行对齐后的序长，L 是 CP 切分后的本地 Query 长度。本轮 micro batch size 为 1，L = S / CP。q 为 `model.config.v41_indexer_query_chunk_size`，默认 256。pad、emit 分别指 `dataloader.collate_fn.pad_to_length` 和 `emit_token_valid_mask`，后者省略时默认关闭。进度按已完成的优化步计。报错摘自相应 rank 的 `stderr.log`，多卡退出时的二次通信异常不单独计数。

「初步根因与修复建议」根据训练日志和对应版本源码推断。建议的代码改动尚未实施或回归验证，已实测的配置及结果见「实测对照」。

| 编号 | 问题与触发阶段 | 变化来自哪里 | 代表配置与输入 | 原始报错与定位 | 初步根因与修复建议 | 规避方式与适用条件 | 实测对照 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DYN-1 | **输入结构变化** | 压缩率 2 下，奇数长度文档补齐后带有效位掩码。整批都是偶数长度时可以没有掩码。两批交替时模型输入键增减。 | 四卡，S 上限 512，seed 42，emit 省略。即便 pad 开启，第二个 DP 组两步均为 S=512。 | `ValueError: model inputs have a different pytree structure than during tracing (keys, nesting, or leaf types changed).` rank 2 第 2 步，L120–137 的实际输入比捕获时少 `kl_token_valid_mask`、`router_token_mask`。[文档对齐](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/models/deepseek_v41/data/text_transform.py#L94-L119) · [掩码生成](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/models/deepseek_v41/data/processor.py#L759-L767) · [结构检查](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/compile/tracer/graph_tracer.py#L844-L853) | 未开启 emit 时，若整批样本都没有掩码，[打包逻辑](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/data/batching/packing.py#L42-L48)会跳过补建，`_auxiliary_masks` 返回空字典。回放时的键集合与捕获时不一致。<br>**建议**　在 DSV4.1 图模式的 Online packing 中默认生成有效位掩码，始终传入两个键。真实 token 即使不参与交叉熵也标为有效，文档和行尾补位均标为无效。 | 开启 emit，固定两个键。若还需变长，见 DYN-2。 | `live_fixed` 和关闭 pad 的 `live_ragged` 均完成 1 步后失败。固定补齐再打开 emit，`live_steady` 完成 8 步。 |
| DYN-2 | **掩码长度变化** | 掩码始终存在，物理序长改变。输入和标签标记了动态序列轴，两个辅助掩码没有同样的标记。图会对未标记的轴使用静态尺寸。 | 八卡 4096，pad 关闭，DP0 的 S 为 4094→4096。四卡 512，emit 开启，DP1 的 S 为 512→510。 | `ValueError: Graph input shape/stride violates the traced shape guards.` 八卡 rank 0 L1016，四卡 rank 2 L122。八卡 S=510→512 时还出现下方的路由报错。[Collator](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/data/batching/build_collate_fn.py#L213-L224) · [Adapter](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/models/deepseek_v41/data/processor.py#L734-L745) · [符号维度](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/compile/tracer/dynamic_shapes.py#L65-L79) | 两个键共用一个掩码。`prepare_graph_inputs` 漏标其动态轴，导致 `live_qemit` 在 TP 切片时要求 `ceil(S / 2) = 86`。S 从 172 增至 300 后，本地长度变为 150。<br>**建议**　CP 切分后，若 `input_ids` 序列轴动态，对共享掩码执行 `mark_dynamic(mask, 1)`。保留本地等长校验，回归时核对 TP 切片后的掩码与路由行数。 | 临时同时开启 pad 和 emit。需要真变长时，建议为两个掩码同步标记序列轴，保留与输入的长度约束，并覆盖 TP 分片。 | `live_full4096` 未完成首步，`live_force` 完成 1 步。八卡 `live_fullmask` 强制输出掩码仍失败，改为固定补齐的 `live_fullctl` 完成 5 步。 |
| DYN-3 | **DSA 跨 Query 块数** | 原生 Indexer 和 KL 按 Query 分块，捕获时循环次数固定。L 改变导致 `ceil(L / q)` 改变。 | 双卡 TP2，seed 115，S 上限 300，缓冲 1。无辅助掩码，S 为 172→300。四卡混合并行，seed 12，S 上限 112，q=104，两个 DP 组分别走 98→112、112→48。 | 本地有分块预检，`live_q` rank 1 L86 报 `ValueError: DSV4.1 DSA query chunks changed from 1 to 2 (query length 172 to 300, query_chunk_size=256).` 四卡 `live_cross` rank 2 L121 报 `changed from 2 to 1`。[分块循环](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/components/ops/impl/dsa/_utils.py#L37-L44) · [调用点](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/components/ops/impl/dsa/indexer.py#L273-L283) | 捕获会展开 `query_chunks` 的 Python 循环。尾块长度可变，Indexer 需要拼接的切片数和 [KL 梯度计算](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/components/ops/impl/dsa/indexer_kl.py#L509-L523)的循环次数已固定。<br>**建议**　在图外把本地块数 `ceil(L / q)` 加入选图条件。缓存未命中时协调相关 rank 重新捕获，保持集合通信顺序一致。尾块仍按实际长度切片。 | 让同一张图内的分块数保持不变。可以固定 S，或在显存允许时增大 `model.config.v41_indexer_query_chunk_size`。 | 两组都在第 2 步失败。仅改 q，双卡 q=512 的 `live_q512` 和四卡 q=256 的 `live_qsame` 均完成 2/2 步，后者的两个 DP 组分别变长和变短。 |
| DYN-4 | **CP 局部压缩对齐变化** | 全局文档边界已按 2 对齐，但 CP2 切开后每份长度从偶数变为奇数，压缩块需要跨 rank 拼接。 | 双卡 TP1、CP2、EP2，seed 27，上限 216，缓冲 1。S 为 112→214，L 为 56→107，均未跨 128 滑窗或 256 分块。 | `live_odd` rank 0 L1023 在 [压缩计划](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/components/modules/attention/compressed_sparse_attention2/cp_compressed_sparse_attention2.py#L483-L504) 生成 `Eq(Mod(s20, 2), 0)`，第 2 步 L1165 报 `Graph input shape/stride violates the traced shape guards`。 | 当 L 能被压缩率 r 整除时，`prepare_compression` 跳过边界交换。L 变为 107 后，原图缺少跨卡压缩块的归属计算与数据交换。<br>**建议**　在 CP 切分前将行长向上补到 `CP × lcm(TP, 各活动压缩率)` 的倍数（本例为 4），检查序长上限并屏蔽补位。若需保留非整块分片，按余数分别捕获并在 CP 组内统一选图。 | 让每个 CP 分片也按压缩率对齐。CP2、压缩率 2 时可固定补齐到 4 的倍数，并稳定输出掩码。 | 同配置 Eager `live_oddE` 完成 2/2。四卡 TP2、CP2 的 `live_even` 自动按 4 对齐至 112→216，L 为 56→108，Graph 完成 2/2。 |
| DYN-5 | **CP 局部序长跨滑窗** | CP 需要从左侧 rank 取回同一文档的历史 token。首批本地长度短于滑窗，下一批超过滑窗，历史区间起点的计算分支改变。 | 四卡 TP2、CP2、EP2，seed 115，上限 300，缓冲 1。S 为 172→300，L 为 86→150，均为偶数且同属一个 Query 块。 | `live_win` rank 0 L993 在 [滑窗跨卡路由](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/distributed/context_parallel/sequence_dispatch.py#L425-L450) 生成等价于 `L <= 127` 的约束，第 2 步 L1165 报 `Graph input shape/stride violates the traced shape guards`。 | 本例 CP2 第二个分片的历史 KV 起点为 `max(0, L − 128 + 1)`。首批取 0，下一批应取 23，导致[跨卡收发区间](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/distributed/context_parallel/sequence_dispatch.py#L101-L120)改变。<br>**建议**　保持滑窗宽度不变，CP 组按 `L ≤ 127` 和 `L > 127` 分别选图，或按固定容量交换再裁掉无效历史。核对每对 rank 的收发量、文档隔离和反向梯度。 | 保持本地长度在滑窗阈值同侧，或固定补齐。调整滑窗会改变模型的注意力范围，仅用于定位。 | `sliding_window=128` 完成 1/2。仅改成 64 的 `live_win64` 完成 2/2。该限制来自 CP 通信路径，不能外推到 CP1。 |
| CFG-1 | **已声明的输入约束，单列** | 关闭逐文档对齐后，整行对齐仍可能在文档内部切开压缩块。 | 四卡，seed 42，上限 512，pad 关闭，`dataset.data_transform.sample_alignment_size=1`。 | `live_align` rank 0 L981 首批即报 `graph-mode DSA compression requires every packed document boundary to be a multiple of 2`，列出 `[215, 445, 473, 503, 511]`。[前置检查](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/models/deepseek_v41/data/processor.py#L722-L732) | 该路径从行首按固定步长分块。文档边界 215 落在压缩块 `[214, 216)` 内，单靠行尾补齐无法阻止该块跨文档。<br>**建议**　构建数据变换时，对需要全局对齐的压缩率取最小公倍数，作为默认的 `sample_alignment_size`。拼接前逐篇补齐，同步更新边界和掩码，保留批次检查。 | 保持示例的逐文档对齐 2。多种压缩率时，按活动压缩率的最小公倍数对齐。 | 此项发生在捕获前，不能用来判定变长回放能力。 |
| OP-1 | **EP 路由数据依赖，单列** | 每个专家收到的 token 数由本批路由决定。显式指定原生分组矩阵乘法时，Python 读取分组边界并判断它是否覆盖所有行，捕获时无法求值。 | 四卡 TP2、EP2，S 固定 512，pad 和 emit 全开，仅设 `ops.grouped_matmul: native`，保留 `use_grouped_gemm: true`。 | rank 0 L1194 报 `GuardOnDataDependentSymNode: Could not guard on data-dependent expression Ne(u7, u2 + u3)`，指向 [grouped_matmul.py 第 81 行](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/components/ops/impl/grouped_matmul.py#L75-L86)。符号编号可能变化。 | `group_list.tolist()` 将专家分组终点转为依赖运行时数据的符号。Python 在校验最后一个终点时就需要具体值，固定 S 也无法预知各专家的分配。<br>**建议**　捕获前检查后端能力，为不兼容配置提示本机可用的 `torch_npu` 后端。若要支持 native，封装直接接收分组张量的图算子，由输入形状推导输出，保留边界校验并覆盖空专家的反向传播。 | 在本机保留默认 `torch_npu` 后端。该问题出现在首次捕获时，不需要改变输入长度。 | `live_gmm` 与 `live_gmmS` 分别开启、关闭 dynamic，均 0/2。原生后端 Eager `live_gmmE` 完成 2/2。默认后端 `live_steady` 完成 8/8。 |

### 同一次回放会在不同 rank 报不同错误

八卡、上限 512、pad 关闭时，DP0 的两个微批是 510→512。两次运行（`live_full`、`live_fullmask`）均在 rank 0 遇到形状校验失败，rank 1 在图内报以下错误（L136–138）。

```text
RuntimeError: scatter_add:... NPU function error: call aclnnScatterAdd failed, error code is 161002
AclNN_Parameter_Error(EZ1001): Expect index shape [1536] should be smaller than src shape [1530] in each dimension.
```

对应 [TP 掩码切片](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/components/modules/moe/moe_utils.py#L43-L49) 和 [路由计数](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/components/modules/moe/router.py#L263-L272)，512 / 2 × 6 = 1536，510 / 2 × 6 = 1530。尺寸与新旧两次的本地路由条数吻合，按 DYN-2 的伴随现象记录。未强制输出掩码的 `live_full` 还在 rank 4、5 同时触发 DYN-1。

### 单变量对照

- **辅助掩码**　双卡 TP2、EP1、q=512，用相同的两批数据，S 为 172→300。`live_q512` 两批均无掩码，变长成功。仅打开 emit 的 `live_qemit` 在 rank 0 L975 的 `local_router_metadata` 生成 `Eq(((s37 + 1)//2), 86)`，L1075 回放失败。纯 FSDP2 的 `live_pure` 在 512→510 时也失败，`live_purectl` 固定补齐后完成 5/5。关闭 emit 不能保证所有批次都不带掩码，也不能替代对真实 padding 的处理。
- **分块与滑窗**　CP1 的 `live_q512` 在 172→300 时跨过 256，因 q 已改为 512，分块数仍为 1。CP2 下相同的全局序长变为本地 86→150，这时默认 q=256 没有跨块，仍会遇到 DYN-5。诊断时要同时记录 CP 本地长度、滑窗宽度和分块数。
- **跨分块**　双卡 `live_qE` 和 `live_q512` 的前两步全局 loss 为 11.8926、12.0778，grad norm 为 14.8236、12.8188，按日志精度一致。相同的 172→300 也能用 `live_qqfix` 固定补齐到 300 跑完。CP2 的 `live_qcp` 和 `live_even` 同为 L=56→108，仅将 q 从 256 改成 64 就会在第 2 步失败。rank 0 L1049 记录了 Query 循环的上限 64，L1168 是通用形状错误。
- **CP2 下的掩码**　四卡、seed 42、上限 512、缓冲 1、emit 开启。`live_cp_mask` 在 S=348→352、L=174→176 时回放失败，此处长度都处于滑窗同侧且压缩块对齐。固定补齐的 `live_cp_fix` 完成 4/4。
- **训练结果核对**　对应 `live_ragged` 的 Eager `live_plainE` 完成 5/5。固定补齐且开启 emit 的 `live_steady` 和 `live_stableE` 各跑 8 步，逐步全局 loss 和 grad norm 在打印精度内一致，末步为 11.6102 和 7.70044。四卡的 `live_qsame` 与 `live_crossE` 在两个 DP 组序长分别增加和减少时也都完成 2 步，日志中的 loss、grad norm 逐步一致。共核对 68 个已完成优化步的监督 token 总数，与数据重建结果一致。

## 复现条件

训练代码以 [upstream/master 的 bbf2dee1](https://github.com/mindspore-ai/hyper-parallel/commit/bbf2dee1493a2f099815260f0f328d1db8523fc5) 为基准。主测为本地 rebase 后的 `a49be6c5`，多了一个 CP1 分块数诊断提交和配套单测。`live_under` 用干净的 `bbf2dee1` 独立复跑 172→300，rank 0 L981 记录 [query_chunks](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/components/ops/impl/dsa/_utils.py#L37-L44) 的长度上限 256，L1068 报通用 shape guard。**上游没有本地的分块数专用报错**。本文提交到 `run_dsv41` 供查阅，复跑请用上面的训练版本。

- Ascend 910，Python 3.12，PyTorch `2.14.0+cpu`，torch_npu `2.14.0.post1`，CANN `9.3.0`。每次训练前加载 `/data/cann/set_env.sh`，使用 HCCL、BF16、Muon、4 层、全重计算、联合图、在线文本 packing，保留压缩率 2、原生 DSA、Indexer KL、Top‑6 路由和随机初始化。
- [WikiText-2 Raw](../../../hyper_parallel/compile/examples/dsv41_graph/assets/README.md) 训练集按原顺序去掉空白行，保留原文，每行写入 `json.dumps(row, ensure_ascii=False)` 和换行。23,767 行，JSONL 的 SHA-256 为 `aba6de4e71b2acd316225e91837d3bf24fe8dda2375e50bdd150a2881766aaa6`。使用配套的 V4.1 Flash tokenizer、`sampler_type: cyclic`、`data_sharding: false`。换数据或种子后，首次触发的步数可能改变。
- 八卡沿用示例的 hidden size 5120、96 专家、FSDP4、EDP4、TP2/SP、EP2、CP1、全局批量 8，每步累积两个微批。四卡和双卡仅用于缩小复现，保留 4 层和 DSA 结构。除单独列出的变动外，seed 为 42，`min_buffered_samples: 200`，`sample_alignment_size: 2`，滑窗 128，Query 块长 q=256。
- 表中的长度、文档边界和掩码存在性用相同配置、种子和 DP 分片单独迭代原生 TokenBatchLoader 重建，再用成功步的监督 token 总数和报错中的尺寸核对。所有入表故障均用原生训练入口复现。测试窗口只验证训练能否持续到指定步数，不作长稳、全量梯度精度、性能或断点恢复结论。

<details>
<summary>从示例 YAML 复跑</summary>

把 tokenizer、Engram、WikiText 和缓存路径改为本地路径。八卡模型沿用示例生成的 Engram 文件。缩小模型使用下列 `model.config` 覆盖值，其他模型字段保留。小模型的 Engram 用 [资产工具](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/models/deepseek_v41/engram_assets.py) 从 `text_config.engram_head_dim=32` 的配置副本生成，参数为 `--bucket-base 64 --parameter-divisor 4 --table-pad-multiple 2`，生成后的 head_dim 为 8。

```yaml
model:
  config:
    hidden_size: 1280
    num_attention_heads: 16
    q_lora_rank: 320
    o_lora_rank: 256
    o_groups: 2
    moe_intermediate_size: 576
    n_routed_experts: 8
    index_n_heads: 8
    v41_engram_head_dim: 8
training:
  enable_full_determinism: true
```

缩小模型中，N 为卡数，TP、EP、CP 取表中配置。设 `accelerator.sequence_parallel` 为 TP > 1，`fsdp_config.dp_shard_size=N/TP`，`fsdp_config.edp_shard_size=N/EP`，`training.global_batch_size=N/(TP×CP)`。这样每步只有一个微批。四卡默认 TP2、EP2、CP1。双卡 TP2 的用例为 EP1、CP1，双卡 CP2 的用例为 TP1、EP2。纯 FSDP 双卡均为 1。Eager 对照关闭 `compile.enabled`、`use_joint_graph` 和 `dynamic`。

按表调整 `dataset.data_config.max_seq_len`、`training.seed`、`dataloader.min_buffered_samples` 和 `dataloader.collate_fn`。DYN-3 至 DYN-5 的主复现均设缓冲 1、pad 关闭、emit 省略，跑 2 步。命令在训练仓库根目录执行，提前选好空闲设备并设置 `N`、`CFG`、`LOG`。

```bash
source /data/cann/set_env.sh
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HCCL_OP_EXPANSION_MODE=HOST HCCL_DETERMINISTIC=true HCCL_NPU_SOCKET_PORT_RANGE=auto
python -m torch.distributed.run --standalone --nproc_per_node="$N" \
  --log-dir "$LOG" --redirects 3 --module examples.training_demo.train_text "$CFG"
```

用 `TORCH_LOGS=dynamic` 可以额外打印符号约束。先查各 rank 的第一条 `ValueError` 或算子错误，再对照最后完成的 `Training:` 行。默认只有最后一个 rank 打印全局训练进度。

</details>

<details>
<summary>34 次训练明细与日志定位</summary>

D 表示动态联合图，S 表示静态联合图，E 表示 Eager。pad/emit 的 1 表示开启，0 表示关闭或采用默认关闭值。失败记录给出一条代表性错误，成功记录给出末步全局 loss。r 为 rank，L 为该 rank 的 stderr.log 行号。除表内注明的 `live_align`、`live_gmm*` 和 `live_under` 外，其他变动按下列列值和上面的缩小配方确定。

```text
用例              卡  模式  TP/EP/CP  seed  S上限  缓冲   pad/emit   q   窗口  完成/计划  证据
base              8    D     2/2/1     42   4096   200     1/0    256   128     3/3     r7 L85 loss=11.5691
live_align        4    D     2/2/1     42    512   200     0/0    256   128     0/5     r0 L981 对齐
live_cp_fix       4    D     2/2/2     42    512     1     1/1    256   128     4/4     r3 L89 loss=11.8576
live_cp_mask      4    D     2/2/2     42    512     1     0/1    256   128     1/4     r0 L1038 形状
live_cross        4    D     2/2/1     12    112     1     0/0    104   128     1/2     r0 L1036 分块
live_crossE       4    E     2/2/1     12    112     1     0/0    104   128     2/2     r3 L91 loss=11.9722
live_even         4    D     2/2/2     27    216     1     0/0    256   128     2/2     r3 L87 loss=12.0129
live_fixed        4    D     2/2/1     42    512   200     1/0    256   128     1/5     r2 L120 结构
live_force        4    D     2/2/1     42    512   200     0/1    256   128     1/5     r2 L122 形状
live_full         8    D     2/2/1     42    512   200     0/0    256   128     0/5     r0 L1016 形状
live_full4096     8    D     2/2/1     42   4096   200     0/0    256   128     0/5     r0 L1016 形状
live_fullctl      8    D     2/2/1     42    512   200     1/1    256   128     5/5     r7 L87 loss=11.4097
live_fullmask     8    D     2/2/1     42    512   200     0/1    256   128     0/5     r0 L1016 形状
live_gmm          4    D     2/2/1     42    512   200     1/1    256   128     0/2     r0 L1194 GMM
live_gmmE         4    E     2/2/1     42    512   200     1/1    256   128     2/2     r3 L91 loss=11.9121
live_gmmS         4    S     2/2/1     42    512   200     1/1    256   128     0/2     r0 L1194 GMM
live_odd          2    D     1/2/2     27    216     1     0/0    256   128     1/2     r0 L1165 形状
live_oddE         2    E     1/2/2     27    216     1     0/0    256   128     2/2     r1 L79 loss=12.074
live_plainE       4    E     2/2/1     42    512   200     0/0    256   128     5/5     r3 L94 loss=11.7908
live_pure         2    D     1/1/1     42    512   200     0/1    256   128     1/5     r1 L92 形状
live_purectl      2    D     1/1/1     42    512   200     1/1    256   128     5/5     r1 L55 loss=11.7405
live_q            2    D     2/1/1    115    300     1     0/0    256   128     1/2     r0 L997 分块
live_q512         2    D     2/1/1    115    300     1     0/0    512   128     2/2     r1 L47 loss=12.0778
live_qE           2    E     2/1/1    115    300     1     0/0    256   128     2/2     r1 L60 loss=12.0778
live_qcp          4    D     2/2/2     27    216     1     0/0     64   128     1/2     r0 L1168 形状
live_qemit        2    D     2/1/1    115    300     1     0/1    512   128     1/2     r0 L1075 形状
live_qqfix        2    D     2/1/1    115    300     1     1/0    256   128     2/2     r1 L47 loss=12.0785
live_qsame        4    D     2/2/1     12    112     1     0/0    256   128     2/2     r3 L83 loss=11.9722
live_ragged       4    D     2/2/1     42    512   200     0/0    256   128     1/5     r2 L120 结构
live_stableE      4    E     2/2/1     42    512   200     1/1    256   128     8/8     r3 L97 loss=11.6102
live_steady       4    D     2/2/1     42    512   200     1/1    256   128     8/8     r3 L89 loss=11.6102
live_under        2    D     2/1/1    115    300     1     0/0    256   128     1/2     r0 L1068 形状
live_win          4    D     2/2/2    115    300     1     0/0    256   128     1/2     r0 L1165 形状
live_win64        4    D     2/2/2    115    300     1     0/0    256    64     2/2     r3 L87 loss=11.8303
```

</details>
