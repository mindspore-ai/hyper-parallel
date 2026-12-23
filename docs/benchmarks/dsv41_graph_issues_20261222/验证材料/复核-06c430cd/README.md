# DSV4.1 八卡复核 · 2026-12-23

[主表](../../README.md) · [数值汇总](./results.json) · [升级前的记录](../当前代码复核.md)

## 结论与版本

- 新环境中，原生 MoE 反向能处理这组符号长度。同一组变长输入在两版代码上的图训练都调用了 `npu.npu_moe_token_permute_grad_v2.default`。两版代码均没有自定义的符号反向，也没有在实验中替换算子。
- [#2079 合入点](https://github.com/mindspore-ai/hyper-parallel/commit/a4e778dc21143d81ebaa2e9a8b5df7a6b4ad1df0) 完成了第一步，第二批变长后回放失败。只增加 [06c430cd 的 DSA 改动](https://github.com/honghaowang25/hyper-parallel/commit/06c430cde245eec72bae41c83b10793baf444fb5)，相同三批均能完成。两端第一步以及已配对的第二批输入完全相同。
- 默认 Python 3.12.10、PyTorch `2.14.0+cpu`、torch_npu [`2.14.0.post1`](https://github.com/Ascend/pytorch/commit/993a2810f7b766a4ce74f125c6dc9beaf636cf32)、CANN `9.3.0`。每个进程都记录了加载版本。PyTorch 和 torch_npu 同时升级，结论限于这个版本组合。

## 八卡训练

四层 DSV4.1，8 个路由专家，BF16，Muon，学习率 0.0001，seed 42，确定性训练，全量激活重算。默认 FSDP4、TP2、SP 开启、EP2、CP1、PP1，全局 batch 4，micro batch 1。每组对照使用相同的 WikiText 数据和训练超参，分别运行 Eager 和联合图。除注明的变体外，隐藏维度 1280，16 个注意力头，Indexer 8 头，`index_topk=512`，分层压缩率 `[0,0,2,2]`，第 2 层提供共享 KV 和索引，KL 系数 0.001。DSA 的 Indexer、KL 和稀疏注意力使用 `native`。除静态对照外，联合图启用 `dynamic: true`，使用生产者标记。旧 YAML 中的 `dynamic_arg_dims` 已移除。

下表列出 Eager 完成步数与 Graph 成功配对的步数。梯度栏为裁剪前、裁剪后差异数，参数栏为每步更新后差异总数。未完成的步骤不参与精度统计。每个 rank 的输入尺寸、捕获次数、比对数量和指标见 [results.json](./results.json)。

| 记录 | 场景 | Eager 步数 | Graph 步数 | 梯度差异（前 / 后） | 参数差异 | 最大 ΔLoss / ΔNorm |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `variable/parent` | 合入点，上限 512，变长 | 3 | 1 | 0 / 0 | 0 | 0 / 0 |
| `variable` | DSA 修复，上限 512，变长 | 3 | 3 | 0 / 0 | 0 | 0 / 0 |
| `fixed` | Online，固定 512 | 3 | 3 | 0 / 0 | 0 | 0 / 0 |
| `indexed` | Indexed 4096，隐藏维度 1280 | 3 | 3 | 0 / 0 | 0 | 0 / 0 |
| `wide` | Indexed 4096，隐藏维度 5120 | 10 | 10 | 0 / 0 | 0 | 0 / 0 |
| `klzero` | Indexed 128，KL 为 0 | 3 | 3 | 96 / 96 | 0 | 0 / 0 |
| `edge` | 受控变长，含跨块 | 7 | 6 | 0 / 0 | 0 | 0 / 0 |
| `strided` | 裁剪后保留原步长 | 3 | 1 | 0 / 0 | 0 | 0 / 0 |
| `unmarked` | 未标记序列轴 | 3 | 1 | 0 / 0 | 0 | 0 / 0 |
| `cpdyn` | CP2，Online 变长 | 3 | 0 | — | — | — |
| `cpinit` | CP2，静态，Indexed 原边界 | 3 | 0 | — | — | — |
| `cpfix` | CP2，静态，单文档 | 3 | 3 | 0 / 0 | 0 | 0 / 0 |
| `normal` | CP2，开启 dynamic，Indexed 原边界 | 3 | 0 | — | — | — |
| `cp12` | CP2，静态，单文档，分片 1/2 | 3 | 0 | — | — | — |

### MOE-1 与输入标记

Online 采用真实打包，长度上限 512，变长组 `pad_to_length: false`、`min_buffered_samples: 8`。下表是训练入口实际看到的张量长度。每个 rank 捕获一次，图中包含 8 个原生 Token Permute 节点和 4 个原生 grad_v2 节点。固定补齐对照设置 `pad_to_length: true`、`min_buffered_samples: 32`，三次均为 512。

| rank | 第 1 步 | 第 2 步 | 第 3 步 |
| --- | ---: | ---: | ---: |
| 0、1 | 502 | 500 | 508 |
| 2、3 | 494 | 432 | 422 |
| 4、5 | 506 | 472 | 488 |
| 6、7 | 492 | 490 | 504 |

八个 rank 上，`input_ids`、`position_ids`、模型 `labels`、`shift_labels` 和损失侧标签在变长组均标记序列轴。三步共 144 份输入签名（含文档边界）、848 份初始参数签名、裁剪前后各 2448 份梯度签名、2544 份更新后参数签名，两端差异均为零。对照 [原生算子入口](https://github.com/honghaowang25/hyper-parallel/blob/06c430cde245eec72bae41c83b10793baf444fb5/hyper_parallel/components/ops/impl/moe_token_permute.py#L90-L103) 与 [模型标记逻辑](https://github.com/honghaowang25/hyper-parallel/blob/06c430cde245eec72bae41c83b10793baf444fb5/hyper_parallel/models/deepseek_v41/data/processor.py#L732-L744)。

### GRAD-1

Indexed 128，`v41_indexer_loss_coeff: 0`，Muon 动量 0.95，Muon 和 AdamW 权重衰减均设为 0.01，未开启 FP32 主权重。每个 rank 在 `model.layers.2.self_attn.indexer` 下的 `q_b_proj.weight`、`weights_proj.weight`、`wk.weight`、`k_norm.weight` 有差异。Eager 对应项非零元素数为 0，图侧梯度为 `None`。

每个阶段共 4 × 8 × 3 = 96 处，裁剪前后共 192 处，均来自上述参数。三步的 Loss、Grad Norm 和更新后参数仍一致。该实验从头训练，未验证恢复非零优化器状态或更长训练时的更新行为。

### PREC-1 和 SHAPE-6

使用 Indexed WikiText，固定长度 4096。隐藏维度 1280 的三步组在 rank 0 的压缩块数是 2033 → 2039 → 2039。同样长度再按历史宽度做十步，隐藏维度 5120、注意力 64 头、Indexer 32 头、Engram 头维 32，保留 4 层、8 个路由专家。两组均使用当前模型入口和内置块标记。

十步组 80 个 rank × step 对中，初始参数 848 份、输入 480 份、裁剪前后各 8160 份梯度和更新后 8480 份参数完全匹配。第十步两端 Loss 为 9.7113399506，Grad Norm 为 7.7089991570。历史 [P076 和 Q076](../PREC-1.md) 的模型入口、配置和版本有差异。新记录验证当前实现的两端一致性，不用于反推旧版 P076 偏差的成因。

### 动态边界与负对照

从真实 Indexed 输入裁剪出指定长度，按单文档设置边界。除特别注明外，显式按连续格式复制并标记输入及独立标签的序列轴。这里使用控制输入来隔离长度、步长和标记，不能把这些长度当作 Online 自然采样的结果。

| 记录 | 条件 | 八卡现象 |
| --- | --- | --- |
| `edge` | 滑窗 64，序长 128 → 96 → 112 → 64 → 80 → 256 → 272 | Eager 7/7。图前六步逐卡一致，包含跨窗。最后一步从一个 Query 块变为两个，触发 `traced shape guards` |
| `strided` | 同样的滑窗，普通克隆，128 → 96 | 两次输入步长都是 (128, 1)，第二步失败。连续格式在第二步为 (96, 1) |
| `unmarked` | 连续克隆，未标记 token 轴，128 → 96 | 第二步失败。文档压缩块轴上的标记不足以允许总长变化 |
| `tiny` | 压缩率 8，首步长度 4 | Eager 在反向报 `aclnnRmsNormGrad` 的 dy 元素数为 0，未继续运行图模式。CPU 的回放约束另见下表 |

### CP2

保持 TP2、SP、EP2，全局 batch 改为 2。CP 组的记录长度为本地长度。这里使用八卡组合，历史两卡用例的分片拓扑不同。

- `cpdyn` 使用 Online 变长和 DP/EDP 分片 4/4。Eager 三步通过。联合图首步在 [`_attention_routes`](https://github.com/honghaowang25/hyper-parallel/blob/06c430cde245eec72bae41c83b10793baf444fb5/hyper_parallel/components/modules/attention/compressed_sparse_attention2/cp_compressed_sparse_attention2.py#L584) 调用 `sliding_window_route` 时对符号长度求哈希，报 `TypeError: unhashable type: non-nested SymInt`。
- `cpinit` 使用 Indexed 128，DP/EDP 分片 2/4，关闭动态标记。Eager 完成三步。静态图遇到文档边界 25、115 无法被 2 整除，在参数检查前就退出了。
- `cpfix` 保持静态配置，双方都把元数据设为单文档 `[0,128]`，保留各 CP rank 的本地起点和长度，排除边界对齐干扰。八个 rank 的 848 份初始参数均相同，三步梯度、指标和权重也一致。
- `normal` 复用 `cpinit` 的 Eager 基准，在图侧启用 `dynamic: true`，仍被同样的奇数边界拦截。当前 [模型输入处理](https://github.com/honghaowang25/hyper-parallel/blob/06c430cde245eec72bae41c83b10793baf444fb5/hyper_parallel/models/deepseek_v41/data/processor.py#L667-L681) 只对 CP1 的受支持路径开启不对齐文档块处理。CP2 仍需按压缩率对齐文档边界，只有总长对齐不够。
- `cp12` 沿用单文档静态配置，将 `dp_shard_size` 和 `edp_shard_size` 改为原表的 1 和 2。Eager 完成三步。图侧捕获成功，第一批 48 份输入签名全部一致，但初始参数有 **484/848** 份内容不同，形状和 dtype 相同。按 rank 0 至 7 依次为 60、61、60、61、60、61、60、61 份。观测脚本在首次更新前以 `Initial weights differ` 主动终止。2/4 与 1/2 对照的图侧首批输入也逐卡相同。实验确认了差异与分片组合有关，尚未定位到具体初始化或分片实现。

### 配置与环境

单独跑八卡 Eager 的启动或首步，确认这些问题发生在联合图之前。四项均能复现。使用匹配的 Engram 资产、有效的训练步数配置和 native 算子的对照能训练。

| 记录 | 改动 | 首个错误 |
| --- | --- | --- |
| F01 | 模型头维 8，使用头维 32 的 Engram 资产 | 资产与模型类型及 `v41_engram_head_dim` 不匹配 |
| F02 | Online 仅给 `train_iters` | 缺少 `training.epochs` 和 `training.max_steps` |
| F03 | `ops.dsa_indexer_kl: cann` | 融合 KL 要求 BF16、D=128、普通 TopK512、文档分段且没有 TP 归约，当前组合不满足 |
| F04 | `ops.deepseek_sparse_attention: cann` | Sparse Flash MLA 对 BF16 NPU 输入、文档分段和普通 TopK 的联合检查失败 |

ENV-1 的 `hcclCommInitRootInfoConfig` 启动错误本轮未出现。多次顺利初始化不能排除偶发故障。

## CPU 单层对照

基于 [TestGraphAttentionReplay](https://github.com/honghaowang25/hyper-parallel/blob/06c430cde245eec72bae41c83b10793baf444fb5/tests/ut/components/modules/test_document_layout.py#L290-L355) 使用同一套输入分别加载两版代码。窗口 64，TopK 8，KL 系数 0.001，默认压缩率 2。通过要求只捕获一次，Loss、裁剪前后梯度、Grad Norm 和更新后权重按零容差比对。所有失败项都触发形状或步长约束。该单层入口会把缺失梯度补零，因此 GRAD-1 单独依据八卡数据判定。

| 项目 | 变化 | a4e778dc | 06c430cd |
| --- | --- | --- | --- |
| SHAPE-1 | 128 → 96 → 112 | 失败 | 通过 |
| SHAPE-2 | 64 → 80 → 48 → 64，内部边界依次为无、17、19、15 | 失败 | 通过 |
| SHAPE-3 同为两块 | 288 → 304 → 512 | 失败 | 通过 |
| SHAPE-3 一块变两块 | 256 → 272 | 失败 | 失败 |
| SHAPE-6 | 长度 64，边界无 → 15 → 无，块数 32 → 31 → 32 | 通过 | 通过 |
| SHAPE-7 | 序列轴未标记，64 → 80 → 64 | 失败 | 失败 |
| CHECK-1 | 压缩率 8，4 → 64 → 5 | 失败 | 失败 |
| CHECK-1 固定长度 | 压缩率 8，长度 4，边界无 → 2 → 无 | 通过 | 通过 |

SHAPE-4 另在 `06c430cd` 上比较裁剪后的输入。将形状 `[1,128,16]` 裁到 96 后，普通 `clone()` 保留首维步长 2048，回放失败。以 `memory_format=torch.contiguous_format` 克隆时，步长变为 1536，128 → 96 → 112 均通过。本轮另外运行的 45 项单元测试均通过。

## 数据口径

- Eager 在训练开始时记录初始参数，图模式在编译后、首次更新前记录。逐 rank、逐阶段比较参数名集合及每个张量的形状、dtype 和内容 SHA-256。只有核实图侧额外的 FSDP 补齐部分全为零后才去掉补齐。缺失梯度与零张量分开统计。
- `compared` 和 `differences` 按阶段累计。输入包括文档边界。每个 `metrics` 表示一张卡一步的 Loss 和 Grad Norm 对。数值数组 `rank0_metrics` 依次为 Eager Loss、Graph Loss、Eager Grad Norm、Graph Grad Norm。最大绝对差覆盖所有成功配对的 rank 和步骤。
- `input_lengths_by_rank` 为实际取到的图侧批次，可能含触发异常的那一步。`paired_steps_by_rank` 只计完成更新的配对步骤。失败项中计数为零或缺少记录不能视作通过。`blocks_by_rank` 只收录能从输出完整读出所有步块数的 rank，部分并发输出交错的记录已略去。`version_checks` 是 Eager 和图模式各自记录到的版本校验次数。只保留脱敏汇总，历史原始对照仍见主表。
