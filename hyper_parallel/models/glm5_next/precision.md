# GLM-5.3-Flash 精度验证方案

目标是分开验证实现差异、参数分片、序列与专家通信。所有正式对照均使用
[config_precision.json](recipes/config_precision.json)。下文记录逐步 loss 验收结果与独立模块检查。

## 裁剪模型

保留两个完整的「三层 KDA 加一层 KPool」周期。第 0 至 2 层使用稠密 MLP，
第 3 至 7 层使用 MoE。开启 MTP 时第 8 层是独立 KPool 和 MoE，复用词嵌入和输出头。
主干维度 512，KDA 为 4 头 × 128，卷积宽度 4，CP2 时每卡 2 头。
保留 NoPE、KV rank 512、mHC 四流和 20 次 Sinkhorn。路由采用 16 选 4，EP2 时每卡 8 个专家。
冻结单层视觉塔，保留 154880 词表及特殊 token，使同一份 indexed 文本能在各组复用。
根据 meta 模型逐参数计数，关闭和开启 MTP 分别为 213,747,912 和 223,199,304 个参数。

正式序列长 1024，池化宽度 4，index_topk 为 256 个原始 token，即选择最多 64 个完整块。
每行有 256 个块，能触发真正的稀疏选择，CP2 的切点为 512。
先用 32 token 排除基础错误，再用 1024 token 覆盖路由；短序列不验证裁剪后的 top-k。
上设备前检查当前 CANN 对头数、维度和选块数的支持。若需调整形状，更新版本并重跑整组基线。

## 对照矩阵

统一 TP1、PP1、单卡微批量 1、全局批量 4。EP 复用现有 rank，不额外乘到卡数上。
表中的 FSDP 和 EDP 分别对应 `dp_shard_size` 和 `edp_shard_size`。

| 组 | 模型和卡数 | FSDP | CP | EP | EDP | 数据并行份数 | 每步累积 | MTP / KL 系数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A | Transformers 单卡 | 1 | 1 | 1 | 1 | 1 | 4 | 0 / 0 |
| B | HyperParallel 单卡 | 1 | 1 | 1 | 1 | 1 | 4 | 0 / 0 |
| C | HyperParallel 单卡 | 1 | 1 | 1 | 1 | 1 | 4 | 0.1 / 0.01 |
| D | HyperParallel 四卡 FSDP | 4 | 1 | 1 | 4 | 4 | 1 | 0.1 / 0.01 |
| E | HyperParallel 四卡复合并行 | 4 | 2 | 2 | 2 | 2 | 2 | 0.1 / 0.01 |

1. **A 对 B**。用 HF 原生类和 HP 同名类。从同一配置构造，严格加载同一份 HF 权重。
   两端使用 eager 注意力、关闭缓存和重算。A 保留原生 HF 专家，B 使用模型内置的 GroupedExperts。
   B 明确设定 `kpool_layout=expanded`。B 关闭 MTP、KL，额外层数必须为零。
   比较 logits、逐 token CE、各层输出、梯度和更新。先 FP32，再做 BF16。
2. **C 对 D**。独立生成一份含 MTP 的初始权重，主干复用 A 的权重。先在单卡分别打开 MTP、KL、
   二者同时打开，核对手算目标和梯度。C 至 E 统一使用 `kpool_layout=absorbed`，固定算子、GroupedExperts、精度策略和重算设置。
   只引入 FSDP，按参数原名还原分片，检查梯度缩放、裁剪和 AdamW 更新。
3. **D 对 E**。复用 D 的初始状态和全局样本序列。检查 CP 分界的两个未来位置、全局选块、
   Ulysses 头交换和 EP 专家顺序。先按 CP 拼接序列，再按专家编号合并，不重复计数副本。
   若不一致，在 D 和 E 之间加入 CP2/EP1/EDP4、CP1/EP2/EDP2 两个四卡对照定位。

C 至 E 也运行关闭两项辅助目标的短对照，便于把通信差异和辅助梯度差异分开。
从参考算子切换到融合算子时，在同一拓扑上单独对照每次切换，避免把后端变化混入并行对照。

## 执行与证据

1. 固定代码版本、Transformers 版本、PyTorch、驱动和算子包。记录权重、配置、tokenizer 和数据文件的 SHA256。
   用 seed 42 在 CPU 上一次性初始化 FP32 权重并保存，检查权重文件实际加载覆盖率。
   各拓扑从同一文件加载，禁止各 rank 分别随机初始化代替权重对齐。
2. 从[训练配方](recipes/train_sparse_offline.yaml)生成各组配置，分别指定裁剪 JSON、真实 tokenizer 目录和数据前缀。
   模型用 `from_pretrained` 读取含配置和初始权重的本地目录，确保加载后主干与 MTP 开关符合分组。
   训练超参统一 AdamW、FP32 主权重、学习率 1e-5、零预热、权重衰减 0.01、裁剪阈值 1.0，
   关闭 dropout，开启确定性。BF16 阶段保留 FP32 梯度规约、mHC 系数及遗忘门衰减参数。
   先关重算，再对照单层与全层重算。将示例的 `training.train_iters` 从 3 分别改为 100 和 500。
3. 固化 2000 条样本的顺序，每行 1025 个 token。输入为前 1024 个，已移位标签为后 1024 个。
   A、B 显式传入相同 `labels` 和 `shift_labels`，防止重复移位。
   C 至 E 走 `Glm5NextBatch`，位置 511 的 MTP 输入是 token 512，目标是 token 513。
   每行 LM 和 MTP 的有效计数应为 1024 和 1023。只在全行尾部屏蔽缺失的第二个目标。
   每步对齐样本 ID、原始 token、两种标签、掩码和有效计数的全局哈希。
4. 先按[模块检查说明](../../../examples/training_demo/glm5_next/README.md)运行结构与模块对照。
   用 `torchrun --nproc-per-node=4 scripts/train_lm.py <配置文件>` 启动 D、E，单卡 HP 用一个进程。
   每组使用独立输出目录和端口。核实实际 rank、mesh、FSDP 单元、6 个 GroupedExperts、3 个 KPool 和 6 个 KDA。
5. 每个 optimizer step 记录按有效 token 聚合的 LM、未加权 MTP、总 loss、裁剪前全局 FP32 grad norm、
   学习率和每个专家接收的 token 数。总 loss 为 LM + 0.1 × MTP。KL 通过反向注入，另采集各层 KL
   和 indexer 梯度，不能从总 loss 推断 KL 是否生效。比较 embedding、KDA 卷积、KV 投影、router、
   专家、MTP eh_proj、LM head 的梯度和更新，精确记录首个偏离的层、步和 rank。

## 本次验收标准

各组先跑 100 步，预检通过后从同一初始状态跑 500 步。两个窗口均从第 1 步开始。
按每个 optimizer step 的总 loss 比较，左侧为基线。整个窗口满足以下任一条件即通过。

- 最大绝对误差 < 0.01。
- 最大相对误差 < 1%，每步相对误差为绝对误差除以 max(基线绝对值, 1e-12)。

逐步检查 loss 和梯度范数有限、数据一致。以下检查独立报告。

- 首步单独检查。FP32 小模型建议 logits 最大绝对差 ≤ 1e-5、全局梯度相对 L2 ≤ 1e-4，
  用于发现移位或分片错误。BF16 模块按验证清单的逐元素和相对 L2 规则检查，独立报告。
  不用长期平均误差掩盖非有限值、漏梯度、错误选路或首步失配。
- 同配置同种子重复两次验证确定性。第 500 步保存模型、优化器、调度器、RNG 和数据游标，
  恢复后对齐第 501 至 1000 步。任何缺失证据标记为未验证。

## GroupedExperts 逐步 loss 实测

Ascend 910B3，CANN 8.5.0，Torch 和 torch_npu 2.9，Transformers 5.24.1。
使用上述裁剪模型、eager/native 注意力、关闭重算，HP 模型直接使用 GroupedExperts 和融合 token unpermute。
Router 保留 FP32 选路，GLM 在融合还原前将路由权重转换为专家输出的 BF16。
预检和正式窗口分别从同一份初始权重启动。

| 对照 | 100 步最大绝对差 | 100 步最大相对差 | 500 步最大绝对差 | 500 步最大相对差 | 500 步峰值位置 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A/B | 0.002393 | 0.02018% | 0.003071 | 0.03704% | 371 |
| C/D | 0.002355 | 0.01791% | 0.004142 | 0.04500% | 454 |
| D/E | 0.001911 | 0.01455% | 0.002765 | 0.03051% | 442 |

三组两个窗口内均无超限步，所有 rank 的首步已采集参数梯度范数、逐步全局梯度范数均有限。
C、D、E 的首步全局梯度范数分别为 2.910625、2.910625、2.910622。
五组均保存第 500 步检查点，未做恢复验收。未覆盖全尺寸模型、融合注意力、重算及逐元素梯度等价性。

将仓库 docs 下的 Markdown 按路径排序并分词，每篇追加 EOS。341210 个源 token 循环拼接至
4200000 个 token，按 4096 个 token 写入 indexed 数据。每组 500 步消耗 2048000 个 LM token。
B 的首尾 50 步均值从 11.7780 降至 8.2782，E 的总 loss 从 12.9725 降至 9.1565。
语料重复使用，未运行独立验证集，结果仅用于比较训练实现。

## 已完成的局部检查

本地 CPU 使用 PyTorch 2.15.0、Transformers 5.24.1。八层配置、seed 42、随机 32 token、
FP32、关闭 MTP 和 KL、同一份严格加载的权重下，A 和 B 单次 loss 分别为 12.2061758 和 12.2061768，
logits 最大绝对差 5.54e-6，梯度相对 L2 为 2.74e-6。没有执行优化器更新。

### BF16 模块定位与回归

使用相同权重和随机输入（seed 53 和 117），对模块输出求和后反传。保持
[原验收清单](../../../examples/training_demo/glm5_next/validation.yaml)的逐元素容差
`0.01 + 0.02 × abs(HP)` 和相对 L2 上限 2%。FP32 与 BF16 各 24 项通过。

| CPU eager 对照 | 修复前超差元素 | 修复后超差元素 | 修复后最大相对 L2 |
| --- | ---: | ---: | ---: |
| KDA，65 + 2 token | 133 | 0 | 0.2967% |
| KPool，67 token，吸收改为展开 | 27824 | 0 | 0 |

- KDA 保留分块递推。仅对齐 beta 的 sigmoid 精度，超差数为 110。仅对齐 Q/K 的 FP32 归一化，
  超差数为 12。两者一起对齐后为 0。归一化必须共用一次 FP32 转换，让分子与分母的梯度先相加。
- 长序列另有卷积差异。仅把 packed 卷积各 tap 的输入梯度改为 FP32 汇总，1024 token 时
  超差从 620 降至 557。改成各文档独立 Conv1d 后降至 0。纯 Ulysses 也在交换后使用同一规则。
- KPool 原先将 K 吸收到 Q、延后 V 投影，native 注意力内部用 FP32。仅恢复 KV 展开仍有
  11769 个梯度元素超差。进一步对齐分数缩放与 softmax 后概率回写的 dtype，全部通过。
  额外用 257、512、1024 token 单文档复测，KDA 和展开 KPool 均通过，后两档覆盖选块竞争。
- 吸收路径仍需单独验收。CPU native 在 1024 token 的全 1 上游梯度下仍有逐元素超差，
  最大相对 L2 约 0.548%。不能把展开路径的结论外推到吸收路径或 CANN。
- 另用两层模型、32 token、选块预算 8、关闭 MTP/KL，比较 BF16 交叉熵反传。
  HF、展开、吸收三者 loss 分别为 4.852813、4.852813、4.852788。
  后两者相对 HF 的全局梯度相对 L2 分别约为 0.00152% 和 0.653%。仅覆盖单步反传。

从仓库根目录运行以下命令，每次用新的目录保存证据。将 dtype 改为 float32 可复跑 FP32。

```bash
manifest=examples/training_demo/glm5_next/validation.yaml
out=$(mktemp -d)
python -m hyper_parallel.tools.model_integration check --manifest "$manifest" --output-dir "$out"
python -m hyper_parallel.tools.model_integration parity --manifest "$manifest" --output-dir "$out" --dtype bfloat16
```

### 并行检查

另用两层主干加一层 MTP 做双进程 Gloo 检查，手动绑定 CP2 和 EP2，使用 CPU 参考专家算子。
开启 MTP 和 KL 后，合并 loss、分片 logits 和参数梯度通过单进程对照。
该 Gloo 检查独立于上述 HCCL 四卡实验。
