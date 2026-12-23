# DeepSeek-V3 原生模型训练指南

[English](README.md) | **简体中文**

DeepSeek-V3 由本目录的 `modeling_deepseek_v3.py` 直接构建，通过 HyperParallel
公共模型族创建 MLA、GroupedExperts、MLP、RMSNorm 和 RoPE；保留 HF 配置、分组路由与损失接口。
模型构造逐层传递同一个逻辑 `context`，由公共模型族选择单卡/CP 注意力及单卡/EP 专家。
`force_hf=true` 选择 Transformers 构建入口。

没有 checkpoint 时，可按[快速开始](#3-快速开始)用随机初始化的四层模型跑 3 步。没有训练集时可用文中的脚本生成本地样本。

## 1. 目录与实现

```text
deepseek_v3/
├── modeling_deepseek_v3.py
├── deepseek_v3_spec.py
├── __init__.py
├── components/
│   ├── __init__.py
│   └── moe.py
├── recipe/
│   ├── deepseek_v3.yaml         # 官方模型尺寸
│   ├── deepseek_v3_crop.yaml    # 默认四层裁剪配置
│   ├── compat/mla_ulysses.yaml  # HF MLA CP 示例
│   └── run.sh
├── README.md
└── README.zh.md
```

模型身份为 `deepseek_v3` / `DeepseekV3ForCausalLM`。原生网络将 Q/KV 低秩投影合并为
`linear_qkv`，其余主干、路由与专家参数保留 HF 语义。加载器支持官方逐专家权重和已堆叠专家权重，
导出时可以反向恢复官方布局。RoPE 的非持久 buffer 在 meta 物化后重建，不写入 checkpoint。

V3 按 `first_k_dense_replace` 区分 dense 与 MoE 层，MLA 保留 YaRN 缩放及交错/半分 RoPE。
DeepSeek-V2 继续使用原来的独立注册身份与共享分片规则。

`deepseek_v3_spec.py` 统一负责模型注册与参数切分规则，
`modeling_deepseek_v3.py` 内的私有函数转换静态 RoPE 配置，spec 物化回调负责 HF 回退的 buffer 重建。
`load_model` 显式传入原生模型工厂，普通 HyperAuto 调用仍采用 HF 构建。
`run.sh` 选择配方并覆盖多卡并行参数。Codegen 从当前原生模型生成源码，写入指定输出目录。

主配方不含基础组件替换规则，模型拥有自己的 CausalLM forward 并复用 HF 损失接口。
RoPE 支持静态 default、linear 和 YaRN。

在 `model.config_overrides` 下配置 `mla_strategy`、`mla_overlap`、
`ulysses_cp_size` 和 `mla_kv_exchange`；独立的 `recipe/compat/mla_ulysses.yaml` 保留为 HF 替换示例。

`components/moe.py` 组合 HF 分组路由、公共 `GroupedExperts` 和共享专家 `MLP`。
纠偏值 `e_score_correction_bias` 保持为 buffer，Top-1 归一化沿用 HF 配置。
Attention 与其他层采用相同的构造精度，主配方通过 `model_init_dtype` 指定 FP32 初始化。

模型沿用 HF 配置类，但融合投影与堆叠专家需要不同的参数名和形状。
构建时优先读取 `_hp_weight_conversions`，HF 导出使用 `_weight_conversions`。
后者在加载后只记录该 checkpoint 实际使用的转换，可能为空。

## 2. 环境、配置来源与数据准备

目标配套为 **CANN 9.2、Torch/torch-npu 2.13、Transformers 5.19**。
安装及 uv/Docker 配置见[安装指南](../../../docs/installation.zh.md)和
[开发环境](../../../docs/contributing/dev_environment.zh.md)。
先激活 CANN 并用 `npu-smi info` 确认设备可用。按 [requirements.txt](../../../requirements.txt) 安装依赖，
包括读取 WikiText 和 Parquet 所需的 `datasets`。

```bash
python -m pip install -e . --no-deps
python -c "import hyper_parallel; print(hyper_parallel.__file__)"
```

### 模型配置从哪里来

两份配方的 [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json) 和
[tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V3/tree/e815299b0bcbac849fa540c768ef21845365c9eb) 都来自 `deepseek-ai/DeepSeek-V3`，固定在同一版本
`e815299b0bcbac849fa540c768ef21845365c9eb`。默认 `load_base_model: false`，只获取配置和分词器，随机初始化参数。
`quantization_config: null` 清除官方权重的 FP8 存储设置，`use_cache: false` 关闭训练时的 KV cache。

| 配方 | 层数（Dense + MoE） | 隐藏维度 | 注意力头 | 路由专家 / 每 token 选取 | 序列上限 | 训练步数 |
| --- | --- | --- | --- | --- | --- | --- |
| [默认裁剪](recipe/deepseek_v3_crop.yaml) | 1 + 3 | 512 | 8 | 16 / 2 | 512 | 3 |
| [完整尺寸](recipe/deepseek_v3.yaml) | 3 + 58 | 7168 | 128 | 256 / 8 | 4096 | 1000 |

裁剪尺寸由本仓库在 `model.config_overrides` 中指定，保留官方词表（129280）及 KV-LoRA 秩（512），
便于同时验证 Dense、MoE 和注意力路径。序列长度、步数和并行度均为本仓库示例设置。

### 数据从哪里来

与 [Qwen3](../qwen3/recipe/qwen3.yaml) 一样，默认读取 [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext)
的 `wikitext-103-raw-v1` 子集、`train` 划分。Online 管线读取 `text` 字段，在线分词、打包并生成已移位的标签。
配方使用 `repeat: true` 和 `sampler_type: cyclic`，设置 `training.epochs=1`，用 `training.max_steps` 控制步数。
首次运行需要能访问 Hugging Face 或已有相应缓存。

## 3. 快速开始

在仓库根目录执行。前两条命令分别启动单卡、八卡裁剪训练，第三条只打印完整尺寸的命令。
完整尺寸即使随机初始化也需要大量显存，请先规划容量及并行策略。

```bash
bash hyper_parallel/models/deepseek_v3/recipe/run.sh --single
bash hyper_parallel/models/deepseek_v3/recipe/run.sh --distributed
DRY_RUN=1 bash hyper_parallel/models/deepseek_v3/recipe/run.sh --distributed --full
```

单卡 GBS1、MBS1。八卡采用 TP2 × CP2 × DP2、EP4 × EDP2，GBS4、MBS1。
两者均使用 FP32 初始化、BF16 参数计算、FP32 梯度归约和 FP32 主参数。
省略模式时默认八进程，`NPROC_PER_NODE=1|8` 可覆盖进程数。用 `OUTPUT_DIR` 指定输出目录，
默认写入 `outputs/<配方名>/1p` 或 `8p`。追加的 Trainer 参数优先。

### 本地准备配置和数据

可分别设置 `DEEPSEEK_SOURCE`（同时替换配置和 tokenizer）和 `DEEPSEEK_DATA`（单个 JSONL 或 Parquet 文件）。
未设置的一项继续使用 Hub 默认值。传入本地数据时，脚本自动设置 `--dataset.data_config.config_name=null`。

在联网环境用 Hugging Face CLI 只下载以下三个文件。离线使用时复制整个目录并将 `model_dir` 指向副本。

```bash
model_dir="$PWD/assets/DeepSeek-V3"
hf download deepseek-ai/DeepSeek-V3 config.json tokenizer.json tokenizer_config.json \
  --revision e815299b0bcbac849fa540c768ef21845365c9eb \
  --local-dir "$model_dir"
```

没有训练集时可生成临时 JSONL。每行一个对象，`text` 为非空字符串。下面的命令完全使用本地文件。

```bash
sample_dir=$(mktemp -d)
python - <<'PYTHON' > "$sample_dir/train.jsonl"
import json
for i in range(128):
    print(json.dumps({"text": f"Document {i}. " + "The river runs east through a valley of pine trees. " * 16}))
PYTHON

HF_HUB_OFFLINE=1 DEEPSEEK_SOURCE="$model_dir" DEEPSEEK_DATA="$sample_dir/train.jsonl" \
  bash hyper_parallel/models/deepseek_v3/recipe/run.sh --single
```

要用真实文本做短跑，也可以下载 WikiText 训练集的第一个分片。默认 Hub 配方会读取完整训练划分。

```bash
shard=wikitext-103-raw-v1/train-00000-of-00002.parquet
hf download Salesforce/wikitext "$shard" --repo-type dataset --local-dir "$PWD/assets/wikitext"
DEEPSEEK_SOURCE="$model_dir" DEEPSEEK_DATA="$PWD/assets/wikitext/$shard" \
  bash hyper_parallel/models/deepseek_v3/recipe/run.sh --single
```

### 已有本地权重

保留原有的双位置参数调用。它选择完整尺寸配方，按本地 `config.json` 构建并开启 `load_base_model=true`。
目录应包含匹配的配置、分词器和兼容的浮点权重。清除量化配置不会将 FP8 权重转换成 BF16。

```bash
bash hyper_parallel/models/deepseek_v3/recipe/run.sh --single /path/to/model /path/to/train.jsonl \
  --training.max_steps=3
```

加上 `--model.force_hf=true` 可选择 HF 构建入口。比较不同入口或拓扑前应统一初始权重、GBS、seed 和全局样本。
单独生成多卡代码时使用以下命令。若要读取本地配置，追加 `--model.pretrained_model_name_or_path="$model_dir"`。

```bash
python -m hyper_parallel.codegen --verbose generate \
  --config hyper_parallel/models/deepseek_v3/recipe/deepseek_v3_crop.yaml \
  --accelerator.tp_size=2 --accelerator.cp_size=2 \
  --accelerator.ep_size=4 --accelerator.loss_parallel=true \
  --fsdp_config.dp_shard_size=2 --fsdp_config.edp_shard_size=2 \
  --training.global_batch_size=4
```

完整机制见 [Codegen 指南](../../../docs/guide/codegen.zh.md)。

## 4. 保存、续训与验证

裁剪配方默认不保存。完整尺寸配方每 250 步保存模型、优化器与训练状态。用
`--checkpoint.restore_from=/path/to/checkpoint` 选择实际保存的恢复点，
保持初始模型、数据、batch、seed 与优化器设置一致。仅权重导出/重载不能替代训练状态续训验证。

配方启用 `model_integration.mode=runtime`，运行证据写入实验输出目录。
分别验证 HF 对 HP、连续训练对恢复训练、相同配置复跑，以及同拓扑性能/显存。
建议记录 loss、裁剪前梯度范数、全局输入哈希、有效 token、学习率、
稳态步耗时、吞吐、峰值已分配/保留显存；精度阈值采用任务指定标准。
性能实验保持拓扑与数据一致，并区分 warmup 和稳态。

CPU 单测在硬件算子边界使用参考实现。真实 MLA 内核由单卡 NPU 测试覆盖。

建议按以下顺序验收，每次使用独立的 `OUTPUT_DIR`，保留原始日志及配置。

1. 运行下方 CPU 回归和单卡 smoke，再用 `DRY_RUN=1` 核对单卡与八卡启动命令。
2. 在容量允许的同一模型上分别跑 HF 单卡、HP 单卡和 HP 八卡，统一设置
   `--training.global_batch_size=4 --training.max_steps=50`。逐步核对全局样本哈希、
   有效 token 和学习率，再按验收标准比较 loss 与裁剪前梯度范数。
3. 加上 `--checkpoint.save_ckpt=true --checkpoint.save_steps=250`，八卡连续训练 500 步。
   另起任务从第 250 步恢复，保持 `--training.max_steps=500`，
   比较第 251 至 500 步。用相同种子从头复跑，单独验证确定性。
4. 分别验证 MBS>1、重计算、swap 和拓扑变更恢复。长稳运行至少 2000 步，
   在相同硬件、数据和拓扑下排除预热步，再对比吞吐、步耗时及峰值显存。

| 验证项 | 本轮证据 |
| --- | --- |
| BF16 权重与主 YAML | CPU 小模型经原生入口与 HF 回退加载，核对 FP32 参数、logits 和 loss |
| 原生前后向、dense/MoE、分组路由、RoPE | CPU 两层配置，同权重对照 HF，包含所有存在的参数梯度 |
| 官方格式加载、原生导出、HF 重载 | CPU 临时小 checkpoint，实际转换和逐张量核对 |
| meta/RoPE 恢复、packed 文档隔离 | CPU 回归 |
| Codegen、MLA 组件与模型构建 | 相关单元测试；不代表真实多卡数值验收 |
| 裁剪配方 Trainer | 使用本地官方配置与 tokenizer、随机权重，分别用合成 JSONL 和 WikiText 样本在单卡、八卡上各完成 3 步 |
| 当前配套单 NPU BF16 smoke | V3 完成三步前后向和 SGD 更新，使用原有 MLA 及 GroupedExperts |
| 官方权重/真实数据的多卡精度、断点续训、确定性、2000 步长稳 | 待目标资产、验收标准和运行配套落实 |
| 同拓扑性能、显存及目标 CANN 算子 | 待目标环境实测；尚无可发布曲线 |

```bash
python -m pytest -q tests/ut/models/test_native_deepseek_v3.py \
  tests/ut/distributed/context_parallel/test_mla_context_parallel.py \
  tests/ut/codegen/test_mla_context_parallel_compat.py
```

硬件 smoke 使用当前 Torch/torch-npu 2.12、CANN 9.1、Transformers 5.19，随机初始化、合成 token，
单设备、BF16、SGD、3 步；独立 smoke 显式转换为 BF16，不代表 Trainer 的 FP32 主参数策略已验收。
实际配置为 2 层（1 dense + 1 MoE）、hidden=64、词表=128、序列长度=16、4 个主注意力头、
Q-LoRA=32、KV-LoRA=512、NoPE/RoPE/Value 维度=128/64/128、8 个路由专家、top-k=2、1 个共享专家。
这是本地构造和硬件路径的功能证据，不是官方权重精度或同拓扑性能实验。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python -m pytest -q tests/torch/models/test_native_deepseek_v3.py
```

以上小配置与合成输入只证明覆盖到的结构和计算契约，不构成完整预训练模型的收敛或性能结论。
取得真实日志后再使用整改要求中的 TrainingLogParser 生成对比图。

## 5. 限制与后续验收

- 原生入口面向训练，要求正整数 `q_lora_rank`；不支持 KV cache 和 attention 权重输出。
- 主干遵循 HF CausalLM 契约；官方附带 MTP 层沿用当前忽略策略，不声明 MTP 训练支持。
- MLA 的头数必须满足 TP/CP 策略整除约束；当前原生构建不支持无 Q-LoRA 的变体。
- 配方提供 FSDP/TP/CP/EP 组合入口；PP 尚未集成。重计算、swap、MBS>1、不同 GBS、
  扩缩卡及切换并行方式恢复须分别实测，不能由单一配置通过推断支持。
- 启动脚本仅提供单节点 1/8 进程入口，更多设备需另行规划配方。
