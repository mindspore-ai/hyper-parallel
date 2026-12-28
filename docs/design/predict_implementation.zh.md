# Predict 如何复用训练前向

[基础 PR #2180](https://github.com/mindspore-ai/hyper-parallel/pull/2180) · [设计与调用示例](./predict_training_forward.zh.md) · [交互阅读版](./predict_implementation.zh.html)

## 先看一次调用

**核心变化是把“如何构造模型输入”交还给训练侧的批次构造器。** 生成引擎维护各请求的 token 序列，每一步把完整前缀交给 `get_batch.build_prediction_inputs`，再用模型返回的末位 logits 选下一个 token。模型自己的 RoPE、Engram 和注意力计算仍在原来的 `forward` 中执行。

### 独立加载模型

在独立脚本中读取 YAML，使用 `build_predictor` 创建预测器。工厂按配置构建模型、加载权重并创建分词器与批次构造器，全程无需启动 Trainer。

下例假设 `train.yaml` 可在单设备上创建完整模型，且指定目录下已保存完整的分布式检查点（DCP）。

```python
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.predict import build_predictor

config = load_training_config("train.yaml", cli_overrides=[
    "--checkpoint.checkpoint_dir=/checkpoints",
    "--checkpoint.restore_from=LATEST",
])
predictor = build_predictor(config, device="npu:0", batch_size=2)
```

纯文本和 `prompt` 直接分词，`messages` 先套用对话模板。要和训练结果比较，先确认两侧的模板、特殊 token 和分词结果一致。

```python
results = predictor.predict(
    ["介绍北京", {"id": "city", "prompt": "介绍上海"}],
    max_new_tokens=32, do_sample=False, use_cache=False,
)
for item in results:
    print(item["id"], item["generated_text"])
```

### 如何选择输入配置

工厂根据训练配方的 `dataloader.get_batch` 创建新的批次构造器。V4.1 的压缩注意力、位置规则、文档边界和自定义字段来自配方与运行时适配器。请确保模型参数、分词器和检查点彼此匹配。

源码入口　[配方工厂](../../hyper_parallel/trainer/predict.py#L153-L203) · [批次构造](../../hyper_parallel/trainer/runtime/build.py#L48-L71)

## 模型、权重和算子如何复用

`load_training_config(config_file, cli_overrides=())` 读取 YAML，解析目标和类型，应用 `--字段路径=值` 形式的覆盖项，返回 `TrainerConfig`。此时还没有加载模型张量。`build_predictor` 才开始构建模型及其输入依赖。

### 训练与预测调用同一组工厂

| 共享函数 | 原来所在的训练逻辑 | 预测时的动作 |
| --- | --- | --- |
| `model_builder` | `BaseTrainer._build_model` | 绑定模型目标、PEFT、激活重计算、编译配置和初始化精度，再传入运行所需的并行上下文 |
| `build_text_tokenizer` | `TextTrainer._build_model_assets` | 优先使用传入的分词器，否则构建配方中的目标。目标未指定路径时使用模型目录 |
| `build_text_batch` | `TextTrainer._build_get_batch` | 构建 `TextParallelBatch` 和嵌套适配器，传入数据配置、设备、分词器和数据并行上下文 |

训练继续初始化优化器、数据集和训练循环。预测工厂默认创建单设备上下文，启用并行时按配方创建网格，调用模型目标并返回处于评估模式的 `_RecipePredictor`。批大小、分桶和模板参数交给构造函数，采样和长度参数交给 `predict()`。

### 权重加载为什么涉及 DCP

1. `checkpoint.restore_from=None` 时由模型目标加载基础权重。若目标明确禁用 `load_base_model` 且没有指定检查点，工厂拒绝启动。
2. 指定步目录、检查点根目录或 `LATEST` 时，`resolve_checkpoint_path` 解析完整检查点。训练恢复可以在未找到 `LATEST` 时从头开始，预测会报错，避免误用初始权重。
3. `_build_model` 用模型当前的 `state_dict` 建立读取目标，只提交 `{"model": ...}`。读取后严格加载键，检查初始化精度并刷新量化参数。优化器、学习率、随机数和训练进度都不恢复。预测拒绝仅 PEFT 或部分模型恢复。
4. 普通 Python 进程没有初始化通信组时，`no_dist=not dist.is_initialized()` 使 DCP 按单进程读取，使用 rank 0、world size 1。否则底层会调用 `dist.get_rank()` 并报错。已有通信组时保持原分布式加载行为。检查点格式和保存流程不变。

### 为什么增加 ops.use_backends

训练用 `ops.set_backends(config.ops)` 设置进程级算子选择。独立预测没有启动 Trainer，因而在模型构建和每次 `predict()` 两处临时应用配方。配置不同时切换到新状态，退出时用 `finally` 恢复原配置、解析缓存和使用记录。配置相同时沿用原状态。**这是进程级切换，不能隔离并发线程使用的不同配置。**

源码入口　[共享工厂](../../hyper_parallel/trainer/runtime/build.py#L23-L71) · [模型恢复](../../hyper_parallel/trainer/predict.py#L110-L151) · [检查点选择](../../hyper_parallel/trainer/callbacks/checkpoint_callback.py#L75-L116) · [DCP 单进程分支](../../hyper_parallel/core/distributed_checkpoint/api.py#L563-L588) · [算子状态](../../hyper_parallel/components/ops/factory.py#L72-L113)

## 训练和预测如何共用 get_batch

原来的 `TextParallelBatch.__call__` 接收数据迭代器，同时处理并行分发、前向字段与损失字段。预测每轮只有已生成的 token，缺少标签，也不需要从数据集取下一批。PR 保留训练入口，增加 `build_prediction_inputs`，把两端都需要的处理抽成方法。

| 阶段 | 训练 `__call__` | 预测 `build_prediction_inputs` |
| --- | --- | --- |
| 接收数据 | 从迭代器读已整理的 batch，含标签 | 传入形状为 `[B, S]` 的完整、等长 token 行 |
| 解析文档 | 读取整理好的边界，离线数据可按 EOD 识别 | 在线默认每行一篇文档，离线沿用训练边界解析器 |
| 准备多行 | 按适配器需求展平，必要时逐行移动标签 | 使用同一展平逻辑，跳过标签和损失掩码 |
| 并行分发 | `cp_sharder.shard` 后执行 `tp_broadcaster.broadcast` | 组内校验相同请求，按全局边界对齐并切分 CP，详见第 7 节 |
| 构造前向字段 | 调用标签拆分钩子，复用 `_build_model_inputs` | 直接调用 `_build_model_inputs`，省去监督字段 |
| 返回 | `(model_inputs, loss_inputs)` | 只返回传给模型的字典 |

### 逐段看 get_batch.py 的改动

- [训练入口](../../hyper_parallel/data/batching/get_batch.py#L370-L401)保留数据读取、统计、CP 切分和 TP 广播。训练调用可重写的 `_split_model_and_loss_inputs`。例如 Qwen4-Exp 为解码器保留完整序列，同时让每个 CP rank 只统计本地的标签和有效 token。预测绕过这个钩子。
- [预测入口](../../hyper_parallel/data/batching/get_batch.py#L403-L441)检查非空二维张量并解析边界。显式给出 `cu_seq_lens` 时验证它从 0 开始、严格递增、覆盖全部 token，并包含每行的结束位置。
- [多行准备](../../hyper_parallel/data/batching/get_batch.py#L443-L458)仅当适配器声明 `requires_flattened_packed_batch` 且行数大于 1 时展平。训练标签需要移位时在行内完成，避免上一条请求的末位去预测下一条的首 token。
- [前向字段](../../hyper_parallel/data/batching/get_batch.py#L460-L508)保留已有位置，缺失时补齐。先构造通用注意力字段，再合并模型适配器的字段。扩展不能覆盖框架管理的 token、位置、标签、损失掩码或已生成的注意力字段。

### 只检查输入，不运行模型

以下示例假设 `predictor` 使用 V4.1 配方的文本适配器。底层接口接收二维整数张量，调用者无需额外准备位置编号或边界。下一节展示这三行输出及对应的真实生成步骤。

```python
import torch

ids = torch.tensor([[11, 12, 13], [21, 22, 23]], device=predictor.device)
inputs = predictor.get_batch.build_prediction_inputs(ids)
print(inputs["position_ids"].tolist())
print(inputs["packed_seq_params"].cu_seq_lens.tolist())
print(inputs["attention_mask"])
```

**兼容性细节**　自定义适配器如果无条件读取 `batch["labels"]`，预测时会失败。两端共用的字段应能从 token、边界和运行时上下文生成。依赖训练标签的处理应留在训练路径。

## 两条请求的三步实测

以下记录来自仓库的 [40 层 DeepSeek V4.1 缩小模型](../../tests/common/deepseek_v41_pipeline.py#L29-L68)。使用 CPU 和 FP32，词表大小为 64。测试分词器把空格分隔的整数直接转为 token。关闭 EOS 提前停止，执行三步贪心生成。这里关注张量在代码中的变化，生成的数字只对这个测试模型有意义。

### 从两行到一条物理序列

第 1 步，`_RecipePredictor._generation_inputs` 将两个等长请求组成 `[2, 3]`。V4.1 文本适配器要求单条物理流，因此 `flatten_packed_batch` 将它们展平为 `[1, 6]`。两行仍是两个独立请求。

```text
请求 A                 [11, 12, 13]
请求 B                 [21, 22, 23]

input_ids              [[11, 12, 13, 21, 22, 23]]
position_ids           [[ 0,  1,  2,  0,  1,  2]]
attention_mask         None
packed_seq_params.cu_seq_lens     [0, 3, 6]
```

### 每轮都要重建边界

| 前向 | 每行长度 | 文档边界 | 完整 logits 形状 | 取值下标 | 生成 A / B |
| --- | --- | --- | --- | --- | --- |
| 第 1 步 | 3 | `[0, 3, 6]` | `[1, 6, 64]` | 2、5 | 58 / 45 |
| 第 2 步 | 4 | `[0, 4, 8]` | `[1, 8, 64]` | 3、7 | 22 / 36 |
| 第 3 步 | 5 | `[0, 5, 10]` | `[1, 10, 64]` | 4、9 | 45 / 5 |

这里的下标从 0 开始。第 1 步在物理下标 2 和 5 取出两行的分数，分别得到 58 和 45。下一轮先将新 token 追加到各自的行，再按行展平，得到 `[[11,12,13,58,21,22,23,45]]`。若直接向展平序列的尾部追加两个 token，A 的新 token 就会落入 B 的文档。

**实际返回**　A 得到 `58 22 45`，B 得到 `45 36 5`。两条请求的 `prompt_tokens` 和 `generated_tokens` 都是 3，`finish_reason` 都是 `length`。用相同前缀重新构造训练批次，三步完整 logits 的最大绝对误差均为 0。

源码入口　[组装 token 行](../../hyper_parallel/trainer/predict.py#L88-L94) · [展平与位置](../../hyper_parallel/data/parallel/batch_parallel.py#L215-L280) · [恢复行并取末位](../../hyper_parallel/infer/generation.py#L516-L534)

## 位置、文档边界与模型专用输入

**位置编号描述 token 在序列里的位置，文档边界描述哪些 token 属于同一条样本。** 第 1 步中，token 21 的物理下标是 3，它是请求 B 的第一个 token，因此它的位置编号是 0。

### 推理时谁提供 position_ids

- **多行 V4.1。** `flatten_packed_batch` 在展平前生成缺失的位置。示例每行宽度为 3，默认先将 `arange(3)` 展开为两行，再展平到 `[[0,1,2,0,1,2]]`。打开 `reset_position_ids` 后会按每个文档边界重置，行内有多个文档时也会重置。
- **没有展平时。** `_ensure_position_ids` 保留批次已有的位置。若缺失，`_build_local_position_ids` 根据序列区间生成，按训练配置决定是否在文档开头归零。当前单设备推理的区间从 0 开始。
- **模型消费。** V4.1 推理仍需要位置信息来计算 RoPE。`_prepare_decoder_inputs` 把位置交给 `main` 和 `compress` 两套旋转位置嵌入。省略参数时模型会按物理长度构造连续编号，对上述两行会得到 `[0,1,2,3,4,5]`，不能表达两行各自从零开始的输入约定。调用者通常只需传文本。

[V4.1 文本配方](../../hyper_parallel/models/deepseek_v41/recipe/train_deepseek_v41_online.yaml#L195-L208) 中的 `include_position_ids: false` 只关闭适配器中重复的位置生成。`TextParallelBatch` 已负责提供它们，模型仍会收到 `position_ids`。

### 谁生成和传递 cu_seq_lens

| 数据来源 | 边界如何得到 |
| --- | --- |
| 在线训练 | [整理批次](../../hyper_parallel/data/batching/build_collate_fn.py#L95-L181)时汇总样本边界，`OnlineBoundaryResolver` 从 batch 读取 |
| 在线预测 | `build_prediction_inputs` 默认每行一篇文档，用 `arange(0, B*S + 1, S)` 得到累计偏移。两行各 3 个 token 时为 `[0,3,6]` |
| 离线索引数据 | [IndexedBoundaryResolver](../../hyper_parallel/data/batching/runtime_input.py#L42-L92) 优先使用已有边界，否则按文档结束符 EOD 和行尾恢复 |
| 显式提供 | 底层 `build_prediction_inputs(ids, cu_seq_lens=...)` 接受全局一维整数边界。普通 `predict()` 请求格式不接收这个张量 |

`[0,3,6]` 描述两个左闭右开区间 `[0,3)` 和 `[3,6)`。它既不是 token 的值，也不是两条请求的长度列表。第 2 步宽度变为 4，第二条请求的起点随之变为 4。

### 模型专用输入是什么

模型专用输入指适配器为特定模型的前向计算额外生成的关键字参数。用户只提供请求，生成引擎原样转交这些字段。例如 V4.1 文本模型需要知道不同请求在同一条物理序列中的起止位置。

[通用注意力逻辑](../../hyper_parallel/data/batching/runtime_input.py#L354-L378)按配置生成稠密掩码或返回 `attention_mask=None`。接着 [DeepseekV41Runtime](../../hyper_parallel/models/deepseek_v41/data/processor.py#L756-L782) 将 `batch["cu_seq_lens"]` 包进 `SharedCompressedPackedSequence`，以 `packed_seq_params` 为键合并到模型参数。第 1 步的另外三个值是 `local_query_start=0`、`local_query_length=6`、`global_sequence_length=6`。

模型通过 `model(**inputs)` 接收这个对象。[解码器](../../hyper_parallel/models/deepseek_v41/modeling_deepseek_v41.py#L979-L1000)准备压缩注意力布局和路由元数据，从边界推导段首标记 `[1,0,0,1,0,0]`，交给 [Engram](../../hyper_parallel/models/deepseek_v41/modeling_deepseek_v41.py#L454-L466) 区分样本。压缩注意力利用文档范围执行隔离，所以此处不需要分配稠密掩码。

## 生成引擎如何执行共享前向

### 从请求到模型调用

1. `normalize_requests` 校验文本或字典，保留请求标识和输入序号。`encode_requests` 分词，`plan_batches` 按请求数及提示词预算分批。共享路径打开 `require_equal_length`，长度不同就拆批。可选的 `bucket_by_length` 先按长度排序，便于相同长度的请求一起执行。
2. `_RecipePredictor._generation_inputs` 将 `get_batch.build_prediction_inputs` 作为回调 `prepare_inputs` 传入 `generate`。`generate` 使用 `torch.no_grad()` 和 `model.eval()`，退出时恢复进入生成前的模型状态。
3. `_run_generation_loop` 每轮调用 `_full_prefix_logits`。传入的是提示词和已生成 token 组成的完整序列。共享路径跳过旧的 `_prefill`、`_decode` 和 KV Cache 更新，仍共用采样、停止及结果整理逻辑。

### 从 logits 到下一步

下面是单设备 [核心函数](../../hyper_parallel/infer/generation.py#L516-L534) 的等价简写，省略了形状检查。保留 `model(**inputs)` 调用，使模型的前向钩子继续生效。

```python
inputs = dict(prepare_inputs(sequences))
# 仅当 forward 显式支持 use_cache 或接收 **kwargs 时添加这个参数
if accepts_use_cache:
    inputs["use_cache"] = False
outputs = model(**inputs)
logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
last = logits.reshape(*sequences.shape, -1)[:, -1:, :].clone()
```

`B` 为本批请求数，`S` 为每行当前长度，`V` 为词表大小。模型须返回 `[B,S,V]` 或按行展平的 `[1,B*S,V]`。重新解释形状后每行取最后一位，得到 `[B,1,V]`。复制这段小张量可避免切片长期引用整个词表输出。

`sample_next_token` 根据配置选择下一 token，`_append_next_token` 按行追加并更新完成状态。若某行先到 EOS，后续步骤对它使用占位 token，不再增加其生成计数。最终仅解码实际新增部分，按 `ordinal` 恢复调用顺序。每次生成都重新计算完整前缀，长文本需要评估计算量和显存。

共享路径只支持 `use_cache=False`，不要求实现或传入 `past_key_values`。显式开启缓存、向共享接口提供带补齐的初始掩码，或返回缺少序列维的 logits 都会报错。

### 自定义模型的接入边界

模型无需实现缓存接口。`forward` 应接受批次构造器返回的字段，并以字典或对象属性提供 `logits`。新增的 Engram、RoPE 等逻辑在评估模式下执行就能复用。若新特性需要额外张量，请在共享 `RuntimeInputAdapter.build_runtime_inputs` 中从当前前缀构建，且在模型签名中接收它。只存在于训练数据预处理、损失或反向传播的逻辑不会自动进入预测流程。

源码入口　[组批](../../hyper_parallel/infer/predict/batching.py#L71-L108) · [生成循环](../../hyper_parallel/infer/generation.py#L644-L682) · [模式恢复](../../hyper_parallel/infer/generation.py#L717-L751) · [自定义字段用例](../../tests/ut/predict/test_training_forward.py#L53-L77)

## 多卡推理如何运行

**同一个模型副本的所有进程都调用 `predict`，传入相同的请求和生成参数。** 设置 `parallel=True` 后，工厂按训练配方创建网格，应用模型切分计划并构建批次构造器。每个进程都得到相同的结果列表，调用方每组只需保留一份。

### 四卡运行 Qwen3

保存为 `predict_mp.py`，将模型目录换成本地权重路径，用 `torchrun --standalone --nproc-per-node=4 predict_mp.py` 启动。这里将一个副本切成两个上下文分片和两个张量分片。推理脚本负责初始化并销毁进程组。

```python
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.predict import build_predictor
from hyper_parallel.trainer.runtime.distributed import initialize_distributed, destroy_process_group

dist = initialize_distributed()
try:
    config = load_training_config("hyper_parallel/models/qwen3/recipe/qwen3.yaml", [
        "--model.pretrained_model_name_or_path=/models/qwen3",
        "--model_init_dtype=bfloat16",
        "--accelerator.tp_size=2",
        "--accelerator.cp_size=2",
        "--accelerator.loss_parallel=true",
    ])
    config.model = config.model.replace(config_overrides={"kv_cp_size": 2})
    predictor = build_predictor(config, parallel=True, batch_size=2)
    results = predictor.predict(["The capital of France is", "1+2="], max_new_tokens=4, do_sample=False)
    if dist.get_rank() == 0:
        print(results)
finally:
    destroy_process_group()
```

Qwen3 的 GQA 必须让 CP 分解因子的乘积等于 `cp_size`。这里用 `kv_cp_size=2` 交换 K/V，和跨生成步的 KV Cache 无关。仅用双卡 TP 时，保留 `tp_size=2`，删除 `cp_size` 和 `config.model.replace` 两行，将进程数改为 2。

多卡启动需要显式指定 `parallel=True`。默认的 `parallel=False` 仍按单设备构建完整模型。

### 一次生成步骤中的数据流

| 环节 | 实现 |
| --- | --- |
| 权重 | 复用训练模型构建与 HF 权重加载。恢复 DCP 时用参数的分片布局描述本地存储，按全局坐标读取当前 rank 的权重，包括 EP 专家 |
| 请求 | 每组校验请求 ID、顺序、分词结果、批次边界和生成设置。即使输入为空也参加校验。不同 DP 副本可以处理不同请求 |
| CP | 先按原始 token 解析文档，再将各行右补齐到 CP×TP 的倍数。按训练适配器决定是否展平，切分本地 token 和位置，保留全局文档边界 |
| TP | 模型按训练计划执行。若输出为等宽的词表分片，只拼接各请求真实末位的分数。若模型已返回完整词表，跳过拼接 |
| 采样 | 每组局部 rank 0 采样并广播 token。各 rank 用相同 token 更新 EOS 和长度。对齐补位不会计入历史、重复惩罚、生成长度或返回文本 |

例如两条长度为 3 的请求按 V4.1 方式展平，CP=2、TP=1。物理行宽为 4，`cu_seq_lens=[0,4,8]`，真实末位的全局下标为 2 和 6。两个 rank 各持有 4 个位置，各取本地位置 2 的分数。下一步重新对齐真实前缀。

| CP rank | 本地 token | 本地 position_ids | 负责的末位 |
| --- | --- | --- | --- |
| 0 | `11, 12, 13, 0` | `0, 1, 2, 3` | A 的 13 |
| 1 | `21, 22, 23, 0` | `0, 1, 2, 3` | B 的 23 |

### 使用边界

- 仅支持因果文本模型全量前向、`use_cache=False` 和 `pp_size=1`。模型需要给出 `config.vocab_size`，每个 CP 分片返回对应本地序列的三维 logits。沿用训练模型及算子的并行限制，V4.1 融合 CSA2 配方仍要求 TP=1。
- 每个副本覆盖 CP×TP、EP、VP 中最大的组，其大小必须能被其余组大小整除。跨组的请求分发和结果汇总由调用方负责。工厂不启用训练用 FSDP 包装，配方的网格大小仍需匹配进程数。
- `max_batch_tokens` 按对齐后的提示词长度限制批次大小，`max_length` 按真实前缀计算。不同 rank 的请求或生成选项不一致时，所有参与校验的 rank 在前向前报错。所有进程仍须按相同顺序参加组内调用。

[并行处理](../../hyper_parallel/infer/parallel.py) · [分布式验证](../../tests/torch/predict/_test_parallel_predict.py)

## 如何验证训练与预测一致

### 比较采样之前的完整 logits

[TestDeepseekV41Forward._compare](../../tests/ut/predict/test_training_forward.py#L211-L245) 在实际模型上注册前向钩子，记录每步输入和完整输出，检查预测处于评估模式、关闭梯度和缓存，并且不携带标签。随后以相同的 token 行和文档边界，在训练模式下带标签重新执行模型，单独检查位置、掩码和边界。这里不执行反向传播或参数更新。

```python
expected = self.model(**train, use_cache=False).logits.detach()
torch.testing.assert_close(scores, expected, rtol=0, atol=0)
```

`scores` 是钩子记录的全部位置和全部词表分数。上面的零容差断言比只比较贪心结果更严格。测试还根据训练前向最后位置的 argmax 重建生成结果，检查两条路径的输出文本。

| 仓库单测 | 验证重点 |
| --- | --- |
| `test_dense_masks_and_positions` | 在线显式边界、离线 EOD、稠密及滑窗掩码、位置重置、非法跨行边界 |
| `test_plain_predictor_has_no_recipe_injection` | 基础接口不探测模型工厂，也不接受外部的批次构造器或网格 |
| `test_variable_lengths_and_custom_fields` | 不同长度拆批、额外字段随前缀重建、拒绝缓存和带补齐的共享输入 |
| `test_training_recipe_and_checkpoint` | 从步目录及 LATEST 恢复权重，缺失权重时报错，算子配置恢复 |
| `test_shared_forward` | 同一前缀逐步比较，再缩放 RoPE 逆频率，随后清零第 1、14 号层的 Engram 嵌入，检查改动有效且两端同步 |
| `test_packed_rows` | 两条各 8 个 token 的请求，连续两步验证展平、文档边界、完整 logits 和末位 token |

在安装了项目与测试依赖的仓库根目录执行下列命令。另用 Transformers 5.19.0 运行 Qwen4-Exp 的 `test_text_model_and_shifted_labels`，检查训练时的 CP 目标切分。第 4 节的三步跟踪为独立补测，使用同一个测试模型和不同输入。

```bash
python -m pytest -q tests/ut/predict/test_training_forward.py
```

### 服务器补测与结论范围

在 Ascend 910B3 上，BF16 初始化的 V4.1 缩小模型保留 40 层结构和模型规定的 FP32 参数。四组配置各完成 9 次训练与预测对比，包括单条 3 步、双条 2 步、DCP 重载 2 步以及修改 RoPE、Engram 各 1 步。共 36 次，组内最大绝对误差为 0。Qwen3-0.6B 预训练权重另有 4 步对比，最大绝对误差也为 0。

通过的 V4.1 配置使用原生稀疏注意力，其中一组在 CANN 9.2.1 上保留融合索引器及其 KL 算子。三个 DSA 算子全用 CANN 时，9.1.0 环境在滑动窗口层拒绝 `cmpMaskMode=0`，9.2.1 环境在带稀疏索引的压缩层拒绝 `cmp_ratio=2`。两项均在改动前的训练前向复现。未验证 V4.1 全量权重和完整生产算子组合。

并行验证使用相同权重做单卡对照。Ascend 910B3 上，Qwen3-0.6B 的双卡 TP 和四卡 CP×TP 各跑了三条请求，每条生成 4 个 token。V4.1 双卡 CP×EP 用 40 层缩小模型、随机权重、原生算子和 DCP 恢复，每条生成 3 个 token。上述贪心生成结果均与单卡一致。跨卡归约可能改变浮点舍入，不能据此推断全部 logits 逐位相同。

## 源码索引与排查顺序

下表覆盖 共享前向的主要文件。并行逻辑和分布式测试见第 7 节。路径以 `hyper_parallel/` 为根，测试路径以仓库为根。

| 代码位置 | 重点看什么 |
| --- | --- |
| [trainer/predict.py](../../hyper_parallel/trainer/predict.py#L50-L203) | 独立预测入口、权重选择、设备和算子上下文 |
| [trainer/runtime/build.py](../../hyper_parallel/trainer/runtime/build.py#L23-L71) | 模型、分词器和批次构造的共享工厂 |
| [trainer/base.py](../../hyper_parallel/trainer/base.py#L453-L460) | 训练侧调用相同的模型构建器 |
| [trainer/text_trainer.py](../../hyper_parallel/trainer/text_trainer.py#L93-L193) | 训练分词器和数据批次工厂的调用点 |
| [trainer/callbacks/checkpoint_callback.py](../../hyper_parallel/trainer/callbacks/checkpoint_callback.py#L75-L116) | 读取器参数和 LATEST 路径解析 |
| [components/checkpoint/dcp_checkpointer.py](../../hyper_parallel/components/checkpoint/dcp_checkpointer.py#L652-L709) | 未初始化进程组时的单进程读取 |
| [components/ops/factory.py](../../hyper_parallel/components/ops/factory.py#L90-L103) | 临时切换算子选择并恢复 |
| [data/batching/get_batch.py](../../hyper_parallel/data/batching/get_batch.py#L403-L639) | 训练和预测共用多行处理与前向字段构建 |
| [data/parallel/batch_parallel.py](../../hyper_parallel/data/parallel/batch_parallel.py#L191-L280) | 共用边界校验，展平前保留行内位置 |
| [models/deepseek_v41/data/processor.py](../../hyper_parallel/models/deepseek_v41/data/processor.py#L756-L782) | V4.1 运行时适配器构造压缩注意力元数据 |
| [models/deepseek_v41/modeling_deepseek_v41.py](../../hyper_parallel/models/deepseek_v41/modeling_deepseek_v41.py#L1586-L1620) | 按配方构建模型并选择基础权重来源 |
| [infer/predict/predictor.py](../../hyper_parallel/infer/predict/predictor.py#L43-L154) | 请求分批、调用生成引擎、恢复请求顺序 |
| [infer/predict/batching.py](../../hyper_parallel/infer/predict/batching.py#L71-L108) | 等长组批与 token 预算 |
| [infer/generation.py](../../hyper_parallel/infer/generation.py#L644-L751) | 共享前向分支与原有缓存分支共用生成循环 |
| [tests/ut/predict/test_training_forward.py](../../tests/ut/predict/test_training_forward.py#L93-L269) | 从批次字段、DCP 恢复到完整 logits 的回归验证 |

### 精度不一致时先看哪里

先固定权重、精度、算子后端和采样方式。依次比较实际分词结果、逻辑行和文档边界、位置与掩码、模型扩展字段、同一前缀的原始 logits，最后检查采样器。若从第 2 步开始分叉，优先确认新 token 是否追加到正确的逻辑行，以及每步是否重建了边界与位置。
