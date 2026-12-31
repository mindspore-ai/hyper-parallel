# HyperParallel 文本预测设计

[English](./predict_design.md) | **简体中文**

单设备训练模型的接入方式见 [Predict 复用训练前向](./predict_training_forward.zh.md)。

本文说明 Predict 的使用方式、模块职责、实现边界和验证结果。Predict 接收文本或完整对话历史，
调用 HyperParallel 已有的生成引擎，返回回答文本和对应请求的信息。

实现与设计随 [Predict PR #1691](https://github.com/mindspore-ai/hyper-parallel/pull/1691) 一起交付。
使用说明见 [中文指南](../guide/predict.zh.md) 与 [English guide](../guide/predict.md)。
Loss/PPL 评估是另一个独立功能，见
[Eval 设计](https://github.com/wang-hua-2019/hyper-parallel/blob/feat/standalone-eval-p0/docs/design/eval_design.md)
及 [PR #1692](https://github.com/mindspore-ai/hyper-parallel/pull/1692)。

## 1. 使用场景与范围

Predict 解决“给模型一些输入，让它生成回答”的问题，适合以下场景：

- 在 Python 应用中调用已加载的模型，例如问答、翻译、摘要或为下游功能生成文本。
- 一次处理多条请求，按输入长度组批，减少 padding，再按原始输入顺序取回结果。
- 直接加载已适配模型的 Hugging Face 配置（`config.json`）和权重，通过 Python 接口或 CLI 进行文本生成。
- 由应用维护对话历史，多次调用同一个 Predictor，完成多轮对话。

调用方提供输入，直接取得内存中的结果。Predict 不要求训练数据集、训练 YAML 或 Trainer，
不创建预测结果文件，也不提供 manifest 或断点续跑协议。输入如何读取、结果如何保存由调用方决定。
CLI 负责加载模型并打印结果，属于薄示例，不引入另一套预测框架。

### 1.1 三种入口

| 入口 | 输入 | 返回或输出 | 谁准备模型 |
| --- | --- | --- | --- |
| `Predictor.predict()` | 字符串、请求字典或请求列表 | 按输入顺序排列的 `list[dict]` | Python 调用方 |
| `examples/predict/run_predict.py` | 命令行 `--prompt` 或 `--messages` | 每条结果打印一行 JSON | 示例使用已有 HF 模型加载接口 |
| `infer.generate()` | 已分词、左侧补齐的二维 token 张量 | 默认 Tensor，可选 `GenerationResult` | 调用方 |

CLI 最终调用 `Predictor`，两者使用同一条生成路径。直接调用 `infer.generate()` 适用于已经拥有
token 张量的功能，不需要先转换成文本再经过 Predictor。

### 1.2 当前支持范围

| 能力 | 当前边界 |
| --- | --- |
| 模型 | 验证了原生 Qwen3、Qwen3-MoE 结构；官方权重实跑为 Qwen3-0.6B |
| 设备 | 模型完整放在单设备上；本次验收覆盖 CPU 与 Ascend NPU |
| 多进程 | 应用可启动多个独立进程，每个进程持有完整模型，自行分配请求和收集结果 |
| 生成 | 贪心、温度采样、top-k、top-p、重复惩罚、EOS 和长度停止 |
| 批处理 | 静态组 batch，可按长度排序；一个请求生成一个回答 |
| 对话 | 接收完整 `messages`，使用 tokenizer 的聊天模板 |
| Cache | 一次生成内部可使用 KV cache；Predict 调用之间不保留 cache |

本次没有实现 TP/CP/EP/PP/SP 或 FSDP/HSDP 分片模型的 Predict 接入，也未验证量化、替换算子及任意
模型家族组合。底层 `infer` 已有部分并行扩展参数，不代表这些组合已经通过本次文本预测接口验证。
调用方需提供满足上述范围的模型；Predict 不负责识别并拒绝所有可能的外部模型包装方式。

不包含 beam search、每请求多个候选、逐 token 流式返回、continuous batching、自动 DP 请求分配、
跨进程失败同步或在线服务。HF 生成配置中启用当前不支持的功能会明确报错。

## 2. 架构与职责

下面的实线表示调用及数据传递。模型只加载一次，后续可重复调用 Predictor。

```mermaid
flowchart TD
    App["Python 应用"] --> Load["已有模型接口加载 HF 配置与权重<br/>AutoTokenizer 加载 tokenizer"]
    CLI["examples/predict/run_predict.py<br/>解析命令行，选择单个设备"] --> Load
    Load --> Predict
    App -->|"prompt / messages 与本次参数"| Predict
    CLI -->|"prompt / messages 与显式参数"| Predict
    subgraph InferModule["hyper_parallel/infer/"]
        subgraph PredictModule["predict/：上层文本接口"]
            Predict["Predictor<br/>持有模型和 tokenizer，复制 HF 生成配置"]
            Requests["校验请求 → 编码 → 静态组批 → 左侧 padding"]
            Decode["截取新增 token，解码文本<br/>恢复输入顺序"]
            Predict --> Requests
        end
        Infer["generation.py：底层 infer.generate<br/>prefill → 逐 token decode<br/>采样、停止、可选 KV cache"]
        Requests --> Infer
        Infer -->|"序列、长度、停止原因"| Decode
    end
    Decode --> Results["list[dict]"]
    Results -->|"返回给调用方"| App
    Results -->|"CLI 打印"| Stdout["每条结果一行 JSON"]
```

| 文件 | 职责 |
| --- | --- |
| [`infer/predict/types.py`](../../hyper_parallel/infer/predict/types.py) | 定义内部请求对象；统一字符串、prompt 和 messages；检查 ID 与输入格式 |
| [`infer/predict/batching.py`](../../hyper_parallel/infer/predict/batching.py) | 分词、聊天模板、静态组批、左 padding 和 attention mask |
| [`infer/predict/generation.py`](../../hyper_parallel/infer/predict/generation.py) | 复制 HF 配置，合并本次覆盖项，校验后转换为已有 infer 配置 |
| [`infer/predict/predictor.py`](../../hyper_parallel/infer/predict/predictor.py) | 串联各步骤，调用生成引擎，解码并返回结果 |
| [`infer/generation.py`](../../hyper_parallel/infer/generation.py) | 唯一的 HyperParallel 自回归生成循环 |
| [`examples/predict/run_predict.py`](../../examples/predict/run_predict.py) | 单进程 CLI，加载 HF 模型和 tokenizer 后调用 Predictor |

文本接口位于 `hyper_parallel/infer/predict/`，与底层生成引擎同属 `infer/`。
调用方向仍是 `调用方 → infer.predict.Predictor → infer.generate`；模型加载由调用方使用 `models` 完成。
通过 `from hyper_parallel.infer.predict import Predictor` 导入文本接口；`infer/__init__.py` 不额外导出
Predictor，避免仅导入底层生成接口时加载文本接口的 HF 依赖。
`infer/predict/` 不导入 Trainer，Trainer 也不分发预测任务。没有 `TextTrainer.predict()`、
`run_mode=predict`、预测 YAML 或独立的训练 checkpoint 恢复组件。

## 3. Python 接口与完整示例

### 3.1 加载 HF 模型配置与权重

下面示例在已安装匹配 PyTorch、torch_npu、Transformers 和 HyperParallel 的 NPU 环境中运行。
`/path/to/Qwen3-0.6B` 应包含模型配置 `config.json`、权重和 tokenizer 文件；
存在 `generation_config.json` 时，模型加载接口也会读取其中的生成设置。

```python
import torch
import torch_npu
from transformers import AutoTokenizer

from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.infer.predict import Predictor

model_dir = "/path/to/Qwen3-0.6B"
torch.npu.set_device(0)

tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
model = HyperAutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    local_files_only=True,
).eval()

predictor = Predictor(
    model,
    tokenizer,
    batch_size=2,
    bucket_by_length=True,
    chat_template_kwargs={"enable_thinking": False},
)

results = predictor.predict(
    {"messages": [{"role": "user", "content": "中国的首都是哪里？"}]},
    max_new_tokens=128,
    do_sample=False,
)
print(results[0]["generated_text"])
```

`from_pretrained()` 默认加载权重，并在当前后端的当前设备上物化模型，因此先选择 NPU。
`Predictor(device=...)` 只选择输入张量的位置，不会搬移模型。
`enable_thinking` 是 Qwen3 模板选项，其他模型需要使用其模板支持的参数。

公开签名为：

```text
Predictor(model, tokenizer, generation_config=None, *, device=None, rng=None,
          batch_size=1, max_batch_tokens=None, bucket_by_length=False,
          chat_template=None, chat_template_kwargs=None)

predict(inputs, **generation_kwargs) -> list[dict]
```

### 3.2 文本、批量请求与对话输入

以下示例复用上面的 `predictor`：

```python
# 普通文本直接分词，不自动套聊天模板。
result = predictor.predict("北京是", max_new_tokens=32, do_sample=False)

# 顶层列表表示多个独立请求，可以混合文本和请求字典。
results = predictor.predict(
    [
        {"id": "beijing", "messages": [{"role": "user", "content": "介绍一下北京。"}]},
        {"id": "translate", "messages": [{"role": "user", "content": "把 Good morning 翻译成中文。"}]},
        {"id": "complete", "prompt": "北京是"},
    ],
    max_new_tokens=128,
    do_sample=False,
)
for result in results:
    print(result["id"], result["generated_text"])
```

每条请求必须且只能提供 `prompt` 或 `messages`。`id` 可选，为非空字符串或整数，在一次调用内不能重复；
省略时使用从零开始的输入位置。`ordinal` 始终保存该输入位置，用于分桶后恢复顺序。
空白 prompt、非法消息和重复 ID 会在生成前报错；`predict([])` 返回 `[]`。

聊天历史必须放在 `{"messages": [...]}` 中，不能直接把消息列表当成顶层输入。
当前接收文本消息；兼容带 `tool_calls` 的 assistant 历史格式不表示会执行工具调用。
消息通过 `apply_chat_template(..., add_generation_prompt=True)` 编码；tokenizer 无模板时可显式传入
`chat_template`。模板支持的附加设置由 `chat_template_kwargs` 传入。

### 3.3 多轮对话

Predictor 不保存会话历史。应用将上一轮回答加入 `messages`，下一轮传入完整历史：

```python
messages = [{"role": "user", "content": "北京有哪些适合孩子的景点？"}]
answer = predictor.predict(
    {"messages": messages}, max_new_tokens=128, do_sample=False,
)[0]["generated_text"]
print(answer)

messages.append({"role": "assistant", "content": answer})
messages.append({"role": "user", "content": "其中哪个适合雨天去？"})
answer = predictor.predict(
    {"messages": messages}, max_new_tokens=128, do_sample=False,
)[0]["generated_text"]
print(answer)
```

两轮复用同一个已加载模型，但每轮重新对完整历史执行 prefill。交互循环、历史截断和上下文长度管理
由应用负责；当前接口不会跨调用返回或复用 KV cache。

### 3.4 返回值

`predict()` 等整批输入处理完成后，一次性返回结果列表，不是逐 token 的流式接口。
每条结果包含以下字段：

| 字段 | 含义 |
| --- | --- |
| `id` | 请求 ID，缺省为原始输入位置 |
| `ordinal` | 本次调用内从零开始的输入位置 |
| `generated_text` | 只包含新增回答的文本，解码时跳过特殊 token |
| `prompt_tokens` | 有效输入 token 数，不含左 padding |
| `generated_tokens` | 实际生成 token 数，包含终止 EOS，不含生成后的补齐 PAD |
| `finish_reason` | `eos` 表示遇到 EOS，`length` 表示达到生成上限 |

底层 `GenerationResult` 还保留 `stop`，供原有 infer 自定义停止条件使用；Predict 当前不暴露该扩展接口。
例如 `max_new_tokens=0` 返回空回答和零个生成 token，停止原因为 `length`。

## 4. 独立命令行

在仓库根目录直接用 `python` 执行，不需要 `torchrun` 或训练 YAML：

```bash
python examples/predict/run_predict.py \
  --model /path/to/Qwen3-0.6B --device npu:0 --dtype bfloat16 \
  --batch-size 2 --bucket-by-length --max-new-tokens 128 \
  --no-do-sample --no-enable-thinking \
  --messages '[{"role":"user","content":"中国的首都是哪里？"}]' \
  --messages '[{"role":"user","content":"把 Good morning 翻译成中文。"}]'
```

普通文本使用 `--prompt`，也可重复传入：

```bash
python examples/predict/run_predict.py \
  --model /path/to/Qwen3-0.6B --device npu:0 --dtype bfloat16 \
  --max-new-tokens 32 --no-do-sample \
  --prompt '北京是' --prompt '上海是'
```

| 参数 | 行为 |
| --- | --- |
| `--model` | 必填，HF 模型目录或模型 ID |
| `--prompt` / `--messages` | 必须选择一种，两者互斥；均可重复传入 |
| `--device` | 默认当前设备；必须匹配自动检测到的后端 |
| `--dtype` | `auto`、`float32`、`float16`、`bfloat16`，默认 `auto` |
| `--attn-implementation` | 默认 `eager` |
| `--batch-size` / `--max-batch-tokens` / `--bucket-by-length` | 静态组批参数 |
| `--max-new-tokens`、`--temperature`、`--top-k`、`--top-p`、`--repetition-penalty` | 仅显式传入的选项覆盖模型生成配置 |
| `--do-sample` / `--no-do-sample` | 显式启用采样或贪心生成；省略时继承模型配置 |
| `--use-cache` / `--no-use-cache` | 显式控制 cache；省略时继承模型配置 |
| `--enable-thinking` / `--no-enable-thinking` | 向聊天模板传入对应布尔值 |
| `--seed` | 设置本次进程采样 RNG 的种子 |

NPU 环境选择 `npu:N`，CUDA 环境选择 `cuda:N`，纯 CPU 环境选择 `cpu`。
由于已有模型加载器按当前后端物化参数，CLI 提前拒绝跨后端设备请求，避免先在错误设备分配权重。
CLI 只支持单进程，发现 `WORLD_SIZE != 1` 会报错。输入格式和明显非法参数在加载权重前检查。

输出字段与 Python 接口一致，`id` 与 `ordinal` 为从零开始的输入位置，每条结果一行 JSON。
CLI 不创建结果文件，也不提供训练 DCP/`LATEST` 恢复入口。模型加载可以复用项目现有的 HF 权重读取器，
这与对外增加训练 checkpoint 恢复功能是两回事。

## 5. 生成配置如何生效

### 5.1 基础配置与本次覆盖项

Predict 对外接受 `transformers.GenerationConfig`，构造时按下面优先级选择并复制基础配置：

```text
显式传入 generation_config
  → 否则复制 model.generation_config
  → 否则由有效的 model.config 推导
  → 否则使用 HF 默认 GenerationConfig()
```

`model.config` 描述模型结构；`model.generation_config` 保存长度、采样和特殊 token 等生成设置。
显式提供的配置替代模型配置作为基础，不是仅把非默认字段补到模型配置上。

每次 `predict(..., **generation_kwargs)` 再复制这份基础配置，覆盖本次显式传入的字段，校验后转换成
已有的 `hyper_parallel.infer.GenerationConfig`。本次覆盖不会改变模型或 Predictor 的默认配置。
独立 CLI 也只传入用户明确指定的生成参数，避免 argparse 默认值覆盖模型官方设置。

```python
from transformers import GenerationConfig

defaults = GenerationConfig.from_pretrained(model_dir, local_files_only=True)
predictor = Predictor(model, tokenizer, generation_config=defaults)
results = predictor.predict("北京是", max_new_tokens=32, do_sample=False)
```

支持字段是 `max_new_tokens`、`max_length`、`do_sample`、`temperature`、`top_k`、`top_p`、
`repetition_penalty`、`use_cache`、`eos_token_id`、`pad_token_id`。
HF 配置包含更多参数；未知字段或启用当前不支持的功能会在前向前报错，不会静默忽略。

### 5.2 长度与特殊 token

- `max_new_tokens` 限制新增 token 数，优先于 `max_length`。
- 只有 `max_length` 时，每批新增预算为 `max_length - 本批最长 prompt 长度`，输入宽度包含 padding。
  所有批次都必须还有生成空间，长度检查在第一批前向之前完成。
- 两项确实都没有设置时，回退为最多生成 256 个新 token。继承的 HF 长度值仍会生效。
- 配置缺失的 EOS/PAD 从 tokenizer 补齐；PAD 仍缺失时尝试使用第一个 EOS。
  PAD 最终无法确定则报错。EOS 支持单个 ID 或多个 ID。
- 本次调用显式传入 `eos_token_id=None` 表示关闭 EOS 停止，不再从 tokenizer 补回。

希望生成预算不随 prompt 长度和组批方式改变时，使用 `max_new_tokens`。

## 6. 组 batch、随机数与 cache

### 6.1 静态组 batch

`encode_requests()` 先得到每条输入的 token 列表；`plan_batches()` 决定分组；`pad_batch()` 才实际补齐。
不拼接不同请求的正文，各条请求在 batch 中占独立的一行。

`batch_size` 限制请求数，`max_batch_tokens` 限制 `请求数 × 本批最长 prompt 长度`。
该预算包含输入 padding，不含后续生成 token，不能代替上下文长度或 KV cache 显存预算。
单条请求已超预算时直接报错，不自动截断。

`bucket_by_length=True` 将本次输入按长度从短到长排序后组批。例如长度为 `100、900、120、880`，
每批最多两条且 token 预算充足：

| 方式 | 两个 batch | 总 padding |
| --- | --- | --- |
| 输入顺序 | `(100, 900)`、`(120, 880)` | 1560 token |
| 按长度排序 | `(100, 120)`、`(880, 900)` | 40 token |

模型接收 `[batch, sequence]` 矩形张量，短输入在左侧补 PAD，mask 中 0 为 padding、1 为有效输入。
底层取最后位置的 logits 预测下一个 token，因此必须保证每行最后位置都是有效输入。
结果使用 `ordinal` 恢复原始顺序，排序不会改变输入和输出的对应关系。

一批完全生成结束后才处理下一批。提前结束的行保留在当前 batch 中，不动态补入新请求；这就是静态
batch 与 continuous batching 的区别。变长执行需要额外的底层支持，本次不提供。

### 6.2 RNG 的范围

`rng` 是 `torch.Generator`，用于控制采样随机数。它的设备应与采样张量一致：

```python
rng = torch.Generator(device="npu:0").manual_seed(42)
predictor = Predictor(model, tokenizer, rng=rng, batch_size=2)
results = predictor.predict(["北京是", "上海是"], max_new_tokens=32, do_sample=True)
```

同一个对象的随机状态会随着 batch 和多次调用持续推进。重新创建同种子的 RNG 可以重现相同执行条件
下的随机序列，但当前没有为每个请求独立派生 RNG；改变组批、顺序或进程分配可能改变回答。
`rng=None` 使用 PyTorch 默认随机数生成器，贪心生成不使用采样随机数。

### 6.3 KV cache 的范围

一次生成先对完整 prompt 执行 prefill，随后逐 token decode。
`use_cache=True` 且模型返回有效 cache 时，decode 复用之前的 Key/Value；关闭 cache 时重算当前完整序列。
Predict 不暴露跨调用的 cache 会话，也不管理多轮对话的 cache 生命周期。

## 7. 底层 token 接口

已经完成分词的调用方直接使用 `infer.generate()`。下面复用第 3 节的模型和 tokenizer：

```python
from hyper_parallel.infer import GenerationConfig as EngineGenerationConfig, generate

token_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": "中国的首都是哪里？"}],
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
)
input_ids = torch.tensor([token_ids], dtype=torch.long, device="npu:0")
config = EngineGenerationConfig(
    max_new_tokens=128,
    do_sample=False,
    eos_token_id=model.generation_config.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
    use_cache=True,
)
result = generate(
    model,
    input_ids,
    generation_config=config,
    attention_mask=torch.ones_like(input_ids),
    return_dict=True,
)
start = result.prompt_lengths[0].item()
count = result.generated_lengths[0].item()
completion = result.sequences[0, start:start + count].cpu().tolist()
print(tokenizer.decode(completion, skip_special_tokens=True))
```

签名为 `generate(model, input_ids, generation_config=None, attention_mask=None, *, return_dict=False)`。
带 padding 的批量输入必须提供相同形状、连续左 padding 的二值 mask，各行至少有一个有效 token。
这个入口使用 HyperParallel 原有引擎配置，不自动读取 HF 模型或 tokenizer 的生成元数据；
历史默认值仍为 EOS `2`、PAD `0`，应显式设置适合模型的值。

默认返回 Tensor；`return_dict=True` 返回 `GenerationResult`：

| 字段 | 含义 |
| --- | --- |
| `sequences` | 去除输入左 padding 后的 prompt 与新增 token，不同行最终在右侧补齐 |
| `prompt_lengths` | 每条输入有效长度 |
| `generated_lengths` | 每条实际生成长度，包含终止 EOS、不含补齐 PAD |
| `finish_reasons` | 每条的 `eos`、`length` 或底层自定义停止 `stop` |

新增内容位于 `[prompt_length:prompt_length + generated_length]`。
PAD 与 EOS 可以相同，不能靠扫描 PAD 的位置推断真实生成长度。
本次没有增加 MindFormers 风格的 `model.generate()` 包装；原生 HF 模型自带的 `model.generate()`
仍执行 HF 生成循环，与 `hyper_parallel.infer.generate()` 是两个入口。

## 8. 为什么需要修改已有 infer 和模型加载代码

Predictor 复用现有生成循环和权重加载器，只补充文本接口正确工作所必需的行为：

| 改动 | 原因及边界 |
| --- | --- |
| infer 可选返回 `GenerationResult` | 明确记录每条请求的新增长度和停止原因；默认 Tensor 返回方式不变 |
| 左 padding 校验与长度处理 | 批量输入长度不同，必须正确截取有效 prompt 和回答；拒绝右 padding 或空行 |
| 采样传入 `rng` | 使用调用方控制的随机状态；`None` 仍走默认 RNG |
| 重复惩罚排除 padding 历史 | padding 不是用户实际输入，不能仅因补齐就惩罚对应 token，尤其 PAD=EOS 时 |
| 延迟加载路径读取 HF `generation_config.json` | 模型通过 `from_config` 构建再加载权重时，也要保留官方采样与停止设置 |
| `to_empty()` 前后保留已有参数别名 | 防止共享 embedding 与输出层权重在 meta 参数物化时断开，兼容只保存一份共享权重的 checkpoint |

HF 生成配置文件缺失时保留模型构造得到的配置；已有文件损坏或无法解析时不静默回退。
Predictor 自身只读取内存中的配置，不做文件或网络访问。

参数别名修复只恢复进入物化函数时已经指向同一个 `Parameter` 的属性，不重新调用 `tie_weights()`
强制绑定已被并行处理分开的参数，也不复制整份权重。原有非持久 buffer 的保护逻辑保留。
相应测试覆盖只保存一份 embedding 的真实小 Qwen3 权重加载，以及独立参数不被错误重绑。

## 9. 验证与实际结果

2026-12-02 将独立 Predictor/CLI 实现对齐主干 `bad20b589691` 后完成以下本地验收。
受测提交为 `5481dc447690`，以下计数来自这次重基线后的实际运行：

| 验证 | 结果 | 覆盖内容 |
| --- | --- | --- |
| CPU 单元与回归 | 405 passed，339 subtests；43.72 秒 | 请求、组批、HF 配置、生成、加载与相关 Trainer 回归 |
| CPU E2E 与 infer 兼容 | 46 passed；43.03 秒 | 真实小模型和既有生成接口行为 |
| NPU E2E | 4 passed；双卡，105.40 秒 | Qwen3/Qwen3-MoE 贪心对齐 HF，cache 开关，配置继承，独立进程，CLI 加载 |
| 官方 Qwen3-0.6B NPU CLI | 3 条请求全部完成；单卡，24.93 秒 | BF16、eager、单进程 `python` 启动，回答与前次验证一致 |
| 静态检查 | 通过 | pylint、代码风格、diff 格式和文档链接检查 |

官方权重的三条输出分别是“中国的首都是北京。”、“Today's weather is very good.”、“现在一共有5个苹果。”，
生成 token 数分别为 6、8、8，均因 EOS 停止。该次 CLI 运行未在工作目录创建新文件。
验收记录见 [PR #1691 的测试记录](https://github.com/mindspore-ai/hyper-parallel/pull/1691)。
CPU 单元回归、CPU E2E、NPU E2E 日志分别记录 6、5、5 条 warning。

系统测试使用两层 FP32 小模型与合成数据。它们验证生成语义和接口一致性；官方 Qwen3-0.6B 的 BF16
实跑另外验证真实权重加载与回答。上述结果不覆盖完整尺寸 Qwen3-MoE 权重、量化或任意并行组合。
多进程测试中的请求切分、进程组初始化和结果收集由测试调用方实现，不是 Predictor/CLI 的自动功能。

主要复验入口：

```bash
python -m pytest -q tests/ut/infer tests/ut/predict
python -m pytest -q tests/ut/auto_models/_transformers
python -m pytest -q tests/torch/predict/test_predict_e2e.py
```

最后一条包含需要真实设备与匹配后端的系统测试。CPU 通过不能替代 NPU 验收。

### 9.1 目录迁移补充验证

2026-12-02 将文本接口迁至 `hyper_parallel/infer/predict/` 后，补充以下本地验证。
这些是目录迁移的复验结果，与上面的功能验收分别记录，不累加重复测试计数。
受测代码对应提交 `2f9714ac`。本次复验环境为 Python 3.11.6、PyTorch 2.9.1、Transformers 5.16.1；
NPU 环境另使用 torch_npu 2.9.1。

| 验证 | 结果 |
| --- | --- |
| CPU 回归 | 47 passed，81 subtests |
| NPU E2E | 4 passed；双卡，91.88 秒 |
| 独立 wheel 安装 | 43 passed，81 subtests：CLI 7 项，Predictor 与 generation 36 项 |

CPU 环境的回归命令：

```bash
python -m pytest -q tests/ut/predict tests/ut/infer tests/torch/predict/test_predict_e2e.py -p no:cacheprovider
```

在匹配的 NPU 环境中选择两张空闲卡后执行：

```bash
python -m pytest -q tests/torch/predict/test_predict_e2e.py -p no:cacheprovider
```

在独立环境安装构建的 wheel 后，将测试文件复制到源码检出目录之外，在该目录分别执行以下两条命令，
确认导入路径指向已安装的包，分别得到 7 项和 36 项通过：

```bash
python -m pytest -v tests/ut/predict/test_cli.py -p no:cacheprovider
python -m pytest -v tests/ut/predict/test_predictor.py tests/ut/infer/test_generation.py -p no:cacheprovider
```

wheel 中新包包含 5 个 Python 文件，旧 `hyper_parallel.predict` 包不存在。
导入与架构扫描均使用独立环境中实际安装的包路径，确认扫描覆盖新包源码。
补充验证记录见 [PR #1691 的测试记录](https://github.com/mindspore-ai/hyper-parallel/pull/1691)；
以上本地验证结果不表示 PR CI 已通过。

## 10. 变更记录

| 日期 | 变更 |
| --- | --- |
| 2026-12-02 | 将文本接口迁至 `hyper_parallel/infer/predict/`，同步导入路径与架构图；补充独立 wheel、CPU 和 NPU 验证；拆分默认英文设计与对应中文设计，更新双语导航。 |
