# 文本预测

[English](predict.md) | **简体中文**

完整加载示例、模块职责和实测范围见 [Predict 设计方案](../design/predict_design.zh.md)。

`Predictor` 接收内存中的文本，直接返回生成结果列表。调用方提供已经加载的模型和 tokenizer。
独立的 [CLI 示例](../../examples/predict/run_predict.py) 负责准备这两个对象，再打印返回结果。
已有模型和 CLI 入口均可独立使用。也可以通过训练配置加载完整模型，见下文。

当前已验证完整放在单设备上的原生 Qwen3 和 Qwen3-MoE 小模型结构，以及官方 Qwen3-0.6B 权重。
应用可以启动多个独立进程，每个进程持有完整模型副本并处理各自输入。
模型并行、参数分片生成、量化及替换算子组合需要单独接入和验证，不能由训练支持情况推导生成能力。

## Python 接口

先加载模型及其 tokenizer。下面使用本地 Qwen3-0.6B 权重和单张 NPU；先选择设备，已有加载器在当前设备
物化权重：

```python
import torch
import torch_npu
from transformers import AutoTokenizer

from hyper_parallel.models import HyperAutoModelForCausalLM

model_dir = "/path/to/Qwen3-0.6B"
torch.npu.set_device(0)
tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
model = HyperAutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    local_files_only=True,
).eval()
```

随后创建 Predictor，可以多次复用已加载的模型：

```python
from hyper_parallel.infer.predict import Predictor

predictor = Predictor(
    model,
    tokenizer,
    batch_size=2,
    bucket_by_length=True,
    chat_template_kwargs={"enable_thinking": False},
)
results = predictor.predict([
    {"id": "plain", "prompt": "介绍一下北京。"},
    {"id": "chat", "messages": [{"role": "user", "content": "中国的首都是哪里？"}]},
], max_new_tokens=128, do_sample=False)
print(results[0]["generated_text"])
```

构造函数为：

```text
Predictor(model, tokenizer, generation_config=None, *, device=None, rng=None, batch_size=1,
          max_batch_tokens=None, bucket_by_length=False, chat_template=None,
          chat_template_kwargs=None)
```

`predict(inputs, **generation_kwargs)` 接受单个 prompt 字符串、单个请求字典，或由字符串和请求字典组成的列表。
请求字典必须包含 `prompt` 或 `messages` 中的一个，可选 `id` 为不重复的字符串或整数。
缺失 ID 使用本次调用中从零开始的输入序号。重复 ID、空白 prompt 和非法消息会在生成前报错。
`predict([])` 直接返回 `[]`。

`messages` 包含完整对话历史，生成的是下一条 assistant 回复。默认使用 tokenizer 自带的聊天模板，
也可通过 `chat_template` 传入 Jinja 模板覆盖；tokenizer 没有模板时必须显式提供。
`chat_template_kwargs` 传入模板参数，例如 Qwen3 的 `enable_thinking`。
普通 `prompt` 直接分词，不自动套对话模板。

模型需要预先加载到执行设备上。默认情况下，`Predictor` 在模型参数所在设备创建输入张量。
可通过 `device` 指定输入设备，通过 `rng` 传入采样使用的 `torch.Generator`；指定设备不会自动搬运模型。
随机数生成器的状态会在多次采样调用间持续推进。`Predictor` 不负责创建或搬移模型、配置并行策略、
恢复训练 checkpoint。

## 从训练配置启动独立推理

使用 `load_training_config` 读取训练 YAML，再用 `build_predictor` 构建模型、分词器和输入构造器。
工厂在当前进程中调用配方指定的模型加载函数，无需启动 Trainer。
如需恢复训练保存的完整 DCP 权重，指定检查点目录或 `LATEST`。后者在 `checkpoint.checkpoint_dir`
下查找，未找到时会报错。无需训练数据集或优化器。

```python
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.predict import build_predictor

config = load_training_config("train.yaml", ["--checkpoint.restore_from=/path/to/checkpoint"])
predictor = build_predictor(config, batch_size=2)
results = predictor.predict(["介绍一下北京", "介绍一下上海"], max_new_tokens=32)
```

默认构建单设备完整模型，算子和存储设置需与设备兼容。
多卡推理先初始化进程组，再调用 `build_predictor(config, parallel=True)`。
同一副本的所有进程提交相同的输入和生成参数。[四卡示例](../design/predict_implementation.zh.md#多卡推理如何运行)
每步使用 `use_cache=False` 执行完整前缀的前向计算，只合并等长请求。
配方中的 `dataloader.get_batch` 负责生成 Attention Mask、Position IDs 和模型扩展字段。
在线文本每条请求作为一个文档，离线文本沿用训练的 EOD 规则。

详见 [Predict 复用训练前向](../design/predict_training_forward.zh.md)。

## 返回结果与多进程职责

每条输入返回一个字典，列表顺序与本次输入顺序一致：

```json
{"id":"plain","ordinal":0,"generated_text":"北京是中国的首都。","prompt_tokens":8,"generated_tokens":9,"finish_reason":"eos"}
```

以上 token 数仅作示意。`ordinal` 是本次调用内从零开始的输入位置，即使提供了自定义 ID 也如此。
`generated_tokens` 包括停止 EOS，不包括补齐 PAD；文本解码会去掉特殊 token。
`finish_reason` 为 `eos` 或 `length`：达到生成长度上限对应 `length`。
底层结果类型还保留 `stop`，用于原有 infer 的自定义停止条件；Predict 当前不暴露自定义停止条件。

每个 Python 进程只处理调用方传给它的输入。`Predictor` 不负责 DP 请求分配、跨进程结果汇总或失败同步；
开发者负责分配请求、收集结果以及需要时自行保存。每个请求只生成一个结果，不支持多个候选（`n > 1`）
或断点续跑。改变 batch 组成、执行顺序或进程分配可能改变采样答案，当前不保证请求级 RNG 独立性。

## 命令行使用

在仓库根目录运行 [独立示例](../../examples/predict/run_predict.py)，传入 HF 模型目录或模型 ID。
脚本通过 `HyperAutoModelForCausalLM.from_pretrained` 加载权重，加载 tokenizer，创建 `Predictor`，
然后将结果逐条打印为 JSON：

```bash
python examples/predict/run_predict.py \
  --model /path/to/Qwen3-0.6B --device npu:0 --dtype bfloat16 \
  --batch-size 2 --max-new-tokens 128 --no-do-sample \
  --prompt '介绍一下北京。' --prompt '把 Good morning 翻译成中文。'
```

对话输入使用 `--messages`，由 tokenizer 应用聊天模板：

```bash
python examples/predict/run_predict.py \
  --model /path/to/Qwen3-0.6B --device npu:0 --dtype bfloat16 \
  --max-new-tokens 128 --no-do-sample --no-enable-thinking \
  --messages '[{"role":"user","content":"中国的首都是哪里？"}]'
```

每个 `--prompt` 表示一个文本请求，每个 `--messages` 表示一个 JSON 数组形式的完整对话，均可重复传入；
两种参数互斥。普通文本直接分词，聊天消息应用模板。`--no-enable-thinking` 是 Qwen3 的模板选项，
不是所有模型都支持的通用参数。

脚本采用单进程、单设备方式执行，无需 `torchrun` 或初始化进程组，不自动进行 DP 请求分配。
`--device` 需与自动检测到的后端一致：NPU 环境使用 `npu:N`，CUDA 环境使用 `cuda:N`，
纯 CPU 环境使用 `cpu`；省略时使用当前设备。`--dtype` 默认为 `auto`，沿用 HF 模型配置中的精度；
注意力实现默认为 `eager`。

生成选项只覆盖显式传入的字段，其他值沿用模型的 HF 生成配置。例如 `--no-do-sample` 使用贪心生成，
`--seed` 可设置本进程采样 RNG 的种子。`--batch-size`、`--max-batch-tokens`、`--bucket-by-length`
控制静态组批。完整参数见 `python examples/predict/run_predict.py --help`。

示例无需训练 YAML 或数据集，不提供 DCP/`LATEST` 恢复入口。返回结果按输入顺序打印，`id` 与 `ordinal`
都是从零开始的输入位置。是否捕获标准输出或保存结果由调用方决定，预测不创建结果文件。

## 批量生成、分桶与 KV cache

[`batch_size`](../../hyper_parallel/infer/predict/batching.py) 是当前进程每个 batch 的请求数上限。
`bucket_by_length=True` 会将本次输入按编码后的 prompt 长度从短到长排序，然后组批。
模型输入是 `[请求数, 本批最长 prompt 长度]` 的矩形张量，短输入在左侧补 padding，
`attention_mask` 标记有效位置。返回结果仍恢复本次输入顺序。

例如四条请求长度为 `100、900、120、880`，每批最多两条，且 token 预算充足：

| 组批方式 | 两个 batch | 总 padding |
| --- | --- | --- |
| 输入顺序 | `(100, 900)`、`(120, 880)` | 1560 token |
| 按长度排序 | `(100, 120)`、`(880, 900)` | 40 token |

`max_batch_tokens` 约束 `batch 请求数 × 本批最大 prompt 长度`，包括 prompt padding，不包括后续生成 token。
因此单批可能达不到 `batch_size`；单个请求超预算会报错，不静默截断。
`max_new_tokens` 另行限制每条请求的新生成 token 数。prompt 预算不能代替模型上下文长度或 KV cache 显存限制。

当前是静态批处理：整批生成结束后再处理下一批，提前结束的请求仍保留在当前 batch 中，不中途换入新请求。
Continuous batching 尚未实现；是否需要 padding 也取决于底层是否支持变长序列执行。

原有生成路径支持 `use_cache=True`，在一次生成过程中复用 Key/Value，也可以关闭。
不同 predict 调用不共享 KV cache。实现多轮对话时，调用方维护 `messages` 列表，每轮追加用户消息，
执行 `predictor.predict({"messages": messages})`，再把返回的 `generated_text` 作为 assistant 消息加入历史。
可以复用已加载模型，但每轮都会对完整历史重新执行 prefill。交互循环和历史长度管理由调用方负责。

## 生成配置

Predict 直接使用 Hugging Face 的 `transformers.GenerationConfig`。未显式传入时，构造函数复制
`model.generation_config`；模型没有该属性时从 `model.config` 推导，再没有则使用 HF 默认配置。
`model.config` 主要描述模型结构，`generation_config` 专门保存生成参数。
继承的内容包括模型的 `do_sample`、`temperature`、`top_k`、`top_p` 等设置，不只是特殊 token ID。
每次调用都可以覆盖个别字段，不修改模型或 Predictor 保存的默认配置：

```python
results = predictor.predict("介绍一下北京。", max_new_tokens=128, do_sample=False)
```

也可以显式提供 HF 配置，作为替代模型生成配置的基础：

```python
from transformers import GenerationConfig

config = GenerationConfig.from_pretrained(model_dir)
predictor = Predictor(model, tokenizer, generation_config=config)
results = predictor.predict("介绍一下北京。", max_new_tokens=128)
```

上例由调用方先加载配置。HyperParallel 的 HF 模型加载入口也会在延迟加载权重的路径读取
`generation_config.json`，避免通过 `from_config` 创建模型时遗漏官方生成设置。
Predictor 本身不读取模型或配置文件。

每次调用复制基础配置、应用显式覆盖项、校验支持范围，再转换成已有的 HyperParallel 引擎配置。
独立 CLI 也只把显式传入的生成选项作为覆盖项，不增加另一套公开参数类或 Runtime 包装类。

当前支持 `max_new_tokens`、`max_length`、`do_sample`、`temperature`、`top_k`、`top_p`、
`repetition_penalty`、`use_cache`、`eos_token_id` 和 `pad_token_id`。
启用 beam search、多个返回候选等尚未实现的功能会在模型执行前报错。
接受 HF 配置不表示实现 HF 的全部生成能力，也不表示改用 HF 的生成算法。

`max_new_tokens` 优先于 `max_length`。只有 `max_length` 时，新 token 预算为
`max_length - 本批最长 prompt 长度`，计算的输入宽度包含左侧 padding。
所有 batch 都必须还有生成空间；即使后面的 batch 才超限，也会在第一次前向前报错。
两项长度确实都未设置时，回退为最多生成 256 个新 token；从 HF 配置继承的长度仍会生效。
希望生成预算不随 prompt 长度和组批变化时，优先使用 `max_new_tokens`。

缺失的特殊 token ID 可从 tokenizer 补齐，PAD 仍缺失时可回退到第一个 EOS ID；支持多个 EOS ID。
本次调用显式传入 `eos_token_id=None` 表示关闭 EOS 停止，不再从 tokenizer 补回。
PAD 仍无法确定时，需要在生成前显式设置。

## 模块边界与张量输入

文本接口位于 `hyper_parallel/infer/predict/`，调用同一 `infer/` 包内的底层 `infer.generate`。
从 `hyper_parallel.infer.predict` 导入 Predictor，`hyper_parallel.infer` 不额外导出该类。
这两层均不导入 Trainer，Trainer 也不负责分发预测任务。Python 调用方或独立 CLI 通过已有模型接口
加载模型和 tokenizer；`Predictor` 校验和组批请求，调用 `infer.generate`，解码 completion，再返回字典列表。
已经自行完成分词与 padding 的调用方，可以使用下面的 token 张量接口：

```python
from hyper_parallel.infer import GenerationConfig, generate

config = GenerationConfig(max_new_tokens=128, eos_token_id=tokenizer.eos_token_id,
                          pad_token_id=tokenizer.pad_token_id)
result = generate(model, input_ids, generation_config=config, attention_mask=mask, return_dict=True)
```

直接调用 `infer.generate` 时使用 `GenerationConfig`，不会自动读取模型或 tokenizer 的特殊 token。
默认值仍为 EOS `2`、PAD `0`，调用方需根据模型设置。`GenerationConfig(eos_token_id=None)` 表示关闭 EOS 停止；
这个底层配置与 `transformers.GenerationConfig` 是不同类型，原有的位置参数和关键字 `generation_config` 调用方式均保留。

默认返回 Tensor；`return_dict=True` 返回 `GenerationResult`，包含 `sequences`、`prompt_lengths`、
`generated_lengths` 和 `finish_reasons`。长度和停止原因由生成循环记录，使 Predict 可以准确截取各条 completion，
即使 PAD 与 EOS 使用相同 token 也不会混淆真实生成内容与补齐部分。
本次没有给 `model.generate` 新增 MindFormers 风格的便捷关键字参数。
原生 Hugging Face 模型的 `model.generate(...)` 执行 Hugging Face 的生成循环，
与 HyperParallel 的 `infer.generate` 是两个不同入口。

## 验证入口

```bash
python -m pytest -q tests/ut/infer tests/ut/predict
python -m pytest -q tests/torch/predict/test_predict_e2e.py
```

系统测试使用真实两层随机初始化 FP32 小模型和合成数据；不能据此推导全尺寸模型、BF16、
量化或替换算子组合的正确性。系统测试需要匹配的真实设备与后端，CPU 测试不能替代 NPU 验收。
官方 Qwen3-0.6B BF16 权重的 NPU 实跑结果和本次回归计数另见
[设计方案的验证记录](../design/predict_design.zh.md#9-验证与实际结果)。
