# Predict 复用训练前向

[打开 HTML 阅读版](./predict_training_forward.zh.html) · [代码实现详解与多卡并行推理](./predict_implementation.zh.md)

## 从训练配置创建 Predictor

在独立进程中从仓库根目录运行下面的 Qwen3 示例，将 `/models/qwen3` 换成本地 Qwen3-0.6B 权重和分词器所在目录。
创建一次 `predictor`，后续请求可以反复调用 `predict()`。

```python
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.predict import build_predictor

config = load_training_config(
    "hyper_parallel/models/qwen3/recipe/qwen3.yaml",
    cli_overrides=[
        "--model.pretrained_model_name_or_path=/models/qwen3",
        "--model_init_dtype=bfloat16",
    ],
)
predictor = build_predictor(
    config, device="npu:0", batch_size=3,
    chat_template_kwargs={"enable_thinking": False},
)
```

### 第一步　解析训练配置

`load_training_config(config_file, cli_overrides=()) -> TrainerConfig`

- `config_file` 是训练 YAML 的路径，接受字符串或 `Path`。函数解析并校验配置，此时尚未加载模型权重。
- `cli_overrides` 是可选的字符串序列。每项用 `--字段路径=值` 覆盖一个配置项，值按 YAML 规则解析。
  示例只在本次调用中替换模型目录和初始化精度，原 YAML 文件保持不变。

### 第二步　构建预测器

`build_predictor(config, *, device=None, tokenizer=None, parallel=False, **predictor_kwargs) -> Predictor`

- `config` 使用上一步返回的 `TrainerConfig`。工厂默认按训练配置构建单设备完整模型和 `dataloader.get_batch`，
  将模型切到评估模式，无需创建 Trainer、训练数据集或优化器。
- `device` 指定模型和输入所在设备，省略时使用当前训练后端的设备。`tokenizer` 可传已有实例，
  省略时按 `dataset.model_assets.tokenizer` 构建。
- `parallel=True` 按配方创建推理网格。先初始化进程组，每个副本内的所有进程传相同请求。[查看四卡启动示例](./predict_implementation.zh.md#多卡推理如何运行)
- `predictor_kwargs` 传给 `Predictor`。示例将每批请求数上限设为 3，并通过 Qwen3 的对话模板参数关闭思考模式。
  `max_new_tokens`、`do_sample` 等生成参数在调用 `predict()` 时传入。

**权重来源**　示例使用模型目录中的基础权重。要恢复完整 DCP 检查点，可在 `cli_overrides` 中追加
`"--checkpoint.restore_from=/checkpoints/global_step_100"`，或同时指定
`"--checkpoint.checkpoint_dir=/checkpoints"` 和 `"--checkpoint.restore_from=LATEST"`。
后者查找最新的完整检查点。只恢复模型权重，找不到指定检查点时会报错。

## 请求格式与返回值

调用 `predictor.predict(inputs, **generation_kwargs)`。
下例中的 `text`、`prompt`、`chat` 均可单独传入，也可合成一个列表。

```python
text = "星期一、星期二、星期三、"
prompt = {"id": "sum", "prompt": "1 + 1 = 2\n2 + 2 = 4\n3 + 3 ="}
chat = {
    "id": "fruit",
    "messages": [
        {"role": "user", "content": "我有 3 个苹果。"},
        {"role": "assistant", "content": "你有 3 个苹果。"},
        {"role": "user", "content": "又买了 2 个，现在一共有几个？"},
    ],
}

results = predictor.predict(
    [text, prompt, chat], max_new_tokens=32, do_sample=False, use_cache=False
)
for item in results:
    print(item["id"], item["generated_text"])
```

- **纯文本**用 `predictor.predict(text, max_new_tokens=32)` 续写星期序列，等价于传入 `{"prompt": text}`。
- **prompt 字典**用 `predictor.predict(prompt, max_new_tokens=32)` 续写算式，保留业务 `id`。
  纯文本和 `prompt` 都要求非空，直接分词，不套用对话模板。
- **messages 字典**用 `predictor.predict(chat, max_new_tokens=32)` 继续多轮对话。
  `messages` 是非空的对话历史列表，每条消息用 `role` 和 `content` 表示角色和文本。
  分词器应用对话模板，生成下一条助手回复。分词器没有模板时，构建预测器需传入 `chat_template`。

每个请求字典只能包含 `prompt` 和 `messages` 中的一项。`id` 可以是非空字符串或整数，同一次调用中必须唯一。
省略时默认使用从 0 开始的输入序号。共享训练输入时默认 `use_cache=False`，显式开启会报错。

即使只传一条请求，返回值也是列表，可用 `results[0]["generated_text"]` 读取第一条生成文本。
每条记录还包含请求标识 `id`、输入序号 `ordinal`、输入和生成 token 数 `prompt_tokens`、`generated_tokens`，以及停止原因 `finish_reason`。

上例使用 Qwen3-0.6B 实测，按输入顺序得到以下结果，前两条仅展示开头。

| 输入 | 返回的 `id` | `generated_text` |
| --- | --- | --- |
| 纯文本 | `0` | 星期四、星期五、星期六、星期日…… |
| `prompt` 字典 | `"sum"` | `6` 后换行，接着是 `4 + 4 = 8`…… |
| `messages` 字典 | `"fruit"` | 现在一共有 5 个苹果。 |

## 整体设计

1. **构建和加载**　训练与预测共用模型构建参数、分词器、权重加载器和 `dataloader.get_batch`。
2. **输入构造**　从 `TextParallelBatch` 提取共用逻辑。每一步将完整 token 序列交给
   `get_batch.build_prediction_inputs(input_ids)`，按训练规则生成位置、注意力掩码和模型扩展字段。
   每条请求独立，只合并等长请求，避免填充污染上下文。V4.1 沿用 `packed_seq_params`，不生成稠密掩码。
3. **生成**　沿用现有采样、停止和结果排序。每步在 `eval` 和无梯度模式下执行原模型的全量前向，
   跳过标签和损失计算，取每条请求最后一个位置的 logits。模型无需实现增量接口。
4. **扩展**　共享前向内的 Engram、RoPE 等改动自动生效。新增输入由共享的运行时适配器构造。
   仅训练时开启的分支、损失和参数更新不属于推理路径。

## 验证结果与适用范围

在 Ascend 910B3 上使用 BF16 验证了单设备完整文本模型。保留 40 层结构的 DeepSeek V4.1 缩小模型完成
36 次前向对比，Qwen3-0.6B 预训练权重完成 4 步对比。相同配置、权重和输入下，训练与预测的 logits
最大绝对误差为 0。调整 RoPE 或清零 Engram 权重后，两条路径的输出同步变化。

V4.1 通过的配置使用原生稀疏注意力，部分测试保留 CANN 索引器。全融合注意力在所测的 CANN 9.1.0 和
9.2.1 环境中均遇到算子参数限制。多卡对照覆盖了 Qwen3-0.6B 的 TP 和 CP×TP，以及 V4.1 缩小模型的 CP×EP。尚未验证 V4.1 全量权重，训练专属行为及跨设备数值不保证逐位一致。
