# Qwen4-MoE

[English](README.md) | 中文

[模型实现](modeling_qwen4_moe.py)支持文本解码器（`qwen4_moe_text`）和图文模型（`qwen4_moe`）。
传入 `model_factory=build_model` 后，解码器、MoE 和超连接使用 HyperParallel 的实现。
省略该参数时使用 Hugging Face 原生模型。模型在 meta 设备上构建后，适配器会重建文本和视觉旋转位置编码的缓冲区。
PLE 哈希表和偏移量从权重文件加载。Transformers 负责处理编号的 n-gram 分片和融合专家权重布局。主模型不加载独立的 MTP 权重。

模型使用 HyperParallel 的门控增量网络、稀疏注意力、门控残差、路由、分组专家、SwiGLU 和语言模型输出层。
PLE 和视觉模块也使用 HyperParallel 算子。Transformers 提供配置、权重转换、输入预处理和输出处理。
请使用无填充、无拼接的样本，并设置 `use_cache=False`。为支持 PLE 空洞卷积和较小的注意力头维度，
示例对卷积、GDN 和 RoPE 使用 native 后端，其余算子按后端分发。

## 运行小模型训练示例

仓库默认锁定的 Transformers 5.19 尚不支持该模型。请在独立的 Python 3.12 环境中使用示例提供的版本覆盖文件。
该文件会覆盖基础依赖指定的 Transformers 版本上限。在昇腾设备上，请使用匹配的 TorchNPU 和 CANN 环境。

```bash
demo=examples/training_demo/qwen4_moe_exp
uv --no-config venv --python 3.12 .venv-qwen4
source .venv-qwen4/bin/activate
uv --no-config pip install --overrides "$demo/override.txt" -e . torch==2.10.0 pytest
OMP_NUM_THREADS=2 python "$demo/train.py" --steps 3 --output /tmp/qwen4-tiny
python "$demo/train.py" --checkpoint /tmp/qwen4-tiny --steps 1
python -m pytest -q tests/ut/models/qwen4_moe_exp
```

[示例](../../../examples/training_demo/qwen4_moe_exp/train.py)用一个合成批次训练两层模型，
覆盖线性注意力、索引注意力、超连接、PLE、路由专家和共享专家。重新加载权重时会新建优化器。小模型仅用于功能验证。

## 检查发布权重

仅下载配置和索引即可检查权重布局。

```bash
hf download Qwen/Qwen4-35B-A3B config.json model.safetensors.index.json --local-dir /tmp/qwen4-layout
python examples/training_demo/qwen4_moe_exp/check_layout.py /tmp/qwen4-layout
```

若需加载完整的本地图文模型，请确保主机内存足以容纳全部权重和转换缓冲区，然后使用图文入口。

```python
from hyper_parallel.models import HyperAutoModelForImageTextToText
from hyper_parallel.models.qwen4_moe_exp.modeling_qwen4_moe import build_model

model = HyperAutoModelForImageTextToText.from_pretrained(
    "/path/to/Qwen4-35B-A3B", model_factory=build_model, attn_implementation="eager",
    config_overrides={"text_config": {"use_cache": False}}, local_files_only=True, trust_remote_code=False,
)
```

[布局检查](../../../examples/training_demo/qwen4_moe_exp/check_layout.py)匹配了 1,435 个条目，
其中包含 128 个 PLE 分片，另排除了 31 个 MTP 条目。此检查仅核对名称和分片覆盖情况。
CPU 测试覆盖小尺寸图像输入、文本模型与原生实现的一致性及本地权重加载。
文本示例还在单张 Ascend 910B3 上验证了 TorchNPU 分组矩阵乘、token 重排、SwiGLU 和 RMSNorm，未涉及分布式训练。

## 使用 VLMTrainer 进行对话微调

[训练配置](recipes/train_vl.yaml)通过 [train_vl.py](../../../scripts/train_vl.py) 启动
`VLMTrainer`。`HyperAutoModelForImageTextToText.from_pretrained` 将权重配置传给本地
`build_model`，加载完整的视觉编码器和语言解码器。纯文本对话跳过视觉前向计算。
Omni 仅监督最后一条助手回复，屏蔽提示词和图像位置。

请准备完整的本地权重，并安装 `datasets`、Pillow 和与 PyTorch 匹配的 torchvision。
使用同一版本的处理器配置和 `tokenizer-compat` 文件创建独立的处理器目录。
配置直接使用 Transformers 5.27.1 的原生 `Qwen3VLProcessor`，无需执行模型仓库中的代码。

```bash
export MODEL_DIR=/path/to/Qwen4-35B-A3B
export PROCESSOR_DIR=/path/to/new-processor-directory
mkdir -p "$PROCESSOR_DIR"
cp "$MODEL_DIR"/{config,processor_config,preprocessor_config,video_preprocessor_config}.json "$PROCESSOR_DIR/"
cp "$MODEL_DIR"/tokenizer-compat/{tokenizer.json,tokenizer_config.json,chat_template.jinja} "$PROCESSOR_DIR/"
```

JSONL 文件的每行包含一段完整对话。下面是一条纯文本样本。

```json
{"messages":[{"role":"user","content":[{"type":"text","text":"What is the capital of France?"}]},{"role":"assistant","content":[{"type":"text","text":"Paris."}]}]}
```

图文对话中的相对图像路径以 JSONL 文件所在目录为基准。

```json
{"messages":[{"role":"user","content":[{"type":"image","image":"scene.png"},{"type":"text","text":"Describe the scene."}]},{"role":"assistant","content":[{"type":"text","text":"A boat on a lake."}]}]}
```

每个微批使用一条无填充、无拼接的样本，图像展开后的序列长度也须在 `max_seq_len` 以内。
同一步的所有 FSDP 进程应使用相同模态，以保持视觉分支集合通信顺序一致。可分别准备纯文本和图文文件。
根据数据量调整 `training.max_steps`（默认上限为 100 步），并使全局批量与数据并行度匹配。

```bash
torchrun --standalone --nproc-per-node=8 scripts/train_vl.py \
  hyper_parallel/models/qwen4_moe_exp/recipes/train_vl.yaml \
  --model.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.model_assets.pretrained_model_name_or_path="$PROCESSOR_DIR" \
  --dataset.data_path=/path/to/messages.jsonl
```

该示例使用八路 FSDP、BF16 计算、FP32 梯度归约和全层激活重计算。
标准加载器将发布权重中的 128 个 n-gram 分片合并为模型内的 PLE 表。
`model.freeze_config` 仅冻结这张表，其余参数可训练。删除该项可一同训练表参数。
即使冻结，FSDP 聚合时每张卡上的完整 BF16 表仍需约 38.15 GiB 显存。

配置通过 `optimizer.swap.enabled` 在两次更新之间将符合条件的 AdamW 状态卸载到主机。
按可训练参数的两份 FP32 矩估算，八个进程合计需为此预留约 264 GiB 主机内存，
还需为权重转换和临时缓冲区留出空间。以上估算依据发布模型的参数形状，
正式训练前请在目标硬件上验证内存和显存余量。
