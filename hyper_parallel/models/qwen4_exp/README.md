# Qwen4 Exp 并行训练指南

对照实现为 Transformers 5.24.1
的 `transformers.models.qwen4_exp`。该版本超出本仓库默认的 Transformers 版本范围，建议用独立环境。
仅在实际加载模型时导入对应的 Transformers 模块。

## 目录结构

| 入口 | 职责 |
| --- | --- |
| [adapter/vlm.py](adapter/vlm.py) | 组装视觉塔、文本解码器、输出头和可选 MTP |
| [adapter/registration.py](adapter/registration.py) | 注册模型，声明布局、物化和验证入口 |
| [adapter/](adapter/) | 模型专属的注意力、路由、视觉、MTP、权重转换与批处理 |
| [recipes/train.yaml](recipes/train.yaml) | 四卡 FSDP4 + CP2 + EP2 训练 |
| [adapter/validation.py](adapter/validation.py) 与 [recipes/validation.yaml](recipes/validation.yaml) | 离线结构、主干与 MTP 对照 |
| [precision.md](precision.md) 与 [recipes/](recipes/) | 裁剪配置、数据准备、逐步训练及误差比较 |

## 模型边界

从 `hyper_parallel.models.qwen4_exp` 导入同名的 Qwen4ExpPreTrainedModel、Qwen4ExpVisionModel、
Qwen4ExpTextModel、Qwen4ExpModel、Qwen4ExpForCausalLM 和 Qwen4ExpForConditionalGeneration。
保留 HF 参数顺序、关键字、结构化输出和元组返回。训练使用完整序列，关闭 KV cache。
传入非空缓存或显式开启缓存会报错。多模态注册键为 `qwen4_exp`，保留已有 `qwen4_exp_text` 的纯文本配方和注册。
两种架构的前缀相同，注册查找必须与导入顺序无关。

- `adapter/vlm.py` 负责构造模型树。复用 HF 的视觉编码、媒体融合、RoPE、残差混合、
  路由、共享专家、语言模型头和标准损失。训练特有的单层 MTP 用混合前的残差流和下一词嵌入预测下下词。
  默认沿用 HF 损失，配方显式开启 MTP。草稿分支共享词嵌入及输出头，屏蔽 -100 标签。
- `adapter/` 保存模型特有的历史依赖、视觉整块投影、MTP 和输入约定。
  公共 GatedDeltaNet 负责序列与头的交换，GroupedExperts 负责专家分发与合并。
  在 Ascend 上调用融合专家算子，在 CPU 上以可微 Torch 运算校验输出和梯度。
  保留原生权重名。GDN 投影和卷积由组件的可逆 QKV 转换处理，避免覆盖同名 HF 类的全局映射。
- `adapter/registration.py` 声明延迟注册、布局、模块替换和物化。
  [训练配方](recipes/train.yaml) 指定本地递推的计算精度，复用 Trainer、数据集和 AdamW。

## 构造和权重布局

[模型入口](adapter/vlm.py) 使用 Transformers 的线性注意力，保留 HF 参数布局。
训练时通过 HyperAutoModel 和[配方](recipes/train.yaml) 完成以下操作。

1. [模型注册](adapter/registration.py) 请求把每个 HF GDN 替换为公共 GatedDeltaNet，由并行拓扑选择本地或 Ulysses 版本。
2. `plan_overrides` 将 [qwen4_delta_rule](adapter/decoder.py) 绑定到替换后的 `run_local_core`。
   在头交换之后将 Q、K 转为 FP32，递推结果恢复输入精度。直接实例化模型类不会执行这个步骤。
3. [权重转换](adapter/checkpoint.py) 在精度对照中将 HF 投影和卷积的 Q、K、V 行按 K 头交织，并验证逆变换。

视觉塔保留 HF 参数，用等价的完整 patch 线性投影执行反向传播。
专家分发和合并使用公共 GroupedExperts，模型专属的 CPU BF16 累加顺序放在 [moe.py](adapter/moe.py)。

## 四进程配方与张量归属

| 子树 | 数据及并行方式 |
| --- | --- |
| 视觉塔、合并层和媒体插入 | CP 组内各自处理完整图像和视频，FSDP 分片参数。完整 patch 使用等价线性投影，保留五维卷积权重 |
| 词嵌入和位置 | 全局输入和未移位标签。完成媒体插入和位置计算后沿序列连续切片 |
| GDN | CP2 Ulysses。K、V 头数均须能被 CP 度数整除，padding mask 与本地 token 同步切片 |
| QSA、PLE | 可微 AllGather 恢复完整上下文，沿原查询区间切回。保留 HF 的索引、因果掩码、哈希和卷积语义 |
| MoE | 本地 token 用 HF 路由，EP2 负责专家轴，专家数据并行分片度为 2。共享专家与路由在 CP 上复制 |
| 最终混合、输出头、MTP | 混合后恢复全序列，按需恢复诊断输出。主损失和草稿损失各自按有效标签计算 |

默认四卡，普通参数 FSDP4，CP2 与 EP2 叠加，TP 和 PP 均为 1。输入长度须为 CP 度数的倍数。
不支持拼接独立文档。全量 QSA 和 PLE 历史会增加显存和通信开销，四卡拓扑用于小尺寸验证，
完整权重所需容量要按实际设备单独评估。

## 从仓库根目录启动

配方用本地 HF 配置随机初始化权重，适合从头训练。模型类也支持按 HF 格式保存和重载。
四卡短测使用 Python 3.11、PyTorch 2.9.0、torch_npu 2.9.0、torchvision 0.24.0、
Transformers 5.24.1 和 CANN 8.5.0。请在已配好 Ascend 和项目依赖的独立环境里安装对应版本，
用 `python -m pip install --no-deps -e .` 指向本工作树，防止默认版本约束降级 Transformers。

`MODEL_DIR` 应包含 config.json、processor、分词器和聊天模板。将 `DATA` 指向 JSONL。
每行使用标准 `messages` 数组，用户消息的 `content` 包含图片路径和文本，最后一条消息为助手回复。
每个样本需有可监督的回复，编码后不能超过 `max_seq_len`。默认单卡微批量为 1，全局批量为 4，
每步累积两次。用命令行覆盖资源目录时同时指定模型和 processor 两个路径。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=4 --module scripts.train_vl \
  hyper_parallel/models/qwen4_exp/recipes/train.yaml \
  --model.config_path="$MODEL_DIR" \
  --dataset.model_assets.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.data_path="$DATA"
```

配方要求单层 MTP 和共享词嵌入。仅训练主模型时追加 `--model.mtp_loss_weight=0.0`。
本次沿用 GDN eager 后端，融合后端的精度和性能需单独验证。
文本和图像先走原生 processor，批处理类将全局输入交给模型，HF 损失内部完成一次标签移位。

## 验证与边界

从仓库根目录运行以下命令。结构检查和模块对照默认使用[八层配置](recipes/config_precision.json)，
无需下载权重。每个精度使用独立的输出目录。

```bash
M=hyper_parallel/models/qwen4_exp
V=$(mktemp -d)
for dtype in float32 bfloat16; do
  python -m hyper_parallel.tools.model_integration check --manifest "$M/recipes/validation.yaml" --output-dir "$V/$dtype"
  python -m hyper_parallel.tools.model_integration parity --manifest "$M/recipes/validation.yaml" --output-dir "$V/$dtype" --dtype "$dtype"
done
```

[精度方案](precision.md) 给出 COCO 图文训练的复现方法和历史结果。
