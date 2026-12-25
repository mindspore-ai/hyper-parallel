# MiniCPM-o 4.5

本目录是 HyperParallel 对 [`openbmb/MiniCPM-o-4_5`](https://huggingface.co/openbmb/MiniCPM-o-4_5)
的训练接入，参照 LlamaFactory 的 `minicpm_o` 训练模板与 `MiniCPMVPlugin` 多模态处理流程迁移。
训练入口使用 HP 注册的本地 `MiniCPMO`（`model_type=minicpmo`，`architectures=["MiniCPMO"]`），
复用模型自带的 Qwen3 文本解码器、SigLIP 视觉编码器、感知机 Resampler、Whisper 音频编码器与
TTS 分支。

## 目录结构

```text
hyper_parallel/models/minicpm_o_4_5/
├── __init__.py                          # 从共享注册表获取 MiniCPM-o spec
├── minicpm_o_4_5_spec.py                # 模型身份/自定义模型注册与适配 provider
├── materialization.py                   # Qwen3 RoPE 与 Resampler pos_embed 的重建规则
├── sharding.py                          # planner 隔离的多模态外围子树
├── modeling/                            # 上游建模代码的本地副本（含 HP 兼容性修改）
│   ├── configuration_minicpmo.py
│   ├── modeling_minicpmo.py
│   ├── modeling_navit_siglip.py
│   ├── processing_minicpmo.py
│   ├── tokenization_minicpmo_fast.py
│   └── utils.py
├── data/
│   ├── chat_transform.py                # MiniCPM ChatML 模板展开与多模态编码
│   ├── transform_fn.py                  # OmniDataTransform 适配与相对路径解析
│   ├── collate_fn.py                    # 逐样本媒体列表 + 音频特征对齐
│   ├── duplex_transform.py              # EmiliaDuplex 全双工 80ms -> 100ms 时间线转换
│   ├── duplex_collate_fn.py             # 全双工输入/标签/yield 对齐
│   └── duplex_dataset.py                # parquet 行组懒加载数据集
└── recipes/
    ├── train.yaml                       # 单机 8 卡 FSDP SFT 配置
    ├── run.sh                           # 单机启动脚本
    ├── train_duplex.yaml                # EmiliaDuplex 全双工音频训练配置
    └── run_duplex.sh                    # 全双工训练启动脚本
```

## 模型来源与兼容性修改

`modeling/` 下的文件复制自 `openbmb/MiniCPM-o-4_5`（revision
`fb09628e98b1f55d8d5b863e0eccfcdd11bff499`），保留上游 Apache-2.0 声明。为适配
HyperParallel 对 Transformers 5.x 的运行环境与元设备构建路径，做了以下修改：

1. `MiniCPMO.forward` 同时接受上游 `data` 字典和 HP Omni 批次的扁平关键字协议。
2. `MiniCPMWhisperEncoderLayer` 兼容 Transformers 5.x `WhisperAttention` 返回二元组
   `(attn_output, attn_weights)` 的接口。
3. 取消 Transformers 5.x 在 `WhisperEncoder` 构造时对 `embed_positions.weight` 的冻结，
   保持上游 checkpoint 的该参数可训练。
4. 修复 `get_omni_embedding` 中非流式音频分支的错误缩进（原代码只把音频嵌入写回批次中的
   最后一个样本），使多样本混排时每个样本的音频都能参与计算与反向。
5. 补回 `MiniCPMO.from_config`（Transformers 5.x 已从 `PreTrainedModel` 移除该方法），并在
   `MiniCPMO.__init__` 末尾调用 `post_init()`、为 Resampler 的原始参数提供有限初始化，
   以支持 HP 的 meta → `to_empty` 构建路径。
6. `MiniCPMOConfig` 在未显式给出 `architectures` 时默认设为 `["MiniCPMO"]`，方便
   `from_config` 走注册的本地模型。

> checkpoint 目录仍需包含上游的 `configuration_minicpmo.py`、`processing_minicpmo.py`、
> `tokenization_minicpmo_fast.py` 等 remote-code 文件；食谱中 `trust_remote_code: true`
> 用于加载配置与 processor，模型类本身由 HP 本地注册的 `MiniCPMO` 实现提供。

## 家族适配

`minicpm_o_4_5_spec.py` 注册 `MiniCPMO` 身份，并声明以下 provider：

| Provider | 实现位置 | 作用 |
| --- | --- | --- |
| `materialization` | `materialization.py` | 重建 Qwen3 文本栈的 `inv_freq` / `original_inv_freq` 和 Resampler 的 2D sincos `pos_embed`，避免 `to_empty()` 后丢失非持久 buffer |
| `fsdp_wrap_modules` | `minicpm_o_4_5_spec.py` | 文本解码层、SigLIP 编码层、Whisper 编码层由通用 decoder 发现；视觉 patch embedding / Resampler / 音频投影留在根 FSDP 单元 |
| `encoder_parallel` | `sharding.py` | 将 `vpm`、`resampler`、`apm`、`audio_projection_layer`、`tts` 声明为 planner 隔离的多模态外围子树（整体 Replicate）；该家族的 encoder-parallel 运行时尚未实现，开启会快速失败 |

Qwen3 文本解码器沿用通用 planner 命名规则；多模态外围子树交由 FSDP2 做参数分片。
当前配方只验证 FSDP2 数据并行（TP=CP=EP=PP=1），TP/CP/EP 与多机拓扑尚未完成数值验收。

## 数据管线

- `data/chat_transform.py`：按 LlamaFactory `minicpm_o` 模板渲染 ChatML 对话（默认 system
  提示与上游一致），展开 `<image>`、`<audio>`、`<video>` 为 processor 需要的 slice/audio
  token span；仅 assistant 回复及其结尾 `<|im_end|>` 参与 loss。支持顶层 `images` /
  `audios` / `videos` 列表与 content-list 两类输入格式。
- 图像按 LlamaFactory 的像素上限缩放；音频解码为 16 kHz 单声道 float32（优先
  `soundfile` / `librosa`，标准库 `wave` 可读 PCM WAV，scipy 负责重采样）；视频用 OpenCV
  按 `video_fps` 抽帧，按 LlamaFactory 的规则以 `max_slice_nums=2`、`use_image_id=False`
  编码。与 LlamaFactory 一致，同一对话中不能混用图像与视频。
- `data/transform_fn.py`：`OmniDataTransform` 适配层，将在线数据源相对路径锚定到样本所在目录。
- `data/collate_fn.py`：`OmniCollator` 负责 token 字段 padding；`pixel_values`、`tgt_sizes`、
  `image_bound`、`audio_bounds`、`audio_feature_lens` 保持逐样本列表；变长音频特征按 batch
  最长 mel 长度右侧补零后沿音频段维度拼接。

`minicpm_o_4_5_spec.py` 注册后，`Trainer` 的 `VLMTrainer` / `OmniParallelBatch` 会把上述
字段原样交给 `MiniCPMO.forward`；`BaseTrainer.preforward` 对嵌套 list/tuple 的设备搬运保证
逐样本的视觉 slice 列表也会移动到训练设备。

## 单机训练

准备本地 HF checkpoint（包含上游 remote-code 文件、processor 和全部权重）以及包含
`messages`、可选 `images`/`audios`/`videos` 的 JSON/JSONL SFT 数据。将
`recipes/train.yaml` 中的 `/path/to/...` 替换为本机绝对路径，在已安装 Hyper-Parallel 及
其依赖的环境中，从仓库根目录启动：

```bash
bash hyper_parallel/models/minicpm_o_4_5/recipes/run.sh
```

`NPROC_PER_NODE` 可覆盖默认的 8 个进程；额外的 Trainer dotted override 会由 `run.sh`
原样传给 `scripts/train_vl.py`。配方使用单机 FSDP（`dp_shard_size: 8`）、参数 offload、
全量 activation checkpoint、BF16 初始化，`init_tts: false` 关闭 TTS 分支（与 LlamaFactory
训练配置一致），`max_steps: 16` 只是短流程 bring-up，不用于数值验收。

## 全双工音频训练（EmiliaDuplex）

`data/duplex_transform.py` 面向 `EmiliaDuplex/data/qa/p000/training-*.parquet` 的数据结构：

- 每行 `audio` 是 16 kHz 双声道 FLAC，左声道为用户音频、右声道为助手音频；训练输入取左声道
  （`audio_channel: 0`）。解码 FLAC 需要可选依赖 `soundfile`（`pip install soundfile`）。
- `turns[].assistant_text` 与 `reply_decision_frame` / `assistant_start_sample` /
  `assistant_end_sample` 给出助手回合的文本和 80 ms 时间轴；`timeline_slots` 的原始
  `token_id` 属于 AmphionLive tokenizer，本实现不会直接喂给 MiniCPM-o，而是用 MiniCPM-o
  tokenizer 重新编码 prompt 与助手文本。
- MiniCPM-o 的 Whisper + projector 输出 10 Hz（每 100 ms 一个）音频 token。助手 token 按其
  时间戳映射到音频 token step；80 ms 的 `yield_labels` 重采样到 100 ms 网格（窗口内任一帧为
  `1` 则目标为 `1`，全部为 `-1` 时 mask 掉），无法覆盖的尾帧保持 masked。
- 每个样本被序列化为 `prompt + (audio_token, output_tokens) *`；文本 token 用标准因果
  next-token CE（支持逐 token `duplex_frame_weights` 加权），每个音频 token 位置的 LLM
  hidden state 用现有词表的 `<|listen|>` / `<|speak|>` 两行 logits 之差作为 yield 决策
  logit，与重采样后的 yield 标签做带 `duplex_yield_pos_weight` 的 BCE。
- 默认按 `duplex_chunk_size: 128` 分块执行流式 forward，跨块携带
  `_ChunkSnapshotCache` 中的 KV cache，并按 `duplex_bptt: 4` 窗口做 truncated BPTT
  （窗口边界 detach cache 与上一步 hidden，同时保留 cache 历史值）；文本损失按
  window mean 与 token 数加权聚合。`duplex_streaming: false` 可回退整序列单次 forward
  便于对比。`duplex_yield_loss_weight: 0.1` 控制 yield 损失权重，这些值通过
  `config_overrides` 进入模型配置。

启动：

```bash
bash hyper_parallel/models/minicpm_o_4_5/recipes/run_duplex.sh
```

将 `recipes/train_duplex.yaml` 中的 checkpoint、processor 和 `data_path` 占位符替换为本地
路径。该配方复用单机 FSDP2（TP=CP=EP=PP=1），并按 duplex_stream 对齐使用 FP32 初始化、
关闭参数 offload、开启 `comm_fusion`、weight decay 0.01、warmup 1；`max_steps: 16` 为短流程
bring-up。
`duplex_dataset.py` 仅索引对齐样本（`timing_status=training_aligned`、非零
`sampling_weight`），按 parquet 行组懒加载，不会一次性把整份 FLAC 音频载入内存。
当前 p000 数据的监督族为 assistant 文本 CE 与 yield 决策 BCE（逐 token 支持
`duplex_frame_weights`）；p000 的 `timeline_slots` 不含 audio-code 目标，因此未启用
audio-code 监督族。

## 验证说明

已通过 CPU 上的小配置单元测试：

- spec 在 `minicpmo` / `MiniCPMO` 身份下均可解析，provider 契约成立；
- 本地 `MiniCPMO` 模型的扁平批次前向/反向、视觉/音频/文本梯度路径可用；
- `HyperAutoModelForMultimodalLM.from_config` 能构建注册的本地模型并重建派生 buffer；
- 数据 transform 的 assistant-only label 掩码与 padding、collator 的逐样本列表和变长音频对齐。
- 全双工 transform / collator 的 80ms→100ms 时间线、yield 重采样和 padding；
- 全双工流式 chunk（含 KV cache/BPTT detach）前向/反向，以及与整序列 forward 的损失
  等价性；
- 全双工前向/反向能同时训练 LLM、音频编码器以及 `<|listen|>`/`<|speak|>` yield 控制行。

未在真实 9B checkpoint 与 8 卡 Ascend NPU 上运行精度/性能对比；完整模型数值验收与
checkpoint 恢复验收需按 `docs/guide/trainer/model_integration_validation.zh.md` 另行执行。

## 全双工音频训练数据准备
```
 python \
    hyper_parallel/models/minicpm_o_4_5/recipes/prepare_emilia_duplex_stream_minicpmo_data.py \
    --source /disk0/z30015122/dataset/EmiliaDuplex_qa/data/qa \
    --tokenizer-model-path /disk2/z30015122/MiniCPM-o-4_5/models/OpenBMB/MiniCPM-o-4_5 \
    --output-json /disk0/z30015122/dataset/data_duplex_stream/data_minicpmo_v2.json \
    --augment-mid-turn-speak \
    --reuse-audio
```
  --source（默认 /disk0/.../EmiliaDuplex_qa/data/qa）和 --tokenizer-model-path（默认 MiniCPM-o-4_5 checkpoint）走默认值。

  prep 脚本逐步做的事

  1. 过滤：只留 timing_status == "training_aligned" 且 alignment_issue is None 的行 → 1054/1054 全过。

  2. 音频：FLAC 解码 → 取用户声道（channel 0）→ 校验 16kHz → 写 audio/<session_id>.wav（PCM_16 单声道）。本次 --reuse-audio，1054 个 wav 全部复用 v1
  生成时的（同源同名）。

  3. 前缀：源 prompt 文本不存在，统一替换为 MiniCPM-o 原生双工前缀 "<|im_start|>system\nStreaming Omni Conversation.<|im_end|>" → 8 token。

  4. 每个回合（turn）重建：
  - reply_decision_frame 处：源是 Qwen 的 [speak + 全文 out 槽]，重做成 MiniCPM token → [<|speak|>@0.5, 首文本@1.0]（2-token 帧）
  - 中段文本帧：assistant_text 用 MiniCPM tokenizer 重切，每帧一个 token
    - v1：[text@0.5] ← 文本挤占决策位
    - v2（--augment-mid-turn-speak）：[<|speak|>@0.5, text@0.5] ← 每帧重新确认“继续说”
  - 完成轮：末帧 [<|turn_eos|>@0.5]
  - 打断轮（4 条）：文本截断到实际说出的帧数——没说出口的不监督
  - 全程 listen 帧：[<|listen|>@0.2]，yield_label 逐帧照抄源数据

  5. 校验：所有 token id 落在 [0, 151748)，tokens/labels/weights 等长。

  输出 schema（每条记录）

  {
    "session_id": "...", "language": "...",
    "audio_path": "audio/<sid>.wav",
    "prefix_input_ids": [8 个 token],
    "num_frames": 994,
    "frames": [
      {"tokens": [151705], "labels": [151705], "weights": [0.2], "yield_label": 0.0},
      {"tokens": [151706, 68043], "labels": [151706, 68043], "weights": [0.5, 0.5], "yield_label": 0.0},
      ...
    ]
  }
