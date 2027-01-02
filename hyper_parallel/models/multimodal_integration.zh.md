# 多模态模型接入指南 · LEGO 与 Encoder Parallel

[English](multimodal_integration.md) | **简体中文** | [模型训练](README.zh.md)

假设一次更新有 4 个微批，每个微批都有图像、音频和文本。我们想让视觉塔每次处理 2 批图，音频塔一次处理 4 批音频，再逐批训练语言模型。这时要分别回答三个问题。

| 问题 | 谁负责 | Qwen3-Omni 示例 |
| --- | --- | --- |
| 哪些卡处理同一份媒体？ | [Encoder Parallel](../distributed/encoder_parallel/README.md) 分发媒体并把特征送回需要它们的卡 | 2 张卡合作处理一张图，短音频整段分发 |
| 哪些微批一起调用编码器？ | [LEGO](../lego/lego_schedule.py) 排列前向、解码及反向 | 2 次视觉前向、1 次音频前向、4 次解码 |
| 哪些参数需要拉取和归约？ | [FSDP 配置指南](fsdp_configuration.zh.md) 介绍各阶段的权重归属和通信 | 独立包装时，视觉反向只进入视觉 Root |

已有模型可从第 1 节的完整配方开始。接入新模型时，建议先跑通普通整模训练，再依次检查第 2 至 5 节。

## 1. 先跑通一份配方

从 [Qwen3-Omni 完整配方](qwen3_omni/recipe/train_lego.yaml) 复制一份，填写本地模型、处理器、样本路径，并保留训练器、数据、损失和优化器配置。下面只列出调度和并行配置。

```yaml
training:
  global_batch_size: 16
  micro_batch_size: 1
  manual_gc: true
  gc_steps: 100

accelerator:
  tp_size: 2
  cp_size: 1
  ep_size: 1
  pp_size: 1
  sequence_parallel: false
  loss_parallel: false
  encoder_parallel:
    vision:
      enabled: true
      encoder_cp_size: 2
    audio:
      enabled: true
      encoder_cp_size: 1

lego:
  schedule: interleaved_1f1b
  group_size:
    vision: 2
    audio: 4
```

1. 这份配方用 8 张卡。解码器 TP 为 2，CP 和 PP 为 1，因此 DP 为 4。每个 DP 副本每次更新有 `16 / (4 × 1) = 4` 个微批。LEGO 分组数值的单位是微批。默认要求分组大小整除微批数，允许最后一组不足时显式设置 `lego.allow_partial_groups: true`。
2. 这个模型在每个副本的 `CP × TP = 2` 张卡上分别划分视觉和音频任务。每种模态的 `encoder_cp_size` 必须整除 2。视觉 CP 为 2，两个进程合作。音频 CP 为 1，两个进程可分摊不同录音。音频分组 4 只影响一次合并多少批。
3. 按[模型类型配置 FSDP](fsdp_configuration.zh.md)，保留原配方的分片设置。改变视觉分组大小无需同时改变参数分片数。
4. Qwen3-Omni 要求解码器 `cp_size: 1` 和 `sequence_parallel: false`。长音频可在独立注意力窗口有效时尝试音频 CP 2。只有一段短录音时，第二张卡可能没有可分担的窗口。

## 2. 看懂一次更新里各阶段的执行顺序

[VLMTrainer](../trainer/vlm_trainer.py) 构建模型时绑定适配器。[LegoRuntime.from_model](../lego/lego_runtime.py) 取出这个适配器，调度器决定何时执行各阶段。

以第 1 节配置为例，[compile_plan](../lego/lego_schedule.py#L148) 生成以下顺序。数字是从 0 开始的微批编号，每个解码步骤都包含该微批的前向和反向。

```text
视觉前向(0,1) → 音频前向(0,1,2,3) → 解码(0) → 解码(1) → 视觉反向(0,1)
视觉前向(2,3) → 解码(2) → 解码(3) → 音频反向(0,1,2,3) → 视觉反向(2,3)
窗口结束 → 优化器更新一次
```

解码 1 完成时，第一组图像的梯度已收齐，可以执行视觉反向。音频还要等解码 2、3。

1. 编码时，`stage.forward(group, upstream)` 接收一组微批和上游特征。
2. 解码时，[训练器](../trainer/vlm_trainer.py) 将注入特征后的输入交给 `adapter.decoder_forward`，没有独立解码入口时调用原模型。
3. 所有卡使用相同的模块声明。某卡没有图片时，其他卡仍可能有梯度。保留空分片的零梯度依赖和阶段内的补零归约。

## 3. 给新模型注册三个入口

先保证普通模式能用同样的数据完成一次前向、反向和更新。在现有的 [ModelAdapterSpec](adapter_spec.py) 里增加三个字段，保留模型已有的权重加载、分片、损失等配置。下例是给视觉路径已支持 `RoutedVision` 的模型添加字段的函数。模型必须能通过 [registry](registry.py) 按 `model_type` 找到，注册时使用返回的新 spec。

```python
from dataclasses import replace
from functools import partial

from hyper_parallel.lego.routed_vision import bind_routed_vision
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan


def add_multimodal_support(spec, get_encoder_parallel_spec):
    return replace(
        spec,
        encoder_parallel=get_encoder_parallel_spec,
        fsdp_plan=spec.fsdp_plan or transformer_fsdp_plan,
        lego=partial(bind_routed_vision, module_paths=("model.visual",)),
    )
```

例如 [Qwen3.5](qwen3_5/qwen3_5_spec.py) 自带专用包装计划。选择或定制 `fsdp_plan` 时参考[按模型类型配置 FSDP](fsdp_configuration.zh.md)。

### 选择 Encoder Parallel 适配方式

`encoder_parallel` 是返回 [EncoderParallelAdapterSpec](../distributed/encoder_parallel/contracts.py#L85) 的工厂。明确标出编码器子树、视觉注意力路径、注意力实现类型以及绑定模型的 `bind` 函数。根据模型本身如何处理图像来选择实现。

| 模型行为 | 参考代码 | 接入要点 |
| --- | --- | --- |
| 视觉塔返回隐状态，投影器单独执行 | [QwenVisionBridge](qwen3_5/components/encoder_parallel.py)、[bind_routed_vision](../lego/routed_vision.py) | 实现媒体解析、分片打包、`encode_local` 和 `project`。解码器按媒体编号、行偏移插入 `RoutedVision` 中的特征。 |
| 视觉塔内部完成投影，可能输出多层特征 | [OmniVisionBridge](qwen3_omni/encoder_parallel.py)、[并行注册](qwen3_omni/sharding.py#L66) | 设置 `integrated_projection=True`，实现 `encode_vision`、`restore_features`。恢复每种媒体的主特征和逐层注入解码器的 DeepStack 特征。 |
| 原生塔只能接收完整媒体 | [WholeMediaBridge](whole_media.py)、[Qwen3-VL-MoE 注册](qwen3_vl_moe/adapter/registration.py) | 实现 `encode_group`，按整图分发，视觉 CP 设为 1。支持多图负载分摊。要切开单图，还需实现跨卡注意力、位置和填充对齐、投影及行顺序恢复。 |
| 增加音频塔 | [bind_audio](qwen3_omni/encoder_parallel.py#L52)、[音频分发](../distributed/encoder_parallel/audio.py) | 返回 `AudioLayout`，提供梅尔通道数、帧数到输出 token 数的映射和独立窗口长度。没有独立窗口时音频 CP 设为 1。 |

使用 Ulysses 切分视觉序列时，Q、K、V 各自的头数须能被视觉 CP 整除。下面是 [Qwen3.5 配方](qwen3_5/recipes/train_lego.yaml) 的注意力替换部分。新模型应匹配自身模块路径和实现，并保留其他替换项。已在建模时直接构造兼容注意力的模型，可沿用直接构造路径。

```yaml
plan_overrides:
  - match: model.visual.blocks.*.attn
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.models.qwen3_5.components.encoder_parallel.replace_vision_attention
```

[视觉通信函数](../distributed/encoder_parallel/vision_exchange.py) 可以把同形状的 Q、K、V 和同一桶里多幅图的通信合并。收到 `[A0, B0, A1, B1]` 时，取 `[A0, A1]` 和 `[B0, B1]` 分别计算注意力，最后按来源卡送回。`packed_attention` 模式下，每个微批有独立的尾部填充，通用视觉适配器会逐个计划执行。LEGO 分组大小不保证底层只启动一次算子。

### 实现 LEGO 入口

`lego` 接收已构建的模型，返回 [LegoAdapter](../lego/lego_stage.py)。它把已有模型调用绑定到各阶段。双塔模型可参考 [Omni 适配器](qwen3_omni/lego_adapter.py#L110)。下面的函数接收模型和三个由模型提供的回调，编码器回调签名为 `encode(model, batches, upstream)`。

```python
from functools import partial

from hyper_parallel.lego.lego_stage import LegoAdapter, LegoStage


def bind_towers(model, *, encode_vision, encode_audio, build_decoder_inputs):
    return LegoAdapter(
        stages=(
            LegoStage("vision", partial(encode_vision, model), module_paths=("thinker.visual",)),
            LegoStage("audio", partial(encode_audio, model), module_paths=("thinker.audio_tower",)),
        ),
        build_decoder_inputs=build_decoder_inputs,
        supports_encoder_parallel=True,
    )
```

- 注册前用 `partial` 绑定三个回调，使工厂只需接收 `model`。解码器收到已有特征后必须跳过重复编码。自定义训练循环请使用 `adapter.decoder_forward`，它为 `None` 时调用原模型。
- `module_paths` 使用相对根模型的完整子树路径。视觉塔和独立投影器都需要声明，例如 [Kimi K3](kimi_k3/kimi_k3_spec.py) 使用 `("vision_tower", "mm_projector")`。这里声明的是参数使用者，包装单元可以更细。
- 其余子树归解码器。若共享父模块的直属参数仅在解码时使用，在 `ModelAdapterSpec.lego_decoder_params` 逐项填写完整参数名，见 [DeepSeek-V4.1](deepseek_v41/deepseek_v41_spec.py)。路径不存在或重叠会报错。如果任一阶段未声明路径、参数跨阶段绑定，或被拆开的父模块直接持有未声明归属的参数，框架保留整模包装。这种情况下编码器要经过 `model(...)`，才能触发整模 Root 的钩子。若代码直接借用了未注册别名的其他阶段权重，请留空路径并使用整模入口。
- 同一个组按原微批顺序返回等长列表，每项是名称到张量的映射。无媒体也要保留位置。分布式空分片需保留框架提供的零梯度依赖和通信，避免其他卡反向等待。只有能消费已分发的输入时才声明 `supports_encoder_parallel=True`。

## 4. 跟踪一个微批的特征和梯度

以 Omni 图文音频微批 0 为例，假设图像合并后有 2 个 token 和 1 层 DeepStack 特征，音频有 2 个 token，隐藏维度为 H。

| 时机 | 读写内容 |
| --- | --- |
| 准备微批 | [输入适配器](../distributed/encoder_parallel/batch_input.py) 与模型的批处理器准备媒体计划和本地分片。视觉使用 `encoder_parallel_plan`、`encoder_parallel_inputs`，分发的音频使用 `encoder_audio`。 |
| 编码器返回 | `vision` 返回 `{"image": [2, 2, H]}`，中间一维依次是主特征和 DeepStack。`audio` 返回 `{"audio": [2, H]}`。方括号代表张量形状。 |
| 交给解码器 | [FeatureBridge.publish / consume](../lego/lego_bridge.py) 按阶段和微批编号保存特征与原计算图的梯度边，交给下游独立的叶子张量。`build_decoder_inputs(batch, features)` 组装 `lego_features`，保留网格和位置等元数据。 |
| 解码器反向结束 | `collect` 读取这些叶子的 `.grad`。多个消费者的贡献会累加。 |
| 编码器反向 | `backward` 用收齐的梯度沿保存的边回传到原编码器。冻结参数无需归约，但冻结层仍可能需要向更早的可训练阶段传梯度。 |

首次联调建议保持 `lego.feature_policy: keep`。显存紧张时分别验证 `cpu_offload` 和 `recompute`。该选项管理特征及其计算图，`fsdp_config.enable_offload` 管理分片状态。

## 5. 如何验收

从仓库根目录运行。先按[安装指南](../../docs/installation.zh.md)准备环境，配置好前面的完整配方和充足的样本。三次运行分别测整模、LEGO 和分组，前两次都开启 Encoder Parallel。

```bash
recipe=hyper_parallel/models/qwen3_omni/recipe/train_lego.yaml
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m examples.training_demo.lego.benchmark "$recipe" --baseline
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m examples.training_demo.lego.benchmark "$recipe"
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m examples.training_demo.lego.benchmark "$recipe" --vision-groups 1 2 4 --training.max_steps=28
```

| 检查项 | 怎样判断 |
| --- | --- |
| 包装与融合 | 按 [FSDP 配置指南](fsdp_configuration.zh.md) 核对各阶段的参数归属、实际调用和融合单元。 |
| 调度与输入 | 检查 `runtime.plan(4).operations`，用 `lego.trace_dir` 记录时间线。覆盖多图、不同长度音频、纯文本微批、某卡无媒体、有效填充和 DeepStack。逐项对照特征行顺序和占位符数量。 |
| 数值与冻结 | 独立进程固定权重、种子和样本顺序，必要时双方增加 `--training.enable_full_determinism=true`。比较 loss、优化器准备前的逐参数梯度和多次更新后的权重。分别验证全量训练、冻结塔、冻结解码器、仅训练投影器。确认冻结权重不变，目标参数收到梯度。 |
| 性能 | [测量脚本](../../examples/training_demo/lego/benchmark.py) 取每步最慢卡耗时。结合峰值显存和 profiler 中的 AllGather、ReduceScatter、AllToAll 判断收益。分组扫描连续更新权重，选定后需要独立重跑精度。手动 GC 设为 100 时至少测到第 200 步，计入回收成本。 |

相关测试包括[配方与调度](../../tests/ut/lego/test_training_recipes.py)、[模型包装计划](../../tests/ut/auto_models/distributed/fsdp/test_fsdp_plan.py)、[独立 Root](../../tests/ut/lego/test_stage_roots.py)和[两卡音频及 FSDP 梯度对照](../../tests/st/lego/test_lego_hccl.py)。更多模型的配置和测量限制见[训练配方说明](../../docs/design/lego/lego_training_recipes.md)。
