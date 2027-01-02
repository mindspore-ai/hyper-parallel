# 为新的多模态模型接入 LEGO

运行已有模型可直接查看[多模态训练配方、8 卡对照与视觉 CP 限制](lego_training_recipes.md)。

LEGO 在一次优化器更新内独立安排各个编码器的分组和反向。模型提供特征提取、拆分和注入规则。框架负责拓扑排序、特征生命周期、梯度归集和执行顺序。Trainer 沿用现有数据入口、损失和更新流程。

目前可用的入口为 [VLMTrainer](../../../hyper_parallel/trainer/vlm_trainer.py) 和可独立调用的 [LegoRuntime](../../../hyper_parallel/lego/lego_runtime.py)。新模型只需在自己的目录实现适配器并注册工厂。使用其他训练循环时可直接调用运行时。

## 1. 在模型目录内描述阶段

以下示例在 CPU 上可直接运行。每个微批有不同数量的传感器行。一个阶段合并两批，依靠 `split` 保留从每个切片到同一组前向的梯度路径。

```python
import torch
from torch import nn
from hyper_parallel.lego.lego_config import LegoConfig
from hyper_parallel.lego.lego_runtime import LegoRuntime
from hyper_parallel.lego.lego_stage import LegoAdapter, LegoStage


class SensorModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(3, 4)
        self.decoder = nn.Linear(4, 1)

    def forward(self, *, rows=None, text=None, encoded=None, encode_only=False):
        if encode_only:
            return self.encoder(rows)
        if encoded is None:
            encoded = self.encoder(rows)
        return self.decoder(text + encoded.sum(0))


def bind_lego(model):
    def encode(group, upstream):
        rows = [batch["rows"] for batch in group]
        sizes = [x.shape[0] for x in rows]
        y = model(rows=torch.cat(rows), encode_only=True)
        return [{"tokens": part} for part in y.split(sizes)]

    def build_decoder_inputs(batch, features):
        return {"text": batch["text"], "encoded": features["sensor"]["tokens"]}

    stage = LegoStage("sensor", encode, module_paths=("encoder",))
    return LegoAdapter((stage,), build_decoder_inputs)


model = SensorModel()
batches = [{"rows": torch.randn(k, 3), "text": torch.randn(4)} for k in (2, 0, 3, 1)]
runtime = LegoRuntime(bind_lego(model), LegoConfig("grouped_encoder", {"sensor": 2}))


def decode(i, features):
    logits = model(**runtime.adapter.build_decoder_inputs(batches[i], features))
    loss = logits.square().mean() / len(batches)
    if loss.requires_grad:
        loss.backward()
    return loss.detach()


optimizer = torch.optim.AdamW(model.parameters())
optimizer.zero_grad(set_to_none=True)
losses = runtime.run_window(batches, decode)
assert model.encoder.weight.grad is not None
optimizer.step()
```

示例使用等权微批目标。接入 Trainer 时让原损失函数与 token 分母处理缩放，不要在适配器里再除微批数。

## 2. 注册模型工厂

将 `bind_lego` 放入 `hyper_parallel/models/<family>/lego_adapter.py`。在该模型**唯一**的 `*_spec.py` 中给原有 `MODEL_SPEC` 增加 `lego` 参数，保留已有的并行和权重适配器。以下以 `sensor` 目录示意。

```python
from hyper_parallel.models.adapter_spec import ModelAdapterSpec


def _bind_lego(model):
    from hyper_parallel.models.sensor.lego_adapter import bind_lego
    return bind_lego(model)


MODEL_SPEC = ModelAdapterSpec(architecture="SensorModel", model_type="sensor", lego=_bind_lego)
```

[模型注册表](../../../hyper_parallel/models/registry.py) 按模型身份发现已有 spec。分阶段 FSDP 训练会在包装前绑定适配器，复用已经构建的模块与参数。保留原整模 forward 以便关闭 LEGO 或做对照。适配器不应创建模型副本、优化器或独立通信组。

真实实现见 [Qwen3-Omni 注册](../../../hyper_parallel/models/qwen3_omni/qwen3_omni_spec.py) 与[双塔适配器](../../../hyper_parallel/models/qwen3_omni/lego_adapter.py)。图像与视频共用视觉塔，主特征与 DeepStack 按层堆叠后交接，音频可独立分组。

## 3. 限定输入、端口与梯度

- [LegoStage](../../../hyper_parallel/lego/lego_stage.py) 的 `forward(group, upstream)` 接收两个等长序列。索引对应文本微批，单个微批可以包含多条样本。只读已经移动到训练设备的原始模型输入，返回等长的具名张量映射序列。缺失模态可返回空映射。保留每一批的位置。
- 阶段名在本模型内唯一，`decoder` 为保留名。声明 `LegoStage("fusion", fuse, ("camera", "speech"))` 后，`fuse` 用 `upstream[i]["camera"]["tokens"]` 读取第 i 个微批。默认全部末端阶段供解码器消费。指定 `decoder_inputs=("camera", "fusion")` 可增加跳连。
- 向多个消费者发布同一阶段时，每个消费者均须使用其收到的所有非空可微端口。[Bridge](../../../hyper_parallel/lego/lego_bridge.py) 分别收集梯度，累加后对同一组的所有输出执行一次反向。只读特征，避免对共享存储原地修改。常量端口由模型显式 detach。冻结参数但需要输入梯度时保留计算图。
- 分组不能改变媒体隔离、时序位置、占位符或监督边界。模型自行处理可微变长交换、还原顺序和空 rank 协议。多 rank 使用相同 collective 序列。一个 rank 缺少本地媒体时，跳过带集合通信的塔可能导致其他 rank 等待。
- `build_decoder_inputs(prepared, features)` 返回模型调用参数。Trainer 在原始输入取证后注入，不覆盖标签。独立调用时训练回调必须在返回前对可微损失执行反向，仅返回脱离计算图的指标。评估时使用 `training=False` 并由调用方切换 `model.eval()`。窗口异常后清除部分梯度并恢复数据、模型及随机状态再重试。

### 按调用入口划分独立 Root

假设模型由视觉塔、音频塔和语言模型组成。视觉阶段只执行视觉塔。过去它也会拉取语言模型参数，反向时还会为没有梯度的参数创建零张量并发起通信。现在适配器可以明确写出每个阶段用到的模块路径。

```python
vision = LegoStage("vision", encode_vision, module_paths=("thinker.visual",))
audio = LegoStage("audio", encode_audio, module_paths=("thinker.audio_tower",))
```

路径从原模型根节点开始写。一个视觉阶段同时调用视觉塔和独立投影层时，将两者放在一个元组中，例如 `("model.vision_tower", "model.mm_projector")`。其余子树归解码器。若父模块的直属参数只由解码器使用，按 [DeepSeek-V4.1 的示例](../../../hyper_parallel/models/deepseek_v41/deepseek_v41_spec.py) 将完整参数名填入 `ModelAdapterSpec.lego_decoder_params`。路径拼错或重叠会报错。缺少声明、不同阶段绑定同一参数或拆分处的父模块有未声明归属的直属参数时，框架保留整模包装。此时通过 `model(...)` 调用编码器才能触发整模钩子。

[模型构建器](../../../hyper_parallel/models/stage_roots.py) 对每个独立入口复用原来的子模块包装计划，最后包装各自的 Root。音频 Root 和音频层默认开启通信融合。[运行时](../../../hyper_parallel/lego/lego_runtime.py) 调用各阶段绑定的入口，反向沿原计算图回到对应的 Root。自定义解码循环要优先调用 `adapter.decoder_forward`，该字段为空时再调用原模型。优化器和检查点继续使用原模型与原参数名。

一个微批可以没有图片。不能据此在本卡跳过某个视觉参数的梯度通信，其他卡可能有图片。所有卡使用相同的模块声明，阶段内部保留原有的补零归约规则。冻结视觉塔时仍可以拉取权重做前向，反向对冻结参数不发起梯度归约。

### 视觉 CP 如何合并通信

两张卡各持有两幅图的片段，顺序分别为 `[A0, B0]` 和 `[A1, B1]`。[视觉通信函数](../../../hyper_parallel/distributed/encoder_parallel/vision_exchange.py) 把尺寸相同的 Q、K、V 一起交换，收到的行按来源卡排列为 `[A0, B0, A1, B1]`。先提取 `[A0, A1]` 和 `[B0, B1]` 各算一次注意力，再恢复来源卡顺序，一次交换送回结果。每幅图仍使用自己的有效长度和填充规则。

此路径用于按图切分的 Ulysses 视觉注意力。全局打包的输入沿用原有的图像边界与尾部填充。Qwen3-Omni 已使用按桶合并的 K/V 收集，音频沿用独立窗口，整图分发的模型继续使用视觉 CP 1。

## 4. 配置与运行

在现有 VLM YAML 根节点添加以下配置。以 [Qwen3-Omni 配方](../../../hyper_parallel/models/qwen3_omni/recipe/qwen3_omni_single.yaml) 为例，DP 为 8、微批大小为 1 时，将 `training.global_batch_size` 调到 32，整模对照采用同样批量。先将 FSDP 前后向预取深度都设为 0，再单独验证预取策略。

```yaml
lego:
  schedule: grouped_encoder
  group_size:
    vision: 2
    audio: 4
  feature_policy: keep
  allow_partial_groups: false
  trace_dir: ./outputs
```

| 选项 | 生效方式 |
| --- | --- |
| 省略 `lego` 或 `schedule: monolithic` | 保留整模入口，省略分组和特征策略 |
| `grouped_encoder` | 按拓扑顺序完成编码，逐微批执行解码与反向，再逆拓扑归还各组梯度 |
| `interleaved_1f1b` | 解码前按需执行前驱，最后一个消费者归还梯度后立即执行该组反向。这里指单进程内的逻辑交错 |
| `group_size` | 每阶段每组包含的文本微批数，缺省为 1。默认要求整除，`allow_partial_groups: true` 允许末组缩短。Trainer 仍按原窗口取数 |
| `feature_policy` | `keep` 常驻。`recompute` 对阶段使用非重入 checkpoint，要求阶段可安全重放。`cpu_offload` 同步搬运端口、梯度和编码阶段保存的反向张量，未保证峰值下降 |
| `trace_dir` | 可选。写出 `lego/<schedule>/<policy>/rank<R>/step<S>/stage_timeline.json` 和同目录的 `validation_report.json`。不同实验使用不同根目录 |

当前 Trainer 分阶段模式要求 eager、`pp_size=1`。运行时不会自动拆分任意模型或合并不同 rank 的媒体。若要启用 Trainer 的 Encoder Parallel 输入传输，模型适配器需支持分片媒体并显式设置 `LegoAdapter(..., supports_encoder_parallel=True)`。完整窗口的原输入需要同时驻留。当前按单次反向的默认同步方式执行，更新前完成所有阶段。未提供按参数域延迟归约、跨 PP 传输或异步流重叠。时间线验证操作次序、依赖和主机时间区间，设备并发与峰值需另用设备 profiler 测量。

### 多阶段训练如何冻结参数

沿用模型构建器的 `model.freeze_config`，按模块全名匹配，支持通配符。将下面的字段合入已有 Qwen3-Omni 配方的 `model` 节点，保留原来的模型构建目标。每次启动配置一个训练阶段。

```yaml
model:
  freeze_config:
    - thinker.visual
    - thinker.audio_tower
```

| 本阶段训练的模块 | 待冻结的模块 |
|---|---|
| 只训练文本 | 上面的两个塔 |
| 只训练视觉 | `thinker.model`、`thinker.lm_head`、`thinker.audio_tower` |
| 只训练音频 | `thinker.model`、`thinker.lm_head`、`thinker.visual` |
| 视觉与音频 | `thinker.model`、`thinker.lm_head` |
| 文本和投影层 | `thinker.visual.patch_embed`、`thinker.visual.pos_embed`、`thinker.visual.blocks`、`thinker.audio_tower.conv*`、`thinker.audio_tower.layers`、`thinker.audio_tower.ln_post` |
| 只训练投影层 | 上一行再加 `thinker.model` 和 `thinker.lm_head`，保留视觉 merger、DeepStack merger 和音频 proj1、proj2 |
| 整模训练 | 移除冻结配置，按模型默认设置构建 |

冻结权重时保留前向。若输入来自可训练上游，梯度仍需穿过冻结层。不要按模块的冻结状态统一使用 `no_grad()` 或 `detach()`。特征桥按每个输出的 `requires_grad` 决定是否保存梯度入口，纯常量只传值。分组反向仍按计划清理记录。可微特征未收到预期梯度时仍会报错。

例如只训练视觉塔，窗口中有图片微批和纯文本微批。图片的损失仍须反向穿过文本模型。纯文本的损失只参与指标和原有归一化。VLMTrainer 分阶段模式会在整个窗口没有可微损失时报告错误，避免空更新。自行使用 `run_window` 时，由回调检查 `loss.requires_grad`。推理请用 `training=False`。

切换阶段前完成当前窗口，并用 `model.zero_grad(set_to_none=True)` 清除旧梯度。确保优化器包含新解冻的参数。使用分片训练时，在构建并行布局和优化器前确定冻结规则，换阶段后按新规则加载权重并重新构建。所有参与通信的设备应保持一致的冻结规则。

### 与 Encoder Parallel 联用

假设文本模型每次处理一个微批，视觉塔每次处理两个，音频塔每次处理四个。两张卡可以一起处理一张图，同时各自处理不同的音频。把下面的字段合并到训练配方，并按设备数调整数据并行、FSDP 和全局批量。示例要求一次更新有四个微批或其整数倍。

```yaml
accelerator:
  tp_size: 2
  cp_size: 1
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

`group_size` 决定一次调用合并多少个微批。`encoder_cp_size` 决定同一条媒体最多由多少个进程分担。每个编码器独立使用解码器 CP × TP 通信域，CP 大小必须整除该域。Qwen3-Omni 要求解码器 CP 为 1、关闭序列并行。只配置 `audio` 时，图片和视频仍可本地编码。只配置 `vision` 时，音频在本地编码。未声明分模态选项的旧配置中，`enabled: true` 会启用视觉并行，有音频塔的双塔模型还会启用整段音频分发，顶层 `encoder_cp_size` 只控制视觉。

**为什么音频不能直接平分？** Qwen3-Omni 的三次卷积会对帧序列降采样，注意力层又会合并多个卷积块。切在卷积块内部会改变边界值和位置编号。切在同一注意力窗口内部会丢失跨卡的上下文。

以卷积块 100 帧、注意力窗口 200 帧、输入 317 帧为例。

| 音频 CP | 第一个进程 | 第二个进程 | 恢复的输出 |
| --- | --- | --- | --- |
| 1 | 本轮负责整段 317 帧 | 可以处理下一条音频 | 42 行 |
| 2 | 前 200 帧 | 后 117 帧 | 26 行 + 16 行 |

[音频分发](../../../hyper_parallel/distributed/encoder_parallel/audio.py)在 CPU 去掉无效帧。每条录音先分配到一个 DP 组，组内再按完整注意力窗口分发。接收者把多个微批的本地片段合在一起编码。可求导的变长 AllGather 收集特征，再按录音和微批原顺序拆回。反向时，各进程收到自己负责的行对应的梯度。空闲进程也参与通信。

上表把窗口设成 200 帧，方便演示。Qwen3-Omni 常用配置为 `n_window=50`、`n_window_infer=800`。此时 317 帧只占一个窗口，即使开两路音频 CP，仍由一张卡完成。换成 1700 帧就有三个窗口。第一张卡拿第一个 800 帧和末尾 100 帧，第二张拿中间 800 帧。收集结果时按原序排回 221 行，解码器看到的顺序不变。

这项音频 CP 只适用于模型声明过的独立窗口。短于一个窗口的音频仍由一个进程执行。多条短音频按累计帧数分配给组内空闲的进程。若模型使用全局注意力，需要单独实现跨分片的注意力计算。当前 Qwen3-Omni 的窗口切分依赖 100 帧卷积块，其他几何配置会在启用音频 CP 时被拒绝。

### 按模型选择接入方式

| 模型 | 视觉执行方式 | LEGO 交给解码器的内容 |
| --- | --- | --- |
| Qwen3-Omni | 图片、视频支持 DP 和 CP，音频单独设置 | 主特征、各层 DeepStack 特征、音频特征 |
| Qwen3.5、Qwen3.5-MoE、DeepSeek V4.1、GLM5-Next、Kimi K3、Qwen4-Exp | 复用已有分片、注意力和投影规则，需开启视觉 Encoder Parallel | 已经完成路由的特征及其解码器位置 |
| Qwen3-VL-MoE、Qwen4-MoE、Kimi K2.6 | 按完整图片或视频做 DP，视觉 CP 为 1 | 模型原生的图像和视频输出，保留 DeepStack 或时间池化 |

已有模型若通过 `plan.encode_and_route` 插入视觉结果，可注册 [bind_routed_vision](../../../hyper_parallel/lego/routed_vision.py)。保持原配方的注意力替换。常规路径把多个微批的分片拼成一次视觉前向，随后按原计划逐批投影和路由。打开 `packed_attention` 时每批有独立的补齐位置，保留各自的视觉前向，LEGO 仍按组回传。

按完整媒体分配的新模型可参考 [WholeMediaBridge](../../../hyper_parallel/models/whole_media.py)，视觉输入需提供 THW 网格和匹配的像素块。若增加独立的音频塔，在并行适配器中提供 `bind_audio`，返回梅尔频带数、从输入帧数到输出行数的计算函数及可独立编码的窗口长度。未声明独立窗口时只能按整条音频分工。还需在模型入口和 LEGO 音频阶段都调用 `encode_audio_group`，确保普通路径与分阶段路径使用同一份切分计划。

[单进程用例](../../../tests/ut/lego/test_multimodal.py)和[双进程用例](../../../tests/st/lego/_test_omni_parallel.py)采用小模型。双进程 CPU 验证实际分发与通信，解码器采用完整副本，测试显式归约梯度。四进程用例分成两组，轮流让一组只有文本，检查空组仍能参与反向且不会产生非零音频梯度。Qwen4-MoE 需按[专用环境说明](../../../hyper_parallel/models/qwen4_moe_exp/README.md)单独运行。生产 TP、FSDP 和硬件性能需要额外验收。

在安装了相应依赖的环境中分别运行以下用例。昇腾用例需要两张可用的卡，使用同一份权重对比整段分发、窗口切分和未切分的音频塔，逐参数检查梯度。

```bash
# 双进程 CPU，Qwen4-MoE 专用环境
python3 -m pytest -q tests/st/lego/test_lego_gloo.py::test_qwen4_moe_encoder_parallel
# 双卡昇腾，Qwen3-Omni 音频
python3 -m pytest -q tests/st/lego/test_lego_hccl.py
```

## 5. 验证新模型

先用同权重同输入验证整模与分组的输出、每个参数梯度、更新次数和更新后的权重。覆盖空模态、不同长度、重复媒体 ID、尾组、纯文本与异常重试。加入按特征来源区分的样本，检查占位符与来源映射。随机层或有状态层须单独核对分组对 RNG 与状态更新的影响。

```bash
python3 -m pytest -q tests/ut/lego tests/ut/trainer/test_vlm_trainer.py
python3 -m pytest -q tests/ut/auto_models/models/qwen3_omni/test_lego_adapter.py
python3 -m pytest -q tests/st/lego/test_lego_gloo.py
```

最后一项包含双进程和四进程的 CPU 通信与反向测试。新模型接入时，应额外对照同一并行拓扑下的整模梯度和更新结果。
