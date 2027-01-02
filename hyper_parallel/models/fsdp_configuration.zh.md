# 按模型类型配置 FSDP

[English](fsdp_configuration.md) | **简体中文** | [模型训练](README.zh.md) | [多模态接入](multimodal_integration.zh.md)

同样是 8 张卡、4 个数据副本，为什么 Qwen3.5 图文训练用 `dp_shard_size: 8`，Qwen3-Omni 却用 4？前者把每条序列分给两张卡，这两张卡也可以协作保存参数。后者把同一个矩阵分给两张卡，每张卡持有不同的矩阵切片，只有持有同一切片的 4 张卡才能再一起分片。

先按下表选择起点，再算分片数。第 3 节给出可合入原 YAML 的片段，第 4 节解释包装、融合与预取，第 5 节用于验收，第 6 节列出全部 42 份配方。本文针对 Trainer 的 eager 路径。直接调用分片 API 时请看 [FSDP 指南](../../docs/guide/fsdp.zh.md)。

## 1. 我该从哪份配方开始？

| 训练对象 | 建议先看 | 首先确认 |
| --- | --- | --- |
| 稠密文本 | [Qwen3](qwen3/recipe/qwen3.yaml) · [Qwen3.8](qwen3_8/recipes/train.yaml) | 是整层调用，还是注意力和 MLP 分开调用？ |
| MoE 文本 | [Qwen3-MoE](qwen3_moe/recipes/train.yaml) · [DeepSeek-V3.2](deepseek_v32/recipes/train_parallel_offline.yaml) | 每组专家分配给哪些卡？同一组专家还有几份副本？ |
| 图文及图文 MoE | [Qwen3.5](qwen3_5/recipes/train_lego.yaml) · [GLM5-Next](glm5_next/recipes/train_lego.yaml) · [Qwen4-Exp](qwen4_exp/recipe/train_lego.yaml) | 编码器是否跳过塔入口？是否有精度例外或显式类名？ |
| 图文音频 | [Qwen3-Omni](qwen3_omni/recipe/train_lego.yaml) | 音频卷积、层和投影各由哪个 Root 管理？ |
| 词表并行或多机流水线 | [DeepSeek-V4.1](deepseek_v41/recipe/train_lego.yaml) · [Kimi K2.6](kimi_k26/recipes/train_lego.yaml) · [Kimi K3](kimi_k3/recipe/kimi_k3.yaml) | 每个流水段还有多少卡可用于分片？ |
| 视频生成 DiT | [Wan2.1](wan2_1/tools/wan2_1_t2v_14b_full.yaml) | 自注意力、交叉注意力和前馈层如何分片？ |

## 2. 先算每组有多少卡，再选分片数

`accelerator` 决定计算分工。TP 切张量，CP 切序列，PP 切流水段，EP 切专家，VP 切词表。先算每段进程数 `N = world_size / PP`，再算独立读取样本的副本数 `DP = N / (TP × CP)`。EP 和 VP 在同一段内重新分组。计算 DP 时不要再除以它们。

`fsdp_config` 决定一份参数由多少卡共同保存。下面的 D、E、V 只是表中缩写。各分片数必须为正整数，并且整除对应组大小。

| 参数 | YAML 字段 | 可用卡数 | 分片后的副本组数 |
| --- | --- | --- | --- |
| 普通参数 | D = `dp_shard_size` | `DP × CP = N / TP` | `N / (TP × D)` |
| EP 分配后的专家参数 | E = `edp_shard_size` | `N / EP` | `N / (EP × E)` |
| 启用 VP 的词表参数 | V = `vdp_shard_size` | `N / VP` | `N / (VP × V)` |

分片数取 1 时，各副本保存本地完整切片，仍可能需要同步梯度。取组大小时，组内仅有一份分散保存的切片。取中间值即混合分片（HSDP），多组各留一份。显存紧张可先增大分片数，有余量再比较较小分片组的通信时间。`vp_size: 1` 时 V 归一为 1。专家参数实际使用哪张网格还取决于模型的 EP 布局。

**8 卡算例**。DeepSeek-V3.2 取 TP 2、CP 2、EP 4、PP 1。DP 为 2。普通参数可用 4 卡，D 取 2 后有两组副本。专家可用 2 卡，E 取 2 后只有一组。把 E 改成 4 会在建网格时失败。若全局批量为 8、每卡微批为 1，普通梯度累积每次更新要跑 `8 / (2 × 1) = 4` 个微批。

## 3. 按模型选择配置

以下片段只展示相关字段。保留完整配方里的模型、数据、批量、精度和损失设置。修改卡数时，先用第 5 节的代码重新检查布局。

### 3.1 稠密文本

[Qwen3](qwen3/qwen3_spec.py) 和 Qwen3.5 文本配方从 D 1 开始。下方 [Qwen3.8 训练配方](qwen3_8/recipes/train.yaml) 在 8 卡上用 CP 2，DP 4，D 8。只有普通参数时保留 E 和 V 的默认值 1。

```yaml
accelerator:
  tp_size: 1
  cp_size: 2
  ep_size: 1
  pp_size: 1
fsdp_config:
  dp_shard_size: 8
  forward_prefetch_depth: 1
  backward_prefetch_depth: 1
  reduce_comm_interval: 3
```

通用计划把一层拆为注意力与 MLP 两个单元。前向按调用顺序拉取权重，默认每个单元用完后重新分片。若嵌入表和输出头共享同一权重，或分块损失直接读取 `lm_head.weight`，把共享权重或直接读取的输出头保留在外层 Root，避免依赖不会执行的前向钩子。

### 3.2 MoE 文本

[DeepSeek-V3.2 并行配方](deepseek_v32/recipes/train_parallel_offline.yaml) 对应前面的 8 卡算例。若改 CP，还要核对 DSA 注意力的 `kv_cp_size`。单卡 `train.yaml` 省略了并行字段，DeepSeek-V3 两份配方同样从 D/E 为 1/1 开始。

```yaml
accelerator:
  tp_size: 2
  cp_size: 2
  ep_size: 4
  pp_size: 1
fsdp_config:
  dp_shard_size: 2
  edp_shard_size: 2
  reshard_after_forward: true
  reshard_after_backward: true
  mix_precision:
    param_dtype: bfloat16
    reduce_dtype: float32
    cast_forward_inputs: false
```

- [Qwen3-MoE](qwen3_moe/adapter/registration.py) 使用 D 8、EP 1。模型有专家并不要求开启 EP。启用 EP 时先确认专家数、分配规则和 E 均可行，再检查专家模块是否使用专家网格。
- [通用计划](fsdp_plan.py) 按路由器、专家、共享专家的次序列出实际存在的单元。[Qwen2-MoE](qwen2_moe/adapter/registration.py) 和 [Qwen3.5-MoE](qwen3_5_moe/qwen3_5_moe_spec.py) 的 `shared_first_fsdp_plan` 把共享专家放在路由器前。Qwen2-MoE 有注册代码，当前目录没有独立训练 YAML。
- 如果代码按下标访问 `ModuleList` 中的专家，列表本身不会收到前向调用。通用计划会保留整个外层 MoE。自定义计划要显式覆盖 EP 需要的专家单元。

### 3.3 图文和图文 MoE

[Qwen3.5](qwen3_5/qwen3_5_spec.py) 从普通图文配方的 D 1、编码器并行示例的 D 2 到 LEGO 示例的 D 8，选值随设备布局变化。它和 Qwen3.5-MoE 的图文计划保留视觉块，移除单独的 `patch_embed` 和 `merger` 包装。这些参数由上级管理。[视觉并行代码](qwen3_5/components/encoder_parallel.py) 会直接调用塔内组件，可能跳过 `model.visual(...)`。独立视觉 Root 包住整次编码调用，能覆盖这条路径。

| 模型 | 需要保留的差别 |
| --- | --- |
| Qwen3.6-MoE、Qwen3.8 | 图文 LEGO 入口分别复用 Qwen3.5-MoE、Qwen3.5 的适配路径。按实际加载的类和参数名检查包装。 |
| [Qwen3-VL-MoE](qwen3_vl_moe/adapter/registration.py) | TP 2、EP 2、D/E 4/4。保留各视觉块的边界，核对 DeepStack 多层特征也收到梯度。 |
| [Qwen4-MoE-Exp](qwen4_moe_exp/adapter/registration.py) | 同样使用 4/4。词表按 TP 切，路由专家按 EP 分配，线性注意力、PLE 和共享专家等保留 TP 复制布局。 |

**GLM5-Next 的精度例外**。普通配方 D/E 为 4/2。下面的 [LEGO 配方](glm5_next/recipes/train_lego.yaml) 用 8/4，保留超连接和遗忘门参数的 FP32 规则，另把视觉参数设为 FP32。迁移模型时检查通配符是否仍命中预期参数。

```yaml
fsdp_config:
  dp_shard_size: 8
  edp_shard_size: 4
  mix_precision:
    param_dtype: bfloat16
    reduce_dtype: float32
    cast_forward_inputs: false
    custom_params:
      model.visual.*:
        param_dtype: float32
      model.language_model.layers.*.*_hc.*:
        param_dtype: float32
      model.language_model.layers.*.self_attn.forget_gate.A_log:
        param_dtype: float32
      model.language_model.layers.*.self_attn.forget_gate.dt_bias:
        param_dtype: float32
```

**Qwen4-Exp 的类名覆盖**。普通和编码器并行配方用 4/2，下面的 [LEGO 配方](qwen4_exp/recipe/train_lego.yaml) 用 8/4。三者都明确按类包装并关闭双向预取。清空 `wrapper_class` 会切回模型计划，同时改变单元边界和融合标记，应单独对照验证。

```yaml
fsdp_config:
  wrapper_class:
  - Qwen4ExpTextDecoderLayer
  - Qwen4ExpVisionBlock
  - Embedding
  dp_shard_size: 8
  edp_shard_size: 4
  forward_prefetch_depth: 0
  backward_prefetch_depth: 0
```

### 3.4 图文音频和独立 Root

[Qwen3-Omni 整模配方](qwen3_omni/recipe/qwen3_omni_single.yaml) 用 TP 1、D 8 并开启 CPU 卸载。下方 [LEGO 配方](qwen3_omni/recipe/train_lego.yaml) 用 TP 2、D 4，关闭卸载。两者还改变了计算布局，不能直接用时间差判断卸载的收益。

```yaml
accelerator:
  tp_size: 2
  cp_size: 1
  ep_size: 1
  pp_size: 1
fsdp_config:
  dp_shard_size: 4
  enable_offload: false
  forward_prefetch_depth: 1
  backward_prefetch_depth: 1
  reshard_after_forward: true
  reshard_after_backward: true
```

Root 是一次调用最外层的 FSDP 单元。普通训练通常调用整个模型。LEGO 可以先编码两批图像，再单独编码四批音频，最后逐批解码。[模型构建器](stage_roots.py) 用 `module_paths` 把原模型子树分给各编码器，剩余部分归解码器。它在整模上生成一次子模块计划，再把对应单元分到各 Root 内。参数名、优化器和每个窗口的更新次数保持不变。

| Omni 调用 | 独立包装的子模块举例 | Root 自己管理的参数举例 | 默认融合 |
| --- | --- | --- | --- |
| 视觉 | `thinker.visual.patch_embed`、`blocks.0`、`merger` | 其余视觉参数 | 这些子单元开，Root 关 |
| 音频 | `thinker.audio_tower.layers.0` 等完整音频层 | 音频卷积和投影 | 音频 Root 和子单元全开 |
| 解码 | `thinker.model.layers.0.self_attn`、前馈单元 | 最终归一化等剩余参数 | 默认关 |

- 分阶段路径要求 eager 和 `pp_size: 1`。每次 `stage.forward` 和 `adapter.decoder_forward` 进入对应的 Root。前后向预取和归约都在本树内完成。比如视觉反向无需拉取音频参数。
- 路径不存在或重叠会报错。阶段未声明路径、参数跨阶段共享，或共享父模块上有归属未声明的直属参数时，保留整模 Root。此时必须经过整模调用触发钩子。普通整模计划也融合音频层，剩余音频参数沿用整模 Root 设置。
- 只训练音频时，设置 `model.freeze_config` 为 `["thinker.visual", "thinker.model", "thinker.lm_head"]`。冻结的解码器仍需把损失梯度传到音频特征。按模型计划包装时，冻结单元保留前向预取，反向按需拉取。检查冻结权重不变，并确认音频梯度存在。

### 3.5 大规模 MoE、词表并行和流水线

[DeepSeek-V4.1](deepseek_v41/deepseek_v41_spec.py) 的视觉优先计划先列编码器，再列文本嵌入。下方 [LEGO 示例](deepseek_v41/recipe/train_lego.yaml) 按 16 个进程设计。DP 4，普通参数组 16 卡、分成两组各 8 卡。每组专家和词表分区各有两张卡持有同一切片，E 和 V 都为 1，保留两份。拓扑下限 8 无法说明完整配方适合 8 卡。

```yaml
accelerator:
  tp_size: 1
  cp_size: 4
  ep_size: 8
  vp_size: 8
  pp_size: 1
fsdp_config:
  dp_shard_size: 8
  edp_shard_size: 1
  vdp_shard_size: 1
```

- [Kimi K2.6](kimi_k26/adapter/registration.py) 两份配方均需至少 512 个进程。EP 128 后每份专家有 4 张卡可用，E 4。D 128 在 TP 1 时有四组副本，在 LEGO 的 TP 2 时有两组。LEGO 示例冻结视觉塔，并使用原生损失。
- [Kimi K3](kimi_k3/kimi_k3_spec.py) 的 PP 4 配方在 1024 卡时每段 256 卡，TP 4、CP 2，DP 32，D 64、EP 64、E 4。可选 MTP 块有独立预取范围。流水分区关闭计划中的通信融合，MPipe 预处理副本单独包装视觉末层归一化。不要在该流水线全局打开融合。8 卡 LEGO 配方另用 PP 1、D/E 8/4。

**如何改为 A5 8 卡裁剪验证。** 在这三份 LEGO 配方中保持 PP 1、微批 1、视觉分组 2。先选择下表的布局，再按[实验记录](../../docs/design/lego/lego_training_recipes.md)准备裁剪模型、算子和数据。表中全局批量均为 8。只改进程数会改变微批次数，Kimi K2.6 还必须缩小 EP 和分片组。

| 模型 | TP / CP / EP / VP | D / E / V | 视觉 CP | 每次更新的微批数 | 实测序列长度 |
| --- | --- | --- | --- | --- | --- |
| DeepSeek-V4.1 | 1 / 4 / 8 / 8 | 8 / 1 / 1 | 4 | 4 | 4096 |
| Kimi K3 | 1 / 2 / 2 / 1 | 8 / 4 / 1 | 2 | 2 | 4096 |
| Kimi K2.6 | 2 / 1 / 2 / 1 | 4 / 4 / 1 | 1 | 2 | 2048 |

以 DeepSeek-V4.1 为例，八卡时 DP 从 4 降为 2。一次更新里，视觉塔先处理微批 0 和 1，再处理 2 和 3，解码器仍调用四次。D 保持 8，普通参数从两组副本变成一组。EP、VP 均为 8，每份专家和词表切片只剩 1 张卡，E、V 取 1。

### 3.6 视频生成 DiT

[Wan2.1](wan2_1/adapter/registration.py) 走 DiTTrainer。通用计划识别 `blocks.*.attn1`、`attn2` 和前馈层，分别处理自注意力、交叉注意力和前馈计算。下方 [14B 配方](wan2_1/tools/wan2_1_t2v_14b_full.yaml) 使用 D 8 和全量激活重计算，`reshard_after_backward: false` 允许在累积期间保留展开的权重。全局批量 8、DP 8、微批 1 时只有一个微批，已经是最后一次反向。

```yaml
fsdp_config:
  dp_shard_size: 8
  reshard_after_forward: true
  reshard_after_backward: false
  reduce_comm_interval: 3
  comm_fusion: false
```

**校验范围**。Wan 的并行字段单独通过布局检查。当前 [DiT 入口](../../scripts/train_dit.py) 调用通用训练解析器，原 YAML 缺少其要求的 `dataset.data_config.max_seq_len`。完整配置在构建模型之前就会停止。运行前需先对齐数据配置，本文仅记录现有分片策略。

## 4. 从 YAML 到实际通信

### 4.1 接新模型时，先把一次前向画成调用顺序

先列出哪些参数在哪个 `module(...)` 调用里第一次用到。假设新模型有两个视觉块、一个独立投影器、两层文本网络和一个最终归一化层。训练一批图文时，调用顺序如下。

```text
pixels → vision_tower.blocks.0 → vision_tower.blocks.1 → mm_projector
       → layers.0.self_attn → layers.0.mlp → layers.1.self_attn → layers.1.mlp → norm
```

**一个 `fully_shard` 单元管理一组在同一个调用边界内使用的参数。** [底层 API](../core/fully_shard/api.py) 在模块上安装分片管理和前后向钩子。通常在进入前向前拉取分片，用完后按策略重新分片。反向需要完整参数时再次拉取，梯度就绪后执行归约。副本网格还可能有 AllReduce。预取可以提前发起下一次拉取。调用次数、参数数和通信次数是三个不同的量。

| 在这个模型里 | 建议的包装 | 理由 |
| --- | --- | --- |
| `vision_tower.blocks.0` | 整个块一个单元，开启融合 | 块内注意力和 MLP 一起用。保留整块可以合并小通信。 |
| `mm_projector` | 独立单元，默认不融合 | 有自己的前向。是否融合用选择器单独测试。 |
| `layers.0` | 注意力和 MLP 各一个单元 | 前一个单元可以先释放完整权重，减小同时驻留的参数量。 |
| `norm` | 保留在解码 Root | 两个小参数可由外层管理，省去额外调用边界。 |

以下示例可在仓库根目录用 Python 直接运行。它用线性层代替注意力计算，保留真实模块路径，调用仓库的计划和预取函数。无需通信组。接入自己的模型时，把最后一段的 `Example()` 换成完成模块替换和重算包装后的模型，使用该模型注册的计划函数。

```python
from torch import nn

from hyper_parallel.distributed.fsdp_plan import prefetch_links
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan


def inspect_plan(model):
    modules = dict(model.named_modules())
    plan = transformer_fsdp_plan(model)
    names = [unit.fqn for unit in plan]
    assert len(names) == len(set(names))
    links = prefetch_links(plan, forward_depth=1, backward_depth=1)
    for unit in plan:
        assert unit.fqn in modules
        forward, backward = links[unit.fqn]
        print(unit.fqn, unit.scope, unit.comm_fusion, forward, backward)
    return plan


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Linear(8, 8)
        self.mlp = nn.Linear(8, 8)

    def forward(self, x):
        return self.mlp(self.self_attn(x))


class Example(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_tower = nn.Module()
        self.vision_tower.blocks = nn.Sequential(Layer(), Layer())
        self.mm_projector = nn.Linear(8, 8)
        self.layers = nn.Sequential(Layer(), Layer())
        self.norm = nn.LayerNorm(8)

    def forward(self, x):
        features = self.mm_projector(self.vision_tower.blocks(x))
        return self.norm(self.layers(features))


model = Example()
plan = inspect_plan(model)
assert len(plan) == 7
```

**输出怎么读**。七行对应七个子单元。每行依次是模块名、预取范围、计划融合标志、前向目标和反向目标。Root 由管理器最后添加，所以没有 `norm` 一行。以默认深度 1 为例，实际得到以下两条队列。

```text
vision_tower.blocks.0 vision_tower.blocks True ('vision_tower.blocks.1',) ()
vision_tower.blocks.1 vision_tower.blocks True ('mm_projector',) ('vision_tower.blocks.0',)
mm_projector vision_tower.blocks False () ('vision_tower.blocks.1',)
layers.0.self_attn layers False ('layers.1.self_attn',) ()
layers.0.mlp layers False ('layers.1.mlp',) ()
layers.1.self_attn layers False () ('layers.0.self_attn',)
layers.1.mlp layers False () ('layers.0.mlp',)
```

### 4.2 从候选单元生成包装顺序和预取队列

接入时要区分三个顺序。**调用顺序**由模型实际执行决定。**安装顺序**保证子模块先取得自己的参数。**预取顺序**告诉已经安装的单元可以提前准备谁。下面逐步跟踪上面的例子。

[FSDP2Manager](../distributed/_builder/fsdp_adapter.py) 按以下顺序选择边界。先包装最深的子模块，最后包装 Root，接管未分给子单元的参数。

1. 非空 `wrapper_class` 按运行时类名精确匹配。类名不能写成模块路径。避免选择无参数、跨子树共享参数或实际绕过的模块。
2. 否则使用 `ModelAdapterSpec.fsdp_plan(model)` 返回的有序 [FSDPUnitSpec](../distributed/fsdp_plan.py) 列表。`fqn` 是完整模块名，`role` 描述作用，`scope` 划分预取队列。显式计划遗漏 EP 单元会报错。
3. 整模没有类名或计划时自动发现解码层。按类和自动发现两种路径都会补齐所需专家。独立 Root 在分配计划时会为没有专用计划的模型使用 `transformer_fsdp_plan`。

**七个候选单元怎么来的？** [通用计划](fsdp_plan.py) 先读取最终的 `named_modules()`。识别名称时暂时去掉 `_checkpoint_wrapped_module`，输出时恢复真实路径。它识别 `layers.N`、`blocks.N`、`transformer_blocks.N` 和 `stages.N`。上例的 `vision_tower.blocks.N` 位于视觉塔，保留两个整块。`layers.N` 位于文本网络，拆为两个注意力和两个 MLP。再把 `mm_projector` 追加到视觉队尾，得到 2 + 1 + 4 个单元。`norm` 没有独立边界。**计划只根据模块树和模型规则推导顺序，不执行一次前向。** 如果真实调用先算共享专家，或者使用自定义塔名，就要选择匹配的计划或自己声明顺序。

**安装时自底向上。** [参数归属检查](../distributed/_builder/fsdp_adapter.py) 收集参数的所有别名，找出能覆盖所有别名的最深包装单元，找不到时归 Root。子单元按照路径中点的数量降序稳定排序。每次调用 `fully_shard` 前，管理器根据本单元的源布局选择普通、专家或词表网格，传入混合精度、复制例外和融合选项。已经由子模块接管的参数不会在父级重复分片。

上例走整模路径时，六个含两个点的路径先安装，再安装 `mm_projector`，最后是 Root。下方省略了网格和精度等关键字，展示管理器的等价调用顺序。使用 Trainer 时无需手动再调用一次。

```text
fully_shard(vision_tower.blocks.0) → fully_shard(vision_tower.blocks.1)
→ fully_shard(layers.0.self_attn) → fully_shard(layers.0.mlp)
→ fully_shard(layers.1.self_attn) → fully_shard(layers.1.mlp)
→ fully_shard(mm_projector) → fully_shard(model)
```

**预取时按调用顺序。** [预取生成函数](../distributed/fsdp_plan.py) 先按 `scope` 分组，保留各组在计划中的出现顺序。上例视觉队列为两块加投影器，宽度 1。第一个块请求第二个块，第二个块请求投影器。文本队列为四个单元，宽度 2。即使投影器最后安装，也不会被排到文本层之后。按类选择或自动发现的路径没有显式计划，管理器改用模块遍历顺序，预取后面或前面相邻的指定数量单元。

计划路径的偏移量为 `同一范围内最宽普通层的单元数 × 深度`，计算层宽时跳过 Engram 和 PLE。正向按计划遍历，反向先反转列表。深度为 1 时，`layers.0.self_attn` 向前看两个单元，找到 `layers.1.self_attn`。首个嵌入或输出头可预填队列。深度 0 关闭该方向预取。若自定义目标，`None` 表示推导，空元组表示没有目标。

### 4.3 注册模型并拆开多模态调度

对于已经能通过 Encoder Parallel 路由图像，并且解码器已经支持 `RoutedVision` 的新模型，可以在[注册代码](registry.py)里用下方函数更新已有的 [ModelAdapterSpec](adapter_spec.py)。第 4.1 节的玩具网络只用于打印队列。实际模型还需要[实现编码和插入特征的接口](multimodal_integration.zh.md)。没有多模态阶段的文本模型只需设置 `fsdp_plan`。

```python
from dataclasses import replace
from functools import partial

from hyper_parallel.lego.routed_vision import bind_routed_vision
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan


def register_training_paths(spec, get_encoder_parallel_spec):
    return replace(
        spec,
        encoder_parallel=get_encoder_parallel_spec,
        fsdp_plan=transformer_fsdp_plan,
        lego=partial(
            bind_routed_vision,
            module_paths=("vision_tower", "mm_projector"),
        ),
    )
```

如果模块命名不符合通用计划的识别规则，按真实调用顺序构造 `FSDPUnitSpec`。例如自定义塔名为 `camera`，第一个包装单元可以写成 `FSDPUnitSpec("camera.blocks.0", "encoder_block", "camera.blocks", comm_fusion=True)`。同时更新 `module_paths`。自定义计划应返回全部需要独立包装的单元，包括其他阶段和必要的专家。路径使用替换和重算后的实际名字。显式预取目标应留在同一棵树内。

现在让上例每次更新处理两个微批，视觉分组取 2。把 `vision_tower` 和 `mm_projector` 一起交给视觉阶段。投影器如果在视觉前向里执行却被分给解码器，调用时就可能拿到分片权重。

| 时刻 | 谁在工作 | 实际数据和通信 |
| --- | --- | --- |
| 构建时 | [构建器](_transformers/model_builder.py) 和 [独立 Root](stage_roots.py) | 先对完整模型生成计划。解码 Root 得到四个文本单元及剩余的 `norm`，视觉 Root 得到两个块和投影器。每棵树各调用一次管理器，子模块先装，Root 最后装。 |
| 视觉前向 (0,1) | `stage.forward` → 视觉 Root | Encoder Parallel 分发像素并回传特征。视觉块按本树队列预取。[FeatureBridge](../lego/lego_bridge.py) 按微批和端口保存特征及反向所需的关联。 |
| 解码 (0)，再解码 (1) | `adapter.decoder_forward` → 解码 Root | 每批取自己的特征，插入文本输入，完成解码前反向。桥接层收集两份特征梯度。文本预取不会启动视觉 AllGather。 |
| 视觉反向 (0,1) | 视觉计算图 | 梯度收齐后沿原图反传，重算模式则先重建图。默认反向预取从投影器到第二块、再到第一块。训练器在窗口结束后统一更新一次。 |

在训练器构建完成后检查 `base.hsdp_model_parts`。本例应有两棵树、七个子单元和两个根单元。若只有一个 Root，先查日志中的 `Using one FSDP root`，再核对阶段路径、跨阶段共享权重和父模块直接持有的参数。`wrapper_class` 只影响子单元选择。

**父模块上的参数由谁管理？** [DeepSeek-V4.1](deepseek_v41/deepseek_v41_spec.py) 把 `model.vision` 和 `model.aligner` 交给视觉 Root。图像起止和换行向量则由[解码器插入图像特征时](deepseek_v41/modeling_deepseek_v41.py)使用。适配器在 `ModelAdapterSpec` 中声明这三个参数属于解码 Root。

```python
lego_decoder_params=("model.image_start", "model.image_end", "model.image_newline"),
```

[构建器](stage_roots.py) 在解码视图中复用父模块的参数注册表。解码 Root 拉取或重新分片权重时，原模型立即读到相同的张量，优化器和检查点仍使用原参数名。只有父模块的全部直属参数都由解码器独占时才做这项声明。若新增参数未声明，或一个参数同时注册在视觉和解码两侧，构建器会保留整模 Root。

下面的函数接收已经构建的 `VLMTrainer`。它会打印**实际安装**的单元、归属参数张量数、融合策略和融合组。若计划有视觉块但输出只出现一个大塔，检查 `wrapper_class` 或模型是否选中了其他注册入口。若策略为真但某单元没有融合组，先看该单元是否实际持有可融合参数。属性名属于当前实现的调试接口。

```python
def show_fsdp_units(trainer):
    for index, root in enumerate(trainer.base.hsdp_model_parts):
        for name, module in root.named_modules():
            scheduler = getattr(module, "hsdp_scheduler", None)
            if scheduler is None:
                continue
            state = scheduler.hsdp_state
            policy = scheduler.comm_fusion_policy
            print(index, name or "<root>", len(state.hsdp_params),
                  policy.enable_comm_fusion, state.param_group is not None)
```

把第 4.1 节的示例按上述子树分组后，检查结果如下。每行依次是 Root 编号、模块路径、直接管理的参数张量数、融合开关、是否已建融合组。视觉 Root 持有 0 个剩余参数仍然有效，三个子单元已经接管了该阶段的全部权重。

```text
0 <root> 2 False False
0 layers.0.self_attn 2 False False
0 layers.0.mlp 2 False False
0 layers.1.self_attn 2 False False
0 layers.1.mlp 2 False False
1 <root> 0 False False
1 vision_tower.blocks.0 4 True True
1 vision_tower.blocks.1 4 True True
1 mm_projector 2 False False
```

这里按模块遍历顺序打印，**不能从打印行号推断预取顺序**。要复核通信顺序，用第 4.1 节的 `prefetch_links` 对照 profiler 中各单元的 AllGather。要复核 LEGO 调度，用 `trainer.lego_runtime.plan(2).operations` 检查本例的四次操作。

### 4.4 哪些单元会融合通信？

每个单元只要满足以下任一条件就启用融合。所在 Root 的 `comm_fusion` 为真，或模型计划给该单元设置了 `comm_fusion=True`，或 `comm_fusion_modules` 命中了该单元。因此全局 `false` 仍会保留计划中的视觉和音频融合。独立音频 Root 的局部配置固定为真。外置 `mm_projector` 和 `model.aligner` 在通用计划中没有默认融合标记。

要额外融合 Omni 中一个已有的注意力单元，可把这段合入 `fsdp_config`。先核对重计算包装后的实际模块路径。

```yaml
fsdp_config:
  comm_fusion: false
  comm_fusion_modules:
    - "fqn:thinker.model.layers.0.self_attn"
```

选择器支持 `root`、类名或 `fqn:完整路径`。`root` 选中每个独立 Root 的剩余参数。选择器只给已有单元加融合，改变边界要改类名列表或模型计划。`comm_fusion_zero_copy` 默认留空，由底层处理。先通过 profiler 核对小通信次数和峰值显存，再判断步时。

**在新模型上做三组对照。** 先用相同的 Encoder Parallel 布局，比较整模和 `lego.group_size.vision=1`。两边逐项一致后，把分组改到 2 测试合批。最后保持分组 2，只给投影器加融合。这样可以分清分阶段调用、批量变化和融合各自带来的影响。下表的选择器一次只选对应模型的一行。

| 模型 | `fsdp_config.comm_fusion_modules` | 该配置在 8 卡裁剪实验中的作用 |
| --- | --- | --- |
| DeepSeek-V4.1 | `["fqn:model.aligner"]` | 32 个视觉块、patch embedding 和视觉归一化已融合，额外融合对齐器后共 35 个单元。 |
| Kimi K3 | `["fqn:mm_projector"]` | 3 层视觉塔的融合单元从 4 个增到 5 个。 |
| Kimi K2.6 | `["fqn:model.mm_projector"]` | 2 层视觉塔的融合单元从 3 个增到 4 个。 |

Kimi K2.6 有一个容易混淆的地方。[TP 规划器](../distributed/_builder/planner.py) 根据编码器声明把视觉塔和投影器作为完整子树复制。在 `plan_overrides` 给子层重复声明 TP 参数布局会导致同一参数被两个边界认领。删除重复声明，保留解码器替换项。投影器仍可单独成为 `fully_shard` 单元并开启融合。详见[实测范围与精度限制](../../docs/design/lego/lego_training_recipes.md)。

### 4.5 怎样在显存、通信和精度之间取舍？

默认值见 [FSDP2Config](build_options.py)，微批行为见 [Trainer 运行时](../trainer/runtime/fsdp.py)。先固定拓扑和包装，每次只改一项。

| 字段与默认值 | 使用方法 |
| --- | --- |
| `reshard_after_forward: true` | 前向结束重新分片，包括 Root 剩余参数。关闭可减少反向前再次拉取的需求，但会延长完整权重的驻留时间。 |
| `reshard_after_backward: true` | 关闭时普通累积可在中间微批保留展开权重，最后一个微批恢复重分片。 |
| `requires_grad_sync: true` | 普通分片累积中可尝试设为假推迟同步，最后一次反向同步。观察未归约梯度的内存。 |
| `forward_prefetch_depth`、`backward_prefetch_depth` 默认 1 | 显存峰值过高时先分别试 0。有余量且计算等待 AllGather 时，再比较 1 或 2。 |
| `reduce_comm_interval: null` | 沿用 Root 默认等待策略。0 表示提交 ReduceScatter 后立即等待，3 允许后续三个单元与其重叠。单位是包装单元，每个微批仍按原规则计算梯度。 |
| `replicate_params: []` | 按完整参数名保留指定参数的副本，例如小型且需要完整读取的权重。核对名称和每卡新增显存。 |
| `mix_precision` | 默认类型留空，`cast_forward_inputs` 默认真。常用 BF16 参数、FP32 归约。`output_dtype` 控制输出。`custom_params` 按完整参数名匹配通配符，避免互相冲突的规则。初始化类型和 `optimizer.fp32_main_params` 另行配置。 |
| `enable_offload: false` | CPU 卸载可减少设备常驻状态，需测量主机内存和传输时间。LEGO 阶段间特征由 `lego.feature_policy` 单独管理。 |

显式设置 `reduce_comm_interval` 或非空 `comm_fusion_modules` 时，设备 eager 调度会按各单元的副本网格决定同步。[VLMTrainer](../trainer/vlm_trainer.py) 对每个 LEGO 操作传入微批索引 0、总数 1。即使窗口中有四次解码，也不能据此假设只在第四次解码时发起通信。优化器仍只更新一次。

## 5. 在启动前和首轮训练中验证

在仓库根目录执行下段代码。它只解析配置并计算逻辑网格，无需初始化通信组。输出依次为拓扑下限、实际 DP、普通参数副本组数。

```python
from hyper_parallel.distributed.mesh import (
    ParallelTopologySpec, infer_minimum_world_size, resolve_parallel_layout,
)
from hyper_parallel.trainer.config.parser import load_training_config

path = "hyper_parallel/models/deepseek_v32/recipes/train_parallel_offline.yaml"
cfg = load_training_config(path)
spec = ParallelTopologySpec.from_config(cfg)
layout = resolve_parallel_layout(spec, world_size=8)
print(infer_minimum_world_size(spec), layout.dp_size, layout.dp_replicate_size)
# 8 2 2
```

1. **检查输入批量**。替换配方和实际进程数。确认全局批量能按 DP 和微批大小分配，层数、专家数、头数与各并行度匹配，再核算参数、优化器、梯度、激活及临时通信缓冲区的峰值。
2. **检查包装**。使用 `--debug.check_fsdp_runtime=true`。检查 `base.hsdp_model_parts`、各 Root 的实际调用、管理器中的 `wrap_modules`、`fusion_units` 和局部 `config.comm_fusion`。若参数缺失，先查 `.forward(...)` 或直接访问 `.weight` 是否绕过钩子。
3. **检查数值**。固定初始权重、样本顺序、总步数和学习率。逐卡比较首步梯度、每步损失及梯度范数、第 1 和第 12 步更新后的权重。使用 FP32 主权重时在优化器接管前保存梯度。若复跑自身也有波动，两侧同时开启 `--training.enable_full_determinism=true` 并分别记录结果。
4. **检查性能**。固定负载，预热后逐步取最慢卡，记录均值、中位数、峰值显存和集合通信次数。小通信减少仍需用端到端步时验证。多模态分组实验参考[配方与测量方法](../../docs/design/lego/lego_training_recipes.md)。

## 6. 全部配方速查

表中使用解析后的默认值，相同模型仅合并表内字段相同的配方。前/后表示前向和反向预取深度，等待间隔为 `reduce_comm_interval`，破折号表示沿用默认值。Wan 一行按原 YAML 的并行字段单独计算。精度、冻结、数据和启动条件请打开对应文件核对。

[拓扑下限](../distributed/mesh.py) 为 `PP × lcm(TP × CP, TP × D, EP × E, VP × V)`。它只检查整除关系。请以目标配方的训练规模和实际显存为准。

| 模型 | 配方 | TP/CP/EP/PP/VP | D/E/V | 前/后 | 等待间隔 | 拓扑下限 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3 | [`qwen3`](qwen3/recipe/qwen3.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | 3 | 1 |
| Qwen3.5 | [`train_text`](qwen3_5/recipes/train_text.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | — | 1 |
| Qwen3.8 | [`train`](qwen3_8/recipes/train.yaml), [`train_online`](qwen3_8/recipes/train_online.yaml), [`train_online_p2p_kv_allgather`](qwen3_8/recipes/train_online_p2p_kv_allgather.yaml) | 1/2/1/1/1 | 8/1/1 | 1/1 | 3 | 8 |
| Qwen3-MoE | [`train`](qwen3_moe/recipes/train.yaml) | 1/1/1/1/1 | 8/1/1 | 1/1 | 3 | 8 |
| DeepSeek-V3 | [`deepseek_v3`](deepseek_v3/recipe/deepseek_v3.yaml), [`deepseek_v3_crop`](deepseek_v3/recipe/deepseek_v3_crop.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | — | 1 |
| DeepSeek-V3.2 | [`train`](deepseek_v32/recipes/train.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | — | 1 |
| DeepSeek-V3.2 | [`train_parallel_offline`](deepseek_v32/recipes/train_parallel_offline.yaml) | 2/2/4/1/1 | 2/2/1 | 1/1 | 3 | 8 |
| Qwen3.5-MoE | [`qwen3_5_moe`](qwen3_5_moe/recipe/qwen3_5_moe.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | 3 | 1 |
| Qwen3.6-MoE | [`train_online`](qwen3_6_moe/recipes/train_online.yaml), [`train_online_p2p_kv_allgather`](qwen3_6_moe/recipes/train_online_p2p_kv_allgather.yaml), [`train_online_p2p_kv_allgather_unpacked`](qwen3_6_moe/recipes/train_online_p2p_kv_allgather_unpacked.yaml) | 1/2/2/1/1 | 8/4/1 | 1/1 | 3 | 8 |
| DeepSeek-V4.1 | [`train_deepseek_v41_online`](deepseek_v41/recipe/train_deepseek_v41_online.yaml) | 1/4/8/1/8 | 8/1/1 | 1/1 | 3 | 8 |
| Qwen3.5 | [`train_vlm`](qwen3_5/recipes/train_vlm.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | — | 1 |
| Qwen3.5 | [`train_vlm_encoder_cp`](qwen3_5/recipes/train_vlm_encoder_cp.yaml) | 1/2/1/1/1 | 2/1/1 | 1/1 | — | 2 |
| Qwen3.5 | [`train_lego`](qwen3_5/recipes/train_lego.yaml) | 1/2/1/1/1 | 8/1/1 | 1/1 | — | 8 |
| Qwen3.8 | [`train_online_vlm`](qwen3_8/recipes/train_online_vlm.yaml) | 1/2/1/1/1 | 8/1/1 | 1/1 | 3 | 8 |
| Qwen3.8 | [`train_lego`](qwen3_8/recipes/train_lego.yaml) | 1/2/1/1/1 | 8/1/1 | 1/1 | — | 8 |
| Qwen3.5-MoE | [`qwen3_5_moe_vlm`](qwen3_5_moe/recipe/qwen3_5_moe_vlm.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | 3 | 1 |
| Qwen3.5-MoE | [`train_lego`](qwen3_5_moe/recipe/train_lego.yaml) | 1/2/2/1/1 | 8/4/1 | 1/1 | — | 8 |
| Qwen3.6-MoE | [`train_online_vlm`](qwen3_6_moe/recipes/train_online_vlm.yaml), [`train_online_vlm_p2p_kv_allgather`](qwen3_6_moe/recipes/train_online_vlm_p2p_kv_allgather.yaml) | 1/2/2/1/1 | 8/4/1 | 1/1 | 3 | 8 |
| Qwen3.6-MoE | [`train_lego`](qwen3_6_moe/recipes/train_lego.yaml) | 1/2/2/1/1 | 8/4/1 | 1/1 | — | 8 |
| Qwen3-VL-MoE | [`train_lego`](qwen3_vl_moe/recipes/train_lego.yaml) | 2/1/2/1/1 | 4/4/1 | 1/1 | — | 8 |
| GLM5-Next | [`train`](glm5_next/recipes/train.yaml) | 1/2/2/1/1 | 4/2/1 | 1/1 | 3 | 4 |
| GLM5-Next | [`train_lego`](glm5_next/recipes/train_lego.yaml) | 1/2/2/1/1 | 8/4/1 | 1/1 | — | 8 |
| Qwen4-Exp | [`qwen4_exp`](qwen4_exp/recipe/qwen4_exp.yaml), [`train_encoder_parallel`](qwen4_exp/recipe/train_encoder_parallel.yaml) | 1/2/2/1/1 | 4/2/1 | 0/0 | — | 4 |
| Qwen4-Exp | [`train_lego`](qwen4_exp/recipe/train_lego.yaml) | 1/2/2/1/1 | 8/4/1 | 0/0 | — | 8 |
| Qwen4-MoE-Exp | [`train_lego`](qwen4_moe_exp/recipes/train_lego.yaml) | 2/1/2/1/1 | 4/4/1 | 1/1 | — | 8 |
| Qwen3-Omni | [`qwen3_omni_single`](qwen3_omni/recipe/qwen3_omni_single.yaml) | 1/1/1/1/1 | 8/1/1 | 1/1 | 3 | 8 |
| Qwen3-Omni | [`train_lego`](qwen3_omni/recipe/train_lego.yaml) | 2/1/1/1/1 | 4/1/1 | 1/1 | — | 8 |
| DeepSeek-V4.1 | [`train_deepseek_v41_vlm_online`](deepseek_v41/recipe/train_deepseek_v41_vlm_online.yaml) | 1/4/8/1/8 | 8/1/1 | 1/1 | 3 | 8 |
| DeepSeek-V4.1 | [`train_lego`](deepseek_v41/recipe/train_lego.yaml) | 1/4/8/1/8 | 8/1/1 | 1/1 | — | 8 |
| Kimi K2.6 | [`train`](kimi_k26/recipes/train.yaml) | 1/1/128/1/1 | 128/4/1 | 1/1 | 3 | 512 |
| Kimi K2.6 | [`train_lego`](kimi_k26/recipes/train_lego.yaml) | 2/1/128/1/1 | 128/4/1 | 1/1 | — | 512 |
| Kimi K3 | [`kimi_k3`](kimi_k3/recipe/kimi_k3.yaml) | 4/2/64/4/1 | 64/4/1 | 1/1 | — | 1024 |
| Kimi K3 | [`kimi_k3_crop`](kimi_k3/recipe/kimi_k3_crop.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | — | 1 |
| Kimi K3 | [`train_lego`](kimi_k3/recipe/train_lego.yaml) | 1/2/2/1/1 | 8/4/1 | 1/1 | — | 8 |
| Wan2.1 | [`wan2_1_t2v_14b_full`](wan2_1/tools/wan2_1_t2v_14b_full.yaml) | 1/1/1/1/1 | 8/1/1 | 1/1 | 3 | 8 |
