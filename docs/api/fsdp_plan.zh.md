# 模型 FSDP 包装与预取映射

[English](fsdp_plan.md) | **简体中文**

在模型的 `ModelAdapterSpec` 中注册 `fsdp_plan`。函数接收最终模型，按第一次前向调用的顺序返回一组 `FSDPUnitSpec`。每个单元对应一个实际调用的模块。Builder 先包最深的子模块，再包 root，最后按计划设置预取。列表顺序不会改变模型的 forward。

## 读图方法

箭头左侧模块触发右侧模块的参数 AllGather。前向从左向右，反向从右向左。图描述预取请求，实际能掩盖多少通信需要用 profiler 确认。

```text
前向  ───────────────────────────────────────────────────────────►
       Layer 0                Layer 1                Layer 2
       Attention       ─────► Attention       ─────► Attention
       Router          ─────► Router          ─────► Router
       SharedExperts   ─────► SharedExperts   ─────► SharedExperts
       Experts         ─────► Experts         ─────► Experts
反向  ◄───────────────────────────────────────────────────────────
```

每个层栈使用一条按调用顺序排列的队列，前向往后数，反向往前数。每次跨过固定数量的 wrapper，不按角色搜索。Builder 在安装钩子前计算好目标。独立的视觉、音频和草稿分支通过 `scope` 隔离，避免在纯文本请求中预取不会运行的分支。

| 基础层结构 | 深度为 1 时的固定偏移 |
| --- | ---: |
| Attention、Dense MLP | 2 |
| Attention、Router、Experts | 3 |
| Attention、Router、Experts、SharedExperts | 4 |
| Wan 自注意力、交叉注意力、FFN | 3 |
| 独立包装的视觉或音频 Block | 1 |

取当前层栈中最宽的常规层作为基准。混合模型中的 Dense 前缀沿用 MoE 的偏移。Engram、PLE、Embedding、末端 mixer 和 Head 占据实际执行位置，但不增加基础层宽度。没有独立 Embedding 或 Head 时，从对应方向的第一个单元开始按固定偏移预取，较早的单元按需聚合。

### 非连续 Engram 和 Dense/MoE 交界

```text
偏移 3    [Embedding, G0 W0 A0 R0 E0, A1 R1 E1, G2 W2 A2 R2 E2, Head]

启动       Embedding → G0 W0 A0
层内       G0 → R0        W0 → E0
正常跨层   A0 → A1        R0 → R1        E0 → E1
进入 Engram A1 → G2       R1 → W2        E1 → A2
层内       G2 → R2        W2 → E2        A2 → Head
反向启动   Head → E2 R2 A2
反向示例   E2 → W2        R2 → G2        A2 → E1

偏移 4    [Embedding, A0 D0, A1 R1 E1 S1, A2 R2 E2 S2, Head]

启动       Embedding → A0 D0 A1 R1
跨界       A0 → E1        D0 → S1
规则层     A1 → A2        R1 → R2        E1 → E2        S1 → S2
反向跨界   S1 → D0        E1 → A0        R1 → Embedding
```

G 和 W 分别表示设备端 Engram 嵌入和 wkv。Engram 的计算可掩盖本层 Router 和 Experts 的聚合。混合模型可能跨过一个较短的 Dense 层。通信请求是否被充分掩盖还取决于通信量、计算时长和带宽竞争。

### Qwen3-MoE 的首尾处理

```text
前向   Embedding ──┬──► A0 ──► A1 ──► … ──► A47 ──► Head
                   ├──► R0 ──► R1 ──► … ──► R47
                   └──► E0 ──► E1 ──► … ──► E47

反向   Head ───────┬──► E47 ──► … ──► E1 ──► E0 ──► Embedding
                   ├──► R47 ──► … ──► R1 ──► R0
                   └──► A47 ──► … ──► A1 ──► A0
```

48 层、未绑定权重且独立调用输出头时，共 146 个子单元，另加 root。Embedding 预取首层全部单元，末层 Attention 预取 Head。Head 反向按逆序预取末层，首层最后执行的单元反向预取 Embedding。其他结构的首尾按固定偏移取队列中的前后若干项。绑定的 Embedding 和 Head、直接读取权重的分块损失输出头，以及未单独包装的层外 Norm 留给 root。子模块内部的 Norm 跟随其最内层包装单元。

### 分块损失与输出头

Trainer 先构建和包装模型，再绑定损失。使用 `ChunkedCausalLMLoss` 或继承它的 Kimi 损失时，DistributedSetup 在建模前读取损失类的 `reads_lm_head_weight` 标记。TP 为 1 时，Qwen3-MoE、Qwen3.5 系列文本及视觉适配器和 Kimi K2.6 会直接将 `model.lm_head.weight` 传给 `chunked_cross_entropy`。直接传权重会绕过输出头前向钩子，因此计划将该权重交给 root。开启词表并行后，这些适配器会携带标签调用输出头模块，权重仍由原计划管理。FSDP 还原本卡的词表分片后再计算损失。GLM5 Next 开启 MTP 时也保留输出头在 root。

## 各模型的包装策略

表中从左到右表示层内调用顺序。A 表示 Attention，R 表示 Router，S 表示 SharedExperts，E 表示路由 Experts，D 表示 Dense MLP。相邻层结构相同时，同一字母自然对齐。共享专家实际在路由之前或之后调用，取决于模型实现。

| 注册模型及复用配方 | 层内调用顺序 | 特殊单元及映射 |
| --- | --- | --- |
| DeepSeek V2、V3、V3.2 | A D 或 A R E S | 稠密与稀疏层交界保持固定偏移 |
| DeepSeek V4.1 | 可选 Engram，随后 A R E S | 设备端 embed 和 wkv 按实际位置入队，HostEngramTable 不包装。视觉先于文本，DSpark stages 单独分组 |
| GLM5 Next | A D 或 A R E S | 视觉 Block 单独分组，追加的 MTP 层按实际子模块参与 |
| Kimi K2.6 | A D 或 A R E S | 文本嵌入、视觉 patch、视觉 Block、mm_projector、语言层 |
| Kimi K3 | A 和实际 FFN，稀疏层 R E S | 识别 block_sparse_moe 和潜空间专家 |
| Qwen2-MoE | A D 或 A S R E | 共享专家先于 Router，小型 shared_expert_gate 留在 root |
| Qwen3 | A D | A 与 D 各自跨层 |
| Qwen3-MoE | A R E 或 A D | 48 层示例见上图 |
| Qwen3.5、Qwen3.5 Text、Qwen3.8 配方 | A D | linear_attn 与 self_attn 均按 A 处理 |
| Qwen3.5-MoE、Text、Qwen3.6-MoE 配方 | A S R E 或 A D | 文本 Embedding 在视觉分支之前，视觉 Block 独立预取，视觉 `patch_embed` 和 `merger` 留在 root |
| Qwen3.8 Flash Next（qwen4_exp_text） | 可选 PLE，随后 A S R E | PLE 按实际位置入队，末端 hyper_connection_mixer 整体包装 |
| Qwen3-Omni | A R E，有共享专家时按 A S R E | 视觉、音频、各语言栈分组，patch_embed 与 merger 单独包装 |
| Qwen3-VL-MoE | A R E | 视觉 Block 与文本 Attention 分组 |
| Qwen4-MoE、Qwen4-MoE Text | 可选 PLE，随后 A S R E | PLE 不增加偏移 |
| Wan 2.1 | 自注意力、交叉注意力、FFN | attn1 → attn1，attn2 → attn2，ffn → ffn |

模型未实例化的模块不会生成单元。视觉和音频编码器按 Block 包装。无法识别子模块的层保留整层包装。若专家仍是直接索引的 ModuleList，使用可调用的 MoE 父模块作为边界，避免挂上不会触发的钩子。EP 元数据要求单独包装的专家若遗漏，Builder 会在安装钩子前报错。

### Dense、视觉和扩散模型

```text
Dense       Attention 0  → Attention 1  → Attention 2
            Dense MLP 0  → Dense MLP 1  → Dense MLP 2

混合注意力   LinearAttn 0 → SelfAttn 1   → LinearAttn 2

多模态       视觉 Block 0 → 视觉 Block 1 → 视觉 Block 2
            音频 Block 0 → 音频 Block 1 → 音频 Block 2
            文本层按上面的 Dense 或 MoE 关系预取

Wan         attn1 0     → attn1 1      → attn1 2
            attn2 0     → attn2 1      → attn2 2
            FFN 0       → FFN 1        → FFN 2
```

以上为前向示例，反向沿每一行反向预取。视觉投影与对应的视觉 Block 同队，终端 mixer 按位置加入语言队列。

### 视觉 Transformer 的通信融合

在 eager 训练中，内置多模态计划为视觉 Transformer（ViT）内每个独立包装的单元设置 `FSDPUnitSpec.comm_fusion=True`。这包括视觉 Block，以及单独包装的 Patch Embedding、Merger 和视觉 Norm。Qwen3.5 和 Qwen3.5-MoE 的 Patch Embedding、Merger 由 root 持有，跟随 root 的融合策略。

即使配置 `comm_fusion: false`，ViT 单元仍开启融合。文本、音频、视觉塔外的投影层和 root 沿用配方配置。可用 `comm_fusion_modules` 追加其他单元，或用 `comm_fusion: true` 开启全局融合。显式设置 `wrapper_class` 会覆盖模型计划及其中的 ViT 融合选择。

## 配方及扩展

```yaml
fsdp_config:
  forward_prefetch_depth: 1
  backward_prefetch_depth: 1
  reduce_comm_interval: 3
  comm_fusion: false
```

每个方向的实际偏移为基础层宽度乘以对应的预取深度。深度 1 表示一个基础层宽度。队首的 Embedding 和反向队首的 Head 一次预取偏移范围内的所有目标，其余单元最多预取一个目标。深度 0 关闭该方向，包括首尾显式目标。RS 仍按整体执行顺序计数，等待深度 3 与预取独立。通信融合由已有的全局开关或选择器控制。显式设置 `wrapper_class` 会覆盖模型计划并使用顺序预取。无计划的模型仍走自动发现。

新模型可直接复用 [transformer_fsdp_plan](../../hyper_parallel/models/fsdp_plan.py)，或在模型自己的 spec 中返回完整列表。例如，仅包含两个注意力模块的模型可以这样配置：

```python
from hyper_parallel.distributed.fsdp_plan import FSDPUnitSpec


def get_fsdp_plan(model):
    return [
        FSDPUnitSpec("layers.0.attn", "attention", scope="layers"),
        FSDPUnitSpec("layers.1.attn", "attention", scope="layers"),
    ]
```

将 `fsdp_plan=get_fsdp_plan` 传给 `ModelAdapterSpec`。单元的 `forward_prefetch` 和 `backward_prefetch` 默认按固定偏移推导。元组可指定一个或多个目标路径，空元组关闭该单元在对应方向的预取。自定义计划需使用最终模块树中的真实路径，确保每个目标已声明、模块只包装一次，且所有被包装模块实际通过模块调用进入前向。
