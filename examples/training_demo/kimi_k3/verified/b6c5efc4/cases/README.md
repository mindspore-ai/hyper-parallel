# Kimi K3 并行组合

[复现命令和输入准备](../../../README.md) · [基础配置](../README.md) · [训练指标](../measurements.csv) · [词表形状与通信开销](parallel.csv) · [断点状态](../checkpoints.csv)

本目录收录 184 组通过验证的续训配置和 10 组预热、基线。每个输入列都有 YAML 和逐步 CSV。选择卡数和输入后，先运行对应预热，再生成该列的连续基线，最后启动选定的候选。所有相对路径均从导出的 `b6c5efc4` 目录解析。

- **普通 LLM 或 VLM**。使用 TP2 或 TP4 时，可以打开 `loss_parallel`。词表由 163840 列分别分为每卡 81920 或 40960 列。普通 VLM 的视觉塔仍参与训练。
- **视觉编码器并行**。设置 `encoder_parallel.enabled: true` 时，关闭 LP 和视觉通信重叠，使用 `projector_mode: leader`。Encoder CP2 可叠加 Packed Attention。四卡混合组解码器使用 CP4，视觉侧为 DP2 × CP2。
- **并行度**。表中 TP 与 CP 同时开启时使用纯 Ulysses。非纯 Ulysses 的 MLA 组合要求 TP1。EP、SP 和 LP 复用当前进程，进程数为 DP × TP × CP × PP。
- **范围**。仅覆盖下表列出的组合。虚拟流水线、MPipe、视觉通信重叠、视觉投影 `sharded_dispatch` 以及视觉并行叠加 LP 均被拒绝。`vp_size: 2` 未生成独立 VP 参数分片。CPU 参数卸载在当前主机遇到 Muon BF16 矩阵乘法回退，四组均超时。以上配置不列作可复现的通过示例。

## 选择断点

四种输入均使用四层、隐藏宽度 2048、MBS 1、逐头 Muon 和 AdamW。每个模态的 4K 和 8K 使用同一份 4K 预热权重，连续基线按模态、序列长度、GBS 和 MTP 分开。纯文本冻结视觉塔和投影层。GBS 4 图文需按[运行说明](../../../README.md)准备 `longdata/`。每组从自己的第 26 步完整断点恢复。

| 训练设置 | 文本预热 | 图文预热 | LLM 4K 基线 | LLM 8K 基线 | VLM 4K 基线 | VLM 8K 基线 |
| --- | --- | --- | --- | --- | --- | --- |
| 普通 GBS 2 | [YAML](../four-layer/llm-4k/warmup/config.yaml) · [CSV](../four-layer/llm-4k/warmup/steps.csv) | [YAML](../four-layer/vlm-4k/warmup/config.yaml) · [CSV](../four-layer/vlm-4k/warmup/steps.csv) | [YAML](../four-layer/llm-4k/baseline/config.yaml) · [CSV](../four-layer/llm-4k/baseline/steps.csv) | [YAML](../four-layer/llm-8k/baseline/config.yaml) · [CSV](../four-layer/llm-8k/baseline/steps.csv) | [YAML](../four-layer/vlm-4k/baseline/config.yaml) · [CSV](../four-layer/vlm-4k/baseline/steps.csv) | [YAML](../four-layer/vlm-8k/baseline/config.yaml) · [CSV](../four-layer/vlm-8k/baseline/steps.csv) |
| 普通 GBS 4 | [YAML](../four-layer/llm-4k/warmup/config.yaml) · [CSV](../four-layer/llm-4k/warmup/steps.csv) | [YAML](../four-layer/vlm-4k/warmup/config.yaml) · [CSV](../four-layer/vlm-4k/warmup/steps.csv) | [YAML](llm-4k/gbs4-base/config.yaml) · [CSV](llm-4k/gbs4-base/steps.csv) | [YAML](llm-8k/gbs4-base/config.yaml) · [CSV](llm-8k/gbs4-base/steps.csv) | [YAML](vlm-4k/gbs4-base/config.yaml) · [CSV](vlm-4k/gbs4-base/steps.csv) | [YAML](vlm-8k/gbs4-base/config.yaml) · [CSV](vlm-8k/gbs4-base/steps.csv) |
| MTP GBS 2 | [YAML](llm-4k/mtp-warm/config.yaml) · [CSV](llm-4k/mtp-warm/steps.csv) | [YAML](vlm-4k/mtp-warm/config.yaml) · [CSV](vlm-4k/mtp-warm/steps.csv) | [YAML](llm-4k/mtp-base/config.yaml) · [CSV](llm-4k/mtp-base/steps.csv) | [YAML](llm-8k/mtp-base/config.yaml) · [CSV](llm-8k/mtp-base/steps.csv) | [YAML](vlm-4k/mtp-base/config.yaml) · [CSV](vlm-4k/mtp-base/steps.csv) | [YAML](vlm-8k/mtp-base/config.yaml) · [CSV](vlm-8k/mtp-base/steps.csv) |

文本预热读取第 150 步，图文读取第 210 步。普通基线第 26 步 Loss 在 6–8 内。MTP 的预测层数为 1，辅助损失权重为 0.3，四个基线的总 Loss 在 8.76–9.53 之间。MTP 只和启用同一预测层的基线对比。

## 选择组合

每个候选均比较第 27–51 步的输入摘要、学习率、Loss 和裁剪前 Grad Norm。每一步 Loss 绝对差小于 0.01，Grad Norm 相对差不超过 5%。184 组共 4600 步，最大差分别为 0.0019982 和 1.554%。下表每行的两项最大值分别跨适用输入和步数统计。

### 张量与损失

| 特性 | 卡数 | GBS | LLM 4K | LLM 8K | VLM 4K | VLM 8K | 最大 ΔLoss | 最大 ΔNorm % |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| TP2，关闭 SP 与 LP | 2 | 2 | [YAML](llm-4k/tp2/config.yaml) · [CSV](llm-4k/tp2/steps.csv) | [YAML](llm-8k/tp2/config.yaml) · [CSV](llm-8k/tp2/steps.csv) | [YAML](vlm-4k/tp2/config.yaml) · [CSV](vlm-4k/tp2/steps.csv) | [YAML](vlm-8k/tp2/config.yaml) · [CSV](vlm-8k/tp2/steps.csv) | 0.0014235 | 0.966 |
| TP2 + SP | 2 | 2 | [YAML](llm-4k/tp2-sp/config.yaml) · [CSV](llm-4k/tp2-sp/steps.csv) | [YAML](llm-8k/tp2-sp/config.yaml) · [CSV](llm-8k/tp2-sp/steps.csv) | [YAML](vlm-4k/tp2-sp/config.yaml) · [CSV](vlm-4k/tp2-sp/steps.csv) | [YAML](vlm-8k/tp2-sp/config.yaml) · [CSV](vlm-8k/tp2-sp/steps.csv) | 0.0012410 | 0.892 |
| TP2 + LP | 2 | 2 | [YAML](llm-4k/tp2-lp/config.yaml) · [CSV](llm-4k/tp2-lp/steps.csv) | [YAML](llm-8k/tp2-lp/config.yaml) · [CSV](llm-8k/tp2-lp/steps.csv) | [YAML](vlm-4k/tp2-lp/config.yaml) · [CSV](vlm-4k/tp2-lp/steps.csv) | [YAML](vlm-8k/tp2-lp/config.yaml) · [CSV](vlm-8k/tp2-lp/steps.csv) | 0.0013244 | 0.720 |
| TP2 + SP + LP | 2 | 2 | [YAML](llm-4k/tp2-sp-lp/config.yaml) · [CSV](llm-4k/tp2-sp-lp/steps.csv) | [YAML](llm-8k/tp2-sp-lp/config.yaml) · [CSV](llm-8k/tp2-sp-lp/steps.csv) | [YAML](vlm-4k/tp2-sp-lp/config.yaml) · [CSV](vlm-4k/tp2-sp-lp/steps.csv) | [YAML](vlm-8k/tp2-sp-lp/config.yaml) · [CSV](vlm-8k/tp2-sp-lp/steps.csv) | 0.0012749 | 1.271 |
| TP4 + SP | 4 | 2 | [YAML](llm-4k/tp4-sp/config.yaml) · [CSV](llm-4k/tp4-sp/steps.csv) | [YAML](llm-8k/tp4-sp/config.yaml) · [CSV](llm-8k/tp4-sp/steps.csv) | [YAML](vlm-4k/tp4-sp/config.yaml) · [CSV](vlm-4k/tp4-sp/steps.csv) | [YAML](vlm-8k/tp4-sp/config.yaml) · [CSV](vlm-8k/tp4-sp/steps.csv) | 0.0012035 | 0.987 |
| TP4 + SP + LP | 4 | 2 | [YAML](llm-4k/tp4-sp-lp/config.yaml) · [CSV](llm-4k/tp4-sp-lp/steps.csv) | [YAML](llm-8k/tp4-sp-lp/config.yaml) · [CSV](llm-8k/tp4-sp-lp/steps.csv) | [YAML](vlm-4k/tp4-sp-lp/config.yaml) · [CSV](vlm-4k/tp4-sp-lp/steps.csv) | [YAML](vlm-8k/tp4-sp-lp/config.yaml) · [CSV](vlm-8k/tp4-sp-lp/steps.csv) | 0.0014501 | 1.554 |

### 混合并行

| 特性 | 卡数 | GBS | LLM 4K | LLM 8K | VLM 4K | VLM 8K | 最大 ΔLoss | 最大 ΔNorm % |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| TP2 + SP + LP + EP2 | 2 | 2 | [YAML](llm-4k/tp2-sp-lp-ep2/config.yaml) · [CSV](llm-4k/tp2-sp-lp-ep2/steps.csv) | [YAML](llm-8k/tp2-sp-lp-ep2/config.yaml) · [CSV](llm-8k/tp2-sp-lp-ep2/steps.csv) | [YAML](vlm-4k/tp2-sp-lp-ep2/config.yaml) · [CSV](vlm-4k/tp2-sp-lp-ep2/steps.csv) | [YAML](vlm-8k/tp2-sp-lp-ep2/config.yaml) · [CSV](vlm-8k/tp2-sp-lp-ep2/steps.csv) | 0.0013449 | 0.810 |
| TP2 + SP + LP + CP2 | 4 | 2 | [YAML](llm-4k/tp2-sp-lp-cp2/config.yaml) · [CSV](llm-4k/tp2-sp-lp-cp2/steps.csv) | [YAML](llm-8k/tp2-sp-lp-cp2/config.yaml) · [CSV](llm-8k/tp2-sp-lp-cp2/steps.csv) | [YAML](vlm-4k/tp2-sp-lp-cp2/config.yaml) · [CSV](vlm-4k/tp2-sp-lp-cp2/steps.csv) | [YAML](vlm-8k/tp2-sp-lp-cp2/config.yaml) · [CSV](vlm-8k/tp2-sp-lp-cp2/steps.csv) | 0.0017812 | 0.772 |
| TP2 + SP + LP + PP2 | 4 | 2 | [YAML](llm-4k/tp2-sp-lp-pp2/config.yaml) · [CSV](llm-4k/tp2-sp-lp-pp2/steps.csv) | [YAML](llm-8k/tp2-sp-lp-pp2/config.yaml) · [CSV](llm-8k/tp2-sp-lp-pp2/steps.csv) | [YAML](vlm-4k/tp2-sp-lp-pp2/config.yaml) · [CSV](vlm-4k/tp2-sp-lp-pp2/steps.csv) | [YAML](vlm-8k/tp2-sp-lp-pp2/config.yaml) · [CSV](vlm-8k/tp2-sp-lp-pp2/steps.csv) | 0.0019453 | 0.821 |
| TP2 + SP + LP + DP2 | 4 | 2 | [YAML](llm-4k/tp2-sp-lp-dp2/config.yaml) · [CSV](llm-4k/tp2-sp-lp-dp2/steps.csv) | [YAML](llm-8k/tp2-sp-lp-dp2/config.yaml) · [CSV](llm-8k/tp2-sp-lp-dp2/steps.csv) | [YAML](vlm-4k/tp2-sp-lp-dp2/config.yaml) · [CSV](vlm-4k/tp2-sp-lp-dp2/steps.csv) | [YAML](vlm-8k/tp2-sp-lp-dp2/config.yaml) · [CSV](vlm-8k/tp2-sp-lp-dp2/steps.csv) | 0.0014522 | 1.271 |
| TP2 + SP + LP + CP2 + EP2 | 4 | 2 | [YAML](llm-4k/joint4/config.yaml) · [CSV](llm-4k/joint4/steps.csv) | [YAML](llm-8k/joint4/config.yaml) · [CSV](llm-8k/joint4/steps.csv) | [YAML](vlm-4k/joint4/config.yaml) · [CSV](vlm-4k/joint4/steps.csv) | [YAML](vlm-8k/joint4/config.yaml) · [CSV](vlm-8k/joint4/steps.csv) | 0.0009844 | 0.844 |
| DP2 + TP2 + SP + LP + CP2 + EP4 | 8 | 2 | [YAML](llm-4k/joint8/config.yaml) · [CSV](llm-4k/joint8/steps.csv) | [YAML](llm-8k/joint8/config.yaml) · [CSV](llm-8k/joint8/steps.csv) | [YAML](vlm-4k/joint8/config.yaml) · [CSV](vlm-4k/joint8/steps.csv) | [YAML](vlm-8k/joint8/config.yaml) · [CSV](vlm-8k/joint8/steps.csv) | 0.0019982 | 0.783 |
| DP2 + TP2 + SP + LP + CP2 | 8 | 2 | [YAML](llm-4k/tp2-sp-lp-cp2-dp2/config.yaml) · [CSV](llm-4k/tp2-sp-lp-cp2-dp2/steps.csv) | [YAML](llm-8k/tp2-sp-lp-cp2-dp2/config.yaml) · [CSV](llm-8k/tp2-sp-lp-cp2-dp2/steps.csv) | [YAML](vlm-4k/tp2-sp-lp-cp2-dp2/config.yaml) · [CSV](vlm-4k/tp2-sp-lp-cp2-dp2/steps.csv) | [YAML](vlm-8k/tp2-sp-lp-cp2-dp2/config.yaml) · [CSV](vlm-8k/tp2-sp-lp-cp2-dp2/steps.csv) | 0.0012267 | 1.135 |
| DP2 + TP2 + SP + LP + CP2，稠密 HSDP 2×2 | 8 | 2 | [YAML](llm-4k/tp2-sp-lp-hsdp/config.yaml) · [CSV](llm-4k/tp2-sp-lp-hsdp/steps.csv) | [YAML](llm-8k/tp2-sp-lp-hsdp/config.yaml) · [CSV](llm-8k/tp2-sp-lp-hsdp/steps.csv) | [YAML](vlm-4k/tp2-sp-lp-hsdp/config.yaml) · [CSV](vlm-4k/tp2-sp-lp-hsdp/steps.csv) | [YAML](vlm-8k/tp2-sp-lp-hsdp/config.yaml) · [CSV](vlm-8k/tp2-sp-lp-hsdp/steps.csv) | 0.0017810 | 0.772 |

### 视觉并行

| 特性 | 卡数 | GBS | LLM 4K | LLM 8K | VLM 4K | VLM 8K | 最大 ΔLoss | 最大 ΔNorm % |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| Encoder DP2 | 2 | 2 | — | — | [YAML](vlm-4k/encoder-dp2/config.yaml) · [CSV](vlm-4k/encoder-dp2/steps.csv) | [YAML](vlm-8k/encoder-dp2/config.yaml) · [CSV](vlm-8k/encoder-dp2/steps.csv) | 0.0009078 | 0.599 |
| Encoder CP2 | 2 | 2 | — | — | [YAML](vlm-4k/encoder-cp2/config.yaml) · [CSV](vlm-4k/encoder-cp2/steps.csv) | [YAML](vlm-8k/encoder-cp2/config.yaml) · [CSV](vlm-8k/encoder-cp2/steps.csv) | 0.0011391 | 0.610 |
| Encoder CP2 + Packed Attention | 2 | 2 | — | — | [YAML](vlm-4k/encoder-packed/config.yaml) · [CSV](vlm-4k/encoder-packed/steps.csv) | [YAML](vlm-8k/encoder-packed/config.yaml) · [CSV](vlm-8k/encoder-packed/steps.csv) | 0.0011391 | 0.696 |
| Encoder DP2 × CP2 | 4 | 2 | — | — | [YAML](vlm-4k/encoder-dp2-cp2/config.yaml) · [CSV](vlm-4k/encoder-dp2-cp2/steps.csv) | [YAML](vlm-8k/encoder-dp2-cp2/config.yaml) · [CSV](vlm-8k/encoder-dp2-cp2/steps.csv) | 0.0008244 | 0.593 |

### 多 Token 预测

| 特性 | 卡数 | GBS | LLM 4K | LLM 8K | VLM 4K | VLM 8K | 最大 ΔLoss | 最大 ΔNorm % |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| MTP 单卡恢复 | 1 | 2 | [YAML](llm-4k/mtp-resume/config.yaml) · [CSV](llm-4k/mtp-resume/steps.csv) | [YAML](llm-8k/mtp-resume/config.yaml) · [CSV](llm-8k/mtp-resume/steps.csv) | [YAML](vlm-4k/mtp-resume/config.yaml) · [CSV](vlm-4k/mtp-resume/steps.csv) | [YAML](vlm-8k/mtp-resume/config.yaml) · [CSV](vlm-8k/mtp-resume/steps.csv) | 0.0000000 | 0.000 |
| MTP + TP2 + SP | 2 | 2 | [YAML](llm-4k/mtp-sp/config.yaml) · [CSV](llm-4k/mtp-sp/steps.csv) | [YAML](llm-8k/mtp-sp/config.yaml) · [CSV](llm-8k/mtp-sp/steps.csv) | [YAML](vlm-4k/mtp-sp/config.yaml) · [CSV](vlm-4k/mtp-sp/steps.csv) | [YAML](vlm-8k/mtp-sp/config.yaml) · [CSV](vlm-8k/mtp-sp/steps.csv) | 0.0012183 | 0.618 |
| MTP + TP2 + SP + LP | 2 | 2 | [YAML](llm-4k/mtp-sp-lp/config.yaml) · [CSV](llm-4k/mtp-sp-lp/steps.csv) | [YAML](llm-8k/mtp-sp-lp/config.yaml) · [CSV](llm-8k/mtp-sp-lp/steps.csv) | [YAML](vlm-4k/mtp-sp-lp/config.yaml) · [CSV](vlm-4k/mtp-sp-lp/steps.csv) | [YAML](vlm-8k/mtp-sp-lp/config.yaml) · [CSV](vlm-8k/mtp-sp-lp/steps.csv) | 0.0014105 | 0.630 |

### 专家并行

| 特性 | 卡数 | GBS | LLM 4K | LLM 8K | VLM 4K | VLM 8K | 最大 ΔLoss | 最大 ΔNorm % |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| MoonEP2 | 2 | 2 | [YAML](llm-4k/moonep2/config.yaml) · [CSV](llm-4k/moonep2/steps.csv) | [YAML](llm-8k/moonep2/config.yaml) · [CSV](llm-8k/moonep2/steps.csv) | [YAML](vlm-4k/moonep2/config.yaml) · [CSV](vlm-4k/moonep2/steps.csv) | [YAML](vlm-8k/moonep2/config.yaml) · [CSV](vlm-8k/moonep2/steps.csv) | 0.0016003 | 1.029 |
| MoonEP4 + CP2 | 4 | 2 | [YAML](llm-4k/moonep4/config.yaml) · [CSV](llm-4k/moonep4/steps.csv) | [YAML](llm-8k/moonep4/config.yaml) · [CSV](llm-8k/moonep4/steps.csv) | [YAML](vlm-4k/moonep4/config.yaml) · [CSV](vlm-4k/moonep4/steps.csv) | [YAML](vlm-8k/moonep4/config.yaml) · [CSV](vlm-8k/moonep4/steps.csv) | 0.0013654 | 1.305 |
| EP8 + CP2 | 8 | 4 | [YAML](llm-4k/ep8/config.yaml) · [CSV](llm-4k/ep8/steps.csv) | [YAML](llm-8k/ep8/config.yaml) · [CSV](llm-8k/ep8/steps.csv) | [YAML](vlm-4k/ep8/config.yaml) · [CSV](vlm-4k/ep8/steps.csv) | [YAML](vlm-8k/ep8/config.yaml) · [CSV](vlm-8k/ep8/steps.csv) | 0.0011050 | 1.324 |

### 流水线

| 特性 | 卡数 | GBS | LLM 4K | LLM 8K | VLM 4K | VLM 8K | 最大 ΔLoss | 最大 ΔNorm % |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| PP4 · 1F1B | 4 | 4 | [YAML](llm-4k/pp4/config.yaml) · [CSV](llm-4k/pp4/steps.csv) | [YAML](llm-8k/pp4/config.yaml) · [CSV](llm-8k/pp4/steps.csv) | [YAML](vlm-4k/pp4/config.yaml) · [CSV](vlm-4k/pp4/steps.csv) | [YAML](vlm-8k/pp4/config.yaml) · [CSV](vlm-8k/pp4/steps.csv) | 0.0014745 | 0.948 |
| PP2 · GPipe | 2 | 2 | [YAML](llm-4k/gpipe/config.yaml) · [CSV](llm-4k/gpipe/steps.csv) | [YAML](llm-8k/gpipe/config.yaml) · [CSV](llm-8k/gpipe/steps.csv) | [YAML](vlm-4k/gpipe/config.yaml) · [CSV](vlm-4k/gpipe/steps.csv) | [YAML](vlm-8k/gpipe/config.yaml) · [CSV](vlm-8k/gpipe/steps.csv) | 0.0012152 | 0.837 |
| PP2 · 1F1B，按 1 + 3 切层 | 2 | 2 | [YAML](llm-4k/split1-3/config.yaml) · [CSV](llm-4k/split1-3/steps.csv) | [YAML](llm-8k/split1-3/config.yaml) · [CSV](llm-8k/split1-3/steps.csv) | [YAML](vlm-4k/split1-3/config.yaml) · [CSV](vlm-4k/split1-3/steps.csv) | [YAML](vlm-8k/split1-3/config.yaml) · [CSV](vlm-8k/split1-3/steps.csv) | 0.0009280 | 0.853 |
| DP2 + PP2 · GPipe | 4 | 4 | [YAML](llm-4k/dp2-gpipe/config.yaml) · [CSV](llm-4k/dp2-gpipe/steps.csv) | [YAML](llm-8k/dp2-gpipe/config.yaml) · [CSV](llm-8k/dp2-gpipe/steps.csv) | [YAML](vlm-4k/dp2-gpipe/config.yaml) · [CSV](vlm-4k/dp2-gpipe/steps.csv) | [YAML](vlm-8k/dp2-gpipe/config.yaml) · [CSV](vlm-8k/dp2-gpipe/steps.csv) | 0.0010146 | 1.223 |

### 激活管理

| 特性 | 卡数 | GBS | LLM 4K | LLM 8K | VLM 4K | VLM 8K | 最大 ΔLoss | 最大 ΔNorm % |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| TP2 + SP + LP + 全重算 | 2 | 2 | [YAML](llm-4k/lp-full/config.yaml) · [CSV](llm-4k/lp-full/steps.csv) | [YAML](llm-8k/lp-full/config.yaml) · [CSV](llm-8k/lp-full/steps.csv) | [YAML](vlm-4k/lp-full/config.yaml) · [CSV](vlm-4k/lp-full/steps.csv) | [YAML](vlm-8k/lp-full/config.yaml) · [CSV](vlm-8k/lp-full/steps.csv) | 0.0012749 | 1.271 |
| TP2 + SP + LP + 注意力重算 | 2 | 2 | [YAML](llm-4k/lp-selective/config.yaml) · [CSV](llm-4k/lp-selective/steps.csv) | [YAML](llm-8k/lp-selective/config.yaml) · [CSV](llm-8k/lp-selective/steps.csv) | [YAML](vlm-4k/lp-selective/config.yaml) · [CSV](vlm-4k/lp-selective/steps.csv) | [YAML](vlm-8k/lp-selective/config.yaml) · [CSV](vlm-8k/lp-selective/steps.csv) | 0.0012749 | 1.271 |
| TP2 + SP + LP + MoE Swap | 2 | 2 | [YAML](llm-4k/lp-swap/config.yaml) · [CSV](llm-4k/lp-swap/steps.csv) | [YAML](llm-8k/lp-swap/config.yaml) · [CSV](llm-8k/lp-swap/steps.csv) | [YAML](vlm-4k/lp-swap/config.yaml) · [CSV](vlm-4k/lp-swap/steps.csv) | [YAML](vlm-8k/lp-swap/config.yaml) · [CSV](vlm-8k/lp-swap/steps.csv) | 0.0012749 | 1.271 |
| TP2 + SP + LP + 注意力重算 + MoE Swap | 2 | 2 | [YAML](llm-4k/lp-selective-swap/config.yaml) · [CSV](llm-4k/lp-selective-swap/steps.csv) | [YAML](llm-8k/lp-selective-swap/config.yaml) · [CSV](llm-8k/lp-selective-swap/steps.csv) | [YAML](vlm-4k/lp-selective-swap/config.yaml) · [CSV](vlm-4k/lp-selective-swap/steps.csv) | [YAML](vlm-8k/lp-selective-swap/config.yaml) · [CSV](vlm-8k/lp-selective-swap/steps.csv) | 0.0012749 | 1.271 |

### 参数分片

| 特性 | 卡数 | GBS | LLM 4K | LLM 8K | VLM 4K | VLM 8K | 最大 ΔLoss | 最大 ΔNorm % |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| GBS4 单卡恢复 | 1 | 4 | [YAML](llm-4k/gbs4-resume/config.yaml) · [CSV](llm-4k/gbs4-resume/steps.csv) | [YAML](llm-8k/gbs4-resume/config.yaml) · [CSV](llm-8k/gbs4-resume/steps.csv) | [YAML](vlm-4k/gbs4-resume/config.yaml) · [CSV](vlm-4k/gbs4-resume/steps.csv) | [YAML](vlm-8k/gbs4-resume/config.yaml) · [CSV](vlm-8k/gbs4-resume/steps.csv) | 0.0000000 | 0.000 |
| FSDP4 | 4 | 4 | [YAML](llm-4k/fsdp4/config.yaml) · [CSV](llm-4k/fsdp4/steps.csv) | [YAML](llm-8k/fsdp4/config.yaml) · [CSV](llm-8k/fsdp4/steps.csv) | [YAML](vlm-4k/fsdp4/config.yaml) · [CSV](vlm-4k/fsdp4/steps.csv) | [YAML](vlm-8k/fsdp4/config.yaml) · [CSV](vlm-8k/fsdp4/steps.csv) | 0.0008460 | 0.806 |
| HSDP 2×2 | 4 | 4 | [YAML](llm-4k/hsdp2x2/config.yaml) · [CSV](llm-4k/hsdp2x2/steps.csv) | [YAML](llm-8k/hsdp2x2/config.yaml) · [CSV](llm-8k/hsdp2x2/steps.csv) | [YAML](vlm-4k/hsdp2x2/config.yaml) · [CSV](vlm-4k/hsdp2x2/steps.csv) | [YAML](vlm-8k/hsdp2x2/config.yaml) · [CSV](vlm-8k/hsdp2x2/steps.csv) | 0.0012220 | 0.989 |
| FSDP8 + CP2 + EP2，专家全分片 4 | 8 | 4 | [YAML](llm-4k/ep2-edp4/config.yaml) · [CSV](llm-4k/ep2-edp4/steps.csv) | [YAML](llm-8k/ep2-edp4/config.yaml) · [CSV](llm-8k/ep2-edp4/steps.csv) | [YAML](vlm-4k/ep2-edp4/config.yaml) · [CSV](vlm-4k/ep2-edp4/steps.csv) | [YAML](vlm-8k/ep2-edp4/config.yaml) · [CSV](vlm-8k/ep2-edp4/steps.csv) | 0.0006989 | 1.352 |
| FSDP8 + CP2 + EP2，专家 HSDP 2×2 | 8 | 4 | [YAML](llm-4k/edp2x2/config.yaml) · [CSV](llm-4k/edp2x2/steps.csv) | [YAML](llm-8k/edp2x2/config.yaml) · [CSV](llm-8k/edp2x2/steps.csv) | [YAML](vlm-4k/edp2x2/config.yaml) · [CSV](vlm-4k/edp2x2/steps.csv) | [YAML](vlm-8k/edp2x2/config.yaml) · [CSV](vlm-8k/edp2x2/steps.csv) | 0.0007497 | 1.352 |
| FSDP8 + CP2 | 8 | 4 | [YAML](llm-4k/fsdp8-cp2/config.yaml) · [CSV](llm-4k/fsdp8-cp2/steps.csv) | [YAML](llm-8k/fsdp8-cp2/config.yaml) · [CSV](llm-8k/fsdp8-cp2/steps.csv) | [YAML](vlm-4k/fsdp8-cp2/config.yaml) · [CSV](vlm-4k/fsdp8-cp2/steps.csv) | [YAML](vlm-8k/fsdp8-cp2/config.yaml) · [CSV](vlm-8k/fsdp8-cp2/steps.csv) | 0.0007101 | 0.717 |
| HSDP 2×4 + CP2 | 8 | 4 | [YAML](llm-4k/hsdp2x4/config.yaml) · [CSV](llm-4k/hsdp2x4/steps.csv) | [YAML](llm-8k/hsdp2x4/config.yaml) · [CSV](llm-8k/hsdp2x4/steps.csv) | [YAML](vlm-4k/hsdp2x4/config.yaml) · [CSV](vlm-4k/hsdp2x4/steps.csv) | [YAML](vlm-8k/hsdp2x4/config.yaml) · [CSV](vlm-8k/hsdp2x4/steps.csv) | 0.0007547 | 1.372 |

### FSDP 选项

| 特性 | 卡数 | GBS | LLM 4K | LLM 8K | VLM 4K | VLM 8K | 最大 ΔLoss | 最大 ΔNorm % |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| FSDP4，前向后保留完整参数 | 4 | 4 | [YAML](llm-4k/no-reshard/config.yaml) · [CSV](llm-4k/no-reshard/steps.csv) | [YAML](llm-8k/no-reshard/config.yaml) · [CSV](llm-8k/no-reshard/steps.csv) | [YAML](vlm-4k/no-reshard/config.yaml) · [CSV](vlm-4k/no-reshard/steps.csv) | [YAML](vlm-8k/no-reshard/config.yaml) · [CSV](vlm-8k/no-reshard/steps.csv) | 0.0008460 | 0.806 |
| FSDP4，前向预取深度 2 | 4 | 4 | [YAML](llm-4k/forward2/config.yaml) · [CSV](llm-4k/forward2/steps.csv) | [YAML](llm-8k/forward2/config.yaml) · [CSV](llm-8k/forward2/steps.csv) | [YAML](vlm-4k/forward2/config.yaml) · [CSV](vlm-4k/forward2/steps.csv) | [YAML](vlm-8k/forward2/config.yaml) · [CSV](vlm-8k/forward2/steps.csv) | 0.0008460 | 0.806 |
| FSDP4，反向预取深度 2 | 4 | 4 | [YAML](llm-4k/backward2/config.yaml) · [CSV](llm-4k/backward2/steps.csv) | [YAML](llm-8k/backward2/config.yaml) · [CSV](llm-8k/backward2/steps.csv) | [YAML](vlm-4k/backward2/config.yaml) · [CSV](vlm-4k/backward2/steps.csv) | [YAML](vlm-8k/backward2/config.yaml) · [CSV](vlm-8k/backward2/steps.csv) | 0.0008460 | 0.806 |
| FSDP4，全局通信融合，显式关闭零拷贝 | 4 | 4 | [YAML](llm-4k/comm-fusion/config.yaml) · [CSV](llm-4k/comm-fusion/steps.csv) | [YAML](llm-8k/comm-fusion/config.yaml) · [CSV](llm-8k/comm-fusion/steps.csv) | [YAML](vlm-4k/comm-fusion/config.yaml) · [CSV](vlm-4k/comm-fusion/steps.csv) | [YAML](vlm-8k/comm-fusion/config.yaml) · [CSV](vlm-8k/comm-fusion/steps.csv) | 0.0008460 | 0.806 |
| FSDP4，全局通信融合 + 零拷贝 | 4 | 4 | [YAML](llm-4k/zero-copy/config.yaml) · [CSV](llm-4k/zero-copy/steps.csv) | [YAML](llm-8k/zero-copy/config.yaml) · [CSV](llm-8k/zero-copy/steps.csv) | [YAML](vlm-4k/zero-copy/config.yaml) · [CSV](vlm-4k/zero-copy/steps.csv) | [YAML](vlm-8k/zero-copy/config.yaml) · [CSV](vlm-8k/zero-copy/steps.csv) | 0.0008460 | 0.806 |
| FSDP4，梯度通信间隔 2 | 4 | 4 | [YAML](llm-4k/reduce-interval/config.yaml) · [CSV](llm-4k/reduce-interval/steps.csv) | [YAML](llm-8k/reduce-interval/config.yaml) · [CSV](llm-8k/reduce-interval/steps.csv) | [YAML](vlm-4k/reduce-interval/config.yaml) · [CSV](vlm-4k/reduce-interval/steps.csv) | [YAML](vlm-8k/reduce-interval/config.yaml) · [CSV](vlm-8k/reduce-interval/steps.csv) | 0.0008460 | 0.806 |
| FSDP8 + CP2，双向预取深度 2 | 8 | 4 | [YAML](llm-4k/fsdp8-prefetch/config.yaml) · [CSV](llm-4k/fsdp8-prefetch/steps.csv) | [YAML](llm-8k/fsdp8-prefetch/config.yaml) · [CSV](llm-8k/fsdp8-prefetch/steps.csv) | [YAML](vlm-4k/fsdp8-prefetch/config.yaml) · [CSV](vlm-4k/fsdp8-prefetch/steps.csv) | [YAML](vlm-8k/fsdp8-prefetch/config.yaml) · [CSV](vlm-8k/fsdp8-prefetch/steps.csv) | 0.0007101 | 0.717 |
| FSDP8 + CP2，通信融合 | 8 | 4 | [YAML](llm-4k/fsdp8-fusion/config.yaml) · [CSV](llm-4k/fsdp8-fusion/steps.csv) | [YAML](llm-8k/fsdp8-fusion/config.yaml) · [CSV](llm-8k/fsdp8-fusion/steps.csv) | [YAML](vlm-4k/fsdp8-fusion/config.yaml) · [CSV](vlm-4k/fsdp8-fusion/steps.csv) | [YAML](vlm-8k/fsdp8-fusion/config.yaml) · [CSV](vlm-8k/fsdp8-fusion/steps.csv) | 0.0007101 | 0.717 |
| FSDP8 + CP2，通信融合 + 零拷贝 | 8 | 4 | [YAML](llm-4k/fsdp8-zero-copy/config.yaml) · [CSV](llm-4k/fsdp8-zero-copy/steps.csv) | [YAML](llm-8k/fsdp8-zero-copy/config.yaml) · [CSV](llm-8k/fsdp8-zero-copy/steps.csv) | [YAML](vlm-4k/fsdp8-zero-copy/config.yaml) · [CSV](vlm-4k/fsdp8-zero-copy/steps.csv) | [YAML](vlm-8k/fsdp8-zero-copy/config.yaml) · [CSV](vlm-8k/fsdp8-zero-copy/steps.csv) | 0.0007101 | 0.717 |

## 如何读性能数据

[parallel.csv](parallel.csv) 的 `reference` 给出单卡精度基线，`perf_ref` 给出同一模态、长度、卡数和批量的性能对照。性能对照留空表示只记录绝对值。`logits` 是进入损失计算的本地形状，PP 只统计末段的 `loss_ranks`。`shard` 和 `edp_shard` 分别为稠密和专家参数的分片度。

- 第 32–49 步按每步最慢 rank 的耗时计算整机监督 Token/s，显存取全组最大分配峰值。`measurements.csv` 中，本目录的 `d2h_MiB` 和 `replays_per_step` 是每卡每步均值。
- 第 50 步核对通信调用，第 51 步采集 rank 0 的设备时间线。`comm_ms`、`exposed_ms`、`overlap_ms` 分别为通信、未重叠通信、重叠通信时间。PP 只采到首段。单步采样存在波动和截断风险，不能代表各 rank 的平均通信开销。
- `delta_*_pct` 为相对性能对照的变化百分比。固定 SP 后开启 LP，TP2 的峰值显存下降 13.67%–17.27%，TP4 下降 43.28%–50.44%。8K 图文 TP4 的峰值从 18.74 GiB 降至 9.38 GiB。以上数字限于本次缩比模型及共享单机环境。
