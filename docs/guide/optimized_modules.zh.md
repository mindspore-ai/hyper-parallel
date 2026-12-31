# 高性能模块 YAML 配置

[English](optimized_modules.md) | **简体中文**

`optimized_modules` 保存在 Transformers 模型 config 上。每个参数写在对应的模块分组下。[参数定义](../../hyper_parallel/components/modules/config.py)

## 1. YAML 配置位置

以下片段展示同一组参数在两种模型构建入口中的位置。

### 通用模型入口

使用 `HyperAutoModelForCausalLM.from_pretrained` 时，将 `optimized_modules` 写在 `model.config_overrides` 下。

```yaml
model:
  config_overrides:
    optimized_modules:
      shared_expert:
        activation_dtype: float32
      grouped_experts:
        activation_dtype: float32
```

### 模型构建器入口

模型构建器直接接收 `optimized_modules` 时，将它写在 `model` 下。

```yaml
model:
  optimized_modules:
    shared_expert:
      activation_dtype: float32
    grouped_experts:
      activation_dtype: float32
```

## 2. 参数说明

每个参数优先使用模型根 config 中的值，包括 `false` 和 `0`。根 config 省略该参数或设为 `null` 时，从当前层开始逐级向上查找，取第一个非 `null` 的值。各层都未设置时，使用 `OptimizedModulesConfig` 的默认值。

### SharedExpert

- `preserve_source_layout` 控制是否保留独立的 `gate_proj`、`up_proj` 和 `down_proj`。`true` 使用独立投影，`false` 使用 packed 投影。默认 `null`，沿用 SharedExpert 的构建规则。
- `swiglu_limit` 设置激活前的裁剪阈值。正数限制 gate 的上界，并把 up 裁剪到正负阈值之间。有限的非正数关闭裁剪。默认 `null`，沿用原层或模型 config 中的值。
- `activation_dtype` 设置 SharedExpert 的 SwiGLU 计算精度。`input` 沿用输入 dtype，`float32` 用 FP32 计算。默认 `null`，沿用 SharedExpert 的精度规则。激活结果在进入下投影前转回输入 dtype。

### GroupedExperts

- `activation_dtype` 设置普通 GroupedExperts 接管 packed 专家时的 SwiGLU 计算精度，可选 `input` 或 `float32`。默认 `null`，沿用接管路径的默认值 `input`。启用裁剪时用 FP32。直接创建时由 `GroupedExpertsConfig.activation_dtype` 提供精度设置。

### Gate

- `implementation` 选择路由实现。默认 `local`，使用 `GateModule`。设为 `mega` 时选用融合实现 `MegaGateModule`。

### ScoreCorrectedTopKRouter

- `source_contract` 指定调用方所需的返回值。`ids_weights` 返回 `(indices, weights)`，是默认值。`logits_weights_ids` 返回 `(logits, weights, indices)`。这个参数的取值需要与上层代码解包返回值的方式一致。

### PipelinedMhc

- `shifted` 决定是否启用 shifted 接口。默认 `false`，使用普通 `PipelinedMhcModule`。开启后，在同一边界完成前一子层的残差更新，并计算下一子层需要的系数和归一化输入。
- `megakernel` 控制是否选择 NPU 融合的 shifted 实现。默认 `false`。设为 `true` 时要求同时启用 `shifted`，此时选用 `MegaShiftedPipelinedMhcModule`。
- `token_tile` 设置 NPU 融合内核每个 tile 处理的 token 行数。取正整数，默认 `32`。

### MegaMhc

- `backend` 选择 MegaMhc 的运行后端。默认 `torch`，使用 `MegaMhcModule`。设为 `fused` 时使用 `FusedMegaMhcModule`，调用 HyperMulticore 的融合内核。
