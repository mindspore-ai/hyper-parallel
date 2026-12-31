# 按模块配置低精度

`training.low_precision` 可以直接配置 Linear 投影、路由专家和 CSA2 缓存，无需为这些精度选项另写模块替换。
Trainer 和 `HyperAutoModel` 使用同一个 Family 构造入口：模型显式传入完整 `module_fqn`，
构造入口匹配低精规则并调用 Family 回调，然后直接创建目标成员。模型准备阶段只检查规则覆盖，
不为直接构造的成员执行精度重建；之后再执行分片、FSDP 和参数加载。此入口只配置已有的
`Linear`、`GroupedExperts`、`CompressedSparseAttention2` Family，不负责识别或替换任意 HF 原生模块。

## 配置示例

```yaml
training:
  low_precision:
    enabled: true
    linear:
      - match: "model.layers.*.self_attn.q_a_proj"
        weight_format: mxfp8
        act_format: mxfp8
      - match: "model.layers.*.self_attn.o_a_proj"
        weight_format: mxfp8
        act_format: mxfp8
    grouped_experts:
      match: "model.layers.*.mlp.experts"
      weight_format: mxfp8
      act_format: mxfp8
      block_size: 32
      is_fake_quantize: false
      fused: false
    compressed_sparse_attention2:
      match: "model.layers.*.self_attn"
      indexer_qk:
        act_format: mxfp4
      main_kv:
        act_format: fp4_e2m1
        scale_format: e4m3
      swa_kv:
        act_format: fp8_e4m3
```

这个片段演示字段，并不是完整训练配方。V4.1 主干使用 FP32 SwiGLU，因此示例保留
`fused: false`。低精专家不支持同时启用 GroupedExperts 的 `megakernel`。
分布式支持范围及持久量化权重条件见下文。

## 匹配与冲突

- `grouped_experts` 和 `compressed_sparse_attention2` 各接受一条配置或配置列表。
- 上述两类配置的 `match` 接受字符串或字符串列表，省略时为 `"*"`，匹配该类的全部 Family。
- `linear` 接受规则列表，每项用一个非空 `match` 字符串匹配完整路径。权重和激活均使用
  `mxfp8`（默认）或均使用 `hif8`。可用 `enable_2d_quantization: true` 启用 MXFP8 二维权重量化。
- 匹配复用模块替换的 FQN glob 规则：区分大小写，`*` 可以跨越点，支持 `?`、`[012]` 等模式。
  路径指向专家或注意力模块本身，不带 `.weight`。
- 每个模式必须至少命中一个兼容 Family；没有命中或只命中其他类型会报错。
- 不同规则命中同一个模块时报告冲突，规则顺序不决定优先级。
  共享模块的所有别名仍指向同一个实例；规则应命中构造时显式声明的路径。
  别名对应不同规则时会在模型准备阶段报告冲突。
- 未匹配的模块保留原来的精度。关闭 `enabled` 后不执行匹配和精度配置。
- 一个模块已在原有 Family/替换配置中选择低精时，不能再用这里的规则重复配置它。
  原有通信、路由、激活函数和截断语义继续沿用模型配置。

例如，可以分别配置主干和 DSpark 专家：

```yaml
training:
  low_precision:
    enabled: true
    grouped_experts:
      - match: "model.layers.*.mlp.experts"
        weight_format: mxfp8
        act_format: mxfp8
        fused: false
      - match: "dspark.stages.*.mlp.experts"
        weight_format: mxfp4
        act_format: mxfp8
        is_fake_quantize: true
        fused: false
```

请根据构造后的 `named_modules()` 核对实际 DSpark 路径；可选分支未构造时不要声明它的规则。

## 路由专家

| 权重 | 激活 | `is_fake_quantize` | 计算路径 |
| --- | --- | --- | --- |
| `mxfp8` | `mxfp8` | `false` | MXFP8 两次 GMM |
| `hif8` | `hif8` | `false` | HiF8 两次 GMM |
| `mxfp4` | `mxfp8` | `false` | 原生 W4A8 |
| `mxfp4` | `mxfp8` | `true` | W4A8 QAT |

格式与 `block_size` 沿用[低精策略配置](config.py)，
支持 `enable_2d_quantization` 的条件也保持一致。`fused` 默认为 `false`；只有原生
MXFP8/MXFP8 支持 `true`。融合要求标准或带截断的 SwiGLU、`activation_dtype='input'`
和输出端应用路由权重。V4.1 主干的 FP32 激活及 DSpark 的自定义激活不会被自动改写为融合形式。

## CSA2

缓存 QAT 和投影精度可分别配置，允许只配置其中一类。

| 字段 | 格式和默认值 |
| --- | --- |
| `indexer_qk` | `act_format: mxfp4`，只在实际索引源层绑定 Q/K 策略 |
| `main_kv` | `act_format: fp4_e2m1`，必须选择 `scale_format: e4m3` 或 `e8m7`，group 为 16 |
| `swa_kv` | `act_format: fp8_e4m3`，scale 默认 `e8m0`，也可选 `e8m7`，group 为 32 |
| `linear_format` | `mxfp8` 或 `hif8`，必须同时列出非空 `quantized_linears` |

`quantized_linears` 是注意力模块内的相对路径，例如 `q_a_proj`、`o_b_proj`。
兼容字段 `linear_format` 和 `quantized_linears` 仅用于 CSA2 配置块，不能和 `linear` 重复指定同一投影。
分组投影 `o_a_proj` 通过上例的 `linear` 规则选择低精 GMM。
可选投影只应在实际存在它们的层匹配。缓存策略在匹配模块内独立绑定，不会作为全局格式泄漏到其他层；
源层发布的缓存仍按模型原有跨层共享关系供消费者读取。MXFP4 索引 QAT 不等于原生 MXFP4 QLI/QSLI 选分。

## 训练条件与兼容性

- 新入口保留现有保守并行边界：CSA2 缓存与独立 `linear` 规则允许 TP/CP。含路由专家或 CSA2 兼容字段 `linear_format` 的配方
  仍要求 TP/CP/EP/PP/VP 为 1。组件已有的 EP 低精成员不代表此整网配方已经完成联合验收。
- 低精矩阵计算沿用已有 Ascend 后端检查；MXFP8 要检查实际投影维度的 32 对齐，HiF8 不使用该对齐要求。
- 持久量化权重需要 FSDP 管理、BF16/FP16 模型参数和独立 FP32 主权重。
  Trainer 在优化器初始化阶段准备权重，更新后刷新。仅调用 AutoModel 构造模型不会完成该优化器生命周期。
- 旧的 `dtype_schemes` 与 `plan_overrides` 配置入口保持可用。一次配置不能将新的模块规则与旧的
  `dtype_schemes`/`default_dtype_scheme` 目录混用，以免格式来源不明确；普通通信或分片覆盖仍可保留。

Python 调用者可以构造同样的 `LowPrecisionConfig`，放入 `DistributedSetup.low_precision_config`，
再传给 `HyperAutoModelForCausalLM.from_config` 或 `from_pretrained`。模型构造工厂或适配器必须向上述 Family 同时传入上下文和完整 `module_fqn`。新入口不替代 `ops` 的后端选择配置。

## 扩展 Module Family 的精度配置

Family 在注册时声明 `precision_config` 配置块名称，以及 `configure_precision` 回调。
例如，GroupedExperts 声明 `precision_config="grouped_experts"`，CSA2 声明
`precision_config="compressed_sparse_attention2"`。Family 首次构造入口通过这个声明匹配规则，
无需维护 Family 名称到配置块的映射表。

回调契约为：

```python
def configure_precision(*, request, rule, module_fqn):
    # 返回新的 FamilyRequest 和当前模块使用的 local_policy。
    ...
```

`request` 是原构造请求，`rule` 是已经校验的模块规则，`module_fqn` 用于诊断。
回调由所属 Family 实现，负责保留原算法/通信参数、构造自己的精度 selector 或其他构造参数、
检查专属冲突，以及生成局部策略。它只生成配置，不创建模块或修改输入对象，且必须保留原 Family target。

GroupedExperts 的回调处理 W/A 格式、QAT、融合及 MegaMoE 冲突；CSA2 的回调处理缓存格式和投影清单。
通用 Family 构造入口在 `resolve_family()` 前调用回调并绑定局部策略，直接创建目标成员。
源模块适配也在创建目标成员时匹配规则，并复用源参数；模型准备层只核验覆盖和路径，不再选择精度。
新增其他 Family 时，在配置 schema 中增加规则并通过 `LowPrecisionConfig.module_policies()` 暴露配置块，
然后由新 Family 声明并实现回调；`module_build.py` 不需要新增模块类型分支。

## 在模型中显式传入 FQN

完整路径相对于最终模型根节点，不是类名或当前层内的相对路径。例如：

```python
self.self_attn = CompressedSparseAttention2(
    config=config,
    layer_idx=layer_idx,
    module_fqn=f"model.layers.{layer_idx}.self_attn",
    context=context,
)
```

构造过程为 `match → configure_precision → resolve_family → 创建目标成员`。
V4.1 主干按 `model.layers.<层号>` 传递路径，草稿分支按 `dspark.stages.<阶段号>` 传递路径。
父模块需把自己的路径继续传给嵌套 Family；DSpark 的 `mlp_factory` 因此接收 `module_fqn` 关键字。

配置了某类模块规则时，该类 Family 必须显式提供非空路径，即使该实例最终没有命中规则。
模型准备阶段会检查每个模式是否命中兼容成员、声明路径是否属于实际注册路径，以及共享别名是否冲突。
不能先用默认上下文构造实例，再在准备阶段补加精度配置。未启用模块低精规则的存量调用仍可省略路径。
