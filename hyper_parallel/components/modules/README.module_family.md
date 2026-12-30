# Module Family

Module Family 在构建阶段为同一种模块选择具体实现。用户通过统一的 replacement 入口填写选择参数，框架根据模块族声明的白名单规则选出实现，再复用现有的 Module Replacement 完成模型层匹配和实例安装。

公共 `hyper_parallel.components.modules.GroupedExperts` 使用统一的[路由专家族](moe/grouped_experts/README.md)，
根据作业拓扑与低精配置自动选择 local / EP / MoonEP 及 MXFP8 / W4A8 / HiF8 成员。更多模块可通过注册自己的 Family 接入。

## 使用 MLP Family

公共 `hyper_parallel.components.modules.MLP` 使用一个中性 `mlp` Family，根据模型配置中的
`hidden_act` 选择两个独立的数值实现：`silu/swiglu` 选择 SwiGLU，`situ` 选择 SiTU。
替换时读取源模块的 `config`；也支持已有模型使用的 `hidden_activation` 字段。缺失或不支持的激活声明会报错。

```python
from hyper_parallel.components.modules import MLP

swiglu = MLP(config=swiglu_config)  # hidden_act="silu"
situ = MLP(config=situ_config)  # hidden_act="situ"
```

两者都保留独立的 Gate、Up、Down 参数。SwiGLU 使用 `gate_proj/up_proj/down_proj`；SiTU 默认使用同样的名称，
也支持在配置中声明 `mlp_state_layout="w1_w3_w2"`。替换已有模块时，SiTU 按源模块识别投影名称，
保留注册顺序、参数身份和独立冻结状态，源名称优先于配置中的直接构造偏好。
SwiGLU 的 clamp 和计算精度由配置或源模块 metadata 提供；SiTU 保留自己的 beta、linear_beta 和 FP32 中间计算契约。

共享布局函数按 `projection_names` 解释投影角色，并检查输入别名、参数声明及最终布局。两种激活均支持 TP、SP
和 CP 序列分片：Gate/Up 按输出维切分，Down 按输入维切分，Down bias 在输出归约后添加。中间宽度必须能被 TP
度数整除，启用 SP 时本地序列长度也须能被 TP 度数整除。SiTU 的两套参数名称使用相同的分片规则。

[MLP 分布式测试](../../../tests/torch/distributed/test_mlp_tp.py) 在 Ascend/HCCL 上覆盖 TP2、SP 开关、两套 SiTU 参数名称、
bias 开关、FP32/BF16 和 production/validate 模式，并与未分片模型比较输出、输入梯度及同步后的参数梯度。

调用统一使用 `MLP`，字符串 Family 名称使用 `mlp`：

```python
from hyper_parallel.components.modules.module_family import build_family

situ = build_family("mlp", config=situ_config)
```

Family 通过 `derive_selectors(config=..., module=...)` 在统一解析阶段派生内部选择值，直接构造、替换和模型准备
使用相同规则。公开入口不接受 `activation` 或 `state_layout`；codegen 重建时从配置和源模块重新选择成员。
MLP 工厂、模块和 SiTU 激活接口统一从 `mlp` 包导出，
SiTU 数值实现位于 [mlp/situ_mlp.py](mlp/situ_mlp.py)。

## 使用 GroupedExperts Family

将以下片段加入完整训练配置。`match` 使用模型中实际的模块路径。需要限定源类型时，在 `replace.source_type` 中填写可导入的模块类。

```yaml
accelerator:
  tp_size: 1
  cp_size: 1
  ep_size: 1
  pp_size: 1

plan_overrides:
  - match: "model.layers.*.mlp.experts"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.GroupedExperts
        use_mxfp8: true
        use_fused_mxfp8: true
```

两个开关均为严格的布尔类型，默认值均为 `false`：

| `use_mxfp8` | `fused`（兼容别名 `use_fused_mxfp8`） | 构建结果（随 `ep_size` / `moonep` 自动切换拓扑） |
| --- | --- | --- |
| `false` | `false` | `GroupedExpertsModule` / `EPGroupedExperts` / `MoonEPGroupedExperts` |
| `true` | `false` | 非融合 MXFP8（`QuantizedGroupedExperts` / `EPQuantizedGroupedExperts` / `MoonEPQuantizedGroupedExperts`） |
| `true` | `true` | 双轴融合 MXFP8 SwiGLU（同上对应拓扑的低精成员） |
| `false` | `true` | 配置错误 |

省略两个开关等价于选择默认实现。`true` 与字符串 `"true"`、整数 `1` 是不同类型，后两者不能替代布尔值。除布尔开关外，也可在 `replace.implementation` 中配置 `low_precision_dtype_scheme: <scheme_name>` 从 `training.low_precision.dtype_schemes` 解析 `W8A8`、`W4A8`、`Fake-W4A8`（QAT）或 `HiFloat8` 策略（其中 `W8A8` 亦可搭配 `fused: true`）。

- `match` 确定要替换的实例；可选的 `replace.source_type` 校验源类型，`replace.exact_type: true` 排除子类。
- `replace.implementation._target_` 指定已注册的 baseline；选择参数确定本次使用的具体实现。
- MXFP8 / W4A8 变体要求隐藏维度和专家中间维度为 32 的倍数；`HiFloat8` 无块对齐限制。融合 MXFP8 要求路由权重在第二次 GMM 后应用（`routing_weight_mode='output'`）且 `activation_dtype='input'`。
- 所有低精变体均原生支持 `EP=1`、`EP>1`（含 `overlap_shared_expert` 通信掩盖）与 `MoonEP` 动态副本均衡。
- 运行环境需提供对应量化 GMM 算子；融合 MXFP8 另需 `npu_swiglu_mx_quant_with_dual_axis` 和 `_npu_swiglu_backward_mx_quant_with_dual_axis`。缺少能力时会报错。

默认实现和低精实现共用 [grouped_experts.py](moe/grouped_experts/grouped_experts.py) 的持久权重布局与 checkpoint 转换：Gate/Up 为 `[E,2I,H]`，Down 为 `[E,H,I]`。布局已匹配时复用原 Parameter；meta 参数通过原 checkpoint 或初始化流程填值。应在替换完成后建立优化器。

## 配置如何生效

```mermaid
flowchart TD
    A[解析 replace.implementation] --> B[导入 baseline 并查询 Family]
    B --> C[补齐 selector 默认值并检查类型]
    C --> D{匹配完整参数组合}
    D -->|完整默认组合| E[选择 baseline]
    D -->|唯一合法规则| F[按 variants 路径导入实现]
    D -->|其余组合| X[抛出配置错误]
    E --> G[ReplacementTarget 保存选型]
    F --> G
    G --> H[原 replacement 匹配源模型层]
    H --> I[Target.build 注入源模块和 context]
    I --> J[检查参数与调用契约并安装实例]
    J --> K[forward 调用已选实例的计算方法]
```

选择发生在配置构建阶段。训练 forward 使用已经安装的模块，不再解释规则。没有注册 Family 的普通 replacement 继续使用原 Target 解析和执行流程。

`ReplacementTarget` 同时保留用户请求的 baseline、显式选择参数和最终 callable。重新选择或序列化时保留配置意图；真正构建时，选择参数已从普通构造参数中移除。

```python
from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.trainer.config.replacement import ReplacementTarget

target = ReplacementTarget(
    GroupedExperts,
    target_path="hyper_parallel.components.modules.GroupedExperts",
    use_mxfp8=True,
)
fused = target.replace(use_fused_mxfp8=True)
baseline = fused.replace(use_mxfp8=False, use_fused_mxfp8=False)
serialized = fused.to_dict()
```

`.replace()` 返回新的构建配置，不修改已有模型实例。关闭低精与融合时应同时恢复合法组合。`to_dict()` 保存原 baseline 路径和显式选择参数，省略的 selector 不补写。

## Family 声明与规则

[module_family.py](module_family.py) 提供以下声明：

| 类型／字段 | 含义 |
| --- | --- |
| `SelectorSpec(value_type, default)` | 选择参数的精确类型与 baseline 默认值 |
| `VariantRule(when, variant)` | 完整的具名参数组合与对应变体名 |
| `ModuleFamily.name` | 模块族名称 |
| `ModuleFamily.baseline` | 对外入口 callable，通常是模块类 |
| `ModuleFamily.variants` | 变体名到可导入 callable 路径的映射 |
| `ModuleFamily.selector_specs` | 本模块族接受的选择参数 |
| `ModuleFamily.variant_rules` | 明确允许的非默认参数组合 |

允许集合由完整默认组合和全部显式规则组成。缺省字段先补默认值；非默认组合必须完整匹配一条规则。没有部分匹配、规则优先级或未命中后回退。

注册时检查规则字段完整性、参数类型、变体引用和条件重复。每条规则须包含全部且仅有已声明的 selectors，默认组合无需重复登记。选择参数采用 `bool`、`int`、有限 `float` 或 `str`；矩阵大小、配置对象等普通构造参数由选中的实现处理。

注册表保存声明的只读副本，并按 baseline 对象身份查询。一个子类不会自动取得父类的 Family。`variants` 使用字符串路径延迟导入；导入失败会报错。构造接口中的 `module`、`module_fqn`、`context` 等运行时字段不能声明为 selector。

## 扩展一个 Family

### 1. 实现具有相同契约的替换模块

下面的 CPU Linear 示例展示注册方法，可放入接入方的 `my_project/linear_family.py`。它只匹配原生 `torch.nn.Linear`，两种实现共用源 weight、bias 和训练状态。

```python
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules.module_family import (
    ModuleFamily,
    SelectorSpec,
    VariantRule,
    register_module_family,
)
from hyper_parallel.models.replacement import module_replacement


@module_replacement
class ExampleLinear(nn.Linear):
    """Baseline replacement preserving native Linear parameters."""

    def __init__(
        self,
        *,
        module: nn.Linear,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
    ) -> None:
        # Avoid allocating and initializing a second set of weights.
        nn.Module.__init__(self)
        self.in_features = module.in_features
        self.out_features = module.out_features
        self.register_parameter("weight", module.weight)
        self.register_parameter("bias", module.bias)
        self.train(module.training)


@module_replacement
class MatmulLinear(ExampleLinear):
    """Alternative local computation with the same forward signature."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output = input @ self.weight.t()
        return output if self.bias is None else output + self.bias


register_module_family(ModuleFamily(
    name="example_linear",
    baseline=ExampleLinear,
    variants={"matmul": "my_project.linear_family.MatmulLinear"},
    selector_specs={"implementation": SelectorSpec(str, "reference")},
    variant_rules=(
        VariantRule({"implementation": "matmul"}, "matmul"),
    ),
))
```

继承可以复用参数与外部流程；也可以让 Family 选择满足同一 replacement 契约的工厂函数。`@module_replacement` 声明构造入口，实际替换仍由原执行器完成。

### 2. 配置模块路径与选择参数

确保 `my_project` 在训练进程中可导入。解析以下 target 时会导入上面的文件并执行注册：

```yaml
plan_overrides:
  - match: "model.projection"
    replace:
      kind: module
      implementation:
        _target_: my_project.linear_family.ExampleLinear
        implementation: matmul
```

省略 `implementation` 或填写 `reference` 选择 baseline；填写 `matmul` 选择另一实现；其他值报错。新增这个 Family 无需修改通用 resolver。

如果注册放在独立文件，应用需在解析配置前导入该文件。每个 baseline 只注册一次，不应在 forward 或逐层构造循环中重复注册。

### 3. 验证共享契约

替换实现应保持源模块的 forward 调用协议、训练／冻结状态，以及参数和 buffer 的注册契约。参数名称或布局变化时，通过 `make_transforms()` 提供 checkpoint 转换，并保留已加载源参数的正确数值。保留 hook、别名和参数身份的条件由原 replacement 执行器检查。

新增变体时，应在真实配置解析和 replacement 路径中验证合法／非法组合、选中 callable、初始参数、输出、输入／权重梯度及更新；测试助手不应在替换后额外填权重来弥补构造行为。数值算法有变化时，为该实现单独定义精度和设备验收条件。

给已有 Family 增加 selector 时，更新所有规则，使每条条件仍然完整；默认值应保持旧配置的选择结果。增加变体只能扩展已验证的计算组合，不自动改变并行或底层算子的支持范围。

## 随机初始化与参数沿用

`config=` 通常创建参数，`module=` 按组件约定沿用或转换已有参数。
同一 Family 从本地成员切换到 CP 成员时，保留源成员的初始化声明，包括模型显式接管初始化的情形。
切换本身不重置源权重。若源参数位于 meta 设备，沿用的只有参数结构，分配存储后仍要加载权重或初始化。

对于新分配且需要随机初始化的存储，构建器按以下顺序处理。

1. 在当前分片布局上调用已声明的组件 `reset_parameters()`。子模块先于父模块，同一模块只调度一次，跳过转发调用的激活包装器。
2. 调用模型的 `initialize_weights()` 或 `init_weights()`。模型决定其写入参数的最终值，其余参数保留组件默认值。

模型没有上述入口时，构建器按子模块在前的顺序执行所有可用的 reset。
组件的完整 reset 仍可自行初始化子投影，因此一次初始化可能多次写入同一个参数。
完整 checkpoint 加载、已有真实权重的转换和恢复流程均不触发上述随机初始化。

如果模型完整负责某个成员的初始化，可在构建成员后调用
`hyper_parallel.components.modules.module_family.use_model_initialization(module)`，
让构建器跳过该成员的延迟 reset。声明应在首次物化前完成，并随同族成员切换保留。
在模型初始化回调中才改变声明，会使首次和再次物化消耗不同数量的随机数。
模型只负责普通投影时，仍需保留组件对裸参数的默认初始化。

自定义组件声明 `reset_parameters()` 时仍需提供 `make_transforms()`，无需转换时返回空列表。
模型若依赖源类型判断，替换组件后须检查特殊参数的初始化。
例如 OffsetRMSNorm 保存偏移量，实际缩放为 `1 + weight`，初始值通常为零。直接保存缩放值的 RMSNorm 通常初始化为一。
原生模型可在 `_init_weights` 中识别实际组件类型。HF 适配器可通过 `ModelAdapterSpec.initialization_context`
仅在模型随机初始化期间适配源类型，使用当前参数并在退出时恢复原方法。
不要缓存分片或 `to_empty()` 前的参数对象。

## 代码与测试入口

| 位置 | 职责 |
| --- | --- |
| [module_family.py](module_family.py) | 注册、白名单匹配与构造参数检查 |
| [grouped_experts_family.py](moe/grouped_experts/grouped_experts_family.py) | 路由与低精专家 Family 登记、切分与校验 |
| [quantized_grouped_experts.py](moe/grouped_experts/quantized_grouped_experts.py) | 低精专家本地计算与策略绑定（复用 local/EP/MoonEP） |
| [trainer/config/replacement.py](../../trainer/config/replacement.py) | 选型配置、复制与序列化 |
| [trainer/config/resolver.py](../../trainer/config/resolver.py) | replacement 专用解析入口 |
| [trainer/config/parallelism.py](../../trainer/config/parallelism.py) | 配置到替换规格的接线 |
| [models/replacement.py](../../models/replacement.py) | 原模块匹配、构造检查与实例安装 |
| [Family 单元测试](../../../tests/ut/components/modules/test_module_family_selectors.py) | 规则与注册契约 |
| [配置集成测试](../../../tests/ut/trainer/test_module_family_replacement.py) | 实际 replacement、参数和配置往返 |
| [MXFP8 单设备测试](../../../tests/torch/expert_parallel/test_family_mxfp8_local.py) | 非融合与融合的设备计算验证 |

通用高性能模块的安装与替换说明见 [modules README](README.md)。

### Layout validation without coupling standalone math to distributed resources

A family may supply `parallel_spec(module=..., member=...)` when its local math class does not define
`parallel_module_spec()`. This optional callback returns a `ParallelModuleSpec` for final layout validation.
Class declarations take precedence for CP/EP members. Existing families without the callback are unchanged.

MLA and GQA use this callback to validate their final parameter and token layouts. The existing
planner/apply boundary performs TP input/output redistribution around the member's local computation;
CP classes retain their own internal communication. The resource binder only supplies CP/EP contexts.
There is no additional TP input hook, output-projection replacement, or YAML selector. See the
[module usage guide](README.md) for supported layouts and configuration examples.
