# OpSelect 单算子、functional 与 module 接入规范

本文规定单算子、无状态函数（functional）和有状态模块（module）接入 OpSelect 的流程、分层职责与验收要求。完整流程为：

**定义契约 → 建立 native 基线 → 接入后端 → 适配 functional/module → 迁移网络调用并删除旧接口 → 精度验收 → 集成与性能验收。**

已有契约下新增后端时，复用公共接口和参考实现；仅补测试时，围绕现有实现扩展用例。验收范围由本次改动及声明的支持能力决定。

用户配置、支持矩阵和注册 API 见[算子后端选型与接入](../guide/op_select.zh.md)。本文规定开发交付物及其验证方式。Agent 执行入口为仓库 skill [op-select-dev](../../.agent/skills/op-select-dev/SKILL.md)。

## 1. 开发前明确支持范围

先列出本次涉及的 `(op, variant, backend, device, dtype)`，补充实际模块使用的代表性形状、布局、可选参数及依赖版本。设备名称使用 PyTorch 的 `cpu`、`cuda`、`npu`。

区分三类工作：

| 工作 | 必须维护的内容 |
| --- | --- |
| 新增算子族或 variant | 契约、native、公共入口、注册、自动选择策略、精度用例及文档 |
| 为已有 variant 新增后端 | 等价适配、能力限制、注册、共享硬件用例；需要时调整自动选择顺序 |
| 接入 functional 或 module | 公共调用点、网络调用迁移、旧接口清理及集成用例；保留既定数学契约，并验证变更前后精度 |

仅补测试时扩展对应层的共享用例，按声明支持的能力验收。

OpSelect 管理本地算子调用。DTensor 分布式规则开发遵循 [dist-op-dev](../../.agent/skills/dist-op-dev/SKILL.md)。模块涉及 TP、CP、EP 等真实通信时，再按[测试规则](../../.agent/rules/testing.md)和[分布式规则](../../.agent/rules/distributed.md)验证相关路径。

## 2. 从 native 确定契约

### 2.1 定义可观察行为

在 `components/ops/impl/` 的算子族模块中用 `Protocol` 描述接口，用 `OpSpec` 定义算子族和 variant。独立族使用 `<配置键>.py`；共享布局和实现逻辑的关联族可归入领域子包，例如 `dsa/indexer.py`、`dsa/indexer_kl.py` 和 `dsa/sparse_attention.py`。配置键由 `OpSpec` 定义，不随内部路径调整而改变。公共布局类型在领域包的 `layout.py` 中维护，并由 ops 包入口显式导出；`_utils.py` 等内部辅助模块不供 functional/module 直接导入。

契约应明确：

- 数学计算、输入输出结构、shape、dtype、布局及广播规则。
- 可选参数及默认值、裁剪和掩码语义、packed 文档边界和前缀偏移。
- 哪些输入和参数参与求导，哪些返回值必须 detach，以及未使用参数返回 `None` 还是零梯度。
- 空输入、空专家、无有效候选、分块尾部和非法输入的行为。
- 是否允许修改输入，以及随机算子的 dropout 等行为。

公共入参按 native 计算所需的能力确定。影响通用语义的参数应在契约中体现；内核专有的编码和控制参数由适配实现固定或转换，以实现同一契约。例如，当前 Grouped Matmul 是无 bias 的分组乘法，NPU 的 `group_type=0`、`group_list_type=0` 留在后端适配中。若要增加通用 bias 能力，应同步扩展 native、Protocol、实现及测试。

输入协议、输出语义、精度行为或梯度语义存在实质差异时，定义不同 variant 和公共函数。仅更换内核实现时复用原 variant。不同 variant 可以使用不同 Protocol；YAML 仍按算子族选择后端，公共函数确定实际 variant。

### 2.2 先验证参考实现

native 使用基础 PyTorch 运算表达契约，并通过独立公式或独立算法验证。独立参考不能直接调用待验证的 native，也不能与其共用关键计算函数。

对真正支持 FP64 的参考路径补充 `gradcheck`。内部固定 FP32 或经过显式低精度舍入的路径，使用独立解析梯度、递推算法等方法验证，不把转成 FP64 当作已经提高了内部计算精度。

边界输入也应检查梯度连接。例如，空专家的权重梯度按契约应为零时，需要保留计算图；teacher 输入按契约不参与求导时，应保持梯度隔离。

## 3. 适配后端并维护选型

算子族文件同时维护声明、native 和后端适配。实现登记与设备优先级分别维护：

| 位置 | 职责 |
| --- | --- |
| [impl/](../../hyper_parallel/components/ops/impl/) | Protocol、OpSpec、显式公共函数、参数适配、实现及注册函数 |
| [registry.py](../../hyper_parallel/components/ops/registry.py) | 共享注册表实例、`register_family`、`register_impl` 和解析接口 |
| [factory.py](../../hyper_parallel/components/ops/factory.py) | 进程级配置、统一实现选择、缓存及实际后端记录 |
| [catalog.py](../../hyper_parallel/components/ops/catalog.py) | 组装并封存内置算子目录 |
| [auto_policy.py](../../hyper_parallel/components/ops/auto_policy.py) | 每个 variant、设备的 `auto` 候选顺序 |
| [包入口](../../hyper_parallel/components/ops/__init__.py) | 显式导入公共函数并维护静态 `__all__`；调用级约束归属族文件 |

共享注册表位于 registry，依赖方向为 `catalog → impl → factory → registry`；factory 不导入 catalog，避免族文件调用选择器时形成循环。Protocol 约束后端类型，公共函数维护调用者签名，两者分别保留；当前没有强制静态类型检查门禁，运行时 callable 检查不能代替签名、shape 和数值验收。

`register_impl` 的 `load` 是无参加载器，可返回函数、可调用对象或 `nn.Module`，实现内部可以使用 `torch.autograd.Function` 定义自定义反向。构造参数由加载器绑定；训练参数由模型模块持有，并在调用时传入，避免隐藏在全局缓存的实现对象中。

选型与输入验证遵循以下分工：

1. 公共函数显式传入执行设备：`_select_for_call(spec, device=x.device)`；不按第一个参数推断。
2. 缓存 key 只有 `(family, variant, selection, device)`，不使用 dtype、shape 或输入约束排除候选。
3. 公共入口检查通用契约，所选实现逐次检查后端限制；缓存命中不绕过输入验证。
4. `auto` 按设备注册顺序加载候选，依赖缺失可以继续。输入不支持和内核运行错误直接报出，不自动改用 native。
5. 注册表不接受 `check_compatibility`；选择器不接受 `native_only` 或 `blocked_backends`。

注册片段见[注册新算子族或后端](../guide/op_select.zh.md#注册新算子族或后端)。调整 `auto` 优先级时，同时记录所依据的正确性、能力范围和性能证据。

公共接口在 `components/ops/impl/` 对应的算子族模块中显式定义，由 `components/ops/__init__.py` 显式导入并列入 `__all__`。Protocol 保留为后端契约，公共函数维护完整的签名、算法说明及 Google 风格参数文档，并调用统一选择器完成适配和后端调用。

新增或删除公共接口时，同步维护族文件、包导入和 `__all__`，运行 `tests/ut/components/ops/test_factory.py` 的静态导出检查及相关算子测试。源码直接提供 IDE 补全、跳转和文档；构建继续打包 `py.typed`，无需生成声明文件或安装提交钩子。详见[注册与公共 API](../guide/op_select.zh.md#注册新算子族或后端)。

## 4. 接入 functional 与 module

### 4.1 分层职责

调用关系为 `module → functional → ops`；只需原子算子的 module 也可以直接调用 ops。

| 层次 | 职责 |
| --- | --- |
| ops | 定义单算子契约，管理执行设备、后端选型、可选扩展加载、内核适配和能力限制 |
| functional | 组合无状态计算，复用布局适配、数学流程和精度策略，通过 ops 公共接口调用算子 |
| module | 持有训练参数与状态，管理初始化、checkpoint 和模块流程，调用 functional 或 ops |

functional 不导入 module，ops 不反向依赖 functional 的组合逻辑。functional/module 不得导入 `ops.impl`、直连厂商内核，或根据设备类型、后端名称和 fused 开关选择已接入算子的实现。跟随输入设备分配张量，以及按 shape、dtype、mask 处理数学语义，仍由相应层负责。

### 4.2 functional 接入流程

1. 明确函数的数学语义、输入输出、布局、dtype、梯度及历史兼容行为，选择匹配的 ops 公共入口和 variant。
2. 检查依赖方向。后端若仍依赖旧 functional 的内核桥接，先将桥接归入后端实现，再让现行 functional 调用 ops，避免递归和循环导入。
3. 将无状态组合和布局适配保留在 functional，将内核专有参数与硬件限制放在 ops 实现中。多处调用共用同一组合逻辑时，复用 functional。
4. 保留中间舍入位置、mask、索引 dtype、返回值结构及梯度语义。将旧参数和旧名称迁移到当前接口，硬件开关不再作为执行选型来源；按下述调用方迁移流程删除被替代的接口。
5. 对照独立参考和变更前行为验证函数组合，并验证显式后端与省略配置时的行为；覆盖相关边界、网络调用和非法输入。

### 4.3 module 接入流程

1. 梳理 `forward` 的普通调用、兼容入口及适用的并行分支，确定复用 functional 还是直接调用 ops。
2. 在原路径可运行的设备上固定输入、初始权重和上游梯度，建立迁移对照。
3. 保留权重所有权、参数命名、初始化、checkpoint 表示和计算顺序；涉及并行时保留通信调度与本地张量边界。
4. 验证输出、输入与参数梯度、一步参数更新和 checkpoint 兼容性；按改动覆盖重计算、编译和真实通信。
5. 确认实际执行覆盖目标分支，并通过 `ops.used_backends()` 检查命中的 `(op, variant, backend)`。

functional/module 替换的交付还须完成下述网络调用迁移；模块自身通过测试不代表接口替换已经完成。

直接调用原子算子的 module 从 `components.ops` 导入公共函数。以标准 SwiGLU 为例：

```python
import torch

from hyper_parallel.components.ops import swiglu


class Activation(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return swiglu(x)
```

### 4.4 配置与后端切换

functional/module 的公共接口不接收后端选择参数，也不在初始化时绑定后端函数。后端通过已有 YAML 配置或 `ops.set_backends` 在每个 worker 中设置，调用点使用公共接口。

`ops.set_backends` 完整替换当前进程配置，并清理解析缓存和使用统计。测试必须保存并恢复原配置；一次前向和反向应在同一配置下完成，结束后再切换到另一组对照实现。

### 4.5 网络调用迁移与旧接口删除

在同一变更中检索并迁移被替换接口的所有网络、adapter、并行 wrapper、配方、工具和测试调用，同步配置 schema、导出及当前用法文档。旧的后端参数改为 `ops` 配置，不在网络内部重设进程配置以维持旧选型。

在实际网络调用边界补充 CPU 单元用例，固定同一组已量化输入、初始权重和上游梯度，对照变更前行为检查输出、所有输入/参数梯度及适用的一步更新、checkpoint 状态；覆盖相关网络分支和显式/auto 选型。目标硬件上的真实后端精度另行验证，mock 调用次数或接口签名检查不能代替精度回归。

完成调用方迁移后删除旧函数/类、旧签名、兼容别名或转发包装、重复实现和导出，不在运行时同时保留新旧接口。变更前行为保留为测试中的独立公式、固定期望或只读基准版本；具有现行数学组合职责的 functional 层仍可保留。再次检索旧接口，确认调用方已清理，并运行调用方和公共导出回归。完整流程见 [OpSelect skill](../../.agent/skills/op-select-dev/SKILL.md#迁移现有-functional-和-module)。

## 5. 精度测试采用两层基线

### 5.1 native 对齐独立参考

CPU UT 不初始化分布式环境，覆盖契约实际支持的 dtype、常规形状和相关边界。使用固定局部随机生成器，输入和上游梯度可复现，不依赖全局随机状态或用例执行顺序。

每次验证检查全部输出及所有可导输入、参数和系数的梯度。比较前先检查元数据和梯度连接，再计算浮点误差，避免统一转成 FP32 后掩盖 dtype 或结构错误。

### 5.2 融合后端对齐同设备 native

验收单位是 `(op, variant, backend, device, dtype)`，在声明支持的目标设备上运行真实内核。

对照过程使用相同的已量化输入、初始参数和随机上游梯度，两侧各自创建独立叶子张量。先完成 native 的前向和反向，再显式切换目标后端，最后断言实际选型命中了目标。不能用 `auto` 的成功结果推断目标内核已经执行。

严格精度比较设置 `dropout=0`；非零 dropout 的随机性和行为另行验证。TopK 等返回顺序只有在契约允许无序时才能规范化，关联权重必须同步重排；稳定重排等有序契约仍需严格检查。

### 5.3 复用共享用例

| 文件 | 维护内容 |
| --- | --- |
| [op_precision.py](../../tests/common/op_precision.py) | `PrecisionCase`、独立叶子和上游梯度、选型断言、元数据及精度判定 |
| [op_precision_cases.py](../../tests/common/op_precision_cases.py) | 点算子、专家算子、注意力和线性注意力的输入及独立公式 |
| [op_precision_dsa.py](../../tests/common/op_precision_dsa.py) | DSA 的独立选择、稀疏注意力及 KL 参考 |
| [op_precision_suite.py](../../tests/common/op_precision_suite.py) | `FAMILY_BUILDERS`、共享用例入口和注册项清单 |
| [CPU UT](../../tests/ut/components/ops/) | 各族的 native 精度、边界、选型及覆盖审计 |
| [单卡 worker](../../tests/torch/ops/_test_backend_precision.py) | 注册后端的真实硬件对齐、依赖预检和测试 dtype 范围 |
| [单卡启动器](../../tests/torch/ops/test_backend_precision.py) | 平台标记和单进程启动，不导入 Torch 或 HyperParallel |

新增族时扩展合适的共享 builder，并登记 `FAMILY_BUILDERS`；新增 variant 时扩展该族的 case。用 `hardware=True` 提供符合融合内核能力的样例，同时保留 CPU 边界用例。

下面的 CPU 示例展示如何用独立表达式构造一个 `PrecisionCase`：

```python
import torch

from hyper_parallel.components.ops import swiglu
from tests.common.op_precision import PrecisionCase, check_case


def reference(x: torch.Tensor) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    return gate * gate.sigmoid() * up


generator = torch.Generator().manual_seed(17)
x = torch.randn(2, 5, 128, generator=generator, requires_grad=True)
case = PrecisionCase(
    family="swiglu",
    variant="standard",
    name="regular_fp32",
    operation=swiglu,
    reference=reference,
    args=(x,),
    precision_dtype=torch.float32,
)
check_case(case)
```

已有 case 的硬件验证使用 `check_case(case, backend="torch_npu", device="npu:0")` 等显式调用，由 worker 负责硬件和依赖检查。低精度 case 的独立公式还需保留契约要求的中间舍入行为，避免参考计算图引入额外低精度梯度累加。

`expert_parameters` 指定按专家维度额外检查梯度的参数位置，例如 Grouped SwiGLU 的 `(1, 2, 3)`。packed 场景应覆盖独立文档参考、文档边界和 reset 行为；需要逐文档误差门槛时，在用例中补充分段断言。

注册覆盖审计检查 native 及融合 variant 是否有共享样例。worker 枚举注册项，但测试 dtype 和依赖预检需要显式维护；审计通过并不证明所有 dtype、形状和布局已经实测。

## 6. 数值与行为验收标准

### 6.1 数值门槛

每个输出和梯度分别满足逐元素误差与 relative L2：

```text
abs(actual - reference) <= atol + rtol * abs(reference)
relative_l2 = norm(actual - reference, 2) / norm(reference, 2)
```

当前公共门槛与 [op_precision.py 的 _LIMITS](../../tests/common/op_precision.py) 保持一致：

| 精度档位 | 前向 atol / rtol | 前向 relative L2 | 反向 atol / rtol | 反向 relative L2 |
| --- | --- | --- | --- | --- |
| FP64 | `1e-10 / 1e-8` | ≤ `1e-9` | `1e-9 / 1e-7` | ≤ `1e-8` |
| FP32 | `1e-5 / 1e-4` | ≤ `1e-5` | `1e-4 / 1e-3` | ≤ `1e-4` |
| FP16 | `1e-3 / 1e-3` | ≤ `1e-3` | `3e-3 / 3e-3` | ≤ `3e-3` |
| BF16 | `2e-3 / 1e-2` | ≤ `5e-3` | `8e-3 / 2e-2` | ≤ `1e-2` |

AscendC 的专项容差仅适用于以下情况，其余检查沿用默认门槛。

- [SiTU](../../tests/common/op_precision.py) 的 FP32 `small` 用例仅调整前向输出和 up 梯度的容差。拼接布局按整个输入梯度检查。
- [GDN 和 KDA](../../tests/common/op_module_precision.py) 的 BF16 `zero_state` 模块在短卷积为 `native` 或 `ascendc` 时，对部分输出和梯度使用专项容差。KDA 与短卷积均使用 AscendC 时，另覆盖 Q、V 投影和 V 卷积的权重梯度。

`gdn.zero_state` 的 `triton_ascend` BF16 路径在 chunk 内会将中间结果舍入到 BF16，前向 relative L2 上限为 `1e-2`。逐点检查、反向门槛、非有限值和结构性零检查保持不变。native 与独立参考继续使用上表门槛。

`precision_dtype` 按计算路径显式选择，不能仅按返回张量的 dtype 推断。例如 BF16 计算链路中的 FP32 系数梯度仍需考虑中间舍入；内部全 FP32 计算的变体则需据其契约判断使用的门槛。

BF16 前反向的绝对容差分别用于逐点比较的近零区域。迁移用例应覆盖代表性量级和有意义的小输出或小梯度。容易被整张量误差稀释的结果，应按契约切片单独验收，例如逐专家梯度、逐 head 输出或逐 packed 文档。必要时按该子路径的参考量级给出更严格的上限，并明确检查被屏蔽行、未使用专家和其他结构性零值。

独立参考应保留契约规定的中间计算精度和舍入边界，覆盖多分支合并、归一化及所有可导输出的梯度。内核提供的标量、梯度和辅助统计量应分别核对；涉及标量重算或梯度补偿时，还需单独测量额外计算开销。

参考张量全零时不计算相对误差，直接要求结果精确全零。局部结构性零值，如未使用专家的梯度和被屏蔽行，应单独断言。`max_abs`、`max_rel`、cosine 及最差位置用于诊断，其中 cosine 目前不作为额外通过条件。

这些值是现有公共测试门槛，硬件支持结论仍需真实设备证据。若某个契约确需单独门槛，应说明误差来源、影响张量及硬件测量结果，限定调整范围并同步文档；不能通过放宽全局门槛处理单个用例失败。

门槛有争议时，按 [OpSelect skill 的精度标准与例外验收流程](../../.agent/skills/op-select-dev/SKILL.md#精度标准与例外验收)区分参考图错误、中间舍入和实现错误，补充独立高精度标杆及必要的同舍入参考。专用判据应有多随机种子、形状和量级的证据，并保留数学参考的逐点与 relative L2 验收；不能只靠整张量 L2、单例通过或同用一个 kernel 名称建立例外。现有代码中的后端专用配置同样需要这些证据，不能仅因已有配置就认定目标环境精度验收已完成。

BF16 比较还记录相对误差小于 `1e-3` 的元素占比。近零界限采用当前比较的绝对误差预算（默认前向 `2e-3`、反向 `8e-3`，后端专用路径采用其 atol），该区域单独报告元素数及最大绝对误差；相对统计同时记录参与数和达标数。没有参与元素时报告 `n/a`。这些诊断不改变逐元素、relative L2 和结构性零门槛。

### 6.2 行为和边界

| 检查项 | 通过条件 |
| --- | --- |
| 返回契约 | 返回结构、shape、dtype、device、布局语义和 `requires_grad` 一致 |
| 梯度 | 全部可导输入和参数对齐，`None` 与零梯度语义一致，teacher 梯度隔离 |
| 离散结果 | 整数、布尔值和索引按契约严格比较 |
| 专家路径 | 空 token、未使用专家、路由权重及逐专家参数梯度符合契约 |
| 序列路径 | 相关 packed 文档、前缀偏移、因果和滑窗掩码、跨 chunk 与尾部行为一致 |
| 数值稳定性 | 对合法有限输入检查输出及梯度的非有限值；覆盖相关裁剪、近零和较大幅值场景 |
| 副作用 | 未声明为原地操作时，输入与参数保持不变 |
| 选型 | 显式后端命中目标；自动顺序、拒绝原因及缓存隔离符合策略 |

只覆盖算子相关的边界，不为无此能力的算子增加无意义的变体或配置项。

## 7. 模块集成与性能验收

整改实际模块后，使用相同权重和输入比较输出、梯度及一步参数更新。涉及激活重计算或编译时，补充对应路径；涉及真实通信时，按模块规则运行相应 ST。单步更新是模块接入检查，完整模型数值验收遵循[模型接入验证指南](../guide/trainer/model_integration_validation.zh.md)。

精度与性能分别给结论。声称性能提升或调整自动选择优先级时，在目标设备上比较：

- 同一契约的融合后端与 native，衡量融合收益。
- 整改后的公共接口与原有直接内核调用，检查封装和模块迁移的影响。

保持形状、dtype、参数、上游梯度及设备环境一致。执行必要预热和设备同步，分别记录首次加载与稳定执行的前向、反向、合计耗时和峰值设备内存，保留重复测量与统计口径。

性能目标由接入范围和代表性 workload 确定，不设置跨算子的统一加速比。没有可靠性能数据时，报告“性能未验证”，不把精度通过写成性能通过。模块集成与性能测试应按接入范围编写并执行，共享算子精度 runner 的结果不能代替这两项验收。

## 8. 执行与交付

### 8.1 验证命令

在仓库根目录、已正确安装依赖的环境中执行；若 editable 指向其它目录，先重新安装：

```bash
python -m pip install -e .
python -c "import hyper_parallel; print(hyper_parallel.__file__)"
```

先运行受影响算子族的测试和覆盖审计，再按需扩展到相关模块和功能测试。

```bash
python -m pytest -q tests/ut/components/ops/test_swiglu.py
python -m pytest -q tests/ut/components/ops/test_precision_checks.py
python -m pytest -q tests/ut/components/ops
```

单卡测试通过轻量启动器执行。直接运行 worker 可查看每个后端的通过、失败及跳过原因：

```bash
python -m pytest -q tests/torch/ops/test_backend_precision.py
python -m pytest -q -rs tests/torch/ops/_test_backend_precision.py
```

启动器会自行创建 worker，不要再额外包一层 `torchrun`。缺少设备或可选包时可以跳过并记录未验证；支持范围外的条件可以明确排除。已安装依赖缺少算子符号、内核运行异常或数值失败按失败处理。查看实际 worker 结果，启动器退出成功可能包含全部 worker 用例被跳过的情况。

按[代码规范](../../.agent/rules/code-style.md)检查修改文件。涉及 Markdown 时还需检查链接并运行目录校验：

```bash
python3 .agent/scripts/check_agents_catalog.py
```

### 8.2 验收信息要求

在 PR 中按下表提供验收信息。公共文档只维护接口契约、支持范围、使用限制和验证流程。测试日志、阶段计划和单次验收结果随 PR 提供。

| 项目 | 记录内容 |
| --- | --- |
| 契约 | op、variant、公共签名及语义变化 |
| 支持范围 | backend、设备、dtype、形状、布局及明确限制 |
| 环境 | 被测提交、硬件、PyTorch、扩展和驱动等相关版本 |
| native 验证 | 独立参考、梯度验证方式、命令和结果 |
| 后端验证 | 实际选型、前向和反向误差、边界用例及原始结果位置 |
| 模块验证 | 调用点、权重兼容、一步更新，以及适用的重计算、编译和并行验证 |
| 性能 | 对照路径、测量条件、时间和内存结果，或未验证原因 |
| 未完成项 | skip、未执行、失败和支持范围外项，逐项说明原因 |

验收按范围分别给结论：CPU native 通过、目标后端精度通过、模块集成通过、性能通过或未验证。**skip 不计为通过，也不能用 CPU 通过替代目标设备上的真实内核验收。**
