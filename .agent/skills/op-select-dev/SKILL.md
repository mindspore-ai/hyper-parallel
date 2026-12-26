---
name: op-select-dev
description: >
  Develop or extend OpSelect operator families and fused backends under
  hyper_parallel/components/ops, migrate high-performance module call sites,
  and add native/backend precision tests. Use for local operator integration
  and acceptance; DTensor shard-rule development belongs to dist-op-dev.
---

# OpSelect 算子开发

交付符合公共契约的算子接入或测试改动，并分别报告 native、真实后端、模块和性能验证结果。补充测试时复用既定 API。为同一 variant 新增后端时遵循既定契约。

## 读取入口

1. 读取仓库 `AGENTS.md` 和 [code-style.md](../../rules/code-style.md)。
2. 读取[开发流程与验收标准](../../../docs/contributing/op_select_development.zh.md)，按其中的契约、两层基线、精度门槛和交付要求执行。通用数值门槛以该文档及其指向的公共判定代码为准。
3. 接入实现时查阅[注册与公共 API](../../../docs/guide/op_select.zh.md#注册新算子族或后端)，并读取相近的实际族、`catalog.py`、`auto_policy.py` 和包入口。
4. 编写测试时读取 [testing.md](../../rules/testing.md)、[unit-test.md](../../rules/unit-test.md) 和 [test-assertion-style.md](../../rules/test-assertion-style.md)，复用现有精度工具与族用例。

## 执行流程

### 确定改动范围

- 从现有调用点和参考实现列出 `(op, variant, backend, device, dtype)` 及相关形状、布局、梯度和边界。
- 确认是新增族、扩展 variant、接入后端、模块整改还是补精度测试；复用已有能力，避免扩大为完整模型接入或分布式算子开发。
- 遵循会话中已确定的契约与偏好，直接推进已授权工作；需要澄清时先完成不依赖答案的分析。

### 硬件解耦目标

- ops 是本地算子的硬件边界。切换已支持的 CPU/CUDA/NPU 或后端时，functional/module 的算子调用保持不变；设备识别、可选扩展加载、内核调用、内核专有参数及能力限制归属 ops。
- functional/module 可使用普通 Torch 运算完成硬件无关的组合、分配和数据布局处理；`x.device` 用于跟随输入分配张量不等于硬件选型。不得根据 `device.type`、硬件可用性、后端名称或 fused 开关决定某个已接入算子的实现，也不得导入 `ops.impl` 或直接调用厂商内核。
- dtype、shape、mask、状态和数学布局可以影响算法流程，但不能用于绕过 ops、选择硬件实现或静默回退。特定硬件的格式编码及对齐限制应由 ops 实现适配和检查。
- 历史参数、旧名称和源模块适配逐项审查：保留数学语义、权重和 checkpoint 兼容性，迁移调用方并删除被替代的接口，不把硬件开关继续作为执行选型来源。第三方源模块识别与参数迁移区别于算子执行，记录其剩余依赖，不能据此宣称整个模块完成硬件解耦。

### 实现契约与后端

- 公共入参由 native 所需能力决定。影响通用语义的参数进入 Protocol；内核专有编码由实现固定或转换以保持等价。
- 在 `components/ops/impl/` 的算子族模块统一声明与实现。独立算子使用 `<YAML配置键>.py`；共享布局和实现逻辑的关联族可归入领域子包，例如 `dsa/`，配置键仍由 `OpSpec` 定义，与内部目录结构解耦。公共参数类型随所属领域维护，内部辅助函数不向 functional/module 暴露。协议或行为有实质差异时使用独立 variant 和公共入口；相同契约更换实现不增加 variant。
- native 先通过独立公式或算法验证。适用时使用 FP64 gradcheck；内部固定 FP32 的实现不能仅靠输入转 FP64 验证。
- 公共接口不接收 `backend`，统一读取进程级 `ops` 配置；未配置的 family 使用 `auto`，不增加调用点默认后端或 `default_backend`。
- 使用现有 `register_impl` 和按需加载方式。执行设备由公共函数显式传入，key 仅为 family、variant、配置后端、完整 device；不按 dtype/shape 过滤后端。通用契约和所选后端输入限制分别检查，执行错误不触发回退。
- 分层遵循 `module → functional → ops`，同时允许 module 直接调用 ops。module 管理训练参数、状态、checkpoint 和模块流程；functional 复用无状态算法组合、布局适配与精度策略；ops 管理算子契约、后端选型和实现。不要要求所有模块绕过 functional。
- 多处模块使用同一组合逻辑时，先复用或扩展 functional；仅需要原子算子的模块可直接导入 ops 公共接口。functional 不导入 module，ops 不反向导入 functional 的组合逻辑；既有后端适配依赖按实际迁移范围处理。
- functional 组合逻辑通过当前 ops 公共接口执行，显式处理返回值、索引 dtype、可选参数和精度边界。接口替换完成后删除旧入口、旧签名及兼容别名，不保留旧接口的转发包装或直连内核的重复路径。承担现行数学组合职责的 functional 层仍可保留。单 Tensor 调用使用匹配的算子契约，避免传入两次相同输入再丢弃一份结果。
- 算子接口或后端能力变化时，同步维护受影响的目录组装、自动选择顺序、支持矩阵和配置。调整优先级需提供对应设备和 workload 的证据。

### 维护显式公共接口

- 保留 Protocol 作为后端契约，在对应族文件中显式定义公共函数；签名、公共参数适配、调用级限制和完整 docstring 均在该函数维护，调用 `factory._select_for_call(spec, device=execution_device)` 完成统一选型。
- 在 `components/ops/__init__.py` 显式导入公共函数并维护 `__all__`。新增或删除接口时同步修改导出，运行 `tests/ut/components/ops/test_factory.py` 的公共接口检查及受影响算子测试。
- IDE 直接读取源码签名和文档。保留 `py.typed` 的版本管理和构建打包；无需生成或维护 `.pyi`，不增加生成脚本、构建生成动作或提交钩子。详见[注册与公共 API](../../../docs/guide/op_select.zh.md#注册新算子族或后端)。

### 审视调用链的硬件边界

- 对声明接入的每个入口追踪 `module → functional/ops → 所选实现`；检查所有分支、默认值、兼容入口及 EP 的本地计算，不能只检查普通输入下的一条路径。
- 检查上层的设备判断、厂商扩展导入、直接内核调用、`ops.impl` 依赖和 fused/backend 控制；区分通信基础设施、普通张量分配、源模块适配及实际算子选型。
- 对本次替换的接口，完成全部调用方迁移后才能报告完成；其他未纳入改动的相邻算子另报未迁移。新增注册、公共函数或单设备精度通过，均不能代替调用链完成硬件解耦的证据。

### 迁移现有 functional 和 module

1. 按仓库检索规则定位调用链，再用 `rg` 扫描旧符号、导入、重导出、动态构造路径和旧参数，列出网络、adapter、并行 wrapper、配方、工具、测试及文档中的调用方。确认现有行为与目标公共入口、variant、设备、后端、输入布局、dtype 和梯度语义。在原路径可运行的设备上，固定输入、权重和上游梯度作为迁移对照。
2. 检查调用依赖。若 ops 后端仍依赖旧 functional 中的内核桥接，先将桥接归入后端实现，再让现行 functional 调用公共 ops，避免递归和循环导入。现有契约无法表达旧行为时，先明确契约缺口和兼容性影响。
3. 迁移时保持参数所有权、checkpoint 表示、舍入位置、mask、索引、梯度语义和并行调度。验证常规路径及适用的空输入、packed、历史配置和并行分支。
4. function/module 替换后，在同一变更中同步替换网络里的旧接口调用，并更新配方、配置 schema、示例和后端设置。后端选择移入 `ops` 配置，调用方不再传旧 `backend`/`fused` 参数，也不在模型内部重设进程配置以模拟旧行为。
5. 为实际网络调用边界补充 CPU 单元回归，固定同一组已量化输入、初始权重和上游梯度，对照变更前行为检查输出、全部输入/参数梯度及适用的一步更新、checkpoint 状态。覆盖相关网络分支和显式/auto 选型；仅测 ops 函数签名或 mock 调用次数不能代替精度回归。真实后端另在目标设备验收。
6. 删除被替代的旧函数/类、旧签名、兼容别名/包装、重复实现及导出；测试保留独立公式、固定期望或只读基准版本作为变更前参考，不在运行时同时提供新旧接口。再次检索旧接口，确认执行代码、配方和当前用法文档均已迁移，运行调用方回归及公共导出检查。保留 functional 数学组合层不等于保留已废弃的接口。

### 补充与运行验证

- 优先扩展 `tests/common/op_precision_basic.py`、`op_precision_experts.py`、`op_precision_sequence.py` 或 `op_precision_dsa.py` 中对应的 fixture，在 `op_precision_suite.py` 维护新增族的 builder 映射，再补算子和实际调用方的回归。
- 复用 `PrecisionCase` 和 `check_case`，用独立参考验证 native，再用同设备 native 对照真实后端。两侧使用相同已量化输入、初始参数、独立叶子和相同上游梯度。验证省略 `ops` 配置时的 `auto` 行为，以及各声明支持的后端显式选中时的行为。真实后端对照必须断言实际命中的 `(op, variant, backend)`。
- 每个输出、可导输入梯度和参数梯度都要通过逐元素误差与 relative L2。按实际计算及舍入路径选择 `precision_dtype`，各 dtype 的数值门槛以[公共验收表](../../../docs/contributing/op_select_development.zh.md#61-数值门槛)及[共享判定代码](../../../tests/common/op_precision.py)为准。
- 为 BF16 补充有意义的近零输出或小梯度场景。对易被整张量误差稀释的结果，按契约切片独立比较，可按参考量级使用更严格的上限。专家梯度使用 `expert_parameters`，逐 head 或逐 packed 文档的检查放到对应场景中。精确检查结构性零、`None` 梯度、teacher 隔离、离散结果和输入不变性。
- 测试前检查 editable 指向当前 checkout。前向和反向完成后再切换进程配置，测试结束恢复原配置。
- 运行受影响族、覆盖审计及必要相关回归。新增族或变体应通过 `test_precision_checks.py` 的清单审计。
- 真正的后端精度在目标设备运行 `tests/torch/ops/_test_backend_precision.py` 或其轻量启动器。维护 worker 的 dtype 范围、可选依赖预检及兼容样例，不能只依赖注册清单自动枚举。
- 模块整改时，用相同初始权重、输入和优化器状态对照实际模块输出、梯度及一步更新。验收参数与 checkpoint 兼容性，按改动验证重计算、编译和真实通信。声称加速或调整优先级时，完成文档规定的性能对照。

### 精度标准与例外验收

- 默认数值门槛沿用公共验收表，不因一次 CI 失败全局放宽。先区分参考计算图错误、native 的额外舍入、后端预期的低精度中间计算，以及实际实现错误或未声明的降精度；不能把所有差异统称为规约误差。
- 从相同已量化输入、权重和上游梯度建立独立 FP32/FP64 数学标杆；保留输出端反传到低精度张量时的梯度量化，避免标杆与被测路径使用不同上游梯度。分别测量 native、融合实现与标杆的偏差，不能假设 native 总是正确或融合实现总是更准确。
- 审查转换、gather、broadcast、repeat、分支汇合和共享参数的梯度累加位置。参考图中本应在 FP32 汇合的梯度，不应因重复 cast 或逐 token/逐 head 转回低精度而额外舍入；先修正此类问题，再判断门槛是否合理。
- BF16 融合路径确有中间舍入时，补充明确舍入边界的参考或可解释的逐点误差预算，例如 softmax 概率、保存的 attention 输出、dK/dV 分别输出及共享 KV 梯度合并。该检查补充而不替代理想数学参考的逐点和 relative L2 验收；记录采用的参考、误差预算及 AND 判定关系，不能只用整张量 L2 接受局部错误。若重建反向使用了实际 kernel 的输出或统计量，须注明依赖，并独立验证这些值，不能将其称为独立端到端标杆。
- 对易被全局统计稀释的结果按 head、专家或 packed 文档分别检查；结构性零、离散结果、`None` 梯度、元数据和梯度连接保持契约要求。千分之一相对误差达标率只作诊断，不作为 BF16 通用通过线。
- FP32 输入/输出不证明内部按 FP32 计算。用契约可推导的不变量辅助定位，如仅有一个可见 key 时 attention 输出应等于对应 value。若出现与 FP16/BF16 舍入一致的差异，先确认实际计算路径和支持契约，不能直接借用另一 variant 或后端的容差使其通过。
- 后端专用门槛或舍入预算须限定到具体 `(op, variant, backend, device, dtype, 输出/梯度)`，有误差来源、独立标杆和多随机种子、形状、输入及上游梯度量级的测量依据。覆盖抵消、小梯度及相关 packed/空输入场景，保留能拒绝错误实现的回归。单个样例通过、同用一个 kernel 名称，或在一个版本上的结果，都不足以建立通用例外；不把某次通过的绝对容差复制为固定标准。
- 保留并报告原门槛下的结果，说明专用判据为何适用，并同步公共判定代码、验收文档和测试。目标 CI 的硬件/软件版本未验证时明确标为未验证，不用另一版本通过替代，也不据局部算子误差推断整网训练精度已通过。

### NPU BF16 误差诊断

- 对接入范围内的 NPU BF16 路径，在同设备 `native` 对照中，按输出、输入梯度和参数梯度分别记录相对误差低于 `1e-3` 的元素占比。对参考绝对值超过近零界限的元素计算 `abs(actual - reference) / abs(reference)`，其余元素单独报告绝对误差。记录近零界限的依据和参与相对误差统计的元素数。统计范围为空时标记为不适用，结构性零仍按契约精确检查。
- 将千分之一达标率作为诊断指标，验收仍按公共逐元素门槛和相对 L2 判定。若达标率偏低，即使公共门槛通过，也检查偏差集中的张量或切片。用相同已量化输入和上游梯度构造独立 FP32 或 FP64 标杆，按契约处理舍入，分别比较 `native` 和融合实现。需要收紧时，根据目标设备实测，把新增门槛限定到受影响的算子、variant 和张量，并记录依据。
- 千分之一达标率参考昇腾的 PyTorch API 预检口径。该工具的通过条件对应其标杆与比较方法。 [CANN 7.0.0 精度预检工具](https://www.hiascend.com/document/detail/zh/canncommercial/700/foundmodeldev/foundmodeltrain/PT_LMTMOG_000086.html) [MindStudio 大模型训练精度问题定位](https://www.hiascend.com/document/detail/zh/mindstudio/82RC1/practicalcases/LargeModelTrainingAccuracy/toolsample3_001.html)

## 失败处理与交付

发现差异时先检查契约、输入量化、舍入顺序、梯度连接及实际选型，再定位独立参考或实现错误。不要通过降低全局精度门槛、缩减已声明覆盖范围或静默回退掩盖失败。

硬件或可选包缺失时继续完成可执行工作，将受影响组合报告为未验证；支持范围外的组合说明排除依据。依赖已安装但符号缺失、内核异常和数值错误按失败处理。启动器成功退出不代表所有 worker 用例通过，需查看 skip 明细。

完成时按 `(调用入口, variant, backend, device, dtype, 场景)` 给出基准提交、环境、测试命令、实际选型、前反向误差及结果位置。NPU BF16 结果附上达标率和小量级绝对误差。区分 native 精度、真实后端精度、模块接入与性能结论，逐项列出失败和未验证组合。

本 skill 不隐含提交、推送或发布授权；用户要求这些操作时遵循仓库 Git 工作流。
