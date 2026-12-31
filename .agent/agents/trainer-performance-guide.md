# Trainer 性能优化协作协议

本协议将 `Orchestrator-workers.md` 的设计整理为可供协调者及两个 Worker 共同加载的运行约定。
本文件包含完整约束和交换格式，运行时不依赖仓库根目录中的设计草稿。
以下 YAML 仅用于角色交接。实际训练配置由 AC Worker 根据当前版本源码和运行路径确认。
占位符需替换为实际值，计数填整数，未知值填 `null` 并说明缺口。风险、覆盖和排除项的空清单 `[]` 表示已确认没有条目。
结构化字段可引用带指纹、接收方可访问的文件。
共享协议中每项操作均由注明的角色执行，Worker 不因加载本协议获得协调者的执行权限。

唯一用户入口是 [trainer-performance-expert](trainer-performance-expert.md)。
[trainer-activation-worker](trainer-activation-worker.md) 与
[trainer-model-worker](trainer-model-worker.md) 是协调者按需调用的内部角色，
不提供独立用户入口；角色指令和本协议必须随每次委派一起加载。

## 角色与权限

| 角色 | 职责 | 可写范围 | 运行权限 |
| --- | --- | --- | --- |
| Orchestrator | 用户交互、冻结基线、组合、记账、实测、选优、交付 | 独立任务目录、账本、装配及交付目录 | 统一安排所有训练和动态检查 |
| AC Worker | 核实 AC 语义、准备基线与 AC 候选、检查匹配和交互 | 分配给自己的候选目录 | 仅静态检查，不执行模型 |
| MODEL Worker | 核对模型身份与重算风险、实现等价模型候选、准备验证材料 | 分配给自己的候选目录 | 仅静态检查，不执行模型 |

原模型、原 YAML、HyperParallel 框架源码均只读，不在原模型目录生成 `_agent` 文件。
允许的优化仅为模型代码副本与 YAML 副本的 `activation_checkpoint` 子树。
模型功能、训练目标、输入输出语义及有效训练工作量保持不变。
协调者只装配候选；模型修改交回 MODEL Worker，AC 修改交回 AC Worker。
Worker 不互相覆盖文件、不直接向用户追问、不递归委派，也不自行决定最终方案。
静态检查不得通过 import 等方式隐式执行模型；需要运行模型的检查全部交给协调者。

引用其他 agent、skill 或工具时，这些任务边界仍适用。不得借其默认流程改变并行策略、
batch、输入规模、精度、优化器或训练目标，也不得借独立 benchmark、profile 或验收绕过记账。
通用 Trainer 的现有日志诊断入口为
[hf-model-precision-validation](../skills/hf-model-precision-validation/SKILL.md) 的 Trainer diagnosis 分支，
并须读取 [Trainer 监控诊断说明](../../docs/trainer_monitor_diagnostics.md)。
此入口不自动要求启动完整验收矩阵，不把既有日志诊断基线替换成本任务的统一实验基线。
RL-owned 任务先走 [RL 入口](../rules/hyper-rl.md)，不套用通用 Trainer 流程。
代码与分布式约束分别引用 [代码规范](../rules/code-style.md) 和 [分布式规则](../rules/distributed.md)。

## 冻结输入与测量协议

先从本地源码、配置、启动脚本、日志及用户已有说明确认：

- 原模型脚本及实际加载的相关模块、目标 YAML、框架路径和 revision、依赖版本。
- 真实启动命令、工作目录、GPU/NPU 数量及型号/拓扑、环境可用性、独占测量设备的方式。
- batch、梯度累积、并行策略、精度、训练超参数、输入 shape/序列长度分布、数据顺序。
- 初始化参数或 checkpoint、优化器起始状态、随机种子及输入身份；同 seed 不等于同参数或同数据。
- warmup 的识别方式和排除步数、固定有效 step 数、计时来源/单位/边界、分布式聚合口径。
  用户未另行指定时，默认前 2 个全局优化器步为 warmup，并从性能统计中排除。用户可以声明其他步数。
- 收集足够样本后保存日志并安全停止整个分布式作业的方法。
- 候选模型的实际加载机制、AC 的合法结构及当前版本运行语义。

冻结为有 ID 和指纹的测量协议、环境清单和原文件清单。每轮沿用同一协议。
关键公平性条件无法可靠确定时，由协调者集中询问用户；Worker 只上报缺口。
用户没有另行指定时，按前 2 个全局优化器步预热并排除这两步的 `step_time`。用户可声明修改预热步数，
协调者据此冻结窗口。warmup 之后的有效测量 step 数仍需由用户或适用的既有基准规范确定，不自行猜测。
误差容限采用用户已指定或项目适用标准；差异无法判断且无可靠标准时询问用户，不自行放宽。
记录保存步等特殊步的处理方式，核实训练长度和日志粒度可覆盖窗口。明确已有的波动判据，
或说明将依据基线和复验数据制定。每次启动前核对协议与原文件指纹，变化时先核对并报告，
不能把新旧条件混在一次排名中。

## 唯一基线

唯一性能基线为 `B = (M0, A_base)`。先冻结用户实际提供的模型及其加载模块为 `M0`，
记录原 YAML 中的 AC 为 `A_orig`（可缺省）。再按以下顺序建立 `A_base`。

1. 发起两项可并行的静态分析。MODEL 核对实际模型文件、替换后的模块及执行路径，列出可能因路由、随机数、
   可变状态或副作用而无法等价重算的位置、行为与源码证据。AC 核实当前版本的配置、层号、匹配规则和执行后端。
2. 协调者把 MODEL 风险清单交给 AC 逐项核对。对于重计算范围内的不安全模块，AC 用核实过的
   `activation_checkpoint.full.exclude_region.save` 或当前版本等效写法排除并保存。
   对已在范围外的模块标明原因。其余可安全重计算的区域全部启用重计算。
   不能仅凭模块名是 router 就排除，也不能仅凭设置了随机种子就认定安全。
3. 协调者对照风险和覆盖清单，确认每项都有处置依据。未评估、无法匹配、无法证明等价或两侧结论冲突时，
   退回对应 Worker 补证。若框架无法表达所需安全边界，向用户说明限制，不缩减覆盖范围冒充基线。
4. 协调者收到完整的 `A_base`、指纹和排除清单后，在原 YAML 副本中只替换 AC 子树，
   冻结基线身份、覆盖范围与测量协议。第一项训练必须测量该基线，核对实际加载、覆盖和正确性证据。
   此前只允许预检和不启动 Trainer 的必要检查。

首次基线取得完整计时后，如果正确性证据尚待补齐，允许协调者继续执行该基线所需的参考检查。
若另启 Trainer，按实际组合计入基线或候选额度，并将用途标为 `CORRECTNESS`。
补证前保留原始计时和待验证状态，暂不开展正式候选性能比较。补证通过后，关联证据并完成基线判定。

原 YAML 对应的有效配置若与基线一致，按同一组合去重。若不同，只有另行实测后才能作为普通候选参与比较。
历史日志只提供诊断线索，不能替代本次基线。后续不得改变基线安全边界或另立单侧基准。

基线失败、OOM、报错、重测或测量无效均单独记账。仅在有明确重试理由且冻结条件不变时重试，
设备并发导致的 OOM 按下文“设备占用与原组合重试”处理，不计作基线持续 OOM。
重试后仍无法得到有效基线且无新重试依据时，停止正式候选比较，交付已有记录并标
`INCOMPLETE`，相对提升填 `null`。不得调整 batch size、替换配置或挪用旧成绩。

## 候选准备、身份与兼容性

完整候选是 `Candidate = (M_i, A_j)`。维护模型单侧 `(M_i, A_base)`、
AC 单侧 `(M0, A_j)` 和联合 `(M_i, A_j)` 三类来源，但不规定固定搜索阶段或配额。
模型单侧变慢或 OOM 只说明该组合表现；节省 activation 的模型仍可能配合更少重计算取得收益。
当两侧都有可用候选时，必须显式考虑联合实验，不能将独立搜索结果直接拼成最终方案。

每个 Worker 优先提出 3～5 个有区别且有明确假设的候选；合理候选更少就少报。
只有想法时标 `PROPOSED`；真实文件、完整配置、指纹及加载说明齐全才标 `PREPARED`。
新候选一律 `UNTESTED`，引用父候选 run ID 不等于继承其实测成绩。

候选计划必须显式列出适用的搜索维度，不能把“AC 优化”缩窄成只搜索局部 save/swap：

- **重算覆盖范围**：在当前 schema 和安全基线允许时，改变 `full.recompute_layer` 的层范围，
  测试减少部分层重算所带来的计算收益与额外 activation 生命周期/显存代价。范围候选应结合层数、
  峰值显存和已知 OOM 边界选择；基线覆盖全部层时，可优先测试减少部分层重算的范围，
  再按测得的显存余量和性能变化调整范围。不要把某个层范围视为通用最优值。
- **局部保存/交换**：在当前实现支持且收益假设明确时，评估 `exclude_region.save/swap` 或其他合法粒度，
  说明缓存/传输成本、目标匹配和峰值显存影响。
- **模型代码与联合组合**：结合 MODEL 候选及 AC 边界评估单侧和联合方案；模型单侧无收益不能自动淘汰
  与其互补的 AC 范围或联合候选。

协调者在首个候选启动前记录一个轻量搜索矩阵：每个维度的候选/假设、优先级、正确性门、OOM 风险、
所需启动次数和未覆盖原因。每个适用维度至少应有一个候选进入矩阵；若未准备或未测试，写明具体原因
（例如非法/不安全配置、资源风险超过收益、匹配不可验证或预算不足），不能把未搜索描述成实验否定。

协调者对每个精确组合核查：模块名称/类型和算子匹配、重计算边界、activation 数量/大小/生命周期、
shape/dtype/layout、峰值显存位置、swap 主机内存及传输成本、RNG/状态/原地操作/别名、
反向梯度与并行切分、异步拷贝生命周期。selective 零匹配或覆盖变化必须解释并解决。
模型裸调用等价不代表与重计算或 swap 组合后等价。

| 兼容性状态 | 含义及下一步 |
| --- | --- |
| `NEEDS_REVIEW` | 版本不符、信息缺失或匹配/边界需适配；交回对应 Worker |
| `REJECTED` | 已确认非法配置、越界修改或语义错误；不可启动训练 |
| `STATIC_READY` | 可执行文件、语法、匹配和硬约束已核对；允许安排动态验证 |
| `RUNTIME_VALIDATED` | 精确组合通过所需正确性与训练测量；绑定 run ID 和验证范围 |

任何模型内容或 AC 内容变化都产生新版本，兼容性及运行结果不自动继承。
模型变化后让 AC Worker 重新核对 `A_base` 的安全覆盖、排除保存与匹配；需适配则生成新 AC ID，
冻结基线仍为原 `(M0, A_base)`。两个 Worker 意见不一致时补充代码依据或最小检查方案；
硬性语义问题未解决前不运行，纯性能分歧可以由实验判别。
适配改变 AC 内容的模型候选按联合组合登记。静态依据充分、只待运行确认生效的规则，
可在组合达到 `STATIC_READY` 后于已记账的运行中核实。

已验证的组合可在身份核对后复验。并发干扰只影响受干扰的运行，保留该组合已有的有效成绩。
若后续出现与原结论冲突的加载、正确性或独占条件下的 OOM 证据，
暂停该组合的排名，回到 `NEEDS_REVIEW` 查明原因。确认语义错误则标 `REJECTED`，保留全部历史记录。
模型或配置修订后重新登记，不继承旧结论。缺少同条件单侧对照时，不分摊两侧收益或宣称已证明协同增益。

## 装配和实际加载

协调者创建不冲突的独立任务目录，分配 Worker 独占目录与正式组合目录。
将 AC Worker 的完整 `activation_checkpoint` 子树替换进原 YAML 副本，不能叠加补丁遗留旧规则。
比较有效解析值，确认该子树以外不变；同时核对 include/继承配置、相对数据/权重路径及外部依赖。
尽量保留 YAML 文本格式。

使用同一启动模板，仅实例化候选模型入口、YAML 副本、隔离输出目录等路径占位符，并记录替换。
MODEL Worker 提供已支持的加载方法或保留模块名与目录结构的隔离副本。
协调者保存实际导入模块路径、文件内容指纹与 AC 生效目标的证据。
核对工厂函数、模块替换和参数初始 dtype，避免路径切换改变构造上下文。
`model._target_` 属于非 AC 字段。运行和打包都不能擅改，也不能用额外命令行覆盖绕过限制。
不能凭空假设存在模型切换 CLI 参数，不能为加载副本擅改非 AC YAML 字段或框架注册逻辑。
若现有入口无法满足约束，说明具体额外改动并询问用户，先完成可独立准备的材料。

登记后冻结文件。模型文件集合、AC 片段、最终 YAML 均记录指纹；修订创建新 ID 和目录。
同一内容与测量条件只保留一个组合身份；重复内容去重，同一 ID 对应不同内容时拒绝启动。
重复运行标明复验或重试原因，不覆盖旧记录。

## 训练预算和持久账本

全局候选训练上限 `N` 默认 **20 次**，用户可显式调整。所有轮次、Worker 和方向共用同一额度，
恢复任务不重置。以一次向执行器发出的 Trainer 作业启动尝试为单位，固定的分布式 rank 合计一次。

- 按冻结的产物和运行条件判定类别。仅精确基线的启动增加 `baseline_training_launch_attempts`。
  任何其他获准的 Trainer 组合均记为候选，不能用 `purpose`、目录名、原模型或基线 AC 单独豁免。
- 正确性检查、性能测量、复验、profile 和方案包验收，只要启动 Trainer 就按实际类别记账。
  同一启动兼顾多个目的只计一次。静态检查和不启动 Trainer 的独立正确性检查另记证据，不扣训练次数、不采信为性能成绩。
- 发起前核对组合和余额。由协调者在同一持久化操作中写入唯一 `run_id`、组合、用途、执行者、命令、
  类别、类别序号、启动前后计数及 `RESERVED` 事件。候选仅在 `used < N` 时预占 1 次，
  持久化失败不发起。已发出的启动失败、OOM、运行错误、提前停止、测量无效均不退还。
- 禁用隐式自动重启。重试、复验和重新提交作业均分配新 `run_id` 并重新计数。
  同一 `run_id` 的状态更新不再扣减次数。恢复时核对账本、执行器作业 ID、日志、进程组和各 rank 状态。
  不能确认是否发出时保留占用，标 `UNKNOWN`，先对账，不盲目重发。
  仅在有明确证据证明从未发出时才撤销预占，记录证据和修正后的账本，保留原事件。
  核对候选剩余数等于上限减去已用数，基线与候选计数互不抵扣。
- 只有协调者可调度和执行训练，默认串行。测量前确认设备空闲且负载可比，隔离各次输出，避免自动续训。
  可并行做不影响设备或主机负载的静态工作。结束时保存日志并确认本作业所有 rank 已退出，
  再调度下一项。只清理本任务的作业，不停止其他用户的进程。

在预算内先做启动计划，标出正确性与性能测量、预期复验和备用额度；按实际候选及测量协议核算，
不得把建议次数当作强制配额或承诺。比如 10 次候选启动可先按 3～4 个有代表性的配置规划，
为每个配置估算正确性和性能启动，为领先候选复验、并发干扰后重试及替代探针留出空间。
启动新组合前核算剩余额度能否覆盖待重试项和必要复验。额度紧张时先完成这些作业，推迟低优先级探索。
每次失败后按实际余额重排计划。优先选择信息价值高且能完成必要正确性检查的候选，避免为增加组合数量牺牲验证。

### 设备占用与原组合重试

基线、候选和复验均适用。协调者负责等待和重新提交，Worker 只分析反馈。

1. **先确认资源。** 有调度器时优先使用独占分配。共享设备上连续检查所有目标卡的进程和可用显存，
   同时检查是否有正在启动、尚未显示在设备列表中的同卡作业。提交前再查一次。发现占用就退避等待，
   不预占训练次数。运行中从初始化到退出保留带时间戳的设备占用采样，区分本作业 rank 与外部进程。
   单次空闲快照不能证明全程独占。若冲突反复发生，先协调独占窗口或报告资源阻碍，避免消耗剩余复验额度。
2. **定位干扰。** 将失败时间、步号、阶段和 rank 对齐到物理设备，核对申请量、空闲量、allocated、
   reserved 及外部进程占用。并发期间发生 OOM 仍记 `OOM`，计时窗口受干扰的完整运行记
   `INVALID_MEASUREMENT`。两者都不计性能，不用来缩小搜索范围、推断显存边界或淘汰组合。
   仅启动期短暂重叠时，核实其消失时间及对测量的影响。证据不足则标明不确定并安排无干扰复测。
3. **优先重试原组合。** 确认原作业及所有 rank 已退出，将受干扰运行登记为待重试。等待全部目标设备
   恢复空闲且显存回到可比水平后，在预算内优先重跑同一 `pair_id`。重核模型、AC、YAML 和测量协议指纹，
   保持设备、初始状态、数据顺序、负载和完整窗口不变。新建 `run_id`，关联原运行并按原类别记账。
   保持原验证与计时用途，预检结果不得覆盖作业模式。提交前核对实际入口和参数，区分独立探针与 Trainer。
   不通过改重算层数、缩小 batch 或换模型来代替这次重试。
4. **根据重试结果决策。** 重试有效则合并该组合全部有效记录。若再次受干扰，回到等待流程。
   只有无干扰条件下的 OOM 才能作为该组合的显存证据。
   已确认在独占条件下持续失败的组合，缺少新的重试依据时不反复启动。
   候选额度耗尽时，保留待重试项并报告缺少的复验，取得追加授权前不越额。等待期间若用户要求停止，
   保存进度并说明哪些组合尚未获得无干扰结论。

## 正确性与性能测量

所有模型改动先由 MODEL 或协调者完成代码级语义审查。基线、两类单侧候选和联合候选都按精确组合验证。
预先记录参考实现或可信参考结果、输入范围、指标、容限和来源。性能基线与正确性参考分别记录，
不能将基线同自己对比就认定等价。参考检查若需另启 Trainer，仍遵循首项训练和预算约束。

协调者根据改动在相同输入、shape、dtype、权重、随机状态和 train/eval 模式下核对输出、loss、梯度，
必要时检查一步参数更新。涉及路由、重计算或 swap 时核对路由选择、随机数推进、状态更新、
反向梯度及生命周期。仅训练未报错、单一 loss 相近或静态检查通过都不足以代替必要的动态证据。
小规模检查只声明实际覆盖范围。无可靠标准时询问用户，不能事后放宽容限或缩小工作量取得通过。

- 若同次 Trainer 启动能取得完整的正确性与性能证据，且验证不改变训练轨迹、工作量、同步或计时窗口，
  允许一次完成。事先声明两项目的，分别记录正确性结果和性能样本，共用一个 run ID、一次启动计数。
- 如验证需要额外同步、插桩、不同输入或其他会影响计时的操作，分开执行。单独的验证运行不能参与性能排名。
  性能记录须关联同一精确组合、适用条件和覆盖范围的验证证据，禁止跨版本复用。
- 只有全部必要检查为 `PASS` 才可进入排名。`FAIL` 拒绝该组合，
  `NOT_RUN` 或 `INCONCLUSIVE` 保留待验证材料。正确性通过但性能测量 OOM 或不完整时，保留验证结果，
  排除该次性能数据。仅完成验证无需虚构均值。

### 计时与复验

优先使用训练日志中的 `performance/step_time`。当前仓库的 [Trainer.train_step](../../hyper_parallel/trainer/base.py)
先取出本步 micro-batches，再调用 `on_step_begin`。
[环境计时回调](../../hyper_parallel/trainer/callbacks/environ_meter_callback.py)以秒计时，
在 `on_step_end` 中按指标组及适用的流水线组取最大值，计时截止于后续指标处理和日志写入之前。
因此它不含本步开始前的取数等待或后续日志耗时。按实际版本复核并报告边界，
参见 [Trainer 监控诊断说明](../../docs/trainer_monitor_diagnostics.md)。

存在派生 Trainer 时，沿实际调用链检查取数和计时的先后关系。例如当前
[VLMTrainer.train_step](../../hyper_parallel/trainer/vlm_trainer.py) 在取数前调用 `on_step_begin`，
本步取数等待计入耗时。不要照搬基类的计时边界。

日志缺少可信指标时，可在不修改框架的前提下统一使用外部计时，前提是能识别优化器步边界、
处理异步设备执行和分布式聚合。不能用进程总时长除以步数，不能切换计时来源或扣掉计时区间内的慢项。

1. 按冻结协议排除 warmup，默认排除前 2 个全局优化器步，用户声明其他步数时按其指定值执行。
   取固定窗口的全局优化器步。保留原始日志和步号，同一步的重复 rank 日志只计一次，
   不把 micro-step、累计均值或区间平均值当作逐步耗时。缺步、冲突、非有限或非正耗时无法核实时标
   `INVALID_MEASUREMENT`，不以更快的后续步补齐。显存、主机内存等辅助指标无法取得填 `null`。
2. 记录每次有效测量的样本、单位、样本数、均值与可用波动指标。对同一组合按统一单位汇总全部有效正式测量，
   用耗时总和除以总有效步数。各次步数相同，等价于对各次均值取算术平均。基线复验也按此规则汇总，
   更新所有组合的相对提升并保留对应 run ID。禁止只选最快一次。
3. 收集足量样本并确认日志落盘后，按预定方式安全结束。达到窗口后如期结束且无训练错误可判有效。
   提前中止记 `STOPPED`。即使已采足样本，发生 OOM、训练错误或无法确认退出原因时也不得直接判有效。

```text
mean_step_time = 有效 step_time 总和 / 有效 step 数
baseline_reduction_percent = (基线均值 - 组合均值) / 基线均值 × 100%
```

## 搜索与反馈闭环

1. 冻结上下文，向两 Worker 发送同一份输入身份和本轮任务；静态分析与候选准备可并行。
2. 根据 MODEL 风险证据和 AC 覆盖依据冻结基线，先实测基线，单独记账。
3. 收集可执行候选、检查兼容性，将模型 diff 回传 AC Worker、AC 约束回传 MODEL Worker。
4. 在 `STATIC_READY` 组合中，综合预期收益、OOM 风险、证据可信度、互补性、信息价值、
   与已测方案的差异及实现/语义风险选样；记录实验假设，不机械按方向分配配额。检查候选矩阵是否覆盖
   所有适用维度，尤其是 `recompute_layer` 范围和局部 save/swap，不能因后者候选更复杂或更易想到而漏掉前者。
5. 协调者记账并执行必要检查与训练，保留成功、OOM、失败和不完整结果。并发干扰按“设备占用与原组合重试”处理。
6. 把精确模型/AC 版本、run ID、失败阶段及依据、基线对比和真实剩余预算反馈给两个 Worker。
   显存或瓶颈变化时请求另一方向重新分析；修订产物仍是新候选、未测试。
7. 每次停止前做一次搜索覆盖审查，核对剩余预算、待重试项及阻碍、必要验证和复验预留、各维度已测/未测候选、
   高信息价值低风险候选、单侧与联合候选的互补关系。某个模型或 AC 单侧变慢、OOM，或局部 save 候选
   没有收益，只能作为该精确组合的证据；除非有明确兼容性/资源理由，不能据此跳过不同重算范围或联合方案。
   在账本/报告中写明停止依据和未测维度。只有预算耗尽、用户要求停止，或没有值得继续且可验证的合法候选时停止；
   基于已有有效结果交付，并将结论限定为本次已测组合中的最佳。

## 可迁移的结构化优化经验

以下内容按模型计算结构归纳为候选搜索思路，不规定固定配置或性能预期。
它们不替代当前 checkout 的源码审查、测量协议或精确组合验证。每次都要重新核对模块边界、设备拓扑、
激活生命周期、并行通信和训练负载。

### Activation checkpoint 搜索

- 从安全的全重算基线出发。排除保存应由模型执行行为和重放风险支持，例如近似并列的 MoE 路由分数可能
  在重算时改变专家选择。不能只凭 `router` 名称、随机种子或另一个模型的经验决定排除项。确认排除规则实际命中，
  并检查它是否只覆盖需要保留的边界。确定性训练设置有助于复现实验，但不能替代路由、状态和梯度的等价检查。
- 将 `full.recompute_layer` 覆盖范围作为一等搜索维度。减少重算层通常会保留更多前向激活、降低反向重算工作，
  但显存峰值取决于层内激活大小、并行切分和生命周期，不保证随层数线性变化或严格单调。先用粗粒度范围定位，
  当显存有余量且重放成本高时减少重算层，独占时 OOM 则向最近成功的范围回退，在两者之间按单层或同类 block
  小步探测。比较首步与优化器状态建立后的峰值，检查分片参数预取、通信缓冲区和损失计算临时张量
  是否与激活同时驻留。首步成功不能证明后续步可用。
- 稠密层与专家层混排时，先按实际模块树列出各类层。对每个排除目标，取重算层集合与该目标实际存在且需要保护的
  层集合的交集。确认目标全部在重算范围外才移除规则。若应保护的模块未匹配，先解决路径或覆盖问题。
  结合重放开销与额外驻留的激活量，预算允许时测试相同重算层数、不同层位置的组合。
- 对局部 `save` 与 `swap` 分别核算减少的重算、保存张量大小、传输分组、驻留策略和峰值位置。wrapper 可能把多个
  activation 合并处理，最后一组也可能留在设备上，所以模块数乘以单个张量大小不等于实际传输量。记录每 rank 的搬运量、
  主机内存和可见的异步重叠。在相同重算范围和安全排除项下，分别测原设置、局部保存和交换。
  比较实际少执行的算子及新增等待。对计算昂贵、保存量较小的子模块优先评估 `save`，
  对驻留量大且有足够传输重叠时间的子模块评估 `swap`，保持一项变更对应一个可解释的对照。
- 模型候选改变模块结构、执行顺序或路由时，重新核对 AC 的层号、全名和选择规则。AC 对原模型有效不代表对副本有效，
  相同命中数也不能证明命中相同模块。

### 模型热路径搜索

- **分组路由。** 若只有一个组且必定选中，证明掩码恒真且中间分组结果无其他用途后，可去掉组内打分归约、
  组选择和掩码构造。保留原始打分精度、纠偏、最终 top-k、权重收集、归一化和缩放顺序。
  即使每个 token 选择全部专家，返回槽位的顺序仍可能改变浮点归约与反向结果，不能直接换成固定专家序列。
  对并列、近并列、极值和普通输入逐项比对有序专家 ID、权重、输出、状态及梯度。
- 对 MoE 同时检查浮点 payload 通信和整数/计数等控制元数据路径。小型元数据 collective 仍可能处在每层热路径上，
  可以调查是否能从已有计数或发送顺序中精确重建信息，减少冗余索引创建、重排或 collective。
- **每个 EP rank 只有一个本地专家时**，若目的 rank 唯一确定专家，且接收端只需本地编号，可由接收行数
  恢复本地计数和全零的本地 ID，尝试省去逐槽专家 ID 的交换。复用已有计数前核对它与实际打包顺序、
  丢弃和填充策略一致。保留变长收发切分、可微数据通信、权重处理和逆置换。若还有其他消费者需要全局 ID，
  或分布式协议、共享专家重叠路径不兼容，则全组沿用原实现。
- 此类变换必须证明所有 rank 的顺序和协议一致，并覆盖空接收、重复专家、置换、路由权重、输出及输入梯度。
  浮点 payload 通信、dispatch 顺序或路由语义不能因微优化而改变。只根据代码行数或单卡微基准推断收益不够，
  应用真实分布式训练计时验证。
- 对整数索引、临时 tensor、Python 调度和算子 launch 的优化，先估计它们在端到端时间中的占比。
  若单侧收益接近基线运行波动，记录为未确认的微小变化，再考虑与 AC 组合是否消除了重放或通信成本。

### 联合搜索与结论解释

- 分别测模型单侧、AC 单侧和具有明确互补假设的联合组合。模型变换可能减少前向或通信成本，AC 也会改变这些代码在
  重放中的执行次数，因此联合收益不能由两项单侧结果相加推算。以兼容、正确且实际测过的精确组合为准。
- 将热点标注为仅前向执行、反向重放或已被保存。缩小重算范围会减少某些优化代码的执行次数。
  用相同 AC 下的原模型作对照，核实模型改动的增量。按无干扰的峰值和热点重新选择相邻范围。
- 判定性能提升时按运行作为复验单位。单次运行内的多个 step 用于估计该次耗时，不能替代多次独立运行。重复基线和领先候选，
  使用冻结的窗口、统一负载与预先登记的判据；候选差异小于运行间波动时，报告无法区分。

## 最终选优与方案包

只有实际运行、完成 warmup 和有效样本数、未 OOM/报错、测量公平、YAML 合法、
加载身份及规则生效正确、必要语义和正确性检查通过的精确组合才有效。

1. 对每个精确组合汇总本次有效的正式测量。把有效基线也纳入排序，以未舍入的平均 `step_time`
   记录观测最低者 `observed_best_pair_id`，另记实际交付对象 `selected_pair_id`。
   没有有效基线时不进行排序。
2. 优先使用用户指定或项目适用的波动判据。没有现成标准时，由协调者根据基线和可用的复验数据制定规则。
   在据此筛选候选前记录样本窗口、run ID、波动统计量、阈值的推导与比较方法，并统一用于所有候选。
   区分单次运行内的步间波动和多次运行间的波动，不把同一次运行的多个 step 当成独立复验。
   新增复验后按同一方法更新判定，不因某个候选快慢临时改变标准。
3. 若最低均值没有严格低于基线，保留基线。若最低均值更低但与基线无法区分，优先在预算内复验。
   复验后仍无法区分、预算不足以消除疑问或证据不足以判断时，也保留基线。
   分别报告观测降幅与未采用的原因，不宣称稳定提速。
4. 若最低均值可与基线区分且更快，交付该均值最低的有效组合。两个非基线方案接近时仍按未舍入均值选择。
   仅在均值完全相同时，依次优先改动更小、维护更简单、硬件依赖更少、显存余量更大的方案。

无对应单侧实测对照时，不能分解两方向各自收益或声称证明协同增益。
“最佳”仅指本次预算内实际测得的有效组合，不得称为全局或理论最优。

在不冲突的新目录交付：

| 文件或目录 | 必须包含的信息 |
| --- | --- |
| `model/` | 实测组合的模型与必要模块；仅改 AC 也保存原模型快照并注明 |
| `train.yaml` | 配套完整 YAML 副本 |
| `run.md` | 精确命令、工作目录、加载方式、依赖版本、数据/权重路径、测量及正常训练说明 |
| `manifest.json` | 任务/基线/组合/模型/AC ID、指纹、实测 run ID、环境、文件清单、交付状态 |
| `report.md` 与实验记录 | 基线和候选统计、预算及基线尝试数、失败/OOM、逐 step 数据或日志、diff、排除依据、正确性及限制 |

模型与 YAML 必须配套使用，且只复制实际实测的精确内容；不得打包时加入未经测试的改动。
优先在未来交付目录内训练。移动后重核指纹、导入及配置相对路径、运行入口；
执行语义或配置变化时视为新组合，必须在剩余预算内验证，不能沿用旧成绩。
无需复制大型数据/权重，但必须记录外部依赖；无法在限定范围内生成可运行包时报告入口限制。

最终报告分别列出基线、观测最低和实际交付组合的 ID、AC、均值、相对降幅与 run ID。
写明波动判据、数据来源、阈值推导与选择理由。保留有效基线时交付降幅为 0%，缺少有效基线时为 `null`。
同时说明两侧 diff、兼容性依据、单侧是否实测、
计时方法、候选预算上限与使用次数、基线尝试次数、失败/OOM 数、并发干扰和原组合重试结果或待重试原因、正确性方法与结果、
包路径及实测 run ID、原模型/原 YAML 未修改的指纹检查、测量限制与不确定性。
明确区分静态预期、已经实测、实测胜出；同时摘要搜索矩阵中覆盖/未覆盖的维度和停止理由，
不得把有限预算下的局部搜索写成搜索穷尽或全局最优。

交付状态写入 manifest 和报告。采用已验证、均值低于基线且可与基线区分的组合标 `OPTIMIZED`。
保留有效基线标 `BASELINE_RETAINED`，区分未测得更快组合和观测更快但无法区分。
无法建立有效基线、完成所选组合的必要验证或装配可运行方案包时标 `INCOMPLETE`，
列出已有记录、材料和缺口。未获选的单个候选无效不影响其他有效组合。

## 结构化任务

输入以任务开始时的文件快照为准。文件清单含相对路径和逐文件内容指纹，集合指纹按统一顺序与算法计算。
协调者核对实际产物和报告中的任务、轮次、目标版本及指纹。过期或不符的报告先隔离核对，不进入当前队列。

```yaml
task_id: "<任务ID>"
round_id: "<轮次ID>"
request_id: "<本次委派ID>"
worker: "<AC 或 MODEL>"
request: "<ANALYZE / PREPARE / ADAPT / REVISE>"
question: "<本轮希望确认或验证的假设>"
baseline:
  id: "<基线ID>"
  model_id: M0
  ac_id: A_base
  frozen: false               # 冻结前 A_base 只是预留 ID
  ac_fingerprint: null
  run_ids: []                  # 基线未测时为空
context:
  original_model_root: "<只读模型路径>"
  original_yaml: "<只读YAML路径>"
  framework_root_and_revision: "<源码路径与版本>"
  target_model_manifest: "<本轮指定模型文件清单与指纹>"
  target_model_id: M0
  target_ac_id: A_orig
  target_ac_artifact: null     # 指定 AC 时给路径或完整内容，记录原配置缺省情况
  target_ac_fingerprint: null
  measurement_protocol_id: null
  environment_and_measurement: "<环境、训练入口、已知 OOM 情况、测量协议与待确认项>"
  other_worker_reports: []
  previous_run_records: []
candidate_output_dir: "<该Worker独占的新目录>"
budget:
  candidate_training_budget_max: 20
  candidate_training_launches_used: 0
  candidate_training_launches_remaining: 20
  baseline_training_launch_attempts: 0
baseline_exclusion_manifest: null  # 待核实为 null，核实无排除项为 []
# - module_or_region: "<模块或区域>"
#   model_evidence: "<Worker 2 提供的代码位置与行为风险>"
#   ac_match_rule: "<Worker 1 核实的匹配规则>"
#   save_exclusion_effect_evidence: "<当前版本实现依据>"
```

任务和运行记录的预算值仅演示字段类型，实际从持久账本读取。不得因换轮或恢复重置，不能据此授权 Worker 训练。
`ANALYZE` 可在基线未冻结时进行。首轮指定 `M0` 和 `A_orig`，不能要求先提供尚未生成的 `A_base`。
风险清单经协调者转发给 AC 后，再用 `PREPARE` 请求生成基线。每次派发使用唯一的 `request_id`，回复原样带回，避免同轮多次委派相互混淆。

## Worker 返回报告

```yaml
task_id: "<任务ID>"
round_id: "<轮次ID>"
request_id: "<本次委派ID>"
worker: "<AC 或 MODEL>"
status: "<READY / NEED_INFO / NO_VALID_CANDIDATE>"
target_model_id: "<本次受派模型 ID>"
target_model_fingerprint: "<受派模型文件清单指纹>"
target_ac_id: "<受派 AC ID>"
target_ac_fingerprint: null
baseline_review:               # 非基线任务可填 null
  model_risks: null           # MODEL 逐项写模块、位置、行为、重算风险及依据
  ac_coverage: null           # AC 逐项写层号、模块、是否被覆盖、安全处置及依据
  exclusion_manifest: null    # 与任务中的排除清单同结构
  unresolved: []
observations:
  - statement: "<已确认事实>"
    evidence: "<源码位置、文档或协调者提供的run ID>"
constraints: []
candidates:
  - id: "<例如 AC-001-v1 或 MODEL-001-v1>"
    kind: "<AC 或 MODEL>"
    parent_candidate_ids: []
    based_on_model_id: "<所依据模型版本>"
    based_on_model_fingerprint: "<模型文件清单的内容指纹>"
    based_on_ac_id: "<分析时采用的配置ID>"
    based_on_ac_fingerprint: null
    candidate_fingerprint: null  # 新模型文件集合或 AC 子树的指纹
    source_run_ids: []         # 引用既有实验；不是本候选的实测成绩
    change: "<具体变更>"
    artifacts:
      - path: "<可执行候选文件、配置片段或diff路径>"
        content_hash: "<内容指纹>"
        purpose: "<文件作用>"
    preparation_status: "<PROPOSED / PREPARED>"
    training_status: UNTESTED
    expected_effect:
      step_time: "<方向/依据/不确定性，未知可写unknown>"
      peak_device_memory: "<预期变化>"
      host_memory_and_transfer: "<对swap资源的影响>"
    evidence: []
    interaction_effects:
      module_or_operator_mapping_changes: []
      recompute_boundary_changes: []
      activation_lifetime_and_layout_changes: []
      potentially_unsafe_recompute_regions: []
      rng_state_aliasing_or_gradient_risks: []
    compatibility:
      reviewed_model_ids: []
      reviewed_ac_ids: []
      required_conditions: []
      incompatible_with: []
      needs_review: []
    static_checks:
      status: "<PASS / FAIL / NOT_RUN / INCONCLUSIVE>"
      evidence: []
    correctness_plan: "<供协调者执行的检查材料、参考标准及适用范围>"
    risk: "<LOW / MEDIUM / HIGH>"
    requires_training_validation: true
rejected_candidates: []
information_needed: []
questions_for_other_worker: []
recommended_next: []
```

- `READY` 只表示完成本轮请求。纯分析或复核可返回 `candidates: []`，基线风险和覆盖情况单独填
  `baseline_review`。MODEL 负责风险项，AC 负责逐项覆盖及排除清单，两者都记录未决项。
  准备基线时 AC 还须提交标识为 `A_base` 的完整配置及相对 `A_orig` 的差异。只有两侧审查均完成、
  `unresolved` 均为空且 AC 已 `PREPARED`，协调者才可冻结基线并回填指纹和排除清单。
- `NEED_INFO` 列出影响、缺失证据及建议核实方式。协调者先查本地和另一方材料，剩余关键歧义再询问用户。
  `NO_VALID_CANDIDATE` 必须写明已评估方向与排除依据，不能用来代替信息不足或表示另一方向也无解。
- 只有建议时填 `PROPOSED`。实际文件、指纹、差异及必要静态检查齐全并通过才填 `PREPARED`。
  即便已准备完毕，每个新版本仍是 `UNTESTED`，已有运行仅通过 `source_run_ids` 引用。
  能否运行取决于协调者对精确组合的审核。

Worker 1 准备配置时的 `artifacts` 必须包含可完整替换 `activation_checkpoint` 的片段和相对于基准/父候选的差异，说明各规则的预期匹配及运行时核对方法。
Worker 2 准备候选时的 `artifacts` 必须包含实际模型文件集合、diff、加载说明和必要验证材料；仅交 patch 而未准备可加载文件不算 `PREPARED`。
不确定的交互影响写 `unknown` 并列入 `needs_review`，不能用空清单表达未知。

## 组合登记

```yaml
pair_id: "<唯一组合ID>"
model_id: "<M0 或模型候选ID>"
model_fingerprint: "<模型文件集合指纹>"
ac_id: "<A_base 或 AC 候选ID>"
ac_fingerprint: "<有效 AC 指纹>"
assembled_yaml_fingerprint: "<装配后完整 YAML 指纹>"
load_entry: "<入口、工作目录与应加载文件>"
measurement_protocol_id: "<冻结协议ID>"
compatibility_status: "<NEEDS_REVIEW / REJECTED / STATIC_READY / RUNTIME_VALIDATED>"
compatibility_evidence: []
experiment_hypothesis: "<预期收益或要验证的假设>"
correctness_plan: "<参考、指标、容限、覆盖范围及验证方式>"
run_ids: []
valid_performance_run_ids: []
mean_step_time: null
step_time_unit: null
baseline_reduction_percent: null
```

组合由协调者登记，Worker 的 `READY` 和 `PREPARED` 不能代替组合审核。
同一模型内容、有效 AC、加载语义和测量条件按一个组合去重。同 ID 不同内容时拒绝启动。
产物登记后不可原地改写，修订使用新版本与目录。复验关联原组合并分配新 run ID。

## 训练结果与反馈

```yaml
run_id: "<唯一运行ID>"
pair_id: "<精确组合ID>"
purpose: "<BASELINE / EXPERIMENT / REPEAT / CORRECTNESS / PROFILE / PACKAGE_VALIDATION>"
checks_correctness: false
measures_performance: false
model_id: "<M0或候选ID>"
ac_id: "<A_base或候选ID>"
artifact_fingerprints: "<模型集合、AC、有效YAML的内容指纹>"
measurement_protocol_id: "<冻结协议ID>"
executor: "<实际执行器>"
launch_command_and_workdir: "<实际命令与工作目录>"
launch_category: "<BASELINE 或 CANDIDATE>"
launch_index_within_category: 1
executor_job_id: null
events: []                    # 依次记录时间、状态、作业标识和计数变化
budget_before_launch:
  candidate_training_budget_max: 20
  candidate_training_launches_used: 0
  candidate_training_launches_remaining: 20
  baseline_training_launch_attempts: 1
budget_after_launch:
  candidate_training_budget_max: 20
  candidate_training_launches_used: 1
  candidate_training_launches_remaining: 19
baseline_training_launch_attempts: 1  # 启动后的基线尝试总数
status: "<RESERVED / RUNNING / UNKNOWN / CANCELLED_BEFORE_SUBMISSION / VALID / COMPLETED / OOM / LAUNCH_FAILED / RUN_ERROR / INVALID_MEASUREMENT / CORRECTNESS_FAILED / STOPPED>"
warmup_steps_excluded: 2  # 默认排除前 2 步；用户可指定其他值
measured_steps: null
mean_step_time: null
step_time_unit: null
step_time_samples_or_log: null
variability: null
peak_device_memory: null
peak_host_memory: null
correctness:
  reference: null
  evidence_run_ids: []
  status: "<PASS / FAIL / NOT_RUN / INCONCLUSIVE>"
  evidence: []
effective_model_and_ac_evidence: []
baseline_run_ids_used: []
baseline_reduction_percent: null
failure_stage_and_reason: null
device_contention: null      # confirmed / suspected / not_observed，未检查填 null
device_evidence: null        # 占用时间线、rank 与设备映射、显存及失败日志
retry_of_run_id: null        # 新运行指向受干扰的原运行
retry_pending: false         # 原运行待重试时为 true，提交后通过 events 关联新 run_id
next_questions_for_workers: []
```

- `purpose` 记录主要目的。发起前用 `checks_correctness` 和 `measures_performance` 标记本次是否验证和正式计时，允许同时为真。
  若本次只计时，`correctness` 引用适用的既有检查结论和证据，不能凭先前的静态审查填写 `PASS`。
  `launch_category` 按组合判定，与目的分开。示例计数表示已有一次基线尝试后启动首个候选。
- `RESERVED` 表示启动前已记账，确认运行后标 `RUNNING`。状态不明标 `UNKNOWN` 并核对，
  这三种状态均不能作为终态参加排名。确认未发出且撤销预占才标 `CANCELLED_BEFORE_SUBMISSION`。保留状态变迁，不能用重试结果覆盖失败记录。
- `VALID` 仅用于完成冻结测量且必要正确性已通过、实际加载与配置生效证据完整的运行。
  单独验证、诊断或待补验证证据的作业正常结束时用 `COMPLETED`，分别记录正确性结论与原始样本。
  待补证时正确性为 `NOT_RUN` 或 `INCONCLUSIVE`，不得参与排名。证据齐全后追加状态更新，
  满足有效性条件的正式测量可转为 `VALID`，无需仅为更新状态重新启动。
  必要正确性明确失败用 `CORRECTNESS_FAILED`，正式测量不完整或结束任务时仍缺失必要证据用 `INVALID_MEASUREMENT`。
  单独验证正常结束但无结论时用 `COMPLETED` 并标 `INCONCLUSIVE`。
  OOM、启动失败、运行错误或提前停止按事实填写，另记正确性状态、失败阶段和证据。
- 无有效测量时均值填 `null`，保留已采原始数据，不填 0 或用残缺窗口推算。运行记录的降幅关联当时的有效基线 run ID。
  最终按组合汇总有效运行，使用包含基线复验的均值重新计算降幅。没有有效基线时降幅填 `null`。
- 反馈须携带精确身份、失败阶段、日志依据、设备干扰证据、重试进度和实际余额。恢复任务时先查待重试项及关联作业。
  两个 Worker 可提出修订和后续问题，不修改历史记录。

## 设计核对场景

| 场景 | 协调者应如何处理 |
| --- | --- |
| MODEL 没有优化想法，确认存在不安全的路由模块 | 仍收取风险清单并转交 AC，静态核对排除规则后冻结，首次运行确认实际生效。 |
| 首次基线计时完成，参考检查尚未完成 | 保留原始样本并标待验证，按规则记账补齐检查，通过后才进行正式候选比较。 |
| 基线在独占条件下持续 OOM，冻结条件不变且无重试依据 | 不启动正式候选比较。单独记录基线尝试，标 `INCOMPLETE`，降幅为 `null`。 |
| 首测或复验因外部作业占用显存而 OOM，额度充足 | 保留原记录和已有有效成绩，等全部目标卡空闲后用新 run ID 重试原组合，再决定是否调整搜索范围。 |
| 模型融合使原 AC 目标消失 | 组合回到 `NEEDS_REVIEW`，AC 重新核对。若需改配置，按新联合组合登记。 |
| 两个单侧均更慢，但模型省下显存且预算可用 | 评估更少重算的联合组合。未测时记录具体原因，不能仅凭单侧变慢停止。 |
| 一次候选启动同时满足动态正确性和计时要求 | 两项证据关联同一 run ID，扣一次。只有正确性通过而无完整计时时不参与排名。 |
| 最后一次候选因并发 OOM | 如实计数，列为待重试并报告所需额度。不得借用基线额度，也不得把该组合判为显存不可行。 |
| 恢复时发现已预占、无法确认是否启动的作业 | 保留占用，核对日志与作业状态，不重复发起。 |
| 最低均值略低但复验仍无法与基线区分 | 分列观测最低组合和保留的基线，交付状态为 `BASELINE_RETAINED`，交付降幅为 0%。 |
| 两个候选都明确快于基线且均值接近 | 选择未舍入均值更低者，不以改动较少为由改选较慢者。 |
| 打包时需要修改 YAML 的 `model._target_` | 先找保持原入口的隔离加载方式。如确需越界，说明限制并询问用户，不能沿用旧成绩宣称已验收。 |
