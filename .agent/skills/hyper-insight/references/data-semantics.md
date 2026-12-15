# 数据口径和证据边界

## 双框架公共口径

框架自动选择和外部证据分级见[设计](dual-framework-design.md)。XY-Train 的 CP 和 EP 可能成员相同却对应两个独立通信器。匹配初始化序号、顺序和调用路径，不按成员去重。通信组、用途、计算阶段分别判定；`parallel/phase_candidates.json` 是序列推断，不是新增实测区间。日志 `peak_bytes` 为截至采集步的分配器累计峰值，按 2 的 30 次方折算 GiB。

## HyperParallel 显式网格

- **Profiling 内**：`profiler_metadata.json` 中训练程序主动写入的 `distributed_args.groups` 并非所有采集都具备。要求成员自含、唯一、顺序一致，与实采参与者及 `rank_size` 核对；PP 两端还核对收发。`default_group` 必须覆盖全局。`TP-EP`、`CP-Shard` 和 `DP-Replica` 各计一次，表示共享成员集合，不是新的独立并行维度。`fully_shard` 调用栈可以确认框架路径，不能仅凭成员区分稠密与专家参数。
- **显式标记**：`demo.step.N` 和 `ProfilerStep#M` 分开记录，不假设固定偏移。`demo.forward.N`、`demo.backward.N` 必须在每卡每步成对连续才可据此填 MBN。微批按 CPU 标记显示，不把空白填为设备计算。SDMA 双端需同组、同 Step、同通信序号、类型及元素数，调度器方向一致且两端分别关联相同微批。连线表示调度关系，不是链路延迟。`recompute_fn` 需位于同线程 `unpack_hook` 和唯一反向微批中；其设备证据另按 flow 保留。`Optimizer.step` 仅提供框架包络。
- **外部依赖**：当前源码规则针对本次 demo 的调用形式。`run.sh` 提供每节点进程数，`train.py` 提供 Schedule1F1B，`network.py` 提供模型版本、EP 交换绑定、checkpoint 参数和每微批批对象，`plan.py` 提供一条打包序列长度。按打包序列数计 MBS，非文档数量。确认一条序列、调度微批数及 DP 后才推导 GBS。普通步耗时取各卡 RESULT 的跨卡最大值，再取中位数；排除采集步及其后一步。不能据此隔离 profiler 开销。
- **缺证据时**：不以模型配置推算显存，不以同组推断唯一用途。通信累加包含重叠，另核对区间并集与 Step 原表。Free 只允许原始值或逐卡裁剪值与 CSV 相差小于半纳秒的舍入差，其他差额保留。

## 输入

支持已导出的Ascend TEXT文件树：每卡目录带profiler_info、profiler_metadata及ASCEND_PROFILER_OUTPUT。功能1以step_trace_time.csv为基础，通信分类和功能2需要trace_view.json与组元数据。算子详情读取kernel_details.csv、communication.json、communication_matrix.json。

原始PROF_、单独DB、非支持的二进制输入不直接伪装成TEXT；需要真实导出或新增适配。缺少某份导出时，相应字段保留未知。输入路径、采集rank及任务规模不能硬编码为开发样例。

配置优先取真实元数据及Megatron训练日志。MBN=GBS/(DP×MBS)，非整数、配置冲突或batch rampup不强行推断。EP不作为world_size的额外乘数；实际采集卡数与总配置卡数分别显示。

总览和时间线共用 `resolve_training`。按实际 rank 和 worker 0 取训练参数，并识别带初始化记录的 DeviceMesh 日志。字段冲突保留未知，world_size 不等于 TP×CP×DP×PP 时停用坐标推断，不改写原文件。`resolve_topology` 在 PP、Stage、micro 划分之前核验组身份。数字别名需要与初始化序列及有序成员吻合；没有完整初始化指纹时，PP 的备用判断同时要求并行配置、有序成员和点对点操作。成员相同不等于通信域相同。

总览 `communication_breakdown.json` 的 `domain` 保留真实域，`category` 用于汇总，`purpose` 单列梯度同步用途。GLOBAL 和扩展域可汇总为其他通信，不视为未识别。两图比较用完整组 ID 及 `domain`，不用图例或用途。传输必须有可配对证据才关联跨卡计算，不能用 micro 顺序补画缺失的边。

## 时间与总览

内部JSON以微秒保存原始精度。TEXT step_trace_time.csv按其已确认格式读取微秒；旧兼容统计CSV可能使用毫秒，不能混用。页面显示默认秒、两位小数，CSV随相应模式/单位导出。

- 端到端=计算+未掩盖通信+Free。
- 总通信=未掩盖通信+掩盖通信；掩盖通信与计算重叠，不能再把全部时间项相加。
- 单Step信息块为实采卡端到端时间最大值，固定秒；不是跨卡求和。
- 图中视窗为实测Step公共时间范围，可能包含Preparing；它与单卡端到端最大值不必相等。
- 百分比的分母为当前行端到端时间；层数、重算、显存不转百分比。
- bubble=PP+Grad AR为用户自定义估算，不等同原工具实测空闲Bubble。有效耗时=端到端−bubble；理论bubble=(PP−1)/(MBN+PP−1)，适用于理想模型。

显存来自采集结束附近日志的max allocated累计峰值，非本Step独立峰值；日志MB口径按已确认的MiB换为GiB。缺少对应日志时保持未知，不用后续迭代峰值顶替。

## 通信域、端点和性能

组ID是通信组主键。DP/EP可成员相同但组ID和语义不同；只凭组大小不能分类。使用元数据语义、明确域映射及有证据的runtime上下文。GLOBAL要求真实world语义与完整成员。用途与通信域分开：只把梯度上下文确认的AllReduce计入Grad AR，不把所有AllReduce或PP日志通信当成梯度同步。

communication.json按rank、Step、完整算子名、持续时间及导出起点唯一关联。Start Timestamp的epoch浮点导出允许最多0.5微秒量化误差；不使用最近时间猜测。原始MB/GB/s标注及原值保留，协议payload_bytes单独作为字节证据。分传输类型显示，不把包含等待的算子时长当作链路传输时间或据此反推带宽。

communication_matrix.json可能只有top/middle/bottom/total汇总。仅在op_name明确、Step相同、组后缀相同的情况下，附加属于该次算子的部分链路；不能把total应用到每次调用。全局/组内rank解释不唯一时保留原始端点及未知全局rank。集合通信不强造一个发送/接收对；PP载荷端点继续使用已确认的协议证据。

“没有非零带宽记录”与文件缺失不同；接收端可能仅记录等待，而载荷证据来自对端。明细同时提供原始链路通信量和载荷字节，避免混为一个数字。

## 设备流、调度和调用栈

计算流选择本卡真实Ascend Hardware主计算stream；Copy含主stream和独立stream上的实际内存操作。Free来自Overlap Analysis原始区间，可能与拷贝重叠；不由图中白色背景推断。多流分行是为显示重叠，不能把各流时长相加解释成端到端。

f/b 灰框按同卡、同 Step、同组、同方向和微批的 PP 端点限界：不早于最后一笔输入接收完成，不晚于首笔输出发送开始。优先以框架作用域内下发、经 torch_to_npu 关联的设备算子首尾显示；缺少完整下发链时只展示框架和收发约束内的主流计算范围，不主张逐算子因果。无合法窗口不绘制。显示跨度不等于纯设备计算量。micro 编号要求调用顺序或显式证据及 MBN 一致性；不完整、交错或未支持的调度保持未知。

逐层 r 使用同一 backward 中的 checkpoint 重执行记录，优先用 flow 确认的设备事件首尾，只有框架证据的段单独注明，不合并不同层。opt 优先取主计算流中真实 Adam 算子的首尾，其次使用优化器作用域关联的设备计算；仅有框架标记时明确标记为 CPU。包络包含内部间隙，不当作纯 Adam 时长。

直接 Python 栈沿原始因果 flow、可靠 connection_id 及线程包含关系建立，到进入 msadapter 前一层为止。PyTorch 计算与通信事件可通过 `torch_to_npu` 的精确端点显示原始框架下发链。下发链独立于 Python 帧。MindSpore TLV 诊断仅覆盖明确支持的 2.10.0 schema。

离线栈序列匹配以每个 Rank 首个有完整正反向边界的 micro 1 建立参考。算子阶段依据原始下发点落入的 CPU 调用范围，算子次序依据设备时间。计算使用内核名称、任务类型和 Block Dim，通信使用集合操作类型、参与卡数、数据类型、数量及算法。按 Rank、Stage、阶段和流类型匹配连续序列，至少需要 5 个算子。序列在参考内须唯一，且与目标已有的直接栈无冲突。结果保留参考事件、参考区间和匹配长度。不同行为分支、输入形状、融合或重计算可能改变序列或同名算子的归属。外部参考只适用于同版本及运行配置，长序列相同也不能证明运行时完整 Python 路径恒等。

## 计算输入输出

字段规则参考msinsight的KernelParse::ParseShapeInfoData：Input/Output Shapes、Data Types、Formats。按同rank精确起点、名称及可用Stream/Task ID唯一关联CSV；持续时间仅允许CSV末位量化误差，最多0.001微秒（1ns）。保存来源CSV行号，I/O描述去重。

导出只包含张量元数据，不包含真实Tensor数值。某个计算事件可以关联到CSV却仍没有shape/dtype字段；这属于采集缺失，不通过Agent恢复。

## 扩展域与共享组

扩展域的构建规则封装在`mindspeed_domains.py`，来源为MindSpeed-MM-XY `megatron/core/parallel_state.py`的RankGenerator及initialize_model_parallel。运行时不导入torch、不读取模型源码。成员、顺序和多组初始化证据一致时才采用构建身份；证据不充分仍保留unresolved，不按编号或组大小单独猜测。TP-Extend-EP与EP是不同语义，不能仅因成员重合合并。

CP=1等情况下多个域可能复用同一物理通信组。`domain_aliases`保留等价域；多域同时选择时只显示/统计一次原始事件。未知通信也纳入统一图，不因无法分类而丢失。

## 带宽显示状态

以原始导出GB/s数值为准，不以算子耗时或协议载荷重算。小于0.01的非零数用三位有效数字，避免显示成0.00；原始零值标注「采集值为0」，该值可能受导出精度或统计口径影响，不代表物理链路带宽为零。已有统计字段但无有效传输及可展示链路样本时标注「未记录有效传输」；这与字段缺失`-`不同，也不证明对端未发送。详情、明细和CSV一致。

## FLOPs与MFU

计算量优先读取有效导出FLOPs，否则仅对有明确shape/dtype和已实现公式的算子推导，记录依据；不支持的算子保持未知。硬件型号/峰值无法确认时不显示推测MFU。

单算子MFU=已知FLOPs/(算子执行秒数×本卡已确认BF16/FP16峰值)。区间MFU=区间内完整计算算子的已知FLOPs之和/(区间秒数×涉及实采卡峰值之和)，不相加算子百分比，不外推未采集卡。区间有未知项或跨边界事件时显示部分下界，不把未知按零宣称完整统计。
