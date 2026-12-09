# 通用 Trainer 监控指标诊断说明

适用范围：通用 Trainer，不涉及 RL。本文是 agent 的排查入口：先按训练顺序确认基线，再选择异常分块执行。
开关、字段和源码入口按需查 [配置与字段速查](trainer_monitor_usage.md)。
开始诊断前核对运行 revision、实际输出字段和能力报告；未启用或不支持的采集项缺失，不自动判为训练故障。
已有日志先离线分析；需要补跑时保持用户的模型、数据、精度和拓扑，只改变相关采集项。
本次结论必须引用当前证据的文件、行号及 rank/step，历史验证数字不能替代本次证据。

## 一、先按训练顺序建立 baseline

已有同版本、同配方且输入可复现的成功运行时，核对并复用，不必为诊断重新跑一遍。
没有基线时先使用目标训练配方和最少必要输出；额外 recorder 按当前阶段的问题开启，
不以“监控全开”作为跑通前提。基线用于后续对照，不等于完整精度或性能验收。

| 顺序 | 先确认什么 | 保留什么证据；失败时往哪里查 |
| --- | --- | --- |
| 1. 启动与构建 | 进程到齐，通信组、模型/权重、tokenizer、dataset/loader 构建完成 | revision、依赖、完整配方、模型/数据版本及各 rank 启动日志；按实际阶段顺序查看 timing，卡住时查各 rank 调用栈 |
| 2. 取数与输入 | batch 可复现，模板、input/label、shift、mask 和 packing 与训练目标一致，有效监督量合理 | 数据游标或输入身份、形状、token 数；需要时开启 datasets，先看检查覆盖再看失败数 |
| 3. 前向与路由 | forward 完成、输出形状符合目标；MoE 路由计数与 top-k/输入域一致 | forward 日志；怀疑 EP 时采集对应层 assignment，不把不同 rank 的局部分布要求成相同 |
| 4. Loss 与累积 | local micro loss 有效，按有效 token 加权得到 step loss，全局规约口径一致 | local_micro_loss/local_step_loss 与全局 loss；零监督 micro 不强行产生有效 loss |
| 5. Backward 与梯度 | backward 和梯度通信完成，参与训练的参数有预期梯度，裁剪正常 | 全局 norm、必要时每 rank、每参数的规约前 micro norm mean/max；与裁剪前全局 norm 区分 |
| 6. Optimizer 与调度 | 更新和 scheduler 完成，step/lr 推进，训练可持续进入后续 step | 连续 step 的 loss/norm/lr；Muon 更新有疑点时再采集 NS norm |
| 7. 保存、恢复与退出 | 按配方验证保存；需要续训时恢复后能继续推进，输出正常关闭 | 保存/恢复状态、step/累计量和数据游标；不含续训的基线注明该项未验证 |

**基线成立的最低条件：** 各 rank 连续完成多个 optimizer step，复验窗口覆盖原异常发生的位置，
无未解释的数值异常、失败或挂起，关键输入和监督量已核对，保留配置、日志和退出状态。
不能只凭第一步成功或进程退出码为 0 判定通过；也不要求短窗口 loss 单调下降。
恢复发生在启动路径时，在第一步取数前核对恢复状态；表中第 7 项用于验证保存后的续训闭环。

记录基线的模型规模、并行拓扑、dtype、batch/长度、seed、输入身份、monitor 开关、report_to 与 report_rank。
性能基线另选排除预热、编译和保存步的稳定窗口，保存每步耗时、输入/有效 token、显存峰值；
短跑尚未稳定时先标注“性能基线不足”，不能把启动慢当作稳态性能回退。
独立开关实验应保留首、中、末基线复跑，并把 recorder、标量输出和分布 Table 的成本分开。
某组退出码为 0 只证明训练完成；还需核对实际字段、数量、数值、rank/step 及 SDK 关闭状态。
原始结果尚未取回时标注待核对，不以旧版本样例补作本轮通过证据。

## 二、基于 baseline 分块诊断

未跑通时只处理第一部分最早失败的阶段；已跑通后，对照基线定位新出现的问题。
先排除代码、权重、数据、拓扑和工作量变化，再一次改变一个可疑因素，按同一窗口复验。
以下是排查提示，不是自动告警；按训练顺序列出数值/运行问题，最后分析性能。

- 对齐 run、optimizer step、micro-step、rank、PP stage、module、采样窗口和实际输入；不同数据的 rank loss 可以不同。
- 区分 input/有效监督 token、local/global、裁剪前/后、规约前/后；不同口径不能直接比较。
- 无 loss 的 PP stage、未持有的 expert/module 标为不适用；未采样或缺失不能当成零。
- 先查 unavailable、采集覆盖和 SDK 告警；单次尖峰只是线索。monitor 没有通用 NaN/Inf 强制检查。

### 先确认记录是否可用

查看启动器保存的各 rank stdout/stderr，按 `training metrics: step=N rank=R` 对齐。
每个 rank 的本地指标都写日志；W&B/TensorBoard 只写 `monitor.report_rank`（默认最后一个 rank）
持有的数据，不自动汇聚其他 rank 的局部值。需要补采时缩短对应 `sampler_steps`，local loss/norm
则跟随 `training.logging_steps`；不用同时开启所有 recorder。

| 看到的现象 | agent 执行动作与判别 |
| --- | --- |
| local loss/norm 或 EP 缺失 | 检查开关、采样步、参数正则、该 PP stage 持有的参数/loss；搜索 `unavailable/`，核对是否 compiled 路径 |
| 某 rank 本地有记录而远端没有 | 先核对 report_rank；其他 rank 的局部指标仅在其日志中，不据此认定上传失败 |
| 写入 rank 的日志有值而远端缺图 | 查 SDK 初始化/写入告警、online/offline、run 身份和 SDK 日志；对比同 step、同参数与同 rank 的字段 |

### 按 step 提取各 rank 的证据

```bash
rg -n 'Training:|training metrics:|timing:|Traceback|Error|unavailable/' /path/to/rank_logs
rg -n 'training metrics: step=120 rank=' /path/to/rank_logs
rg -n 'local_grad_norm=|local_micro_loss/|moe/' /path/to/rank_logs
```

保留原文件路径、行号和 rank/step。
长度直方图、Top-N 与 expert 向量在对应采样步日志中；定位 expert 热点时按向量下标还原 expert ID。
没有 monitor JSONL 文件；原始 batch 不在监控日志中，需要保留可复现的数据游标或输入身份。

### 启动慢或启动卡住

设置 `monitor.enabled: true` 后，启动和持久化计时默认打印；关闭 monitor 时不采集这些耗时。检查 `timing:` 日志的 `rank/step`、`phase`、`duration_seconds` 和 `outcome`。

| 耗时集中在哪里 | agent 执行动作与判别 |
| --- | --- |
| `distributed_init` / `process_groups` | 对照各 rank 的进程启动日志，确认是否全部到齐、world size/rank 与启动配置是否一致；仍卡住时获取各 rank 调用栈，区分 rendezvous 等待和创建子组等待 |
| `pretrained_weights_load` / `model_build` | 先核对权重路径、分片数量和缓存状态；权重加载慢就检查存储读取，加载正常而构建慢则沿模型构建/并行包装阶段继续查。外层耗时包含内层，不能相加 |
| `data_build` | 数据准备总耗时，覆盖 tokenizer/processor、数据转换、dataset、collator、dataloader 及后续数据管线初始化。检查资源缓存、文件扫描、索引重建与 loader 初始化；需要细分时单独复现可疑构建函数。此项不统计训练中的逐 batch 数据处理 |

**当前证据边界：** 具名 timer 在 `stop()` 后直接写日志，不进入 W&B/TensorBoard。
尚未完成的区间没有耗时日志；不能把“最后一条已完成阶段”当作当前卡点。
此时需要启动日志、各 rank 调用栈，或针对可疑边界补充进入/退出证据，不能靠增大采样频率解决。

### 数据供应、模板和 packing

开启需要的 `monitor.datasets` 项；查看各 rank 的 `data/*`。数据等待和传输时长使用 profiler 定位。

| 看到的现象 | agent 执行动作与判别 |
| --- | --- |
| profiler 显示主进程等待取数 | 先检查数据读取、worker 异常/CPU 忙闲及预取状态；用同一批数据单独测读取、transform、collate。主进程等待时间尚不能区分这三者，不要直接调整 worker 数下结论 |
| profiler 显示数据传输变慢 | 检查传输 trace、输入字节量与 batch 形状，再查看传输/广播调用；host 提交时间不能替代设备传输时长 |
| `data/valid_tokens` 突降、`top_tokens` 被特殊 token 占据 | 对照同一步的 `input_lengths`、`supervised_lengths` 与 tokenizer 版本；复现该 batch 并检查 input IDs、shifted labels 和 loss mask。首个渲染模板只帮助确认格式，不能代表异常步样本 |
| `packing_failures` 非空 | `offset_dtype/offset_order/offset_coverage/segment_crosses_row` 对照 `cu_seq_lens` 的类型、顺序、覆盖范围和行边界定位 |

文本标签先在样本内移位、再打包，段尾合法 EOS target 不要求屏蔽。
监控只读取 batch 已有字段，不在 collator 中添加来源元数据。
packing 只检查 `cu_seq_lens` 的整数类型、顺序、覆盖范围和跨行边界。
不检查 position reset、padding target 或 attention kernel。
有现成 token 级 padding mask 时统计填充率；缺少时省略 `padding_fraction`。

先看 `data/packing_checks` 确认实际检查次数，再解释“零失败”；没有检查覆盖不等于通过。
记录目前以 step 聚合数据统计，不保存异常 micro-batch 的原文或完整 tensor；精确定位样本需要可复现的数据游标或另外保留输入身份。

### EP 负载倾斜

启用 `monitor.moe`；需要定位 expert 时再启用 `record_distribution`。
已定位疑似层后，可用 `monitor.moe.layers: [0, 5, 10]` 缩小采集范围；全模型排查时省略该字段。

| 看到的现象 | agent 执行动作与判别 |
| --- | --- |
| `moe/max_vio` 增大 | 查逐层 `moe/<层名>/max_vio` 找到具体 module，再看 `moe/distribution/<层名>` 中热点 expert ID；比较相同输入规模的多个采样步，排除小 batch 的自然波动 |
| 部分 rank 分布不同或 expert 长期为空 | 分开查看 `moe/local_distribution` 的 rank 范围与 `moe/distribution` 的聚合范围；核对输入分片、top-k、全局 expert ID 和副本去重。先确认聚合后是否仍偏斜，再查 router/bias/辅助项配置 |
| `dropped_assignments` 增加 | 核对 attempted/accepted、capacity 和 dispatcher 的 drop 策略；用同一批输入复现路由计数。若 step 同时变慢，再采集通信和 expert kernel 时间，不能由逻辑负载直接判定设备瓶颈 |

### Loss、梯度和优化器异常

先设置 `monitor.enabled: true`，再按需设置 `monitor.local_loss: true`、`monitor.local_grad_norm: true`，采集跟随 `training.logging_steps`；
后者按权重名输出每个参数的 micro norm `mean/max`；也可以设置权重名正则或正则列表缩小范围。
按日志的 `step/rank/参数名` 对齐，micro loss 还需对齐 `micro_N`。这些 norm 在规约前采集，
包含训练原有 loss 权重/缩放；不是累计梯度的 norm，不应与全局 norm 直接比较数值。
先确认参数参与本步且未冻结，避免把无梯度当成梯度消失。

| 看到的现象 | agent 执行动作与判别 |
| --- | --- |
| total/foundation loss 突升 | 先对齐异常步的 lr、有效 token、目标组成，再用 `local_step_loss` 找 rank、`local_micro_loss` 找 micro-step；复现对应输入检查模板、标签和 packing，不能仅凭不同 rank 的 loss 不同判并行错误 |
| micro loss 平稳但 step loss 不符合预期 | 用同一 loss 名称的 micro 原始均值与 token 数复算 `Σ(loss×tokens)/Σtokens`，检查零监督 micro 和 MTP 分支的分母；再对照 trainer 的全局加权，不能拿 micro 的算术平均替代 |
| global grad norm 尖峰或持续触发裁剪 | 联查同一步 loss、有效 token 和 lr；查看 `training/local_grad_norm` 中各参数的 `max` 找尖峰、`mean` 看整体水平，再用同输入复现定位异常 micro。核对参数形状、数据分片和 loss 缩放后才比较各 rank；TP/EP 持有的参数域可能不同 |
| Muon 更新异常但 loss/梯度暂未异常 | 开启 `optimizer.ns_norm`，按日志的 matrix owners、transform/call 对齐 `ns_norm`，核对矩阵形状、NS 参数及更新缩放；必要时对可疑矩阵离线复算。这个值取自 NS 后、缩放前，不能直接当成实际参数更新量 |

### 权重保存、checkpoint 与续训

| 看到的现象 | agent 执行动作与判别 |
| --- | --- |
| 保存步暂停明显 | 查看唯一的 `checkpoint_save` 总耗时，覆盖本次 callback 的状态收集、DCP 保存、可选 HF 导出及清理；核对保存大小、路径和保存配置，并对照各 rank，不能把包含通信与等待的总时间全部归因于本地写盘 |
| 异步提交快但后续等待长 | 仅异步 DCP 时，`checkpoint_save` 计到提交返回，不代表后台落盘完成；同时保存 HF 时包含原流程对 DCP 的等待及 HF 导出。检查保存后端日志、异常、空间和 I/O；监控不为计时新增等待，也不单独记录 persist/wait 耗时 |
| resume 后 step/累计量异常 | 核对实际加载的 checkpoint、是否恢复 train state、dataloader 游标和 monitor extra state；旧 checkpoint 未保存的累计计数无法靠监控补回，不应直接判为重复消费 |

### Step 变慢与实际每卡 TFLOP/s 下降

先比较相同模型、并行配置和输入几何的稳定窗口，排除预热和保存步。

| 看到的现象 | agent 执行动作与判别 |
| --- | --- |
| tokens/s 下降 | 对照 step_time、输入/有效 token 及长度分布；数据等待增大时转到数据分块，否则用短窗口 profiler 比较 forward/backward、梯度通信和 optimizer；监控不再插入 step 内细粒度计时 |
| 实际每卡 TFLOP/s 下降或缺失 | 先核对 `monitor.log_tflops`，再查 `performance/flops_complete`、`performance/flops_missing_blocks`、运行源码版本、设备数和输入长度平方和；同工作量下联查 step 耗时，缺块时先补模型适配 |
| 开监控后才变慢或显存升高 | 固定同一负载，先比较 monitor 关闭与开启，再分别启用可疑 recorder/输出目标；记录稳定窗口耗时、设备峰值。参数 hook 的 norm 计算、step 末同步 D2H 与 SDK 调用都需要实测成本 |

host 阶段可以嵌套，不能相加当作设备时间；host 时间正常也不能排除异步 kernel 或通信变慢。
`performance/step_time` 在 meter 的 step-end 入口结束计时，不包含其后指标处理和日志写入。
排查输出开销时，同时比较完整训练循环的墙钟时间；已有日志可用相邻进度行间隔辅助观察，
但它包含前一条进度行之后的工作，且不包含最后一次退出排空，不能直接替代精确的整步计时。
现有显存值是累计峰值，不随释放下降；判断持续增长需要额外的时间序列或 memory profiler 证据。

### 输出定位结论

每个相关分块写清：**观察到什么 → 优先检查方向 → 具体动作 → 用什么结果区分原因 → 当前缺少什么证据**。
只展示与本次现象有关的分块，没有证据时明确哪些内容是待验证假设。

回复保留以下内容即可：

| 内容 | 应提供的证据 |
| --- | --- |
| 最早异常阶段 | 当前运行的日志路径、行号和 rank/step；异常指标的实际值 |
| 已排除 / 待验证原因 | 用何种对照区分数据变化、训练异常和采集/输出异常；缺少什么证据 |
| 下一步动作 | 具体配置差异、可疑 batch/层/参数、需要读取的源码函数或 trace 区间 |
| 复验结果 | 同输入、同窗口前后差异；哪些现象消失，哪些仍存在 |
