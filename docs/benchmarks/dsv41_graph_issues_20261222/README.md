# DSV4.1 整图编译新增问题与验证记录

2026-12-22 复核，基准为 `compile_refactor` 的 [`b3409bfb`](https://github.com/honghaowang25/hyper-parallel/commit/b3409bfbb638e7ab807864b0f34c64f1be5ea80a)。本表仅列对话中新发现的问题及直接对照。当前状态按提交代码、工作区改动和历史实测分别判定。CP 专项本轮跳过，原记录折叠保留。

**已修复**　SHAPE-1、SHAPE-2、MOE-1 及 PREC-1 的 Q076 路径。SHAPE-6 的正常路径在提交版已覆盖。SHAPE-5、SHAPE-7 的联动标记仍在未提交的工作区中。

**仍能复现**　跨查询分块数（SHAPE-3）及从空压缩键库切换到多块（CHECK-1）。SHAPE-4 需规范裁剪布局，GRAD-1 尚需多卡对照。

[本次 CPU 复核](./验证材料/当前代码复核.md) · [PREC-1 触发条件与算子对照](./验证材料/PREC-1.md) · [逐例 CSV](./DSV4.1整图编译案例明细.csv) · [原始摘要与版本索引](./验证材料/failure-inventory.json) · [复现方法及版本说明](./scripts/README.md) · [逐卡精度汇总](./验证材料/精度对照.md)

## 本轮核对范围

主表核对 10 项，另核对 6 项配置、环境及边界问题。共做 18 项 CPU 检查，12 项通过，另有 3 种场景在两个版本上都触发了回放约束。未重跑 NPU 多卡训练。各行的验收材料保留当时的执行结果，不能把每个历史失败都视为当前仍未解决。

<details>
<summary>历史归档统计及口径（含 CP）</summary>

| 统计口径 | OOM | 其他失败 | 合计 |
| --- | ---: | ---: | ---: |
| NPU 图侧代表失败运行（主） | 0 | 6 | 6 |
| 同类失败变体（补） | 0 | 3 | 3 |
| 已分类的图侧失败运行 | **0** | **9** | **9** |

**读表口径**　历史主表共 12 项，其中 2 项 CP 已折叠。括号为该项代表记录＋补充记录。上方统计仅计 NPU 图侧执行中止，包含比对脚本主动中止的 CP-INIT。CPU 单层负对照、两端跑完的精度差异、仅 Eager 失败和 HCCL 初始化故障均不计入该数字。一个问题可有多份运行记录。

**证据范围**　共 57 条记录。38 条 NPU 记录含当次生效 YAML 和脱敏日志节选，另有 19 条 CPU 单层实验用脚本参数还原的 YAML 和同进程联合日志。日志链接定位到首个异常或最后完成步。`Lxxxxx` 为原日志行号。脚本、模型版本和非 YAML 输入变化见复现说明。

</details>

## 新发现的问题

### 动态 Shape、DSA 和输入布局

| 编号 | 当前状态 | 问题（主＋补） | 代表配置 | 原始报错与定位 | 解决方式与适用条件 | 专项验收 |
| --- | --- | --- | --- | --- | --- | --- |
| SHAPE-1 | **已修复** | **在分块内保留符号长度**（1＋0） | 2 卡 FSDP，Indexed，128→96→112，全动态，连续布局 | Graph 1/3。Indexer 用 Python `range` 消费符号长度，生成 `Eq(s20, 128)`，96 被回放检查拒绝。 | Indexer、KL 和候选池统一使用 `query_chunks`，按块判断并保留符号尾长。适用于分块数不变的序列。<br>[分块实现](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/components/ops/impl/dsa/_utils.py#L37-L44) · [Indexer](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/components/ops/impl/dsa/indexer.py#L277-L281) · [同为两块](./验证材料/cpu-check.jsonl#L4) | Eager 3/3，原图 1/3，修复后 3/3。CPU 同档回放通过。<br>`S01` [Graph 配置](./验证材料/直读/S01/allbase/config.yaml) · [Graph 日志](./验证材料/直读/S01/allbase/train.log#L26) · [Eager 配置](./验证材料/直读/S01/eager/config.yaml) · [Eager 日志](./验证材料/直读/S01/eager/train.log#L12)<br>[修复对照](./验证材料/直读/S01/allfinal/config.yaml) · [日志](./验证材料/直读/S01/allfinal/train.log#L20) · [对比](./验证材料/直读/S01/allfinal/precision.json) · [128 等值约束](./验证材料/直读/S01/allbase/train.log#L5) · [单层等值约束](./验证材料/直读/S01/guards.log) |
| SHAPE-2 | **已修复** | **允许长度跨过滑窗宽度**（1＋2） | CPU 单层，KL=0.001，窗口 64，64→80→48→64。补测 Online 和 65→63 | 改完 Query 分块后，Python `min` 仍产生 `s13 <= 64`。第 2 步 Eager 完成，Graph 违反约束。 | 用 `torch.sym_min` 表达窗口宽度，避免首次捕获把长度固定在窗口阈值一侧。<br>[滑窗](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/components/ops/impl/dsa/sparse_attention.py#L418-L426) · [跨窗回放](./验证材料/cpu-check.jsonl#L2) | 历史三组均 4/4。两版 CPU 跨窗回放均通过。<br>`S02` [单层 YAML](./验证材料/直读/S02/before/config.yaml) · [Eager＋Graph 联合日志](./验证材料/直读/S02/before/joint.jsonl#L2)<br>[滑窗约束](./验证材料/直读/S02/guards.log) · [修复对照](./验证材料/直读/S02/after/config.yaml) · [日志](./验证材料/直读/S02/after/joint.jsonl#L4) |
| SHAPE-3 | **仍未支持** | **处理 Query 分块数量变化**（1＋0） | CPU 单层，块长 256，256→272。对照 288→304→512 | 第 2 步 Eager 已完成，Graph 报 `traced shape guards`。循环在捕获时展开，一块变两块会改变图结构。 | Python 循环在捕获时展开，换分块数会改变图结构。可按查询分块数分桶，分别捕获。当前没有自动切换。<br>[分块实现](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/components/ops/impl/dsa/_utils.py#L37-L44) · [跨档与同档](./验证材料/cpu-check.jsonl#L3-L4) | 两版均复现 256→272 失败。同为两块时通过。<br>`S03` [单层 YAML](./验证材料/直读/S03/cross/config.yaml) · [Eager＋Graph 联合日志](./验证材料/直读/S03/cross/joint.jsonl#L2)<br>[两块对照](./验证材料/直读/S03/same/config.yaml) · [日志](./验证材料/直读/S03/same/joint.jsonl#L3) |
| SHAPE-4 | **输入侧规避** | **保持裁剪后输入的连续布局**（1＋0） | 2 卡 FSDP，128→96→112，裁剪后普通 `clone()` | Graph 1/3，日志记录 `stride()[0] == size()[1]` 不满足。单行张量裁剪后首维步长可能仍为 128。 | 裁剪时使用 `clone(memory_format=torch.contiguous_format)`，让单行张量的步长与新长度一致。框架保留布局校验。<br>[裁剪示例](./scripts/observe.py#L186-L198) · [回放检查](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/compile/tracer/dynamic_shapes.py#L235-L245) | 普通裁剪失败。独立连续布局对照 3/3。<br>`S04` [Graph 配置](./验证材料/直读/S04/alldebug/config.yaml) · [Graph 日志](./验证材料/直读/S04/alldebug/train.log#L34) · [Eager 配置](./验证材料/直读/S04/eager/config.yaml) · [Eager 日志](./验证材料/直读/S04/eager/train.log#L12)<br>[失败的步长条件](./验证材料/直读/S04/alldebug/train.log#L13) · [连续布局](./验证材料/直读/S01/allfinal/config.yaml) · [日志](./验证材料/直读/S01/allfinal/train.log#L20) |
| SHAPE-5 | **工作区已实现** | **覆盖序列维联动的模型标签**（1＋0） | 2 卡 FSDP，128→96→112。指定 `input_ids`、`position_ids` 与损失侧 `labels` | Graph 1/3。模型侧 `model_inputs.labels`、`model_inputs.shift_labels` 仍缺少对应动态维度。 | 提交版需补齐模型侧 `labels` 和 `shift_labels` 的第 1 维。工作区 Adapter 由输入序列维联动标记位置和标签，损失侧独立标签仍需声明。<br>[补齐配置](./验证材料/直读/S05/extra/config.yaml) · [工作区标记测试](./验证材料/cpu-check.jsonl#L18-L19) | 手动补齐后 3/3，2,072 项签名一致。工作区标签标记单测通过。<br>`S05` [Graph 配置](./验证材料/直读/S05/graph/config.yaml) · [Graph 日志](./验证材料/直读/S05/graph/train.log#L25) · [Eager 配置](./验证材料/直读/S05/eager/config.yaml) · [Eager 日志](./验证材料/直读/S05/eager/train.log#L12)<br>[补齐两条路径](./验证材料/直读/S05/extra/config.yaml) · [日志](./验证材料/直读/S05/extra/train.log#L26) · [对比](./验证材料/直读/S05/extra/compare.json) · [实验 Adapter](./验证材料/直读/S05/selective/train.log#L26) |
| SHAPE-6 | **提交版已覆盖** | **同时准备压缩块并标记其数量**（1＋1） | CPU 单层，固定长度 64，单文档→边界 15 的两文档，块数 32→31 | 只生成块而不标记，第二步回放受限。省掉块生成又会报边界不对齐。两组均为人为移除能力的负对照。 | Indexed、CP1 且满足 native CSA2 条件时，Adapter 自动准备文档块并登记第 0 维。工作区改为对最终块起点张量调用 `mark_dynamic`。<br>[Adapter](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/models/deepseek_v41/data/processor.py#L683-L701) · [支持条件](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/models/deepseek_v41/data/processor.py#L729-L747) · [32→31→32](./验证材料/cpu-check.jsonl#L5) | 两版正常路径均通过。两项历史失败来自人为去掉块生成或标记。<br>`S06` [单层 YAML](./验证材料/直读/S06/no_mark/config.yaml) · [Eager＋Graph 联合日志](./验证材料/直读/S06/no_mark/joint.jsonl#L3)<br>[省掉块生成](./验证材料/直读/S06/no_geometry/joint.jsonl#L3) · [块标记对照](./验证材料/直读/S06/mark_only/joint.jsonl#L6) |
| SHAPE-7 | **工作区部分覆盖** | **区分文档数量和总序列长度**（1＋4） | CPU 单层，64→80，分别测试只标块、块＋输入、默认块路径、只选输入和静态 | 前四组第 2 步遇到回放约束。静态图还会校验形状和 Python 常量。仅标块数量不能保证所有序列元数据同步变化。 | 工作区选择 `model_inputs.input_ids` 第 1 维时，自动联动逐 token 文档元数据。仅标块数或使用空映射时，仍需额外声明序列维。<br>[工作区选择序列维](./验证材料/cpu-check.jsonl#L20) · [工作区空映射](./验证材料/cpu-check.jsonl#L15) | 工作区只选输入序列维可回放 4 步。无额外标记时，两版空映射均失败。<br>`S06` [单层 YAML](./验证材料/直读/S06/mark_plus_ids/config.yaml) · [Eager＋Graph 联合日志](./验证材料/直读/S06/mark_plus_ids/joint.jsonl#L3)<br>[全动态对照](./验证材料/直读/S06/mark_global/joint.jsonl#L5) · [静态对照](./验证材料/直读/S07/vary_static/joint.jsonl#L2) |

### 混合并行、梯度语义与精度

| 编号 | 当前状态 | 问题（主＋补） | 代表配置 | 原始报错与定位 | 解决方式与适用条件 | 专项验收 |
| --- | --- | --- | --- | --- | --- | --- |
| MOE-1 | **已修复** | **MoE Token Permute 反向接受符号 Token 数**（1＋0） | 4 卡，FSDP2＋TP2/SP＋EP2，Online 128，全动态 | Graph 0/3。`NpuMoeTokenPermuteBackward0` 把符号数量传给需要整数的接口，报 `when unpacking SymInt, expected int`。静态图和空映射均通过。 | Token 数为 `SymInt` 且有张量版反向算子时，改调 `npu_moe_token_permute_grad`，避免 V2 接口要求具体整数。静态路径不变。<br>[反向分派](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/components/ops/impl/moe_token_permute.py#L88-L119) · [CPU 模拟算子](./验证材料/cpu-check.jsonl#L9) | 历史 NPU 修复对照 3/3。提交版 CPU 模拟反向测试通过。<br>`M01` [Graph 配置](./验证材料/直读/M01/all/config.yaml) · [Graph 日志](./验证材料/直读/M01/all/train.log#L9) · [Eager 配置](./验证材料/直读/M01/eager/config.yaml) · [Eager 日志](./验证材料/直读/M01/eager/train.log#L18)<br>[反向栈帧](./验证材料/直读/M01/all/train.log#L10) · [静态](./验证材料/直读/M01/static/train.log#L32) · [空映射](./验证材料/直读/M01/graph/train.log#L34) · [修复对照](./验证材料/直读/M01/allfinal/config.yaml) · [日志](./验证材料/直读/M01/allfinal/train.log#L34) · [对比](./验证材料/直读/M01/allfinal/precision.json) |
| GRAD-1 | **未确认解决** | **区分 Indexer 的零梯度和空梯度**（1＋1） | 2 卡 FSDP，`indexer_loss_coeff=0`，静态及全动态 | 两端 3/3。每 rank 4 个 Indexer 参数在 Eager 为零梯度，图侧为 `None`。两卡三步含裁剪前后共 48 项。 | KL 系数为零时跳过 KL 分支，图侧遇到空梯度仍跳过写回。需在 FSDP 下复验非零衰减和动量，核对实际参数更新，不能直接把空梯度全部补零。<br>[KL 分支](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/components/modules/attention/compressed_sparse_attention2/compressed_sparse_attention2.py#L582-L589) · [梯度写回](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/compile/compiler.py#L2183-L2192) | 历史两端 3/3，零衰减下权重和指标相同。尚无多卡梯度语义已对齐的证据。<br>`K01` [Graph 配置](./验证材料/直读/K01/all/config.yaml) · [Graph 日志](./验证材料/直读/K01/all/train.log#L20) · [Eager 配置](./验证材料/直读/K01/eager/config.yaml) · [Eager 日志](./验证材料/直读/K01/eager/train.log#L12)<br>[零梯度核对](./验证材料/直读/K01/all/precision.json) · [静态对照](./验证材料/直读/K01/static/precision.json) |
| PREC-1 | **已修复（Q076）** | **共享 KV 的显式矩阵乘法产生精度偏差**（1＋1） | 8 卡，FSDP4＋TP2/SP＋EP2，CP1，Indexed 4096，BF16，Muon，压缩率 1 和 2，块数动态 | 图侧显式 `bmm` 时，首步 Loss 和 Grad Norm 相同，但裁剪前已有 572/816 份梯度分片不同。第二步 ΔLoss 约 0.000689，ΔGrad Norm 为 0.03125。 | NPU 参考注意力使用原生 `torch.matmul`，在舍入前累加共享 KV 的梯度。显式批量乘法回退仅用于需要兼容的非 NPU 路径。P076 的独立十步偏差尚未单独归因。<br>[当前注意力实现](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/components/ops/impl/dsa/sparse_attention.py#L473-L481) · [算子消融](./验证材料/PREC-1.md) | Q076 原生算子三步对照，裁剪前后梯度、权重与指标一致。<br>`Q076` [Graph 配置](./验证材料/直读/Q076/graph/config.yaml) · [Graph 日志](./验证材料/直读/Q076/graph/train.log#L6) · [Eager 配置](./验证材料/直读/Q076/eager/config.yaml) · [Eager 日志](./验证材料/直读/Q076/eager/train.log#L6)<br>[触发条件与逐步定位](./验证材料/PREC-1.md) · [三组算子对照](./验证材料/PREC-1-operators.json) · [另一版本 10 步记录](./验证材料/直读/P076/graph/compare.json) |

## 配置问题与待复验

| 编号 | 当前状态 | 用例（主＋补） | 现象及证据 | 解决方式与适用条件 |
| --- | --- | --- | --- | --- |
| SETUP-1 | **需匹配资产** | `F01`（1＋0） | Eager 启动失败，Engram 头维期望 8，实际 32。<br>[Eager 配置](./验证材料/直读/F01/eager/config.yaml) · [日志](./验证材料/直读/F01/eager/train.log#L9) | 让 Engram 资产的 `head_dim` 与裁剪后 `v41_engram_head_dim` 相同。该例需要 8，不能加载头维为 32 的资产。<br>[资产校验](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/models/deepseek_v41/configuration_deepseek_v41.py#L126-L135) |
| SETUP-2 | **需改配置** | `F02`（1＋0） | Eager 启动失败，Online 数据只设置了 `train_iters`。<br>[Eager 配置](./验证材料/直读/F02/eager/config.yaml) · [日志](./验证材料/直读/F02/eager/train.log#L5) | Online 使用 `training.epochs` 和 `training.max_steps`，删除单独的 `train_iters`。本组可用 1 个 epoch、每轮 3 步。<br>[计划校验](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/trainer/base.py#L667-L685) · [Online 示例](./验证材料/直读/M01/eager/config.yaml) |
| SETUP-3 | **融合限制仍在** | `F03`（1＋0） | Eager 启动失败，融合 Indexer KL 拒绝当前头数或 TopK。<br>[Eager 配置](./验证材料/直读/F03/eager/config.yaml) · [日志](./验证材料/直读/F03/eager/train.log#L22) | 裁剪模型可设 `ops.dsa_indexer_kl: native`。若要融合，需同时满足头数、普通 TopK、BF16 和分段等条件。<br>[KL 约束](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/components/ops/impl/dsa/indexer_kl.py#L660-L669) · [原生配置](./验证材料/直读/M01/allfinal/config.yaml#L174-L177) |
| SETUP-4 | **融合限制仍在** | `F04`（1＋0） | Eager 启动失败，Sparse Flash MLA 拒绝当前输入组合。<br>[Eager 配置](./验证材料/直读/F04/eager/config.yaml) · [日志](./验证材料/直读/F04/eager/train.log#L25) | 可设 `ops.deepseek_sparse_attention: native`。融合路径需同时满足头分片、候选池、文档分段、TopK 和输入规格约束。原日志未隔离具体一项。<br>[MLA 约束](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/components/ops/impl/dsa/sparse_attention.py#L517-L528) · [原生配置](./验证材料/直读/M01/allfinal/config.yaml#L174-L177) |
| CHECK-1 | **仍可复现** | `S07/tiny`（1＋0） | CPU 单层，压缩率 8，4→64 时图回放失败。长度固定 4 的控制组通过。<br>[单层 YAML](./验证材料/直读/S07/tiny/config.yaml) · [Eager＋Graph 联合日志](./验证材料/直读/S07/tiny/joint.jsonl#L2) | 压缩率 8 时，长度 4 的键库为空。长度 4→64 的单图切换仍失败。可将短于一块的序列单独分桶。尚未单独隔离所有触发条件。<br>[块起点生成](https://github.com/honghaowang25/hyper-parallel/blob/b3409bfbb638e7ab807864b0f34c64f1be5ea80a/hyper_parallel/components/modules/attention/compressed_sparse_attention2/document_layout.py#L134-L143) · [变长与定长对照](./验证材料/cpu-check.jsonl#L7-L8) |
| ENV-1 | **重试已通过** | `V02`（1＋0） | 4 卡，首次启动报 `hcclCommInitRootInfoConfig`。<br>[Eager 首次日志](./验证材料/直读/V02/first-eager.log) · [Graph 首次日志](./验证材料/直读/V02/graph/train.log#L18) · [重试](./验证材料/直读/V02/replay/config.yaml) · [日志](./验证材料/直读/V02/replay/train.log#L41) · [对比](./验证材料/直读/V02/replay/precision.json) | 同配置换设备重试后训练完成，归为通信初始化故障。没有证据表明由代码修复。<br>[换卡重试对比](./验证材料/直读/V02/replay/precision.json) |

<details>
<summary>CP 历史记录（本轮未核对）</summary>

| 编号 | 历史问题（主＋补） | 代表配置 | 原始报错与定位 | 历史专项验收 |
| --- | --- | --- | --- | --- |
| CP-DYN | **CP 路由兼容符号长度**（1＋2） | 2 卡 CP2，全局 128，分片 2，全动态。另测分片 1 | Graph 0/3，`unhashable type: non-nested SymInt`。绕过路由 LRU 后，构造路由对象时仍会提前计算哈希。 | **Eager 3/3，历史实验版 3/3**。实验版对符号长度绕过缓存并延迟计算哈希。CP 专项修改未进入 CP1 提交。<br>`C01` [Graph 配置](./验证材料/直读/C01/allbase/config.yaml) · [Graph 日志](./验证材料/直读/C01/allbase/train.log#L25) · [Eager 配置](./验证材料/直读/C01/eager/config.yaml) · [Eager 日志](./验证材料/直读/C01/eager/train.log#L12)<br>[仅绕过 LRU](./验证材料/直读/C01/alltest/train.log#L29) · [历史修复](./验证材料/直读/C01/allfinal/config.yaml) · [日志](./验证材料/直读/C01/allfinal/train.log#L20) · [对比](./验证材料/直读/C01/allfinal/precision.json) |
| CP-INIT | **核对 CP 不同分片下的初始参数**（1＋1） | 2 卡 CP2，`dp_shard_size=1`、`edp_shard_size=2`，静态和空映射 | 每 rank 有 60 个初始参数签名不同，观测脚本在更新前报 `Initial weights differ` 并中止。 | **待定位**。Eager 3/3。静态图也有差异，需先检查初始化和分片对应关系。分片 2 的通过记录不能代替该配置。<br>`C02` [Graph 配置](./验证材料/直读/C02/static/config.yaml) · [Graph 日志](./验证材料/直读/C02/static/train.log#L17) · [Eager 配置](./验证材料/直读/C02/eager/config.yaml) · [Eager 日志](./验证材料/直读/C02/eager/train.log#L12)<br>[初始差异](./验证材料/直读/C02/static/precision.json) · [空映射](./验证材料/直读/C02/graph/config.yaml) · [日志](./验证材料/直读/C02/graph/train.log#L18) |

</details>

## 逐例定位

行号对应本目录的 CSV，表头为第 1 行。`eager` 行展示基准步数，CPU 行展示同一步中 Graph 成功回放的次数。精度差异与进程失败分列。完整异常见对应日志。

<details>
<summary>精度问题复核（4 条）</summary>

| 归类 | CSV 行和用例 | 运行配置 | 图侧步数 / 首个报错 | 证据 |
| --- | --- | --- | --- | --- |
| PREC-1 | 002 `P076/eager`（基准） | 8 卡 FSDP4/TP2/SP/EP2/CP1 · Indexed 4096 | 10/10 · 完成 | [配置](./验证材料/直读/P076/eager/config.yaml) · [日志](./验证材料/直读/P076/eager/train.log#L20) |
| PREC-1 | 003 `P076/graph`（补） | 8 卡 FSDP4/TP2/SP/EP2/CP1 · Indexed 4096 · 指定路径 | 10/10 · 有差异 | [配置](./验证材料/直读/P076/graph/config.yaml) · [日志](./验证材料/直读/P076/graph/train.log#L20) · [逐卡对比](./验证材料/直读/P076/graph/compare.json) · [Eager 配置](./验证材料/直读/P076/eager/config.yaml) · [Eager 日志](./验证材料/直读/P076/eager/train.log#L20) |
| PREC-1 | 004 `Q076/eager`（基准） | 8 卡 FSDP4/TP2/SP/EP2/CP1 · Indexed 4096 | 3/3 · 完成 | [配置](./验证材料/直读/Q076/eager/config.yaml) · [日志](./验证材料/直读/Q076/eager/train.log#L6) |
| PREC-1 | 005 `Q076/graph`（主） | 8 卡 FSDP4/TP2/SP/EP2/CP1 · Indexed 4096 · 指定路径 | 3/3 · 有差异 | [配置](./验证材料/直读/Q076/graph/config.yaml) · [日志](./验证材料/直读/Q076/graph/train.log#L6) · [逐卡对比](./验证材料/直读/Q076/graph/compare.json) · [Eager 配置](./验证材料/直读/Q076/eager/config.yaml) · [Eager 日志](./验证材料/直读/Q076/eager/train.log#L6) |

</details>

<details>
<summary>多卡动态输入及并行对照（31 条）</summary>

| 归类 | CSV 行和用例 | 运行配置 | 图侧步数 / 首个报错 | 证据 |
| --- | --- | --- | --- | --- |
| SHAPE-1 | 006 `S01/eager`（基准） | 2 卡 FSDP2/TP1/EP1/CP1 · Indexed 128→96→112 | 3/3 · 完成 | [配置](./验证材料/直读/S01/eager/config.yaml) · [日志](./验证材料/直读/S01/eager/train.log#L12) |
| SHAPE-1 | 007 `S01/allbase`（主） | 2 卡 FSDP2/TP1/EP1/CP1 · Indexed 128→96→112 · 全动态 | 1/3 · `ValueError: Graph input shape/stride violates the traced shape guards. Check unmarked static dimensions, related input…` | [配置](./验证材料/直读/S01/allbase/config.yaml) · [日志](./验证材料/直读/S01/allbase/train.log#L26) · [逐卡对比](./验证材料/直读/S01/allbase/compare.json) · [汇总](./验证材料/直读/S01/allbase/precision.json) · [Eager 配置](./验证材料/直读/S01/eager/config.yaml) · [Eager 日志](./验证材料/直读/S01/eager/train.log#L12) |
| SHAPE-1 | 008 `S01/allfinal`（对照） | 2 卡 FSDP2/TP1/EP1/CP1 · Indexed 128→96→112 · 全动态 | 3/3 · 完成 | [配置](./验证材料/直读/S01/allfinal/config.yaml) · [日志](./验证材料/直读/S01/allfinal/train.log#L20) · [逐卡对比](./验证材料/直读/S01/allfinal/compare.json) · [汇总](./验证材料/直读/S01/allfinal/precision.json) · [Eager 配置](./验证材料/直读/S01/eager/config.yaml) · [Eager 日志](./验证材料/直读/S01/eager/train.log#L12) |
| SHAPE-4 | 009 `S04/eager`（基准） | 2 卡 FSDP2/TP1/EP1/CP1 · Indexed 128→96→112 | 3/3 · 完成 | [配置](./验证材料/直读/S04/eager/config.yaml) · [日志](./验证材料/直读/S04/eager/train.log#L12) |
| SHAPE-4 | 010 `S04/alldebug`（主） | 2 卡 FSDP2/TP1/EP1/CP1 · Indexed 128→96→112 · 全动态 | 1/3 · `ValueError: Graph input shape/stride violates the traced shape guards. Check unmarked static dimensions, related input…` | [配置](./验证材料/直读/S04/alldebug/config.yaml) · [日志](./验证材料/直读/S04/alldebug/train.log#L34) · [逐卡对比](./验证材料/直读/S04/alldebug/compare.json) · [Eager 配置](./验证材料/直读/S04/eager/config.yaml) · [Eager 日志](./验证材料/直读/S04/eager/train.log#L12) |
| SHAPE-5 | 011 `S05/eager`（基准） | 2 卡 FSDP2/TP1/EP1/CP1 · Indexed 128→96→112 | 3/3 · 完成 | [配置](./验证材料/直读/S05/eager/config.yaml) · [日志](./验证材料/直读/S05/eager/train.log#L12) |
| SHAPE-5 | 012 `S05/graph`（主） | 2 卡 FSDP2/TP1/EP1/CP1 · Indexed 128→96→112 · 指定路径 | 1/3 · `ValueError: Graph input shape/stride violates the traced shape guards. Check unmarked static dimensions, related input…` | [配置](./验证材料/直读/S05/graph/config.yaml) · [日志](./验证材料/直读/S05/graph/train.log#L25) · [逐卡对比](./验证材料/直读/S05/graph/compare.json) · [Eager 配置](./验证材料/直读/S05/eager/config.yaml) · [Eager 日志](./验证材料/直读/S05/eager/train.log#L12) |
| SHAPE-5 | 013 `S05/extra`（对照） | 2 卡 FSDP2/TP1/EP1/CP1 · Indexed 128→96→112 · 指定路径 | 3/3 · 完成 | [配置](./验证材料/直读/S05/extra/config.yaml) · [日志](./验证材料/直读/S05/extra/train.log#L26) · [逐卡对比](./验证材料/直读/S05/extra/compare.json) · [Eager 配置](./验证材料/直读/S05/eager/config.yaml) · [Eager 日志](./验证材料/直读/S05/eager/train.log#L12) |
| SHAPE-5 | 014 `S05/selective`（对照） | 2 卡 FSDP2/TP1/EP1/CP1 · Indexed 128→96→112 · 指定路径 | 3/3 · 完成 | [配置](./验证材料/直读/S05/selective/config.yaml) · [日志](./验证材料/直读/S05/selective/train.log#L26) · [逐卡对比](./验证材料/直读/S05/selective/compare.json) · [Eager 配置](./验证材料/直读/S05/eager/config.yaml) · [Eager 日志](./验证材料/直读/S05/eager/train.log#L12) |
| MOE-1 | 015 `M01/eager`（基准） | 4 卡 FSDP2/TP2/SP/EP2/CP1 · Online 128 | 3/3 · 完成 | [配置](./验证材料/直读/M01/eager/config.yaml) · [日志](./验证材料/直读/M01/eager/train.log#L18) |
| MOE-1 | 016 `M01/all`（主） | 4 卡 FSDP2/TP2/SP/EP2/CP1 · Online 128 · 全动态 | 0/3 · `RuntimeError: when unpacking SymInt, expected int but got ((s37 + 1)//2)` | [配置](./验证材料/直读/M01/all/config.yaml) · [日志](./验证材料/直读/M01/all/train.log#L9) · [逐卡对比](./验证材料/直读/M01/all/compare.json) · [汇总](./验证材料/直读/M01/all/precision.json) · [Eager 配置](./验证材料/直读/M01/eager/config.yaml) · [Eager 日志](./验证材料/直读/M01/eager/train.log#L18) |
| MOE-1 | 017 `M01/static`（对照） | 4 卡 FSDP2/TP2/SP/EP2/CP1 · Online 128 · 静态 | 3/3 · 完成 | [配置](./验证材料/直读/M01/static/config.yaml) · [日志](./验证材料/直读/M01/static/train.log#L32) · [逐卡对比](./验证材料/直读/M01/static/compare.json) · [汇总](./验证材料/直读/M01/static/precision.json) · [Eager 配置](./验证材料/直读/M01/eager/config.yaml) · [Eager 日志](./验证材料/直读/M01/eager/train.log#L18) |
| MOE-1 | 018 `M01/graph`（对照） | 4 卡 FSDP2/TP2/SP/EP2/CP1 · Online 128 · 空映射 | 3/3 · 完成 | [配置](./验证材料/直读/M01/graph/config.yaml) · [日志](./验证材料/直读/M01/graph/train.log#L34) · [逐卡对比](./验证材料/直读/M01/graph/compare.json) · [汇总](./验证材料/直读/M01/graph/precision.json) · [Eager 配置](./验证材料/直读/M01/eager/config.yaml) · [Eager 日志](./验证材料/直读/M01/eager/train.log#L18) |
| MOE-1 | 019 `M01/allfinal`（对照） | 4 卡 FSDP2/TP2/SP/EP2/CP1 · Online 128 · 全动态 | 3/3 · 完成 | [配置](./验证材料/直读/M01/allfinal/config.yaml) · [日志](./验证材料/直读/M01/allfinal/train.log#L34) · [逐卡对比](./验证材料/直读/M01/allfinal/compare.json) · [汇总](./验证材料/直读/M01/allfinal/precision.json) · [Eager 配置](./验证材料/直读/M01/eager/config.yaml) · [Eager 日志](./验证材料/直读/M01/eager/train.log#L18) |
| CP-DYN | 020 `C01/eager`（基准） | 2 卡 FSDP2/TP1/EP1/CP2 · Indexed 128 | 3/3 · 完成 | [配置](./验证材料/直读/C01/eager/config.yaml) · [日志](./验证材料/直读/C01/eager/train.log#L12) |
| CP-DYN | 021 `C01/allbase`（主） | 2 卡 FSDP2/TP1/EP1/CP2 · Indexed 128 · 全动态 | 0/3 · `TypeError: unhashable type: non-nested SymInt` | [配置](./验证材料/直读/C01/allbase/config.yaml) · [日志](./验证材料/直读/C01/allbase/train.log#L25) · [逐卡对比](./验证材料/直读/C01/allbase/compare.json) · [汇总](./验证材料/直读/C01/allbase/precision.json) · [Eager 配置](./验证材料/直读/C01/eager/config.yaml) · [Eager 日志](./验证材料/直读/C01/eager/train.log#L12) |
| CP-DYN | 022 `C01/alltest`（补） | 2 卡 FSDP2/TP1/EP1/CP2 · Indexed 128 · 全动态 | 0/3 · `TypeError: unhashable type: non-nested SymInt` | [配置](./验证材料/直读/C01/alltest/config.yaml) · [日志](./验证材料/直读/C01/alltest/train.log#L29) · [逐卡对比](./验证材料/直读/C01/alltest/compare.json) · [Eager 配置](./验证材料/直读/C01/eager/config.yaml) · [Eager 日志](./验证材料/直读/C01/eager/train.log#L12) |
| CP-DYN | 023 `C01/static`（对照） | 2 卡 FSDP2/TP1/EP1/CP2 · Indexed 128 · 静态 | 3/3 · 完成 | [配置](./验证材料/直读/C01/static/config.yaml) · [日志](./验证材料/直读/C01/static/train.log#L19) · [逐卡对比](./验证材料/直读/C01/static/compare.json) · [汇总](./验证材料/直读/C01/static/precision.json) · [Eager 配置](./验证材料/直读/C01/eager/config.yaml) · [Eager 日志](./验证材料/直读/C01/eager/train.log#L12) |
| CP-DYN | 024 `C01/graph`（对照） | 2 卡 FSDP2/TP1/EP1/CP2 · Indexed 128 · 空映射 | 3/3 · 完成 | [配置](./验证材料/直读/C01/graph/config.yaml) · [日志](./验证材料/直读/C01/graph/train.log#L20) · [逐卡对比](./验证材料/直读/C01/graph/compare.json) · [汇总](./验证材料/直读/C01/graph/precision.json) · [Eager 配置](./验证材料/直读/C01/eager/config.yaml) · [Eager 日志](./验证材料/直读/C01/eager/train.log#L12) |
| CP-DYN | 025 `C01/allfinal`（对照） | 2 卡 FSDP2/TP1/EP1/CP2 · Indexed 128 · 全动态 | 3/3 · 完成 | [配置](./验证材料/直读/C01/allfinal/config.yaml) · [日志](./验证材料/直读/C01/allfinal/train.log#L20) · [逐卡对比](./验证材料/直读/C01/allfinal/compare.json) · [汇总](./验证材料/直读/C01/allfinal/precision.json) · [Eager 配置](./验证材料/直读/C01/eager/config.yaml) · [Eager 日志](./验证材料/直读/C01/eager/train.log#L12) |
| CP-DYN | 026 `C02/eager`（基准） | 2 卡 FSDP1/TP1/EP1/CP2 · Indexed 128 | 3/3 · 完成 | [配置](./验证材料/直读/C02/eager/config.yaml) · [日志](./验证材料/直读/C02/eager/train.log#L12) |
| CP-INIT | 027 `C02/static`（主） | 2 卡 FSDP1/TP1/EP1/CP2 · Indexed 128 · 静态 | 0/3 · `ValueError: Initial weights differ on rank 0: ['lm_head.weight', 'model.layers.0.attn_hc.fn', 'model.layers.0.ffn_hc.f…` | [配置](./验证材料/直读/C02/static/config.yaml) · [日志](./验证材料/直读/C02/static/train.log#L17) · [逐卡对比](./验证材料/直读/C02/static/compare.json) · [汇总](./验证材料/直读/C02/static/precision.json) · [Eager 配置](./验证材料/直读/C02/eager/config.yaml) · [Eager 日志](./验证材料/直读/C02/eager/train.log#L12) |
| CP-INIT | 028 `C02/graph`（补） | 2 卡 FSDP1/TP1/EP1/CP2 · Indexed 128 · 空映射 | 0/3 · `ValueError: Initial weights differ on rank 0: ['lm_head.weight', 'model.layers.0.attn_hc.fn', 'model.layers.0.ffn_hc.f…` | [配置](./验证材料/直读/C02/graph/config.yaml) · [日志](./验证材料/直读/C02/graph/train.log#L18) · [逐卡对比](./验证材料/直读/C02/graph/compare.json) · [汇总](./验证材料/直读/C02/graph/precision.json) · [Eager 配置](./验证材料/直读/C02/eager/config.yaml) · [Eager 日志](./验证材料/直读/C02/eager/train.log#L12) |
| CP-DYN | 029 `C02/all`（补） | 2 卡 FSDP1/TP1/EP1/CP2 · Indexed 128 · 全动态 | 0/3 · `TypeError: unhashable type: non-nested SymInt` | [配置](./验证材料/直读/C02/all/config.yaml) · [日志](./验证材料/直读/C02/all/train.log#L25) · [逐卡对比](./验证材料/直读/C02/all/compare.json) · [Eager 配置](./验证材料/直读/C02/eager/config.yaml) · [Eager 日志](./验证材料/直读/C02/eager/train.log#L12) |
| GRAD-1 | 030 `K01/eager`（基准） | 2 卡 FSDP2/TP1/EP1/CP1 · Indexed 128 | 3/3 · 完成 | [配置](./验证材料/直读/K01/eager/config.yaml) · [日志](./验证材料/直读/K01/eager/train.log#L12) |
| GRAD-1 | 031 `K01/all`（主） | 2 卡 FSDP2/TP1/EP1/CP1 · Indexed 128 · 全动态 | 3/3 · 有差异 | [配置](./验证材料/直读/K01/all/config.yaml) · [日志](./验证材料/直读/K01/all/train.log#L20) · [逐卡对比](./验证材料/直读/K01/all/compare.json) · [汇总](./验证材料/直读/K01/all/precision.json) · [Eager 配置](./验证材料/直读/K01/eager/config.yaml) · [Eager 日志](./验证材料/直读/K01/eager/train.log#L12) |
| GRAD-1 | 032 `K01/static`（补） | 2 卡 FSDP2/TP1/EP1/CP1 · Indexed 128 · 静态 | 3/3 · 有差异 | [配置](./验证材料/直读/K01/static/config.yaml) · [日志](./验证材料/直读/K01/static/train.log#L20) · [逐卡对比](./验证材料/直读/K01/static/compare.json) · [汇总](./验证材料/直读/K01/static/precision.json) · [Eager 配置](./验证材料/直读/K01/eager/config.yaml) · [Eager 日志](./验证材料/直读/K01/eager/train.log#L12) |
| SETUP-1 | 033 `F01/eager`（主） | 2 卡 FSDP2/TP1/EP1/CP1 · Indexed 128 | 0/3 · `ValueError: Engram assets and text parameter crop use different head dimensions: expected 8, got 32` | [配置](./验证材料/直读/F01/eager/config.yaml) · [日志](./验证材料/直读/F01/eager/train.log#L9) |
| SETUP-2 | 034 `F02/eager`（主） | 4 卡 FSDP2/TP2/SP/EP2/CP1 · Online 128 | 0/3 · `ValueError: Online requires training.epochs and training.max_steps` | [配置](./验证材料/直读/F02/eager/config.yaml) · [日志](./验证材料/直读/F02/eager/train.log#L5) |
| SETUP-3 | 035 `F03/eager`（主） | 2 卡 FSDP2/TP1/EP1/CP1 · Indexed 128 | 0/3 · `ValueError: fused KL requires supported head counts and ordinary TopK512 indices` | [配置](./验证材料/直读/F03/eager/config.yaml) · [日志](./验证材料/直读/F03/eager/train.log#L22) |
| SETUP-4 | 036 `F04/eager`（主） | 4 卡 FSDP2/TP2/SP/EP2/CP1 · Online 128 | 0/3 · `ValueError: Sparse Flash MLA requires supported BF16 NPU inputs, document segments and ordinary TopK` | [配置](./验证材料/直读/F04/eager/config.yaml) · [日志](./验证材料/直读/F04/eager/train.log#L25) |

</details>

<details>
<summary>通信初始化及重试（3 条）</summary>

| 归类 | CSV 行和用例 | 运行配置 | 图侧步数 / 首个报错 | 证据 |
| --- | --- | --- | --- | --- |
| ENV-1 | 037 `V02/eager`（基准） | 4 卡 FSDP2/TP2/SP/EP2/CP1 · Indexed 512→384→448 | 3/3 · 完成 | [配置](./验证材料/直读/V02/eager/config.yaml) · [日志](./验证材料/直读/V02/eager/train.log#L14) |
| ENV-1 | 038 `V02/graph`（主） | 4 卡 FSDP2/TP2/SP/EP2/CP1 · Indexed 512→384→448 · 全动态 | 0/3 · `RuntimeError: create_config:torch_npu/csrc/distributed/HCCLUtils.cpp:140 HCCL function error: hcclCommInitRootInfoConf…` | [配置](./验证材料/直读/V02/graph/config.yaml) · [日志](./验证材料/直读/V02/graph/train.log#L18) · [Eager 配置](./验证材料/直读/V02/eager/config.yaml) · [Eager 日志](./验证材料/直读/V02/eager/train.log#L14) |
| ENV-1 | 039 `V02/replay`（对照） | 4 卡 FSDP2/TP2/SP/EP2/CP1 · Indexed 512→384→448 · 全动态 | 3/3 · 完成 | [配置](./验证材料/直读/V02/replay/config.yaml) · [日志](./验证材料/直读/V02/replay/train.log#L41) · [逐卡对比](./验证材料/直读/V02/replay/compare.json) · [汇总](./验证材料/直读/V02/replay/precision.json) · [Eager 配置](./验证材料/直读/V02/eager/config.yaml) · [Eager 日志](./验证材料/直读/V02/eager/train.log#L14) |

</details>

<details>
<summary>CPU 单层对照（19 条）</summary>

| 归类 | CSV 行和用例 | 运行配置 | 图侧步数 / 首个报错 | 证据 |
| --- | --- | --- | --- | --- |
| SHAPE-2 | 040 `S02/before`（主） | CPU · 单层，all，压缩率 2，64→80→48→64 | 1/4 · `Graph input shape/stride violates the traced shape guards. Check unmarked static dimensions, related input sizes and s…` | [配置](./验证材料/直读/S02/before/config.yaml) · [联合日志](./验证材料/直读/S02/before/joint.jsonl#L2) |
| SHAPE-2 | 041 `S02/padded`（补） | CPU · 单层，all，压缩率 2，64→80→48→64 | 1/4 · `Graph input shape/stride violates the traced shape guards. Check unmarked static dimensions, related input sizes and s…` | [配置](./验证材料/直读/S02/padded/config.yaml) · [联合日志](./验证材料/直读/S02/padded/joint.jsonl#L2) |
| SHAPE-2 | 042 `S02/odd`（补） | CPU · 单层，all，压缩率 2，65→63→64→64 | 1/4 · `Graph input shape/stride violates the traced shape guards. Check unmarked static dimensions, related input sizes and s…` | [配置](./验证材料/直读/S02/odd/config.yaml) · [联合日志](./验证材料/直读/S02/odd/joint.jsonl#L2) |
| SHAPE-2 | 043 `S02/after`（对照） | CPU · 单层，all，压缩率 2，64→80→48→64 | 4/4 · 完成 | [配置](./验证材料/直读/S02/after/config.yaml) · [联合日志](./验证材料/直读/S02/after/joint.jsonl#L4) |
| SHAPE-2 | 044 `S02/after-padded`（对照） | CPU · 单层，all，压缩率 2，64→80→48→64 | 4/4 · 完成 | [配置](./验证材料/直读/S02/after-padded/config.yaml) · [联合日志](./验证材料/直读/S02/after-padded/joint.jsonl#L4) |
| SHAPE-2 | 045 `S02/after-odd`（对照） | CPU · 单层，all，压缩率 2，65→63→64→64 | 4/4 · 完成 | [配置](./验证材料/直读/S02/after-odd/config.yaml) · [联合日志](./验证材料/直读/S02/after-odd/joint.jsonl#L4) |
| SHAPE-3 | 046 `S03/cross`（主） | CPU · 单层，all，压缩率 2，256→272 | 1/2 · `Graph input shape/stride violates the traced shape guards. Check unmarked static dimensions, related input sizes and s…` | [配置](./验证材料/直读/S03/cross/config.yaml) · [联合日志](./验证材料/直读/S03/cross/joint.jsonl#L2) |
| SHAPE-3 | 047 `S03/same`（对照） | CPU · 单层，all，压缩率 2，288→304→512 | 3/3 · 完成 | [配置](./验证材料/直读/S03/same/config.yaml) · [联合日志](./验证材料/直读/S03/same/joint.jsonl#L3) |
| SHAPE-6 | 048 `S06/no_mark`（主） | CPU · 单层，graph，压缩率 2，64→64 | 1/2 · `Graph input shape/stride violates the traced shape guards. Check unmarked static dimensions, related input sizes and s…` | [配置](./验证材料/直读/S06/no_mark/config.yaml) · [联合日志](./验证材料/直读/S06/no_mark/joint.jsonl#L3) |
| SHAPE-6 | 049 `S06/no_geometry`（补） | CPU · 单层，graph，压缩率 2，64→64 | 1/2 · `graph-mode DSA compression requires every packed document boundary to be a multiple of 2 (lcm of compress ratios [2]);…` | [配置](./验证材料/直读/S06/no_geometry/config.yaml) · [联合日志](./验证材料/直读/S06/no_geometry/joint.jsonl#L3) |
| SHAPE-7 | 050 `S06/mark_only_vary`（补） | CPU · 单层，graph，压缩率 2，64→80 | 1/2 · `Graph input shape/stride violates the traced shape guards. Check unmarked static dimensions, related input sizes and s…` | [配置](./验证材料/直读/S06/mark_only_vary/config.yaml) · [联合日志](./验证材料/直读/S06/mark_only_vary/joint.jsonl#L3) |
| SHAPE-7 | 051 `S06/mark_plus_ids`（主） | CPU · 单层，ids，压缩率 2，64→80 | 1/2 · `Graph input shape/stride violates the traced shape guards. Check unmarked static dimensions, related input sizes and s…` | [配置](./验证材料/直读/S06/mark_plus_ids/config.yaml) · [联合日志](./验证材料/直读/S06/mark_plus_ids/joint.jsonl#L3) |
| SHAPE-6 | 052 `S06/baseline`（对照） | CPU · 单层，graph，压缩率 2，64→64→64→64→64 | 5/5 · 完成 | [配置](./验证材料/直读/S06/baseline/config.yaml) · [联合日志](./验证材料/直读/S06/baseline/joint.jsonl#L6) |
| SHAPE-6 | 053 `S06/mark_only`（对照） | CPU · 单层，graph，压缩率 2，64→64→64→64→64 | 5/5 · 完成 | [配置](./验证材料/直读/S06/mark_only/config.yaml) · [联合日志](./验证材料/直读/S06/mark_only/joint.jsonl#L6) |
| SHAPE-7 | 054 `S06/mark_global`（对照） | CPU · 单层，all，压缩率 2，64→80→48→64 | 4/4 · 完成 | [配置](./验证材料/直读/S06/mark_global/config.yaml) · [联合日志](./验证材料/直读/S06/mark_global/joint.jsonl#L5) |
| SHAPE-7 | 055 `S07/vary_ids`（补） | CPU · 单层，ids，压缩率 2，64→80→64 | 1/3 · `Graph input shape/stride violates the traced shape guards. Check unmarked static dimensions, related input sizes and s…` | [配置](./验证材料/直读/S07/vary_ids/config.yaml) · [联合日志](./验证材料/直读/S07/vary_ids/joint.jsonl#L2) |
| SHAPE-7 | 056 `S07/vary_fix`（补） | CPU · 单层，graph，压缩率 2，64→80→64 | 1/3 · `Graph input shape/stride violates the traced shape guards. Check unmarked static dimensions, related input sizes and s…` | [配置](./验证材料/直读/S07/vary_fix/config.yaml) · [联合日志](./验证材料/直读/S07/vary_fix/joint.jsonl#L2) |
| SHAPE-7 | 057 `S07/vary_static`（补） | CPU · 单层，static，压缩率 2，64→80→64 | 1/3 · `Graph input rank, dtype, device, layout, requires_grad, tensor type, tensor flags, shape/stride or Python constant cha…` | [配置](./验证材料/直读/S07/vary_static/config.yaml) · [联合日志](./验证材料/直读/S07/vary_static/joint.jsonl#L2) |
| CHECK-1 | 058 `S07/tiny`（主） | CPU · 单层，all，压缩率 8，4→64→5 | 1/3 · `Graph input shape/stride violates the traced shape guards. Check unmarked static dimensions, related input sizes and s…` | [配置](./验证材料/直读/S07/tiny/config.yaml) · [联合日志](./验证材料/直读/S07/tiny/joint.jsonl#L2) |

</details>
