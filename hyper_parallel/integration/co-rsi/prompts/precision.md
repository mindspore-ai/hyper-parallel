## 精度准备输入

任务位于 `$task_file`，证据协议位于 `$evidence_contract`。
当前工作目录是 `precision/`，候选源码在 `source/`。以 `source/.agent/skills/hf-model-integration/SKILL.md` 的 **S0–S3** 为准，同时参考 `hf-model-precision-validation`。先通过当前阶段的 gate，再进入下一阶段。源码、配方和候选运行所需文件写入 `source/`。精度交付写入当前工作目录。保持原始源码目录和模型权重不变。

## 实施与交付

用实测值填写下面的草稿，保存为 `plan.json`。必填数值须替换 `null`。

```json
$plan_draft
```

- **S0 调查与规划**。提交迁移规格，包含结构表、硬件与依赖、并行方案、风险及需升级处理的语义差异。
- **S1 实现**。交付 generic kit 训练配方，只有需要 provider 时才写模型 adapter。运行 released-layout pin，保存实际报告并标注 full-shape 或 names-only 覆盖范围。
- **S2 单节点正确性**。按 checklist §6 在同一进程与原生 HF 做 bitwise forward parity，保存报告及有限、下降的 smoke loss 曲线。
- **S3 分布式等价**。在目标布局保存结构化 loss、梯度范数和全局输入哈希。用 generic kit 的 `judge_equivalence.py` 判定重计算开关、确定性复跑和跨布局比较，保存等价矩阵，注明跨布局首次分歧及增长。

在当前工作目录提交 `adapter.py`、`plan.json` 和 `stages.json`，将各阶段报告和原始证据写入 `evidence/`。清单以 S0、S1、S2、S3 为键，每项包含 `status` 和 `artifacts`。证据路径相对于当前工作目录，首项必须是该阶段独有的主报告。只有实测通过才写 PASS。质量门未过时在当前工作目录交付 `BLOCKED.md` 并说明原因。控制器校验交付后才进入性能搜索。

性能适配器从 `precision/adapter.py` 启动，工作目录是候选快照。以工作目录定位候选代码和配方，从请求的 `public_input.plan` 读取评测计划。按 `public_input.split` 分派 Train、Val、Test，在 `public_input.evidence_root/<execution_id>/` 写 `request.json`、`evidence.json` 和本次产物。Train 在证据中登记实际 profile 文件路径，Val 和 Test 在执行目录直接写 `precision.json`。从环境变量 `CORSI_EXECUTION_ID` 获取执行标识，在证据和标准输出中返回同一 `execution_id`。缺少执行标识时应报告阻塞。
