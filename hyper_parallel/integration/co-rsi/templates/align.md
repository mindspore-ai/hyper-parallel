## 输入

任务 `$task_file`，证据协议 `$evidence_contract`，计划模板 `$plan_template`。
以候选工作区的 `.agent/skills/hf-model-integration/SKILL.md` 的 **S0–S3** 为准，同时参考 `hf-model-precision-validation`。先通过当前阶段的 gate，再进入下一阶段。只写候选工作区，保持原始源码目录和模型权重不变。

## 实施与交付

- **S0 调查与规划**。提交迁移规格，包含结构表、硬件与依赖、并行方案、风险及需升级处理的语义差异。
- **S1 实现**。交付 generic kit 训练配方，只有需要 provider 时才写模型 adapter。运行 released-layout pin，保存实际报告并标注 full-shape 或 names-only 覆盖范围。
- **S2 单节点正确性**。按 checklist §6 在同一进程与原生 HF 做 bitwise forward parity，保存报告及有限、下降的 smoke loss 曲线。
- **S3 分布式等价**。在目标布局保存结构化 loss、梯度范数和全局输入哈希。用 generic kit 的 `judge_equivalence.py` 判定重计算开关、确定性复跑和跨布局比较，保存等价矩阵，注明跨布局首次分歧及增长。

在 `hf_mfu_artifacts/` 提交 `adapter.py`、`plan.json` 和 `stages.json`。清单以 S0、S1、S2、S3 为键，每项包含 `status` 和 `artifacts`，首项必须是该阶段独有的主报告，其余项指向候选快照中该阶段的迁移规格、工具报告或原始证据。只有实测通过才写 PASS。质量门未过时交付 `BLOCKED.md` 并说明原因。控制器校验阶段清单与证据文件，通过后才进入性能搜索。

性能适配器必须使用环境变量 `CORSI_EXECUTION_ID` 命名测量目录，在证据和标准输出中返回同一 `execution_id`。任务 ID 与 Train、Val、Test 对应的 `split` 同值。缺少执行标识时应报告阻塞。
