## 任务与工作区

完成模型精度对齐，交付候选源码和后续性能评测所需的适配器。

- 从 `$task_file` 读取任务，从 `$evidence_contract` 读取评测与证据协议。
- 当前工作目录是 `precision/`，候选源码在 `source/`。
- 源码、训练配方和候选运行所需文件写入 `source/`，交付文件写入当前工作目录。
- 保持原始源码目录和模型权重不变。

## 精度对齐

按 HF 模型嵌入技能完成 S0–S3，每个阶段通过 gate 后再进入下一阶段。

- 以 `source/.agent/skills/hf-model-integration/SKILL.md` 为准，同时参考 `hf-model-precision-validation`。
- S0 调查与规划，提交迁移规格，包含结构表、硬件与依赖、并行方案、风险及需升级处理的语义差异。
- S1 实现，交付 generic kit 训练配方，需要 provider 时编写模型 adapter。运行 released-layout pin，保存报告并注明 full-shape 或 names-only 覆盖范围。
- S2 单节点正确性，按 checklist §6 在同一进程与原生 HF 做 bitwise forward parity，保存报告及有限、下降的 smoke loss 曲线。
- S3 只验证 S0 推荐的并行配置，跳过分布式矩阵。按精度验证技能保存结构化 loss、梯度范数、全局输入哈希和精度报告。

## 评测计划

根据实际硬件和验证结果填写计划，保存为 `plan.json`。

- 将草稿中的必填 `null` 替换为实测或有来源的数值。
- 填写硬件峰值的来源和引用。将 `policy.loss_rtol` 和 `policy.grad_norm_rtol` 均设为 `0.01`（1% 相对容差）。
- 可以添加适配器需要的额外字段。

```json
$plan_draft
```

## 必需产物

```json
["adapter.py", "plan.json", "stages.json"]
```

## 阶段交付

提交精度对齐结果，由控制器校验后进入性能优化。

- 必需产物写入当前工作目录，报告和原始证据写入 `evidence/`。
- `stages.json` 以 S0、S1、S2、S3 为键，每项包含 `status` 和 `artifacts`。
- 证据路径相对于当前工作目录，每个阶段的首项是该阶段独有的主报告。
- 仅在实测通过时填写 PASS。质量门未通过时，交付 `BLOCKED.md` 并说明原因。

## 性能适配器

编写 `adapter.py`，供后续性能优化阶段按请求运行候选快照。

- 适配器从 `precision/adapter.py` 启动，工作目录是候选快照，使用工作目录定位候选代码和训练配方。
- 从标准输入接收请求，读取 `public_input.plan` 和 `public_input.split`，分派 Train、Val、Test。
- 从 `CORSI_EXECUTION_ID` 获取执行标识，在 `public_input.evidence_root/<execution_id>/` 保存请求、证据和产物。
- Train 在 `evidence.json` 登记实际 profile 文件。Val 和 Test 在执行目录写入 `precision.json`。
- 证据和标准输出返回同一 `execution_id`。缺少执行标识时报告阻塞。
- `request.json` 保存收到的完整请求，并列入 `artifacts`。`evidence.json` 的 `workload` 与任务的 `gbs`、`mbs`、`seq` 一致，`engaged=true` 表示所有设备实际参与。
- `ranks` 为逐 rank 记录列表，每项包含唯一的 `rank`、`completed=true` 和 `microbatch_hashes`。哈希按步号字符串分组，每步保存各微批的 SHA-256 列表。Val/Test 还需在每个 rank 的 `step_seconds` 中按步号字符串登记耗时，全局计时取每步最慢 rank。
- Train 提交 `profiled_steps`，列出至少 `profile_steps` 个独立采样步骤；各 rank 的微批哈希覆盖这些步骤。
- Val/Test 的 `precision.json` 保存 `checked_steps`、`tolerances` 和 `checks`。普通 Val 检查第 1 步，Test 和完整验收检查全部步骤；`tolerances` 使用计划中的 `loss_rtol`、`grad_norm_rtol`，`checks` 中的 `loss`、`grad_norm`、`initial_state`、`learning_rate`、`input_hashes` 均由实际比较结果生成。
- 有效工作量记录在 `independent_work`，填写 `convention="causal_useful_training"`、`global_model_flops`、`global_model_tokens`、`derivation` 和 `derived_from_reported_mfu=false`，保留推导与原始记录。
- 支持完整验收请求，由性能控制器在 Val 短测精度通过且 MFU 达标后独立发出。
  - 请求的 `split=val`、任务 ID 为 `val-verification`，设置 `public_input.verification=true`，使用独立的 `execution_id` 和测量目录。
  - 按 Test 标准从相同初始状态独立运行 `final_steps`，每步比较精度并计时，全程禁用 profiler。
  - `evidence.json` 记录 `verification=true`、`split=val` 和实际计时步骤。
  - 普通 Val 请求省略该标志，运行三步短测。
