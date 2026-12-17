# HF 模型嵌入：GBS、MBS、SEQ 是否固定

## 1. 需要在执行前设定吗？

**需要在训练执行前确定，但不要求用户亲自提供。**用户给了就按用户要求设置；没给则由 Agent 在准备训练配置时选定。skill 没有为这三项规定统一默认值。

这里说的是实际训练需要确定这些值；mfu-riser 的 `workload` 声明只强制要求 GBS，MBS、SEQ 不是必填字段。

证据：

- [mfu-riser/SKILL.md 第 99 行](/home/hzk/rsi-1130/hyper-parallel/.agent/skills/mfu-riser/SKILL.md:99)：实验配置由 Agent 创建。
- [riser_contract.py 第 30 行](/home/hzk/rsi-1130/hyper-parallel/.agent/skills/mfu-riser/scripts/riser_contract.py:30)：`WORKLOAD_KEYS` 包含 `global_batch_size`，不包含 `micro_batch_size`、`sequence_length`。

## 2. 任务未对 MBS、SEQ 作要求，调优时会改变吗？

**不能保证不变。MBS、SEQ 不强制写入 `workload`；但任务没提这两项，也不等于默认授权调整。**

| 参数 | 是否必须写入 `workload` | 对调优的影响 |
|---|---|---|
| GBS | 必须 | 声明值参与同一比较系列的一致性检查 |
| MBS、SEQ | 不必须，是否写入取决于 Agent 生成的配置 | 写入后参与一致性检查；没写入时，这层检查无法直接约束实际训练中的这两项 |

证据：

- [riser_contract.py 第 30 行](/home/hzk/rsi-1130/hyper-parallel/.agent/skills/mfu-riser/scripts/riser_contract.py:30)：必填字段包含 GBS，不包含 MBS、SEQ。
- [第 132～137 行](/home/hzk/rsi-1130/hyper-parallel/.agent/skills/mfu-riser/scripts/riser_contract.py:132)：可调字段默认空列表；MBS、SEQ 只有已写入或列为可调时才要求提供有效值。
- [第 334 行](/home/hzk/rsi-1130/hyper-parallel/.agent/skills/mfu-riser/scripts/riser_contract.py:334)：测量声明的 `workload` 必须与冻结配置一致。
- [training-rsi.md 第 33 行](/home/hzk/rsi-1130/hyper-parallel/.agent/skills/perf-playbook/references/training-rsi.md:33)：任务允许时才调整序列长度、batch 等。没有写入检查，不代表规则允许修改。

### MBS、SEQ 是否写入 workload 的参考

| 情况 | 写入要求 | 依据 |
|---|---|---|
| 任务将其规定为固定约束 | 应写入 | [training-rsi.md:32](/home/hzk/rsi-1130/hyper-parallel/.agent/skills/perf-playbook/references/training-rsi.md:32)：固定任务约束放入 workload |
| 将其声明为允许调优的字段 | 必须写入初始值 | [contracts.md:62](/home/hzk/rsi-1130/hyper-parallel/.agent/skills/mfu-riser/references/contracts.md:62)：初始 workload 包含所有可调字段 |
| 任务没要求，也未声明可调（本文场景） | 没有明确规定必须写入，也没有规定不应写入；由 Agent 决定 | [contracts.md:49](/home/hzk/rsi-1130/hyper-parallel/.agent/skills/mfu-riser/references/contracts.md:49)允许额外添加字段；[riser_contract.py:30](/home/hzk/rsi-1130/hyper-parallel/.agent/skills/mfu-riser/scripts/riser_contract.py:30)未将 MBS、SEQ 列为必填 |

**这些是已有条件要求，不是一套完整的决策规则。对于本文场景，skill 没有说明 Agent 应依据什么决定写入或省略。**

HF 嵌入 skill 还要求在训练 recipe 中声明 SEQ（[migration-deliverables.md 第 27 行](/home/hzk/rsi-1130/hyper-parallel/.agent/skills/hf-model-integration/references/migration-deliverables.md:27)），但 **recipe 中有值，不等于写入了 `workload`**。没有发现要求所有实验无条件将 MBS、SEQ 写入 `workload` 的规定。

核查范围：`hyper-parallel` 的 HF 模型嵌入及 mfu-riser skill，不包含 Co-RSI。核查日期：2026-12-16。
