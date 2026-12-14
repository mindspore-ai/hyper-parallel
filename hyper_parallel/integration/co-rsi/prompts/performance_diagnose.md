## 输入

任务 $task_file、评测计划 $plan_file、本轮 Train profile 和当前无 profile 的 Val 基线。历史 Val 用于校准收益估算。

## 诊断

按 `mfu-riser/references/planner.md` 的 **Decision process** 分析目标差距并选择候选方案，报告证据参考 profiling 的 **Report** 与 perf-playbook。

在报告中给出候选方案的优先顺序、单卡峰值显存估算，以及首选方案的最小验证步骤和继续条件。只做分析。

## 必需产物

```json
[".diagnosis/REPORT.md"]
```
