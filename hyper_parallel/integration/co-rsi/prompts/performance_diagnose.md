## 输入

任务：

$task

结合本轮 profile、正式短测基线与历史候选测量。

## 诊断

按 `mfu-riser/references/planner.md` 的 **Decision process** 分析目标差距并选择候选方案，报告证据参考 profiling 的 **Report** 与 perf-playbook。

在报告中给出候选方案的优先顺序、单卡峰值显存估算，以及首选方案的最小验证步骤和继续条件。只做分析。

## 必需产物

```json
[
  {"path": ".diagnosis/REPORT.md", "scope": "workspace"}
]
```
