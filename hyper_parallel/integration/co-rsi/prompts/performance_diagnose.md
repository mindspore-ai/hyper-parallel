## 输入

结合本轮 Profile、正式短测基线和 COMMON 中的经验定位瓶颈。Train 的 MFU 和步耗时是占位值，性能比较用 evaluations 中 parent 与 candidate 的正式 Val。

## 输出

[
  {
    "path": "reports/diagnosis.md",
    "scope": "session",
    "description": "按预计性能收益排列可行方案，给出瓶颈证据、各方案的单卡峰值显存估算，以及首选方案的最小验证步骤和继续条件。"
  }
]

## 要求

只做分析。按 `mfu-riser/references/planner.md` 的 Decision process 评估目标差距，参考 profiling 的 Report 和 perf-playbook。排除显存明显超限的方案，优先推荐预计 MFU 提升最大的方案。

先看历史的 actual 和 experience。收益低于预期时，回查实现路径和原始证据。重试相似方案须说明新证据、适用条件或实现差异。未通过评测的收益视为未知。
