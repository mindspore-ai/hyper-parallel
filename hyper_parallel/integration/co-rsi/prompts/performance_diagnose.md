## 输入

$OPTIMIZATION_POLICY

- CONTEXT 提供优化目标、候选源码和本轮 Profile、Val 证据；历史方案与实测结果见 COMMON。
- `.agent/skills/mfu-riser/references/planner.md` 的 Decision process 提供方案选择方法。
- `.agent/skills/profiling/SKILL.md` 的 Report 和 `.agent/skills/perf-playbook/SKILL.md` 提供性能分析方法。

## 输出

[
  {
    "path": "reports/diagnosis.md",
    "scope": "session",
    "description": "按预计 MFU 收益排列可行方案，列出瓶颈证据、单卡峰值显存估算，以及首选方案的最小验证步骤和继续条件。"
  }
]

## 要求

只做分析。按 Decision process 评估目标差距、定位瓶颈，排除显存明显超限的方案。

先看历史 actual 和 experience。性能比较使用正式 Val，排除 Train 占位值。收益不足时回查实现和原始证据；重试相似方案须说明新证据或实现差异，未验证收益标为未知。
