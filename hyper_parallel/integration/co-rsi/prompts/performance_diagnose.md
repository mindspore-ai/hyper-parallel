## 输入

结合本轮 Profile、正式短测基线与历史候选测量。Train Profile 的 MFU 和步耗时为占位值，仅用正式 Val 的 parent_metrics 和 candidate_metrics 比较性能。显存取各卡已分配峰值的最大值，主机内存取各进程 RSS 峰值的最大值。RSS 为 0 或 null 表示缺测。步耗时和资源占用用于分析，只有 MFU 是优化目标。

## 输出

[
  {
    "path": "reports/diagnosis.md",
    "scope": "session",
    "description": "性能诊断报告，供后续优化阶段选择方案。证据参考 profiling 的 Report 与 perf-playbook；给出候选方案的优先顺序、单卡峰值显存估算，以及首选方案的最小验证步骤和继续条件。"
  }
]

## 要求

按 `mfu-riser/references/planner.md` 的 **Decision process** 分析目标差距并选择候选方案。只做分析。

优先用历史记录核对本轮判断，参考 actual 中的实际情况及 experience 中的经验和适用条件。结合 what 和 change 区分方案原理与实际生效路径，沿 reference 回查关键证据，将 expectation 与同一次尝试的正式 Val 结果及晋级状态对照。若收益低于预期，说明哪些假设值得重新检查。再次推荐相似方案时，指出新的证据、适用条件或实现差异。旧记录缺失的预期和未通过评测的收益均视为未知。
