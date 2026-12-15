## 输入

COMMON 的经验小节已由程序提供历史内容，结合本轮 Profile 和正式短测基线分析。各轮正式指标位于 evaluations，按 parent 和 candidate 对照。Train Profile 的 MFU 和步耗时为占位值，仅用 evaluations.parent.metrics 和 evaluations.candidate.metrics 中的正式 Val 比较性能。显存取各卡已分配峰值的最大值，主机内存取各进程 RSS 峰值的最大值。正式评测必须完整测量 MFU、显存和主机内存，缺测视为无效。精度通过后按 MFU、显存、主机内存依次比较；改善超出容差则晋级，退化超出容差则淘汰，容差内才比较下一项。三项相对容差依次为 $GATE_MFU_TOLERANCE、$GATE_DEVICE_MEMORY_TOLERANCE、$GATE_HOST_MEMORY_TOLERANCE。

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

优先用历史记录核对本轮判断，参考 actual 中的实际情况及 experience 中的经验和适用条件。从 change 了解优化方案和实际生效路径，沿 reference 回查关键证据，将 expectation 与同一次尝试的正式 Val 结果及晋级状态对照。若收益低于预期，说明哪些假设值得重新检查。再次推荐相似方案时，指出新的证据、适用条件或实现差异。缺少证据的预期和未通过评测的收益均视为未知。
