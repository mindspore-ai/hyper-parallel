## 要求

{{占位符:OPTIMIZATION_POLICY}}

只分析候选源码、本轮 Profile、Val 和历史经验，不修改源码。按 `.agent/skills/mfu-riser/references/planner.md` 的 Decision process 定位瓶颈、评估目标差距并筛选方案，排除显存明显超限的方案。

性能分析参考 `.agent/skills/profiling/SKILL.md` 的 Report 和 `.agent/skills/perf-playbook/SKILL.md`。历史收益不足时，回查实现与原始证据。

## 产物

[
  {
    "path": "reports/diagnosis.md",
    "scope": "session",
    "description": "列出面向 MFU 目标的方案优先级，并说明探针顺序及其对最终排序的影响。每项说明：改动位置与机制；父版本正式 Val 步时和 MFU；瓶颈证据及其在完整步关键路径上的耗时；扣除新增开销、通信重叠和重复统计后，保守至乐观的净省时、候选 MFU、绝对增量（百分点）和相对提升区间；估计的假设、置信度及精度和显存风险；距目标还差多少及预计 gate 结果；实现和验证预计耗时、用于快速判断假设的最小探针及停止条件。接受有依据的收益预估，不要求先取得完整模型实测收益；探针计划不安排反复完整训练或额外完整 Profile 来确认最终收益。仅有累计算子时间时不能直接当作可节省步时；无法量化时列明潜力依据、缺失测量及可证伪条件，不编造区间，也不因收益尚未实测就将高潜力方向排后。选择小收益方案时明确比较被暂缓的高潜力方向。单卡峰值显存须估算；组合收益不得直接相加。"
  }
]
