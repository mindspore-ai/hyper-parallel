## 输入

$OPTIMIZATION_POLICY

- CONTEXT 提供本轮诊断、优化目标和 Profile 证据。工作区为候选源码，历史方案与实测结果见 COMMON。
- 候选源码的 `.agent/skills/mfu-riser/SKILL.md` 的 Iteration workflow 和 `.agent/skills/perf-playbook/SKILL.md` 提供优化方法。

## 输出

[]

## 要求

按诊断排序选择方案，结合历史实测核对可行性；已试完时，根据新证据另选。按 Iteration workflow 修改源码并完成局部验证，保持精度，完整实测 MFU、显存和主机内存。

编排器负责正式评测，执行窗口以请求为准。

本地探针使用 `python -B`，临时文件放在候选目录外。只交付源码，简述依据、改动和预期；重试说明差异，未改动说明原因。
