## 输入
任务 $task_file、计划 $plan_file 和本轮 Train profile。

## 必需产物

```json
[".diagnosis/REPORT.md"]
```

## 诊断

参考 mfu-riser 的 Decision process、profiling 的 Report 和 perf-playbook 的证据要求。

- 用本轮无 profile 的 Val 步时和任务目标算出每步还需节省多少。结合 Train profile 找关键路径，提出有机会显著缩小差距的新方案。若一项改动能为另一项释放显存或创造条件，估算组合的净收益。
- 按预计每步净节省排序，注明收益区间、证据、单卡峰值显存和验证成本。历史 Val 用于校准估算。暂无实测的方案也纳入比较，并注明假设。
- 给出首选方案的最小验证步骤、通过标准和停止条件。显存或收益不确定时，先测决定方案是否可行的变量，再用无 profile 的 Val 验证净步时与精度。仅做分析。
