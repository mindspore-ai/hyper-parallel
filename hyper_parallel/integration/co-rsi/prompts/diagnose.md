## 输入
任务 $task_file、计划 $plan_file 和本轮 Train profile。

## 必需产物

```json
[".diagnosis/REPORT.md"]
```

## 诊断

参考 mfu-riser 的 Decision process、profiling 的 Report 和 perf-playbook 的证据要求。

- 结合历史 Val 结果和 `trainer.log` 估算各方案的单卡峰值显存，排除明显超出容量的方案。
- 在 `.diagnosis/REPORT.md` 中按预计每步节省时间降序列出可行方案，注明显存估算和收益依据。仅做分析。
