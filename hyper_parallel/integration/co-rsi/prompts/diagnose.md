## 输入
任务 $task_file、计划 $plan_file 和本轮 Train profile。

## 必需产物

```json
[".diagnosis/REPORT.md"]
```

## 诊断

参考 mfu-riser 的 Decision process、profiling 的 Report 和 perf-playbook 的证据要求。

- 提出方案前，查看过往候选的改动、Val 精度和实测步时，避免重复尝试同一优化。
- 在 `.diagnosis/REPORT.md` 比较可行方案。写明基线步时、预计每步可节省的时间、对应的 MFU 区间和验证成本，并注明依据和证据缺口。仅做分析。
