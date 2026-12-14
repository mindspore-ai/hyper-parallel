## 输入

任务 $task 和本轮诊断报告。

## 优化

遵循任务约束，参考 mfu-riser 的 **Iteration workflow** 和 perf-playbook 对应章节。结合诊断排序与最新试验历史选择一个方案。若再次尝试失败过的方案，说明本轮改变了什么；若报告中的方案已试完，根据最新证据提出新方案。

## 必需产物

```json
[
  {"path": "reports/optimization.json", "scope": "session", "checks": ["optimization_report"]}
]
```

优化摘要直接写入本轮提示词给出的会话归档绝对路径。JSON 对象大小最多 8 KiB，仅包含 `change`（实际改动）和 `mechanism`（预期作用机制），每个字段须为不超过 300 字符的非空字符串。没有源码改动时，在这两个字段说明结果和原因。文件清单与实测结果由框架记录。
