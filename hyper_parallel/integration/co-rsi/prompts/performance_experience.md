## 输入

- CONTEXT 的 `record` 提供本轮标识、版本、决策和评测结果，`record.evidence` 指向相关会话、评测和可能的 `rejected_diff`。
- `experience_file` 为共享经验文件，历史记录见 COMMON。

## 输出

[
  {
    "path": "experience.json",
    "scope": "workspace",
    "description": "保留历史数组，末尾追加本轮一个对象，原样保留 record。补充五个非空中文字段：reference 说明证据、出处和不确定性；change 说明实际改动、前后行为及重试差异；expectation 还原事前预期，未知则注明，不从结果倒推；actual 对照 parent、candidate 的正式 Val，比较 MFU、精度、显存和内存，失败说明阶段和证据；experience 总结有效条件、收益受限原因、遗漏点及重试前核实项，注明证据局限。run_id 与 attempt_id 组合唯一；写入同目录临时文件后原子替换。",
    "checks": ["experience_history"]
  }
]

## 要求

只核对证据并总结，不修改源码或评测证据，不启动训练、评测或其他 Agent。

排除 Train 占位值，区分局部探针与正式评测、实际交付与撤回尝试、事实与推测。
