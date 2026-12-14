## 任务

$task

上次失败：$failure

## 原生 HF 参考

在当前输出目录运行原生 HF，参考 `source/.agent/skills/hf-model-integration/SKILL.md` 的精度参考要求。单卡放不下时使用可行的多卡布局。固定初始状态和输入，保存可复用的输入与原始日志。输出初始状态哈希 `initial_state` 和连续 $final_steps 步的 `steps`，每项包含 `input_hash`、`learning_rate`、`loss`、`grad_norm`。记录实际运行配置。符合任务条件之前不要报告成功。

## 必需产物

```json
[
  {"path": "baseline_hf/reference.json", "scope": "workspace", "checks": ["json_object"]}
]
```
