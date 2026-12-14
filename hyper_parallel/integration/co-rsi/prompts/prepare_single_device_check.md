## 任务

$task

上次失败：$failure

## 单卡检查

按 HF 模型嵌入技能的单卡正确性要求，运行同进程 HF forward parity 和 smoke。记录 `forward_parity` 布尔值与 `smoke_loss` 数组。若实跑确认完整模型单卡 OOM，保存日志并记录 `status="OUT_OF_MEMORY"` 和 `reason`。修复写入 `source/`。

## 必需产物

```json
[
  {"path": "prepare_single_device_check/precision.json", "scope": "workspace", "checks": ["json_object"]}
]
```
