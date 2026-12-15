## 输入

## 输出

[
  {
    "path": "prepare_single_device_check/precision.json",
    "scope": "workspace",
    "description": "单卡正确性报告，供准备流程验收。JSON 对象的 forward_parity 为 true，smoke_loss 至少包含两个有限数值且末值小于首值。实跑 OOM 时可改为 status=\"OUT_OF_MEMORY\"，提供非空 reason，并保存实际运行日志、注明证据位置。",
    "checks": [
      "single_device"
    ]
  }
]

## 要求

按 HF 模型嵌入技能的单卡正确性要求，运行同进程 HF forward parity 和 smoke。仅在实跑确认完整模型单卡 OOM 时采用 OOM 结论。修复写入 `source/`。
