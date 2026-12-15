## 输入

参考 HF 模型嵌入技能的单卡正确性要求，检查 `source/` 中的适配版。

## 输出

[
  {
    "path": "prepare_single_device_check/precision.json",
    "scope": "workspace",
    "description": "forward_parity 为 true，smoke_loss 至少含两个有限数值且末值小于首值。仅当完整模型单卡实跑 OOM 时，改报 status=\"OUT_OF_MEMORY\"，写明非空 reason 和实际运行日志位置。",
    "checks": [
      "single_device"
    ]
  }
]

## 要求

在同一进程执行 HF 前向对比和训练冒烟测试。保留运行日志，修复写入 `source/`。
