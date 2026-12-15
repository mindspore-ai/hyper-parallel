## 输入

- CONTEXT 中的 `task` 提供本地模型、训练负载和运行环境。`source/` 包含 S1 适配后的模型与训练配置。
- `source/.agent/skills/hf-model-integration/SKILL.md` 的 S2 和 `source/.agent/skills/hf-model-precision-validation/SKILL.md` 提供单卡验证标准。
- `source/.agent/examples/hf_text_bringup/reproduce/parity_check.py` 提供同进程前向对比示例。

## 输出

[
  {
    "path": "prepare_single_device_check/precision.json",
    "scope": "workspace",
    "description": "forward_parity 为 true，hf_first_loss 记录原生 HF 首次损失，与 smoke_loss 首值的相对误差不超过 $PRECISION_RTOL。smoke_loss 至少含两个有限数值且末值小于首值。仅当完整模型单卡实跑 OOM 时，改报 status=\"OUT_OF_MEMORY\"，写明非空 reason 和实际运行日志位置。",
    "checks": [
      "single_device"
    ]
  }
]

## 要求

按 S2 在同一进程以相同权重、输入、标签、掩码、精度和注意力实现对比原生 Transformers 与适配版的 logits 和首次 loss。仅适配版执行训练冒烟测试。保留运行日志，修复写入 `source/`。
