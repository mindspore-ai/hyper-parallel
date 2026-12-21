## 目标

按单卡验收要求交付真实精度与训练检查证据，修复发现的适配问题。

## 任务

对 `source/` 中的适配实现，按 `source/.agent/skills/hf-model-integration/SKILL.md` 的 S2 和 `source/.agent/skills/hf-model-precision-validation/SKILL.md` 验证单卡精度。

在同一进程以相同权重、输入、标签、掩码、精度和注意力实现，对比原生 Transformers 与适配版的 logits 和首次 loss。参考示例为 `source/.agent/examples/hf_text_bringup/reproduce/parity_check.py`。仅适配版执行训练冒烟测试；保留运行日志，修复写入 `source/`。

## 产物

[
  {
    "path": "prepare_single_device_check/precision.json",
    "scope": "workspace",
    "description": "forward_parity 为 true，hf_first_loss 记录原生 HF 首次损失，与 smoke_loss 首值的相对误差不超过 {{占位符:PRECISION_RTOL}}。smoke_loss 至少含两个有限数值且末值小于首值。仅当完整模型单卡实跑 OOM 时，改报 status=\"OUT_OF_MEMORY\"，写明非空 reason 和实际运行日志位置。",
    "checks": [
      "single_device"
    ]
  }
]
