## 输入

- CONTEXT 中的 `task` 提供训练配置和运行环境，`task.runtime.adapter_protocol` 指向评测协议。
- `prepare_model_analysis/parallel.json` 为推荐布局，`prepare_single_device_check/precision.json` 为 S2 单卡结果。
- `source/.agent/skills/hf-model-integration/SKILL.md` 的 S3 和 `source/.agent/skills/hf-model-precision-validation/SKILL.md` 提供分布式对齐标准。
- `source/.agent/examples/hf_text_bringup/judge_equivalence.py` 为等价性判定脚本。

## 输出

[
  {
    "path": "prepare_distributed_check/replay.json",
    "scope": "workspace",
    "description": "记录与推荐配置一致的实际 parallel、非空 initial_state 和连续 $VAL_STEPS 步的 steps。每步包含非空 input_hash 及有限数值 learning_rate、loss、grad_norm。equivalence 为 judge_equivalence.py 输出的非空判定行数组，每行均须通过。若 S2 因显存不足跳过对比，另填同一全局批次的原生 hf_first_loss，与首步 loss 相对误差不超过 $PRECISION_RTOL。",
    "checks": [
      "distributed_replay"
    ]
  }
]

## 要求

使用种子 $EVALUATION_SEED 和正式评测相同的初始权重、样本及训练配置。按 S3 验证确定性重跑、重计算开关和适用的跨布局对齐，用 `judge_equivalence.py` 判定。推荐布局的训练记录作为后续精度参考。

若 S2 单卡显存不足，补做原生 Transformers 首步 loss 对比，可使用 PyTorch FSDP。修复写入 `source/`，保留已验证的单卡行为；正式基线由编排器评测。
