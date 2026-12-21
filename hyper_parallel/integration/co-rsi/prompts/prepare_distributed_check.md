## 目标

完成推荐布局的分布式精度验证，交付正式评测使用的精度参考。

## 任务

使用 `prepare_model_analysis/parallel.json` 的推荐布局和 `prepare_single_device_check/precision.json` 的单卡结果，按 `source/.agent/skills/hf-model-integration/SKILL.md` 的 S3 和 `source/.agent/skills/hf-model-precision-validation/SKILL.md` 验证分布式对齐，仅使用推荐布局，无需跨布局对照。

通过 `source/adapter.py` 执行训练，使用种子 {{占位符:EVALUATION_SEED}} 和正式评测相同的初始权重、样本及训练配置，以 `source/.agent/examples/hf_text_bringup/judge_equivalence.py` 判定。

## 产物

[
  {
    "path": "prepare_distributed_check/replay.json",
    "scope": "workspace",
    "description": "记录与推荐配置一致的实际 parallel、非空 initial_state 和连续 {{占位符:VAL_STEPS}} 步的 steps。每步包含非空 input_hash 及有限数值 learning_rate、loss、grad_norm。equivalence 为 judge_equivalence.py 输出的非空判定行数组，每行均须通过。若 S2 因显存不足跳过对比，另填同一全局批次的原生 hf_first_loss，与首步 loss 相对误差不超过 {{占位符:PRECISION_RTOL}}。",
    "checks": [
      "distributed_replay"
    ]
  }
]
