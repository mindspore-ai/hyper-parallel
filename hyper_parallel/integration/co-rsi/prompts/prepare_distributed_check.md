## 输入

## 输出

[
  {
    "path": "prepare_distributed_check/replay.json",
    "scope": "workspace",
    "description": "分布式精度回放报告，供准备流程对照原生 HF 验收。JSON 对象包含非空 initial_state、连续 $LONG_VAL_STEPS 步的 steps 和实际 parallel；parallel 与 prepare_model_analysis/parallel.json 一致。每步包含非空 input_hash 及有限数值 learning_rate、loss、grad_norm。对照 baseline_hf/reference.json，初始状态、逐步输入哈希和学习率相同；loss 和 grad_norm 相对误差不超过 $PRECISION_RTOL，参考值为零时要求相等。",
    "checks": [
      "distributed_replay"
    ]
  }
]

## 要求

按 HF 模型嵌入技能的分布式对齐要求，使用 `prepare_model_analysis/parallel.json` 推荐配置。在已有 HF 基线上只跑适配版。基线启动链路由编排器用正式评测验证。仅修复当前分布式问题，修复写入 `source/`，保留已验证的单卡行为。
