## 输入

使用 `prepare_model_analysis/parallel.json` 的推荐配置和 `baseline_hf/reference.json` 的原生 HF 参考。

## 输出

[
  {
    "path": "prepare_distributed_check/replay.json",
    "scope": "workspace",
    "description": "记录与推荐配置一致的实际 parallel、非空 initial_state 和连续 $LONG_VAL_STEPS 步的 steps。每步包含非空 input_hash 及有限数值 learning_rate、loss、grad_norm。初始状态、输入哈希和学习率须与 HF 一致，loss 和 grad_norm 相对误差不超过 $PRECISION_RTOL，参考值为零时须相等。",
    "checks": [
      "distributed_replay"
    ]
  }
]

## 要求

按 HF 模型嵌入技能的分布式对齐要求只运行适配版。仅在 `source/` 中修复分布式问题，保留已验证的单卡行为。编排器负责正式基线验证。

沿 `source/adapter.py` 到训练循环的调用链逐项核对入参，确认 Train、Val、长测验收和 Test 均按请求处理随机种子（含 `null`）、批量、序列长度和并行配置，并按执行计划实际完成预热、采集或计时。
