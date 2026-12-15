## 输入

任务配置及 `source/.agent/skills/hf-model-integration/SKILL.md` 中的精度参考要求。

## 输出

[
  {
    "path": "baseline_hf/reference.json",
    "scope": "workspace",
    "description": "记录实际配置、非空 initial_state 和连续 $LONG_VAL_STEPS 步的 steps。每步包含非空 input_hash 及有限数值 learning_rate、loss、grad_norm。注明可复用输入和原始日志的位置。",
    "checks": [
      "hf_reference"
    ]
  }
]

## 要求

在实验目录运行原生 HF，固定初始状态和输入，保存输入与日志。单卡放不下时采用可行的多卡布局。
