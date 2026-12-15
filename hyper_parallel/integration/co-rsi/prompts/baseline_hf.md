## 输入

## 输出

[
  {
    "path": "baseline_hf/reference.json",
    "scope": "workspace",
    "description": "原生 HF 精度参考，供后续单卡和分布式对齐复用。JSON 对象包含非空 initial_state 和连续 $LONG_VAL_STEPS 步的 steps；每步包含非空 input_hash，以及有限数值 learning_rate、loss、grad_norm。记录实际运行配置，保存可复用的输入与原始日志并注明位置。",
    "checks": [
      "hf_reference"
    ]
  }
]

## 要求

在当前输出目录运行原生 HF，参考 `source/.agent/skills/hf-model-integration/SKILL.md` 的精度参考要求。单卡放不下时使用可行的多卡布局。固定初始状态和输入。符合任务条件之前不要报告成功。
