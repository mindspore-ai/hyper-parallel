## 输入

## 输出

[
  {
    "path": "prepare_model_analysis/migration.md",
    "scope": "workspace",
    "description": "模型迁移规格，供模型适配阶段实施。说明模型结构、适配范围、关键实现约束和验证方法。"
  },
  {
    "path": "prepare_model_analysis/parallel.json",
    "scope": "workspace",
    "description": "推荐并行配置，供分布式对齐和正式评测使用。JSON 对象包含实际参与的设备数 world_size，必须为大于等于 1 的整数，并记录推荐布局。allocator_conf 填写分布式对齐和正式评测统一使用的分配器配置字符串，使用默认配置时填空字符串。",
    "checks": [
      "parallel_config"
    ]
  },
  {
    "path": "prepare_model_analysis/hardware.json",
    "scope": "workspace",
    "description": "硬件峰值报告，供 MFU 评分使用。JSON 对象包含非空 device、source、source_quote；unit 为 dense_tflops_per_die，peak_tflops_per_device 为有限正数。",
    "checks": [
      "hardware_info"
    ]
  }
]

## 要求

参考 `source/.agent/skills/hf-model-integration/SKILL.md` 的模型调研要求和 `baseline_hf/reference.json`，分析模型迁移方式、可行并行布局及硬件条件。
