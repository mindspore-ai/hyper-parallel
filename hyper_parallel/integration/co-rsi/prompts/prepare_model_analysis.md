## 输入

参考 `baseline_hf/reference.json` 和 `source/.agent/skills/hf-model-integration/SKILL.md` 的模型调研要求。

## 输出

[
  {
    "path": "prepare_model_analysis/migration.md",
    "scope": "workspace",
    "description": "模型迁移规格，说明模型结构、适配范围、实现约束和验证方法。"
  },
  {
    "path": "prepare_model_analysis/parallel.json",
    "scope": "workspace",
    "description": "记录推荐布局、实际设备数 world_size（正整数）和分配器配置 allocator_conf（字符串，默认填空字符串）。",
    "checks": [
      "parallel_config"
    ]
  },
  {
    "path": "prepare_model_analysis/hardware.json",
    "scope": "workspace",
    "description": "记录非空 device、source、source_quote，unit 固定为 dense_tflops_per_die，peak_tflops_per_device 为有限正数。",
    "checks": [
      "hardware_info"
    ]
  }
]

## 要求

结合模型结构和硬件条件选择可行的并行布局。分布式对齐与正式评测共用该配置。
