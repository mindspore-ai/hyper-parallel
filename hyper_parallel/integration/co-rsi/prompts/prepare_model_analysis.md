## 目标

完成模型结构和硬件调研，交付模型迁移规格、推荐并行布局及硬件信息。

## 任务

候选源码位于 `source/`。按 `source/.agent/skills/hf-model-integration/SKILL.md` 的 S0 和 `source/.agent/skills/hf-model-integration/references/bringup-field-checklist.md` 第 1 至 3 节调研模型结构与适配范围。

结合训练负载和硬件，参考 `source/.agent/skills/parallel-strategy-analyzer/SKILL.md` 选择可行布局，供分布式对齐与正式评测共用。

## 产物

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
