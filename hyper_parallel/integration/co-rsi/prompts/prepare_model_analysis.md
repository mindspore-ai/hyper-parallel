## 任务

$task

## 交付

参考 `source/.agent/skills/hf-model-integration/SKILL.md` 的模型调研要求和 `baseline_hf/reference.json`。给出迁移规格和推荐并行配置，配置必须包含实际参与的设备数 `world_size`。硬件报告填写 `device`、`peak_tflops_per_device`、`unit="dense_tflops_per_die"`、`source` 和 `source_quote`。

## 必需产物

```json
[
  {"path": "prepare_model_analysis/migration.md", "scope": "workspace"},
  {"path": "prepare_model_analysis/parallel.json", "scope": "workspace", "checks": ["json_object"]},
  {"path": "prepare_model_analysis/hardware.json", "scope": "workspace", "checks": ["json_object"]}
]
```
