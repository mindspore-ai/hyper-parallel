## 目标

完成模型适配与评测入口，实现接线并通过发布权重布局校验。

## 任务

依据 `prepare_model_analysis/migration.md` 和 `prepare_model_analysis/parallel.json` 在 `source/` 适配模型。按 `source/.agent/skills/hf-model-integration/SKILL.md` 的 S1 和 `source/.agent/skills/hf-model-integration/references/bringup-field-checklist.md` 第 5 节先检查接线，再运行 released-layout pin。

实现放在 `source/hyper_parallel/` 或 `source/recipes/`，复用已有模型和训练逻辑，供后续阶段复用。按实际需要组织模型与训练入口；使用 `source/adapter_contract.py` 作为协议副本时，该文件在性能搜索时只读。

## 产物

[
  {
    "path": "source/recipe.json",
    "scope": "workspace",
    "description": "有效的 JSON 训练配置，记录推荐并行布局、训练精度、优化器、重计算及其他训练配置。",
    "checks": []
  },
  {
    "path": "source/adapter.py",
    "scope": "workspace",
    "description": "按 task.runtime.adapter_protocol 指向的协议读取原始请求、调用训练入口、生成评测产物并输出响应。Profile 先预热 steps - profiled_steps 步，只采集最后 profiled_steps 步，记录实际全局步号；run.log 在启动前创建，写完后计算摘要。",
    "checks": [
      "python_compile"
    ]
  },
  {
    "path": "prepare_model_integration/layout.json",
    "scope": "workspace",
    "description": "released-layout pin 报告，包含 status=\"PASS\" 和实际验证范围。",
    "checks": [
      "layout_pass"
    ]
  }
]
