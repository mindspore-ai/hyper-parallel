## 输入

- `source/` 为候选源码。`prepare_model_analysis/migration.md` 和 `prepare_model_analysis/parallel.json` 提供迁移规格和推荐布局。
- CONTEXT 中的 `task` 提供运行参数；`task.runtime.adapter_protocol` 指向 `hyper-co/hyper_parallel/integration/co-rsi/prompts/adapter_protocol.py`。
- `source/.agent/skills/hf-model-integration/SKILL.md` 的 S1 和 `source/.agent/skills/hf-model-integration/references/bringup-field-checklist.md` 第 5 节提供适配与布局检查方法。

## 输出

[
  {
    "path": "source/adapter.py",
    "scope": "workspace",
    "description": "按 adapter_protocol.py 读取原始请求、执行训练、生成评测产物并输出响应的 Python 入口。Profile 先预热 steps - profiled_steps 步，只采集最后 profiled_steps 步，记录实际全局步号；run.log 在启动前创建，写完后计算摘要。",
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

## 要求

按 S1 在 `source/` 中适配模型，先静态检查接线，再运行 released-layout pin。S3 与 Adapter 共用相同的摘要算法和全局统计逻辑；精度结论由 Benchmark 计算。

实现放在 `source/hyper_parallel/` 或 `source/recipes/`。拆分入口使用 `model_candidate.py`、`train_candidate.py` 和 `recipe.json`；协议副本 `adapter_contract.py` 在性能搜索时只读。
