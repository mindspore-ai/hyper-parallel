## 输入

依据 HF 模型嵌入技能、`prepare_model_analysis/migration.md` 和 `hyper-co/hyper_parallel/integration/co-rsi/prompts/adapter_protocol.py` 实现适配。

## 输出

[
  {
    "path": "source/adapter.py",
    "scope": "workspace",
    "description": "可静态编译的正式评测入口。在候选快照目录从 stdin 读取 AdapterInput，遵循协议的构造和请求匹配约束。stdout 返回含完整 execution_id 的 JSON，失败时附原始 error 并以非零状态退出。",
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

在 `source/` 中适配模型、生成训练 recipe 和评测入口。先静态检查接线，再运行 released-layout pin。

可优化代码放在 `source/hyper_parallel/` 或 `source/recipes/`。根目录拆分入口时使用 `model_candidate.py`、`train_candidate.py` 和 `recipe.json`。协议副本 `adapter_contract.py` 在性能搜索时只读。

执行目录为 `<public_input.evidence_root>/<execution_hash>/`，哈希取 `CORSI_EXECUTION_ID` 冒号后的部分。仅保留下列产物。

- `input.json` 保存完整原始请求。
- `output.json` 按 AdapterOutput 汇总所有 rank 的结果、计时和 precision，省略 InitVar。artifacts 登记输入、日志及采集文件的 SHA256。
- `run.log` 在启动前创建，记录 worker 的 stdout、stderr 和失败信息，计算摘要前完成写入。
- `profile/` 仅在 `public_input.execution.profile` 为 true 时创建。先预热 `steps - profiled_steps` 步，只采集最后 `profiled_steps` 步。记录从 1 开始的实际全局步号，profile_artifacts 使用 `profile/...` 相对路径。

临时文件另存并清理。失败时保留真实日志，禁止伪造结果。
