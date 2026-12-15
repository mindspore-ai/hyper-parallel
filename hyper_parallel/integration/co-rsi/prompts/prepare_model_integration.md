## 输入

## 输出

[
  {
    "path": "source/adapter.py",
    "scope": "workspace",
    "description": "正式评测入口，供 Benchmark 在候选快照目录调用；必须通过 Python 静态编译。参考 hyper-co/hyper_parallel/integration/co-rsi/prompts/adapter_protocol.py：从 stdin 读取 AdapterInput，按请求执行并将原始输入保存为 input.json；按 AdapterOutput 生成 output.json，精度报告嵌入 precision；遵循协议数据类 __post_init__ 的字段及请求匹配约束；InitVar 参数仅用于构造时校验，不写入 JSON，文件摘要由 Benchmark 核对。运行时文件写入 <public_input.evidence_root>/<execution_hash>/，哈希取 CORSI_EXECUTION_ID 冒号后的部分。stdout 返回包含完整 execution_id 的 JSON，失败时增加原始 error 并以非零状态退出。",
    "checks": [
      "python_compile"
    ]
  },
  {
    "path": "prepare_model_integration/layout.json",
    "scope": "workspace",
    "description": "released-layout pin 的执行报告，证明适配接线可用。JSON 对象包含 status=\"PASS\" 和实际验证覆盖范围。",
    "checks": [
      "layout_pass"
    ]
  }
]

## 要求

按 HF 模型嵌入技能的实现要求，在 `source/` 中适配模型、生成训练 recipe 和评测入口。先用静态检查验证接线，再运行 released-layout pin。

将可优化的模型和训练代码放在 `source/hyper_parallel/` 或 `source/recipes/` 下。若在 `source/` 根目录拆分入口，使用 `model_candidate.py`、`train_candidate.py` 和 `recipe.json`，确保诊断和优化 Agent 可以访问这些文件。协议副本 `adapter_contract.py` 在性能搜索时只读。

每次评测的执行目录仅保留以下产物。

- `input.json` 保存完整原始请求。
- `output.json` 汇总全部 rank 的结果、精度和计时数据，按执行模式填写协议字段。不要另存 rank 或精度报告。
- `run.log` 保存本次运行的原始日志，包括 worker 的 stdout、stderr 和失败信息。启动前创建，计算文件摘要前完成写入。
- 仅当 `public_input.execution.profile` 为 true 时创建 `profile/`，全部采集文件放在该目录下。先预热 `steps - profiled_steps` 步，再只采集最后 `profiled_steps` 步，按训练全局步号（从 1 开始）记录实际采集窗口。使用相对执行目录的 `profile/...` 路径填写 `profile_artifacts`。

在 `output.json` 的 `artifacts` 中登记 `input.json`、`run.log` 和采集文件的 SHA256。中间文件放在独立临时目录，汇总后清理。执行失败时保留真实日志并按协议报告错误，禁止伪造结果。
