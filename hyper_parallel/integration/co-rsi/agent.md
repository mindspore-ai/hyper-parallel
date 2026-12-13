# Agent 调用协议

精度准备、诊断和优化共用 `codex_cli.py`。调用参数依次为归档根目录、会话 ID、角色和 Codex CLI 参数。完整提示词从标准输入接收。工作目录由调用方指定，Python、依赖和网络环境由启动环境提供。

| 角色 | 交付 | 校验 |
|---|---|---|
| `prepare` | S0–S3 报告、执行适配器、计划和阶段清单。 | 精度入口检查阻塞标记、计划字段、四个阶段的主报告和清单引用。 |
| `diagnose` | `.diagnosis/REPORT.md`。 | 调用层要求报告存在；Co-RSI 校验诊断交付及工作区改动。 |
| `optimize` | 修改允许范围内的候选源码或配方。 | Co-RSI 校验可编辑范围、变更和候选快照；无改动由搜索编排记录。 |

每次调用写入 `prompts/<session_id>/`：

- `prompt.md` 保存实际输入。
- `chat.jsonl` 保存事件流，重连事件标记为 `transport.retry`，调用方仍检查退出状态和终态。
- `delivery.json` 保存 `role`、`exit_code` 和 `files`。每条文件记录包含相对工作区的 `path` 和 `operation`，操作为 `add`、`modify` 或 `delete`。修改检查比较文件内容和模式位。新增或修改的普通文件另有 `artifact` 指向本次调用的 `outputs/`。精度准备使用相对链接引用保留的工作区，诊断与优化保存文件副本。进程被强制中止时可能只有部分归档。

精度 Agent 在 `prec/source/` 写实际产物，精度控制器另存根目录的交付副本。诊断和优化产物按 Co-RSI 的执行记录和源码快照归档。
