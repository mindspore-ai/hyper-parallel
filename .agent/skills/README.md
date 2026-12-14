# 维护 HyperParallel 技能

先在[工作流目录](../AGENTS.md#skills)查找已有技能。沿用已有入口，在 `SKILL.md`
写明适用任务、前置条件和验证方法。把按需阅读的细节放在 `references/`，
可执行工具放在 `scripts/`，样例数据或模板与说明分开存放。

## 新增或修改

1. 用小写连字符命名 `skills/<name>/`，在 `SKILL.md` 开头保留如下元数据。
   `name` 与目录名相同，`description` 说明何时使用此技能。
2. 在 [`.agent/AGENTS.md`](../AGENTS.md) 的 Skills 表登记一个相对链接。
   仅当工作流需要独立命令、专家角色或路径规则时，才新增对应入口。
3. 对照当前源码、调用方和测试核对说明。重大变更与维护者讨论，保留可复现的验证证据。
   示例命令应注明工作目录、依赖和是否会触发写入或设备作业。
4. 执行[本地检查](../AGENTS.md#local-validation)，并验证实际行为。
   在 [tests/ut/agent](../../tests/ut/agent/) 为工具逻辑添加回归用例。

```yaml
---
name: example-skill
description: Describe the task and when to use this workflow.
---
```

## 验证技能选择

用两个相近的真实请求检查入口和预期结果。修改前后用同一组输入复查，记录实际选用的技能、运行命令和结果。

| 请求 | 首选入口 | 可核验的结果 |
|---|---|---|
| 8 卡、TP=2、CP=PP=1，EP 从 2 调到 4，DP 怎么变？ | [策略分析](parallel-strategy-analyzer/SKILL.md) | 用 [Trainer 布局解析器](../../hyper_parallel/distributed/mesh.py) 确认 DP 仍为 4，专家数据并行度从 4 变为 2 |
| 已有两组可运行的配置，哪组吞吐更高？ | [策略验证](strategy-validator/SKILL.md) | 同一负载下的计时窗口与日志，缺少实测时明确标注 |

## 使用

直接打开目录链接即可阅读。自动发现和斜杠命令取决于客户端配置。
如需独立安装，先查阅目标技能的安装说明，确认它依赖的仓库代码、脚本和相对路径仍可访问。
