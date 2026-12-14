## 任务

$task

上次失败：$failure

## 分布式检查

按 HF 模型嵌入技能的分布式对齐要求，使用 `prepare_model_analysis/parallel.json` 推荐配置。在已有 HF 基线上只跑适配版，输出与 `baseline_hf/reference.json` 相同的初始状态和逐步记录结构，附实际 `parallel`。基线启动链路由编排器用正式评测验证。仅修复当前分布式问题，修复写入 `source/`，保留已验证的单卡行为。

## 必需产物

```json
[
  {"path": "prepare_distributed_check/replay.json", "scope": "workspace", "checks": ["json_object"]}
]
```
