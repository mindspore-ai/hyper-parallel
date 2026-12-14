## 任务

$task

## 交付

按 HF 模型嵌入技能的实现要求，在 `source/` 中适配模型、生成训练 recipe 和评测入口 `adapter.py`。评测入口遵循 $contract 的请求与证据约定，先用静态检查验证接线。运行 released-layout pin，在报告中记录 `status="PASS"` 和覆盖范围。

## 必需产物

```json
[
  {"path": "source/adapter.py", "scope": "workspace", "checks": ["python_compile"]},
  {"path": "prepare_model_integration/layout.json", "scope": "workspace", "checks": ["layout_pass"]}
]
```
