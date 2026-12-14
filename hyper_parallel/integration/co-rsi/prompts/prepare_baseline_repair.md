## 基线修复

失败记录：$failure

当前目录是被测源码。根据失败记录中的结构化错误和评测证据，只修复 `adapter.py` 的接线或证据交付。请求与证据路径遵循 $contract 中的约定。保留任务输入、训练语义、计时和精度规则。编排器会登记修补后的快照，并重新执行正式基线。

## 必需产物

```json
[
  {"path": "adapter.py", "scope": "workspace", "checks": ["python_compile"]}
]
```
