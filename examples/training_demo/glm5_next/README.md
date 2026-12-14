# GLM-5.3-Flash

统一的 [glm5_next 模型和启动说明](../../../hyper_parallel/models/glm5_next/README.md)
使用标准 Trainer 和 indexed 连续文本。[精度验证方案](../../../hyper_parallel/models/glm5_next/precision.md)
使用独立的八层配置。`config_a5.json` 是用于检查 45 层布局的窄模型。
原先的多模态 replay 数据准备工具仅供历史数据转换，当前配方不读取该格式。

从仓库根目录执行结构检查和模块对照。每次使用新的输出目录，保留失败证据。

```bash
manifest=examples/training_demo/glm5_next/validation.yaml
out=$(mktemp -d)
python -m hyper_parallel.tools.model_integration check --manifest "$manifest" --output-dir "$out"
python -m hyper_parallel.tools.model_integration parity --manifest "$manifest" --output-dir "$out" --device cpu --dtype float32
```

另建目录重复上述两条命令并指定 `--dtype bfloat16`，检查生产精度下的误差。
