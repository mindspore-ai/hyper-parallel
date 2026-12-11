# WALL-WM 四卡确定性差异诊断

本轮完整结果见 [RESULTS.md](RESULTS.md)。

此工具运行原仓 DDP Trainer 与 HyperParallel FSDP DiTTrainer，默认对比连续 100 个 optimizer step。
保留原仓 PEFT LoRA，不启用 HyperParallel 原生 LoRA，不下载模型，也不安装或升级依赖。

比较方式：

- 从同一份完整本地模型 checkpoint 开始，双方优化器、scheduler 与训练步数重新从零开始；不是完整状态续训。
- 原仓保留 BF16 冻结参数，将 LoRA 主参数升为 FP32，并启用 BF16 autocast；HyperParallel 使用 FP32 主参数、BF16 FSDP 前向与 FP32 梯度归约。
- 原仓对真实数据做一次公共预处理，缓存每个 rank 的 latent、文本 context、动作等输入。后续 100 步重放该输入，每步重新生成相同的视频噪声并重置相同的 Python、NumPy、CPU、NPU RNG。
- `HCCL_DETERMINISTIC=true` 在进程组创建前设置；前向前启用 `torch.use_deterministic_algorithms(True, warn_only=False)`，关闭 HF32。
- 保留真实 Trainer、模型、损失、梯度同步、裁剪、优化器及 scheduler；诊断入口临时替换公共权重加载、输入准备和指标记录，关闭 checkpoint 保存。
- 每个 rank 保存 step、输入 SHA256、RNG seed、local loss、裁剪前全局梯度范数、学习率及确定性开关。按四卡均值比较 loss；保留各卡原始值。

本诊断验证公共预处理后的训练过程，不验证 tokenizer／数据加载／预处理是否等价。
开启严格确定性不意味着 DDP 与 FSDP 必然逐位一致；跨框架差异与同一工程重复运行的确定性是两个问题。本轮不自动设置精度验收阈值，也不据此宣称正式验收通过。

## 准备与运行

使用已有的两个独立 Python 环境。完整模型需要充足 CPU 内存和约 53 GiB 的公共权重磁盘空间；不缩小模型。
先提供匹配的完整模型训练配置，沿用现有模型维度、数据、优化器和本地 tokenizer 路径。本工具当前要求恒定学习率：

```bash
hp_python=/cache/l00603389-wall-wm/hp-env/bin/python
comparison=examples/wall_wm/comparison
assets=/cache/l00603389-wall-wm/another-deterministic-100

$hp_python "$comparison/prepare_configs.py" \
  /path/to/original-full-model-training.yaml \
  /path/to/hyper-full-model-training.yaml "$assets" --steps 100

TORCH_DEVICE_BACKEND_AUTOLOAD=0 $hp_python "$comparison/export_common.py" \
  /path/to/trusted/local/dcp/global_step_1 "$assets"

bash "$comparison/run.sh" "$assets"
```

`run.sh` 默认使用本次会话的原仓、HyperParallel 环境路径，可用 `REFERENCE_ROOT`、`REFERENCE_PYTHON`、`HYPER_PYTHON`、`XDATASET_PATH` 覆盖。
固定使用四个进程，默认设备为 `0,1,2,3`；`ASCEND_RT_VISIBLE_DEVICES` 可指定另外四卡。
为保护已有证据，脚本拒绝覆盖已经存在的运行目录和日志。
`prepare_configs.py --steps` 与 `compare.py --steps` 默认均为 100；更改步数时需同步汇总参数。

输出包括 `reference.log`、`hyper.log`、各 rank JSONL、环境记录、`comparison.csv`、`comparison.json` 和 PNG／SVG 曲线。
汇总程序会拒绝步数缺失、输入／seed／LR 不一致、初始权重证据不一致或确定性开关未生效的结果。

本次运行证据位于 `/cache/l00603389-wall-wm/deterministic-100/`。

`forward_control.py` 是独立的补充诊断：在空闲单卡上，使用主对照 rank 0、step 1 的相同权重与输入，仅执行完整模型前向，不进行参数更新。分别检查内部格式开关、原仓前向重复执行，以及纯 BF16 前向精度路径；它不替代四卡 100 步结果。
