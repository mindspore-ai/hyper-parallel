# WALL-WM 原生 PEFT LoRA 接入

此目录包含独立的 WALL-WM 视频/动作模型实现，不需要将原仓加入 `PYTHONPATH`。来源和版本见 [UPSTREAM.json](UPSTREAM.json)，训练入口见 [examples/wall_wm](../../../examples/wall_wm/README.md)。

模型先在 CPU 构建完整的 Wan2.2 DiT、UMT5、VAE 和动作塔，执行原仓的视频到动作参数复制、view-attention 克隆，再用原仓 `LoraConfig` / `inject_adapter_in_model` 注入 LoRA。之后才进入 HyperParallel 的布局规划和 FSDP 包装。原生参数名中的 `base_layer`、`lora_A.default`、`lora_B.default` 保留。

| 责任 | 位置 |
| --- | --- |
| 原仓网络、预处理、flow matching、PEFT 注入 | `modeling/`、`pipeline/` |
| 配置和统一 forward 输出 | `configuration_wall_wm.py`、`modeling_wall_wm.py` |
| 模型注册和构建 | `adapter/registration.py`、`adapter/provider.py` |
| FSDP 调用边界 | `adapter/fsdp.py` |
| 原仓 total loss 提取 | `adapter/loss.py` |
| xDataset 和 HP sampler 对接 | `adapter/data.py` |
| 原仓 LoRA safetensors 格式导出 | `adapter/checkpoint.py` |

训练必须设置 `model.init_device: cpu`、`peft: null`。CPU 初始化保留跨塔复制和 LoRA B 的零初始化；FSDP 在主机切片后仅传输本 rank 的分片，避免布局元数据持有完整源参数时的显存峰值；通用 meta 初始化后的逐模块 reset 不能保留这些关系。默认训练配方使用 FP32 初始化和优化器主参数、BF16 前向、FP32 梯度归约。随机初始化覆盖全部模型，且不下载权重。

当前训练配方针对 TP=CP=PP=EP=1 的 DP/FSDP；provider 对其他轴和第二次 LoRA 注入提前报错。DiT 的各个 block 是独立 FSDP 单元；动作塔和文本编码器按实际调用包装。VAE 的 `encode()` 绕过根 `__call__`，所以 VAE 参数留给外层根 FSDP 管理。

动作塔冻结不等于切断输入梯度：`detach_video_features: false`，动作 loss 通过冻结动作塔回传到视频侧 LoRA。日志中的 action/video loss 不会再次加到 total loss。原仓 trainer 对两个 scheduler 的训练初始化也已迁入模型入口。

完整 DCP checkpoint 保存随机初始化的冻结底座、全部 LoRA、优化器、训练步数和各 rank 的 RNG/数据状态。请使用 `checkpoint.is_peft: false`；这里的 false 表示保存完整模型，并不关闭原仓 PEFT LoRA。只保存 LoRA 不能恢复同一个随机底座。已有完整原仓 checkpoint 可在构建后用 `load_upstream_checkpoint()` 严格载入；它不是原仓 adapter-only 文件的加载入口。

`save_upstream_lora()` 接受已经聚合为完整普通 tensor 的 state dict，按原仓前缀规则导出 adapter。它会拒绝尚未聚合的分片张量。该文件可用于原仓的 `lora_checkpoint`，但不能代替完整训练恢复。

本次没有接入原仓 Trainer、Accelerate/FSDP 初始化或 HyperParallel 原生 LoRA。推理、Qwen 文本分支、TP/CP/PP、编译优化和全尺寸训练的精度认证不在当前验收范围内。
