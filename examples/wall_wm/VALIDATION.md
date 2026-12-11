# 本次迁移的验证记录

## 验证范围

使用真实机器人样例和本地已有 tokenizer；没有下载模型权重。模型随机初始化，LoRA 保留原仓的 PEFT 配置、注入 API 和 state-dict 命名。FP32 初始化、BF16 前向、FP32 梯度归约。此记录是功能接入验证，不是模型效果或长跑收敛认证。

| 检查 | 结果 |
| --- | --- |
| 原仓 PEFT 0.17.1 与接入环境 PEFT 0.18.1 的小模型对照 | 初始化参数、输出、梯度逐位一致 |
| 30 层原生视频/动作耦合图的 CPU 前后向 | 通过；冻结动作塔仍向视频 LoRA 回传梯度 |
| 缩窄宽度、保留全部层数的四卡 FSDP | 两步训练及完整 DCP 保存通过 |
| 完整宽度四卡真实样例训练 | 单步更新及完整 DCP 保存通过；loss=0.545442，grad_norm=0.00123934 |
| 完整宽度训练显存 | rank 0 峰值分配约 25.52 GiB，保留约 26.94 GiB |
| 完整 checkpoint 的 LoRA 核对 | 每个 rank 有 840 个 A/B 分片、420 个 B 分片，其中 300 个 B 分片已更新；数值均有限 |
| 从第 1 步恢复至第 2 步 | loss、梯度范数与连续训练日志一致；全部模型张量逐位一致 |
| 恢复后的优化器状态对照 | 最终代码复测仅 3 个矩张量有差异，最大绝对误差 1.78e-15；其余一致 |
| DiT、Wan 数据、注册导入和 FSDP 包装回归 | 138 项通过 |
| 最终模型/Trainer/FSDP 主机初始化相关测试 | 118 项通过 |
| 新接入层 pylint、Python 编译、shell 语法、文档目录校验 | 通过 |

恢复对照来自缩窄宽度的四卡模型，不将其等同于完整宽度的数值认证。完整宽度模型的参数量为 14,099,028,720，其中可训练 LoRA 参数为 52,101,120。完整模型单步训练和约 56.8 GB checkpoint 保存均已完成，进程正常退出。

## 修复的框架接入问题

- DiT Trainer 支持配置模型自身的 scalar loss，并仅缩放一次；未配置 loss_fn 时保留原 Wan 的 MSE 路径。
- Provider 可提供 optimizer global step；机器人嵌套数据结构由原仓预处理接收。
- DiT 的 Adam 状态初始化保留 DTensor 分片布局，修复保存后无法恢复的问题；采用主 Trainer 已有的 `zeros_like` dispatch 规则。
- 通用 DiT 构建允许显式 CPU 初始化，保留跨塔参数复制与 LoRA B 零初始化。
- FSDP 对普通主机参数先切片、再传输本 rank 分片。首次完整模型检查曾在包装阶段因完整源参数与分片同时驻留而 OOM，该问题已修复；dtype 和版本保持不变。

## 版本和边界

CANN 8.5.0、Python 3.11.10、torch 2.6.0、torch_npu 2.6.0.post5.dev20260122、torchvision 0.21.0、datasets 3.0.1、pyarrow 22.0.0、pandas 2.0.3 均保持原环境版本。lerobot 原环境未安装，本次也未安装。额外依赖放在独立虚拟环境；原训练环境不变。

完整 `tests/ut/core/fully_shard` 为 269 项通过、1 项失败。失败是未修改的 `test_reduce_scatter_pack_source_dtypes_and_strides`，调用当前 torch 2.6 的 `_chunk_cat` 处理非连续 BF16 输入时触发 view/stride 错误；用 HEAD 原始 `param_group.py` 独立复现同样错误。当前配方关闭 comm_fusion，没有修改这个原有兼容问题。

尚未进行新的 1000-step 长跑、跨卡数恢复、TP/CP/PP、编译优化或完整模型对原仓的逐步精度认证。训练配方和恢复命令见 [README.md](README.md)。
