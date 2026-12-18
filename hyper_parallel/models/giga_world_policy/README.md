# GigaWorld-Policy 训练接入指南

GigaWorld-Policy（GWP）是一个基于 Wan2.2 TI2V-5B 的 MoT 策略模型：视频视觉分支和
动作专家分支共享联合注意力，使用 flow matching 训练视觉与动作目标。
本目录提供面向 HyperParallel `DiTTrainer` 的适配层，不复制 GWP 上游模型代码；
模型图、数据预处理与 loss 数学来自本地 `giga-world-policy` 仓库。

当前配方面向单机 8 张昇腾 NPU，使用 DP8 + FSDP2，full-parameter 训练。

## 1. 目录结构

```text
hyper_parallel/models/giga_world_policy/
├── configuration_giga_world_policy.py   # 模型配置、dtype 校验、YAML 加载
├── modeling_giga_world_policy.py        # GWP wrapper：VAE 前向、flow matching、原生 loss
├── adapter/
│   ├── registration.py                  # 自动发现注册，不修改 registry
│   ├── provider.py                      # 构造模型、校验并行轴、注入 global_step
│   ├── data.py                          # 原生 WAMLeRobotDataset/Transform 适配
│   ├── loss.py                          # 提取标量 total loss
│   ├── fsdp.py                          # 按 block/实际调用边界声明 FSDP 单元与顺序
│   └── initialization.py                # meta 物化后的随机初始化与 Wan 权重加载
└── recipes/
    ├── model.yaml                       # 模型结构与训练目标参数
    ├── train.yaml                       # Trainer、数据、优化器和并行配置
    └── run.sh                           # torchrun 启动脚本
```

## 2. 前置条件

- 一个可工作的 `giga-world-policy` 仓库 checkout，且其 `third_party` 子仓库
  (`giga-datasets`、`giga-models`、`giga-train`) 已就绪；
- Wan2.2 TI2V-5B Diffusers 目录下的 `transformer/` 与 `vae/` 权重；
- Agilex LeRobot 数据集、`norm_stats_delta.json` 以及 T5 embedding 文件；
- 与 `torch_npu` 匹配的 CANN 环境，以及 HyperParallel 依赖环境。

GWP 依赖由外部仓库提供，本目录不会自动安装依赖或下载权重、数据。

## 3. 配置

编辑 [recipes/model.yaml](recipes/model.yaml) 中的权重路径，以及
[recipes/train.yaml](recipes/train.yaml) 中的数据集路径。默认配置文件使用
占位路径，直接启动前必须替换为本地实际路径。

关键配置：

| 配置项 | 作用 |
| --- | --- |
| `dataset._target_` | `GigaWorldPolicyDataset`，保留原生数据变换与 collator |
| `dataloader.get_batch._target_` | `GigaWorldPolicyBatch`，声明 offline 数据源 |
| `loss_fn._target_` | `GigaWorldPolicyLoss`，使用模型返回的标量 total loss |
| `training.init_device: meta` | 先建立 meta 图，再分片物化并恢复原生初始化 |
| `fsdp_config.forward_prefetch_depth: 2` | 按 `fsdp_execution_order` 预取后续单元 |
| `fsdp_config.comm_fusion: true` | 融合小梯度集合通信 |
| `fsdp_config.requires_grad_sync: false` | 在最后一个 micro-step 统一触发梯度同步 |

当前适配只支持 DP/FSDP/HSDP 和 full-parameter 路径；`prepare()` 会拒绝 TP/CP/EP/PP
以及非空 PEFT 配置。

## 4. 启动

```bash
export GWP_ROOT=/path/to/giga-world-policy
export PYTHON=/path/to/venv/bin/python
bash hyper_parallel/models/giga_world_policy/recipes/run.sh
```

脚本会设置 `PYTHONPATH` 指向 `GWP_ROOT` 及其 `third_party` 目录，并以
`torch.distributed.run` 启动 8 个进程。可通过环境变量覆盖：

- `HP_ROOT`：HyperParallel 仓库根目录，默认根据脚本位置推导；
- `GWP_ROOT`：GigaWorld-Policy 仓库路径，必填；
- `PYTHON`：训练 Python 解释器，默认 `python3`；
- `NPROC`：进程数，默认 `8`；
- `TRAIN_CONFIG`：训练 YAML，默认 `recipes/train.yaml`。

如果外部仓库需要额外的 `PYTHONPATH`（例如本地依赖 stub），在启动前把它加入
`PYTHONPATH` 或使用自建的 wrapper 配置，不要写入仓库脚本。

## 5. 实现说明

- 模型外层 `GigaWorldPolicyForActionTraining` 复用上游
  `CasualWorldActionTransformer_MoT`；冻结 VAE 放在 FSDP 模块树外，仅做无梯度编码；
- `adapter/fsdp.py` 将 30 个 MoT block 以及 `patch_embedding`、`condition_embedder`、
  `action_condition_embedder`、`state_encoder`、`action_encoder`、`action_decoder`
  声明为独立单元，共 36 个 FSDP 单元；
- `adapter/initialization.py` 在 meta 物化后重放原生随机初始化（RMSNorm、线性层、
  scale/shift table、RoPE 非持久 buffer），然后按原生规则把 Wan dense 权重加载进
  visual/action 分支；
- 训练前向保持原生 flow matching：视觉目标为 `noise - latents`，动作目标为
  `noise - action`，总 loss 为 `visual_loss + action_loss`，诊断 sub-loss 通过
  `extra_metrics` 记录，不重复计入优化目标。

## 6. 回测结果（参考）

本机 8×Ascend 910B1、global batch 64、micro batch 8、20 个 step 的对比结果：

| 指标 | 原生训练栈 | HyperParallel | 变化 |
| --- | ---: | ---: | ---: |
| 稳态 step | 3.882 s | 1.940 s | 2.00× |
| 吞吐 | 16.49 samples/s | 32.99 samples/s | 2.00× |
| MFU（MoT 训练计算） | 3.81% | 7.62% | +3.81 pp |

固定 batch/seed 的精度对齐：visual loss 偏差 0.026%，action loss 偏差 1.65%。
以上数字为框架适配与优化器配置（原生 `CAME8Bit` 对比本配置 `AdamW`）的综合结果，
不能全部单独归因于 HyperParallel 框架；严格拆分需要在相同优化器下补做对照。
MFU 按实际 MoT 分支 token 数估算（visual 240 / action 49 / text 64），
仅统计可训练 transformer 主体，不含冻结 VAE 前向与数据预处理。
