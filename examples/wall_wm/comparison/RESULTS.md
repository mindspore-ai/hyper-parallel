# WALL-WM 四卡 100 步确定性差异诊断

日期：2026-12-10。原仓 DDP 和 HyperParallel FSDP 均完成完整模型的 100 个 optimizer step，退出码均为 0。
400 组对应的 rank／step 输入 SHA256、随机种子及学习率全部一致，800 条指标记录均为有限值。

四卡平均 loss 的最大绝对差为 **1.56082e-4**，最大相对差为 **0.0160952%**；裁剪前梯度范数的最大相对差为 **0.146251%**。
本轮是差异诊断，没有设定正式精度验收阈值。

## 比较口径

| 项目 | 本轮设置 |
| --- | --- |
| 模型 | 完整原仓图：DiT 3072 维／30 层，动作分支 1536 维／30 层，完整 UMT5 和 VAE |
| 参数量 | 总计 14,099,028,720；可训练 LoRA 52,101,120；840 个 A/B 张量 |
| LoRA | 原仓 PEFT 注入方式；HyperParallel `peft: null` |
| 并行 | 原仓 DDP 4 卡；HyperParallel FSDP shard 4；两次均用物理卡 0–3，顺序运行 |
| batch | 每卡 micro batch 1，global batch 4，梯度累积 1 |
| 监督 | 沿用 `ignore_video_loss: true` 的动作监督配置，梯度通过视频特征更新 DiT LoRA |
| 优化器 | 各工程真实 AdamW，LR 1e-4 恒定，betas=(0.95, 0.999)，eps=1e-8，weight decay=0.01 |
| 裁剪 | max norm=1.0，记录裁剪前范数 |
| 初始权重 | 相同本地完整 checkpoint，严格加载全部 3680 个 state key；双方新建优化器和 scheduler，从 step 0 开始 |
| 权重来源 | 之前随机初始化模型训练 1 步产生的本地 `full-host-sharded-checkpoints/global_step_1`；没有下载预训练权重 |

公共权重 SHA256：
`e6c69477f64a5b076627e5f5b6d91de6750fb072a10f1cd6929be96ada0093ee`。
这是模型权重暖启动，未恢复旧 optimizer／scheduler／训练步数；不是从随机初始化 step 0 重跑，也不是完整状态续训。

双方 LoRA 主参数均为 FP32。原仓冻结参数为 BF16，前向启用 BF16 autocast；HyperParallel 保持 FP32 主参数，通过 FSDP 将前向参数转换为 BF16，梯度使用 FP32 归约，外层 autocast 关闭。
这些路径不能仅凭“都用 BF16”就视为逐算子精度完全相同。

原仓先对真实机器人样例进行一次公共预处理，分别保存四个 rank 的 latent、文本 context、动作、mask 等输入。
100 步重放这些预处理结果，每步生成新的对齐视频噪声，再在前向前重置 Python、NumPy、CPU、NPU RNG。
这次比较覆盖公共预处理后的模型训练、梯度同步、裁剪、优化器及 scheduler，不验证 tokenizer／数据加载／预处理的等价性。

## 确定性设置

- `HCCL_DETERMINISTIC=true` 在创建进程组之前设置。
- 每个前向调用前启用 `torch.use_deterministic_algorithms(True, warn_only=False)`，关闭 HF32。
- `PYTHONHASHSEED=42`，初始化 seed=42，`CLOSE_MATMUL_K_SHIFT=1`，`FLASH_ATTENTION_DETERMINISTIC=1`。
- 对零起始 step `s` 和 rank `r`，视频噪声 CPU generator seed=`800000+4*s+r`，模型随机数 seed=`900000+4*s+r`。
- 每条运行记录实测 `deterministic=true`、`warn_only=false`；两边均未遇到确定性算子异常。

严格确定性与跨工程数值逐位一致是不同要求。单次 100 步对照也不能证明完整训练重复运行的可重复性。

## 100 步统计

loss 按四个 rank 的 local loss 算术均值比较。梯度范数是各工程返回的裁剪前全局范数；两个工程在所有步骤中的 rank 间范数差均为 0。
相对差使用 `abs(hyper-reference)/abs(reference)`。

| 指标 | 100 步均值 | 100 步最大值 |
| --- | ---: | ---: |
| 四卡平均 loss 绝对差 | 4.36381e-5 | 1.56082e-4 |
| 四卡平均 loss 相对差 | 0.00428097% | 0.0160952% |
| 裁剪前全局梯度范数绝对差 | 9.01098e-6 | 4.46029e-5 |
| 裁剪前全局梯度范数相对差 | 0.0394422% | 0.146251% |

| Step | 原仓四卡平均 loss | HyperParallel 四卡平均 loss | 绝对差 |
| --- | ---: | ---: | ---: |
| 1 | 1.8096542656421661 | 1.8095714151859283 | 8.28505e-5 |
| 100 | 0.5090199839323759 | 0.5090892687439919 | 6.92848e-5 |

400 对 local loss 的最大绝对差为 5.88179e-4，逐位完全相等的 local loss 对数为 0。
原仓／HyperParallel 最大梯度范数分别为 0.0609377／0.0609282，均低于裁剪阈值 1.0，因此本轮未触发有效裁剪。
首步前向已经出现 loss 差异，不能将全部差异归因于训练后的梯度归约顺序。

## 补充前向控制实验

使用空闲物理卡 4，完整模型、公共初始权重、主对照 rank 0／step 1 的相同输入和 seed，仅做前向，不更新参数。
底层 `ALLOW_INTERNAL_FORMAT` 选项值通过当前 torch_npu 的实际配置接口核实。

| 控制条件 | local loss |
| --- | ---: |
| 原仓：FP32 LoRA＋BF16 AMP，内部格式开启 | 1.9727108478546143 |
| 原仓：FP32 LoRA＋BF16 AMP，内部格式关闭 | 1.9727108478546143 |
| 原仓：恢复内部格式并重复第一次前向 | 1.9727108478546143 |
| 原仓：LoRA 前向参数转 BF16、关闭 AMP、内部格式关闭 | 1.9726980924606323 |
| 主对照 HyperParallel rank 0／step 1 | 1.9726980924606323 |

原仓标准路径及重复前向与原仓 DDP 首步完全一致。内部格式开关在这个点上没有改变 loss。
纯 BF16 的稠密原仓前向与 HyperParallel 首步完全一致，说明首步差异可通过前向精度路径复现和消除。
最后一个控制同时改变了 autocast 状态和 LoRA 前向 dtype，尚未将差异进一步分离到其中一个变量或具体算子。
它也未覆盖其余 rank、后续反向／归约／更新及完整 100 步重复运行；后续训练误差的独立归因仍需梯度和参数探针。

## 环境与证据

没有安装、升级或降级依赖，也没有进行权重下载。

| 受保护组件 | 两个环境 |
| --- | --- |
| Python | 3.11.10 |
| CANN | 8.5.0，V100R001C25SPC002B210 |
| torch | 2.6.0 |
| torch_npu | 2.6.0.post5.dev20260122 |
| torchvision | 0.21.0 |
| lerobot | 未安装，保持原状 |
| datasets／pyarrow／pandas | 3.0.1／22.0.0／2.0.3 |

原仓现有 Transformers／PEFT 为 4.49.0／0.17.1；HyperParallel 现有版本为 5.11.0／0.18.1，本轮均未修改。
原仓 HEAD 为 `737e5d28…`，HyperParallel HEAD 为 `bb510620…`；完整 revision 和 tracked diff 哈希见环境 JSON。

证据目录：`/cache/l00603389-wall-wm/deterministic-100/`。

- `comparison.json`、`comparison.csv`：完整统计、每步四卡均值及各卡原始 loss。
- `comparison.png`、`comparison.svg`：未平滑的 loss／梯度范数与绝对差曲线。
- `reference/metrics-rank{0..3}.jsonl`、`hyper/metrics-rank{0..3}.jsonl`：800 条原始指标及 400 对输入校验。
- `reference.log`、`hyper.log` 和对应 `.exitcode`：成功运行日志和退出状态。
- `forward-controls/forward-controls.json`、`forward-controls.log`：四个补充控制条件及结果。
- `common.json`、`initial-rank*.json`、环境 JSON、配置 YAML：公共权重和运行配置证据。
- `worker-executed.py`、`run-executed.sh`、`executed-source-sha256.json`：本轮实际执行入口和源码校验记录。

可复用入口见本目录 [README.md](README.md)。当前脚本清理了未使用导入和一项本版 torch_npu 忽略的 BF16 归约属性写入，数值设置不变；实际运行快照保留在上述证据目录。
本次结论适用于这份完整模型配置、公共预处理输入及 100 步窗口。
