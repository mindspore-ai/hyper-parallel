# WALL-WM 训练指南

WALL-WM 联合建模视频和机器人动作。本目录提供基于 Wan2.2 TI2V 5B 的视频 DiT、
UMT5、VAE 和动作 Transformer，通过 HyperParallel 通用 `DiTTrainer` 训练。
来源仓库、版本、迁入文件对应关系和修改声明见 [NOTICE.txt](NOTICE.txt)。
本目录附带上游完整的 [Apache 2.0 许可证](LICENSE.txt)，
CLIP、open_clip、CameraCtrl 等来源及适用许可见 [第三方声明](THIRD_PARTY_NOTICES.txt)。
分发本目录或构建发布包时，应同时保留上述三个声明文件及源码中已有的第三方署名。
外部下载的权重、tokenizer 和数据遵循各自的许可，需按实际交付内容单独核对。

当前配方面向单机 8 张昇腾 NPU，默认随机初始化、full SFT，运行 50 次更新。

| 运行方式 | 需要什么 | 启动入口 |
| --- | --- | --- |
| 单机 8 卡训练 | 本地 tokenizer、xDataset 配置及对应机器人数据 | [单机 8 卡](#单机-8-卡) |
| 首步启动检查 | 相同环境与数据，只运行 1 次更新 | [先检查一个训练步](#先检查一个训练步) |
| 50 步精度复跑 | 公共初始权重、逐步数据/RNG 和原生基线 | [精度复跑](#精度复跑) |

## 1. 目录结构

```text
hyper_parallel/models/wall_wm/
├── README.md                      # 模型、训练和验证说明
├── NOTICE.txt                     # 上游版权、来源和提交版本
├── LICENSE.txt                    # 上游 Apache 2.0 许可证全文
├── THIRD_PARTY_NOTICES.txt        # 第三方来源、版权及 MIT 许可全文
├── configuration_wall_wm.py       # 模型配置、默认值及 YAML 覆盖
├── modeling_wall_wm.py            # 通用 Trainer 使用的模型与 forward 输出
├── modeling/                      # DiT、动作塔、UMT5、VAE 及原生训练计算
├── pipeline/                      # 模型构造、预处理、提示词编码和 scheduler
├── ops/                           # RMSNorm、RoPE 的公共融合算子适配
├── adapter/                       # 注册、构建、数据、loss、FSDP 和 checkpoint 适配
├── utils/                         # 数据、动作数学、相机、权重及初始化辅助函数
├── recipes/
│   ├── train.yaml                 # Trainer、数据、优化器和并行配置
│   ├── model.yaml                 # 模型结构、训练目标和预处理参数
│   └── run.sh                     # 使用 torchrun 启动 8 个训练进程
└── images/
    └── precision_performance_50steps.png  # 历史 50 步精度与性能综合图
```

从 [训练配置](recipes/train.yaml) 入手修改运行参数。
[模型配置](recipes/model.yaml) 提供模型及预处理设置，未填写的模型参数使用
`WallWMConfig` 的默认值；`model.config.model_kwargs` 再覆盖模型 YAML 中的同名参数。

## 2. 原始模型与高性能实现

本地实现保留原生网络、视频/动作 flow matching、预处理和 PEFT LoRA 参数名。
训练统一走 `scripts/train_dit.py → DiTTrainer`，由通用框架管理优化器、数据并行和 FSDP。
WALL-WM 网络代码不需要原工程加入 `PYTHONPATH`；数据读取仍需安装 xDataset。

| 模块 | 本工程实现 | 保留的计算语义 |
| --- | --- | --- |
| RMSNorm | `ops/norm.py` 调用公共 `rms_norm_fp32_affine` | FP32 归一化及 affine 计算，随后恢复输出 dtype |
| RoPE | `ops/rope.py` 调用公共 `rope` | 原生频率格式、交错布局、FP32 计算及未旋转的尾部维度 |
| FSDP 包装 | `adapter/fsdp.py` 声明执行单元 | 视频 DiT 按 block 包装，动作塔和文本编码器按实际调用包装 |
| Loss | `adapter/loss.py` 提取 `total_loss` | action/video 诊断值不重复加入优化目标 |

`ops.rms_norm`、`ops.rope` 选择算子后端；`fsdp_config` 管理分片、参数保留和预取。
当前配方将两种算子后端均设为 `torch_npu`。
VAE 的 `encode()` 绕过自身根 `__call__`，其参数由外层根 FSDP 管理。

多卡构造使用通用 meta 延迟初始化：先建立模型结构和所需的原生 PEFT 模块，
再分片、物化参数，由模型自身的 `initialize_weights()` 恢复跨塔插值复制、
view-attention 克隆、指定层置零及 LoRA 初始化。插值按单个源参数临时聚合并在 CPU FP32 上计算，
不先创建完整 CPU 模型。无需配置 `model.init_device: cpu`。

默认配方使用 full SFT。启用原生 LoRA 时，仍保持 Trainer 的 `peft: null`，避免第二次注入；
模型侧的 `lora_base_model`、`lora_target_modules` 和 `lora_rank` 控制原生 PEFT。
若冻结动作塔但需要动作 loss 回传到视频侧，应使用 `detach_video_features: false`。

## 3. 准备环境和数据

### 环境

先用 `npu-smi info` 确认 8 张卡可见，并激活与 PyTorch、`torch_npu` 匹配的 CANN 环境。
环境安装步骤见 [开发环境指南](../../../docs/installation.zh.md#5-用-uv-管理开发依赖)。
WALL-WM 还需要 Transformers、PEFT、einops、ftfy、regex、safetensors，
以及提供 `x2robot_dataset_v2` 的 xDataset 环境。

在已准备好依赖的环境中，从仓库根目录安装当前工作树并确认导入路径：

```bash
pip install -e .
python -c "import hyper_parallel; print(hyper_parallel.__file__)"
```

下面所有命令均从仓库根目录执行。启动脚本也会自动切换到仓库根目录。

### 模型和数据

当前配方使用 `random_init: true`，构造完整模型但不下载预训练权重。
需提前准备本地 tokenizer，以及 xDataset YAML 引用的视频、动作、episode 和统计文件。

| 配置项 | 含义 |
| --- | --- |
| `model.config.model_kwargs.tokenizer_path` | 本地 Hugging Face tokenizer 目录 |
| `dataset.config_path` | xDataset 数据配置 YAML |
| `dataset.data_root` | 数据 YAML 中相对路径的解析根目录 |
| `model.config.train_config_path` | WALL-WM 模型及预处理配置 |

本机默认数据配置为 `data_action_minimal_npu_sft_repeat64.yml`，重复采样一个真实 episode。
在当前 8 卡、每卡 batch=4 的配置下，每个 epoch 为 8 次更新。
该入口读取多模态机器人数据，不能直接用普通文本 JSONL 替换。

已提交配置中的路径相对于仓库根目录；本机 tokenizer 和数据路径绑定现有本地资产，
迁移机器时需修改 YAML 中的路径。启动脚本不自动安装依赖或下载数据、权重。

## 4. 快速开始

### 单机 8 卡

```bash
bash hyper_parallel/models/wall_wm/recipes/run.sh
```

当前配置的主要参数如下，完整值以 [train.yaml](recipes/train.yaml) 为准。

| 参数 | 默认值 |
| --- | --- |
| 训练更新数 | 50 |
| 每卡 micro batch / 全局 batch | 4 / 32 |
| 随机种子 / 确定性计算 | 42 / 开启 |
| TP / CP / PP / EP | 均为 1 |
| FSDP 分片度 | 8 |
| FSDP 参数 dtype / 梯度归约 dtype | BF16 / BF16 |
| `model_init_dtype` | FP32 |
| 前向 / 反向后重新分片 | 均为 `false`，保留已聚合参数 |
| 前向 / 反向预取深度 | 2 / 0 |
| 优化器 | AdamW，初始学习率 `7e-5`，余弦衰减至 `1e-5` |
| 重计算 | 原生视频 block 重计算开启；通用 `activation_checkpoint.mode: off` |
| Profiling / 内存快照 / checkpoint 保存 | 均关闭 |

脚本固定启动 8 个进程。修改卡数时需要同步调整启动进程数、可见设备、FSDP 分片度和 batch 配置；
当前提供的是已经验证的 8 卡用法。

### 先检查一个训练步

```bash
bash hyper_parallel/models/wall_wm/recipes/run.sh --training.train_iters=1
```

该命令验证初始化、数据预处理和一次训练更新。学习率计划也会按 1 步构建；
它不替代 50 步精度或稳态性能测试。

### 使用其他本地环境和数据

在 [train.yaml](recipes/train.yaml) 中修改以下字段，路径指向已存在的本地资产；
其中 `dataset.config_path` 指向 xDataset 配置。

```yaml
model:
  config:
    model_kwargs:
      tokenizer_path: ./assets/wall_wm/tokenizer
dataset:
  data_root: ./datasets/wall_wm
  config_path: ./datasets/wall_wm/train.yaml
```

```bash
bash hyper_parallel/models/wall_wm/recipes/run.sh
```

运行前激活已安装依赖的 Python 环境，脚本使用当前 `PATH` 中的 `python`。
也可用 `TRAIN_CONFIG` 指定其他完整 Trainer YAML。
训练参数由 YAML 管理；临时调试可在脚本后追加 `--training.train_iters=1` 等覆盖参数。
日志固定保存到仓库根目录的 `output/hyper.log`，其中包含解析后的配置，每次启动覆盖该日志；
脚本直接返回训练命令的退出码。checkpoint、profiling 和内存快照的保存路径分别由 YAML 配置。

### GC 与 checkpoint

通用 GC callback 在训练开始时关闭 Python 自动 GC，直至进程退出。
`training.gc_steps: 0` 关闭 callback 的手动收集；当前设为 `100`，
在完成第 100、200……次更新后调用 `gc.collect()`。初始化或退出时的显式清理独立保留。
默认 50 次更新不会触及周期性收集边界。

当前 `checkpoint.save_ckpt: false`。需要断点恢复时，应通过通用 checkpoint 流程保存完整模型、
优化器、训练状态及各 rank 的 RNG/数据游标，并保持 `checkpoint.is_peft: false`。
随机初始化底座不能只靠 LoRA 文件恢复；`is_peft: false` 不会关闭模型侧原生 LoRA。

模型保留 `load_upstream_checkpoint()` 作为已物化、未分片模型加载完整原生 state dict 的辅助方法。
原生 LoRA 导出使用 `adapter/checkpoint.py` 中的 `save_upstream_lora()`，
调用前需将分片聚合为完整普通 tensor。导出的 adapter 不能替代完整训练恢复。

## 5. 验证

### 当前接入与精简回归

| 检查 | 范围 | 结果 |
| --- | --- | --- |
| 模型单测 | 配置、PEFT、算子边界、meta 初始化及重计算 | 6 项核心用例通过 |
| CPU 对照 | 缩小宽度、保留 30 层；普通初始化和 meta 初始化 | 参数、buffer、RNG、loss、梯度和一次 AdamW 更新均与精简前一致 |
| 两卡 FSDP 对照 | 缩小宽度模型，2 次更新，合成输入 | loss 及初始化、更新后的全部参数分片哈希一致 |
| 完整 8 卡配方 | batch=4、GBS=32，真实数据，1 次更新 | 精简前后日志中 loss 均为 `0.160211`，裁剪前梯度范数均为 `0.205202` |

运行模型单测：

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python -m pytest -q tests/ut/auto_models/models/wall_wm
```

### 历史 50 步精度与性能对比

原生 wall-wm 为基线，两边使用同一份完整初始权重和相同的原始数据/RNG 回放，
固定 8 卡、每卡 batch=4、GBS=32、seed=42，并启用确定性计算。
两边均关闭 profiling 和内存快照。下表记录融合算子、GC100 配方的历史结果。

| 指标 | 最大绝对差 | 最大相对差 |
| --- | ---: | ---: |
| Loss | 0.0009765625 | 0.07832420% |
| 裁剪前全局 L2 梯度范数 | 0.0064239502 | 0.16591497% |

Loss 对比使用 8 个 rank 实际局部 total loss 的统一离线均值，避免原生日志 BF16 规约舍入混入统计。
图中差值均为“原生基线 − HyperParallel”，保留正负号。历史结果存在非零差值，未新增精度阈值。

性能取预热 10 步后的第 11–50 次更新，每次更新按最慢 rank 统计。
Compute-window 包含模型预处理、FSDP 前后向、梯度裁剪、优化器和 scheduler，
排除回放读取、哈希校验及输出。

| 指标 | 原生 wall-wm | HyperParallel GC100 | 变化 |
| --- | ---: | ---: | ---: |
| Compute-window Throughput（全局 samples/s） | 8.727 | 11.412 | +30.77% |

这是两个工程配方的比较：原生使用 full-shard 策略，HyperParallel 保留已聚合参数。
该比例不代表单独的融合算子收益或 MFU 提升，也不是端到端数据加载吞吐。

![历史 50 步视频和动作 loss、裁剪前梯度范数、带符号差值及计算窗口吞吐](images/precision_performance_50steps.png)

历史实验先于 meta 初始化及原生 SP 清理。结构精简后的完整 50 步尚未复跑，
上图不替代当前版本的长稳精度、断点恢复或正式精度验收。

### 精度复跑

本机保留了完整实验资产及复跑入口。下面路径相对于仓库根目录：

```bash
EVIDENCE_ROOT=../../../../../../../cache/l00603389-wall-wm/precision-perf-gc100-50steps-20261213-140623
python "$EVIDENCE_ROOT/reproduce.py"
```

该入口新建实验目录，使用共享完整初始权重、逐步原始数据和 RNG，
通过 `scripts/train_dit.py` 重跑 HyperParallel 50 步，再与保存的原生基线比较。
输出包含 `precision_report.txt`、`performance_report.txt` 和 `combined_comparison.png/.svg`。
这些外部资产不随仓库分发，迁移机器需同时准备公共权重、回放数据及原生基线。

同一 seed 下，meta/设备初始化的随机权重不保证与历史 CPU 初始化逐位一致；
严格精度对比需使用相同初始权重。普通启动命令没有上述回放控制。

## 6. 限制与后续计划

当前训练配方面向单机昇腾 NPU 的 DP/FSDP。provider 拒绝 TP、CP、PP、EP 大于 1 的配置。
原生 SP/USP 进程组、通信分支和开关已移除，长序列 CP 需要通过通用并行接口重新适配。
Qwen 编码器、GPU、多机、推理、Codegen 和编译优化未纳入当前配方验证。

遇到启动问题时，先检查 Python 导入路径、可见卡数、本地 tokenizer、xDataset 安装及数据 YAML 中的资产路径。
通用问题可参考 [HyperParallel FAQ](../../../docs/faq.zh.md)。
