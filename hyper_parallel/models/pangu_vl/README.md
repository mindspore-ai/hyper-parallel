# PanGu 200BVL A5 迁移与训练验证指南

本目录通过 HyperParallel 模型工厂接入 PanGu 200BVL。参考实现为 `pangu_sophon_pytorch` 的
`2afd36576`，配置位于 `config/vlm/200BVL_A5/`。以 `model_200BVL_A5_seq_16K.yaml` 为模型基准，
同名前缀的 `_train.yaml` 和 `_device_D_accelerate.yaml` 分别定义训练与加速策略。任务名含 32K，
实际位置上限和编码序列长度均为 16384。

首次运行建议先做单卡合成图文检查，再跑 `run_a5.sh 8`。64 卡和 256 卡的 41 层配置已完成 meta 构建和容量核算，尚未跨机实测。
八卡合成图文更新、FP8 对齐检查和 profiler 采集均有独立入口，验证范围见第 5 节。

## 本次主仓迁移验证状态

本目录已从私仓集成复制到 `feat/pangu-lego-8p`，并 rebase 到主仓 `upstream/master` 提交
`55584f6df180c3d4ce125c0d90e1e6decd394c9a`。当前主仓验证包括 23 个 PanGu 单元测试、单卡 NPU
tiny smoke、8P 语言和合成图文训练、FP8 对齐检查，以及 8P、64P、256P 的 meta 容量预检。8P
20 步合成图文运行最终 CE 为 `12.7472391`，Torch 峰值为 `52.86 GiB/卡`。两组 8P
profiler 已导出 msprof 文本结果。初次占卡导致的 HBM OOM 和一次 HCCL 端口冲突属于环境事件，
私仓历史 README 中的 20 步和 52.68 GiB 记录仍不作为本分支的验证结果。

## 1. 目录结构

```text
hyper_parallel/models/pangu_vl/
├── README.md                     # 迁移范围、运行方法和验证结果
├── __init__.py                   # 模型包入口
├── pangu_vl_spec.py              # 注册架构、模型标识和分片规则
├── configuration_pangu_vl.py     # 完整模型及裁剪配置
├── modeling_pangu_vl.py          # 模型工厂、图文回填、MTP 和损失
├── attention.py                  # MLA、SWA、CLA、位置编码和视觉塔
├── decoder.py                    # 解码层、双模态路由、辅助损失和重计算
├── memory.py                     # mHC 四流混合和 Engram 记忆
├── precision.py                  # 低精度配方和线性层替换
├── fused_experts.py              # 融合 FP8 专家计算
└── recipe/
    ├── pangu_vl.yaml             # 单卡小模型和优化器配置
    ├── run.sh                    # 启动 smoke.py
    ├── a5_8p.yaml                # 单机八卡 10 层，EP8
    ├── a5_64p.yaml               # 八机 64 卡 41 层，EP32，专家复制两份
    ├── a5_256p.yaml              # 32 机 256 卡，完整 41 层，256 选 8
    ├── a5.py                     # YAML 入口、容量预检与训练
    ├── run_a5.sh                 # 单机和多机 torchrun 启动
    ├── run_a5_10l.sh             # A5 八卡 10 层原宽度训练验证
    ├── smoke.py                  # 合成图文单步训练
    ├── validate.py               # 单卡低精度对照与公共样本构造
    ├── parallel.py               # A5 并行、MegaMoE、多步训练及采集
    └── preflight.py              # 完整模型参数、显存下界和并行度预检
```

[模型单元测试](../../../tests/ut/models/pangu_vl/test_modeling_pangu_vl.py) 覆盖模型结构和关键计算逻辑。

## 2. 原始模型与已迁移模块

[模型注册](pangu_vl_spec.py) 将 `pangu_vl` 关联到 `PanguVLForConditionalGeneration`。
[单卡配方](recipe/pangu_vl.yaml) 通过 `load_model` 加载小模型。[多卡入口](recipe/parallel.py) 通过
`DistributedSetup` 传入设备拓扑和 FSDP2 策略。普通 TP 和 PP 均为 1，`--embedding-tp` 控制 Engram 的表行分片。

| PanGu 模块 | HyperParallel 对应实现 | 已迁移能力 |
|---|---|---|
| GPTModelWithMTP | [模型主体](modeling_pangu_vl.py) | 40 层主干和 1 层 MTP，视觉回填后移位、双归一化、拼接投影、共享输出头、30 软截断和 0.3 MTP 权重 |
| MLA、SWA、CLA 和多轴 RoPE | [LatentAttention](attention.py) | 64 头，Q/KV 秩 1280/512，滑窗、跨层共享 KV、局部分支、双 sink 和逐头门控，支持 CP 与 A5 sink FA |
| UNIT AnyRes ViT | [VisionTower](attention.py) | 24 层、16 头、宽度 1024，三轴位置编码、逐媒体双向注意力、2×2 合并和投影回填 |
| mHC 和 Transformer 层 | [StreamMixer](memory.py)、[DecoderBlock](decoder.py) | 四流残差、Sinkhorn、全流读出、分支前后归一化及重计算 |
| Engram | [NgramMemory](memory.py) | 完整配置在第 2、16 层使用 2–4 元哈希、文档边界和视觉掩码，支持带符号平方根门控及表行分片 |
| Router 和 MoE | [RoutedMLP](decoder.py) | 完整配置 256 选 8，1 个共享专家，双模态偏置、负载均衡、z-loss、EP 和 MegaMoE |
| FP8 训练 | [精度替换](precision.py)、[融合专家](fused_experts.py) | 量化 Q 下投影、非 CLA 的 KV 下投影、输出投影及稠密和专家 MLP。注意力上投影和 CLA 局部 KV 下投影保留 BF16 |
| 分布式训练 | [验证配方](recipe/parallel.py) | FSDP2、EP、CP、Engram 表并行、前后向预取、CPU 分片卸载和分块损失 |

## 3. 准备环境和数据

### 环境

从 HyperParallel 仓库根目录运行命令。按 [uv 安装指南](../../../docs/installation.zh.md) 或
[容器指南](../../../docker/OVERVIEW.zh.md) 准备环境。A5 上先加载匹配的 CANN、torch_npu 和
`omni_training_custom_transformer`，确认 HCCL 可用，低精度路径需要能编译 `cann_ops_nn` 扩展。

```bash
python -m pip install -e .
python -c 'import hyper_parallel; print(hyper_parallel.__file__)'
npu-smi info
```

### HyperMulticore 版本与 MegaMoE

[pyproject.toml](../../../pyproject.toml) 中的包版本为 `hyper-multicore==0.1.0.dev0`。
A5 MXFP8 MegaMoE 验证使用相邻源码仓库 `hyper-multicore` 的提交
`a7c35854abc3c5d2edb5a711bc5ceed72a0fa058`。开发包版本号无法唯一确定源码。
PanGu 在 FC2 前应用路由权重，旧提交 `716051a` 只支持该位置的 BF16 路径。
复现 MXFP8 时应同时核对源码提交、Python 导入路径和原生库来源。

```bash
(
  set -eu
  cd ../hyper-multicore
  git rev-parse HEAD
  test "$(git rev-parse HEAD)" = a7c35854abc3c5d2edb5a711bc5ceed72a0fa058
  bash build.sh --soc-list ascend950 --jobs 16
)
```

构建成功后，在每个启动训练的 shell 中加载同一份构建产物。

```bash
hmc_checkout="$(realpath ../hyper-multicore)"
source "$hmc_checkout/build/native/payload/hyper_multicore/lib/set_env.bash"
export PYTHONPATH="$hmc_checkout:${PYTHONPATH:-}"
python -c 'import hyper_multicore; print(hyper_multicore.__file__)'
```

### 模型和输入数据

仓内示例使用随机初始化和合成样本，无需下载 tokenizer、权重或训练集。

- input_ids 和 labels 为 [B,S]，标签未移位，忽略位为 -100。segment_starts 在文档起点置真。
  文档边界同时限制注意力、Engram、主头和未来 token 目标。传入方负责屏蔽不监督的位置。
- pixel_values 为 [B,P,6×patch_size²]，输入是已切分的 RGB 时空块，每连续四个块按 2×2 合并。
  patch_positions 为 [B,P,3] 的 THW 坐标，media_ids 为 [B,P]，每条媒体使用独立 ID。
  visual_mask 为 [B,S] 布尔张量，每行必须恰有 P/4 个占位。position_ids 推荐传入 [B,S,3]。
- 当前使用等长、无额外 padding 的预打包样本。图像解码、视频帧选择、动态分辨率和语言三轴位置生成在输入端完成。

## 4. 快速开始

### 单卡

```bash
python -m pytest -q tests/ut/models/pangu_vl
bash hyper_parallel/models/pangu_vl/recipe/run.sh
```

默认使用 FP32、5 层语言模型和 2 层视觉模型。脚本通过 TrainerConfig 构建模型及 Muon 与 AdamW，
检查有限损失、梯度和输出头更新，打印 `device`、`loss` 和 `grad_norm`。当前直接输入合成批次，未启动 VLMTrainer 数据管线。
训练端在每次优化器更新后调用一次 `model.update_router_bias()`。单卡使用 `ops.sinkhorn: native`，
A5 上启用融合 Sinkhorn 前需核实 ascend950 算子包能创建执行器。

### A5 八卡、64 卡和 256 卡训练配方

[八卡 YAML](recipe/a5_8p.yaml)、[64 卡 YAML](recipe/a5_64p.yaml) 和 [256 卡 YAML](recipe/a5_256p.yaml) 由 [a5.py](recipe/a5.py) 读取。
三组均使用 BF16、16K、TP1、PP1、CP8、真实路由、整层重计算和 sink FA。
使用完整 Engram 表（249631104 × 160），保留 3584 隐藏宽度、1792 专家宽度和 24 层视觉塔。
默认只运行合成语言输入，AdamW 学习率为 0.0002，20 次更新，不卸载，不做 FSDP 预取。
每个 CP 组共享一条输入，各 DP 组使用不同样本。

| 配置 | 单机 8 卡 | 8 机 × 8 卡 | 32 机 × 8 卡 |
|---|---:|---:|---:|
| 语言层数（含 1 层 MTP） | 10 | 41 | 41 |
| MoE 层 / Engram 表 | 6 / 1 | 37 / 2 | 37 / 2 |
| 路由专家 / Top-K / EP | 64 / 2 / 8 | 256 / 2 / 32 | 256 / 8 / 32 |
| 每层每卡计算的专家数 | 8 | 8 | 8 |
| 专家副本 / 专家 FSDP 分片 | 1 / 1 | 2 / 1 | 1 / 8 |
| DP / 全局批量 | 1 / 1 | 8 / 8 | 32 / 32 |
| 稠密 FSDP 分片 | 8 | 64 | 32 |
| Engram 行并行 / 额外表分片 | 8 / 1 | 64 / 1 | 64 / 2 |
| 静态存储估算（GiB/卡） | 47.24 | 52.65 | 11.68 |

256 卡配方保留 200BVL 完整模型规格。并行度和三类分片大小取自 PanGu Sophon 的
`config/vlm/200BVL_A5/model_200BVL_A5_seq_16K_device_D_accelerate.yaml`。
EP32 × 专家分片 8 决定最小规模为 256 卡。每卡每层常驻的专家 down 权重形状为
`[1, 3584, 1792]`，计算前聚合为 `[8, 3584, 1792]`。稠密权重有 8 份副本，Engram 表有 2 份副本。
本配方沿用合成数据和 BF16 AdamW 验证流程，尚未对齐生产批量、优化器、低精度和通信重叠策略。

64 卡采用两个 EP32 组，每组覆盖全部 256 个路由专家。专家副本通过 FSDP 的复制维同步梯度。
保持 `edp_shard_size: 1`，避免把每卡 8 个专家再切成 4 个。8 卡和 64 卡本地 down 权重均为
`[8, 3584, 1792]`。静态估算按模型全部参数、BF16 梯度和两份 BF16 AdamW 状态计算，
已计入专家复制，未计激活、通信、临时张量和对齐开销。

在仓库根目录启动单机训练。可用 `--steps 1` 检查单步，用 `--multimodal` 加入合成图像。
入口使用当前模型初始化，不加载跨仓对照权重。日志的 `ce` 为主头 CE 加 0.3 倍 MTP CE，
`seconds` 和 `peak_GiB` 分别取所有进程的最大耗时和 Torch 峰值分配。

```bash
bash hyper_parallel/models/pangu_vl/recipe/run_a5.sh 8
```

64 卡在八台机器分别执行下方命令。所有节点使用相同代码和环境，MASTER_ADDR 为各机可达的
0 号节点地址，MASTER_PORT 保持一致。每台机器的 NODE_RANK 分别设为 0 到 7。
启动前确认各节点 HCCL 网络与设备可用。

```bash
export MASTER_ADDR=10.0.0.1  # 替换为 0 号节点实际地址
export MASTER_PORT=29500
export NODE_RANK=0          # 每台机器使用不同编号
bash hyper_parallel/models/pangu_vl/recipe/run_a5.sh 64
```

256 卡在 32 台八卡机器上使用相同的环境变量，节点编号为 0 到 31。建议先执行单步检查。

```bash
bash hyper_parallel/models/pangu_vl/recipe/run_a5.sh 256 --steps 1
```

无需启动进程组即可检查模型形状和并行度，替换文件名可检查八卡和 64 卡配置。

```bash
python -m hyper_parallel.models.pangu_vl.recipe.a5 \
    --config hyper_parallel/models/pangu_vl/recipe/a5_256p.yaml --preflight
```

私仓历史记录曾报告八卡语言配方完成 20 步、Torch 峰值分配为 52.68 GiB/卡。本主仓分支已在
空闲设备上完成 8P 语言和合成图文 20 步验证，合成图文 Torch 峰值为 `52.86 GiB/卡`。
64 卡和 256 卡仍只完成离线预检，需要实测多机 HCCL、显存峰值和吞吐。profiler 原始数据保留在
`/tmp/pangu_validation_20261228_8p_519/profile_8p_ten` 和 `profile_8p_ten_prefetch2`。

### A5 单机八卡，10 层原宽度、每卡 8 专家、Top-2

按第 3 节准备环境，从仓库根目录执行。默认使用 BF16、真实路由、普通 EP 和 AdamW，
对单条 16K 合成图文样本做一次更新。检查八个 rank 的 `PASS`、有限损失和 `peak_MiB`。

```bash
bash hyper_parallel/models/pangu_vl/recipe/run_a5_10l.sh
```

`--ten` 保留原第 1–9 层和第 41 层 MTP。前 3 层和 MTP 为稠密层，第 4–9 层为 MoE。
第 2 层保留 Engram，第 9 层读取第 5 层的 KV。视觉塔保留 24 层，词表 151552，
隐藏宽度 3584，注意力 64 头，稠密 FFN 宽度 16128，专家宽度 1792。启用重计算和 sink FA。

| 项目 | 参考配置 | 八卡配置 |
|---|---|---|
| CP / TP / PP | 8 / 1 / 1 | 8 / 1 / 1，每条序列每卡 2048 个查询 |
| EP / 每层路由专家 / Top-K | 32 / 256 / 8 | 8 / 64 / 2 |
| 每卡专家 gate_up / down 权重 | 8 × 3584 × 3584 / 8 × 3584 × 1792 | 相同 |
| 路由权重 | 256 × 3584 | 64 × 3584 |
| Engram 表并行 | 64 | 8，表宽 160 |

FSDP2 稠密分片为 8，专家和表均无额外数据并行分片。每卡输入 token 数相同时，
均衡路由下每专家 token 数为原版的 1/4。脚本使用微批 1 以启用单文档 sink FA，参考微批为 2。
实际 GMM 行数还随路由变化，合成视觉输入的 token 数也与真实批次不同。

默认保留 249631104 × 160 的表，进程分配上限为 90%。显存紧张时可执行
`bash hyper_parallel/models/pangu_vl/recipe/run_a5_10l.sh --small-table`，
仅将表缩为 100608 × 160，保留投影形状，进程分配上限为 45%。两种配置可加 `--steps 10`。
按 BF16 权重、梯度和两份 BF16 AdamW 状态理想均分，分别需 47.24 和 10.06 GiB/卡。
这是 meta 参数核算的下界，未计激活、通信与临时张量。8P 合成图文实测 Torch 峰值为 `52.86 GiB/卡`，msprof HBM 使用约为 `81.39–81.93 GiB/卡`。

### 单机八卡，8 层原宽度裁剪版

`--eight compact` 保留语言层 1–6、9、41，重新编号后 CLA 第 7 层复用第 5 层的 KV。
隐藏宽度 3584，序列长度 16384，包含 4 层 MoE、1 层 Engram、MTP 和 24 层视觉塔。
相对 `--eight wide`，专家从 256 减至 32，仍选 8 个。两者的桶起点均为 4093，
Engram 表从 100608 × 160 缩为 100608 × 20，表参数量为 wide 的 1/8。

先按第 3 节加载 HyperMulticore，再依次执行两个独立进程组。以下命令使用 Bash 数组。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CPU_AFFINITY_CONF=1 OMP_NUM_THREADS=8
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
launch=(python -m torch.distributed.run --standalone --nproc-per-node=8
        -m hyper_parallel.models.pangu_vl.recipe.parallel)
compact=(--fsdp --ep 8 --cp 8 --embedding-tp 2 --eight compact --sink-fa)
"${launch[@]}" "${compact[@]}" --mega --recipe bf16 --steps 1
"${launch[@]}" "${compact[@]}" --mega --recipe fp8_block_2d_fused --steps 1
```

- 默认使用真实路由，无 CPU 分片卸载和激活卸载。脚本对 compact 设置 35% 的进程显存分配上限。
  `--sink-fa` 在 NPU 单样本且不传 `segment_starts` 时使用单文档融合注意力，其他输入走通用路径。
- 核对每个 rank 的 `MegaMoE precision`，四层应分别全部显示 `bf16` 或 `mxfp8`。
  单步检查每卡的 `PASS rank=`、`loss` 和 `local_norm`，多步可改用 `--steps 10`，确认每个 rank 输出有限的 `step=10 loss`。
- 删除 `--mega` 可检查普通 EP。增加 `--prefetch-depth 1` 可开启 FSDP 前后向预取。
  `--fix-router` 固定专家分配，仅用于性能检查。真实路由 MegaMoE 的路由层只重算注意力，避免重放动态专家工作区。
- 此入口用 AdamW 更新合成图文样本。若要复核同权重、无优化器更新的 CE 和梯度，请使用第 5 节的独立对照流程。

## 5. 验证

### 本次主仓实测结果

| 项目 | 结果 |
|---|---|
| 8P 语言单步 | PASS，`ce=15.7694569`，`seconds=5.3276`，Torch 峰值 `47.39 GiB/卡` |
| 8P 合成图文单步 | PASS，`ce=15.7694006`，`seconds=5.1400`，Torch 峰值 `47.63 GiB/卡` |
| 8P 合成图文 20 步 | PASS，最终 `ce=12.7472391`，第 3–20 步平均 `1.1844 s/step`，Torch 峰值 `52.86 GiB/卡` |
| 固定 seed 重复 | PASS，CE 最大绝对差 `5.16e-4`，最大相对差 `4.048e-5` |
| FP8 对齐小模型 | PASS，FP8 相对 BF16 loss delta `8.92e-5`，logits cosine `0.998447` |
| profiler baseline | PASS，`prefetch_depth=0`，通信类别重叠约 `0.58%`，HBM 约 `81.39–81.93 GiB/卡` |
| profiler prefetch A/B | PASS，`prefetch_depth=2` 时重叠约 `2.20%`，本次合成负载第 10 步约 `3.531 s`，基线约 `3.257 s` |

profiler 原始目录为 `/tmp/pangu_validation_20261228_8p_519/profile_8p_ten` 和
`/tmp/pangu_validation_20261228_8p_519/profile_8p_ten_prefetch2`。timeline 已观察到
allGather、alltoallv、reduceScatter、allReduce、MatMulV3、Add、Mul 和 LogSoftmaxV2 等事件。
当前结果是 Hyper 自身的合成负载基线。`pangu_sophon_pytorch` 同权重 paired precision、
checkpoint resume、64P 和 256P 跨机运行仍未完成。

### 同权重跨框架精度

下表以 HyperParallel `17c4ea77` 的八卡 compact、真实路由 MegaMoE 对照 PanGu 单卡。
两边加载同一份权重，输入为单文档 ID 1–16384，仅比较语言侧首次前反向。梯度列为余弦相似度。

| 参考 / 目标 | 主头 CE 绝对差 | MTP CE 绝对差 | 第 4 层路由 | 第 4 层专家下投影 | Engram 表 |
|---|---:|---:|---:|---:|---:|
| BF16 / BF16 | 4.67e-5 | 8.58e-6 | 0.999829 | 0.996672 | 0.991712 |
| FP8 Block 2D / MXFP8 MegaMoE | 2.10e-5 | 1.91e-5 | 0.999493 | 0.989386 | 0.970934 |

跨仓对照依赖独立实验包 `200BVL_A5_精度对照.zip`，仓内的 `recipe/parallel.py` 只运行 HyperParallel。
解压后按 `align32/README.md` 准备可导入的 PanGu 源码和运行环境，进入 `align32/`。
先按机器拓扑调整 `dist.sh` 的绑核列表。以下命令复跑表中的两条路径，保留原始 `hp.pt` 才能复用本次初始化。新生成的快照需在两端同时使用。

```bash
set -eu
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export CPU_AFFINITY_CONF=1 OMP_NUM_THREADS=8 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0
test -f hp.pt || python generate.py
for recipe in bf16 fp8_block_2d_fused; do
  RECIPE="$recipe" MASTER_ADDR=127.0.0.1 MASTER_PORT=26720 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 python ref_run.py
done
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
for recipe in bf16 fp8_block_2d_fused; do
  RECIPES="$recipe" RUN=mega8 MEGA=1 INLINE=1 python -m torch.distributed.run \
    --standalone --nproc-per-node=8 --no-python bash dist.sh
done
```

参考侧通过 `mapping.py` 映射 205 个参数。
比较单卡日志的 `CE` 和八卡日志的 `CE8`，检查 `*_ref_mega8.csv`，主头与 MTP 目标分别后移 1、2 位，排除无效尾部。
两端对辅助损失的返回方式不同，应分别比较两头 CE。logits 每 256 个位置抽取一次，梯度检查 8 个参数，
其中词嵌入和输出头只取前 16385 行。两头 CE 接近，FP8 Engram 表梯度相对 L2 误差仍为 24.44%。

### 其他配置与历史验证记录

下列记录来自迁移过程中的不同版本，供定位各路径使用。不同配置的初始化、输入和量化范围可能不同，
请勿将各自的合成损失作为跨框架精度基准。

#### 完整结构检查

```python
import torch
from hyper_parallel.models.pangu_vl.configuration_pangu_vl import PanguVLConfig
from hyper_parallel.models.pangu_vl.modeling_pangu_vl import PanguVLForConditionalGeneration

with torch.device("meta"):
    model = PanguVLForConditionalGeneration(PanguVLConfig())
print(sum(p.numel() for p in model.parameters() if p.requires_grad))
```

本实现统计 269,775,221,365 个可训练参数，其中两张表各为 249,631,104 × 160，去除这两张表后为
189,893,268,085。此为当前实现的形状统计，尚未与原工程逐参数核对。完整配置只做 meta 构建，
请勿在单卡直接实例化。通用注意力路径显式构造分数矩阵，内存随序列长度平方增长。
生产路径还缺少原规模 Engram 表验证、参考配置的通信拓扑和持久化低精度权重适配。当前 8P 性能和 profiler 已完成首轮验证，源实现同权重整模精度验收仍待完成。

#### A5 低精度单步检查

加载 CANN 和 omni_training_custom_transformer 环境，确保 cann_ops_nn 可编译扩展。
执行 `python -m hyper_parallel.models.pangu_vl.recipe.validate`。使用相同初始权重、128 个 token
和两张合成图片，分别执行 BF16、mxfp8、fp8_block_2d、fp8_block_2d_fused 的前反向、
梯度裁剪、AdamW 更新和偏置更新。后两者权重使用 32×32 共享数据，激活与梯度使用 MXFP8。
融合版本在第二个 GMM 前应用路由权重，反传同时计算其梯度。作用范围为解码器注意力投影、
稠密和共享 MLP 及路由专家。视觉、词表、路由与记忆表保持原精度。
模型入口支持 `load_model(tiny=True, precision_recipe="fp8_block_2d_fused", model_init_dtype="bfloat16")`。

Ascend 950DT 上 BF16 loss 为 5.4365091，三种 FP8 均为 5.4377117，logits 余弦相似度为
0.997618。第一个路由层 down_proj 裁剪后梯度余弦相似度依次为 0.970305、0.970305、0.970345。
这些数值用于调试，不能代表收敛精度。当前从 BF16 权重动态量化，尚未覆盖 FP8 通信与 FP32 主权重。

#### 分布式单步检查

`python -m torch.distributed.run --standalone --nproc-per-node=2 -m hyper_parallel.models.pangu_vl.recipe.parallel --fsdp`
通过 DistributedSetup、模型布局和 FSDP2Config 包装各 DecoderBlock。使用 8 个专家、128 个 token
和相同合成输入，在同步梯度后对各本地分片执行一次 AdamW。A5 两卡损失均为 5.4364991，
第一个路由层 down_proj 本地形状为 [4,128,128]，首层 q_up 为 [128,128]。

双卡命令将 `--fsdp` 换为 `--ep 2` 可单独检查专家并行。A5 上 EPGroupedExperts 按专家维
各持有 4 个专家，稠密 q_up 保持 [256,128]，两卡损失均为 5.4365411。
未开启 FSDP 时，验证脚本对稠密梯度执行全局平均，对专家梯度仅归约副本并按全局进程数缩放。

双卡使用 `--cp 2` 验证连续序列分片。每个 CP 组提供相同完整输入，在视觉回填后拆分序列，
本地计算查询和专家，可微 all-gather 汇集压缩 KV，CLA 复用全局 KV。Engram 使用全局 token
历史生成本地查询索引。主头和 MTP 在汇集后计算损失。此路径仍复制视觉、词表投影和元数据，
尚未实现参考配置的 SWA P2P。在一篇跨卡文档上与同权重未分片模型对照，A5 BF16 损失差
0.0000067，第 2 层 kv_down 梯度余弦相似度 0.999991。

八卡组合将进程数改为 8，使用 `--fsdp --ep 8 --cp 8`。额外指定
`--recipe fp8_block_2d_fused` 可同时开启融合 FP8。A5 单步 BF16 和融合 FP8 的各卡损失
分别为 5.4286599 和 5.4263024，两个配置均完成反向和更新。脚本检查实际本地专家数量与稠密
投影分片行数。各拓扑的初始化分片和输入可能不同，不应直接比较不同拓扑的损失。

#### MegaMoE

按第 3 节加载 HyperMulticore。在上述双卡脚本使用 `--ep 2 --mega`，单机自动分配 SHMEM 端口。仅开启 EP 时先运行普通 EP，
将本地权重复制到 EPMegaGroupedExperts 后再跑一次。预热各一次、计时各两次，随后检查一次参数更新。
A5 BF16 下两卡 logits、第一个专家层 down_proj 梯度和路由权重矩阵梯度最大绝对差均为 0。
本次普通 EP 前反向耗时 157.7–161.6 ms，Mega 为 138.6–202.3 ms，Torch 峰值分配分别为
75.9 和 79.1 MiB。此统计不含外部 SHMEM 分配，共享设备上波动较大，无法据此判断加速比。
MegaMoE 要求 EP > 1。省略精度配方时使用 BF16。
八卡使用 `--fsdp --ep 8 --cp 8 --mega`，已验证各卡损失均为 5.4286599。

##### A5 MXFP8 MegaMoE

使用第 3 节的源码构建和运行环境。以下命令检查双卡固定路由。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m hyper_parallel.models.pangu_vl.recipe.parallel \
  --ep 2 --mega --recipe fp8_block_2d_fused --fix-router
```

默认采集命令使用普通 EP。要在下方 8 卡采集命令中启用 MegaMoE，需加 `--mega`，并移除 `--offload-experts-only`，保留 `--offload`。
共享 A5 上仅卸载专家时，第二或第三步的注意力计算可能超出进程的显存上限。
该测试对 8 层原宽度的 FP8 MegaMoE 卸载场景设置 21% 的进程显存上限。
每个路由层由原生执行器执行
MXFP8 专家前反向，Push 分发载荷保持 BF16。稠密层和共享专家沿用所选 FP8 配方。
模型保留 BF16 主权重和原始 EOI 布局，前向使用当前解分片权重生成 EIO 量化数据及双向 scale。
启动日志逐层检查 `MegaMoE precision`。在 A5 双卡固定路由小模型上，普通 FP8 和 MegaMoE
的 logits 与第一层路由专家的 router 梯度最大差值均为 0，down_proj 梯度余弦相似度
最低为 0.9998251。两个 rank 都完成了参数更新。

8 层原宽度、16K、EP8、CP8、Embedding TP2、FSDP2 的固定路由测试完成了
10 次 AdamW 更新，第 10 步各 rank 的合成数据 loss 均为 6.5702410。
在每个 rank 的 `ASCEND_PROFILER_OUTPUT/kernel_details.csv` 中按 `Step Id=10`
筛选 `Name`，可以看到 8 次 `HyperMegaMoeMxfp8_` 和 4 次 `HyperMegaMoeMxfp8Grad_`。
4 个路由层分别执行前向、重算前向和反向。

#### 原宽度、16K、缩减深度

在八卡命令中加 `--full-width`，保留语言层 1、4、41 的稠密、MoE、MTP 结构和 24 层视觉塔。
隐藏维度 3584，64 个注意力头，256 个专家选 8，中间维度 1792，词表 151552。
每个 rank 有 32 个专家，处理 2048 个查询。三层均为滑窗，未包含 Engram 和 CLA。
以一条 16384 token 合成图文样本验证。设置 query_chunk_size=256 仅展开每块所需的因果窗口。
向 forward 传入 loss_chunk_size=256 时使用分块重算和全局文档权重，返回 loss，两个 logits 均为空。
验证脚本对每个进程的 Torch 分配设置 17% 显存上限。

| A5 FSDP2 + EP8 + CP8 单步 | loss | 各卡最高 Torch 分配 MiB |
|---|---:|---:|
| BF16 | 15.7696085 | 13284.0 |
| --recipe fp8_block_2d_fused | 15.7693405 | 13731.6 |
| --mega | 15.7696085 | 12636.9 |

上述均检查梯度有限性和 AdamW 更新。峰值包含优化器步骤，未包含外部通信分配。

#### 补充覆盖与整模预检

用 `--full-depth` 替换 `--full-width`，保留全部 41 层语言模型、24 层视觉塔、256 选 8、16K、
完整 CLA 和窗口关系，缩小宽度、词表及两张记忆表。八卡 FSDP2、EP8、CP8 的 BF16 和融合 FP8
单步损失分别为 7.2322044 和 7.2325625。

`python -m hyper_parallel.models.pangu_vl.recipe.preflight --devices 8 --gib-per-device 96`
在 meta 上统计完整模型。按验证脚本的 AdamW 和理想均匀分片估计，不含激活、通信、额外精度与
工作空间。每卡至少需要 BF16 权重 62.81 GiB、权重加梯度 125.62 GiB，加两个 BF16 动量后
251.25 GiB。该命令在容量不足或参考并行度不整除设备数时返回 1。

#### 8 层 EP2 与 embedding TP2

保留原语言层 1–6、9、41，重新编号后第 7 层复用第 5 层的 KV。保留一处 Engram、四个 MoE 层、
三个稠密主干层、MTP 和 24 层视觉塔。普通 tensor_parallel 沿用参考值 1，embedding_tensor_parallel
映射为 Engram 的 VP。使用框架的 engram_sharding、VocabPartition 和 vocab_lookup，将请求路由给
行分片所属 rank，按原 token 顺序取回结果。EP2 和 VP2 各自叠加 4 路 FSDP 分片，CP8。

`python -m torch.distributed.run --standalone --nproc-per-node=8 -m hyper_parallel.models.pangu_vl.recipe.parallel --fsdp --ep 2 --cp 8 --embedding-tp 2 --eight narrow`

缩宽版使用 16K 序列，8 卡 BF16 单步损失均为 7.2166772。每卡的本地记忆表为 [48,4]，
每层本地专家数为 32。参数分片数与实际 VP 组大小由验证脚本断言。

原宽度保留 3584 隐藏维度、1792 专家中间维度、256 选 8、151552 词表与 24 层原宽度视觉塔。
Engram 保留 8 个哈希头、每行 160 维，将 bucket_size 从 10401119 减到 4093，每卡分片
[12576,160]。整层和注意力分块重算，反向重放时禁止重复统计路由负载。
`--offload` 使用 FSDP2 的普通 CPU 内存存放参数分片及梯度，AdamW 在 CPU 更新，需要充足主机内存。

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m hyper_parallel.models.pangu_vl.recipe.parallel \
  --fsdp --ep 8 --cp 8 --embedding-tp 2 --eight wide --offload
```

8 层原宽度、16K、EP8、embedding TP2、CP8 的 BF16 单步损失为 15.8097849，
各卡 Torch 峰值分配最大 10088.8 MiB。单步检查使用合成图片和 token，未加载生产检查点。

将上面的 `--ep 8` 换为 `--ep 2` 即可复现 8 层原宽度 EP2 验证。该配置有 22,892,442,559 个
可训练参数。把 EP2 原宽度进程分配上限设为 21.5%，此处 wide EP8 BF16 使用 17%。
BF16 损失为 15.8097849，8 个 rank 均完成更新，最高 Torch 分配 18212.0 MiB。
统一入口使用 `load_model(config=PanguVLConfig.eight_layers(), distributed_setup=setup, model_init_dtype="bfloat16")`。
配置包含整层重算策略。需配套上述分片和 CPU 卸载策略，训练时传入 `loss_chunk_size=256`。

在 8 层 EP8 命令后加 `--recipe fp8_block_2d_fused`，A5 八卡均完成前向、反向和 CPU AdamW
更新，各卡损失均为 15.8097925，最高 Torch 分配 13611.4 MiB。与前述 BF16 分别启动，
该损失差只作单步运行记录。

在 8 层 EP8 命令后加 `--mega` 并在启动前加载 hyper_multicore 环境，可运行 BF16 MegaMoE。
8 个 rank 均选中 HSDPEPMegaGroupedExperts 并完成单步更新，损失 15.8097830，
最高 Torch 分配 10134.5 MiB，未计外部 SHMEM。该轮仅验证 BF16，MXFP8 结果见上文。

### A5 第 10 步 Level1 采集

下方脚本采集普通 EP。采集 MXFP8 MegaMoE 时先加载第 3 节环境，将 `--offload-experts-only` 替换为 `--mega`，保留 `--offload`。

加载 CANN 与 omni_training_custom_transformer 环境，确认自定义算子可用。
使用新的输出目录，在 8 层原宽度训练中固定路由，连续执行 10 次 AdamW 更新。
每个 rank 的 4 个路由层都在首步检查负载是否均匀。固定路由仅用于性能测试。

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export CPU_AFFINITY_CONF=1 OMP_NUM_THREADS=8
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
profile_dir="$(mktemp -d "$PWD/fix_router.XXXXXXXX")"
cat > "$profile_dir/worker.sh" <<'SH'
set -eu
cores=(144-155 156-167 48-59 60-71 72-83 84-95 168-179 180-191)
exec taskset -c "${cores[$LOCAL_RANK]}" python -m hyper_parallel.models.pangu_vl.recipe.parallel "$@"
SH
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  --no-python bash "$profile_dir/worker.sh" \
  --fsdp --ep 8 --cp 8 --embedding-tp 2 --eight wide --offload \
  --offload-experts-only --fused-cpu-adamw --prefetch-depth 1 \
  --recipe fp8_block_2d_fused --fix-router --profile-dir "$profile_dir"
unset CPU_AFFINITY_CONF
export OMP_NUM_THREADS=1
python -c 'import sys; from torch_npu.profiler.profiler import analyse; analyse(sys.argv[1], max_process_number=4)' "$profile_dir"
```

示例核号对应当前 A5 的卡序。换机前用 `npu-smi info -t topo` 和 `taskset -cp $$`
核对 NUMA 拓扑和可用核心。每个 rank 分配 12 个核心，使用 8 个计算线程。
仅专家分片卸载到 CPU 并使用融合 AdamW，其余分片驻留 NPU。FSDP 前向和反向各预取一个单元。
启动日志的 `affinity`、`cpu_shards`、`npu_shards` 和 `prefetch_units` 分别记录实际核号、
两类分片数量和前向/反向配置了预取的单元数。

第 0 个 profiler 时隙用于初始化，第 9 步预热，第 10 步采集 CPU 和 NPU，记录形状和内存，
关闭调用栈。原始数据保留在每个 rank 的目录内。解析后核查各自的
`ASCEND_PROFILER_OUTPUT/trace_view.json` 只含 `ProfilerStep#10`，并检查 kernel_details.csv 有实际数据。

## 6. 限制与待完成事项

| 事项 | 后续实现与验收 |
|---|---|
| 跨框架精度 | 优先检查 Engram 哈希行、门控近零输入和 Top8 专家集合差异。补齐视觉分支、真实图文批次、Muon 单步更新、多步损失和确定性复跑 |
| 数据与训练入口 | 接入 tokenizer、offline dataset v2、Lance、repack、AnyRes 图像和视频采样、时间戳及异构调度。核对 EOD、监督掩码和 sqrt_avg_loss 分母，补齐 VLMTrainer 端到端配方 |
| 优化器与检查点 | 核对 Muon 分组、参数排除、Engram 独立学习率和 micro-DP 辅助损失。支持 PanGu 分布式权重转换、异步 DCP 保存与断点续训。目前可加载本实现的 save_pretrained 权重 |
| 并行与通信 | 验证原规模双 Engram 表、CP8、EP32、embedding TP64 和 FSDP2 分片 32/8/2。补齐 SWA 邻卡窗口交换、CLA 缓存生命周期、视觉特征交换与分块提前反传 |
| 显存与重计算 | 对照参考配置逐算子核验细粒度重算和激活卸载，验证动态专家工作区、预取和通信重叠。区分 FSDP 分片 CPU 卸载与激活卸载 |
| 低精度与融合 | 补齐 FP32 主权重及梯度、持久化 FP8 权重、低精度 AllGather 和融合 Sinkhorn 验证。用相同输入对照融合前后的梯度、峰值显存及吞吐 |
