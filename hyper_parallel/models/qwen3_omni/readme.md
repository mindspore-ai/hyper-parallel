# Qwen3-Omni

本目录包含 Hyper-Parallel 的 Qwen3-Omni（`Qwen3OmniMoeForConditionalGeneration`）本地模型实现、家族适配 spec、
训练 recipe 和 Codegen 产物。训练入口使用 HP 注册的 `Qwen3OmniMoeForConditionalGeneration`，模型代码唯一来源为
`qwen3_omni_modeling.py`；不依赖 Transformers 自带的 omni 建模类。

## 目录结构

```text
hyper_parallel/models/qwen3_omni/
├── __init__.py                         # 从共享模型注册表获取 Qwen3-Omni spec
├── qwen3_omni_modeling.py              # HP 维护的 Qwen3-Omni 模型实现
├── qwen3_omni_spec.py                  # 模型注册与家族适配 provider
├── materialization.py                  # 派生位置 buffer 的重建注册（FSDP2 分片后恢复）
├── sharding.py                         # planner 命名规则覆盖 + 编码器并行 spec
├── data/                               # 多模态数据变换（SFT 样本 → omni 输入张量）
│   ├── __init__.py
│   ├── chat_transform.py               # omni chat 模板展开（文本/图像/音频/视频交错）
│   ├── transform_fn.py                 # 单样本预处理 transform
│   └── collate_fn.py                   # batch 组网（对齐 grid/audio 长度并打包）
├── recipe/
│   ├── qwen3_omni_single.yaml          # 单机 8 卡训练配置
│   └── run.sh                          # 单机训练启动脚本
└── generated/                          # Codegen 产物，不要手工编辑
    ├── __init__.py
    ├── modeling_Qwen3_Omni_Moe_gen_npu.py
    └── modeling_Qwen3_Omni_Moe_gen_npu.py.diff
```

## 模型与家族适配

`qwen3_omni_modeling.py` 在 HP 内定义完整的 omni 网络：thinker 文本栈（稀疏 MoE decoder）、vision tower
（patch embed / blocks / merger）、audio encoder 以及 talker codec 栈，不是直接转发 Transformers 的
`Qwen3OmniMoeForConditionalGeneration`。模型实现使用 Transformers 提供的 config、模型基类、缓存、mask 和输出类型。
源文件保留 Apache-2.0 声明、上游版权信息和上游版本信息，并标注 HP 的四处修改：vision patch-embed Conv3d 走等价
Linear（保证分片友好）、HF vision merger 在 FSDP2 CPU-offload 下的 backward/grad-clip 兼容、稀疏 MoE 未命中专家的
零梯度处理，以及 omni 专属的位置 buffer 重建。

`qwen3_omni_spec.py` 注册模型身份与本地模型类，并声明四类 provider：

| Provider | 实现位置 | 作用 |
| --- | --- | --- |
| `materialization` | `materialization.py` | 注册 RoPE / 位置编码等派生 buffer 的 FSDP2 重建规则，分片-去分片后保持一致 |
| `fsdp_wrap_modules` | `qwen3_omni_spec.py` | 把 vision tower 的 `patch_embed` / `merger` 声明为独立 FSDP 单元，使 all-gather hook 在自身 `__call__` 上触发 |
| `sharding_rules` | `sharding.py` | planner 参数命名规则覆盖，保证 omni 外围模块命名能被 planner 识别 |
| `encoder_parallel` | `sharding.py` | 声明模态外围子树（audio/vision tower、talker codec、waveform decoder）的整树 Replicate 布局 |

## 单机训练

先准备本地 HF checkpoint（模型配置、processor 和权重）以及 ScienceQA JSON 训练数据。将
`recipe/qwen3_omni_single.yaml` 中的 `/path/to/...` 替换为本机绝对路径，在已安装 Hyper-Parallel 及其依赖的环境中，
从仓库根目录启动：

```bash
bash hyper_parallel/models/qwen3_omni/recipe/run.sh
```

`NPROC_PER_NODE` 可覆盖默认的 8 个进程；额外的 Trainer dotted override 会由 `run.sh` 原样传给训练入口。recipe
使用单机 FSDP（`dp_shard_size: 8`）并开启参数 offload、全量 activation checkpoint、BF16 初始化；
`train_iters: 16` 表示 16 个 optimizer step 的短流程 bring-up，不用于数值验收。数据使用 Online omni mapping
路径（图像 + 文本 SFT 样本）。

## Codegen

在仓库根目录使用同一环境和 recipe 生成 bundle：

```bash
python -m hyper_parallel.codegen --verbose generate \
  --config hyper_parallel/models/qwen3_omni/recipe/qwen3_omni_single.yaml
```

生成文件包括完整 bundle 和对应 `.diff`。重新生成会覆盖 `generated/`；模型实现和适配规则的修改应落在源文件或 spec 中。

## 精度与性能对比

本次比较在相同的训练配置下运行两组 100 步：参考组为 HF 基线（stock Transformers 建模与训练路径），
替换组为本目录的 HP 家族实现（本地建模 + FSDP2 链路）。两组使用同一官方 checkpoint 和相同数据。

| 测量项 | 配置 |
| --- | --- |
| 模型 | `Qwen/Qwen3-Omni-30B-A3B-Instruct` |
| 硬件 | 单机 8 × Ascend 910B2 |
| 并行 | FSDP `dp_shard_size: 8`，开启参数 offload；TP1、CP1、PP1、EP1；全量 activation checkpoint |
| 精度 | BF16 参数计算 |
| 数据 | ScienceQA SFT（图像 + 文本）；序列长度 1024，global batch 8，micro batch 1 |
| 步数 | 100 个 optimizer step |

### 精度

精度判据与 #1813 相同：每个标量按 `MAE ≤ 0.02 或 MRE ≤ 2%` 独立判定。

| 指标（100 步） | 平均绝对误差 MAE | 平均相对误差 MRE | 本次判定 |
| --- | --- | --- | --- |
| Loss | 0.00381031 | 0.56817% | 通过 |
| 全局裁剪前梯度范数 | 7.40233750 | 1.19528% | 通过 |

### 性能

| 指标 | 参考组（HF 基线） | 替换组（HyperParallel） | 相对参考组变化 |
| --- | --- | --- | --- |
| 平均 step time（ms） | 79,771.3 | 82,837.0 | 增高 3.84% |
| 聚合吞吐（input tokens/s） | 173.18 | 166.77 | 降低 3.70% |
| 峰值已分配显存（GiB） | 45.29 | 39.34 | 降低 13.14% |

替换组以约 4% 的步耗时换取 13% 的峰值显存下降。以上为单次固定配置的测量结果，描述本次 bring-up
配置下的行为，不构成完整模块级精度或性能验收。

测量日期：2026-12-08。

## data 目录说明

`data/` 提供 omni SFT 数据的三个入口：`chat_transform.py` 按 omni chat 模板把多模态消息展开为 token 序列与
grid/audio 元信息；`transform_fn.py` 对单样本做 processor 预处理并切到 `max_seq_len`；`collate_fn.py` 在 batch
维度对齐 image grid 与 audio 长度并打包为 `OmniParallelBatch` 消费的张量字典。三个入口均由 recipe 通过
`_target_` 直接引用，独立于模型实现，可被其他 omni 家族复用。
