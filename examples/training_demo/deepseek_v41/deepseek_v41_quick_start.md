# DeepSeek V4.1 快速启动

在 Atlas 900 A3/A5 SuperPoD 单机 16 个逻辑 NPU die 上，使用 HyperParallel 运行
DeepSeek-V4.1 图文或纯文本预训练链路。

本文以 [VLM 配置](train_deepseek_v41_vlm_online.yaml)为主，
[纯文本配置](train_deepseek_v41_online.yaml)使用相同的文本模型、并行策略和优化器。
两者均保留 40 层文本网络，参数维度裁剪系数为 4，使用 16 个路由专家和随机初始化参数；
VLM 额外保留 32 层视觉网络。

## 1. 准备环境

以下为参考启动环境；框架和 CANN 的配套关系见
[TorchNPU 官方配套表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md)。

| 组件 | 版本 |
| --- | --- |
| HDK | 25.5.5 |
| CANN | 9.1.0 |
| Python | 3.11.14 |
| PyTorch / TorchNPU | 2.12.0 CPU wheel / 2.12.0 |
| Transformers | `>=5.11.0,<5.20` |

### 1.1 Python 环境

已有配套环境时直接激活；新建环境可执行：

```bash
conda create -n hyper_v41 python=3.11.14 -y
conda activate hyper_v41
git clone --branch master https://github.com/mindspore-ai/hyper-parallel.git
cd hyper-parallel
export HP_REPO_ROOT="$PWD"
export CANN_ROOT=/usr/local/Ascend/cann-9.1.0
source "${CANN_ROOT}/set_env.sh"

pip install 'torch==2.12.0' --index-url https://download.pytorch.org/whl/cpu
pip install 'torch-npu==2.12.0'
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

### 1.2 安装 HyperMulticore

在训练环境中安装匹配的独立 HyperMulticore wheel，并在启动训练前激活：

```bash
pip install /absolute/path/to/hyper_multicore.whl
source "$(command -v hyper_multicore_set_env.bash)"
```

源码构建要求见 [HyperMulticore](https://github.com/mindspore-ai/hyper-multicore)。

### 1.3 安装 Omni Ops

Omni Ops 的设备侧算子包和 Python/PTA 扩展都需要安装。详见
[自定义算子安装说明](../../../hyper_parallel/components/modules/README.md#install-custom-operators)。

```bash
export OMNI_OPS_ROOT="$(dirname "${HP_REPO_ROOT}")/omni-ops"
git clone https://gitee.com/omniai/omni-ops.git "${OMNI_OPS_ROOT}"
source "${CANN_ROOT}/set_env.sh"
cd "${OMNI_OPS_ROOT}/training/ascendc"
bash build.sh -c ascend910_93

cd output
omni_operator_package="CANN-omni_training_custom_ops--linux.$(uname -m).run"
chmod +x "${omni_operator_package}"
"./${omni_operator_package}" --quiet --install-path="${ASCEND_HOME_PATH}/opp"
source "${ASCEND_HOME_PATH}/opp/vendors/omni_training_custom_transformer/bin/set_env.bash"

# Build the PTA extension with the active Conda environment.
cd "${OMNI_OPS_ROOT}/training/ascendc/torch_ops_extension"
which python3
which pip3
bash build_and_install.sh
```

也可从 [Omni Ops v1.5.0](https://gitee.com/omniai/omni-ops/releases/tag/v1.5.0)
获取与 SoC、CANN、Python 和框架版本匹配的预编译包。

### 1.4 安装 ops-transformer

参考记录使用固定提交 `0b08075141913daeaf1e856faf7480ed393c8949`。
设备包和 Python wheel 应从同一源码构建，不能仅凭 `1.0.0` 版本号判断兼容性。
接口要求见 [DeepSeek V4.1 融合算子说明](../../../hyper_parallel/components/functional/README.md#deepseek-v41-fused-operators)。

```bash
export OPS_TRANSFORMER_ROOT="$(dirname "${HP_REPO_ROOT}")/ops-transformer"
git clone https://gitcode.com/cann/ops-transformer.git "${OPS_TRANSFORMER_ROOT}"
cd "${OPS_TRANSFORMER_ROOT}"
git checkout 0b08075141913daeaf1e856faf7480ed393c8949
source "${CANN_ROOT}/set_env.sh"

V41_OPS="lightning_indexer_v2,lightning_indexer_v2_metadata"
V41_OPS+=",sparse_flash_mla,sparse_flash_mla_metadata"
V41_OPS+=",sparse_flash_mla_grad,sparse_flash_mla_grad_metadata"
V41_OPS+=",sparse_lightning_indexer_kl_loss_grad,sparse_lightning_indexer_kl_loss_grad_metadata"
bash build.sh --pkg --soc=ascend910_93 --ops="${V41_OPS}" -j128

# Keep the native kernels in a separate vendor directory.
bash "./build_out/cann-ops-transformer-custom_linux-$(uname -m).run" \
  --install-path="${OPS_TRANSFORMER_ROOT}/install"
source "${OPS_TRANSFORMER_ROOT}/install/vendors/custom_transformer/bin/set_env.bash"

# Keep the standard Python package name: cann_ops_transformer.
bash build.sh --torch_extension
pip install --no-deps ./build_out/cann_ops_transformer-1.0.0-py3-none-any.whl
```

重新打开终端后，激活 Conda，依次加载 CANN、Omni、Multicore、ops-transformer 环境，最后设置
Python 包的优先路径。
在其他环境启动前，将该行改为实际的算子环境脚本，确保其 vendor 和 Python 包与本节一致。

## 2. 准备模型和图文数据

### 2.1 模型配置与分词器

随机初始化配方只读取[官方模型仓库](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
中的配置、分词器和视觉处理配置，无需下载权重分片：

```bash
cd "${HP_REPO_ROOT}"
export MODEL_DIR="$PWD/model_from_hf/DeepSeek-V4.1-Flash"
hf download deepseek-ai/DeepSeek-V4.1-Flash --local-dir "${MODEL_DIR}" \
  --include config.json 'tokenizer*' special_tokens_map.json chat_template.jinja inference/config.json
```

已有模型目录时直接设置 `MODEL_DIR`。VLM 至少需要 `config.json`、`tokenizer.json`、
`tokenizer_config.json` 和 `inference/config.json`。启动脚本按需生成裁剪后的 Engram 资产。

### 2.2 CC12M 或 fake 数据

使用准备好的 CC12M 图文 JSONL，将 `DATA_PATH` 指向文件。每行格式为：

```json
{"image": "images/000001.jpg", "caption": "A cat sitting on a chair."}
```

相对图片路径以 JSONL 所在目录为基准。当前配置为 `pretrain + image_caption`，训练时在线编码和
packing，无需转换为 `.bin/.idx`。CC12M 原始下载信息见[数据集说明](https://github.com/google-research-datasets/conceptual-12m#download)。

## 3. 启动图文训练

当前 YAML 的主要配置如下；以文件中的实际值为准：

| 项目 | 配置 |
| --- | --- |
| 模型 | 文本 40 层、视觉 32 层，参数维度裁剪系数 4，16 个路由专家 |
| 并行 | TP1 / CP4 / EP8 / PP1，dense DP4，encoder CP4 |
| FSDP | `dp_shard_size=8`，`edp_shard_size=1`；DP+CP 域为 16 个 rank |
| Batch / 序列 | global batch 8，micro batch 1，累计 2 个 microbatch，4096 token |
| 优化 | Host Engram、CSA2 融合注意力、MegaMoe/MegaMhc/MegaGate、全重算、FSDP 预取 |
| 精度 / 步数 | BF16 前向；FP32 初始化、主参数及梯度归约；默认 100 步 |

首次验证可先跑一步，并关闭历史 checkpoint 恢复：

```bash
cd "${HP_REPO_ROOT}"
RUN_NAME=quick_start NPROC_PER_NODE=16 \
bash examples/training_demo/deepseek_v41/run_deepseek_v41_vlm_online.sh \
  "${MODEL_DIR}" "${DATA_PATH}" \
  --training.train_iters=1 --checkpoint.restore_from=null --monitor.datasets.log_level=warn
```

按 YAML 默认步数运行时，去掉 `--training.train_iters=1` 即可。

成功时退出码为 0，日志含目标训练步的 loss、grad norm 和耗时，且数值有限。
默认输出位置为：

```text
output/training_demo/deepseek_v41/run_quick_start.log
output/training_demo/deepseek_v41/quick_start.success
output/training_demo/deepseek_v41/artifacts/engram_depth_preserving_d4.json
```

## 4. 启动纯文本训练

[纯文本配置](train_deepseek_v41_online.yaml)沿用上述文本模型规格、TP1/CP4/EP8、FSDP8、
Host Engram、融合算子和优化器，关闭视觉网络与 encoder parallel。数据每行使用 `text` 字段：

```json
{"text": "A document for language-model pretraining."}
```

只传模型路径时，脚本自动生成本地测试文本；也可在模型路径后传入自己的 JSONL：

```bash
RUN_NAME=text_quick_start \
bash examples/training_demo/deepseek_v41/run_deepseek_v41_online.sh "${MODEL_DIR}" \
  --training.train_iters=1 --checkpoint.restore_from=null

# Use an existing text dataset.
bash examples/training_demo/deepseek_v41/run_deepseek_v41_online.sh \
  "${MODEL_DIR}" /path/to/text/train.jsonl
```

文本按 4096 token 切分，丢弃长文档末尾不足窗口的部分，避免短尾破坏 CSA/CP 对齐。
脚本不再接受旧的 `tp1/tp2/cp2` 模式参数，拓扑由 YAML 和末尾的 Trainer 参数指定。
默认日志为 `run_text_tp1_cp4_ep8_fsdp8.log`，checkpoint 目录为 `artifacts/text_checkpoints`，
与 VLM 的 checkpoint 分开。

## 5. 常用配置调整

### Engram 表并行

`accelerator.vp_size` 控制 Engram 哈希表的行并行度，`fsdp_config.vdp_shard_size` 控制同一
行 owner 内的设备存储分片度。两项默认都是 1。常规文本和 VLM 配方显式使用 VP8，128 die
配方使用 VP128。调整专家并行时可以保持原 VP 配置。

每个流水段的 rank 数须能被 VP 整除，所得同一 owner 的 rank 数须能被 VDP 分片度整除。
每张表的物理行数也须能被 VP 整除。迁移旧配方时，将原先决定表布局的 EP 和 EDP 分片度分别显式
填入这两项。Host 表在每个同 owner 的副本上保存完整 CPU 行块。当前 VP 和 VDP 分片支持 eager
训练，联合图编译要求两项都为 1。

### 保存、恢复与 SFT

- 保存 checkpoint：追加 `--checkpoint.save_ckpt=true --checkpoint.save_steps=10`。
- 恢复训练：使用相同模型、数据和 checkpoint 目录，设置 `--checkpoint.restore_from=LATEST`。
- 图文 SFT：准备最后一条为 assistant 的 `messages` 数据，追加
  `--dataset.training_mode=sft --dataset.data_transform.sample_format=messages`。
  当前实现只监督最后一条 assistant 回复，格式见[图文数据指南](../../../docs/guide/data/deepseek_v41_vlm_online_data_guide.md)。

### 加载官方预训练权重

如需加载权重训练，请新增如下配置：

```yaml
model:
    load_base_model: true
    # Verify all loaded shards, including CPU Host Engram, before the first forward.
    verify_hf_weights: ./output/training_demo/deepseek_v41/hf_weight_check
```

但应当注意不能直接加在当前“裁剪系数 4、16 专家”的配置上。原权重要求保留层使用官方参数维度、专家数和 Engram 哈希资产。先生成原始尺寸资产：

```bash
python -m hyper_parallel.models.deepseek_v41.tools.prepare_deepseek_v41_assets \
  --model-dir "${MODEL_DIR}" \
  --output "$HP_REPO_ROOT/output/training_demo/deepseek_v41/artifacts/engram_released.json" --released
```

将以下字段合入用于加载权重的 YAML，并准备完整 HF 权重分片：

```yaml
model:
  load_base_model: true
  verify_hf_weights: ./output/training_demo/deepseek_v41/hf_weight_check
  text_parameter_divisor: 1
  vision_parameter_divisor: 1
  num_routed_experts: 384
  engram_assets_path: ./output/training_demo/deepseek_v41/artifacts/engram_released.json
```

沿用启动脚本时，还需设置 `ASSETS_PATH` 指向 `engram_released.json`，因为 shell 会覆盖 YAML
中的资产路径。原始尺寸模型的资源需求与裁剪配方不同；HF 权重加载也不同于恢复 optimizer、RNG
和数据游标的完整断点续训。

### 关闭 CSA2 融合算子

在顶层 `ops` 中修改下列三项，保留其他算子及模块配置。

```yaml
ops:
  dsa_indexer: native
  deepseek_sparse_attention: native
  dsa_indexer_kl: native
```

### 关闭 MegaKernel 后使用普通 EP

删除 MegaMoe experts、MegaMhc 和 MegaGate 的模块替换规则，将现有 `model.layers.*.mlp.forward`
规则替换为下面的普通 EP 规则。保留 Host Engram、注意力 CP 和 VLM 的视觉编码器等其余配置：

```yaml
plan_overrides:
  - match: "model.layers.*.mlp.forward"
    when: ep
    replace:
      kind: method
      implementation:
        _target_: >-
          hyper_parallel.models.deepseek_v41.adapter.distributed.moe_engram_expert_parallel.deepseek_v41_ep_compute_fn
        use_grouped_gemm: true
        fix_router: false  # Keep learned routing for normal training.
```

## V4.1 路由专家的 MXFP8 SwiGLU 融合

Ascend 950PR/950DT 上可通过 Module Family 启用带 clamp 的 SwiGLU 与双轴 MXFP8
量化融合。已验证的环境为 CANN Toolkit/950 ops 9.2.1、PyTorch 2.9.0、
TorchNPU 2.9.0.post9，以及随 ops 包安装的 `cann_ops_nn 1.0.1`。
需要先加载对应的 CANN `set_env.sh`；模型构造时会检查前向和反向融合接口是否齐全。

此路径当前要求 **TP=CP=EP=PP=1**，可以配合数据并行/FSDP。
从本目录的 online YAML 修改时，将 `accelerator` 中各并行大小设为 1，关闭
`sequence_parallel`，并按实际卡数设置 `fsdp_config.dp_shard_size`。
移除 `model.layers.*.mlp.forward` 的 MegaMoe/EP 方法替换，将
`model.layers.*.mlp.experts` 的 MegaMoe 替换改成下面的 Family 配置：

```yaml
training:
  low_precision:
    dtype_schemes:
      experts_mxfp8:
        weight_format: mxfp8
        act_format: mxfp8
        block_size: 32
        is_fake_quantize: false

plan_overrides:
  - match: "model.layers.*.mlp.experts"
    replace:
      kind: module
      source_type: transformers.models.deepseek_v4.modeling_deepseek_v4.DeepseekV4Experts
      implementation:
        _target_: hyper_parallel.components.modules.GroupedExperts
        low_precision_dtype_scheme: experts_mxfp8
        fused: true
```

以上是需要合并到原 YAML 的片段，其余数据、参数覆盖声明、优化器和注意力配置继续保留。
若未安装 MegaGate/MegaMhc 等独立原生组件，可删除相应模块替换，使用模型原生实现；
本特性不要求启用它们或 CSA2 注意力融合。

融合直接继承源 experts 的 `swiglu_limit`：gate 只裁剪上界，up 裁剪正负两侧；
路由权重仍由外层在第二次 GMM 后应用一次。设置 `fused: false` 可回到现有非融合
MXFP8 路径。融合使用算子内部的激活计算精度，FP8 结果与非融合路径不保证逐位一致。

## 纯文本 Trainer 的流水线并行

在使用原生专家的 eager 文本训练配置中，下面的设置把 40 层 DS4.1 切到两个 PP rank。
第一个 stage 持有词嵌入和第 0–21 层，第二个持有第 22–39 层、末尾归一化和 LM head。
层号从 0 开始。省略 `split_points` 时，各 stage 按层数均分。

```yaml
accelerator:
  pp_size: 2
pipeline:
  schedule: 1f1b
  split_points: [22]
```

同一 DP 副本的各 stage 使用相同的确定性样本顺序。应使用 `TextParallelBatch` 和可重复读取的数据源，
让两端取得对应的 token、位置、packed 文档边界和监督标签。每步的 microbatch 数来自
`global_batch_size / (micro_batch_size × dp_size)`。调度可选 `1f1b`、`gpipe` 或 `interleaved_1f1b`。

跨段传输包括残差、mHC 混合状态以及后续层仍会读取的 CSA2 KV、Indexer key、Top-K 和候选块。
Engram 与所属层放在同一 stage。使用 Host Engram 时，该 stage 的 CPU owner 保存表权重和 SparseAdam 状态。
按第 22 层切分时两张表都在首段，改为 `split_points: [10]` 则两个 stage 各持有一张表。
尾段计算 token 加权损失，所有 stage 使用全局梯度范数裁剪。
模型参数沿用原始层号，可从同一个 HF checkpoint 加载。

此适配要求未绑定输入输出权重。多模态训练时，ViT、aligner 与图像边界参数放在首段，
复用模型的图像 embedding 注入路径；DSpark 归末段，其全部目标层也必须落在末段，
输入 embedding 以 detached 张量随边界传递，drafter 不反传到骨干。
VLM 训练通过 `OmniParallelBatch` 让各 PP stage 独立读取相同的确定性 DP 样本流；
`pp_shared_data` 不受支持，native balanced loader 也未验收。
本页默认生产配方的 MegaMoe 要求 PP1，使用 PP 时需按配方中的原生专家配置调整专家替换。

### 交错 1F1B

同一物理 rank 可按轮转顺序执行多个虚拟 stage。下面的配置将 40 层分成四段。
rank 0 执行 L0–9、L20–29，rank 1 执行 L10–19、L30–39。一个 microbatch 按
rank 0 → rank 1 → rank 0 → rank 1 依次经过四段。每个 rank 给本地各段复用同一 microbatch。

```yaml
accelerator:
  pp_size: 2
pipeline:
  schedule: interleaved_1f1b
  virtual_stages_per_rank: 2
  split_points: [10, 20, 30]
```

交错调度默认每个 rank 两段。省略 `split_points` 时按全部虚拟 stage 均分层；
手工切分时填写 `pp_size × virtual_stages_per_rank − 1` 个全局层号。
改变虚拟段数不会改变数据并行度或每个优化器步的有效 token 数。
训练中保存和恢复使用 DCP（`checkpoint.save_ckpt: true`）。当前 HF 导出只汇总单个物理 stage 的权重，
因此 eager PP 配置需使用 `checkpoint.save_hf_weights: false`。

### 图文 VLMTrainer 的 MPipe

在相同全模态模型上可改用 MPipe 调度：每个 PP rank 持有视觉塔副本并按 microbatch 轮转执行视觉前向，
decoder 仍按 1F1B 交错执行。MPipe 要求 TP1、CP1、关闭 encoder_parallel 且 DP1。

```yaml
accelerator:
  pp_size: 2
  tp_size: 1
  cp_size: 1
  ep_size: 1
  sequence_parallel: false
  encoder_parallel:
    enabled: false
fsdp_config:
  dp_shard_size: 1
  edp_shard_size: 1
pipeline:
  schedule: mpipe
  split_points: [10, 22, 30]
```

每个 PP rank 持有一份 ViT 和 aligner，按 microbatch 序号轮转执行视觉前向。
每个 rank 的 loader 按相同顺序推进；本轮 owner 广播 decoder 所需的 token、监督标签和图像布局。
MPipe 将视觉特征交给第一个 decoder stage，在那里按图像位置插入 embedding。
示例中 rank 0 持有 L0–9、L22–29，rank 1 持有 L10–21、L30–39。
调度支持每卡三个或更多虚拟 stage：设置 `virtual_stages_per_rank: 3` 并移除上述
`split_points`，调度器会轮转执行六个自动均分的 decoder stage。自定义六段时需填写五个切点。

使用可训练视觉塔时，调度器在每个优化器步开始同步权重；远端 owner 回传视觉特征和重算输入，
视觉反向和优化器更新集中在第一个 stage。两者均冻结时只回传特征。
在模型配置中通过 `freeze_config: ["model.vision", "model.aligner"]` 可冻结两者。

## 可选的 MegaLMHead 纯文本训练

在 DSV4.1 纯文本训练中，使用含 `MegaLMHead` 的 HyperMulticore 和匹配的 TorchNPU。
启用共享内存还需要构建并激活 HyperMulticore 的 SHMEM 资源。在原有 YAML 内替换 `loss_fn`，
其余模型结构、数据与优化器保持一致。

```yaml
loss_fn:
  _target_: hyper_parallel.models.deepseek_v41.components.mega_lm_head.MegaLMHeadLoss
  use_shmem: true
  max_tokens: 4096
```

`max_tokens` 是每个 rank 的微批大小与序列长度乘积的上界。8 卡、微批 1、序列 4096 时，
在原生文本配方中设 `model.config.n_routed_experts=8`、`dataset.data_config.max_seq_len=4096`、
`accelerator.cp_size=1`、`accelerator.ep_size=8`、`fsdp_config.dp_shard_size=8`、
`fsdp_config.edp_shard_size=1`。该路径对每个微批执行完整投影，显存需求高于分块计算。
对应词表 129280 的 BF16 投影区每卡约 1010 MiB，可单独设置
`HYPER_MULTICORE_SHMEM_HEAP_SIZE=2147483648`。若已有其他 SHMEM 使用者，按总需求预算堆容量。

此入口面向 BF16 动态图、已移位标签、TP1、CP1、PP1、关闭 loss parallel 和 DSpark 的训练。
模型保留原有权重及 checkpoint 名称。训练只返回标量损失所需的输出，常规无训练标签的 forward 仍返回 logits。
TextTrainer 在训练期间持有对称工作区，并在销毁进程组前释放。
`use_shmem: false` 仅关闭对称工作区。恢复原来的 `loss_fn` 配置即可完整关闭 MegaLMHead。
