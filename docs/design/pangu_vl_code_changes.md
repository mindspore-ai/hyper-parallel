# PanGu VL 迁移代码修改说明

本文用工程视角说明 PanGu 200BVL A5 如何接入 HyperParallel，以及每组代码解决了什么问题。阅读本文不需要了解原始 PanGu 训练脚本。

## 一句话概览

这次迁移把 PanGu 的模型语义保留在 `hyper_parallel/models/pangu_vl`，把设备拓扑、专家通信、参数分片和训练生命周期交给 HyperParallel。模型前向仍然是一条图文序列，视觉 token 先编码，再写回语言序列，随后经过注意力、Engram、MoE 和 MTP，最后计算主头与 MTP 损失。

## 代码放在哪里

| 目录或文件 | 作用 |
|---|---|
| `hyper_parallel/models/pangu_vl/configuration_pangu_vl.py` | 定义完整模型、A5 8P、tiny、FP8 对齐和裁剪配置 |
| `modeling_pangu_vl.py` | 组装视觉塔、解码器、MTP、输出头和损失 |
| `attention.py` | 实现视觉注意力、MLA、SWA、CLA 和三轴位置编码 |
| `decoder.py` | 实现 Transformer block、路由器、共享专家和重计算边界 |
| `memory.py` | 实现 mHC 四流混合和 Engram n-gram memory |
| `precision.py`、`fused_experts.py` | 实现 MXFP8、FP8 block 2D 和融合专家路径 |
| `pangu_vl_spec.py` | 将 `pangu_vl` 注册到 HyperAutoModel，并声明分片边界 |
| `recipe/a5.py` | 提供 A5 YAML、meta 预检和常规训练入口 |
| `recipe/parallel.py` | 提供 8P 并行训练、预取对照和 profiler 入口 |
| `recipe/validate.py`、`recipe/smoke.py` | 提供低精度对齐和单卡图文 smoke |
| `tests/ut/models/pangu_vl/` | 覆盖结构、视觉回填、损失、checkpoint、并行配置和精度替换 |

## 图文数据如何流动

1. 上游准备 token、视觉 patch、视觉占位位置和三轴位置。
2. `VisionTower` 将 patch 变成视觉 token。
3. 视觉 token 按 `visual_mask` 写回语言 embedding 序列。
4. Decoder block 依次执行位置编码、MLA/SWA/CLA、Engram、mHC 和路由 MoE。
5. 最后一层同时计算主语言头和 MTP 头。
6. `packed_loss` 按文档边界和 `loss_chunk_size` 分块计算损失，减少完整 logits 长时间驻留。
7. HyperParallel 的 FSDP2、CP、EP 和 Engram VP 分片负责通信与参数生命周期。

## 8P A5 的并行设计

本次整网 8P 验证使用 10 层 A5 验证配置。它保留原始模型的层角色，使用最后一层作为 MTP 层。

| 配置项 | 实际值 | 作用 |
|---|---:|---|
| TP / PP | 1 / 1 | 当前 PanGu 实现没有切分 tensor parallel 和 pipeline parallel |
| CP | 8 | 每个 rank 处理 16K 序列的一个上下文片段 |
| EP | 8 | 每个 rank 常驻 8 个专家 |
| Engram VP | 8 | Engram 表按行切分到 8 个 rank |
| 稠密 FSDP | 8 | 稠密参数按 8 卡分片 |
| 专家 FSDP | 1 | 专家保持本地常驻，依靠 EP 做 token dispatch |
| 路由专家 / Top-K | 64 / 2 | 每个 routed layer 选择两个专家 |
| 精度 | BF16 | 主训练路径使用 BF16 |
| 重计算 | 开启 | Decoder block 使用重计算降低激活显存 |
| Sink FA | 开启 | 单文档合成输入使用 sink attention 路径 |
| Engram 表 | `249631104 × 160` | 使用完整 8P 表配置 |
| 优化器 | AdamW，学习率 `2e-4` | 合成训练更新参数和 router bias |
| 随机种子 | 42 | 用于重复性验证 |

实际启动命令如下。Profiler 入口固定采集第 10 步。

```bash
export HCCL_NPU_SOCKET_PORT_RANGE=50000-50100
export PYTHONUNBUFFERED=1
bash hyper_parallel/models/pangu_vl/recipe/run_a5.sh 8 --steps 20 --multimodal

python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m hyper_parallel.models.pangu_vl.recipe.parallel \
  --fsdp --ep 8 --cp 8 --embedding-tp 8 --ten --sink-fa \
  --recipe bf16 --profile-dir /tmp/pangu_validation_20261228_8p_519/profile_8p_ten
```

## 主要修改说明

### 模型接入

`pangu_vl_spec.py` 把模型注册到 HyperAutoModel。这样训练入口可以通过统一的模型构建器创建 PanGu，不需要复制一套独立的进程组和设备管理代码。

### 并行和通信

`recipe/parallel.py` 使用 `MeshContext` 建立 CP、EP、Engram VP 和 FSDP 子 mesh。模型层本身只声明哪些参数属于专家、Engram 或稠密模块，实际分片由 HyperParallel 完成。

MoE 路径复用了 HyperParallel 的 `GroupedExperts` 和 EP dispatch/combine。PanGu 的路由器只负责生成专家索引与路由权重，专家 token 的跨卡交换由 HyperParallel 的 EP runtime 负责。

### 视觉和损失

视觉塔输出的 token 不单独走一条训练图，而是通过 `visual_mask` 回填到语言序列。这样 CP 看到的是统一的图文序列。损失模块同时支持主头和 MTP 头，并用分块损失控制长序列内存。

### 低精度

`precision.py` 在并行绑定前替换指定的 attention、dense MLP 和 expert projection。MXFP8 quantizer 会在 MegaMoE runtime 创建之前注入，避免 native executor 与 quantizer 状态不一致。

### Transformers 依赖

当前使用仓库约束范围内的 `transformers==5.19.0`。PanGu 代码直接使用 Transformers 5.x 的 `SiLUActivation` 和 `PreTrainedConfig` 生命周期，没有保留 4.x fallback 或版本探测分支。

### 主仓兼容调整

- `grouped_experts.py` 直接导入 Transformers 5.x 的 `SiLUActivation`。
- `PanguVLConfig` 直接调用 Transformers 5.x 的 `PreTrainedConfig.__post_init__`。
- `recipe/parallel.py` 使用当前主仓 `FSDP2Config` 支持的字段。
- 当前主仓没有 expert-only offload 配置。请求该选项时入口显式报错，避免静默使用错误策略。
- `EPMegaGroupedExperts` 增加 `enable_mxfp8`，对齐 PanGu 的 MegaMoE FP8 注入接口。

## 8P 验证结果

验证环境为 Ascend950DT、`torch_npu 2.12.0.post3`、Transformers 5.19.0。

- 语言单步通过，CE `15.7694569`。
- 合成图文单步通过，CE `15.7694006`。
- 合成图文 20 步通过，最终 CE `12.7472391`。
- 第 3–20 步平均耗时 `1.1844 s/step`。
- Torch allocator 峰值 `52.86 GiB/卡`。
- 固定 seed 重复的 CE 最大绝对差 `5.16e-4`。
- profiler 基线通信重叠约 `0.58%`，prefetch depth 2 对照约 `2.20%`。
- rank0 profiler 解析包位于 `/tmp/pangu_validation_20261228_8p_519/pangu_vl_profiler_rank0_8p_519.tar.gz`。

## 当前边界

- 当前验证使用合成图文输入，没有接入生产 tokenizer、图像解码、视频采样和动态分辨率管线。
- 原始 PanGu checkpoint 到 HyperParallel checkpoint 的转换器尚未实现。
- 源实现同权重长程精度对照、checkpoint resume 和 64P/256P 跨机运行仍待完成。
- msprof timeline 和通信、内存明细已导出。Cluster Tuning 报告在当前单机环境中返回 N/A，不影响 rank0 timeline 解析。
