# Kimi-K2.6 模型族适配

[English](README.md) | **简体中文**

Kimi-K2.6 是 Moonshot 的多模态（图文）MoE 模型，其文本塔是 DeepSeek-V3 风格的 MLA + MoE 结构，
视觉塔与 projector 独立。本目录是 HyperParallel 对该族的适配层：模块替换工厂、CP/分片规则、
损失适配、数据变换入口与训练 recipe 都收敛在这里。

## 注册身份

| 项目 | 值 |
|---|---|
| HyperParallel 族名（`models/<family>/` 目录名、注册身份） | `kimi_k26` |
| HF `config.model_type`（K2.6 checkpoint 实际值） | `kimi_k25` |
| HF `architectures` | `KimiK25ForConditionalGeneration` |
| 实现来源 | transformers 原生实现（`transformers.models.kimi_k25`），`trust_remote_code: false` |

K2.6 checkpoint 沿用 K2.5 的原生实现与配置命名，因此目录名与注册身份取 `kimi_k26` 以对应用户
可见的产品版本，而 HF 侧的 `kimi_k25` 拼写由 `hyper_parallel/models/registry.py` 的
`_FAMILY_DIR_ALIASES`（`kimik25 → kimi_k26`）映射到本族，`get_model_adapter()` 对
`kimi_k26` / `kimi_k25` / `KimiK25ForConditionalGeneration` 三种拼写都能解析。

## 目录结构

```text
models/kimi_k26/
├── __init__.py                      # get_adapter_spec() 入口
├── adapter/
│   ├── __init__.py                  # KIMI_MODEL_TYPES：运行时守卫接受的 model_type 拼写
│   ├── chunk_loss.py                # 训练用 Chunk Loss 前向替换（绑定到 model.forward）
│   ├── distributed/
│   │   └── context_parallel.py      # CP 输入切分：inputs_embeds 切窗 + 全局 position_ids + 偏移 mask
│   ├── data/
│   │   └── transform_fn.py          # Omni 数据变换（原生 image_grid_thw 协议：eager + packing）
│   ├── validation/
│   │   └── cropped_model.py         # 模型构建入口 build_cropped_kimi_vlm（recipe 的 model._target_）
│   └── registration.py              # ModelAdapterSpec：sharding_rules + loss
└── recipes/
    ├── train.yaml                   # 4 超节点 / 512 卡 GroupedExperts 训练配方
    ├── run_kimi_k26_4sn.sh          # 多机启动脚本（默认 64 节点 × 8 卡）
    └── prepare_kimi_vlm_data.py     # 生成演示图文数据（离线自测用）
```

数据侧变换也在本族目录内：`adapter/data/transform_fn.py`（`KimiVLMChatTransform` /
`KimiOmniTransform` / `KimiPackingOmniTransform` + 两个 builder），与
`models/deepseek_v41/adapter/data/` 的放置方式一致，由 recipe 的
`dataset.data_transform._target_` 直接引用（`ModelAdapterSpec` 不注册数据适配，无需改注册）。

## 适配内容

- **分片规则**（`adapter/registration.py`）：嵌套文本塔是 MLA，但低秩下投影
  （`q_a_proj` / `kv_a_proj_with_mqa`）保持复制（LoRA rank 维不切分），上投影
  （`q_b_proj` / `kv_b_proj`）沿 head 维列切；视觉塔与 `mm_projector` 全复制——其原生注意力
  在完整 hidden 维上重排 head，TP 切分不可组合。因此本族不能套用 DeepSeek-V3 的 MLA 命名规则。
- **Chunk Loss**（`adapter/chunk_loss.py`）：以原子前向替换的方式把分块交叉熵绑定到
  `model.forward`，避免全序列 logits 驻留；只在 `chunk_loss_targets` 在场时生效。
  目前要求 `tp_size=1`：词表分片（TP）下的 chunk loss 由核心 `ChunkedCausalLMLoss`
  在 `bind_model` 时直接拒绝；配方对应地只使用预移位目标（Omni batch 的
  `labels_are_shifted` 默认为 `True`，其发布的 `shift_labels` 即 chunk loss 所需目标）。
- **CP 输入切分**（`adapter/distributed/context_parallel.py`）：dataloader 按 `dp_rank` 切样本，
  同一 DP 组内 CP 各 rank 拿到同一样本并各自跑视觉塔；文本塔前把 `inputs_embeds` 切成
  `[cp_rank*L, (cp_rank+1)*L)` 窗口，RoPE `position_ids` 用全局窗口重建，并下发 4D 偏移
  causal+padding mask。`cp_size <= 1` 时是 no-op，可无条件调用。
- **模型构建**（`adapter/validation/cropped_model.py`）：校验 `config.model_type` 属于
  `KIMI_MODEL_TYPES`，截断文本塔层数 / 专家数后经 HyperParallel 模型构建入口并行化，并支持
  `freeze_patterns` 在 plan/FSDP 推导前冻结模块（视觉塔冻结可一并去掉其反向与激活）。
- **GroupedExperts**：主线配方保留原生 router 和共享专家，并替换文本塔的路由专家。
- **旧版 benchmark EP 计算工厂**（`adapter/distributed/ep_compute.py`）：家族自组合的
  `deepseekv3_sigmoid_group_shared` 原型（与 `models/qwen3_moe/adapter/distributed/` 同放置），
  经框架公开的 `build_ep_compute` 组合，因此框架层不需要任何改动。`fix_router: true` 切到
  框架的**均衡路由**（`routing.make_balanced_router`，由骨架统一解析）：真实路由的 token
  倾斜实测会把最忙的 rank 堆到均值的 6.3 倍（也是显存被打爆的主因），均衡路由让每个
  destination rank 拿到完全相同的 slot 数，使同口径对比能在 2–3 步内收敛。
  ⚠️ 该模式是 **benchmark-only**：忽略 gate 分数，`loss`/`grad_norm`/专家命中分布无意义，
  正确性与收敛性验证必须置 `false`（此时回落框架的 sigmoid-group 真实路由）。
- **数据变换**（`adapter/data/transform_fn.py`）：走原生 processor 的
  `image_grid_thw` 协议，支持 eager（pad 到 `max_seq_len`）与 token-budget packing 两种形态。

## 实机验证范围与限制

### 重算输入换出与 Chunk Loss

在单机 8 卡（Ascend 910B3）测试中，Kimi-K2.6 使用 `KimiChunkedCausalLMLoss`，
分别在 `activation_checkpoint.full.swap_inputs` 开启和关闭时完成了 10 个训练步。测试使用随机初始化的裁剪模型
（21 层解码器、8 个路由专家、EP=8、FSDP 分片数为 8、序列长度 4096、全局批大小为 8）。
两组均使用 `mode: full` 重算第 0–20 层，并通过 `full.exclude_region.save` 保留各层的 `self_attn` 输出。

2026-09-24 的双超节点（2SN）测试曾在首次反向重算时出现
`RuntimeError: SwapGroup 'swap_group_0' wait_offload() called before launch_offload()`。本次 8 卡测试未复现该错误。

### 输入换出的限制

- 预取链末层的输入留在设备上。若只重算解码器最后一层，开启 `swap_inputs` 也不会换出该层输入。
- Trainer 的 `full` 重算模式不支持 `torch.compile`。直接调用底层 `checkpoint` 时，
  `swap_inputs=True` 需要 `use_reentrant=False`。

### 其他限制

- **此前的 2SN 测试需要单独换出优化器状态。** 在 `ep=128` 时，2SN（`edp=2`）每卡的参数、梯度和优化器状态占用约为
  4SN（`edp=4`）的两倍。未启用换出时显存占用为 **56.59 GB**，每步耗时
  24.9–41.0 s，偶发显存不足。换出优化器状态后，显存占用降至 **41.49 GB**，每步耗时 21.06–22.84 s。
  在 2SN、EP=128、序列长度 8192、全局批大小为 4096 的测试中，未换出优化器状态时曾在反向传播阶段
  （约 55.4 GiB）发生显存不足。Trainer 通过 `optimizer.swap.enabled` 控制优化器状态换出，
  `activation_checkpoint.full.swap_inputs` 控制重算输入换出，`fsdp_config.enable_offload` 控制参数和梯度卸载。
  主线配方针对 4SN 设计，此前在该规模下关闭换出时性能最佳。
- **多模态 batch 只带 raw `labels`**：框架 `ChunkedCausalLMLoss` 要求预移位的 `shift_labels`，
  因此 `loss_fn` 必须用家族子类 `adapter/loss.py::KimiChunkedCausalLMLoss`（本配方已如此配置）。

## 依赖与资产前提

- **模型结构由 transformers 原生实现提供，本族不自带建模代码**：构建时用
  `AutoConfig(trust_remote_code=False)` 读 checkpoint 的 `config.json`，类由**配置类**解析——
  顶层是 transformers 的 `Kimi_K25ForConditionalGeneration`，嵌套文本塔是 `DeepseekV3ForCausalLM`
  （`text_config.architectures` 是 checkpoint 自己的声明，本族不改写）。
  要求 transformers 提供原生 `kimi_k25` / `deepseek_v3`（验证版本 **5.13.0**）；缺失时 builder 会
  直接给出"需要哪个版本"的报错，而不会退回 checkpoint 目录里的 remote code。
- checkpoint 目录里虽然带 `modeling_kimi_k25.py` / `modeling_deepseek.py` /
  `kimi_k25_processor.py` 等 remote code（官方仓为旧版 transformers 准备，`config.json` 的
  `auto_map` 指向它们），本族**刻意不使用**：那是与原生实现不同的一套代码（类名、processor 协议
  均不同），使用它需要执行模型目录中的 Python 且要重做全部集成适配。
- **权重需为 BF16**：官方 HF release 是 4-bit compressed-tensors 量化权重
  （`text_config.quantization_config`），而 builder 会清掉该字段以匹配已反量化的 BF16 权重——
  直接拿量化权重配 BF16 配置会形状不匹配。请先反量化（本仓库验证过 Ascend msModelSlim w4a8 →
  BF16 的逐张量反量化路径），或改用量化加载路径。
- 权重加载是**严格模式**（`load_pretrained_weights(..., strict=True)`）：键或形状不匹配直接报错；
  这同时充当"原生实现与官方权重结构一致"的运行时校验。

## recipe 使用

`recipes/train.yaml` 是**主线规模：4 超节点 / 512 卡**的配方，形状
`cp 1 × dp_shard 512（= edp 4 × ep 128）`、`GBS 512 = 512 × MBS 1`、序列长度 8192；
此前在该拓扑下使用均衡路由测得最小步时 **18.2617 s**、padded 吞吐 **228,873 tok/s**，
以及峰值 allocated **39.19 GB**（关闭 activation swap）。

```bash
# 每个节点执行一次，NODE_RANK 0..NNODES-1
NNODES=64 NODE_RANK=0 MASTER_ADDR=<rank0-ip> MASTER_PORT=6100 \
    bash hyper_parallel/models/kimi_k26/recipes/run_kimi_k26_4sn.sh /path/to/Kimi-K2.6
```

前提与说明：

- 需要 Kimi-K2.6 多模态 checkpoint（config + processor + 权重同目录）。本地/离线场景由启动脚本
  通过 dotted override 把 `model.*`、`dataset.model_assets.*` 指到该目录并置
  `local_files_only=true`；配方默认值则指向公开的 `moonshotai/Kimi-K2.6`。
- `trust_remote_code` 在 model 与 `dataset.model_assets` 两处都保持 `false`，走 transformers
  原生 `kimi_k25` 实现；VLM trainer 会把 `model.trust_remote_code` 转发给 `AutoProcessor`。
- 演示数据由 `recipes/prepare_kimi_vlm_data.py` 生成（默认 8 条，脚本内用 1024 条）；
  真实数据（COCO 等）用 `--dataset.data_path` 覆盖。
- 其它规模（1SN/2SN/3SN）需要同步调整 `accelerator.ep_size` 与 `fsdp_config` 的
  `dp_shard_size` / `edp_shard_size`，启动脚本对非 512 卡的 world size 默认拒绝启动。

## 测试

| 测试 | 覆盖内容 |
|---|---|
| `tests/ut/auto_models/test_kimi_k26_chunk_loss.py` | Chunk Loss 绑定、幂等性、守卫与数值一致性 |
| `tests/ut/auto_models/distributed/test_kimi_k26_cp_input.py` | CP 输入切分契约（窗口、position_ids、mask） |
| `tests/ut/data/vlm/test_dynamic_padding.py` | 动态 padding / 打包路径 |
| `tests/ut/data/vlm/test_image_max_pixels.py` | 图像像素预算与 media token 数 |
| `tests/ut/data/vlm/test_truncate_mode.py` | 截断策略与序列长度推断 |
| `tests/ut/data/vlm/test_get_batch_cp.py` | CP batch 切分 |
