# 超节点拓扑感知的 FSDP/HSDP 两级通信

| 项目 | 说明 |
| --- | --- |
| 设计对象 | PyTorch `fully_shard` 的设备网格、权重恢复、梯度归约及缓冲区生命周期 |
| 核对基线 | `master@9c601cfe1a9c`。实现、默认值和测试入口按该版本核对 |
| 代码维护范围 | `core/fully_shard`（`@mxysfive`）。历史 PR 作者见第 3 节 |
| 状态 | 已合入能力的设计回溯，供评审。报告 §5.1–5.2 给出拓扑动机，合入记录给出本仓实现及验证边界 |

## 1. 目标与外部接口

同一组数据并行 rank 可以跨多个超节点。若在全部 rank 上全分片，每次层计算之前的权重 AllGather（AG）都可能等待跨超节点链路。HSDP 可以让模型在每个超节点保留一份分片集合，层计算所需的 AG 和梯度 ReduceScatter（RS）只走分片组，副本之间仅交换已分片的梯度。代价是各超节点重复存储参数、梯度和相应的优化器状态。调用方需要同时决定模型能否放下，以及慢链路上的通信是否位于关键路径。[技术报告 §5.1–5.2](https://arxiv.org/html/2609.21594v1#S5.SS1)

`fully_shard(module, *, mesh, reshard_after_forward=True, mp_policy=..., comm_fusion=False)` 就地包装模块。可先包装各 Transformer block，再包装根模块。一个包装单元决定一批权重何时恢复、何时重新分片。二维 `mesh` 的维序为 `(replicate, shard)`。物理 rank 排布由调用方提供，库按该排布取进程组。`mp_policy` 决定计算和归约 dtype，参数级覆盖会影响归约分组。完整参数说明见[接口实现](../../hyper_parallel/core/fully_shard/api.py)和[使用指南](../guide/fsdp.zh.md)。

以下调用假设八个 NPU 进程已初始化，rank 与物理超节点按第 2.1 节排列。包装顺序从子模块到根，子模块拥有自己的通信单元。

```python
from hyper_parallel import fully_shard, init_device_mesh

mesh = init_device_mesh(
    device_type="npu", mesh_shape=(2, 4), mesh_dim_names=("replicate", "shard")
)
for block in model.layers:
    fully_shard(block, mesh=mesh, comm_fusion=False)
fully_shard(model, mesh=mesh, comm_fusion=False)
```

## 2. 拓扑、执行路径与存储

### 2.1 以两台超节点、每台四个 rank 为例

令 `R=2` 为副本数、`S=4` 为每份副本的分片数。按物理位置构造网格 `[[0,1,2,3],[4,5,6,7]]`。分片组为 `{0,1,2,3}` 与 `{4,5,6,7}`。第 2 号分片的副本组为 `{2,6}`。以形状 `[8,4]` 的权重为例，rank 2 与 6 各常驻第 4、5 行（行号从 0 开始）。前向前，rank 2 从第一行网格的四个 rank 恢复全部八行。反向后，只有第 4、5 行对应的部分梯度需要在 rank 2 与 6 间归约。

| 布局 | 每个 rank 常驻参数量，逻辑总量为 P | 层计算前和反向中的通信 | 适用判断 |
| --- | --- | --- | --- |
| 一维 FSDP，8 路分片 | 约 P/8 | AG、RS 均经过 8-rank 组 | 单个超节点无法容纳一份分片集合时，可优先换取容量 |
| 二维 HSDP，2 × 4 | 约 P/4 | 每行组做 AG/RS，每列组对约 P/4 梯度做 AR | 行组能映射到高速互联且有足够 HBM 时，权重恢复可避开慢链路 |
| 二维 HSDP，同域梯度合并 AR | 同上，另有临时通信缓冲区 | 同一包装单元内按副本组和 dtype 合并 AR | 小消息多时减少跨组调用次数。对齐填充及在途缓冲需计入峰值 |

表中的 P 按元素计，不含临时完整权重、激活和优化器状态。P/S 是每个 rank 参与副本 AllReduce（AR）的有效输入元素数。链路实际流量还取决于集合通信算法。若网格的行跨了物理超节点，代码仍然正确，局部化带来的收益会改变。

### 2.2 权重恢复与重新分片

1. 包装时保存当前 rank 的分片、逻辑形状、切分轴以及有效长度。前向前或显式预取时，从分片准备 AG 输入。计算 dtype 转换或 CPU offload 可能产生暂存。
2. 常见的首维均匀切分可让 AG 直接写入完整参数的存储。切分其他维度时，通信得到的是按 rank 串接的数据，需要额外缓冲与重排。首维不均匀时，通信使用补齐后的分片，向计算暴露真实形状。
3. `wait_for_unshard` 等待在途通信，再把完整参数注册回模块。`reshard_after_forward=True` 让前向后释放完整存储，并在反向计算需要时重新获取。关闭该选项会延长权重驻留以节省一次恢复。分片组大小为 1 时可直接复用本地输入，已有缓冲且输入经拷贝或转换时需要复制。

### 2.3 梯度从 RS 到优化器可见

```mermaid
flowchart TD
    A["本层反向产生完整梯度"] --> B["按切分轴、归约 dtype 准备 RS 输入"]
    B --> C["分片组 RS 写入本地目标视图"]
    C --> D["等待 RS 完成。必要时归约原始布局的副本贡献"]
    D --> E{"本步需要在 HSDP 副本间归约？"}
    E -->|是| F["并入已暂存的分片。同组同 dtype 的缓冲做 SUM"]
    F --> G["等待 AR，按 AVG 或 SUM 语义交付"]
    E -->|否| H["单副本直接交付。多副本暂存部分梯度"]
    G --> I["截取有效区，累加到参数分片梯度"]
```

设 `g[r,s]` 为 rank `(r,s)` 对同一个权重元素的贡献。SUM 的目标是对所有 `r,s` 求和。AVG 在分片组做均值，再在副本组做均值。融合 AR 发出 SUM，在等待完成后才按 R 除一次。原有 TP 等布局引入的副本贡献独立按 SUM 合并。把这个 SUM 也除以副本数，或把两级 DP 各除一次全局 world size，都会改变训练尺度。下例用八个 rank 的一项贡献复核这两条归约路径。

```pycon
>>> rows = [(1, 2, 3, 4), (5, 6, 7, 8)]
>>> partials = [sum(row) for row in rows]
>>> partials, sum(partials)
([10, 26], 36)
>>> sum(total / len(row) for total, row in zip(partials, rows)) / len(rows)
4.5

```

### 2.4 缓冲区布局与释放责任

在 `comm_fusion=False` 的路径上，各参数独立做 RS。凡是随后要做副本 AR 的参数，用 `(副本进程组身份, reduce_comm_dtype)` 分桶。一个 `AllReduceParamGroup` 拥有一块初始为零的连续缓冲区。每个 RS 直接写入自己的视图。组内只对**总字节数**向上对齐到 512。假设同一桶含 `[8,4]` 与 `[4,4]` 两个 FP32 参数，均首维四等分，本地有效分片分别有 8 和 4 个元素。两个视图的起始偏移为 0 和 8。48 字节有效数据占用 512 字节通信缓冲区。若第二个参数改为 BF16 归约，应另建桶。

```pycon
>>> local_numels = (8, 4)
>>> nbytes = sum(local_numels) * 4
>>> nbytes, ((nbytes + 511) // 512) * 512
(48, 512)

```

RS 的目的视图必须活到通信完成。完成后可解除原始完整梯度、临时转换张量或通信槽的引用。还需副本归约的视图继续由桶持有。`apply_reduced_grad` 只把有效分片交付给参数。普通路径按原参数 dtype 写入或累加 `.grad`。启用 FP32 主梯度时目标为 `main_grad`。CPU offload 路径需要在使用拷贝结果前完成同步。对分片梯度寿命的调度见[跨层反向流水](hsdp_backward_pipeline.zh.md)。

`MixedPrecisionPolicy.custom_params` 接受以来源参数为键的覆盖，例如 `{w: {"reduce_dtype": torch.float32}}`。省略的字段继承共享策略。显式 `None` 对应保留参数或梯度自身的 dtype。Trainer 的模型相对名称或通配符须先解析为参数再包装，最终每个桶按生效的归约 dtype 建立。[合入 #1171](../../../../pull/1171) · [关联的配置设计](https://github.com/hf1s/hyper-parallel/pull/324)

`comm_fusion=True` 使用独立的 `HSDPParamGroup` 对 AG/RS 等做融合，分析其通信次数或峰值时应单独取样。

## 3. 实现位置与合入依据

| 从哪个问题查起 | 文件与关键符号 |
| --- | --- |
| 网格、切分策略、混合精度配置从哪进入 | [api.py](../../hyper_parallel/core/fully_shard/api.py) 中的 `fully_shard` |
| 参数何时可读，分片梯度何时可交付 | [hsdp_param.py](../../hyper_parallel/core/fully_shard/hsdp_param.py) 中的 `HSDPParamV2._get_unsharded_param_data`、`wait_for_unshard`、`reduce_scatter_grad`、`apply_reduced_grad` |
| 哪些 RS 可以共用一块 AR 存储 | [hsdp_state.py](../../hyper_parallel/core/fully_shard/hsdp_state.py) 中的 `issue_reduce_scatter_for_current_module`。[param_group.py](../../hyper_parallel/core/fully_shard/param_group.py) 中的 `AllReduceParamGroup.compute_aligned_layout`、`wait_and_split_grads` |

| 合入日期 | 提交人 | 已合入的设计决策及来源 |
| --- | --- | --- |
| 2026-05-19 | `yao_yf` | 引入参数级 ReduceScatter 的目标视图、对齐缓冲区和副本组融合 AllReduce，构成两段通信的衔接。[GitCode !635 的主干合并提交](../../../../commit/910831bdf8f8baa3ec83a287c46e5207cfd7efc1) |
| 2026-10-17 | `mxysfive` | 梯度类型转换或非首维重排后及时解除源梯度引用。PR 记录了切分轴、dtype 与异步模式的组合测试，并注明无关联 issue。[PR #1190](../../../../pull/1190) |
| 2026-11-03 | `mxysfive` | 参数级混合精度可以为不同参数覆写 `reduce_dtype`，同一融合缓冲区须保持单一通信类型。[PR #1171](../../../../pull/1171) |
| 2026-11-17 | `mxysfive` | 区分可立即交付的单副本结果与仍需副本归约的部分梯度。关联 issue 记录了旧缓冲区与已累积梯度同时存活的条件。[PR #1554](../../../../pull/1554) · [Issue #1436](../../../../issues/1436) |

## 4. 使用边界与故障定位

- 分片轴默认是首维。首维可处理不均匀切分。其他轴要求可整除。遇到形状约束先核对逻辑形状、有效分片及 padding，再比对各 rank 的分片。
- `S=1` 时跳过分片集合通信。`R=1` 时跳过 HSDP 副本 AR。来源布局还有副本维时，应继续检查其独立归约。
- 数值按固定倍数偏差时，按 RS、来源布局 SUM、副本 AR 三处逐一检查缩放。吞吐下降时，先核对实际 rank 到超节点的映射，再检查每桶消息大小、等待点及重排/类型转换的拷贝时间。
- 本节讨论设备端 CUDA/NPU 训练路径。CPU offload 指参数或梯度暂存在主存。若物理拓扑或后端改变，应在实际进程组上重测通信。

## 5. 验证报告

### 5.1 功能

运行 `pytest -q tests/ut/core/fully_shard` 核对参数分桶、等待和释放，再运行 `pytest -q tests/torch/fully_shard/test_fully_shard_auto_grad.py` 检查多卡反向。比较一维八分片与二维 2 × 4 时固定全局 batch，记录每个 rank 的组成员、分片 offset、通信 dtype、AG/RS/AR 的调用数。预期在二维布局中，AG/RS 只出现在行组，AR 只出现在相应列组。两种布局重组后的更新应一致。[UT](../../tests/ut/core/fully_shard/test_param_group.py) · [多卡入口](../../tests/torch/fully_shard/test_fully_shard_auto_grad.py)

### 5.2 精度

[PR #1554](../../../../pull/1554) 报告 243 个 FSDP UT 和 85 个子测试通过。额外八 rank HCCL 对照覆盖 DP SUM/AVG、独立 TP SUM、单元素网格及 CPU offload。额外对照是 PR 作者的实验。本文的标量与字节布局算例可用 `python3 -m doctest docs/features/fsdp_hsdp_topology_communication.zh.md` 重放。模型验收应以相同种子、输入顺序、全局 batch 和 dtype 的 dense/已验证分布式基线逐步比对 loss、grad norm 及重组后的参数。默认 1000 步 loss MAE ≤ 0.02 或 MRE ≤ 2%。张量逐项比较使用对应测试的 dtype 容差。该 PR 的主干合入点为 `9a4b70865`。本次仅在 macOS arm64、Python 3.9.6 复核了文中 7 条算例语句，未执行成对训练。[精度验收规则](../../.agent/rules/precision-acceptance.md)

### 5.3 性能

隔离通信拓扑的实验应固定模型、并行规模、batch、重计算和参数 dtype，在相同 rank 排布上只切换 1D/2D。单独做 `comm_fusion` 开关对照。预热后记录最慢 rank 的 step 时间、前向 AG 暴露时间、副本 AR 次数/有效字节、分配与保留显存峰值。两级布局需要同时满足容量与吞吐目标。论文 §5 给出系统方案。已核对的 PR 未给出只改变网格排布的成对数据，因此此处没有为拓扑本身标注加速比。缓冲区寿命变更的独立实测见[反向流水 §5.3](hsdp_backward_pipeline.zh.md)。

## 6. 依赖与兼容性

设备通信依赖 PyTorch DeviceMesh、ProcessGroup 及后端的 AG/RS/AR。调用方负责各 rank 的集合通信顺序及一致的网格、切分与精度配置。已有 TP/EP 切分参数通过 `source_shard_infos` 表达来源布局。启用 HSDP 应保留该元数据，避免在恢复和梯度归约时丢失来源分片语义。

## 7. 变更记录

| 日期 | 设计修订 |
| --- | --- |
| 2026-12-04 | 对照主干梳理两级通信的进程组、缩放、参数视图和存储释放，补充八 rank 算例、验收入口与证据范围。 |
