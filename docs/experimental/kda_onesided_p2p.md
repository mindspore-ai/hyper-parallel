# KDA 单边状态流水：显式实验接口

本接口在既有 KDA 分阶段 core 上替换状态传输。支持 Triton 和 Ascend C 两种本地计算后端，默认仍使用 HCCL P2P。
它把状态分成少量 head 包，并通过 SHMEM 对称内存、SDMA pull、ready/credit 通知完成相邻 rank 接力。
这是可选择的实验组件；功能通过不等于在所有形状上快于 P2P 或 AllGather。

## 支持范围

- Ascend 910B、BF16、B1、K=V128、BT64；dense 与现有 TND 文档元数据。
- head 数显式配置；包宽可以不相等。CP 使用通信组内编号，不要求二次幂或完整 WORLD。
- CP1 使用现有本地路径，不创建 transport。
- 一个进程仅支持一个兼容的 SHMEM 域。互不相交的进程组可各自使用独立端点；同一进程的重叠域尚不支持。
- Ulysses 混合、B>1、A5 和超过八卡的实际部署未取得本组件资格。扩展到其他硬件必须重编译并验证 SDMA/通知合同。

初始化会集体检查相邻 peer 的地址映射。算法允许更大的 CP，不等于当前 SDK、拓扑和部署已支持它。

## 配置与所有权

先绑定已有 CP mesh，再借用显式 transport。所有 rank 按相同顺序创建和关闭；活跃 SDK 对象不能进入会 deepcopy 的配置快照。

```python
from types import SimpleNamespace
from hyper_parallel.components.modules import KimiDeltaAttention
from hyper_parallel.components.modules.attention.kimi_delta_attention.cp_kda_onesided import KDAOneSidedP2P
from hyper_parallel.distributed.context_parallel.cp_context import CPContext

transport = KDAOneSidedP2P(
    cp_mesh.get_group(),
    bootstrap_uri=shmem_bootstrap_uri,
    num_heads=96,
    packets=4,
    producer_groups=2,
    batch_submission=False,
)
layer = KimiDeltaAttention(
    module=source_layer,
    context={"cp_size": cp_mesh.size()},
    backend="triton",  # 也可为 "ascendc"；卷积继续独立选择。
    state_cp_method="p2p",
    reuse_cp_state_on_recompute=True,
)
layer.bind_parallel(SimpleNamespace(cp_context=CPContext(cp_mesh)))
layer.bind_state_transport(transport)
# 执行现有 forward/backward；最后由所有 rank 集体关闭。
transport.close()
```

`bootstrap_uri` 与环境变量 `SHMEM_UID_SESSION_ID` 使用两个独立且可达的 SDK 端点，与 HCCL 端口区分。
普通导入及默认路径不加载 `_hp_state_pull`；显式选择组件但未构建扩展时会报错。

H96/四包/两组时，每组产生 H48 摘要，发布两个 H24 包。一般 H 使用
`offset[i] = floor(i*H/q)`，`q=min(packets,H)`；H7 的四包为 H1/H2/H2/H2。
`producer_groups=1` 等整份摘要完成后分包；`producer_groups=2` 在第一组完成后发布前两包。
分组数量目前只开放 1/2。分组生产增加 kernel 次数，首包提前不保证末包或完整 core 更快。

`reserved_workers=16` 只适用于 Triton 第二组 S/G；不限制 M，不等于物理分核。Ascend C 显式拒绝这个选项。
`batch_submission=True` 将一组接力批量提交，并由 arena 保存固定形状的 BMM/Add 执行计划。
它不改变数值算术、包数或消费者调度；默认保持关闭。

## 两个后端怎样复用这条流水

```mermaid
flowchart LR
    P[完整 head 的 Prepare] --> S0[第一组 S/M]
    S0 --> R0[前两包 pull → apply → ready]
    S0 --> S1[第二组 S/M]
    S1 --> R1[后两包 pull → apply → ready]
    R0 --> J[本 rank 入口 H 收齐]
    R1 --> J
    J --> H[现有完整 h 与 output]
```

| 阶段 | Triton | Ascend C |
|---|---|---|
| Prepare、本地 h/dhu、完整梯度 | 既有 FLA staged 路径 | 既有公开 fla-npu staged 适配及其 norm/epilogue |
| 前向生产 | 既有分组 S 和 M kernel | 原生 `pre_process_fwd_kernel_merged` 分组调用 |
| 反向生产 | 分组 G，加前向本地 M 的转置 | 原生 `pre_process_bwd_kernel_merged`，同时产生 G/N |
| 输入布局 | token-major，kernel 使用 head offset | B1 的 head-major 连续切片，无 token 大张量打包 |
| relay | FP32 matmul 后 add，或端点复制 | 相同 relay；直接使用原生 N，不把它替换为 Mᵀ |

Ascend C 摘要输出按列交错保存 S/M 或 G/N，适配层只整理这些小摘要的连续布局。
原生反向摘要的 gate 输入按公开 ABI 转为 BF16；本地计算的转换位置保持主线路径不变。
这次没有修改 fla-npu 包，也没有把 Triton 摘要算术混入 Ascend C 路径；Triton 摘要仅在选择其生产者时加载。

两条路径都允许第一组接力与第二组摘要生产重叠，但本地 h/dhu 仍等完整入口收齐。
当前没有实现单个完整 H96 kernel 内部按包通知，也没有实现按包提前消费 h/dhu。
因此不能将它描述为完整的 ZeCO 消费者流水。

## 通知、内存与重计算

每包顺序：等待上游 ready → SDMA pull 到本次独占的 H/D → 回 credit → 等旧槽位 credit → apply/复制 → 下游 ready。
ready 表示数据可读，credit 表示远端读取完、源槽可复用。两个方向各自使用 epoch 与双槽。
真实 reset 的独立出口先发布，再接收另一文档的入口。

H/D 不借用循环槽，因此多个在途 forward 不会覆盖 backward 保存的状态。
跨流使用生产事件和 `record_stream`；纯接收路径也等待分配流事件。
`record_stream` 不能替代对分配流此前存储使用的等待。

使用 HyperParallel checkpoint 且开启 `reuse_cp_state_on_recompute` 时：

1. 原前向保存独立入口快照；Triton 同时保留反向使用的本地 M。
2. 重放仍执行本地 Prepare/h，但跳过前向摘要与状态交换，不增加前向 epoch。
3. 正常反向仍交换 D；Ascend C 继续生成其原生 G/N。
4. checkpoint 上下文清理入口缓存，autograd lease 负责阻止过早关闭 arena。

普通 Torch checkpoint 没有框架的入口缓存上下文，会正常重放通信；它也纳入生命周期验证。
关闭前集体检查待反向图。完成首次 backward 后允许关闭；关闭后继续 backward 会明确报错。
丢弃图和无梯度 forward 不会使 arena 永久繁忙。中途异常后停止并重启作业，不强行释放在途槽位。

兼容 arena 共享 SDK runtime 和 heap，各自拥有槽位、epoch 和执行计划。
只支持单个 host 提交者；多线程并发、rank 中途退出后的自动恢复暂不支持。

显存记录分别报告：

- `torch.npu.max_memory_allocated()` 与 `max_memory_reserved()` 的完整峰值；
- SDK heap 容量；默认 192 MiB，多个兼容 arena 共享；
- arena 对称存储与待完成摘要。B1/H96/K128 的双向双槽约 24 MiB，已在 heap 中，不能重复相加。

## 可选扩展构建

验证环境使用 Torch 2.10.0、torch-npu 2.10.0.post7、Triton-Ascend 3.6.0、FLA 0.6.0、CANN 9.2.0。
Ascend C 使用未修改的公开 `flash-linear-attention-npu-a2==26.10.0+feature`，发布源码提交为
[`ccaed06323db64bb635ab90c8c95db473587592e`](https://github.com/flashserve/flash-linear-attention-npu/commit/ccaed06323db64bb635ab90c8c95db473587592e)。

当前 SDK 固定为 SHMEM `d30702bb55d0c9ce028a241ea608ae38dbaebc8e` 及对应 runtime-symbol 适配，
对应[公开 runtime 符号适配补丁](https://github.com/mindspore-ai/hyper-parallel/blob/c110646fbfc1fcfaec2497e5b344ac81c5bb7b1e/hyper_parallel/core/multicore/shmem/_build/patches/cann_runtime_symbols.patch)，源码版本见[历史构建锁](https://github.com/mindspore-ai/hyper-parallel/blob/c110646fbfc1fcfaec2497e5b344ac81c5bb7b1e/hyper_parallel/core/multicore/_build/dependencies.lock.json)。
组件不依赖已移除的 multicore 模块；使用外部提供的 SDK。未经验证的系统 SDK 不应视为等价依赖。

先加载完整 CANN 环境，保留其 `PYTHONPATH`，安装所选后端依赖，再从仓库根目录执行：

```bash
python -m pip install --no-deps --no-build-isolation -e .
cmake -S hyper_parallel/core/context_parallel/onesided_native \
      -B build/kda_onesided \
      -DPython3_EXECUTABLE="$(command -v python)" \
      -DSHMEM_SDK="${SHMEM_SDK}"
cmake --build build/kda_onesided -j2
export PYTHONPATH="$PWD:$PWD/build/kda_onesided:${PYTHONPATH:-}"
```

CMake 自动读取 Torch ABI；当前设备 payload 固定为 A2 `dav-c220-vec`。
组件未加入主 wheel 自动构建；未提供 YAML 自动选择。

回归入口是 `tests/torch/context_parallel/test_kda_onesided.py`，需显式设置 `KDA_ONESIDED_TEST=1`。
`KDA_ONESIDED_BACKEND` 选择 `triton` 或 `ascendc`；另需设置上述两个 SDK 端点。
ST 固定确定性算法，使卷积权重梯度的归约顺序不干扰完整层逐位检查；性能对照单独运行。
验证覆盖 dense/单长文档/混合 reset/对齐 reset、非均匀 head 包、三个在途图反序 backward、
普通 checkpoint、入口缓存 checkpoint、关闭拒绝、无梯度/丢弃图、关闭后重建，以及绑定模块后的完整层输出、hidden 梯度和参数梯度。

## 本轮协议对照

B1/H96/K=V128/BT64；固定裁剪 Kimi 层产生的 raw 输入和 dO，测完整 core 前反向，不含投影/卷积/优化器。
预热 3 次，正式 5 次交错执行，各次取最慢 rank 后取中位数。以下数据来自同机 CP4/8，不代表大 CP 的实测。

| 后端 | local T | CP | P2P (ms) | AllGather (ms) | 单边四包、两组生产 (ms) | 单边四包、一次生产 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Triton | 8K | 4 | 125.533 | 126.140 | 126.204 | 125.041 |
| Triton | 8K | 8 | 128.334 | 126.264 | 127.433 | 126.313 |
| Triton | 16K | 4 | 251.421 | 251.869 | 252.346 | 251.385 |
| Triton | 16K | 8 | 254.211 | 252.140 | 255.639 | 251.891 |
| Ascend C | 8K | 4 | 53.581 | 53.285 | 55.671 | 52.646 |
| Ascend C | 8K | 8 | 56.540 | 53.724 | 57.069 | 55.575 |
| Ascend C | 16K | 4 | 106.454 | 105.515 | 111.589 | 105.043 |
| Ascend C | 16K | 8 | 108.399 | 106.282 | 112.653 | 105.864 |

两种单边对照均使用 `batch_submission=True`。两组为两次 H48 摘要，一次生产为完整 H96 摘要后分四包；Prepare 与 local h/dhu 均未分组。默认配置没有据此改变。

| 后端 / local T | P2P peak allocated / reserved (MiB) | AllGather peak allocated / reserved (MiB) | 单边四包、一次生产 peak allocated / reserved (MiB) |
|---|---:|---:|---:|
| Triton / 8K | 6487.1 / 6732 | 6481.1 / 6732 | 6493.1 / 6830 |
| Triton / 16K | 12938.1 / 13566 | 12932.1 / 13566 | 12944.1 / 13658 |
| Ascend C / 8K | 6236.5 / 6408 | 6229.5 / 6494 | 6254.5 / 6408 |
| Ascend C / 16K | 12399.9 / 12572 | 12392.9 / 12658 | 12417.9 / 12586 |

显存另在 CP4 的独立进程中测量，每个进程只运行一种方案；表中不是“额外峰值”。单边还配置 **192 MiB SDK heap**，它在 Torch allocator 之外；约 24 MiB 双向双槽包含在该 heap 内，不能再重复相加。由于本地工作区占主导，不能据此声称单边减少当前 core 峰值。显存采样期间部分存在其他作业，仅比较本进程 allocator 峰值，不使用这些采样的耗时或设备总空闲显存作性能结论。

## 性能解读与后续

完整 core 对照应固定 B/H/K/V、本地长度、实际输入和 dO，分别在每个后端内比较。
预热后交替执行各方案，每次先取最慢 rank，再汇总多次样本。性能计时与 Level0 profile 分开。
共享卡上的数值验收不能充当独占性能结果；单机 CP4/8 也不能冒充超节点实测。

固定包数 q 时，单个包仍经过 P−1 条依赖边。设每包每跳服务约为
`t_hop = 启动/通知 + 状态字节数/(q×有效带宽) + apply`，均匀流水的完成时间仍随 P 线性增长。
分包可以减小斜率；更早的首包、较低的 host 提交成本不一定缩短最慢 rank 的最后一包。

后续优先按 Level0 的实际关键路径处理：完整 S/M 就绪、同包读取→apply→ready、包间隔、末包以及消费者开工。
不要只增加包数或流。新的 SDK 多队列能力应另做受控验证，保留本版数值、credit 和 autograd 生命周期作为控制。

参考：[SHMEM](https://github.com/hicann/shmem)、[Triton Distributed 通知协议](https://triton-distributed.readthedocs.io/en/latest/getting-started/tutorials/01-distributed-notify-wait.html)、[ZeCO](https://arxiv.org/abs/2507.01004)。
