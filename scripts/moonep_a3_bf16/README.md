# A3 交接手册 | MoonEP BF16 整网验证

目标是在一台 Atlas A3 上使用同一组 8 张逻辑卡，回答三个问题。

1. 不启用 FP8 量化时，MoonEP 的前向、重算、反向梯度和更新能否通过校验？
2. BF16 MegaMoE 上，FSDP 配合 MoonEP 管理副本，相对内置 HotReplica 的整步时间和峰值显存怎样？相对无副本基线，副本本身是否值得？
3. 变化主要来自路由规划、权重和梯度交换、MegaMoE 内核，还是输入等待和优化器？

**本轮交接 · 2026-12-26**　A3 由接手人手动执行。两仓定向单测和七组配置解析已在交接机完成。A3 构建、整网数值、显存、性能和 profiler 仍待实测。以下阈值用于排查，不能作为已取得的结果。

**第一次跑**　按第 3 节准备两仓和资产，先做 E0、E1。四组和新增开关通过精度检查后，再做 E2 整网比较、E3 单变量实验和 E4 多卡 profiler。只使用仓内的 `scripts/moonep_a3_bf16/run.sh`，避免误用旧目录同名脚本。

| 本次改动 | A3 怎么确认 | 结果能说明什么 |
| --- | --- | --- |
| 当前 Top-6 统计、设备规划、物理 ID、HCCL 清单、BF16 exact Push | E1 检查每卡实际调用，E3 扫接收倍率，E4 查看计数和排序是否重叠 | 设备算子支持这组拓扑，规划结果通过容量和守恒检查 |
| 通信成本与多卡就绪时间 | E3 同一参数比较 device、priced、ready，E4 逐层对齐八卡 | 区分少搬副本、缩小入核偏差和改善内核尾部三种效果 |
| 前向释放副本、反向恢复、重算复用计划 | E0、E1 对比数值，E4 查看权重重传和显存时间线 | 重算没有额外规划，前向副本没有按层保留到反向 |
| 副本梯度回传、按来源归并、无回收数据的 rank 提前累加、FSDP 完成事件 | E3 对比 A3_DEFER，E4 分别看两个微批 | 能否缩短核外反向和步尾等待，是否改变梯度 |
| NF 共用权重和梯度生命周期，独立路由 | E0、E1 先跑 nf，E2 留整网基线 | 不需要加载 HyperMulticore 的 NF 路径能否工作 |

**覆盖边界**　A3 主实验使用 BF16、HCCL、EFS1。A5 MXFP8 的双轴量化、peer/Fabric 读取、Router 提前触发和异步调度、重传优先、转置传输和专用梯度缓冲区要在对应的 A5 路径回归。A3 这里的 `moonep + hccl` 在 [梯度交换绑定](../../hyper_parallel/components/modules/moe/grouped_experts/ep/moonep_grouped_experts.py) 中跳过默认直接交换。E0 的通用 EP2 × EFS2 用例不覆盖新分片路径。仅改并行度也不能证明 EP × EFS 融合 A2AV 生效。需要另用 [EP4 × EFS2 配置](../../training_config_moonep_8p_ep4_efs2.yaml) 在支持 peer 的环境核对跨分片清单、一次融合交换及本地求和。详见 [MoonEP 执行说明](../../hyper_parallel/distributed/expert_parallel/moonep/README.md)。

## 1. 先选对实验组

| 命令参数 | 配置和执行方式 | 要回答的问题 |
| --- | --- | --- |
| `nf` | [nf.yaml](nf.yaml)，MoonEP + collective_managed，BF16 分组矩阵乘和集合通信 | 不依赖 HyperMulticore 的参考路径，先查模型、数据、FSDP 和重算 |
| `mega` | [mega.yaml](mega.yaml)，BF16 MegaMoE Push，无专家副本 | 固定 MegaMoE，测不迁移副本的成本 |
| `hot` | [hot.yaml](hot.yaml)，BF16 MegaMoE Push + 内置 HotReplicaPlanner，每卡最多 2 个副本 | 主要对照。由内置代价模型决定本次是否复制 |
| `moon` | [A3 BF16 YAML](../../training_config_moonep_8p_a3_bf16.yaml)，MoonEP + megamoe_managed，MoonEPDevicePlanner + HCCL，每卡最多 2 个副本 | 主实验。HyperMulticore 规划副本，HP 生成物理 ID、分发权重并交付梯度，MegaMoE 计算并收发 token |

**先看 moon 对 hot，再看两者各自对 mega。** nf 对 moon 包含执行器、通信和数值实现差异，只能看端到端变化。主实验固定 EP8 × EFS1，不能据此评价 EP × EFS 融合梯度跨分片收益，也不能外推跨机性能。

### 为什么要通过 run.sh 启动

当前 [HP 的普通 Mega 适配器](../../hyper_parallel/components/modules/moe/grouped_experts/ep/ep_mega_grouped_experts.py#L54) 只允许用专门的 MXFP8 选项打开 HotReplica。[HyperMulticore 自身支持 A3 BF16 HotReplica](https://github.com/yaoyifanx/hyper-multicore/blob/b887d38c31b4b9cc330bdbed650683ab82f15623/docs/hot_replica.md#支持范围)。为避免跑错基线，启动脚本 [launch.py](launch.py) 在本次进程内为 mega 和 hot 替换 `_MegaExpertsRuntime.configure`。二者都用 BF16 Push、输出端乘路由分数、FP32 partial dW，唯一执行策略区别为 `expert_placement=None` 或 `HotReplicaPlanner(replica_slots_per_rank=2)`。原有 FSDP、权重输入、训练循环和工作区共享继续使用仓内实现。

**单独将 hot.yaml 交给原版训练脚本会跑成普通 MegaMoE。** 以启动参数和 `policy*.json` 为准。适配器依赖下列提交的私有方法，升级后先复核。HotReplica 允许不放副本。`invocations>0, placements=0` 表示观察到规划但未实际复制，`invocations=0` 表示尚未确认进入规划器。两种结果都不能用于声称已测到副本通信收益。

## 2. 模型、数据和训练规格

模型通过 `build_deepseek_v41_validation_config` 从 DeepSeek-V4.1 资产裁剪，`from_config` 初始化，未加载完整预训练权重。适合验证训练路径和短程数值，不能用来报告收敛质量。

| 项目 | 本轮固定值 |
| --- | --- |
| 文本 | 8 层，hidden 5120，64 个注意力头，head_dim 512，词表 129280，宽度不缩减 |
| MoE | 每层 16 个路由专家、1 个共享专家，Top-6，中间维 2304，SwiGLU 限幅 10。原始资产中的 384 个路由专家会被覆盖 |
| 路由 | 真实路由，force_load_balancing=false，辅助损失系数 0.0001，bias 更新率 0.001。关闭候选池、DSpark 和 Engram |
| 视觉 | 8 层，hidden 1024，16 头，中间维 2816，patch 14。冻结 patch_embed 和视觉 blocks，仍有视觉前向计算 |
| 并行 | 8 进程，CP8、EP8、TP1、PP1、DP1，encoder CP1。EP 复用 DP × CP 域。FSDP dp_shard_size=8、edp_shard_size=1，前后预取深度均为 2 |
| 专家布局 | 16 ÷ 8 = 2 个原专家/卡。MoonEP 每卡再留 2 个副本位，物理位置最多 32 个，更新的仍是 16 个逻辑专家 |
| 长度与批量 | 最大打包长度 32768，CP8 下每卡名义 4096 token，Top-6 对应 24576 次选择。micro_batch_size=1，global_batch_size=2，每个更新含两次微批 |
| 数值 | 权重与训练输入使用 BF16，FSDP 规约和优化器主参数使用 FP32。关闭全局低精度及模块级 MXFP8、HiF8、量化 Linear。保留模型要求的内部高精度运算 |
| 训练 | seed 42，梯度裁剪 1.0，token_weighted，重算第 0 至 4 层，训练 20 步，不存 checkpoint。Sinkhorn / Muon 学习率 3e-5，AdamW 1e-5，常数调度 |
| 非 MoE 部分 | 共享专家普通 Linear，CSA2 保留融合算子且无量化投影，MHC megakernel 关闭，mhc_post 和 sinkhorn 选 native。四组保持一致 |

数据为 SuperFlickr 图文预训练，按种子打乱，动态打包并补齐。默认数据根目录如下。

```text
/home/ma-user/work/s3-asset-g-ma-hlge-infra-training/r00988599/hyper-parallel-experiments/SuperFlickr-30K-LARGE-Remastered/
```

交接机上发现 9 个 `data/train-*.parquet`。每条需要 `image.bytes` 与非空 `response`。模型资产路径含 `hyper-a5-...`，这里读取的是配置、分词器和图像处理资产。A3 上不能复用 A5 编译出的动态库。异地部署时复制整个 processor_assets 目录和 engram_disabled.json，保留同一份样本及文件排序。

### A3 和 A5 统一用 MoonEPDevicePlanner

A3 的 **MoonEP + MegaKernel 主实验是 `bash run.sh moon`**。`mega` 特意保留无副本对照，`hot` 保留内置策略，`nf` 不引入 HyperMulticore。只有 MoonEP 主实验需要以下配置。

```yaml
execution_backend: megamoe_managed
execution_options:
  precision: bf16
  placement_policy: bounded
  replica_planner: moonep
  weight_transport: hccl
  defer_replica_gradients: true
  device_route_token_bound: 4096
  device_route_receive_factor: 1.3
```

1. FSDP 恢复原参数，MoonEP 对当前层 Top-6 选择做计数并在 EP 组汇总。HP 的 `MegaMoeExecution.bind_replica_planner` 绑定 HyperMulticore 的 `MoonEPDevicePlanner`。每个原始前向通过 `ExternalMoonPlanner.plan_vote → moonep_device_plan → MoonDevicePlan.Build` 得到配额和副本表。本例使用 Top-6。内部函数名仍有 `current_k64`，配置入口为 `moonep`，传输方式单独设置。
2. HP 在设备上生成物理 ID，压紧空副本位；一次控制表回读同时供 HCCL 切分和 BF16 引擎的 INT32 物理计数使用。8 个来源 × 32 个物理位置，与权重槽顺序一致。BF16 走 exact Push，MegaMoE 内部不再做副本规划。重算沿用原始计划。
3. 前向按需用 HCCL A2AV 发送 BF16 权重。重算和反向复用路由计划，FSDP 恢复本地权重后重新获取副本。前向副本随当前权重表租约释放。EFS1 的副本梯度仍按 FP32 回传，MoonEP 在独立流上归并，FSDP 在消费前等待完成事件。
4. 满批平均 24576 行，倍率 1.3 的实际规划上限为 31949 行。BF16 引擎初始接收预留按 128 对齐到 32000 行，实际按本批物理表执行。缩短 SEQ 时脚本按 SEQ / CP8 更新源 token 上界。规划失败或算子缺失直接报错，不能回退旧 HP 扩展或 Host 后继续计入主实验。

在 A3 上对比异步梯度回传时，只切换 `defer_replica_gradients`，保持样本、绑核和重算层数一致。BF16 不支持跨前反向缓存副本。用 profiler 分别统计前向和反向的权重交换、梯度回传和整步耗时。

每卡必须有 `policy<rank>.json`，并满足下列条件。

- `weight_transport=hccl`。device 和 priced 的 `planner=MoonEPDevicePlanner`，ready 为 `MoonEPReadinessPlanner`。启动器检查实际绑定对象和设备算子调用，统计复用已有主机结果，不为计数追加设备回读。
- `device_plan_calls = observed_plans = 步数 × 8 层 × 2 微批`，3 步为 48，20 步为 320。重算不应重复计数。按层读取动态 HCCL 切分表仍存在。
- `plans_with_guests` 是发生迁移的计划次数。`guest_rows` 累计的是副本个数，并非 token 行数。同一 EP 组每卡观察同一张表，取 rank 0，勿将八卡相加。
- `deferred_returns` 和 `no_incoming` 是各卡实际延后次数和其中没有待收副本梯度的次数。无待收数据的卡仍要参加集合通信，可以先做本地累加和缩放。第一微批在反向返回前汇合，末微批由 FSDP 在消费梯度前等待完成事件。关闭延后时前一计数必须为零。打开时若一直为零，检查是否发生迁移以及参数分片、梯度精度和调度条件。

## 3. 在 A3 上准备

两仓均在 `moonep-hp-plan` 分支。固定 [HyperParallel 运行代码 dd3c2ab5](https://github.com/yaoyifanx/hyper-parallel/commit/dd3c2ab578a0147bf82f33acb3b35b1058554ace) 和 [HyperMulticore b887d38](https://github.com/yaoyifanx/hyper-multicore/commit/b887d38c31b4b9cc330bdbed650683ab82f15623)。HP 后续的交接提交只改文档。以下命令在运行代码一致时保留分支上的新手册。若分支已更新，命令会切回上述代码提交，请继续按本页操作。先激活 A3 的 CANN、torch、torch_npu、Transformers、datasets 及两仓依赖，记录实际版本。

```bash
# 新建干净目录执行，构建会覆盖本地制品
git clone -b moonep-hp-plan https://github.com/yaoyifanx/hyper-parallel.git
git clone -b moonep-hp-plan https://github.com/yaoyifanx/hyper-multicore.git
export HP_ROOT="$PWD/hyper-parallel"
export MC_ROOT="$PWD/hyper-multicore"
git -C "$MC_ROOT" checkout --detach b887d38c31b4b9cc330bdbed650683ab82f15623
git -C "$HP_ROOT" diff --quiet dd3c2ab578a0147bf82f33acb3b35b1058554ace HEAD -- . \
  ':(exclude)scripts/moonep_a3_bf16/README.md' ':(exclude)docs/guide/moonep_replica_communication.zh.md' \
  || git -C "$HP_ROOT" checkout --detach dd3c2ab578a0147bf82f33acb3b35b1058554ace

export KIT="$HP_ROOT/scripts/moonep_a3_bf16"
export OUT_ROOT="$KIT/results"
git -C "$HP_ROOT" rev-parse HEAD
git -C "$MC_ROOT" rev-parse HEAD
npu-smi info
npu-smi info -t topo
python -c 'import torch,torch_npu; print(torch.__version__,torch_npu.__version__,torch.npu.get_device_name(0),torch.npu.device_count())'
(cd "$MC_ROOT" && bash build.sh --soc-list ascend910_93 --jobs 16)
# 本实验不需要 HP 旧的 --moonep-plan 扩展。使用 A3 重新构建的 HyperMulticore。
cd "$KIT"
```

选同一组互通的 8 张逻辑卡，在调度器或容器中限制可见设备，确认没有他人作业。若 A3 有 16 张逻辑卡，记录具体选择和 NUMA 位置。统一绑核策略，启动脚本只限制线程数，不自动绑核。默认使用 MTE，不复用 A5 UDMA 参数。若只排查 NF，可跳过 HyperMulticore 构建。构建后注意在新终端重新设置路径变量。

```bash
# 数据挂载与 YAML 不同时，按 A3 实际绝对路径设置这三项
# export DATA_ROOT=/data/SuperFlickr-30K-LARGE-Remastered
# export ASSETS=/data/processor_assets
# export ENGRAM=/data/engram_disabled.json
unset CHECK_ONLY A3_PLAN A3_DEFER A3_FACTOR A3_COST_ROWS A3_GRADIENT_OVERLAP_ROWS
export A3_ISOLATED=0 MOONEP_PROFILE_STEP=-1
(
  set -eo pipefail
  export CHECK_ONLY=1 OUT_ROOT="$KIT/results/parse"
  for mode in nf mega moon hot; do bash run.sh "$mode"; done
  for plan in priced ready; do A3_PLAN=$plan A3_FACTOR=1.2 bash run.sh moon; done
  A3_DEFER=0 A3_FACTOR=1.5 bash run.sh moon
)
```

`CHECK_ONLY` 验证资产、数据分片和训练框架的实际配置解析，不会启动多卡训练。检查解析输出中 `use_mxfp8=False`、`weight_format` 和 `linear_format` 为空、`quantized_linears=None`。每次调用都会在输出根目录创建独立子目录，实际运行参数见 `config.yaml`。

## 4. 实验顺序和停止条件

### E0　先验证梯度和检查点重算

在空闲卡上先跑仓内 4 卡用例。第一个用例比较普通 EP 和 MoonEP，第二个覆盖 EP2 × EFS2、NF 与 MegaMoE、多段和整体重算以及两次 SGD 更新。用例的原平台标注为 910B，A3 上需核实实际执行结果；被跳过不能计为通过。

```bash
(
  cd "$HP_ROOT" || exit 1
  source "$MC_ROOT/build/native/payload/hyper_multicore/lib/set_env.bash"
  export PYTHONPATH="$HP_ROOT:$MC_ROOT:${PYTHONPATH:-}"
  export HYPER_MULTICORE_SHMEM_DATA_ENGINE=mte
  export HYPER_PARALLEL_NATIVE_OUTPUT_ROOT="$HP_ROOT/build/native/payload/hyper_parallel"
  python -m pytest -q -rs tests/torch/expert_parallel/test_moonep_family.py \
    tests/torch/expert_parallel/test_moonep_multi_checkpoint.py
)
```

### E1　8 卡冒烟和精度对照

```bash
cd "$KIT"
(
  set -eo pipefail
  export STEPS=3 SEQ=8192 OUT_ROOT="$KIT/results/smoke-$(date +%Y%m%d-%H%M%S)"
  for mode in nf mega moon hot; do bash run.sh "$mode"; done
  A3_DEFER=0 bash run.sh moon
  for plan in priced ready; do A3_PLAN=$plan bash run.sh moon; done
  python summary.py "$OUT_ROOT"/*/ | tee "$OUT_ROOT/summary.jsonl"
)
```

核查每组均为 8 个专家层、2 个微批，日志包含 `VLM experts`、`A3_CASE`、`VLM batch` 和 3 个 `FULL_STEP`，8 个 rank 都写出结果。检查 loss、grad_norm 有限，所有 rank 完整结束。若 8192 装不下图文样本，统一切到 16384 并复核有效样本，禁止只调整某一组。

相同 seed 仍可能出现路由分叉。先比较相同输入和初始权重下的第 1 步，记录 loss 绝对差、grad_norm 相对差。建议把 loss 绝对差超过 0.01 或梯度范数相对差超过 1% 作为排查触发条件。低于阈值仅代表通过冒烟。若发现偏差，先复跑同组估计噪声，再固定同一层输入、Top-K ID 和分数，检查输出、dX、dScore 及归回原专家后的 dW1/dW2。逐个核对空专家、热点突变、重算开启与关闭，统计相对 L2 误差和最大绝对差。不能拿不同物理副本位置直接比较梯度。本目录的脚本没有自动导出逐层张量，需在精度异常时另做定点采集。

### E2　正式整网性能

先跑 32768。若显存不足，保留 OOM rank、阶段和峰值，四组统一降到 16384 重跑。一次只改长度，保持 8+8 层、16 专家、Top-6 和两微批。数据首次缓存单独预热，各组使用相同本地缓存，性能轮关闭 profiler。

```bash
cd "$KIT"
export SEQ=32768 STEPS=20 MOONEP_PROFILE_STEP=-1
export OUT_ROOT="$KIT/results/perf-$SEQ-$(date +%Y%m%d-%H%M%S)"
(
  set -eo pipefail
  for mode in nf mega hot moon moon hot mega nf hot moon nf mega; do
    bash run.sh "$mode"
  done
  python summary.py "$OUT_ROOT"/*/ | tee "$OUT_ROOT/summary.jsonl"
)
```

每组 3 轮。本轮 moon 用 device、倍率 1.3、延后开启。每轮取第 6 至 20 步，同一步先取 8 卡 `ms` 最大值，再求中位与 P95。15 个有效步的最近秩 P95 等于最大值，适合发现异常，长尾结论可加跑 60 步确认。三轮取各轮中位数的中位数，保留每轮原值。

- 整步耗时下降百分比为 `100 × (hot_ms − moon_ms) / hot_ms`。吞吐提升为 `100 × (hot_ms / moon_ms − 1)`。两者分母不同。
- `packed_slots_s` 按 `2 × SEQ × 1000 / ms` 估算打包位置吞吐，包含补齐和图像位置。CP8 不再乘 8。报告有效文本 token/s 时另取实际 loss mask 计数。
- 建议三轮方向一致、整步下降至少 3%、精度检查通过且峰值显存可接受时再报明确收益。差异落在重复波动范围时结论写“未区分”。记录 `fetch_ms`，数据等待异常应复测，不能仅删掉不利样本。

`median_forward_ms`、`median_backward_ms` 使用每步整步最慢的那张卡，分别累加两个微批再取中位数。原始 `rank*.json` 还保留 `microbatches` 的输入间隔、前向、反向、反向后处理以及整步的 `tail_ms`。它们是当前流事件间隔，包含依赖等待。各区间中位数相加通常不等于整步中位数。

### E3　只改变一个条件

| 比较 | 固定项 | 看什么 |
| --- | --- | --- |
| device 的 A3_DEFER=0 和 1 | 相同路由、接收倍率 1.3 | 首步数值、延后次数、无待收数据的卡、两个微批的反向和步尾 |
| device 和 priced | A3_DEFER=1、倍率 1.3 | 在原计划上计入传输代价后，能否减少可省的副本，最慢卡是否变慢 |
| priced 和 ready | 同一组三项成本、相同接收上限 | 就绪时间估计能否减少入核偏差、dispatch 等待和最晚完成时间 |
| device 的 1.2、1.3、1.5 | 长度、成本、延后和输入顺序 | 容量校验、迁移次数、峰值显存和整步的关系 |

`ready` 使用独立的 [MoonEPReadinessPlanner](https://github.com/yaoyifanx/hyper-multicore/blob/b887d38c31b4b9cc330bdbed650683ab82f15623/hyper_multicore/modules/mega_moe/hot_replica/planner/readiness.py)。它复用设备候选，比较保留、撤销部分独立副本和全部本地等合法方案。按来源和目标估计权重就绪、dispatch、串行 GMM 和 combine 的完成时间，再计入反向重传及未掩盖的梯度回传，比较所有卡中最晚的完成时间。依据来自本次路由。打分图只捕获整数运算，副本搬运仍由 MoonEP 调度。估计值需用 E4 的真实时间线核实。

`A3_COST_ROWS` 依次为前向读权重、反向恢复、梯度回传的每副本等效计算行数。`1024,256,768` 仅是试验起点。先用 E4 估计关键路径上每副本暴露的微秒数，除以每行计算微秒数并取整。用同一参数复跑 priced 和 ready。若已扣除可掩盖的梯度时间，保持 `A3_GRADIENT_OVERLAP_ROWS=0`，避免重复扣减。三项全零的基线用 device。

```bash
cd "$KIT"
(
  set -eo pipefail
  export OUT_ROOT="$KIT/results/ablation-$(date +%Y%m%d-%H%M%S)"
  export SEQ=${SEQ:-32768} STEPS=20 MOONEP_PROFILE_STEP=-1
  export A3_COST_ROWS=1024,256,768 A3_GRADIENT_OVERLAP_ROWS=0 A3_DEFER=1 A3_FACTOR=1.3
  A3_PLAN=device A3_DEFER=0 bash run.sh moon
  for plan in device priced ready; do A3_PLAN=$plan bash run.sh moon; done
  for factor in 1.5 1.2; do A3_PLAN=device A3_FACTOR=$factor bash run.sh moon; done
  python summary.py "$OUT_ROOT"/*/ | tee "$OUT_ROOT/summary.jsonl"
)
```

先筛一轮，再将候选和 hot 交替跑三轮，沿用 E2 口径。若 `fetch_ms` 干扰明显，可设 `export A3_ISOLATED=1` 让所有对照组统一使用独立加载器，先核对输入序列再重跑，结果单列。

接收倍率要求 1 至 4 且能表示为整数百分比。规划硬上限为 `ceil(本次全组有效选择总数 × 倍率 / EP)`。满长满批的 1.2、1.3、1.5 分别允许 29492、31949、36864 行。倍率同时传入设备规划和引擎初始接收预留，按 128 对齐的预留空间不会放宽规划上限。可核对 [引擎绑定](../../hyper_parallel/distributed/expert_parallel/moonep/megamoe_execution.py) 及 [守恒与上限校验](../../hyper_parallel/distributed/expert_parallel/moonep/routing/bounded.py)。通过校验只证明该批未超限，不能保证所有分布可解或整网不会 OOM。副本位、离散切分和工作区都可能成为限制。

若 1.2 失败，停止该组并保留日志、配置、rank、步号及错误。把“无法满足容量”“非法 ID 或行数不守恒”“设备内存不足”分开报告。对已完成的目录单独执行 `python summary.py <完整运行目录>`。不丢 token，不把放宽约束后的结果填回原组。

### E4　八卡外部和 MegaMoE 内部 profiler

每次训练只采第 8 步的一个微批。两个微批分开跑，避免采集第一个影响第二个。默认对比 hot、device、ready 和关闭延后的 device。若 E2 降低了 SEQ，这里保持相同长度。

```bash
cd "$KIT"
(
  set -eo pipefail
  root="$KIT/results/profile-$(date +%Y%m%d-%H%M%S)"
  export STEPS=10 SEQ=${SEQ:-32768} MOONEP_PROFILE_STEP=8
  export MOONEP_INTERNAL=1 MOONEP_INTERNAL_ALL_RANKS=1
  export A3_FACTOR=1.3 A3_DEFER=1 A3_COST_ROWS=1024,256,768 A3_GRADIENT_OVERLAP_ROWS=0
  for mb in 1 2; do
    export MOONEP_PROFILE_MICRO=$mb OUT_ROOT="$root/mb$mb"
    bash run.sh hot
    A3_PLAN=device bash run.sh moon
    A3_PLAN=ready bash run.sh moon
    A3_PLAN=device A3_DEFER=0 bash run.sh moon
    for dir in "$OUT_ROOT"/*/; do
      for rank in {0..7}; do test -s "${dir}profile/internal$rank.json"; done
      python "$HP_ROOT/scripts/analyze_moonep_entry.py" "${dir}profile" \
        --ranks 0 1 2 3 4 5 6 7 > "${dir}entry.csv"
    done
  done
)
```

需要无副本对照时，在循环内加 `bash run.sh mega`。NF 仅采外部时间线，另用单独输出目录运行，不交给入核分析脚本。每个 MegaMoE 运行目录应有 8 份 `profile/internal*.json` 和 8 卡外部数据库 `ascend_pytorch_profiler_*.db`。若 A3 环境只导出了原始 trace，先用配套 torch_npu 工具完成数据库导出。若内部采集不支持，保留错误，可单独设 `MOONEP_INTERNAL=0` 重采外部，内部耗时注明缺失。

按同一步、微批、层、原始前向或重算、反向调用对齐。先确认八卡时钟同源、调用顺序和数量一致，跨时钟域先校时。检查下列区间。

1. **入核前**　对齐 Top-K、统计 AllGather、排序、设备规划、一次主机控制表回读、HCCL 权重传输和物理 ID 就绪。检查哪张卡最后提交，哪张卡最后真正启动。必要时回看前一层的计算和流等待。
2. **入核与核内**　[分析脚本](../analyze_moonep_entry.py) 的 `entry.csv` 按设备最早和最晚入核的两张卡计算 `entry_skew_ms = host_delta_ms + queue_delta_ms`。两项可为负，排队差包含依赖等待。`after_last_entry_ms` 是最后入核至全组最晚结束的区间。再从内部 trace 看 dispatch、GMM1、GMM2、combine、dX、dW 的空隙。切勿把入核偏差和内部等待重复相加。
3. **核外反向**　分开量反向开始至首个反向专家核、相邻专家核间隙、最后一个专家核结束至微批末端。单列重算、权重恢复、梯度 A2AV、按来源本地求和、累加和完成事件等待。无待收梯度的卡也必须完成本次通信。比较同层开启和关闭延后时，下一项依赖计算实际提前了多少。
4. **步尾**　微批 1 重点看累加，微批 2 看最终梯度消费。该 profiler 窗口在单个微批内结束，且包含采集同步，不能据此给优化器计时。用 E2 的 `post_backward_ms`、`tail_ms` 和整步核实等待有没有后移。若还需区分裁剪、更新与同步，补采覆盖完整训练步的外部时间线。多流重叠只计算实际阻塞后继任务的区间。

## 5. 结果交接和故障定位

每组用运行目录名、variant、A3_DEFER、A3_FACTOR 和成本参数标识。每次归档 `config.yaml`、`hp.sha`、可用时的 `mc.sha`、`npu.txt`、`train.log`、8 份 `rank*.json` 和 `policy*.json`。补充 CANN、驱动、Torch、torch_npu、CPU 亲和性、数据版本与 profiler 目录。`summary.py` 会拒绝缺步、混入 profiler、非有限 loss 或 grad_norm 的结果。

| 组别 | 规划证据 | 首步 loss / grad_norm | 三轮中位 ms | P95 ms | 峰值 GiB | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| nf | collective_managed | 待填 | 待填 | 待填 | 待填 | |
| mega | configured > 0，无 planner | 待填 | 待填 | 待填 | 待填 | |
| hot | invocations / placement_candidates / placements | 待填 | 待填 | 待填 | 待填 | |
| moon / device | device_plan_calls = 320 / rank（20 步） | 待填 | 待填 | 待填 | 待填 | |
| moon / device，关闭延后 | deferred_returns = 0 | 待填 | 待填 | 待填 | 待填 | |
| moon / priced | costs、guest_rows | 待填 | 待填 | 待填 | 待填 | |
| moon / ready | MoonEPReadinessPlanner、guest_rows | 待填 | 待填 | 待填 | 待填 | |

`placements` 记录实际提交副本执行的次数，不能把 8 卡重复观察的同一层相加。候选多而提交少时，检查 `protocol_rejections` 和 `heap_rejections`。重算可复用路由，参考 `route_replays`。`peak_bytes` 为 Torch NPU 分配器累计峰值，不能代表全部 SHMEM 或设备常驻显存，另记录设备侧峰值。若 hot 没有实际副本，优先保留真实路由结论，再用固定热点的层级实验补充，禁止把合成负载当作真实整网结果。

优先排查顺序如下。

1. nf 都无法启动，先看数据路径、模型资产、CSA2 融合算子、视觉算子及 A3 版本兼容性。四组共享同一模型，若替换公共算子须统一重测。
2. mega 或 hot 独有失败，检查 ascend910_93 制品、MTE、Host 规划器及 FP32 partial dW 协议。不要把 MXFP8 A5 的 shell 直接拿来运行。
3. moon 若报告设备规划缺失，检查 HP 分支版本、HyperMulticore 的 ascend910_93 制品、算子注册和 UB。若报告容量规划失败，保留失败批次，核实真实 token 数和副本位，禁止静默切换到 balanced。
4. 首步一致、后续发散，检查输入打包、Router bias 更新、重算时的路由和参数版本、梯度累加与副本归并。先找出第一处偏差，再做性能归因。
