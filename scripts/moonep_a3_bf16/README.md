# A3 交接手册 | MoonEP BF16 整网验证

目标是在一台 Atlas A3 上使用同一组 8 张逻辑卡，回答三个问题。

1. 不启用 FP8 量化时，MoonEP 的前向、重算、反向梯度和更新能否通过校验？
2. BF16 MegaMoE 上，FSDP 配合 MoonEP 管理副本，相对内置 HotReplica 的整步时间和峰值显存怎样？相对无副本基线，副本本身是否值得？
3. 变化主要来自路由规划、权重和梯度交换、MegaMoE 内核，还是输入等待和优化器？

**当前状态**　四份 YAML 已在交接机上通过 HyperParallel 配置解析及模块替换解析，已从模型资产实际构建裁剪后的配置对象。A3 原生制品、8 卡训练、精度和性能均待实机验证。文中阈值是建议的实验判据，未测出任何 A3 性能数字。

## 1. 先选对实验组

| 命令参数 | 配置和执行方式 | 要回答的问题 |
| --- | --- | --- |
| `nf` | [nf.yaml](nf.yaml)，MoonEP + collective_managed，BF16 分组矩阵乘和集合通信 | 不依赖 HyperMulticore 的参考路径，先查模型、数据、FSDP 和重算 |
| `mega` | [mega.yaml](mega.yaml)，BF16 MegaMoE Push，无专家副本 | 固定 MegaMoE，测不迁移副本的成本 |
| `hot` | [hot.yaml](hot.yaml)，BF16 MegaMoE Push + 内置 HotReplicaPlanner，每卡最多 2 个副本 | 主要对照。由内置代价模型决定本次是否复制 |
| `moon` | [A3 BF16 YAML](../../training_config_moonep_8p_a3_bf16.yaml)，MoonEP + megamoe_managed，MoonEPDevicePlanner + HCCL，每卡最多 2 个副本 | 主实验。HyperMulticore 规划副本，HP 生成物理 ID、分发权重并交付梯度，MegaMoE 计算并收发 token |

**先看 moon 对 hot，再看两者各自对 mega。** nf 对 moon 包含执行器、通信和数值实现差异，只能看端到端变化。主实验固定 EP8 × EFS1，不能据此评价 EP × EFS 融合梯度跨分片收益，也不能外推跨机性能。

### 为什么要通过 run.sh 启动

当前 [HP 的普通 Mega 适配器](https://github.com/yaoyifanx/hyper-parallel/blob/f9548d418ba08dff5e30b0995e06952eaeeb371e/hyper_parallel/components/modules/moe/grouped_experts/ep/ep_mega_grouped_experts.py#L54) 只允许用专门的 MXFP8 选项打开 HotReplica。[HyperMulticore 自身支持 A3 BF16 HotReplica](https://github.com/yaoyifanx/hyper-multicore/blob/edb1336e8e38e7a3abc67e9a6b64cc1c0acfccc1/docs/hot_replica.md#支持范围)。为避免跑错基线，启动脚本 [launch.py](launch.py) 在本次进程内为 mega 和 hot 替换 `_MegaExpertsRuntime.configure`。二者都用 BF16 Push、输出端乘路由分数、FP32 partial dW，唯一执行策略区别为 `expert_placement=None` 或 `HotReplicaPlanner(replica_slots_per_rank=2)`。原有 FSDP、权重输入、训练循环和工作区共享继续使用仓内实现。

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
  device_route_token_bound: 4096
  device_route_receive_factor: 1.3
```

1. FSDP 恢复原参数，MoonEP 对当前层 Top-6 选择做计数并在 EP 组汇总。HP 的 `MegaMoeExecution.bind_replica_planner` 绑定 HyperMulticore 的 `MoonEPDevicePlanner`。每个原始前向通过 `ExternalMoonPlanner.plan → moonep_device_plan → MoonDevicePlan.Build` 得到配额和副本表。这里没有 Top8 限制。
2. HP 在设备上生成物理 ID，压紧空副本位；一次控制表回读同时供 HCCL 切分和 BF16 引擎的 INT32 物理计数使用。8 个来源 × 32 个物理位置，与权重槽顺序一致。BF16 走 exact Push，MegaMoE 内部不再做副本规划。重算沿用原始计划。
3. 权重按需走 HCCL A2AV，梯度由 MoonEP 的 FSDP 回调归并。A3 不开启 MXFP8 双缓存、Peer 权重映射或 MXFP8 延迟梯度开关。A5 的 `weight_transport: peer` 和 `hccl` 仍可选，旧 `k64_peer` 和 `k64` 配置保留兼容性。
4. 满批平均 24576 行，倍率 1.3 的实际规划上限为 31949 行。BF16 引擎初始接收预留按 128 对齐到 32000 行，实际按本批物理表执行。缩短 SEQ 时脚本按 SEQ / CP8 更新源 token 上界。规划失败或算子缺失直接报错，不能回退旧 HP 扩展或 Host 后继续计入主实验。

每个 rank 的 `policy*.json` 必须显示 `planner=MoonEPDevicePlanner`、`weight_transport=hccl`。`device_plan_calls` 统计实际提交成功的 HyperMulticore 设备规划调用。预期为每步 8 层 × 2 微批，3 步 48 次、20 步 320 次。启动器拒绝旧 balanced 入口，训练结束和汇总脚本都会检查调用次数。读回 HCCL 清单是预期行为，不能据此推断在 CPU 上规划。

## 3. 在 A3 上准备

两个仓库均使用 `moonep-hp-plan` 分支。启动脚本和配置随 HyperParallel 一起检出。HyperMulticore 已有的 [edb1336](https://github.com/yaoyifanx/hyper-multicore/commit/edb1336e8e38e7a3abc67e9a6b64cc1c0acfccc1) 提供独立设备规划器。使用独立的干净源码目录，构建会替换本地制品。先激活 A3 适配的 CANN、torch、torch_npu、Transformers、datasets 以及两仓依赖，记录实际版本。

```bash
# 在两个仓库的共同父目录执行。已有检出时在各仓切换到 moonep-hp-plan 并执行 git pull --ff-only。
git clone -b moonep-hp-plan https://github.com/yaoyifanx/hyper-parallel.git
git clone -b moonep-hp-plan https://github.com/yaoyifanx/hyper-multicore.git
export HP_ROOT="$PWD/hyper-parallel"
export MC_ROOT="$PWD/hyper-multicore"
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
for mode in nf mega moon hot; do CHECK_ONLY=1 bash run.sh "$mode" || break; done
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
for mode in nf mega moon hot; do STEPS=3 SEQ=8192 bash run.sh "$mode" || break; done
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
  set -e
  for mode in nf mega hot moon moon hot mega nf hot moon nf mega; do
    bash run.sh "$mode"
  done
  python summary.py "$OUT_ROOT"/*.* | tee "$OUT_ROOT/summary.jsonl"
)
```

每组 3 轮。moon 只接受 MoonEPDevicePlanner。每轮取第 6 至 20 步，同一步先取 8 卡 `ms` 最大值，再求中位与 P95。15 个有效步的最近秩 P95 等于最大值，适合发现异常，长尾结论可加跑 60 步确认。三轮取各轮中位数的中位数，保留每轮原值。

- 整步耗时下降百分比为 `100 × (hot_ms − moon_ms) / hot_ms`。吞吐提升为 `100 × (hot_ms / moon_ms − 1)`。两者分母不同。
- `packed_slots_s` 按 `2 × SEQ × 1000 / ms` 估算打包位置吞吐，包含补齐和图像位置。CP8 不再乘 8。报告有效文本 token/s 时另取实际 loss mask 计数。
- 建议三轮方向一致、整步下降至少 3%、精度检查通过且峰值显存可接受时再报明确收益。差异落在重复波动范围时结论写“未区分”。记录 `fetch_ms`，数据等待异常应复测，不能仅删掉不利样本。

### E3　独立采集 profiler

```bash
cd "$KIT"
export OUT_ROOT="$KIT/results/profile-$(date +%Y%m%d-%H%M%S)"
for mode in hot moon mega nf; do
  STEPS=10 SEQ=32768 MOONEP_PROFILE_STEP=8 MOONEP_PROFILE_MICRO=2 \
    MOONEP_INTERNAL=1 bash run.sh "$mode" || break
done
```

若 E2 已调整长度，这里同步调整。第 8 步第 2 个微批观察最终梯度交付。另跑第 1 个微批对照累加行为。仓内 `benchmark_moonep_vlm.py` 对 8 卡采集 torch_npu CPU/NPU 外部时间线，MegaMoE 组另外导出 `profile/internal0.json` 和 `internal4.json`，NF 无内部 trace。第 2 个微批的 profiler 窗口不覆盖完整 optimizer step，整步数据以 E2 为准。若 A3 版本不支持内部采集，保留错误并用 `MOONEP_INTERNAL=0` 单独采外部，不能声称已验证内部耗时。

按同一层和微批对齐各卡事件。先看路由统计与主机读取，再看副本权重等待、进入 MegaMoE 的最早和最晚时间、dispatch、两次 GMM、combine、重算、反向 dX/dW 和副本梯度返回。多流通信总时长不能直接相加，报告阻塞下一项计算的部分。若内部时间相近，先定位最慢卡在进入引擎前和离开引擎后等待了多久。若卡时钟未对齐，用公共同步点校正后再比较。

## 5. 结果交接和故障定位

每次归档 `config.yaml`、`hp.sha`、可用时的 `mc.sha`、`npu.txt`、`train.log`、8 份 `rank*.json` 和 `policy*.json`。补充 CANN、驱动、Torch、torch_npu、CPU 亲和性、数据版本与 profiler 目录。`summary.py` 会拒绝缺步、混入 profiler、非有限 loss 或 grad_norm 的结果。

| 组别 | 规划证据 | 首步 loss / grad_norm | 三轮中位 ms | P95 ms | 峰值 GiB | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| nf | collective_managed | 待填 | 待填 | 待填 | 待填 | |
| mega | configured > 0，无 planner | 待填 | 待填 | 待填 | 待填 | |
| hot | invocations / placement_candidates / placements | 待填 | 待填 | 待填 | 待填 | |
| moon | device_plan_calls = 320 / rank（20 步） | 待填 | 待填 | 待填 | 待填 | |

`placements` 记录实际提交副本执行的次数，不能把 8 卡重复观察的同一层相加。候选多而提交少时，检查 `protocol_rejections` 和 `heap_rejections`。重算可复用路由，参考 `route_replays`。`peak_bytes` 为 Torch NPU 分配器累计峰值，不能代表全部 SHMEM 或设备常驻显存，另记录设备侧峰值。若 hot 没有实际副本，优先保留真实路由结论，再用固定热点的层级实验补充，禁止把合成负载当作真实整网结果。

优先排查顺序如下。

1. nf 都无法启动，先看数据路径、模型资产、CSA2 融合算子、视觉算子及 A3 版本兼容性。四组共享同一模型，若替换公共算子须统一重测。
2. mega 或 hot 独有失败，检查 ascend910_93 制品、MTE、Host 规划器及 FP32 partial dW 协议。不要把 MXFP8 A5 的 shell 直接拿来运行。
3. moon 若报告设备规划缺失，检查 HP 分支版本、HyperMulticore 的 ascend910_93 制品、算子注册和 UB。若报告容量规划失败，保留失败批次，核实真实 token 数和副本位，禁止静默切换到 balanced。
4. 首步一致、后续发散，检查输入打包、Router bias 更新、重算时的路由和参数版本、梯度累加与副本归并。先找出第一处偏差，再做性能归因。
