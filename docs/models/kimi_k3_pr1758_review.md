# Kimi K3 PR #1758 整改前代码审查（ce120923）

> 这是针对 `ce120923` 的历史审查，保留了当时的复现结果和整改建议。后续版本已处理 SP 重复切分、Embedding、QB padding、标签移位、KDA 门控、视觉配置和合并冲突。当前状态见[进展](kimi_k3_progress.md)及[迁移记录](kimi_k3_migration_log.md)。

2026-12-12 · **当时的建议为修改后再合并（Request changes）**

最重要的发现是远端 PR 在 TP＋SP＋EP 下会把不同 token 的结果混在一起。两进程 FP32 对照已经复现，本地未提交的修复消除了该组件误差。另有两个影响训练正确性的问题在本地仍然存在，分别是公共词嵌入包装跳过子类计算，以及文本 padding 进入 MoE 均衡统计。建议先修这些问题，再评估图文混训的长期误差。

## 审查范围

| 版本 | 本次检查的内容 |
| --- | --- |
| 远端 PR `ce120923` | 按与主仓的共同祖先 `5f347895` 比较，共 3 个提交、55 个文件，新增 4,548 行、删除 280 行。审查覆盖模型族、数据、分布式构建、Trainer、测试和文档。变更清单〔1〕 |
| 本地工作区 | 单独检查 SP、FP32 行投影及配套测试。此前的单卡与八卡 100 步对照使用了这些未提交改动。本地额外改动清单〔2〕 |
| 远端 master `01ac4f08` | 在独立副本试合并 PR，处理两处冲突后复跑相关单测和 CPU 探针。未改动开发分支和远端。 |

下文行号以 PR 头为准，专门标注的工作区部分除外。源码相对链接打开当前工作区，两个版本有差异时以行号旁的函数名为准。本地实验文件按编号列在文末。

## 一、合并前应解决的问题

### 1. TP＋SP 下 Latent MoE 重复切分 token，远端仍有错误

**位置** [parallel_moe.py](../../hyper_parallel/models/kimi_k3/components/parallel_moe.py) 第 107–117、176–179、187–210 行，涉及 `latent_moe_sharding`、`bind_parallel` 和 `routed_experts`。

SP 已让 TP 两个 rank 持有不同的序列片段。PR 只在 CP 轴声明序列切分，TP 轴仍为 `Replicate`。启用 EP 后又按 TP rank 切一次，随后把来自不同序列位置的结果拼回。共享专家也按复制输入规约，QB 汇总时还排除了持有不同 token 的 TP 轴。

用同一份 FP32 MoE 测试输入、权重和未切分参考，在两个 CPU 进程上运行 TP2＋SP＋EP2。先检查声明，再用独立诊断把布局断言改为打印，去掉 padding mask，保留输出、梯度及回放断言。

| 检查项 | PR 头 | 本地工作区 |
| --- | --- | --- |
| TP 输入和输出 | 均为 `Replicate` | 均为 `Shard(1)` |
| 无 padding mask 的前向 | 首个 microbatch 两个 rank 各有 48/48 个元素超差，最大绝对差分别约 0.9424、1.6300 | 4 步最大输出绝对差 `1.19e-7`，最大参数梯度绝对差 `2.98e-8`，续训回放一致 |
| 带 padding mask 的组件测试 | 首先触发布局断言 | EP1、EP2 各完成 4 步，QB 更新与断点回放通过 |

**建议** 将本地 SP 修复和对应回归用例一并纳入 PR。EP 直接分派本地 token，专家权重在专家维保持 `Shard(0)`，共享专家独立处理序列聚合和切回。用户约定 TP 同时开启 SP，应在配方或构建时明确校验。当前工作区仅在启用 `fp32_row_parallel` 时拒绝 TP 无 SP 的配置。

PR 布局断言〔3〕 · PR 前向误差〔4〕 · 本地同输入结果〔5〕 · 本地带 mask 回放〔6〕

### 2. 公共词嵌入修复改变了其他模型的计算

**位置** [forward_rewriter.py](../../hyper_parallel/distributed/_builder/forward_rewriter.py) 第 1056–1063、1105–1113 行，`_wrap_vocab_parallel_embedding`。

包装器接收所有 `nn.Embedding` 子类。只要设置了 `padding_idx`，就直接调用 `F.embedding`，跳过子类的 `forward` 和额外参数。用 Transformers 自带的 `Gemma3TextScaledWordEmbedding` 复现，设置缩放为 3，取权重为全 1 的非 padding 行。在模拟 TP rank 0 的本地分片上，基线返回 `[3, 3]`，PR 和工作区均返回 `[1, 1]`。普通 K3 embedding 的索引测试覆盖不到这个回归。

**建议** 在分片安装时处理本地 padding 行，并保留子类原始调用语义。对无法安全转换的子类明确拦截。补测 padding 行所属与非所属 rank，以及带缩放子类的前向和梯度。基线结果〔7〕 · PR 结果〔8〕

### 3. 文本训练混用了注意力掩码和有效 token 掩码

**位置** [modeling_kimi_k3.py](../../hyper_parallel/models/kimi_k3/modeling_kimi_k3.py) 第 119–127 行， [packed_runtime.py](../../hyper_parallel/models/kimi_k3/packed_runtime.py) 第 63–84 行， [quantile_balancing.py](../../hyper_parallel/models/kimi_k3/components/quantile_balancing.py) 第 76–81 行。

`_forward_prepared` 将 `~attention_mask.bool()` 当作路由 padding。使用仓库 TextPackingCollator、TextParallelBatch、K3 runtime 和真实 MoE，配合最小 decoder 复现了两种后果。

| 输入 | 实际结果 | 影响 |
| --- | --- | --- |
| compressed，5 个真实 token 补齐到 8 | `attention_mask=None`，每个专家的直方图计数从 5 变为 8 | 对齐长度会影响下一步的路由偏置，即使补齐位置的标签均为 `-100` |
| dense，5 个 token，无补齐 | `[1,1,5,5]` 的因果掩码展平为 25 项，QB 只接受 5 项 | 报 `padding_mask must have shape [tokens]` |

**建议** 在 collator 保留真实 token 的有效位，利用新主仓的 `token_valid_mask` 沿 CP 和 SP 切片。四维注意力 mask 只表达可见性。SFT 提示词虽不计入 loss，仍应计入路由，不能从 `labels != -100` 推断 padding。新增相同样本不同补齐长度的 QB 直方图和偏置对照。此问题在文本路径复现，现有图文实验使用二维有效位掩码，尚无证据把第 59 步尖峰归因于它。

### 4. 两处主仓冲突、两项失败单测

| 位置 | 复现与建议 |
| --- | --- |
| [data/constants.py](../../hyper_parallel/data/constants.py) 第 97 行附近 | 主仓已加入 `shift_labels`、`token_valid_mask` 和 `logical_batch_size` 等字段。保留主仓字段集合，补入 PR 对 `DEFAULT_FIELD_PACK_DIMS` 的改动。 |
| [checkpoint_callback.py](../../hyper_parallel/trainer/callbacks/checkpoint_callback.py) 第 382 行附近 | 主仓保存在线数据读取布局，PR 保存模型训练状态。两部分都需要，丢弃任一项会影响相应场景的恢复。 |
| [test_combination_regressions.py](../../tests/ut/codegen/test_combination_regressions.py) 第 131 行 | 旧断言从命名规则查找 `output_attn_res_proj`。PR 已在 `get_model_sharding` 对叶子显式声明。建议改查最终布局，覆盖 8 层中的 17 个投影。 |
| [test_source_shard.py](../../tests/ut/distributed/test_source_shard.py) 第 65–77 行 | PR 新增测试还要求 `experts.0.w1.weight` 使用 RaggedShard。实际 EP 已使用 `experts.w1/w2/w3` 和 `Shard(0)`。改测这三项的 EP mesh 及缺失 mesh 时的报错。 |

在独立副本按上表处理冲突后，两个失败项仍可复现。另用小模型直接检查现有接口，17 个 AttnRes 叶子均有声明，三个专家投影均选择了 EP mesh。应保留这些语义检查，避免为了通过旧断言重新引入 RaggedShard。

试合并日志〔9〕 · 临时冲突处理差异〔10〕 · 布局检查〔11〕

## 二、特定输入下可复现的问题

下表各项在 PR、工作区和临时合并副本中均复现。应明确支持范围，优先防止静默计算错误。

| 场景和位置 | 复现结果 | 建议 |
| --- | --- | --- |
| 未预移位的 packed 标签，[modeling_kimi_k3.py](../../hyper_parallel/models/kimi_k3/modeling_kimi_k3.py) 第 130–136 行 | 只传 `labels` 时对本地整段左移。两篇文档 `[1,2]`、`[3,1]` 得到 `[2,3,1,-100]`，第一篇末尾开始预测下一篇的首 token。CP 切点还可能丢失目标。 | 在切分前按文档构造 `shift_labels`，或让 packed 接口拒绝未对齐标签。现有 100 步配方提供了预移位标签。 |
| 公共 KDA 接管门控，[kimi_delta_attention.py](../../hyper_parallel/components/modules/attention/kimi_delta_attention/kimi_delta_attention.py) 第 199–210 行 | 只检查源 norm 参数，统一换成 sigmoid。对合法的 SiLU 门控测试件，输入全 1、gate 为 0 时，输出从 0 变为约 0.5。固定版 K3 使用 sigmoid，对照一致。 | 保留原门控语义，或对不支持的激活显式拒绝。将 K3 专属转换限制在模型侧。 |
| 多帧媒体，[omni_transform.py](../../hyper_parallel/models/kimi_k3/omni_transform.py) 第 52–63 行及 [packed_runtime.py](../../hyper_parallel/models/kimi_k3/packed_runtime.py) 第 98–112 行 | 网格 `[3,4,4]`、合并核 2×2 时两处按 12 行取特征。[视觉塔](../../hyper_parallel/models/kimi_k3/components/vision.py) 第 467–483 行先按时间求均值，只产生 4 行，实际索引越界。 | 将投影后行数统一为 `(H/kh) × (W/kw)`。暂不支持多帧时，预处理应明确拒绝。单图 `T=1` 不触发。 |
| 视觉模型族直接构建，[vision.py](../../hyper_parallel/models/kimi_k3/components/vision.py) 第 501–518 行及 [spatial_patch_projection.py](../../hyper_parallel/components/modules/vision/spatial_patch_projection.py) 第 110–120 行 | 直接传原始 K3 视觉配置或顶层配置给相应组件，均缺少 `hidden_size`。源码分别使用 `vt_hidden_size` 和 `text_hidden_size`，官方配置为 1024 和 7168。 | 统一转换为源端 VisionTowerConfig / ProjectorConfig，增加原始配置构建测试。当前整网接管已构建实例的路径可用。 |
| ShareGPT，[omni_transform.py](../../hyper_parallel/models/kimi_k3/omni_transform.py) 第 30–34 行 | `sample_format="sharegpt"` 下含 `conversations` 的记录通过 `is_valid_sample`，编码却只读取 `messages`。 | 复用父类的 ShareGPT 转换，或在创建 transform 时限定格式。 |
| packed 微批量大于 1，[packed_runtime.py](../../hyper_parallel/models/kimi_k3/packed_runtime.py) 第 65–67 行 | 两行输入直接报要求 `[1,T]`。新主仓支持主动申请展平，K3 尚未接入。 | 当前文档注明 `micro_batch_size=1`。后续对接 `requires_flattened_packed_batch`，同步平移每行的图像起点并验证样本隔离。 |

CPU 探针〔12〕 · 远端 PR 结果〔8〕 · 本地工作区结果〔13〕 · 试合并结果〔14〕

## 三、模型族设计和公共框架影响

| 模块 | 审查判断 | 整改建议 |
| --- | --- | --- |
| RMSNorm、SiTU、AttnRes | [KimiRMSNorm](../../hyper_parallel/models/kimi_k3/components/rms_norm.py) 保留源模型先舍入再乘权重的顺序。SiTU 复用公共 MLP。AttnRes 由源 decoder 管理历史，公共函数负责计算。 | 保留这些数学和状态边界。RMSNorm 若要合并到公共模型族，应先验证舍入顺序、输入梯度和权重梯度。 |
| Gated MLA | [gated_mla.py](../../hyper_parallel/models/kimi_k3/components/gated_mla.py) 过滤 KDA 专用元数据、处理 NoPE 参数、将双返回值适配为单 Tensor，并同步 planner 的输出声明。TP1 限制仅针对联合反向优化，TP＋纯 Ulysses 的前向和普通反向均有组件覆盖。 | 保留薄适配和拓扑校验。可复用公共注册逻辑，避免长期同步两套构造签名。删除适配前应同时验证 local、CP 和 planner 输出。 |
| 源码兼容 | [source_compat.py](../../hyper_parallel/models/kimi_k3/source_compat.py) 第 177–197 行会恢复临时 FLA 模块。第 232–312 行对 HF 缓存类的初始化以及 mask、AttnRes 函数做持久替换。同进程再次使用同一份源模块时，原始参考可能已经被改写。 | 将源模型对照放在独立进程，增加先后加载测试。尽量用实例或子类限定改动范围。核对 [K2.6 的依赖](../../hyper_parallel/models/kimi_k26/adapter/registration.py)，公共的 OutputRecorder 兼容逻辑可单独放置。 |
| 视觉塔 | [vision.py](../../hyper_parallel/models/kimi_k3/components/vision.py) 有 779 行，同时维护原生构造和按类名递归接管。第 640–680 行用 `__new__` 跳过构造，再复制公开属性和私有注册表，容易漏掉新版源模型新增的状态。 | 优先只维护一套配置映射和派生 buffer 重建逻辑，明确允许接管的子模块与必需字段。以已有 eager 前反向对照约束重构。 |
| Trainer 与 DCP | [base.py](../../hyper_parallel/trainer/base.py) 第 1365 行按 `model_parts` 调用更新钩子，[checkpoint_callback.py](../../hyper_parallel/trainer/callbacks/checkpoint_callback.py) 第 382、969 行从 `trainer.model` 读写状态。单模型图文续训有证据，多分段模型的状态归属尚无对应测试。 | 统一状态所有者，测试无钩子的其他模型、多个模型分段、旧 checkpoint、缺失状态和重复恢复。现有原生 Trainer 路径可继续使用。 |
| 工作区 FP32 行投影 | [linear.py](../../hyper_parallel/components/modules/linear/linear.py) 的 NPU 路径用 BF16 反向，非 NPU 分支用 FP32 线性计算后交由 autograd 反传。[precompiled_boundary.py](../../hyper_parallel/distributed/_builder/precompiled_boundary.py) 第 290 行给首个输出转 dtype，影响范围扩展至公共分片描述。 | 保留显式开关和默认关闭。补充未启用时其他模型的回归、真实多输出边界、验证模式和 NPU 输入及权重梯度对照。CPU 通过不能证明 NPU 自定义反向一致。 |

### 规模和性能风险

- **专家计算。** [parallel_moe.py](../../hyper_parallel/models/kimi_k3/components/parallel_moe.py) 第 196–205 行使用 EPContext 进行 all-to-all，随后 `counts.cpu().tolist()`。[independent_experts.py](../../hyper_parallel/models/kimi_k3/components/independent_experts.py) 第 99–108 行按本地专家循环执行三次线性投影。当前 K3 没有使用 MoonEP 或 grouped GEMM。按官方 896 个专家、EP4 估算，每层每个 rank 有 224 个本地专家，循环会调用 672 次 `F.linear`，包含空分组。先测分发、等待和计算耗时，再评估对接公共 GroupedExperts。保留 SiTU、latent 投影和 FP32 加权合并语义。
- **视觉计算。** [vision.py](../../hyper_parallel/models/kimi_k3/components/vision.py) 第 44–65 行 eager 路径对全部视觉 patch 构造方阵，再屏蔽跨媒体区域。多张图片拼接后的显存随总 patch 数平方增长。当前八卡同一 DP 副本内四个 rank 均计算完整图像。建议测多图显存峰值，并先验证逐图分段 eager。SDPA 已有独立精度差异。
- **同步开销。** [quantile_balancing.py](../../hyper_parallel/models/kimi_k3/components/quantile_balancing.py) 第 95–103 行每层逐组归约直方图，再通过 `bool(histogram.sum())` 取回设备结果。建议在真实层数下统计同步时间。以上是代码路径分析，尚无本轮吞吐测量。

## 四、测试结果与证据边界

| 本次实测 | 结果 |
| --- | --- |
| 远端 PR 改动涉及的 9 个 UT 文件〔15〕 | 60 通过，2 失败，另有 67 个子测试通过。原基线的 AttnRes 断言〔16〕 通过。 |
| 本地含未提交改动的 10 个 UT 文件〔17〕 | 71 通过，同样 2 失败，另有 67 个子测试通过。 |
| 临时合并主仓后复测〔18〕 | 60 通过，同样 2 失败，另有 67 个子测试通过。 |
| 两进程 Gloo | 带 mask 的组件用例〔19〕取自工作区，覆盖 TP2＋SP＋EP1/EP2。无 mask 诊断〔20〕只跑 TP2＋SP＋EP2。组件用例自行同步梯度、使用 SGD 和本地 checkpoint。 |
| 代码质量 | PR 的 `git diff --check` 通过。仓库 autogit 包装器只接受 GitCode，改用相同的 `run_pylint_review` 检查 44 个存续或新增 Python 文件，超时文件单独重跑。仍有 W0621 同名嵌套类、E1131 类型推断等提示，未判定 lint 全绿。分文件输出〔21〕 · 重跑〔22〕 |

**代码质量的具体改法。** [modeling_kimi_k3.py](../../hyper_parallel/models/kimi_k3/modeling_kimi_k3.py) 第 42、68 行的工厂和内部类重名。可把外层工厂改名为 `KimiK3ModelFactory` 并同步修改注册目标，保留内部模型架构名。Pylint 对 Torch C 扩展和联合类型的提示需结合实际 Python 版本复核。`data/constants.py` 的文件头沿用原基线。

**原有精度证据。** 本轮未重跑 NPU 100 步。已有工作区裁剪整网的纯文本最大梯度范数相对差为 0.793%，图文为 5.85%。单卡视觉 eager 与源实现的模块对照通过。图文第 59 步只回放单卡专家 ID 后仍差 2.81%，其中包含历史参数漂移。建议用同一份第 58 步权重和路由偏置回放第 59 步，区分历史漂移和单步反向差异。[精度报告](kimi_k3_precision_report.md)

**尚未解决的其他问题。** 原生 Trainer 可运行，Codegen 仍报告 KimiRMSNorm 缺少 inline 声明〔23〕。四卡 KDA halo 卷积梯度超差在原基线也有复现，单独跟踪。完整官方权重、真实视频整网及长程收敛尚未验收。

## 五、建议的整改顺序

1. **先让待合并的代码可以复验。** 同步主仓并解决两处冲突，纳入工作区 SP 修复，更新两项过期测试。在 CI 固定运行 TP2＋SP＋EP1/EP2 的前向、输入梯度、参数梯度和 QB 回放。
2. **修复公共回归与数据语义。** 保留 embedding 子类行为和 KDA 门控语义。独立传递有效 token 掩码，并在切分前生成文档内标签。为多帧、ShareGPT、微批量大于 1 的输入补支持或明确限制。
3. **在同一提交上完成整网对照。** 将最小裁剪配置和生成小样本的方法纳入仓库，覆盖 BSND、TND、图文、DCP 和 QB。现有 [分析计划](../../analysis/optimization_plan.yaml) 仍引用个人路径和早期 6 项测试，无法单独复现后续验收。
4. **最后再做结构精简和性能优化。** 先拆清源码兼容和视觉接管职责，再评估 grouped GEMM、视觉分段计算与同步开销。每项改动分别保留源模型对照和固定输入的梯度回归。

<details>
<summary>本地实验文件索引</summary>

编号对应实验工作区中的相对路径。原始日志、临时探针和训练产物保存在本地，不随仓库分发。

| 编号 | 本地路径 |
| --- | --- |
| 1 | `output/kimi_k3_pr1758_review_20261212/files_pr.txt` |
| 2 | `output/kimi_k3_pr1758_review_20261212/files_workspace.txt` |
| 3 | `output/kimi_k3_pr1758_review_20261212/sp_case_pr.log` |
| 4 | `output/kimi_k3_pr1758_review_20261212/sp_forward_pr.log` |
| 5 | `output/kimi_k3_pr1758_review_20261212/sp_forward_worktree.log` |
| 6 | `output/kimi_k3_pr1758_review_20261212/sp_case_worktree.log` |
| 7 | `output/kimi_k3_pr1758_review_20261212/probes_base.log` |
| 8 | `output/kimi_k3_pr1758_review_20261212/probes_pr.log` |
| 9 | `output/kimi_k3_pr1758_review_20261212/merge_check.log` |
| 10 | `output/kimi_k3_pr1758_review_20261212/integration_resolution.diff` |
| 11 | `output/kimi_k3_pr1758_review_20261212/layout_checks.log` |
| 12 | `output/kimi_k3_pr1758_review_20261212/review_probes.py` |
| 13 | `output/kimi_k3_pr1758_review_20261212/probes_worktree.log` |
| 14 | `output/kimi_k3_pr1758_review_20261212/probes_integration.log` |
| 15 | `output/kimi_k3_pr1758_review_20261212/ut_pr.log` |
| 16 | `output/kimi_k3_pr1758_review_20261212/ut_base.log` |
| 17 | `output/kimi_k3_pr1758_review_20261212/ut_worktree.log` |
| 18 | `output/kimi_k3_pr1758_review_20261212/ut_integration.log` |
| 19 | `output/kimi_k3_pr1758_review_20261212/sp_case.py` |
| 20 | `output/kimi_k3_pr1758_review_20261212/sp_forward.py` |
| 21 | `output/kimi_k3_pr1758_review_20261212/pylint_final.log` |
| 22 | `output/kimi_k3_pr1758_review_20261212/pylint_retry.log` |
| 23 | `output/kimi_k3_trainer_repair/tp_ce120923/v41_recipe/fp32_row_parallel/vlm_100/mixed8.log` |

</details>
