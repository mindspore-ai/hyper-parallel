# 出发点

目前发现使用hp rsi的过程中，流程遵循能力比较差

- 一些关键步骤缺失影响rsi系统功能，比如经验没有dump的话，后续优化同类型模型的时候不能复用经验
- 一些关键约束没有检查，比如agent可能修改预期范围外的文件，在利用hyper代码时直接修改了torch源码

co ris是一个整合各类rsi的通用框架，内部提供一些通用组件方便快速实现特定rsi流程，以及不同rsi的公平对比。我们将hp rsi接入到co rsi的同时，复用co rsi组件以及进行流程规范化

- 编排层：S4 复用 DefaultOrchestrator，完成迭代优化流程的调度。
- 算子层：复用 latest_accepted 选择父版本、resource_guard 检查候选，并分别基于 CachedFailureSampler 和 AgenticMutator 实现 Profile 缓存复用与优化代码交付。
- 基础设施层：复用评测执行、源码快照和证据归档组件，统一管理候选版本及其评测结果。

# 使用

确保已安装 Co-RSI，在 Python 3.11～3.13 环境中运行，例如：

本机需要装有codex

```bash
cd /home/hzk/rsi-1130/hyper-co/hyper_parallel/integration/co-rsi
python main.py \
  --model-dir /home/hzk/rsi-1130/data/SmolLM2-360M \
  --source-root /home/hzk/rsi-1130/hyper-parallel \
  --output /home/hzk/rsi-1130/exp/smollm2-$(date +%Y%m%d-%H%M%S) \
  --gbs 36 --mbs 9 --seq 4096 \
  --target-mfu-percent 20 \
  --time-budget-minutes 300
```

gbs, mbs, seq 约束输入与流程，并且与mfu优化直接相关，不同的配置可能导致不同的mfu优化迭代路径

一般直接调用main脚本，传入相关参数即可启动

# 实现

## 流程

调用agent完成 hp rsi对应的s0到s3，其中s3要按照 hyper-parallel/hyper_parallel/integration/co-rsi/prompts/adapter_protocol.py 生成adapter文件，这个文件供co rsi路程使用，有规定的输入和输出

后续启动co rsi run，先跑baseline，然后多轮迭代，每一个迭代中进行
- select 复用co rsi原生，选择最近通过gate的一个代码版本
- rollout 按照adapter协议从代码版本中得到profile。这个有cache功能，因为有时候可能一个代码版本gate失败，需要反复优化
- diagnose 参考mfu riser，找一些优化点
- optimize 参考mfu riser，进行方案验证和实际方法修改
- filter 复用co rsi原生，检查修改范围是否合理，修改内容是否可以通过python compile
- gate 按照adapter协议产生性能、显存、内存相关指标
- experience 生成当前迭代的经验

满足mfu要求和用满时间，即终止

## agent调用机制

不同功能的agent作为一个role，有自己的role prompt 描述产物和要做什么

实际传递给agent由四部分prompt拼接而成，user prompt （启动时用户传入）、role prompt（描述这个agent要做什么）、common prompt（一些公共约束，比如要按照声明的产物进行产出）、context prompt（co rsi流程产生的prompt），按照先后级别表示优先级

prompt 需要提供标准化的产物声明，描述这个阐述放置在哪里以及检查函数，如果执行完没有通过产物检查会带上历史错误重跑，还提供了占位符，用于执行过程中动态传入一些信息，或者传入一些可复用的文本

## benchmark机制

prepare s3中按照adapter协议生成满足特定输入进行不同功能的验证

一般提供两类任务，一个任务用于采集profile，一个任务用于产生性能和精度指标，通过对这个adapter文件不同输入实现


**修改gate机制，指标按照mfu、显存、内存优先级，如果当前指标有提升接受，在容差范围内则看下一个优先级，劣化则拒绝。这样可以接受只优化显存的修改，只优化显存也是有意义的，优化的显存可以让后续进行更激进的性能优化。原始mfu riser流程好像只是根据mfu来接受或者拒绝一个修改**

## 经验机制

**现在不同流程拆分为不同agent进行，需要agent感知其他agent工作，要不然一个优化通过不了gate的话，后续继续提这个优化，导致卡主**

**现存co rsi的经验存在一些缺陷，一个是加入的经验内容长度有固定长度限制，一个是加入的内容好像只有一些指标没有细节文本**

复用了co rsi经验机制的一些流程，比如使用一些回调收集关键的id

调用一个agent进行经验总结，根据session id（描述agent会话）和execute id（描述benchmark执行情况）生成一条总结写入到experience json中，总结包含参考、修改点、预期收益、实际收益、经验教训之类的

common prompt有占位符，将experience json内容填入

## 输出目录结构

- benchmark 下面是execute id，记录了每次adapter执行的信息
- chat 下面是session id，记录了每个session的信息
- prepare_xxx 每个prepare阶段自己的产物目录
- source 归档的源码
- run co rsi自己生成的目录
- experience.json
- progresss.jsonl 阶段进展一般看这个


# 现在hp rsi不足

- s3 阶段分布式矩阵检查感觉冗余，s3只需要检查好前面的推荐并行就好，这些多余并行可能并不会用到。如果s4有使用其他并行，可以在s4中单独检查
- mfu统计测量口径没有统一。有时候使用skill中保存的理论峰值，有时候是agent自己算的实际峰值
- 精度要求太严格。agent实际跑的时候，要求完全对齐，导致大部分优化都过不了
- 优化方向好像有问题，有一些步提交的改进太小通过不了gate，好像优化时候需要预估收益按照收益排序没有实际生效
- 还有前面s0到s3阶段感觉是为性能优化准备的，但是s4又支持性能优化的mfu riser和通用优化的autoserarch，如果使用autoresearch
- skill太复杂，流程太多，产物太多，关键内容描述步清晰

# hp rsi 嵌入 co rsi 实验结果

## 原生 hp-rsi

| 轮次 | 耗时/分钟 | 主要优化点 | 本轮基线 MFU | 预期 MFU | 实际 MFU | MFU 相对收益 | 峰值显存/GiB | 显存相对收益 | 结果 |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 准备 | 270.90 | 模型接入、数值纠错、重建基线、前期融合探索、矩阵与长测验证、代码整理 | — | — | — | — | — | — | 三步优化开始前的准备工作 |
| 1 | 1.97 | 扫描 CE 分块大小与整层重计算数量<br>[1a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3-baseline4096-ac25/result.json) （AC25，CE4096，对照）<br>[1b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3-chunk1024-ac23/result.json) （AC23，CE1024）<br>[1c](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3-chunk2048-ac24/result.json) （AC24，CE2048）<br>[1d](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3-chunk512-ac23/result.json) （AC23，CE512） | 1a: —<br>1b: 13.07%（1a）<br>1c: 13.07%（1a）<br>1d: 13.07%（1a） | 1a: 对照复测，无新增算法收益<br>1b: 未记录数值预期<br>1c: 未记录数值预期<br>1d: 未记录数值预期 | 1a: 13.07%<br>1b: 13.22%<br>1c: 13.09%<br>1d: 13.23% | 1a: —<br>1b: +1.18%<br>1c: +0.18%<br>1d: +1.29% | 1a: 27.29<br>1b: 27.37<br>1c: 26.86<br>1d: 26.90 | 1a: —<br>1b: -0.27%<br>1c: +1.58%<br>1d: +1.45% | 短测精度通过，非最终验收 |
| 2 | 7.02 | 缩小 CE 工作区，减少整层重计算<br>[2a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r2-baseline512-ac23/result.json) （AC23，CE512，对照）<br>[2b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r2-chunk128-ac22/result.json) （AC22，CE128）<br>[2c](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r2-chunk256-ac22/result.json) （AC22，CE256）<br>[2d](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r2-chunk64-ac22/result.json) （AC22，CE64） | 2a: —<br>2b: 13.22%（2a）<br>2c: 13.22%（2a）<br>2d: 13.22%（2a） | 2a: 对照复测，无新增算法收益<br>2b: 未记录数值预期<br>2c: 未记录数值预期<br>2d: 未记录数值预期 | 2a: 13.22%<br>2b: 13.27%<br>2c: 13.36%<br>2d: 12.75% | 2a: —<br>2b: +0.35%<br>2c: +1.03%<br>2d: -3.57% | 2a: 26.90<br>2b: 27.99<br>2c: 28.11<br>2d: 27.93 | 2a: —<br>2b: -4.06%<br>2c: -4.49%<br>2d: -3.84% | 短测精度通过，非最终验收 |
| 3 | 10.05 | 继续测试 CE 与重计算的显存边界<br>[3a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r3-baseline256-ac22/result.json) （AC22，CE256，对照）<br>[3b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r3-chunk128-ac21.log) （AC21，CE128）<br>[3c](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r3-chunk256-ac21.log) （AC21，CE256）<br>[3d](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r3-chunk512-ac22/result.json) （AC22，CE512） | 3a: —<br>3b: 13.37%（3a）<br>3c: 13.37%（3a）<br>3d: 13.37%（3a） | 3a: 对照复测，无新增算法收益<br>3b: 未记录数值预期<br>3c: 未记录数值预期<br>3d: 未记录数值预期 | 3a: 13.37%<br>3b: —<br>3c: —<br>3d: 13.32% | 3a: —<br>3b: —<br>3c: —<br>3d: -0.32% | 3a: 28.11<br>3b: —<br>3c: —<br>3d: 28.34 | 3a: —<br>3b: —<br>3c: —<br>3d: -0.83% | 3a: 短测精度通过，非最终验收<br>3b: OOM，无完整筛选结果<br>3c: OOM，无完整筛选结果<br>3d: 短测精度通过，非最终验收 |
| 4 | 4.63 | DP2 / DP4 并行布局筛选<br>[4a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r4-dp2-ce256-ac21/result.json) （AC21）<br>[4b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r4-dp4-ce256-ac20/result.json) （AC20） | — | 未记录数值预期 | 4a: 13.20%<br>4b: 13.08% | — | 4a: 27.44<br>4b: 27.49 | 4a: —<br>4b: — | 短测精度失败，未保留 |
| 5 | 4.18 | 交叉熵缓冲所有权复用 v1<br>[5a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r5-owned256-ac16.log) （AC16，CE256）<br>[5b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r5-owned256-ac18.log) （AC18，CE256）<br>[5c](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r5-owned256-ac20/result.json) （AC20，CE256）<br>[5d](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r5-owned256-ac22/result.json) （AC22，CE256） | — | 未记录数值预期 | 5a: —<br>5b: —<br>5c: 13.45%<br>5d: 13.32% | — | 5a: —<br>5b: —<br>5c: 27.88<br>5d: 25.00 | 5a: —<br>5b: —<br>5c: —<br>5d: — | 5a: OOM，无完整筛选结果<br>5b: OOM，无完整筛选结果<br>5c: 短测精度失败，未保留<br>5d: 短测精度失败，未保留 |
| 6 | 5.50 | 修复缓冲复用的输入字段契约，测试 AC19<br>[6a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r6-control256-ac22/result.json) （AC22，对照）<br>[6b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r6-owned1024-ac19.log) （AC19，CE1024）<br>[6c](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r6-owned256-ac19.log) （AC19，CE256）<br>[6d](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r6-owned512-ac19.log) （AC19，CE512） | 6a: —<br>6b: 13.37%（6a）<br>6c: 13.37%（6a）<br>6d: 13.37%（6a） | 6a: 对照复测，无新增算法收益<br>6b: 未记录数值预期<br>6c: 未记录数值预期<br>6d: 未记录数值预期 | 6a: 13.37%<br>6b: —<br>6c: —<br>6d: — | — | 6a: 28.11<br>6b: —<br>6c: —<br>6d: — | 6a: —<br>6b: —<br>6c: —<br>6d: — | 6a: 短测精度通过，非最终验收<br>6b: OOM，无完整筛选结果<br>6c: OOM，无完整筛选结果<br>6d: OOM，无完整筛选结果 |
| 7 | 2.80 | 缓冲复用 v2，回到可容纳的 AC20<br>[7a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r7-owned1024-ac20/result.json) （AC20，CE1024）<br>[7b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r7-owned2048-ac20.log) （AC20，CE2048）<br>[7c](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r7-owned256-ac20/result.json) （AC20，CE256）<br>[7d](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r7-owned512-ac20/result.json) （AC20，CE512） | — | 未记录数值预期 | 7a: 13.38%<br>7b: —<br>7c: 13.45%<br>7d: 13.39% | — | 7a: 28.32<br>7b: —<br>7c: 27.88<br>7d: 27.98 | 7a: —<br>7b: —<br>7c: —<br>7d: — | 7a: 短测精度通过，非最终验收<br>7b: OOM，无完整筛选结果<br>7c: 短测精度通过，非最终验收<br>7d: 短测精度通过，非最终验收 |
| 8 | 3.82 | 缓存 Attention 输出，减少重计算<br>[8a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r8-owned256-ac20-control/result.json) （AC20，CE256，对照）<br>[8b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r8-owned256-ac22-sac12/result.json) （AC22，CE256，缓存12层）<br>[8c](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r8-owned256-ac22-sac4/result.json) （AC22，CE256，缓存4层）<br>[8d](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r8-owned256-ac22-sac8/result.json) （AC22，CE256，缓存8层） | 8a: —<br>8b: 13.50%（8a）<br>8c: 13.50%（8a）<br>8d: 13.50%（8a） | 8a: 对照复测，无新增算法收益<br>8b: 未记录数值预期<br>8c: 未记录数值预期<br>8d: 未记录数值预期 | 8a: 13.50%<br>8b: 13.55%<br>8c: 13.44%<br>8d: 13.46% | 8a: —<br>8b: +0.37%<br>8c: -0.48%<br>8d: -0.34% | 8a: 27.88<br>8b: 26.18<br>8c: 25.39<br>8d: 25.79 | 8a: —<br>8b: +6.10%<br>8c: +8.93%<br>8d: +7.52% | 短测精度通过，非最终验收 |
| 9 | 7.68 | 联合调整 Attention 缓存与整层重计算<br>[9a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r9-ac20-sac8.log) （AC20，缓存8层）<br>[9b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r9-ac21-sac16/result.json) （AC21，缓存16层）<br>[9c](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r9-ac22-sac12-control/result.json) （AC22，缓存12层，对照）<br>[9d](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r9-ac22-sac22/result.json) （AC22，缓存22层） | 9a: 13.58%（9c）<br>9b: 13.58%（9c）<br>9c: —<br>9d: 13.58%（9c） | 9a: 未记录数值预期<br>9b: 未记录数值预期<br>9c: 对照复测，无新增算法收益<br>9d: 未记录数值预期 | 9a: —<br>9b: 13.81%<br>9c: 13.58%<br>9d: 13.81% | 9a: —<br>9b: +1.71%<br>9c: —<br>9d: +1.70% | 9a: —<br>9b: 28.02<br>9c: 26.18<br>9d: 27.17 | 9a: —<br>9b: -7.02%<br>9c: —<br>9d: -3.78% | 9a: OOM，无完整筛选结果<br>9b: 短测精度通过，非最终验收<br>9c: 短测精度通过，非最终验收<br>9d: 短测精度通过，非最终验收 |
| 10 | 7.13 | 继续扫描 Attention 缓存与重计算边界<br>[10a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r10-ac20-sac4/result.json) （AC20，缓存4层）<br>[10b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r10-ac21-sac16-control/result.json) （AC21，缓存16层，对照）<br>[10c](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r10-ac21-sac21.log) （AC21，缓存21层）<br>[10d](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r10-ac24-sac24/result.json) （AC24，缓存24层） | 10a: 13.80%（10b）<br>10b: —<br>10c: 13.80%（10b）<br>10d: 13.80%（10b） | 10a: 未记录数值预期<br>10b: 对照复测，无新增算法收益<br>10c: 未记录数值预期<br>10d: 未记录数值预期 | 10a: 13.51%<br>10b: 13.80%<br>10c: —<br>10d: 13.75% | 10a: -2.12%<br>10b: —<br>10c: —<br>10d: -0.41% | 10a: 28.28<br>10b: 28.02<br>10c: —<br>10d: 24.48 | 10a: -0.92%<br>10b: —<br>10c: —<br>10d: +12.63% | 10a: 短测精度通过，非最终验收<br>10b: 短测精度通过，非最终验收<br>10c: OOM，无完整筛选结果<br>10d: 短测精度通过，非最终验收 |
| 11 | 51.15 | [11a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r11-inductor-nativecast-norm.log) Inductor 编译 RMSNorm，验证融合收益<br>[11b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r11-native-control/result.json) Inductor 编译 RMSNorm，验证融合收益（对照） | 11a: 13.81%（11b）<br>11b: — | 11a: 14.54～16.25%<br>11b: 对照复测，无新增算法收益 | 11a: —<br>11b: 13.81% | — | 11a: —<br>11b: 28.02 | 11a: —<br>11b: — | 11a: OOM，无完整筛选结果<br>11b: 短测精度通过，非最终验收 |
| 12 | 8.65 | 增加重计算，为编译 RMSNorm 预留显存<br>[12a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r12-inductor-norm-ac24/result.json) （AC24）<br>[12b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r12-native-ac24-control/result.json) （AC24，对照） | 12a: 13.58%（12b）<br>12b: — | 12a: 未给 MFU；预计净省 0.05～0.15 秒<br>12b: 对照复测，无新增算法收益 | 12a: 13.32%<br>12b: 13.58% | 12a: -1.94%<br>12b: — | 12a: 24.77<br>12b: 23.69 | 12a: -4.55%<br>12b: — | 短测精度通过，非最终验收 |
| 13 | 3.67 | [13](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r13-explicit-compiled-norm/result.json) 显式替换 RMSNorm，检查融合路径是否命中 | 13.58%（12b） | 未给 MFU；预计净省 0.05～0.15 秒 | 13.47% | -0.83% | 23.69 | +0.00% | 执行路径未命中，不能采信为方案收益 |
| 14 | 9.02 | [14](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r14-bound-compiled-norm.log) 绑定模型 forward，修复编译接线 | — | 未给 MFU；预计净省 0.05～0.15 秒 | — | — | — | — | 运行失败或未交付完整结果 |
| 15 | 12.97 | [15](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r15-compile-context-diagnostic.log) 诊断编译上下文与图捕获 | — | 未记录数值预期 | — | — | — | — | 运行失败或未交付完整结果 |
| 16 | 16.77 | [16](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r16-split-checkpoint-compiled-norm/result.json) 拆分 Attention / MLP 重计算并编译 RMSNorm | — | 未给 MFU；预计净省 0.08～0.20 秒 | 16.62% | — | 19.93 | — | 短测精度失败，未保留 |
| 17 | 5.60 | [17](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r17-split-native-control.log) 拆分重计算的原生 RMSNorm 对照 | — | 对照复测，无新增算法收益 | — | — | — | — | OOM，无完整筛选结果 |
| 18 | 5.88 | [18](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r18-split-native-cache24/result.json) 原生分段重计算配合 Attention 缓存 | — | 未记录数值预期 | 13.81% | — | 27.71 | — | 短测精度通过，非最终验收 |
| 19 | 2.05 | [19](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r19-official-inductor-split-norm/result.json) 使用官方 Inductor 入口编译 RMSNorm | — | 未给 MFU；预计步时 9.30～10.00 秒 | 16.62% | — | 19.93 | — | 短测精度失败，未保留 |
| 20 | 29.23 | [20a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r20-exact-norm/result.json) 保持原生舍入的精确 RMSNorm<br>[20b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r20-native-control/result.json) 保持原生舍入的精确 RMSNorm（对照） | 20a: 13.80%（20b）<br>20b: — | 20a: 未给 MFU；预计净省 0.80～1.10 秒<br>20b: 对照复测，无新增算法收益 | 20a: 14.97%<br>20b: 13.80% | 20a: +8.48%<br>20b: — | 20a: 24.99<br>20b: 28.02 | 20a: +10.82%<br>20b: — | 20a: 执行路径未命中，不能采信为方案收益<br>20b: 短测精度通过，非最终验收 |
| 21 | 2.52 | 精确 RMSNorm 配合更少整层重计算<br>[21a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r21-exact-norm-ac14-sac14.log) （AC14，缓存14层）<br>[21b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r21-exact-norm-ac17-sac16.log) （AC17，缓存16层） | 14.97%（20a） | 21a: 未给 MFU；预计净省 0.35～0.80 秒<br>21b: 未给 MFU；预计净省 0.20～0.50 秒 | — | — | 21a: —<br>21b: — | 21a: —<br>21b: — | OOM，无完整筛选结果 |
| 22 | 1.93 | [22](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r22-exact-norm-ac18-sac16.log) 精确 RMSNorm 的 AC18 显存边界 | 14.97%（20a） | 未给 MFU；预计净省 0.10～0.35 秒 | — | — | — | — | OOM，无完整筛选结果 |
| 23 | 3.50 | [23](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r23-exact-norm-ac19-sac16/result.json) 回退 AC19 验证精确 RMSNorm | 14.97%（20a） | 未给 MFU；预计净省 0.10～0.25 秒 | 15.24% | +1.78% | 27.35 | -9.44% | 短测精度通过，非最终验收 |
| 24 | 22.78 | 精确 RMSNorm 加融合 RoPE<br>[24a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r24-exact-norm-rope-ac19-sac16.log) （AC19，缓存16层）<br>[24b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r24-exact-norm-rope-ac19-sac16-r1/result.json) （AC19，缓存16层，重试） | 15.24%（23） | 未给 MFU；预计净省 0.05～0.15 秒 | 24a: —<br>24b: 15.47% | 24a: —<br>24b: +1.47% | 24a: —<br>24b: 27.35 | 24a: —<br>24b: +0.00% | 24a: 运行失败或未交付完整结果<br>24b: 短测精度通过，非最终验收 |
| 25 | 2.80 | [25](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r25-native-ce-backward/result.json) 精简原生 CE 反向，删除冗余临时量 | 15.47%（24b） | 未给 MFU；预计净省 0.10～0.25 秒 | 15.55% | +0.54% | 27.44 | -0.34% | 短测精度通过，非最终验收 |
| 26 | 7.05 | [26](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r26-native-ce-lowmem-ac18/result.json) 提前释放 CE 临时量，尝试 AC18 | — | 未给 MFU；预计净省 0.08～0.20 秒 | 15.74% | — | 28.43 | — | 短测精度通过，非最终验收 |
| 27、28 | 9.90 | 第27轮：选择性重建 MLP 中间量，减少整层重计算<br>[27a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r27-selective-mlp-ac0.log) （AC0）<br>[27b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r27-selective-mlp-ac4.log) （AC4）<br>第28轮：[28](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r28-causal-rightdown/result.json) 切换因果 right-down Attention 调度 | 第27轮：—<br>第28轮：— | 第27轮：未给 MFU；预计净省 0.25～0.65 秒<br>第28轮：未给 MFU；预计净省 0.30～0.70 秒 | 第27轮：—<br>第28轮：16.62% | 第27轮：—<br>第28轮：— | 27a: —<br>27b: —<br>28: 28.38 | 27a: —<br>27b: —<br>28: — | 第27轮：OOM，无完整筛选结果<br>第28轮：短测精度失败，未保留 |
| 29 | 3.75 | [29](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r29-selective-mlp-ac12/result.json) MLP 选择性重建回退到 AC12 | — | 未给 MFU；预计净省 0.05～0.30 秒 | 16.00% | — | 28.09 | — | 短测精度通过，非最终验收 |
| 30 | 5.18 | [30](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r30-selective-attention-mlp-ac8.log) 组合 Attention / MLP 存储优化，尝试 AC8 | — | 未给 MFU；预计净省 0.15～0.45 秒 | — | — | — | — | OOM，无完整筛选结果 |
| 31 | 5.15 | [31](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r31-selective-attention-mlp-ac10/result.json) 组合存储优化回退到 AC10 | — | 未给 MFU；预计净省 0.10～0.30 秒 | 16.05% | — | 28.09 | — | 短测精度通过，非最终验收 |
| 32 | 3.40 | [32](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r32-logexp-norm-selective-ac10/result.json) log-exp 精确 RMSNorm 内核 | — | 未给 MFU；预计净省 0.20～0.40 秒 | 16.55% | — | 28.09 | — | 短测精度通过，非最终验收 |
| 33 | 15.03 | [33](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r33-hybrid-norm-selective-ac10/result.json) 混合 tile 布局精确 RMSNorm | — | 未给 MFU；预计净省 0.10～0.25 秒 | 16.85% | — | 28.09 | — | 短测精度通过，非最终验收 |
| 34 | 28.27 | [34](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r34-user-policy-reference/result.json) 按更新后的用户精度规则采集参考 | — | 未记录数值预期 | 13.81% | — | 28.02 | — | 参考轨迹采集，不是优化晋级 |
| 35、36 | 2.10 | 第35轮：[35](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r35-user-policy-current/result.json) 按更新后的精度规则复验当前候选<br>第36轮：[36](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r36-user-policy-rightdown/result.json) 新精度规则下重试 right-down Attention | 第35轮：—<br>第36轮：— | 第35轮：未给 MFU；预计净省 0.00～0.00 秒<br>第36轮：未给 MFU；预计净省 0.30～0.70 秒 | 第35轮：16.59%<br>第36轮：17.94% | 第35轮：—<br>第36轮：— | 35: 28.09<br>36: 28.02 | 35: —<br>36: — | 第35轮：短测精度通过，非最终验收<br>第36轮：短测精度失败，未保留 |
| 37 | 11.07 | [37](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r37-scalar-rightdown/result.json) 仅比较 loss / 梯度范数，复验 right-down | — | 未给 MFU；预计净省 0.30～0.70 秒 | 17.98% | — | 28.02 | — | 短测精度通过，非最终验收 |
| 38、39 | 11.15 | 第38轮：[38](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r38-native-rms-sdpa/result.json) 原生融合 RMSNorm 配合 SDPA<br>第39轮：[39](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r39-native-rms-rightdown/result.json) 原生融合 RMSNorm 配合 right-down | 第38轮：—<br>第39轮：— | 第38轮：未给 MFU；预计净省 0.50～0.80 秒<br>第39轮：未给 MFU；预计净省 0.50～0.80 秒 | 第38轮：18.20%<br>第39轮：19.54% | 第38轮：—<br>第39轮：— | 38: 28.09<br>39: 28.02 | 38: —<br>39: — | 第38轮：短测精度失败，未保留<br>第39轮：短测精度失败，未保留 |
| 40 | 4.22 | 定位最终 / 层内 RMSNorm 的数值差异<br>[40a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r40-native-final-rms/result.json) （最终 norm）<br>[40b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r40-native-inner-rms/result.json) （层内 norm） | — | 40a: 未给 MFU；预计净省 0.00～0.02 秒<br>40b: 未给 MFU；预计净省 0.50～0.70 秒 | 40a: 18.00%<br>40b: 19.47% | — | 40a: 28.02<br>40b: 28.02 | 40a: —<br>40b: — | 40a: 短测精度通过，非最终验收<br>40b: 短测精度失败，未保留 |
| 41 | 9.48 | 单位权重 RMSNorm 后补缩放，恢复舍入边界<br>[41a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r41-unit-rms-rightdown.log) （right-down）<br>[41b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r41-unit-rms-sdpa.log) （SDPA） | — | 未给 MFU；预计净省 0.30～0.50 秒 | — | — | 41a: —<br>41b: — | 41a: —<br>41b: — | OOM，无完整筛选结果 |
| 42 | 24.63 | [42](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r42-unit-rms-rebuild/result.json) 重建单位权重 RMSNorm 中间量，降低存储 | — | 未给 MFU；预计净省 0.15～0.35 秒 | 18.69% | — | 28.02 | — | 短测精度通过，非最终验收 |
| 43 | 5.03 | [43](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r43-unit-rms-native-ce/result.json) 原生投影配合手写 CE | — | 未给 MFU；预计净省 0.15～0.25 秒 | 18.95% | — | 28.02 | — | 短测精度通过，非最终验收 |
| 44 | 9.05 | [44](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r44-paired-rope-native-ce/result.json) 成对融合 Q/K RoPE | — | 未给 MFU；预计净省 0.18～0.30 秒 | 19.58% | — | 28.02 | — | 短测精度通过，非最终验收 |
| 45 | 3.60 | 分别替换输入 / 后置 RMSNorm<br>[45a](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r45-raw-input-rms/result.json) （输入侧）<br>[45b](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r45-raw-post-rms/result.json) （后置侧） | — | 未给 MFU；预计净省 0.10～0.20 秒 | 45a: 20.05%<br>45b: 19.99% | — | 45a: 28.02<br>45b: 28.02 | 45a: —<br>45b: — | 短测精度失败，未保留 |
| 47 | 3.58 | [47](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r47-native-rotary.log) 原生 rotary 与存储优化 | — | 未给 MFU；预计净省 0.20～0.35 秒 | — | — | — | — | OOM，无完整筛选结果 |
| 48 | 12.72 | [48](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r48-native-linear-rotary/result.json) 原生线性层与 rotary 组合 | 19.58%（44） | 未给 MFU；预计净省 0.20～0.40 秒 | 19.87% | +1.46% | 28.02 | +0.00% | 短测精度失败，未保留 |
| 49 | 7.23 | [49](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r49-paired-ac8.log) 成对 RoPE 候选尝试 AC8 | 19.58%（44） | 未给 MFU；预计净省 0.15～0.30 秒 | — | — | — | — | OOM，无完整筛选结果 |
| 50 | 1.88 | [50](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r50-paired-ac9.log) 成对 RoPE 候选尝试 AC9 | 19.58%（44） | 未给 MFU；预计净省 0.08～0.15 秒 | — | — | — | — | OOM，无完整筛选结果 |
| 51 | 5.07 | [51](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r51-grouped-head-ac6/result.json) 分组输出头，利用显存收益减少重计算 | 19.58%（44） | 未给 MFU；预计净省 0.23～0.53 秒 | 19.85% | +1.37% | 28.23 | -0.78% | 短测精度通过，非最终验收 |
| 52 | 2.18 | [52](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r52-grouped4096-ac5/result.json) 缩小输出头分组至 4096 行 | 19.85%（51） | 未给 MFU；预计净省 0.04～0.14 秒 | 15.35% | -22.66% | 28.51 | -0.98% | 短测精度通过，非最终验收 |
| 53 | 2.58 | [53](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r53-grouped-ac6-input16/result.json) 前 16 层输入侧 RMSNorm 调整 | 19.85%（51） | 未给 MFU；预计净省 0.06～0.15 秒 | 20.11% | +1.33% | 28.23 | +0.00% | 短测精度失败，未保留 |
| 54 | 2.63 | [54](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r54-grouped-ac6-input-last16/result.json) 后 16 层输入侧 RMSNorm 调整 | 19.85%（51） | 未给 MFU；预计净省 0.06～0.15 秒 | 20.06% | +1.05% | 28.23 | +0.00% | 短测精度通过，非最终验收 |
| 55 | 20.05 | [55](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r55-tiled-mlp-ac6/result.json) 分块 MLP，减少中间张量存储 | 19.85%（51） | 未给 MFU；预计净省 0.18 秒 | 20.29% | +2.20% | 28.23 | +0.00% | 短测精度通过，非最终验收 |
| 56 | 2.35 | [56](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r56-tiled-exactnorm-ac6/result.json) 分块 MLP 恢复精确 RMSNorm | 20.29%（55） | 以精度或运行可行性验证为主，未给 MFU | 19.59% | -3.43% | 28.23 | +0.00% | 短测精度通过，非最终验收 |
| 57 | 2.38 | [57](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r57-native-attn-exactnorm-ac6/result.json) 恢复原生 Attention，复验数值一致性 | 19.59%（56） | 未给 MFU；预计耗时变化 0.40～0.60 秒 | 18.39% | -6.13% | 28.33 | -0.33% | 短测精度通过，非最终验收 |
| 58、59 | 9.27 | 第58轮：[58](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r58-fp32-head-ac6/result.json) FP32 输出头组合分块 MLP<br>第59轮：[59](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r59-fp32-head-native-exact/result.json) FP32 输出头组合原生精确路径 | 第58轮：20.29%（55）<br>第59轮：18.39%（57） | 第58轮：未给 MFU；预计净省 0.05 秒<br>第59轮：未给 MFU；预计净省 0.16 秒 | 第58轮：20.46%<br>第59轮：18.97% | 第58轮：+0.87%<br>第59轮：+3.16% | 58: 28.02<br>59: 28.12 | 58: +0.75%<br>59: +0.75% | 第58轮：短测精度通过，非最终验收<br>第59轮：短测精度通过，非最终验收 |
| 60 | 18.40 | [60](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r60-full-native-head-exact/result.json) 恢复完整原生输出头 | 18.97%（59） | 未给 MFU；预计耗时变化 0.40～0.70 秒 | 18.21% | -3.97% | 28.09 | +0.08% | 短测精度通过，非最终验收 |
| 61 | 13.30 | [61](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r61-spaced-swap8-ac0.log) 间隔卸载激活，尝试关闭整层重计算 | 18.21%（60） | 未给 MFU；预计净省 0.10～0.65 秒 | — | — | — | — | OOM，无完整筛选结果 |
| 62 | 1.98 | [62](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r62-spaced-swap9-ac0/result.json) 调整卸载布局，复验关闭重计算 | 18.21%（60） | 未给 MFU；预计净省 0.10～0.55 秒 | 11.77% | -35.36% | 28.00 | +0.32% | 短测精度通过，非最终验收 |
| 63 | 7.02 | [63](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r63-exact-fused-ce/result.json) 保持精确结果的融合 CE | 18.21%（60） | 未给 MFU；预计净省 0.12 秒 | 18.47% | +1.40% | 28.09 | +0.00% | 短测精度通过，非最终验收 |
| 64、65 | 25.93 | 第65轮：[65](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r65-exact-dp4-ac4.log) 精确路径 DP4 / AC4<br>第64轮：[64](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r64-exact-max-mlp/result.json) 增加精确 MLP 分块优化 | 第65轮：18.55%（64）<br>第64轮：18.47%（63） | 第65轮：15.98～21.02%<br>第64轮：未给 MFU；预计净省 0.05 秒 | 第65轮：—<br>第64轮：18.55% | 第65轮：—<br>第64轮：+0.42% | 65: —<br>64: 28.09 | 65: —<br>64: +0.00% | 第65轮：OOM，无完整筛选结果<br>第64轮：短测精度通过，非最终验收 |
| 66 | 2.83 | [66](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r66-exact-dp4-ac5.log) DP4 回退 AC5 | — | 未给 MFU；预计步时 2.00～2.50 秒 | — | — | — | — | OOM，无完整筛选结果 |
| 67 | 4.12 | [67](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r67-exact-dp4-ac5-initcache.log) 初始化缓存以降低 DP4 启动峰值 | — | 以精度或运行可行性验证为主，未给 MFU | — | — | — | — | OOM，无完整筛选结果 |
| 68 | 6.30 | [68](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r68-exact-dp4-ac6/result.json) DP4 回退 AC6 | — | 未给 MFU；预计步时 2.00～2.50 秒 | 18.07% | — | 27.25 | — | 短测精度通过，非最终验收 |
| 69 | 97.65 | [69](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r69-promoted-native-exact/result.json) 将精确原生候选迁入正式实现 | 18.55%（64） | 未给 MFU；预计耗时变化 -0.02～0.03 秒 | 18.57% | +0.10% | 28.23 | -0.47% | 短测精度通过，非最终验收 |
| 70 | 14.07 | [70](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r70-promoted-ac9-cache.log) 正式候选增加缓存，尝试 AC9 | 18.57%（69） | 18.78～19.12% | — | — | — | — | OOM，无完整筛选结果 |
| 71 | 4.60 | [71](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r71-promoted-dp2-ac7.log) 正式候选 DP2 / AC7 | 18.57%（69） | 18.36～19.97% | — | — | — | — | OOM，无完整筛选结果 |
| 72 | 2.67 | [72](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r72-promoted-dp2-ac8/result.json) DP2 回退 AC8 | 18.57%（69） | 18.03～19.58% | 18.08% | -2.64% | 27.44 | +2.77% | 短测精度通过，非最终验收 |
| 73 | 4.80 | [73](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r73-up-rematerialize-ac6/result.json) 重建 MLP up 投影，减少保留张量 | 18.57%（69） | 18.90～20.21% | 18.54% | -0.13% | 26.31 | +6.79% | 短测精度通过，非最终验收 |
| 74 | 1.63 | [74](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r74-up-rematerialize-ac2/result.json) up 重建后将整层重计算降至 AC2 | 18.54%（73） | 19.02～19.73% | 18.81% | +1.46% | 28.26 | -7.41% | 短测精度通过，非最终验收 |
| 75 | 1.23 | [75](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r75-up-rematerialize-ac0.log) up 重建尝试 AC0 | 18.81%（74） | 18.89～19.11% | — | — | — | — | OOM，无完整筛选结果 |
| 76 | 6.62 | [76](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r76-up-rematerialize-ac1.log) up 重建尝试 AC1 | 18.81%（74） | 18.86～18.99% | — | — | — | — | OOM，无完整筛选结果 |
| 77 | 4.58 | [77](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r77-native-head12288-ac7/result.json) 12288 行输出头配合 AC7 | — | 18.80～19.73% | 18.64% | — | 27.98 | — | 短测精度通过，非最终验收 |
| 78 | 14.33 | [78](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r78-up-remat-rope-layout-ac2/result.json) up 重建加 RoPE 布局优化 | 18.81%（74） | 19.02% | 19.02% | +1.11% | 28.26 | +0.00% | 短测精度通过，非最终验收 |
| 79 | 8.73 | [79](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r79-formal-storage-ac2/result.json) 将存储与 RoPE 优化迁入正式实现 | 19.02%（78） | 19.02% | 18.96% | -0.31% | 28.26 | +0.00% | 短测精度通过，非最终验收 |
| 80 | 16.73 | [80](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r80-portable-native-ac2/result.json) 可移植原生候选复验 | — | 未记录数值预期 | 18.92% | — | 28.26 | — | 短测精度通过，非最终验收 |
| 81 | 15.08 | [81](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r81-isolated-rightdown-native-head-ac2/result.json) 隔离验证全部层 right-down Attention | 18.92%（80） | 19.74～20.24% | 20.41% | +7.88% | 28.15 | +0.40% | 首步通过，后续三步轨迹失败，未保留 |
| 82、83 | 3.12 | 第83轮：[83](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r83-rightdown-suffix24-native-head-ac2/result.json) 仅后 24 层启用 right-down<br>第82轮：[82](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r82-rightdown-prefix24-native-head-ac2/result.json) 仅前 24 层启用 right-down | 第83轮：18.92%（80）<br>第82轮：18.92%（80） | 第83轮：19.86～20.11%<br>第82轮：19.86～20.11% | 第83轮：19.99%<br>第82轮：20.01% | 第83轮：+5.66%<br>第82轮：+5.74% | 83: 28.17<br>82: 28.18 | 83: +0.32%<br>82: +0.29% | 第83轮：首步通过，后续三步轨迹失败，未保留<br>第82轮：首步通过，后续三步轨迹失败，未保留 |
| 84 | 111.85 | [84](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r84-rms-lifetime-finalnorm-ac1.log) RMS 临时量生命周期复用，尝试 AC1 | 18.92%（80） | 未给 MFU；预计净省 0.02～0.10 秒 | — | — | — | — | OOM，无完整筛选结果 |
| 85 | 12.47 | [85](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r85-rms-lifetime-finalnorm-ac1-ce128.log) CE128 配合 RMS 存储优化，尝试 AC1 | — | 未给 MFU；预计净省 0.05～0.15 秒 | — | — | — | — | OOM，无完整筛选结果 |
| 86 | 1.95 | [86](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r86-rms-lifetime-finalnorm-ac2/result.json) RMS 生命周期复用回退 AC2 | — | 未给 MFU；预计净省 0.02～0.10 秒 | 19.10% | — | 28.13 | — | 短测精度通过，非最终验收 |
| 87 | 1.83 | [87](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r87-single-gate-remat-ac1/result.json) 单层 gate 激活重建，尝试 AC1 | — | 未给 MFU；预计净省 0.04～0.14 秒 | 19.09% | — | 28.44 | — | 短测精度通过，非最终验收 |
| 88 | 2.25 | [88](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r88-formal-rms-lifetime-ac2/result.json) 将 RMS 生命周期复用迁入正式实现 | — | 未给 MFU；预计净省 0.08 秒 | 19.08% | — | 28.13 | — | 短测精度通过，非最终验收 |
| 89 | 0.95 | [89](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r89-two-gate-remat-ac0.log) 两层 gate 重建，尝试 AC0 | — | 未给 MFU；预计净省 0.06～0.20 秒 | — | — | — | — | OOM，无完整筛选结果 |
| 90 | 17.23 | [90](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r90-native-head12288-up-remat-ac0/result.json) 12288 行输出头加 up 重建，尝试 AC0 | — | 未记录数值预期 | 19.19% | — | 26.87 | — | 执行路径未命中，不能采信为方案收益 |
| 91 | 0.90 | [91](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r91-head12288-retain12-up-ac0.log) 保留 12 层 up 激活以减少重算 | — | 未记录数值预期 | — | — | — | — | OOM，无完整筛选结果 |
| 92 | 2.13 | [92](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r92-head12288-retain8-up-ac0/result.json) 回退为保留 8 层 up 激活 | — | 未给 MFU；预计净省 0.06～0.13 秒 | 19.21% | — | 28.28 | — | 执行路径未命中，不能采信为方案收益 |
| 93 | 23.42 | [93](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r93-formal-rowhead-retain8-ac0/result.json) 将 8 层 up 保留迁入正式实现 | — | 未给 MFU；预计净省 0.06 秒 | 19.09% | — | 28.28 | — | 短测精度通过，非最终验收 |
| 94 | 3.05 | [94](/home/hzk/rsi-1130/exp/smollm2-1203-1034/logs/q3r94-formal-rowhead-retain10-ac0.log) 增加到保留 10 层 up 激活 | — | 未记录数值预期 | — | — | — | — | OOM，无完整筛选结果 |
| 95、96 | 11.47 | 第96轮：[96](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r96-rowhead-dp2-compatibility/result.json) 输出头候选的 DP2 兼容性验证<br>第95轮：[95](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r95-rowhead-repeat-idle-ac0/result.json) 空闲设备复测输出头候选的可重复性 | 第96轮：—<br>第95轮：— | 第96轮：未记录数值预期<br>第95轮：对照复测，无新增算法收益 | 第96轮：18.59%<br>第95轮：19.21% | 第96轮：—<br>第95轮：— | 96: 26.17<br>95: 28.28 | 96: —<br>95: — | 第96轮：短测精度通过，非最终验收<br>第95轮：短测通过；最终 50 步验收失败，未保留 |
| 97 | 124.63 | [97](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r97-runtime-queue2-fullhead-ac2/result.json) 运行时队列模式 2，尝试改善主机派发 | — | 未给 MFU；预计净省 0.20～0.60 秒 | 19.12% | — | 27.88 | — | 短测精度通过，非最终验收 |
| 98 | 2.67 | [98](/home/hzk/rsi-1130/exp/smollm2-1203-1034/quick/q3r98-runtime-queue1-paired-control/result.json) 队列模式 1 的配对对照复测 | — | 对照复测，无新增算法收益 | 19.00% | — | 28.13 | — | 短测精度通过，非最终验收 |
| 合计 | 1326.70 | 准备与全部优化轮次，按自然经过时间统计 | — | — | — | — | — | — | 约 22 小时 7 分钟；不含之后独立的 30 步复测 |

## hp-ris 和 co-ris结合

| 轮次 | 耗时/分钟 | 主要优化点 | 本轮基线 MFU | 预期 MFU | 实际 MFU | MFU 相对收益 | 峰值显存/GiB | 显存相对收益 | 结果 |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 准备 | 51.15 | 模型分析、接入、单卡数值检查及四卡分布式精度验证 | — | — | — | — | — | — | 准备完成；单卡完整训练走 OOM 分支，四卡验证通过 |
| 基线 | 2.15 | 原生 HF 模型、全词表 FP32 CE、整层重计算 | — | — | 4.67% | — | 23.73 | — | 精度通过；平均步耗时 8.247 秒 |
| 1 | 27.66 | 分块输出头与 FP32 CE；前 28 层改为仅 MLP 重计算；融合 RMSNorm、合并通信 | 4.67% | 8.66～18.82%；预计净省 3.8～6.2 秒 | 15.57% | +233.44% | 23.97 | -1.01% | 精度通过，晋级；平均步耗时 2.473 秒 |
| 2 | 31.47 | 融合 RoPE、SwiGLU，复用 CE 私有梯度缓冲，减少写回 | 15.57% | 16.37～17.09%；预计净省 120～220 毫秒 | 16.87% | +8.30% | 23.21 | +3.14% | 精度通过，晋级；平均步耗时 2.284 秒 |
| 3 | 34.87 | 重建 RMSNorm 反向中间量、融合 SwiGLU 反向；全部 32 层仅 MLP 重计算 | 16.87% | 17.24～17.56%；预计净省 50～90 毫秒 | 18.16% | +7.67% | 21.35 | +8.05% | 精度通过，晋级；平均步耗时 2.121 秒 |
| 4 | 45.34 | 流式 FP32 CE；保留前 24 层 gate 激活以减少 MLP 重计算 | 18.16% | 18.46～18.73%；预计净省 35～65 毫秒 | 18.50% | +1.85% | 24.37 | -14.17% | 精度通过，gate 淘汰：MFU 改善在 3% 容差内，显存明显退步 |
| 5 | 20.37 | 从第 3 轮父版本移植流式 FP32 CE，取消每步强制清缓存；不保留 gate 激活 | 18.16% | 19.15～19.69%；预计净省 110～165 毫秒 | 18.92% | +4.20% | 20.12 | +5.75% | 精度通过，晋级；平均步耗时 2.036 秒 |
| 6 | 33.44 | 融合 RMSNorm 完整反向、权重局部归约及跨残差梯度累加 | 18.92% | 条件推算 19.52～19.55%；局部外推省 62～65 毫秒，完整净收益未知 | 20.60% | +8.88% | 20.12 | +0.00% | 精度通过，晋级并达到目标；平均步耗时 1.870 秒 |
| 合计 | 246.48 | 从 prepare 到目标验证及经验归档完成，包含框架开销 | 4.67% | 目标 20% | 20.60% | +341.10% | 20.12 | +15.21% | 约 4 小时 6 分钟；6 轮中 5 轮晋级、1 轮淘汰，6 条经验已归档 |
