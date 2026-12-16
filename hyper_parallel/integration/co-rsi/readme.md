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
- skill太复杂，流程太多，产物太多，关键内容描述步清晰
