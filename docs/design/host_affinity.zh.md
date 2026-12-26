# CPU 绑核与主机内存亲和性

[NativeCpuAffinityRepair](../../hyper_parallel/components/host_affinity/repair.py) 管理单个 Linux 训练 worker。可在 Trainer 内随优化器步推进，也可在外部按时间采样正在运行的 worker。两种模式共享同一套线程选择和恢复逻辑，默认关闭。一个 PID 只使用一个控制器。

![一个 NUMA 节点内的两个 L3 共享组，以及本地和远端内存访问路径](../images/ascend-affinity-paths.svg)

图中 CPU 0 和 1 共享 L3 A，CPU 2 和 3 共享 L3 B。线程从 0 迁到 1 可以继续利用同一组 L3，从 0 迁到 2 虽然仍在 NUMA 0 内，却换了 L3 共享组。缓存未命中也可能由其他核提供数据，图中只画出需要访问主存时的两条路径。实际每组核数及每个节点的分组数量由硬件决定。

## 统一配置

在 Linux NPU 训练任务启动前设置以下变量。TorchNPU 负责初始绑核，HyperParallel 管理后续纠偏和主机缓冲区分配。

```bash
export CPU_AFFINITY_CONF=1
export HP_AFFINITY_CONF=cpu,memory
```

| `HP_AFFINITY_CONF` | 行为 |
|---|---|
| `cpu` | 保留原生模式 1 的初始绑核，将活跃的越界线程限制在原生 Rank 所在的 NUMA 节点 |
| `cpu:l3` | 按活跃线程各自的掩码选择原生 Rank 所在节点内的 L3 共享组，可与 `memory` 组合 |
| `memory` | 只在受控主机分配期间收窄调用线程的掩码，可独立于原生绑核使用 |
| `cpu,memory` | 两项分别检查条件。原生模式不兼容时跳过 CPU 纠偏，内存拓扑不可用时沿用原分配路径 |
| 空字符串或纯空白 | 显式关闭两项，即使环境中已有旧开关 |
| 未设置 | 读取旧开关。旧开关也未设置时关闭两项 |

[配置解析器](../../hyper_parallel/components/host_affinity/config.py) 接受小写 `cpu`、`cpu:l3` 和 `memory`。`cpu` 和 `cpu:l3` 只能选其一。允许逆序、重复和首尾空白，例如 `export HP_AFFINITY_CONF='memory, cpu'`。非空列表中的空项、未知值（包括 `all`、`off`）会触发 `ValueError`。Trainer 在分布式初始化前校验，独立使用主机分配接口时也会校验。

新变量只要存在，就覆盖 `HP_CPU_AFFINITY`、`HP_CPU_PLACEMENT` 和 `HP_MEMORY_AFFINITY`。不会改写 `CPU_AFFINITY_CONF`，也不会覆盖设备映射、机器配置或预留核。需要使用下文的旧版 Rank 级纠偏时，请先 `unset HP_AFFINITY_CONF`。若要在保留旧脚本的环境中回退到原生行为，设置 `export HP_AFFINITY_CONF=''` 后重启训练。

旧版 `auto` 和 `a5` 主动分核已移除。若只通过旧变量指定这些模式，进程会告警并跳过 CPU 绑核，独立配置的内存亲和性仍可生效。迁移时请在 TorchNPU 初始化前设置 `CPU_AFFINITY_CONF=1`，并按需选择 `HP_AFFINITY_CONF=cpu` 或 `cpu:l3`。若还需内存亲和性，在新配置中加入 `memory`。

## 接入 Trainer

在 Linux NPU 训练节点上，为原训练命令设置环境变量。例如从仓库根目录运行

```bash
CPU_AFFINITY_CONF=1 HP_AFFINITY_CONF=cpu bash examples/qwen3_8/launch_1node_8dies.sh
```

[BaseTrainer](../../hyper_parallel/trainer/base.py) 将 [CpuAffinityCallback](../../hyper_parallel/trainer/callbacks/cpu_affinity_callback.py) 放在回调列表末尾，覆盖 TextTrainer、VLMTrainer 和 DiTTrainer。训练开始时检查 TorchNPU 模式，步末根据原生掩码识别纠偏范围。在同进程恢复时重建采样状态，训练结束、异常清理和分布式销毁时尝试恢复。移除环境变量即可在下次启动时关闭。

### 兼容旧版 Rank 级纠偏

若需要将越界线程限制到原生 Rank 范围，可使用以下旧开关。

```bash
export CPU_AFFINITY_CONF=1
export HP_CPU_AFFINITY=repair
```

- 保留原有 `CPU_AFFINITY_CONF`，支持以 `1,` 开头的原生附加配置。模式 2 的主线程可能只占一个核，不能代表整个 rank 的范围。关闭原生绑核或使用模式 2 时，Trainer 告警并跳过纠偏。
- 首次在优化器步末观察到主线程和至少一个 `acl_thread*` 共享相同的非全机掩码时，记录该范围。尚未匹配就等待下一步，不自行分核。控制器不根据核数、rank 编号或 `HP_CPU_AFFINITY_MAP` 推算范围，也不预留独占核。每个训练会话重新观察一次，运行中重新规划 CPU 域时应重启控制器。
- 每步检查训练进程内的线程，包括后创建的线程。当前掩码有部分核越界时，只保留与记录范围的交集。已在域内的单核或多核绑定保持原样。完全不相交时无法区分显式隔离和意外漂移，保持原样以免扩大权限。跳过已识别的采集线程和所有子进程。
- 例如原生域为 0–11，线程掩码 0–191 会缩至 0–11，8–15 会缩至 8–11，3 和 24–35 均保持原样。若原生运行时或其他代码再次放宽掩码，下次检查会重新纠偏。两次检查之间的短命线程可能不被观察到。
- 改绑前检查线程身份，写入后回读。记录首次识别的 CPU 域和改绑数量。正常退出或检测到意外设置错误时，尝试恢复仍由本控制器管理的掩码，跳过已经退出、变更身份或被其他策略重新绑定的线程。
- 可独立设置 `HP_MEMORY_AFFINITY=local`。内存分配策略仍使用自己的拓扑解析，纠偏控制器不迁移已分配的页。

已运行的 worker 若在启动时设置了原生模式 1，且未启用 Trainer 绑核回调，可以按 PID 外部纠偏。预检只读，未匹配时会显示等待状态。运行时默认每 2 秒检查一次。

```bash
python -m hyper_parallel.components.host_affinity --pid 12345 --repair --dry-run
python -m hyper_parallel.components.host_affinity --pid 12345 --repair --interval 2
```

### 只纠正活跃线程

使用 `CPU_AFFINITY_CONF=1` 和 `HP_CPU_AFFINITY=repair_active`，或对未启用 Trainer 绑核的 worker 使用 `--repair-active`。该模式与 `repair` 共用原生域识别、线程身份检查和恢复逻辑，默认关闭。

每次检查只对掩码部分越界、仍与原生域有交集的候选线程读取 `schedstat`。以相邻采样之间的累计 CPU 运行时间增量除以单调时钟时间增量，得到单核占用比例。首次观察只建基线，之后达到 1% 时收窄至交集。这个阈值用于过滤休眠和低频辅助线程，尚未针对所有机型调优。占用比例无法证明线程实际跨 NUMA 运行。采样文件不可读但线程仍在时，退回该线程的掩码纠偏。已纠偏的线程不会在负载下降时自动放宽掩码。

### 将活跃线程限制在原生 Rank 所在的 NUMA 节点

```bash
export CPU_AFFINITY_CONF=1
export HP_AFFINITY_CONF=cpu
```

对已启动且未启用 Trainer 绑核的 worker，可将上面的命令行参数 `--repair` 换为 `--repair-numa`。该模式从 Linux sysfs 读取在线 CPU 和各节点的 CPU 列表。只有主线程与 ACL 线程的原生掩码一致，且完整落在一个节点内，才使用该节点作为纠偏范围。拓扑不完整、不可读或原生掩码跨节点时跳过，下一次巡检重试。这里的本地节点由原生绑核决定，不能校正原生 Rank 与 NPU 的拓扑映射错误。

沿用相邻采样单核占用达到 1% 的条件。该模式在 CPU 时间不可读时跳过该线程。例如 Rank 0 使用 0–11，Rank 1 使用 12–23，两者都在节点 0–23。活跃的 `RT_RECYCLE` 或自建线程可以从 0–191 收窄至 0–23，原本为 0–11、12–23 或单核的线程保持不变。掩码 20–27 只收窄至 20–23，完全不相交的 24–35 保持不变。

与 `repair_active` 相比，同一节点的多个 Rank 可共享闲置 CPU，也可能互相竞争。若每个 Rank 恰好独占一个完整节点，两种模式在采样可用时的纠偏范围相同。该模式允许节点内迁移，不改变内存策略。

### 选择 L3 共享组

```bash
export CPU_AFFINITY_CONF=1
export HP_AFFINITY_CONF=cpu:l3,memory
```

只需 CPU 优化时用 `HP_AFFINITY_CONF=cpu:l3`。旧变量对应 `HP_CPU_AFFINITY=repair_l3`。对没有启用 Trainer 绑核的进程，可先预检。

```bash
python -m hyper_parallel.components.host_affinity --pid 12345 --repair-l3 --dry-run
```

1. 与 `cpu` 一样，等待原生模式 1 的主线程和 ACL 线程掩码一致。原生 Rank 域记为 R。只有 R 完整落在一个 NUMA 节点内才继续，未确认时下一轮重试。
2. 从该节点各在线 CPU 的 `cache/index*/level` 和 `shared_cpu_list` 读取 L3 共享组，按节点范围截取并检查分组一致性。拓扑缺失、矛盾或不可读时告警并在本次会话回退到 NUMA。控制器在首次写入前缓存 R 和各组，后续不根据收窄后的主线程或 ACL 掩码重新推算 R。
3. R 横跨多个 L3 组时，分别取 R 与各组的非空交集作为可分配范围，预检会列出这些范围。对单核占用达到 1% 且跨组的线程，只考虑与当前掩码相交的范围。按主线程优先、其余 TID 升序处理，优先选「已分配线程数 ÷ 范围内逻辑 CPU 数」最小的组。比值相同时，依次优先保留更多当前可用核、选择 R 内核数更多的组、选择组内最小 CPU 编号较小的组。写入当前掩码与所选范围的交集。
4. 计数涵盖当前控制器已收窄的线程和同进程显式调用 `bind_worker_thread()` 收窄的线程。每次重新核对存活和掩码，退出或被改绑的线程不再占用原组名额。已分配的线程即使暂时空闲也保留位置，避免反复迁移。分摊依据是线程数，不衡量实时 CPU 负载。
5. 已经在单个组内的线程保持不变，包括从父线程继承单组掩码的新线程。R 只涉及一组或线程掩码与 R 完全不相交时，沿用本地节点内最大重叠组规则，完全不相交的本地节点不触发写入。`memory` 仍按 NPU 对应的 NUMA 域处理新缓冲区。

例如一个节点包含 CPU 144–191，每 8 核共享一个 L3，R 为 156–167。组 A 在 R 内有 156–159 共 4 核，组 B 有 160–167 共 8 核。假设初始分配数为零，以下 6 个活跃线程都有相同的原始掩码 156–167。

| 分配顺序 | 所选 L3 组 | 纠偏后掩码 | A、B 累计线程数 |
|---|---|---|---|
| 1 | B | 160–167 | 0、1 |
| 2 | A | 156–159 | 1、1 |
| 3 | B | 160–167 | 1、2 |
| 4 | B | 160–167 | 1、3 |
| 5 | A | 156–159 | 2、3 |
| 6 | B | 160–167 | 2、4 |

若线程掩码为 0–191，也只会在 A、B 的 Rank 范围内分摊。掩码 164–171 只能选 B，收窄到 164–167。掩码 156–159 已经在单组内，保持原样。不同线程的可选组受限时，实际数量可能偏离核数比例。

如果每个 NUMA 节点只有一个 L3 组，两种模式的目标相同。多组机器上，收窄范围能限制目标线程跨 L3 迁移，也会减少可用核、增加竞争。建议先比较迁移次数、就绪队列等待和训练步时，再决定是否采用。需要按角色指定相对核编号时，参见[手动绑核设计草案](host_affinity_manual.zh.md)，该配置尚未实现。

### 用户自建线程

四种纠偏模式均扫描当前训练进程中新出现的线程，普通自定义名称不需要注册。已识别的采集线程仍跳过。全量模式在下一次巡检时处理，活跃模式通常需要连续两次观察。同一线程池中的任务共用线程掩码，不能根据任务名自动区分用途。

短任务可能在两次巡检之间结束。若能控制线程创建，可在原生粗粒度绑核已生效后，在线程内部完成 NPU 初始化，再显式调用 `bind_worker_thread()`。纯 CPU 线程池可直接用作初始化器。

```python
from concurrent.futures import ThreadPoolExecutor
from hyper_parallel.components.host_affinity import bind_worker_thread

with ThreadPoolExecutor(max_workers=2, initializer=bind_worker_thread) as pool:
    result = pool.submit(sum, [1, 2, 3]).result()
```

显式调用只作用于当前非主线程，无需启用 Trainer，也不等待活跃度采样。显式调用根据 CPU 策略选择 L3 组、NUMA 节点或原生 Rank 范围。返回 True 表示当前线程位于目标域内。L3 模式下，即使在原生 Rank 内也按线程掩码选择单组。主线程、模式 2、原生域尚未识别、掩码不相交或权限不足时返回 False。保留原来更窄的掩码，即使它是继承的单核绑定。初始化器设置的掩码在该线程上保留，直到线程退出或后续代码重新设置。不要将它当作单个任务结束后自动恢复的上下文。用户额外创建的子进程不在覆盖范围内。

## 可选的 Host 内存分配亲和性

在启动训练前设置 `HP_AFFINITY_CONF=memory`，默认关闭。可独立于 TorchNPU 绑核使用。外部控制器无法为已经运行的进程注入分配策略。

[设备探测](../../hyper_parallel/components/host_affinity/npu_topology.py) 按 LOCAL_RANK 从 ASCEND_RT_VISIBLE_DEVICES 中选出逻辑设备，默认按 0 至 LOCAL_WORLD_SIZE−1 排列。先查显式映射，再用 npu-smi 的 topo 和 -m 表关联芯片物理 ID、逻辑 ID 和卡号，然后尝试 PCIe BDF 的 numa_node 或能匹配单个 NUMA 的 local_cpulist。多 NUMA 机器的全机掩码不足以确定设备位置。探测不到可靠亲和域时使用运维提供的机型映射，仍无法确定则告警并跳过。

首次分配时按 torchrun 的本地 rank 和可见设备解析拓扑，沿用 `HP_CPU_AFFINITY_MAP`、`HP_CPU_AFFINITY_PROFILE` 和预留核配置 `HP_CPU_AFFINITY_RESERVED`。每个进程缓存一次解析结果。目标 CPU 域必须完全属于一个允许分配内存的 NUMA 节点。未知拓扑、跨节点映射或权限不足时保留原分配方式。

激活值的页锁定缓冲区、优化器状态的页锁定缓冲区及 FSDP 参数和梯度卸载在申请内存时临时收窄调用线程的 CPU 掩码，退出时回读掩码。若仍为临时值则恢复，若已被其他代码改写则保留新值并告警。仅使用原掩码与目标域的交集，交集为空或已在目标域内时保持原样。该策略依赖分配器在调用线程上首次触页。缓存复用、驱动分配、内存压力和内核策略都可能影响实际落点。它不迁移旧页，也不强制绑定物理页。

验收时分别记录分配前后的线程掩码、进程 `numa_maps`、H2D/D2H 时间和训练步时。若驱动映射未显示节点页数，不能用进程总页数推断 Swap 缓冲区的本地率。
