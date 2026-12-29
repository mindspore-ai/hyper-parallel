# CPU 绑核与主机内存亲和性

[NativeCpuAffinityRepair](../../hyper_parallel/core/host_affinity/thread_affinity_repair.py) 管理单个 Linux 训练 worker。可在 Trainer 内随优化器步推进，也可在外部按时间采样正在运行的 worker。两种模式共享同一套线程选择和恢复逻辑，默认关闭。一个 PID 只使用一个控制器。

![一个 NUMA 节点内的两个 L3 共享组，以及本地和远端内存访问路径](../images/ascend-affinity-paths.svg)

图中 CPU 0 和 1 共享 L3 A，CPU 2 和 3 共享 L3 B。线程从 0 迁到 1 可以继续利用同一组 L3，从 0 迁到 2 虽然仍在 NUMA 0 内，却换了 L3 共享组。缓存未命中也可能由其他核提供数据，图中只画出需要访问主存时的两条路径。实际每组核数及每个节点的分组数量由硬件决定。

## 快速开始

Linux NPU Trainer 默认关闭亲和性管理。使用常规启动命令前设置以下变量，建议保留关闭绑核的基线对照。

```bash
export CPU_AFFINITY_CONF=0
export HP_AFFINITY_CONF=cpu
```

| 使用场景 | `HP_AFFINITY_CONF` |
|---|---|
| 默认分核和范围纠偏 | `cpu`，等价于 `cpu:exclusive` |
| 共享设备所在 NUMA 节点 | `cpu:node` |
| 共享插槽，独立优化缓冲区分配 | `cpu:socket,memory` |
| 一个 Rank 使用一个 L3 组 | `cpu:core-complex` |
| 手动核表和可选的线程规则 | `cpu:manual` |
| 仅优化指定缓冲区的分配 | `memory` |

[配置解析器](../../hyper_parallel/core/host_affinity/host_affinity_configuration.py) 接受一种 CPU 策略和可选的 `memory`，也可单独启用 `memory`。顺序不限。重复项、别名和两侧空白不影响结果。未知值、冲突项或列表内空项会报错。空字符串关闭全部功能。改动配置后请重启训练。

## 选择 Rank 核池

| 进程级策略 | Rank 的 CPU 范围 | 同机 Rank 是否共享 |
|---|---|---|
| `cpu` 或 `cpu:exclusive` | 对相同设备亲和域内的可用物理核按本地 Rank 均分。按 L3 排序，同一物理核的可用 SMT 同胞一起分配，余数优先给靠前的 Rank | 同一已知核池内不重叠 |
| `cpu:node` | 设备所在 NUMA 节点的全部可用核 | 同节点共享 |
| `cpu:socket` | 设备所在物理插槽的全部可用核，可能跨 NUMA | 同插槽共享 |
| `cpu:core-complex` | 在设备所在节点按最小可用 CPU 编号排列 L3 组，按节点内本地 Rank 顺序循环选择一组 | Rank 数超过组数时复用 |
| `cpu:manual` | YAML 为每个本地 Rank 指定绝对 CPU 列表，或沿用核验后的 TorchNPU 粗粒度范围 | 显式核表必须互不重叠 |

以同一节点上两个 Rank 为例，节点包含 0–23，每 8 个核共享 L3，同插槽另有节点 24–47。假设没有 SMT 和预留核，设备亲和域覆盖整个节点。选择 `exclusive` 得到 0–11 和 12–23，选择 `node` 时两者共享 0–23，选择 `socket` 时共享 0–47，选择 `core-complex` 得到 0–7 和 8–15。只有一组 L3 时，后者与 `node` 的范围相同。

前四项与 torchrun 同名策略的资源粒度对应，由 HP 自行读取 Ascend 拓扑。直接使用普通启动命令即可，无需传入 torchrun 的 `--numa-binding`。

### 在训练解释器启动前绑核

仓库中的 DeepSeek V4.1、Qwen 和 VLM 训练示例通过[启动脚本](../../scripts/torchrun_host_affinity.sh)接入提前绑核。在仓库根目录运行自定义训练脚本时，可使用以下命令。请将卡数和训练入口替换为实际值。

```bash
export CPU_AFFINITY_CONF=0
export HP_AFFINITY_CONF=cpu,memory
source scripts/torchrun_host_affinity.sh
torchrun --standalone --nproc-per-node=8 train.py
```

仅安装 wheel 时，可在相同环境中将上面的 `source` 一行替换为以下两行。已有自定义 `PYTHON_EXEC` 时请保留原入口，使用 Trainer 内部绑核。

```bash
worker=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("hyper_parallel").origin).parent / "core/host_affinity/torchrun_affinity_worker.py")')
export PYTHON_EXEC="$worker"
```

torchrun 通过 `PYTHON_EXEC` 为每个 Rank 调用[启动入口](../../hyper_parallel/core/host_affinity/torchrun_affinity_worker.py)。这个轻量 Python 进程直接加载规划器，不导入训练框架。它按拓扑或手动核表计算范围，用 `taskset -pc` 绑定自身并回读核表，随后清除 `PYTHON_EXEC` 并用 `exec` 启动训练解释器。PID 和 CPU 掩码保持不变。使用与 torchrun 同环境的 `python`，如需指定训练解释器，可设置 `HP_WORKER_PYTHON`。此方式适用于普通脚本和 `-m` 模块入口，跳过 Python 解释器的启动方式不会经过该入口。

成功时日志包含 `HP taskset local_rank=… pid=… cpus=…`。Trainer 复用同一 PID、Rank、设备和策略的自动核表，避免再次均分。手动配置会重新校验核表，线程规则仍在 Trainer 内生效。关闭控制器后保留启动时的核范围。若缺少 `taskset` 或调用失败，交给 Trainer 处理。非法手动配置直接报错。

启动脚本保留已有的 `PYTHON_EXEC`。仅启用 `memory`、未开启 CPU 策略或由 TorchNPU 负责绑核时，脚本不安装启动入口。普通 torchrun 或 msrun 未配置该入口时，继续使用 Trainer 内部初始化。

### 初始化与原生策略

[BaseTrainer](../../hyper_parallel/trainer/base.py) 在 Python 导入后、设备及分布式初始化前调用[初始化入口](../../hyper_parallel/core/host_affinity/cpu_affinity_initialization.py)。HP 先设置主线程，再收窄已有线程。新线程通常继承创建者的掩码。HP 不改写 `CPU_AFFINITY_CONF`。

| TorchNPU 设置 | 行为 |
|---|---|
| 未设置、空或 `0` | HP 自主规划，支持全部五种策略 |
| `1` 或以 `1,` 开头 | `cpu` 和 `cpu:exclusive` 在首步末核验主线程与至少一个 ACL 线程共有的非全机掩码，作为分配依据。`cpu:manual` 可沿用或进一步限制此范围 |
| `2` 等其他值 | 跳过自动独占策略，手动配置报错。独立的 `memory` 可继续工作 |

`node`、`socket` 和 `core-complex` 要求关闭 TorchNPU 绑核，冲突时启动报错。HP 不主动扩展原生核池。

[规划器](../../hyper_parallel/core/host_affinity/rank_cpu_affinity_planner.py) 根据 `LOCAL_RANK`、`LOCAL_WORLD_SIZE` 和 `ASCEND_RT_VISIBLE_DEVICES` 识别设备。所有 Rank 使用相同的可见设备顺序。可用核受在线状态、启动掩码和 `HP_CPU_AFFINITY_RESERVED` 限制。自动策略无法确认设备位置、目标为空或缺少所需拓扑时告警并保留原绑定。独占策略缺少 L3 信息时仍可均分。手动规则无法落实时直接报错。

独占模式下，若有标准 torchrun 的 `TORCHELASTIC_ERROR_FILE` 路径，各 Rank 通过同一 `attempt_*` 目录[交换掩码](../../hyper_parallel/core/host_affinity/local_rank_cpu_masks.py)，最多等待 30 秒。完全相同的范围均分，已独立的范围保留，部分重叠时跳过。缺少快照时，自主规划假定相同设备域的启动范围一致，原生模式只能核验本进程。不同启动范围可改用显式核表。

### 设备位置与人工覆盖

[设备探测](../../hyper_parallel/core/host_affinity/npu_cpu_topology.py) 先查 `HP_CPU_AFFINITY_MAP`，再从 `npu-smi info -t topo` 和设备表关联卡号、芯片和逻辑设备 ID。必要时查询 PCIe BDF 对应的 `numa_node` 或 `local_cpulist`。多 NUMA 机器上的全机掩码不能证明设备位置。探测不到位置时可用 `HP_CPU_AFFINITY_PROFILE` 提供整机映射。

两项映射均使用 JSON，键为可见性重排前的逻辑设备 ID，值为绝对逻辑 CPU 列表，需覆盖所有选中设备。例如下面假设设备 3 靠近 24–47，设备 1 靠近 0–23。Rank 0 使用设备 3。请按实际机器核对。

```bash
export ASCEND_RT_VISIBLE_DEVICES=3,1
export HP_CPU_AFFINITY_MAP='{"3":"24-47","1":"0-23"}'
export HP_CPU_AFFINITY_RESERVED='0-1,24-25'
```

## 运行时纠偏与用户线程

所有 CPU 策略在确定 Rank 核池后，都会在每个优化器步末检查当前 worker 的线程，无需额外开关。已有窄掩码保持不变，越界时收窄到与 Rank 核池的非空交集，完全不相交时保留原绑定。单独使用 `memory` 不启动线程巡检。

需要细粒度绑核时，使用 `cpu:manual`，在同一份 YAML 中通过 `cpu.rank_cpus` 指定 Rank 范围，通过可选的 `cpu.threads` 配置相对核号。省略线程规则时只执行范围纠偏。四种自动策略不读取 YAML 线程规则。

[步末回调](../../hyper_parallel/trainer/callbacks/cpu_affinity_callback.py) 使用固定的 Rank 范围，默认不按 CPU 活跃度筛选，不自动给线程分配单核或 L3 组。FSDP CPU Offload 的优化器阶段也保留该范围。控制器跳过采集线程，不扫描 DataLoader 等子进程。它只恢复身份和当前掩码仍匹配的记录。严格隔离应由每 Rank 的 cpuset 保证。

详见[手动核表与线程角色](host_affinity_manual.zh.md)。

### 运行期间新增的线程

能控制线程池入口时，可在 Trainer 已确认 Rank 范围后注册。原生模式要等首次步末核验成功。以下代码假设业务已定义 `swap_one` 和 `batches`。

```python
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hyper_parallel.core.host_affinity import bind_worker_thread

with ThreadPoolExecutor(max_workers=4, initializer=partial(bind_worker_thread, role="swap")) as pool:
    list(pool.map(swap_one, batches))
```

- 无参数的 `bind_worker_thread()` 只收窄当前线程掩码。若线程需要自行初始化 NPU，请在初始化后调用。
- 显式传入 `role="swap"` 可重新选择 Rank 内的核，适合从主线程继承了单核的线程池。自动范围纠偏模式下使用整个 Rank 核池。手动模式必须提供对应的 `role:swap` 规则。
- 只作用于调用方所在的非主线程。缺少有效的 Trainer 范围时显式注册抛出 `RuntimeError`。未注册的长寿命线程也会接受步末检查。

## 主机内存亲和性

`memory` 调整[激活值](../../hyper_parallel/core/activation_memory/_backend.py)、[AutoOffload](../../hyper_parallel/auto_parallel/auto_offload/runtime/pinned_memory.py)、[优化器状态](../../hyper_parallel/core/optimizer/swap_optimizer_base.py)和 [FSDP 参数与梯度卸载](../../hyper_parallel/core/fully_shard/hsdp_param.py)的新主机缓冲区分配。它不改变设备显存分配，也不迁移已有主机页。

[主机内存分配器](../../hyper_parallel/core/host_affinity/host_memory_allocator.py)通过 `allocate_host_memory` 申请一维缓冲区，通过 `allocate_host_memory_like` 按源张量的布局申请 CPU 张量。两者默认申请普通内存。调用方用 `pin_memory=True` 请求锁页，`HP_AFFINITY_CONF` 中的 `memory` 独立决定是否临时收窄分配线程的 CPU 范围。

普通内存可能在首次写入时才分配物理页。优化器的 CPU 镜像在同一个[`host_memory_affinity_scope()`](../../hyper_parallel/core/host_affinity/host_memory_affinity.py) 中完成内存申请和复制或清零调用。允许回退的镜像和检查点接收缓冲区在锁页申请失败后，会在该范围内重试普通内存。要求锁页的内存池会直接报告失败。延后写入、异步复制和其他线程触页时，实际落点仍取决于执行写入的一方。

首次使用时，组件解析并缓存设备目标，要求目标位于单个 NUMA 且满足 `Mems_allowed_list`。可复用已核验的设备拓扑。手动核表需要另查设备位置。`cpu:socket` 跨节点时仍按设备所在节点确定内存目标。

| 当前线程 CPU 与设备目标的关系 | 处理方式 |
|---|---|
| 当前范围已在设备目标内 | 保留当前掩码，无额外绑核写入 |
| 部分相交 | 分配期间临时收窄到交集，退出时若掩码仍匹配则恢复 |
| 完全不相交 | 保留当前范围，按进程和目标限次告警。可能发生在手动布局中 |
| 目标未知、跨节点、不可用或权限不足 | 告警并按原路径分配 |

该策略依赖分配线程首次触页。分配器缓存、驱动、内核策略和内存压力都会影响实际落点。CPU 已经局部化时，追加 `memory` 可能不改变掩码。建议先核实分配和传输路径，再判断吞吐变化。

### 能否在绑线程时一次指定内存节点

如果 Rank 的 CPU 全在设备所在的 NUMA 节点，且分配线程在该节点首次写入新页，使用 Linux 默认内存策略时，通常只开 `cpu` 就能获得本地内存。此时无需修改业务代码。若线程范围跨节点，例如 `cpu:socket`，首次写入时运行的 CPU 可能离设备较远。单独开启 `memory` 时也没有固定的 Rank CPU 范围。

线程可以在入口调用 [set_mempolicy](https://man7.org/linux/man-pages/man2/set_mempolicy.2.html)，通过 `MPOL_PREFERRED` 指定首选节点，内存不足时允许回退。该策略会影响线程后续符合条件的内存分配，包括与卸载无关的分配。[Linux 线程内存策略](https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html)由后续创建的线程继承，已有线程保留原策略。纠偏控制器可以按 TID 修改其他线程的 CPU 掩码，却无法代替这些线程调用 `set_mempolicy`。容器也可能禁止该系统调用。

因此 HP 不在绑核和纠偏时改写线程内存策略。`memory` 只在上述卸载路径临时收窄 CPU 范围。[激活值内存池](../../hyper_parallel/core/activation_memory/pinned_memory_pool.py)和[分组 Swap](../../hyper_parallel/core/activation_memory/swap.py)在找不到可复用块时才进入主机内存分配器。优化器 Swap 共用该入口。归还、复用和切片不会触发额外绑核。每个池保留原有的容量限制和扩容粒度。FSDP 直接调用 `.cpu()` 和 `.pin_memory()` 的路径仍在分配处使用亲和性作用域。

### 诊断节点空闲内存

可在启动前和主机缓冲区分配前后分别执行下列只读命令，无需 PID。启用 `memory` 并打开 INFO 日志时，首次成功解析目标也会记录该节点快照。

```bash
python -m hyper_parallel.core.host_affinity --memory-report
```

```text
node=6 free_mib=14202.85 normal_free_ge_2m_mib=146.00
```

`free_mib` 来自节点 `meminfo` 的 MemFree。`normal_free_ge_2m_mib` 按系统实际页大小换算 `/proc/buddyinfo` 中 Normal 区各阶空闲块，累加单块至少 2 MiB 的容量。缺失或无法读取的字段单独显示 `unknown`。示例中节点空闲约 13.9 GiB，Normal 区满足大小条件的空闲块合计只有 146 MiB。这个数值既不表示最大连续块，也不预测分配成功率。组件不据此自动切换节点或分块。

对照实验应同时记录 Rank 掩码、线程运行时间、分配前后的节点状态、H2D/D2H 耗时、吞吐和 P95 步时。若驱动映射在 `numa_maps` 中缺少页数，不能用进程总页数推断单个 Swap 缓冲区的本地率。固定每个 Rank 核数后对比 NUMA 分布，固定分布后对比有无 `memory`，并交替顺序复测。

## 对运行中的进程纠偏

对于由当前用户启动、使用 `CPU_AFFINITY_CONF=1` 且未启用 Trainer CPU 策略的 worker，可先预检再启动外部控制器。下面以 PID 12345 为例，实际使用时替换为训练 worker 的 PID。

```bash
python -m hyper_parallel.core.host_affinity --pid 12345 --repair-l3 --dry-run
python -m hyper_parallel.core.host_affinity --pid 12345 --repair-l3 --interval 2
```

控制器在前台运行，每 2 秒采样一次。可改用 `--repair-numa` 仅约束到单节点内的 Rank 范围。`--repair` 和 `--repair-active` 分别按原生 Rank 范围检查全部符合条件的线程或仅活跃线程。用 Ctrl+C 或 SIGTERM 结束并尝试恢复。它不管理子进程，不重新划分各 Rank 的预算，也不能向运行中进程注入内存分配逻辑。

### 已有脚本

旧草案的 `cpu:l3` 和 `cpu:spread` 已移除，`cpu:equal` 未开放。需要一个 Rank 绑定一个 L3 组时用 `cpu:core-complex`。需要在 Rank 内分摊指定角色时用 `cpu:manual` 和 YAML 的 `spread_l3`。固定跨节点布局请使用显式 Rank 表。

仅当 `HP_AFFINITY_CONF` 不存在时，解析器才读取 `HP_CPU_AFFINITY` 或 `HP_CPU_PLACEMENT` 中的 `repair`、`repair_active`、`repair_numa`、`repair_l3`，以及 `HP_MEMORY_AFFINITY=local`。这些 CPU 设置仅用于原生纠偏。新脚本建议统一使用 `HP_AFFINITY_CONF`。
