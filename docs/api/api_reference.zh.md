# HyperParallel API 参考文档

[English](api_reference.md) | **简体中文**

本文档按特性模块组织，每个模块包含概述 + 接口详细说明。

---

## HSDP / FSDP 数据并行

HyperParallel 提供 FSDP/HSDP 数据并行能力，支持参数/梯度/优化器状态的分布式切分，显著降低单卡内存占用。

### `fully_shard`

对模型应用 FSDP/HSDP 参数切分。

```python
fully_shard(
    module: Module,
    mesh: DeviceMesh,
    *,
    reshard_after_forward: bool = True,
    mixed_precision: Optional[MixedPrecisionPolicy] = None,
    offload_policy: Optional[OffloadPolicy] = None,
    comm_fusion: bool = True,
    comm_fusion_zero_copy: Optional[bool] = None,
) -> Module
```

**参数：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `module` | `Module` | — | 要切分的模块 |
| `mesh` | `DeviceMesh` | — | DP 维度的 DeviceMesh |
| `reshard_after_forward` | `bool` | `True` | 正向后是否 reshard（节省内存） |
| `mixed_precision` | `MixedPrecisionPolicy` | `None` | 混合精度策略 |
| `offload_policy` | `OffloadPolicy` | `None` | Offload 策略 |
| `comm_fusion` | `bool` | `True` | 通信融合 |
| `comm_fusion_zero_copy` | `bool` | `None` | 通信融合零拷贝（默认 True） |

**返回值：** 切分后的模块（原地修改，返回同一对象）。

---

### `HSDPModule`

HSDP 模块封装类。

```python
class HSDPModule
```

HSDPModule 封装了 HSDP 参数切分的核心逻辑，包括参数 unshard/reshard、梯度同步等。

#### 模型包装与预取

`ModelAdapterSpec.fsdp_plan` 声明子单元、执行顺序和跨层预取关系。详见[各模型的包装策略与预取映射](fsdp_plan.zh.md)。

#### 选择性通信融合

在 eager Trainer 配置中，`comm_fusion_modules` 为已有的 FSDP 包装单元开启通信融合。
用 `root` 选择根单元，直接写类名（如 `SelfAttention`）精确匹配模块类型，用 `fqn:<path>` 匹配精确的模块路径。
每个选择器都必须命中包装单元。全局设为 `comm_fusion: true` 时，所有单元都启用融合。
内置多模态计划默认对独立包装的 ViT 单元开启融合，配方中的选择器可在此基础上追加其他单元。

```yaml
fsdp_config:
  comm_fusion: false
  comm_fusion_modules: [root, SelfAttention]
  reduce_comm_interval: 2
```

此示例要求 `SelfAttention` 已单独包装。`reduce_comm_interval` 控制梯度 reduce-scatter 可与多少个后续 FSDP 单元重叠。
省略时保留根单元默认值 1，设置为 0 时在提交 reduce-scatter 后立即等待。
直接调用 `fully_shard` 时，可在首次前向之前用 `root.set_reduce_comm_interval(2)` 设置同一等待深度。
该值按 FSDP 单元计数，融合和逐参数路径共用同一队列。它不控制 AG 预取，也不改变副本 AR 的等待时机。

---

### `hsdp_sync_stream`

HSDP 梯度同步流管理。

```python
hsdp_sync_stream()
```

返回 HSDP 使用的梯度同步流，确保梯度 all-reduce 与计算流正确同步。

---

## DTensor 分布式张量

DTensor 是 HyperParallel 的核心分布式张量抽象，封装 local shard + DeviceMesh + Placements。

### `DTensor`

分布式张量类。

```python
class DTensor
```

**核心方法：**

| 方法 | 说明 |
|------|------|
| `from_local(local_tensor, layout)` | 从本地张量创建 DTensor |
| `to_local()` | 获取本地 shard 张量 |
| `redistribute(device_mesh, placements)` | 重分布到目标 layout |
| `full_tensor()` | 获取完整（聚合后的）张量 |
| `is_partial()` | 检查是否为 partial 状态 |
| `reduce_partial()` | 对 partial DTensor 执行 reduce |

---

### `Layout`

张量到 mesh 的排布映射。

```python
Layout(mesh_shape, mesh_dim_names)
```

**参数：**

| 参数 | 类型 | 说明 |
|------|------|------|
| `mesh_shape` | `tuple` | mesh 形状，如 `(4, 8)` |
| `mesh_dim_names` | `tuple` | mesh 维度名，如 `("dp", "tp")` |

**使用方式：**

```python
layout = Layout((dp, tp), ("dp", "tp"))
x_layout = layout("dp", "tp")      # 指定各维度的排布
w_layout = layout("tp", "None")    # "None" 表示不切分
out_layout = layout()               # 空 layout 表示 Replicate
```

---

### `DeviceMesh`

多维设备拓扑管理。

```python
class DeviceMesh
```

**核心方法：**

| 方法 | 说明 |
|------|------|
| `__getitem__(dim_name)` | 切片子 mesh，如 `mesh["dp"]` |
| `get_device_num_along_axis(dim_name)` | 获取指定维度设备数 |

---

### `init_device_mesh`

创建 DeviceMesh。

```python
init_device_mesh(
    device_type: str,
    mesh_shape: tuple,
    mesh_dim_names: tuple,
) -> DeviceMesh
```

**参数：**

| 参数 | 类型 | 说明 |
|------|------|------|
| `device_type` | `str` | 设备类型，如 `"npu"` 或 `"cuda"` |
| `mesh_shape` | `tuple` | mesh 形状 |
| `mesh_dim_names` | `tuple` | mesh 维度名 |

---

### `get_current_mesh`

获取当前活跃的 DeviceMesh。

```python
get_current_mesh() -> DeviceMesh
```

---

### `distribute_module`

将模块的参数按指定 layout 分布。

```python
distribute_module(module, device_mesh, ...)
```

---

### `init_parameters`

分片参数初始化。

```python
init_parameters(model) -> Module
```

对模型参数按 DTensor layout 进行分片初始化，避免先初始化完整参数再切分导致的内存峰值。

---

### `init_empty_weights`

空权重初始化上下文。

```python
init_empty_weights()
```

延迟初始化上下文，创建参数时不分配内存，后续通过 `init_parameters` 分片初始化。

---

### `init_on_device`

在设备上初始化参数。

```python
init_on_device()
```

---

### `manual_seed`

```python
manual_seed(seed: int, device_mesh: DeviceMesh, *, global_rng: bool = False) -> None
```

在各个 rank 上设置随机种子。在昇腾 950 上开启 `global_rng=True` 后，各卡仅初始化本地分片，
每个元素与单卡连续张量对应位置的值逐位一致。各卡必须从相同的生成器状态出发，按相同顺序调用随机算子。
每次调用按全局张量的用量推进生成器，包括原生算子处理大张量时的分块开销。
设置在当前进程内持续生效，再次调用 `manual_seed` 时省略该参数即可恢复默认的偏移量跟踪方式。

```python
import torch
import hyper_parallel as hp

mesh = hp.init_device_mesh("npu", (2, 2), mesh_dim_names=("dp", "tp"))
placements = [hp.Shard(0), hp.Shard(1)]
meta = hp.distribute_tensor(torch.empty(1024, 512, device="meta"), mesh, placements)
local = torch.empty_like(meta.to_local(), device="npu")
weight = hp.DTensor.from_local_with_layout(local, meta.layout, shape=meta.shape)
hp.manual_seed(1234, mesh, global_rng=True)
torch.nn.init.kaiming_uniform_(weight)
bias = hp.randn((1024,), mesh, [hp.Shard(0), hp.Replicate()])
```

支持 `hp.rand`、`hp.randn`、`uniform_`、`normal_`、`nn.init.kaiming_uniform_`、
`rand_like`、`randn_like`、`randint_like` 和 `nn.Dropout`。使用连续的 FP32、FP16 或 BF16 张量，
通过 `Shard` 和 `Replicate` 组成矩形分片，可沿同一轴重复切分。
整数抽样还支持 int32 和 int64 输出，要求上下界均为 int32 且差值大于零、小于 2²⁸。
其他随机算子沿用原有行为。

该功能需要在 eager 模式下使用，加载 CANN 工具包环境并启用 PyTorch 兼容随机数模式。
验证环境为昇腾 950、CANN 9.2.0 和 torch_npu 2.15。支持至多 8 维张量和 8 个原生分块。

首次执行受支持的随机操作时，HyperParallel 优先使用已注册的 `hyper_parallel::_npu_philox_` 算子。
若使用预编译的 PyTorch 扩展，可将 `HYPER_PARALLEL_RNG_LIBRARY` 设为动态库的绝对路径。
未指定时，HyperParallel 在 `ASCEND_CUSTOM_OPP_PATH` 中列出的绝对路径下依次查找
`op_api/lib/libhp_rng_torch.so`。请仅加载来源可信且与运行环境兼容的动态库。

随后检查 wheel 内的预编译扩展（构建方法见[安装指南](../installation.zh.md)）。
加载前会校验动态库摘要和运行环境，校验失败时会报错。调用 `manual_seed` 或创建 meta 张量不会触发编译。

没有预编译扩展时，HyperParallel 按 `cann.lock.json` 校验 CANN 头文件和补丁的 SHA-256 摘要。
若编译缓存未命中，则在临时目录中用 `patch` 修改头文件副本，再用 `bisheng` 和 C++20 编译器构建扩展。
系统安装的 CANN 文件保持不变。共享 `TORCH_EXTENSIONS_DIR`（默认为 `~/.cache/torch_extensions`）
的进程通过文件锁复用编译结果。若模板版本不受支持，请提供兼容的预编译扩展。

### `philox_`

```python
philox_(tensor, *, seed, offset=0, thread_idx=0, lane=0,
        distribution="uniform", params=(0.0, 1.0))
```

从指定坐标开始填充本地连续 NPU 张量，不推进生成器。种子为无符号 64 位整数，偏移量为 4 的非负整数倍，
在 int64 范围内。单个原生分块内先递增虚拟线程编号（0 至 159743），再递增输出分量（0 至 3），
随后偏移量增加 4。`params` 分别表示均匀分布的上下界或正态分布的均值和标准差。
对于跨行不连续的全局切片或多分块抽样，请使用 `manual_seed(..., global_rng=True)` 和 DTensor 接口。

---

## Shard / 自定义切分

### `custom_shard`

自定义并行接入 DTensor 并行流程。

```python
custom_shard(...)
```

---

### `DFunction`

Torch 自定义分布式 autograd 函数基类。

```python
class DFunction(torch.autograd.Function):
    _op_name: str = None

    @staticmethod
    def forward(ctx, *args, **kwargs) -> Tensor: ...

    @staticmethod
    def backward(ctx, *grad_outputs) -> ...: ...

    @classmethod
    def apply(cls, *args, **kwargs) -> Tensor | DTensor: ...
```

**详细文档：** 参见 [DFunction 文档](./dfunction.md)。

---

### `SkipDTensorDispatch`

梯度 hook 中绕过 DTensor dispatch 的标记。

```python
class SkipDTensorDispatch
```

在 FSDP/HSDP 的梯度 hook 中使用，直接操作 local tensor 而不经过 DTensor dispatch 系统。

---

## TP Styles 声明式张量并行

### `ColwiseParallel`

列切分并行策略。

```python
class ColwiseParallel(ParallelStyle):
    input_layouts: Placement = Replicate()
    output_layouts: Placement = Shard(-1)
    use_local_output: bool = True
```

---

### `RowwiseParallel`

行切分并行策略。

```python
class RowwiseParallel(ParallelStyle):
    input_layouts: Placement = Shard(-1)
    output_layouts: Placement = Replicate()
    use_local_output: bool = True
```

---

### `SequenceParallel`

序列并行策略。

```python
class SequenceParallel(ParallelStyle)
```

---

### `PrepareModuleInput`

模块输入准备钩子。

```python
class PrepareModuleInput(ParallelStyle)
```

---

### `PrepareModuleOutput`

模块输出准备钩子。

```python
class PrepareModuleOutput(ParallelStyle)
```

---

### `PrepareModuleInputOutput`

模块输入/输出准备钩子。

```python
class PrepareModuleInputOutput(ParallelStyle)
```

---

### `ParallelStyle`

并行策略基类。

```python
class ParallelStyle
```

所有并行策略的抽象基类，定义 `apply(module, device_mesh)` 接口。

---

### `parallelize_module`

声明式 TP 应用接口。

```python
parallelize_module(
    module: Module,
    device_mesh: DeviceMesh,
    parallelize_plan: dict | ParallelStyle,
    *,
    src_data_rank: int = 0,
) -> Module
```

**参数：**

| 参数 | 类型 | 说明 |
|------|------|------|
| `module` | `Module` | 要并行化的模块 |
| `device_mesh` | `DeviceMesh` | 1-D TP DeviceMesh |
| `parallelize_plan` | `dict` 或 `ParallelStyle` | 并行策略配置，支持 fnmatch glob pattern |
| `src_data_rank` | `int` | 数据源 rank（默认 0） |

---

## PP 流水线并行

### `PipelineStage`

流水线 stage 封装。

```python
class PipelineStage:
    def __init__(
        self,
        module: Module,
        stage_index: int,
        stage_num: int,
    )
```

**参数：**

| 参数 | 类型 | 说明 |
|------|------|------|
| `module` | `Module` | stage 对应的子模块 |
| `stage_index` | `int` | 当前 stage 的索引 |
| `stage_num` | `int` | 总 stage 数 |

---

### `Schedule1F1B`

1F1B 调度策略。

```python
class Schedule1F1B:
    def __init__(
        self,
        stage: PipelineStage,
        micro_batch_num: int,
    )
```

---

### `ScheduleGPipe`

GPipe 调度策略。

```python
class ScheduleGPipe:
    def __init__(
        self,
        stage: PipelineStage,
        micro_batch_num: int,
    )
```

---

### `ScheduleInterleaved1F1B`

VPP（交错 1F1B）调度策略。

```python
class ScheduleInterleaved1F1B:
    def __init__(
        self,
        stages: list,
        micro_batch_num: int,
        *,
        overlap_p2p: bool = False,
        overlap_b_f: bool = False,
    )
```

**参数：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `stages` | `list` | — | PipelineStage 列表 |
| `micro_batch_num` | `int` | — | micro-batch 数 |
| `overlap_p2p` | `bool` | `False` | 是否启用 P2P prefetch |
| `overlap_b_f` | `bool` | `False` | 是否启用 B/F 通算掩盖 |

---

### `MetaStep`

调度单元抽象。

```python
class MetaStep
```

描述调度单元，包含 `step_type` 和可选的 `sub_steps`。

---

### `MetaStepType`

调度单元类型枚举。

```python
class MetaStepType(enum.Enum):
    FORWARD = "F"
    BACKWARD = "B"
    OVERLAP_F_B = "OFB"
    OVERLAP_B_F = "OBF"
    FWD_RECV = "FR"
    BWD_RECV = "BR"
    FWD_SEND = "FS"
    BWD_SEND = "BS"
```

---

### `BatchDimSpec`

批量维度规格。

```python
class BatchDimSpec
```

---

### `CommComputeOverlap`

双线程通算掩盖协调器。

```python
class CommComputeOverlap:
    def wrap_dispatch(self, dispatch_fn, ...) -> Callable
    def wrap_combine(self, combine_fn, is_last_layer: bool = False) -> Callable
    def run(self, fwd_fn: Callable, bwd_fn: Callable) -> None
```

---

### `HookCoordinator` / `HookRole`

COMM-first rendezvous 原语。

```python
class HookCoordinator:
    def enable(self) -> None
    def disable(self) -> None
    def rendezvous(self, hook_name: str, role: HookRole) -> None

class HookRole(enum.Enum):
    COMM = "COMM"
    COMPUTE = "COMPUTE"
```

---

## EP 专家并行

使用模型 recipe 选择路由专家计算入口。自定义执行可以从 `hyper_parallel.distributed.expert_parallel.ep_context` 导入 `EPContext`，在一维专家 mesh 上派发已选槽位，计算并加权后使用同一次 dispatch 的 receipt 合并。详见 [EP 指南](../guide/expert_parallel.zh.md)。

---

## Process Group 进程组管理

### `init_process_group`

初始化进程组。

```python
init_process_group(backend: str, ...)
```

---

### `destroy_process_group`

销毁进程组。

```python
destroy_process_group()
```

---

### `get_process_group_ranks`

获取进程组内所有 rank。

```python
get_process_group_ranks(group) -> list
```

---

### `get_backend`

获取当前进程组的 backend 类型。

```python
get_backend() -> str
```

---

### `split_group`

从父进程组中分裂出子进程组。

```python
split_group(group, split_size, ...)
```

---

### `get_group_local_rank`

获取进程组内的 local rank。

```python
get_group_local_rank(group) -> int
```

---

### `mark_created_groups`

标记已创建的进程组。

```python
mark_created_groups(groups)
```

---

## Optimizer 优化器

### `AdamW`

标准 AdamW 优化器。

```python
class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params: list,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        ...
    )
```

---

### `Muon`

Muon（momentum-based）优化器。

```python
class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        params: list,
        lr: float = 0.02,
        momentum: float = 0.95,
        ns_steps: int = 5,
        nesterov: bool = True,
        weight_decay: float = 0.1,
        hsdp_replica_count: int | None = None,
        ...
    )
```

单独使用 Muon 时，每个副本保留本地动量。`ShardedOptimizer` 接受 `hsdp_replica_count=N` 或其别名 `hsdp_replicate_count`，N 为正整数。各域显式设置的 `dedup_size` 优先，正整数直接指定 R，显式 `-1` 表示 R=P。只有未填写的域使用 `R = min(N, P)`，未提供 N 时使用 R=P。R 必须整除 P。参见[优化器指南](../guide/optimizer.zh.md)。

---

### `ReplicaDedupConfig` 和 `build_sharded_optimizer`

从 `hyper_parallel.core.optimizer` 导入这两个接口。Trainer 的 `optimizer.replica_dedup` 与独立训练循环的 `replica_dedup` 参数使用相同的字段。Python 入口可以传配置对象或字典。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `enabled` | `True` | Trainer 对已接入的优化器启用去冗余。独立构建器要求该值为真。 |
| `dedup_size.dense`、`dedup_size.expert`、`dedup_size.vocab` | 各为 `-1` | 按普通、专家、独立词表权重的实际复制域分别切满。也可指定各域副本数的正因数。 |
| `overlap_dedup_gather` | `True` | 允许 Whole 广播和 Flat AllGather 与同一步内后续独立更新并发。`step()` 返回前调用流等待全部回填。 |
| `bucket_size_mib` | `128` | Flat 每卡单次 AllGather 输出的 MiB 上限，含填充。 |

`build_sharded_optimizer(model, leaves, *, fp32_main_params=False, replica_dedup=None, replica_groups=None)` 在 HSDP 包装后调用。`leaves` 按名称映射到 `OptimizerLeaf`。普通张量或多复制轴布局可通过 `replica_groups` 按参数对象或全名指定进程组。参见[优化器指南](../guide/optimizer.zh.md)中的步内通信掩盖和断点恢复示例。

---

### `OptimizerPipeline` 和 `ShardingPolicy`

`OptimizerPipeline(optimizer, factory, stages, prepare=None)` 按顺序执行互不重叠的参数集合。`step(submit)` 在每个阶段完成后调用 `submit(stage_index)`，包括本地没有参数的阶段。调用方负责通信和等待。

`ShardingPolicy(mode, states, supports_staged_step=False, group_step=False, bind_stage=None, prepare_stage=None)` 描述内置和第三方优化器。只有参数更新相互独立、工厂保留组顺序、支持空组且按需创建状态时，才能开启分阶段更新。Flat 还要求各元素独立。

- 每个叶优化器使用一个 `mode`。`"whole"` 按完整参数分配更新任务，`"flat"` 按连续元素区间分配。
- `states` 可传状态名到 `StateSpec` 的字典，也可传接收当前参数组并返回该字典的函数。恢复时先应用检查点中的组选项，再确定状态字段。
- `group_step=True` 为缺少 `step` 的参数组设置初值 0。原生优化器负责推进计数，空组也必须推进。
- `bind_stage(leaf, worker)` 在阶段参数校验通过后执行一次。`prepare_stage(leaf, worker)` 在每次阶段更新前执行。两个回调均要求开启分阶段更新。

---

### `ChainedOptimizer`

链式优化器（Muon+AdamW 组合）。

```python
class ChainedOptimizer:
    def __init__(
        self,
        model: nn.Module,
        optimizers: Dict[str, Optimizer],
        flatten: bool = False,
        stage_factories: Optional[Dict[str, Callable]] = None,
    )

    def step(self) -> None
    def zero_grad(self, set_to_none: bool = True) -> None
    def __iter__(self)
```

---

### `get_hyper_optimizer`

优化器工厂函数。

```python
get_hyper_optimizer(
    model: nn.Module,
    muon_params: List[Dict[str, Any]],
    adamw_params: List[Dict[str, Any]],
    muon_kwargs: Optional[Dict[str, Any]] = None,
    adamw_kwargs: Optional[Dict[str, Any]] = None,
) -> ChainedOptimizer
```

**参数：**

| 参数 | 类型 | 说明 |
|------|------|------|
| `model` | `nn.Module` | 模型 |
| `muon_params` | `List[Dict]` | Muon 参数组，空列表禁用 Muon |
| `adamw_params` | `List[Dict]` | AdamW 参数组，空列表禁用 AdamW |
| `muon_kwargs` | `Dict` | Muon 配置，支持 `muon_` 前缀自动去前缀 |
| `adamw_kwargs` | `Dict` | AdamW 配置，支持 `adamw_` 前缀自动去前缀 |

---

## Activation Checkpoint / Swap

> 公共 API 位于 `hyper_parallel.core.activation_memory`。

### `checkpoint`

函数式激活重计算；默认 `use_reentrant=False`，Torch eager 可设置 `use_reentrant=True`。

```python
checkpoint(
    function,
    *args,
    swap_inputs: bool = False,
    policy_fn: Optional[Callable] = None,
    context_fn: Optional[Callable[[], Tuple[object, object]]] = None,
    group_swap: bool = False,
    cpu_pool=None,
    early_stop: bool = True,
    use_reentrant: bool = False,
    **kwargs,
)
```

**参数：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `function` | `callable` | — | 要 checkpoint 的函数或模块 |
| `swap_inputs` | `bool` | `False` | 是否将 checkpoint 保存的输入 offload 到 CPU |
| `policy_fn` | `callable` | `None` | SAC 逐算子策略：`(ctx, op, *args, **kwargs) -> CheckpointPolicy` |
| `context_fn` | `callable` | `None` | 返回 `(forward_ctx, recompute_ctx)` 的无参工厂；non-reentrant 可与 `policy_fn` 组合 |
| `group_swap` | `bool` | `False` | 是否对 `MUST_SWAP` tensor 启用分组 copy 融合 |
| `cpu_pool` | 可选对象 | `None` | non-reentrant 输入 swap 所用的 pinned memory pool |
| `early_stop` | `bool` | `True` | 是否在产生全部 backward 所需 tensor 后提前停止重计算 |
| `use_reentrant` | `bool` | `False` | 是否启用 Torch eager reentrant checkpoint |

默认 eager 路径使用 HyperParallel non-reentrant 实现。`early_stop` 只接受单次调用关键字或
`checkpoint_kwargs` 配置，不继承外层 `torch.utils.checkpoint.set_checkpoint_early_stop()`。
`preserve_rng_state` 两种模式均可配置；`determinism_check` 和 `debug` 仅适用于 non-reentrant。
reentrant 支持 `context_fn` 和普通 `backward()`，但不支持 `policy_fn`、`swap_inputs`、
`group_swap`、`cpu_pool`、非默认 `early_stop`、`torch.compile` 或高阶梯度。
未使用 PP stage 的显式分阶段作用域时，`autograd.grad` 即使只请求输入梯度，reentrant 内部
仍可能累积闭包捕获参数的梯度；需要通用的目标限定求导 API 时使用 non-reentrant。

---

### `swap`

函数式激活 swap（不重计算）。须在使用时调用 `SwapManager.set_forward_prefetch_layer` 建立层间预取关系。

```python
swap(
    function,
    *args,
    policy_fn: Optional[Callable] = None,
    **kwargs,
)
```

**参数：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `function` | `callable` | — | 要 swap 的函数或模块 |
| `policy_fn` | `callable` | `None` | 逐 tensor 策略：`(tensor) -> CheckpointPolicy`；仅 `MUST_SAVE` / `MUST_SWAP` 有效 |

---

### `checkpoint_wrapper`

模块级 checkpoint 装饰器（`CheckpointWrapper`，继承 `ActivationWrapper`）。

```python
checkpoint_wrapper(module, **checkpoint_kwargs) -> CheckpointWrapper
```

`checkpoint_kwargs` 与 `checkpoint` 一致，例如默认模式下的 `policy_fn`、`swap_inputs`、`early_stop`，
或 Torch eager 下的 `use_reentrant=True`。

---

### `checkpoint_exclude_wrapper`

将 checkpoint 内部的指定函数或 Cell 标记为不重算区域。原始前向阶段缓存该区域输出及反向所需
tensor，重算阶段直接复用缓存输出。可选的 activation swap 会将符合条件的输出和内部激活卸载到 CPU。

```python
checkpoint_exclude_wrapper(
    module,
    *,
    swap: bool = False,
    group_swap: bool = False,
    cpu_pool: Optional[PinnedMemoryPool] = None,
) -> CheckpointExcludeWrapper
```

支持 PyTorch eager 模式，在 HyperParallel 的 `checkpoint` 或 `checkpoint_wrapper` 内部使用，
适用于 non-reentrant 与 reentrant。支持包装 Module 和普通 callable。

默认 `swap=False`，输出始终保存在设备侧并进入 replay cache。设置 `swap=True` 后，显式输出以及不能从
replay 输入重建的内部 saved tensor 会尝试注册到当前 `SwapManager` group；Parameter、Parameter view、空
storage、缺少 active group 或位于最后一个 group 的 tensor 自动退化为设备侧保存。`group_swap` 和
`cpu_pool` 仅在 `swap=True` 且外层存在 active checkpoint 时生效，并同时用于输出和内部激活。

`swap=True` 不会自动建立 prefetch chain，仍需通过
`SwapManager().set_forward_prefetch_layer(layer, next_layer)` 配置 offload/load 顺序。外层没有 active
checkpoint 时，wrapper 完全透传，不缓存输出、不安装 saved-tensor hooks，也不注册 swap storage。

PP stage 使用 reentrant checkpoint 时，普通 backward 无需额外配置；对于启用 dx/dw 分离的
`ScheduleInterleaved1F1B`，stage 自动管理每个微批的分阶段求导与 replay 状态，无需用户手动绑定。
reentrant + PP split + FSDP/HSDP 尚不支持并会显式报错；普通 FSDP backward 不受此限制。

---

### `swap_wrapper`

模块级纯 swap 装饰器（不重计算）。

```python
swap_wrapper(
    module,
    policy_fn: Optional[Callable] = None,
) -> SwapWrapper
```

---

### `swap_tensor_wrapper`

在 `forward`/`construct` 内将指定 tensor 注册到当前 swap group。

```python
swap_tensor_wrapper(target, tag: Optional[str] = None)
```

---

### `CheckpointPolicy`

重计算 / swap 策略枚举。

```python
class CheckpointPolicy(enum.Enum):
    MUST_SAVE = 0        # 必须保存（留在设备）
    PREFER_SAVE = 1      # 优先保存
    MUST_RECOMPUTE = 2   # 必须重计算
    PREFER_RECOMPUTE = 3 # 优先重计算
    MUST_SWAP = 4        # offload 到 HOST，反向 reload（需 SwapManager）
```

---

### `SwapManager`

Swap 分组管理器（单例）。

```python
class SwapManager:
    def set_forward_prefetch_layer(self, first_layer, second_layer) -> None
    def launch_offload(self, group_name: str, copy_stream=None) -> None
    def wait_offload(self, group_name: str) -> None
    def launch_load(self, group_name: str, copy_stream=None) -> None
    def wait_load(self, group_name: str) -> None
```

---

## 其他导出接口

### 主接口导出（`hyper_parallel/__init__.py`）

```python
__all__ = ["DFunction", "fully_shard", "hsdp_sync_stream", "HSDPModule", "DTensor",
           "Layout", "DeviceMesh", "init_device_mesh", "get_current_mesh", "distribute_module",
           "distribute_tensor", "ones", "zeros", "empty", "full", "rand", "randn",
           "Shard", "RaggedShard", "Replicate", "Partial", "Placement",
           "init_parameters", "init_empty_weights", "init_on_device",
           "shard_module", "custom_shard", "SkipDTensorDispatch",
           "MetaStep", "MetaStepType", "BatchDimSpec", "PipelineStage", "ScheduleInterleaved1F1B",
           "ScheduleMPipeTranspose",
           "init_process_group", "destroy_process_group", "get_process_group_ranks", "get_backend", "split_group",
           "get_group_local_rank", "mark_created_groups",
           "ColwiseParallel", "MC2ColwiseParallel", "MC2RowwiseParallel", "MC2Linear",
           "NoParallel", "RowwiseParallel", "SequenceParallel",
           "PrepareModuleInput", "PrepareModuleInputOutput", "PrepareModuleOutput",
           "ParallelStyle", "parallelize_module", "manual_seed", "philox_"]
```
