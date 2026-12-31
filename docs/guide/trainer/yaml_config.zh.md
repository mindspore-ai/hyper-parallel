# YAML Trainer 配置结构

[English](yaml_config.md) | **简体中文**

Dataset 的 Online/Offline 配置、必填项和数据片段见
[Dataset 使用方法](../../../hyper_parallel/data/README.zh.md#10-配置示例)。其中专门说明了
`max_seq_len`、`micro_batch_size`、packing 上限、固定/动态 padding 与 CP/TP 对齐的关系。
Online 训练使用 `epochs/max_steps`；Offline 使用 `train_iters/train_samples`，二者不能混用。
Dataset 最小模板只列必选项；默认值、可选覆盖项以及 Trainer 注入项在使用说明中分开列出。
原始数据制作 `.bin/.idx` 的命令行参数见 [Offline 制作指南](../data/offline_preparation_guide.zh.md)。

HyperParallel 模型训练按 [`TrainerConfig`](../../../hyper_parallel/trainer/config/trainer.py#L47-L105) 的字段定义解析 YAML。字段名决定 YAML 可以包含哪些配置项，字段类型决定对应的值如何解析。解析完成后得到 `TrainerConfig` 对象，随后通过 CLI dotted overrides 更新配置字段。

```python
@dataclass
class TrainerConfig:
    model: Target[Any]
    optimizer: Target[Optimizer]
    training: TrainingConfig = field(default_factory=TrainingConfig)
    accelerator: AcceleratorConfig = field(default_factory=AcceleratorConfig)
    ...
```

`training` 和 `accelerator` 按各自的 dataclass 解析；`model`、`optimizer`解析为 `Target`。

## 1. Dataclass 节点

当 `TrainerConfig` 字段声明为 dataclass 时，对应的 YAML mapping 按该 dataclass 的字段解析，不写 `_target_`：

```yaml
training:
  train_iters: 25
  global_batch_size: 8
  micro_batch_size: 1
  backend: hccl
  max_grad_norm: 1.0
  seed: 42

accelerator:
  tp_size: 1
  cp_size: 1
  ep_size: 1
  pp_size: 1
  sequence_parallel: false
  loss_parallel: false
```

上例中的两个 mapping 分别解析为 `TrainingConfig` 和 `AcceleratorConfig`。解析器按照 dataclass 定义：

- 校验 YAML key 是否对应字段。
- 为缺省字段填入默认值，并检查无默认值的必填字段。
- 根据字段类型转换标量和容器，包括 `Optional`、`Literal`、list、tuple 和嵌套 dataclass。
- 在类型或字段错误中保留完整路径，例如 `$.accelerator.tp_size: expected int, got str`。

外层字段的类型注解确定嵌套 mapping 对应的 dataclass。因此根 YAML 只接受 `TrainerConfig` 声明的字段，嵌套配置也只接受对应 dataclass 声明的字段。

### 按训练步调度 Python 垃圾回收

如果不同 rank 在不同训练步触发 Python 自动循环垃圾回收（GC），导致其他 rank 等待，可在所有 rank 上使用相同配置。

```yaml
training:
  manual_gc: true
  gc_steps: 100
  minor_gc_steps: 5  # 可选，默认为 0，表示关闭。
```

开启 `manual_gc` 后，`train()` 会暂停训练进程的自动循环 GC，在入口执行一次全量回收，
并在正常返回或异常退出时恢复原来的 GC 状态。回收周期以已完成的全局优化器步数为准，
从检查点恢复后沿用全局步数，不增加跨 rank 的同步屏障。

- `gc_steps` 指定全量回收间隔，开启手动模式时必须为正整数。
- `minor_gc_steps` 为非负整数。只有手动模式可以设为正数，用于在两次全量回收之间回收第 0 代对象。
  如果两个周期在同一步命中，仅执行一次全量回收。

例如，使用上述配置从全局步 150 恢复训练，下一次第 0 代回收在第 155 步结束时执行，下一次全量回收在第 200 步。
上述间隔仅为示例。建议先只开启全量回收。如果短命引用环在两次全量回收之间占用较多内存，可尝试设置更短的第 0 代回收间隔。
涉及老年代对象的引用环仍可能保留张量直到下次全量回收。调优时请观察主机内存、设备显存和最慢步耗时。

`empty_cache_before_backward` 等选项触发的显式回收仍然执行。`empty_cache_steps` 独立控制设备缓存清理。

默认的 `manual_gc: false` 保留 Python 原有的自动 GC 设置。单独配置 `gc_steps` 只会增加定期全量回收，默认值 `0` 关闭定期回收。

### 专家并行（EP）配置

通过 `accelerator.ep_size` 设置 EP 组大小，该值需要整除全局专家数。普通 `GroupedExperts` 的 EP 后端和通信参数写在
[`accelerator.ep_config`](../../../hyper_parallel/trainer/config/parallelism.py#L56) 下。

```yaml
accelerator:
  ep_size: 8
  ep_config:
    megakernel: true
    dispatch_mode: push
```

`megakernel` 启用融合专家计算和通信的 MegaKernel 后端，`moonep` 启用支持动态专家副本的 MoonEP 后端。
两者默认均为 `false`，最多开启一个。`ep_size > 1` 且两者均关闭时使用普通 EP。
`ep_size: 1` 时使用本地实现，开启任一后端会提示并回退。

- `overlap_shared_expert` 默认 `true`。在普通 EP 或 MoonEP 下，将已绑定的 SharedExpert 计算与 token 交换重叠执行。
- `dispatch_mode` 设置 MegaKernel 的 token 派发方式。默认 `push`，使用 PUT。`pull` 使用 GET。
- `initial_capacity_factor` 设置 MegaKernel 接收缓冲区的初始容量倍率，`capacity_growth_factor` 设置扩容倍率。
  两者仅用于 `push` 模式，默认 `null`，使用后端默认值。显式设置时需为不小于 `1.0` 的有限数值。
- `moonep_replica_capacity` 设置 MoonEP 每个 rank 可复制的不同远端专家的最大数量。
  接受非负整数，默认 `null`，表示全局专家数除以 `ep_size`。

### NPU 算子级在线压测

通过与 `training` 并列的 [`StressDetectConfig`](../../../hyper_parallel/trainer/config/stress_detect.py)
配置压测，在完整优化器 step 结束后执行：

```yaml
stress_detect:
  op_stress_detect:
    detection_interval: 100        # step 间隔；默认 0，不创建压测回调
    num_detections: 3              # 每轮每种类型的检测次数，默认 1
    detect_type: all               # aic（默认）、hccs 或 all
    exit_training_on_sdc: false    # 精度异常时是否终止训练，默认 false
```

`aic` 检测 AI Core，`hccs` 检测节点内卡间链路；`all` 先执行 AIC，再执行 HCCS。
每次检测返回后立即处理结果：

- 精度异常：记录 ERROR；`exit_training_on_sdc: true` 时立即抛异常，终止训练及剩余检测。
- 执行失败或未知返回值：记录 WARNING，继续训练。
- 电压恢复失败等底层异常：直接向上传播。

仅支持 NPU，需预留约 10 GB 设备内存。各 rank 应使用一致配置，HCCS 还要求已初始化分布式通信。
其他硬件及运行约束见 [torch_npu 接口文档](https://www.hiascend.com/document/detail/zh/Pytorch/700/apiref/apilist/ptaoplist_001321.html)。
如需查看检测开始和成功的 INFO 日志，设置 `HP_LOG_CONFIG=HP:INFO`。

`model_stress_detect` 为预留配置，暂不支持启用。

## 2. Target 节点

[`Target`](../../../hyper_parallel/trainer/config/target.py#L54) 是一个延迟调用 Python 类或函数的配置对象。它保存导入后的目标对象、原始导入路径和 YAML 参数；调用 `build()` 时，再合并 Trainer 提供的运行时参数并创建组件。

以模型配置为例：

```yaml
model:
  _target_: hyper_parallel.models.HyperAutoModelForCausalLM.from_pretrained
  pretrained_model_name_or_path: Qwen/Qwen3-30B-A3B
  ignore_mismatched_sizes: true
  torch_dtype: bfloat16
  attn_implementation: sdpa
  force_hf: true
```

框架完成对于配置的解析 [`_resolve_target()`](../../../hyper_parallel/trainer/config/resolver.py#L347-L382)：Resolver 导入 `_target_` 指向的对象，校验并规范化 YAML 参数，然后构造：

```python
config.model = Target(
    HyperAutoModelForCausalLM.from_pretrained,
    target_path=(
        "hyper_parallel.models."
        "HyperAutoModelForCausalLM.from_pretrained"
    ),
    **normalized_args,
)
```

`normalized_args` 包含 YAML 参数和 [`HyperAutoModelForCausalLM.from_pretrained()`](../../../hyper_parallel/models/_transformers/auto_model.py#L77-L152) 的默认参数。此时只生成配置对象，不调用 `from_pretrained`，也不加载模型权重。

[`BaseTrainer._build_model()`](../../../hyper_parallel/trainer/base.py#L285-L314) 在分布式环境初始化完成后构建模型：

```python
self.model = self.config.model.build(
    distributed_setup=self.distributed_setup,
    peft_config=self.peft_config,
    activation_checkpoint=self.config.activation_checkpoint,
    compile_config=self.config.compile,
)
```

将 YAML 参数与 Trainer 提供的运行时参数合并后，这一构建过程等价于调用 `HyperAutoModelForCausalLM.from_pretrained()` 函数：

```python
self.model = HyperAutoModelForCausalLM.from_pretrained(
    pretrained_model_name_or_path="Qwen/Qwen3-30B-A3B",
    ignore_mismatched_sizes=True,
    torch_dtype="bfloat16",
    attn_implementation="sdpa",
    force_hf=True,
    distributed_setup=self.distributed_setup,
    peft_config=self.peft_config,
    activation_checkpoint=self.config.activation_checkpoint,
    compile_config=self.config.compile,
)
```

[`TrainerConfig`](../../../hyper_parallel/trainer/config/trainer.py#L47-L105) 通过字段类型声明各配置节点的解析方式：`Target[...]` 字段解析为 `Target`，dataclass 字段解析为对应的 dataclass。

解析 `Target` 时会检查：

1. `_target_` 的路径能否导入，以及导入结果是否可调用。
2. YAML 中的每个参数名能否作为关键字参数传给目标对象。
3. 目标参数存在类型注解时，YAML 值能否按该类型校验和转换。

解析器还会补入目标函数的默认参数。由 Trainer 在构建阶段提供的必填参数不需要写入 YAML。

基于 `_target_` 接入外部模型和训练组件的方法见 [AutoModels 二次开发指南](custom_component.zh.md)。

性能 trace 使用根节点 `profiler`，字段与迁移方法见 [Training profiler](profiler.md)。

Allocator memory history 使用根节点 `memory` 配置。字段、step 边界和异常清理语义见
[Memory snapshot 配置](memory_profiler.md)。

## 3. CLI Dotted Override

CLI override 在 YAML 已经解析为 `TrainerConfig` 后执行，使用 `--field.path=value` 定位并替换配置树中的值：

```bash
--training.train_iters=100
--model.pretrained_model_name_or_path=/path/to/model
--optimizer.adamw_config.adamw_lr=2.0e-5
--profiler.enable=true
```

上面的 `train_iters` 用于 Offline。Online 使用 `--training.epochs=2 --training.max_steps=100`，
表示两轮、每轮 100 个 optimizer steps；基础 YAML 也须使用 Online 的训练计划。

Value 先由 `yaml.safe_load()` 解析，再按照目标节点的类型转换：

```bash
--optimizer.no_decay_params='[bias, norm, ln_]'
--compile.options='{trace.enabled: true}'
--profiler.enable=true
--checkpoint.restore_from=null
```

路径替换遵循配置树本身的结构：

- 参数使用 `--field.path=value`，不接受分离的 `--field.path value`。
- Dataclass 路径必须对应已有字段。
- 普通 Mapping 只能修改已有 key。
- `Target` 参数必须已在配置中，或存在于 callable 签名中；带 `**kwargs` 的 callable 可以接收新增参数。
- `_target_` 不参与替换，CLI override 不改变 callable。
- 当前值为 `None` 的可选组件没有可继续遍历的配置节点，组件结构需要由 YAML 提供。

`--ops.<算子族>=<实现>` 可以新增或覆盖已注册的算子族配置。自动选择、参考实现和后端支持见 [算子后端选型与接入](../op_select.zh.md)。
