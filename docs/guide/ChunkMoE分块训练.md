# Chunk MoE 分块训练

[通用 MoE](../../hyper_parallel/components/modules/moe/moe.py) 和
[原生 DeepSeek-V3](../../hyper_parallel/models/deepseek_v3/modeling_deepseek_v3.py)
可按本地源 token 数分块执行专家训练。适合长序列、dropless top-k、专家展开占峰值较大的场景。
默认关闭。评估模式沿用整段计算。开启前应按实际层数、路由负载和显存预算测量完整训练步。

## 最小用法

在仓库根目录执行以下示例。CPU 用于验证一阶梯度，昇腾训练使用 BF16、torch_npu 和 Triton-Ascend。
[通用示例](../../examples/torch/chunk_moe/train.py) 使用仓库的 Gate、GroupedExperts 和 SharedExpert。

```bash
python -m examples.torch.chunk_moe.train --tokens 129 --chunk-size 64
python -m torch.distributed.run --nproc-per-node=4 --module examples.torch.chunk_moe.train \
    --device npu --tokens 129 --chunk-size 64 --chunk-overlap both
```

新建通用 MoE 时可以保留已有配置和参数布局。

```python
from hyper_parallel.components.modules.moe.moe import MoE

model = MoE(
    router_config=router_config,
    experts_config=experts_config,
    shared_expert_config=shared_expert_config,
    chunk_size=2048,
    chunk_overlap="forward",
    chunk_overlap_grad=True,
    chunk_return_overlap="shared",
    chunk_cache_bytes=0,
)
```

- `chunk_size=None` 关闭分块。正整数 C 表示展平 batch 和序列后的本地源 token 数，允许尾块和空接收 rank。
- `chunk_overlap` 默认为 `"none"`。其他值要求开启分块。所有 EP 成员必须使用同一配置和相同的本地 token 总数。
- 加载已有权重时无需转换为另一套专家参数。分块不创建可学习参数。并行布局应在构造优化器前确定。
- DeepSeek-V3 使用 `config.moe_chunk_size`、`config.moe_chunk_overlap`、`config.moe_chunk_overlap_grad`、
  `config.moe_chunk_return_overlap` 和 `config.moe_chunk_cache_bytes`。
  [配置片段](../../hyper_parallel/models/deepseek_v3/recipe/chunk_moe.yaml) 供原生模型配置合并使用。
  其中的 `both` 用于展示有界调度，初次测量建议同时保留 `none`。

[小型 DeepSeek-V3 示例](../../examples/torch/chunk_moe/deepseek_v3.py) 随机初始化解码器，使用因果语言模型损失及 AdamW。
`--config` 只读取本地 HF 配置。NPU 示例仅对 attention 做非重入 checkpoint。

```bash
python -m examples.torch.chunk_moe.deepseek_v3 --steps 2
python -m torch.distributed.run --nproc-per-node=4 --module examples.torch.chunk_moe.deepseek_v3 \
    --device npu --fsdp-size 2 --tokens 127 --chunk-size 64 --chunk-overlap both --steps 2 \
    --chunk-overlap-grad --chunk-return-overlap shared --chunk-cache-bytes 1048576
```

## 路由、重算与概率

[分块反向](../../hyper_parallel/components/modules/moe/chunked_moe.py) 接收原模型 Gate 一次产生的路由。
保留原始分数的 autograd 图。反向返回输入梯度、概率梯度和参数梯度，无需重新 top-k。
通用 Gate 仍负责掩码、均衡损失、负载统计与 bias 逻辑。DeepSeek-V3 保留其分组选择和分数归一化规则。
每次前向独立持有计划，按逆序消费。支持常规梯度累积，每次前向只支持一次一阶反向。

| 加权配置 | 原前向 | 反向 |
| --- | --- | --- |
| `before_fc2` | 将 p 送到专家，在 SwiGLU 后、FC2 前乘一次，恢复端用单位权重 | 按该块原始路由恢复 X、p 和上游梯度 G |
| `output` | FC2 正常计算，源端恢复时乘 p。原生 DeepSeek-V3 使用此模式 | 反向将 p 和未加权 G 送到专家 |

两种模式都不会在 FC1 之前缩放输入。对无偏置路由专家，令 A 为 SwiGLU 输出，W 为下投影权重 [H,I]。
[NPU 专用反向](../../hyper_parallel/components/functional/npu_grouped_swiglu_vjp.py)
重建 FC1 和 A，计算 U = G W、dp = sum(U × A)、dA = p U、dW = Gᵀ (p A)，省去重建 FC2 输出。
概率内积用 FP32 归约，允许在使用后将 A 覆写成 p A，专家权重梯度跨块累加到私有 FP32 缓冲。
这会改变部分 BF16 舍入及累加次序。共享专家逐块重建普通计算图并立即求梯度。CPU 路径使用逐块 autograd 参照。

## 有界调度

[调度代码](../../hyper_parallel/components/modules/moe/chunked_moe_schedule.py) 复用普通 EP 的变长通信。
同一前向窗口内的块合并交换专家计数，一起读取收发长度，分别构造接收端双向排列。对已知接收行数且至少 8192 行的支持配置，
可直接构造接收索引。小接收量、未知长度或缺少可选索引后端时使用单次展开路径。
此回退只覆盖接收索引。NPU 概率反向仍需 Triton-Ascend。

| 模式 | 前向 | 反向 |
| --- | --- | --- |
| `none` | 单块顺序执行 | 单块顺序恢复 |
| `forward` | 最多两个源块，第二块 dispatch 与第一块专家计算、第一块 combine 与第二块专家计算可交错 | 顺序恢复 |
| `backward` | 单块顺序执行 | 当前 X、p、G 就绪后，提前发起下一个逆序块的 X，再重建并反传当前块 |
| `both` | 双块窗口 | 一个未来 X 槽 |

当普通 EP 的 `overlap_shared_expert` 开启且使用前向窗口时，每块 dispatch 提交后运行共享 FC1 和激活，
combine 提交后运行共享 FC2，然后消费通信结果。单卡、关闭此选项或未启用前向窗口时，共享专家按块顺序执行。
示例的 [EP 绑定](../../examples/torch/chunk_moe/parallel.py) 启用了该选项。
块数为奇数时尾块单独完成。运行时保留发送存储到消费或排空。
这些窗口描述提交依赖，实际覆盖程度受 HCCL、流、主机同步以及负载倾斜影响。当前没有跨层推迟权重梯度。

### 可选的反向调度

以下三项要求正整数 `chunk_size`，默认全部关闭。可以逐层配置，同一层在所有 EP 成员上须一致。

- `chunk_overlap_grad=True` 在普通 NPU EP 上先发 G，重建本块 FC1 和 SwiGLU，到计算 U 时才等待 G。
  若已有下一块 X 要预取，保留原有 X 窗口。双块 `forward` 两块都能推迟等待，`both` 只有最后访问的块推迟。
- `chunk_return_overlap="shared"` 一起发出 dX 和 dp，期间执行共享专家重建和反向，随后再恢复源端顺序。
  没有共享专家时只合并提交两个回传。默认 `"none"` 使用原顺序。
- `chunk_cache_bytes` 限制每层每卡一次前向保留的专家输入 X 字节数。仅考虑最后一个前向块，
  它在反向中最先使用。缓存命中后省掉这块 X 的再次展开、派发和接收重排，p、G、dX、dp 仍走原协议。
  该选项只作用于多卡 EP。两个示例的命令行均接受 `--chunk-cache-bytes`，单位为字节。

当预算低于末块的平均接收字节时直接跳过缓存。否则，末窗口用一次 AllGather 收集各源的专家计数，
同时推导收发长度和全组最大接收量。最大值不超过预算时全组保留，超出时全组重新派发。
复制的计数为每卡 `8 × EP × 窗口块数 × 总专家数` 字节，另有少量中间结果。
开启预算但未命中的层也要付出这部分开销。大 EP 或跨节点部署需重新评估计数通信。

## 显存预算和限制

设本地总 token 数为 N、宽度 H、top-k 为 k，当前块实际收到 R 行，专家中间宽度 I。

- 各待反向层均保留未展开输入、原 Gate 的可微图、分数和每块元数据。Gate 可能保留 FP32 输入和全专家分数。
  源端两个 int64 位置表约占 16Nk 字节，EP 接收端两个表约占 16ΣR 字节。计数、CPU split 表另计。
  参数引用与原权重可共享存储。模型输出、残差、其他层以及优化器仍占显存。
- 命中缓存的层还保留 `R_last × H × 元素字节数`。多层或多次前向尚未反向时按实际存活的调用累积。
  此预算只控制额外保留的 X，整步峰值还取决于释放顺序、未来 X 预取和其他工作区。
- 当前块的专家工作区随 R、H、I 变化。EP 倾斜时 R 可超过 Ck。覆盖还会延长收发存储的存活时间。
  反向 FP32 累加器随本地权重量增长。缩小 C 只能削减其中一部分峰值。
- 应比较整段、整段 checkpoint、分块顺序和分块覆盖，记录多层最慢 rank 时间、峰值 allocated 与 reserved。
  `chunk_overlap` 不保证加速，短序列、窄专家、偏斜负载尤其需要单独检查。
- 当前面向非空本地输入、普通等分 EP、未量化的标准 packed SwiGLU、输入精度激活和标准可选共享专家。
  NPU 使用 BF16 计算权重与激活，关闭 autocast。暂不支持独立子模块 FSDP、专家 TP、MoonEP、megakernel、
  量化、clamp、外部 main_grad、重复反向和高阶梯度。
- 父级 FSDP 示例把整个 MoE 或其父模型作为边界。专家梯度只在副本域归约，共享和路由参数还需覆盖 EP 源域。
  其他 Trainer 的自动包装策略需单独验证。不要在被绕过的专家子模块上单独分片。
- 避免在该 MoE 外再套整个 decoder checkpoint。重入式的首次无梯度前向会被拒绝。
  非重入式可能为恢复保存张量再次执行路由、通信和专家前向，随后还要逐块反向。建议把外层重算限制到独立的 attention 区域。

## 验证入口

```bash
python -m pytest -q tests/ut/components/modules/test_chunked_moe.py \
    tests/ut/distributed/expert_parallel/test_receive_permutation.py \
    tests/ut/models/deepseek_v3/test_deepseek_chunked_moe.py
python -m pytest -q tests/torch/expert_parallel/test_chunked_moe.py
```

后一个入口按用例独立启动 1、4 或 8 张昇腾卡。检查原路由、输出、输入和参数梯度、短尾、空接收、专家副本、
共享专家提交顺序及父级 FSDP 更新。单卡和四卡环境可用 pytest 的 `-k` 选择匹配的用例。
