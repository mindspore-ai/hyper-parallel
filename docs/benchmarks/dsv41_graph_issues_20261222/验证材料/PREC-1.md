# PREC-1 · BF16 共享 KV 矩阵乘法的历史精度回归

> 新环境的八卡训练见 [2026-12-23 复核](./复核-06c430cd/README.md)。下文保留升级前的版本和结果。

[问题表](../README.md) · [三组算子对照](./PREC-1-operators.json) · [逐卡精度汇总](./精度对照.md)

**结论**　Q076 的三步实验中，图侧将多头共享 KV 的参考注意力改为显式 `bmm` 后，首步裁剪前梯度就与 Eager 不同。保持相同的输入和初始权重，恢复 Ascend 原生 `torch.matmul` 后，三步的梯度、更新后权重、Loss 和 Grad Norm 都与 Eager 一致。该历史问题有通过的修复对照。仅开启动态 Shape 不能解释这组差异。

## 当前实现

本次核对的 [`d44102a9`](https://github.com/mindspore-ai/hyper-parallel/commit/d44102a92cdd2f7c6774ee14af9cdccf11ef9dcb) 与 [#2079](https://github.com/mindspore-ai/hyper-parallel/pull/2079)（[`855807b6`](https://github.com/honghaowang25/hyper-parallel/commit/855807b6f98c987036d2a2942d898f63be2a54e4)）均在 NPU 上保留 `torch.matmul`。参见 [上游参考注意力](https://github.com/mindspore-ai/hyper-parallel/blob/d44102a92cdd2f7c6774ee14af9cdccf11ef9dcb/hyper_parallel/components/ops/impl/dsa/sparse_attention.py#L473-L481) 和 [原生乘法](https://github.com/honghaowang25/hyper-parallel/blob/855807b6f98c987036d2a2942d898f63be2a54e4/hyper_parallel/components/ops/impl/dsa/sparse_attention.py#L473-L481)。Q076 对应的修复仍在，本轮未重跑 8 卡 4K。以下 YAML 采用当时接口，#2079 不再接受 `dynamic_arg_dims`。

## 触发场景

- 8 张 NPU，4 层裁剪模型，BF16，Muon，FSDP4＋TP2/SP＋EP2，CP=PP=1。固定 seed 42，开启确定性和全量重算。
- Indexed WikiText，固定序长 4096，打包文档存在奇数边界。压缩率 `[1, 2]`，候选池开启，`indexer_loss_coeff=0.001`。每个 rank 每步的输入摘要均匹配。
- 图侧 `dynamic=true`，指定 `model_inputs.packed_seq_params.graph_block_starts.2: [0]`，允许压缩块数量改变。两端都能完成训练，差异出现在数值对照阶段。

## 首次可见的差异

| Q076 观测点 | Eager 与 Graph 对照 |
| --- | --- |
| 输入与初始权重 | 24/24 份分步输入和 848/848 份初始参数签名相同 |
| 第一步 Loss / Grad Norm | 两端均为 12.8127956390 / 7.625 |
| 第一步裁剪前梯度 | 816 份分片中 572 份签名不同，形状和 dtype 相同 |
| 第一步裁剪后梯度 | 816 份分片中 572 份签名不同 |
| 第一步更新后参数 | 848 份分片中 372 份签名不同 |
| 第二步 Loss | Eager 12.6379013062，Graph 12.6372127533 |
| 第二步 Grad Norm | Eager 7.40625，Graph 7.4375 |

[Graph 配置](./直读/Q076/graph/config.yaml) · [Graph 日志](./直读/Q076/graph/train.log) · [Eager 配置](./直读/Q076/eager/config.yaml) · [Eager 日志](./直读/Q076/eager/train.log) · [逐卡观测](./直读/Q076/graph/compare.json)

首步两个标量相同不能证明各梯度元素相同。首步更新已产生不同权重，第二步开始出现可见的 Loss 偏差。签名计数按每个 rank 的张量分片统计，不能用于推断元素误差的大小。

## 同一 4K 输入的算子对照

| 共享 KV 计算路径 | 首步裁剪前梯度差异 / 816 | 首步步后参数差异 / 848 | 三步最大 ΔLoss | 三步最大 ΔGrad Norm |
| --- | ---: | ---: | ---: | ---: |
| 原生广播 `torch.matmul` | 0 | 0 | 0 | 0 |
| 展成二维 `mm` | 554 | 367 | 0.000159264 | 0 |
| 共享 KV 显式 `bmm` | 572 | 372 | 0.000688553 | 0.03125 |

[算子对照摘要](./PREC-1-operators.json)取自此前相同 Indexed 4K 实验的逐卡比较记录。显式 `bmm` 组与 Q076 三步的所有标量、各 rank 的梯度和权重差异数量均吻合。原生组共 2,448 份裁剪前梯度、2,448 份裁剪后梯度及 2,544 份更新后参数，签名差异均为零。这些为同一问题的诊断证据，未作为新用例重复计数。

参考注意力中多个头使用同一份 KV。显式展开共享 KV 再分批相乘，会改变反向时各头梯度的累加和舍入顺序，BF16 下可产生可见差异。[合入时的参考注意力实现](https://github.com/mindspore-ai/hyper-parallel/blob/9e748be74c4c2183b542bd7521ec5fa53252ad32/hyper_parallel/components/modules/attention/compressed_sparse_attention2/compressed_sparse_attention2.py#L272-L283) 在 NPU 保留原生 `torch.matmul`，使共享梯度在舍入前累加。这个结论针对参考注意力的共享 KV 路径，不延伸到所有 `bmm` 或所有 Indexer 计算。

## 另一组 10 步记录

P076 在相同主要配置的另一历史工作树中跑完 10 步。80/80 份输入与 848/848 份初始参数匹配。首步裁剪前梯度有 598/816 份不同，更新后参数有 377/848 份不同。最大 ΔLoss 为 0.001612663，最大 ΔGrad Norm 为 0.0625。该记录没有一一对应的三路径消融，保留为相似现象，不将这个最大值归到上面的 `bmm` 三步实验。

[Graph 配置](./直读/P076/graph/config.yaml) · [Graph 日志](./直读/P076/graph/train.log) · [Eager 配置](./直读/P076/eager/config.yaml) · [Eager 日志](./直读/P076/eager/train.log) · [逐卡观测](./直读/P076/graph/compare.json)

复现依赖对应历史实现。YAML 本身没有这个矩阵乘法切换开关。使用保留原生 `matmul` 的版本时，应按通过对照检查精度。此次仅复核历史资料，未在最新分支重跑 4K 训练。
