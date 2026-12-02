# HyperParallel Feature Designs

Each page describes one HyperParallel feature. Follow the source RFC links for detailed proposals and original figures.

The archive draws from the [MindSpore Q4 roadmap](https://atomgit.com/mindspore/mindspore/issues/29712) and related [HyperParallel design issues](https://github.com/mindspore-ai/hyper-parallel/issues/1158). For current usage, see the [feature guides](../index.md#feature-guides) and [feature status](../feature_status.md).

## Parallelism

| Feature | Design focus |
| --- | --- |
| [Pipeline Parallel Training](parallel/pipeline-parallel-training.md) | Model partitioning, Trainer scheduling and MPipe multimodal execution |
| [Pipeline Parallel ZeRO Scheduling](parallel/pipeline-parallel-zero-scheduling.md) | Parameter residency, gradient handoff and overlap with ZeRO-2/3 |
| [MLA Context Parallelism](parallel/mla-context-parallelism.md) | Context exchange with KV AllGather, Ulysses and hybrid layouts |
| [Expert Load Balancing](parallel/expert-load-balancing.md) | Temporary expert replicas and owner-side gradient accumulation |
| [Router Load Balancing](parallel/router-load-balancing.md) | Sequence-wise auxiliary loss and modality-aware routing bias |
| [MegaMoE Expert Execution](parallel/megamoe-expert-execution.md) | Fused routed-expert execution and HyperParallel state ownership |

## Training memory

| Feature | Design focus |
| --- | --- |
| [Activation Checkpoint Exclusion](memory/activation-checkpoint-exclusion.md) | Local exclusion, saved-input rederivation and reentrant execution |
| [Optimizer State Swapping](memory/optimizer-state-swapping.md) | Host staging, packed and per-tensor transfers, and Muon integration |

## Low precision

| Feature | Design focus |
| --- | --- |
| [Quantization-Aware Training](low-precision/quantization-aware-training.md) | Quantization schemes and replacement of dense and expert layers |
| [Fused MXFP8 Grouped Experts](low-precision/fused-mxfp8-grouped-experts.md) | Quantization and SwiGLU fusion in grouped expert computation |
| [Low-Precision FSDP2](low-precision/low-precision-fsdp2.md) | Proposed MXFP8 and HiF8 parameter and weight-gather lifecycle |

## High availability

| Feature | Design focus |
| --- | --- |
| [Training Checkpointing and Resume](availability/training-checkpoint-resume.md) | DCP persistence, data and RNG state, and exact continuation |
| [Worker Process Recovery](availability/worker-process-recovery.md) | Same-rank worker replacement and replica-backed state recovery |
| [Sharded Pretrained Weight Loading](availability/sharded-pretrained-weight-loading.md) | Regional Hugging Face safetensors reads and strict shard coverage |

## Data, tooling and observability

| Feature | Design focus |
| --- | --- |
| [Distributed Dataset Load Balancing](data/distributed-dataset-load-balancing.md) | DP window planning, repacking and coordinated batch delivery |
| [Graph Compiler](tooling/graph-compiler.md) | Joint graph capture, parallel lowering and compiled execution |
| [Distributed Training Memory Dry Run](tooling/distributed-training-memory-dry-run.md) | FakeTensor simulation and per-rank allocation traces |
| [Source-Level Parallel Code Generation](tooling/parallel-code-generation.md) | Source rewriting and auditable parallel-model artifacts |
| [Trainer Metrics Monitoring](observability/trainer-metrics-monitoring.md) | Metric definitions, aggregation scopes and output |

## Roadmap designs pending

| Feature | Source and remaining scope |
| --- | --- |
| Activation swap performance optimization | [#1079](https://github.com/mindspore-ai/hyper-parallel/issues/1079) has no design details. |
| Low-precision compute with high-precision communication across EP, CP, and TP | [#1167](https://github.com/mindspore-ai/hyper-parallel/issues/1167) has no design details. |
| General FSDP2 FP8 weight communication | [#1165](https://github.com/mindspore-ai/hyper-parallel/issues/1165) has no design details. [#645](https://github.com/mindspore-ai/hyper-parallel/issues/645) covers a model-specific proposal. |
| General DCP asynchronous broadcast and pipelined reads | [#1178](https://github.com/mindspore-ai/hyper-parallel/issues/1178) specifies Hugging Face weight loading. Its broader DCP pipeline has no standalone design in the issue. |
