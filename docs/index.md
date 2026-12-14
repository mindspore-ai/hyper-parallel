# HyperParallel Documentation

**English** | [简体中文](index.zh.md)

Documentation for the distributed parallel acceleration library optimized for Ascend SuperPoDs.

## Getting Started

| Document | Description |
|----------|-------------|
| [Installation Guide](./installation.md) | Source builds, dependencies, and environment configuration |

## Feature Guides

| Document | Description |
|----------|-------------|
| [HSDP / FSDP Data Parallelism](./guide/fsdp.md) | fully_shard, HSDPModule, overlap, and gradient scaling |
| [TP Tensor Parallelism](./guide/tensor_parallel.md) | ColwiseParallel, RowwiseParallel, parallelize_module, and Loss Parallel |
| [PP Pipeline Parallelism](./guide/pipeline_parallel.md) | PipelineStage, schedules, overlap_b_f, PP+FSDP, P2P prefetch, and Mpipe |
| [DeepSeek V4.1 Indexer Load Balancing and CP Communication (Chinese)](./guide/deepseek_v41_indexer_cp.md) | Model-specific Indexer load balancing and context-parallel communication |
| [KDA Context Parallelism](./guide/kda_context_parallel.md) | Configuration and memory usage for KDA P2P, AllGather, Ulysses, and hybrid strategies |
| [KDA Recursive Doubling and Ulysses Hybrid CP](./guide/kda_recursive_doubling.md) | RD state scans, TND reset pruning, and transition caching |
| [Linear Attention TND Context Parallelism](./guide/linear_attention_tnd_cp.md) | KDA / GDN document boundaries, configuration, state exchange, and numerical semantics |
| [EP Expert Parallelism](./guide/expert_parallel.md) | MoE recipes and token dispatch |
| [Operator Backend Selection and Integration](./guide/op_select.md) | YAML configuration, reference implementations, backend support, and operator registration |
| [YAML Configuration for Optimized Modules](./guide/optimized_modules.md) | Fields, allowed values, and defaults for `optimized_modules` |
| [Activation Checkpoint / Swap](./guide/activation_checkpoint.md) | checkpoint_wrapper, swap_wrapper, swap_tensor_wrapper, and combined configuration |
| [Optimizer](./guide/optimizer.md) | AdamW, Muon, ChainedOptimizer, and learning rate schedulers |
| [Chunk Loss](./guide/chunk_loss.md) | Chunked output projection and cross-entropy for large vocabularies; Trainer and Qwen3-MoE integration |
| [DCP Distributed Checkpoints](./guide/high_availability/distributed_checkpoint.md) | Saving/loading checkpoints, asynchronous staging, and offline conversion |
| [Process-Level Recovery](./guide/high_availability/process_recovery.md) | Replica-based worker recovery, Trainer configuration, and supported scenarios |
| [Automatic Parallelism](./guide/auto_parallel.md) | SAPP-ND and SAPP-PPB |
| [LlamaFactory + HyperParallel SFT Training](./guide/llama_factory_hyperparallel_sft_guide.md) | SFT configuration, launch, numerical validation, and performance validation |
| [Text Prediction](./guide/predict.md) | Python Predictor, standalone CLI, static batching, and generation configuration |
| [Model Integration Validation](./guide/trainer/model_integration_validation.md) | Adapter declarations, structural checks, module parity, numerical validation matrices, and evidence reports |

## Design Archive

[Feature RFCs](./design/README.md) document design decisions, implementation references, and validation boundaries.

## API Reference

| Document | Description |
|----------|-------------|
| [API Reference](./api/api_reference.md) | Complete interface documentation organized by feature |
| [DFunction](./api/dfunction.md) | Custom distributed autograd functions for Torch |

## FAQ and Troubleshooting

| Document | Description |
|----------|-------------|
| [FAQ and Troubleshooting](./faq.md) | Installation, runtime, communication, memory, and debugging |

## Contributing

| Document | Description |
|----------|-------------|
| [Development Environment](./contributing/dev_environment.md) | Environment setup and dependencies |
| [Testing Standards](./contributing/testing.md) | Test framework, markers, and distributed tests |
| [Release Process](./contributing/release.md) | Version releases and documentation updates |

## Other Documentation

| Document | Description |
|----------|-------------|
| [Release Notes v1.0.0](../hyper_parallel_v1.0.0_release_notes.md) | Version history |
| [PP overlap_b_f Design](./guide/pipeline_parallel_overlap_b_f.md) | Detailed compute-communication overlap design |
| [TP Styles](./guide/tensor_parallel_styles.md) | Tensor parallel style documentation |
| [Predict Design](./design/predict_design.md) | Text prediction APIs, standalone CLI, module boundaries, and validation |
| [Agent Workflow](./agent_workflow.md) | AI agent workflow reference |
