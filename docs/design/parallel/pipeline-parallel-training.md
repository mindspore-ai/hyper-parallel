# Pipeline Parallel Training

Pipeline parallelism (PP) partitions an eager PyTorch model into stages that forward activations and backward
gradients across ranks. The Trainer uses the same partition and step lifecycle for text and multimodal training.
MPipe adds a multimodal scheduling mode that distributes vision forward across the PP ranks.
[Eager PP RFC #1794](https://github.com/mindspore-ai/hyper-parallel/issues/1794),
[MPipe RFC #1164](https://github.com/mindspore-ai/hyper-parallel/issues/1164),
[GitCode #673](https://gitcode.com/mindspore/hyper-parallel/issues/673).

## Configuration

Set `accelerator.pp_size` above 1 and register a pipeline adapter for the model. At PP1 the Trainer uses the whole
model and its regular step.

```yaml
accelerator:
  pp_size: 2
pipeline:
  schedule: interleaved_1f1b
  virtual_stages_per_rank: 2
  split_points: [10, 22, 30]
```

| Setting | Default | Contract |
| --- | --- | --- |
| `accelerator.pp_size` | `1` | Number of physical pipeline ranks. |
| `pipeline.schedule` | `1f1b` | Accepts `1f1b`, `gpipe`, `interleaved_1f1b`, or `mpipe`. Invalid values raise `ValueError`. |
| `pipeline.virtual_stages_per_rank` | `1` | Defaults to `1` for `1f1b` and `gpipe`, and `2` for `interleaved_1f1b` and `mpipe`. Only the latter two schedules allow more than one stage per rank. The count must be a positive integer. |
| `pipeline.split_points` | `[]` | Empty selects even contiguous partitions. Explicit cuts are strictly increasing zero-based decoder indices, form nonempty chunks, and have `pp_size × virtual_stages_per_rank − 1` entries after defaults are resolved. |

The example cuts 40 layers into four global stages. Rank 0 owns layers `[0,10)` and `[22,30)`. Rank 1 owns `[10,22)`
and `[30,40)`. Each optimizer step uses `global_batch_size / (micro_batch_size × dp_size)` microbatches.

## Stage partitioning

```mermaid
flowchart TD
    Config["TrainerConfig<br/>pp_size and pipeline"] --> Builder["Build model on meta device"]
    Builder --> Adapter["Model pipeline adapter<br/>Layer cuts, endpoints, boundary tensors"]
    Adapter --> Shard["Shard and materialize local parameters<br/>Load weights by original name"]
    Shard --> Runtime["TrainerPipeline"]
    Data["Deterministic DP sample stream"] --> Runtime
    Runtime --> Schedule["GPipe / 1F1B / Interleaved 1F1B / MPipe"]
    Schedule --> P2P["P2P activations, state, and gradients"]
    Schedule --> Loss["Last-stage loss and metrics"]
    Loss --> Optim["PP-wide gradient norm<br/>Optimizer and DCP"]
```

`ModelAdapterSpec.pipeline_parallel` registers a `PipelineAdapterSpec` with `layers_fqn`, a stage installer, and an
optional virtual-chunk merger. During model construction, `partition_model(model, mesh, config, chunk_index)`
installs the stage protocol after method replacement. It removes nonlocal layers, endpoints, and sharding
declarations before sharding, materialization, and weight loading. `PipelinePartition` records the global stage
index, stage count, and decoder interval.
[Partitioning API](https://github.com/mindspore-ai/hyper-parallel/blob/8291dd4f6c0cc02231004d263e37432eb6adbfd4/hyper_parallel/models/pipeline.py),
[model builder](https://github.com/mindspore-ai/hyper-parallel/blob/8291dd4f6c0cc02231004d263e37432eb6adbfd4/hyper_parallel/models/_transformers/model_builder.py).

Stage 0 owns token embeddings and, in conventional multimodal PP, the vision encoder and aligner. The last stage
owns the final norm, LM head, and task loss. With HSDP, each virtual chunk is an independent execution root. The
adapter preserves global layer indices in its local `ModuleDict` and registers the chunks under their original
parameter names for the optimizer and distributed checkpointing (DCP).

The adapter for DeepSeek-V4.1 sends an ordered tensor tuple that the next stage unpacks from `pipeline_inputs`. The
layout includes fields referenced by consumers after the cut.
[Stage adapter](https://github.com/mindspore-ai/hyper-parallel/blob/8291dd4f6c0cc02231004d263e37432eb6adbfd4/hyper_parallel/models/deepseek_v41/adapter/pipeline.py).

| State | Boundary contract |
| --- | --- |
| mHC | Transfer hidden and pre-mix tensors. Shifted mHC also passes the deferred FFN output, post-mix, and residual mix. |
| CSA2 | Transfer live compressed KV, offsets, Indexer keys, Top-K indices, and candidate blocks. Retain index-key gradients for Indexer KL loss when needed and detach otherwise. |
| Engram and DSpark | Engram follows its decoder layer. The last stage owns DSpark and all of its target layers. Pass detached input embeddings to the drafter to stop its gradients at the backbone boundary. |

## Trainer step

`TextTrainer` and `VLMTrainer` detect the installed partition and pass the optimizer step's batches and microbatch
count to `Trainer.pipeline_forward_backward(batches, count)`. The lazily created `TrainerPipeline` builds the
schedule and stages. Conventional PP ranks at the same DP coordinate read identical samples and hold labels and
model metadata locally. P2P carries the stage boundary tensors and their gradients. Virtual chunks reuse the local
microbatch until the last local consumer releases it.
[Trainer runtime](https://github.com/mindspore-ai/hyper-parallel/blob/5cad4c37bb1bd43669af1592a358b3e525879614/hyper_parallel/trainer/runtime/pipeline.py).

```mermaid
---
config:
  sequence:
    width: 114
    actorMargin: 24
    diagramMarginX: 16
---
sequenceDiagram
    participant T as Trainer
    participant R as TrainerPipeline
    participant S as PP Schedule
    participant M as Local Stage
    participant L as Last Stage

    T->>R: Batches and microbatch count
    R->>S: Run step
    loop Microbatches in schedule order
        S->>M: forward_one_chunk()
        M->>M: Fetch batch and enter<br/>auxiliary-loss context
        M->>M: Run local forward<br/>and P2P
        S->>L: Compute token-weighted loss
        S->>M: backward_one_chunk()
        M->>M: Reuse loss context<br/>and release cache after use
    end
    S-->>R: Losses
    R->>R: Broadcast loss and metrics<br/>Reduce Router statistics
    R-->>T: Step loss and metrics
    T->>T: PP-wide grad norm<br/>and optimizer step
```

- Normalize task loss by supervised token count on the last stage, which binds the LM head and chunked cross-entropy. `aux_loss_scale_context(scale=1.0)` initializes the scale on stages without task loss. Each microbatch uses its context through forward, backward, and recompute.
- Create stage submeshes from the root mesh's PP dimension in the same order on all ranks. Broadcast loss names, values, and metrics from the last stage and reduce Router statistics across PP. Release activation, P2P, auxiliary-loss, and microbatch state on completion or failure.
- `clip_grad_norm_(..., pp_group=None)` combines stage-local FSDP/HSDP/TP norms over disjoint PP stages. It supports finite, zero, and infinity norms and applies a common coefficient, copied to each gradient device when gradients are CPU-offloaded. Synchronize device work before reporting the maximum step time and peak memory across PP. [Gradient clipping](https://github.com/mindspore-ai/hyper-parallel/blob/8291dd4f6c0cc02231004d263e37432eb6adbfd4/hyper_parallel/core/utils/clip_grad.py).
- DCP uses original parameter names and name-based optimizer groups to restore stage-local training state. [Optimizer state handling](https://github.com/mindspore-ai/hyper-parallel/blob/5cad4c37bb1bd43669af1592a358b3e525879614/hyper_parallel/core/optimizer/optimizer.py).

## MPipe mode

A conventional multimodal first stage runs vision forward for every microbatch. Variable image counts and
resolutions can leave later stages waiting. MPipe Transpose replicates the vision transformer and aligner and
assigns microbatch `i` to PP rank `i % pp_size`. The owner reads pixels, broadcasts tokens, labels, and image layout
for the same samples, and sends vision features to decoder stage 0 for embedding injection. Text-only microbatches
use text embeddings. The decoder follows the interleaved 1F1B layer order.
[MPipe Transpose design](../../mpipe_transpose.md).

```mermaid
flowchart TD
    A["Microbatch 0, rank 0<br/>Vision transformer and aligner"] --> C["Rank 0<br/>Insert image embeddings"]
    B["Microbatch 1, rank 1<br/>Vision transformer and aligner"] -->|Send features| C
    C --> D["Rank 0<br/>Layers 0–9"] --> E["Rank 1<br/>Layers 10–21"] --> F["Rank 0<br/>Layers 22–29"] --> G["Rank 1<br/>Layers 30–39<br/>LM head and loss"]
```

Set `pipeline.schedule: mpipe` and `dataloader.get_batch.mpipe: true` in the integration recipe. Use
`hyper_parallel.data.batching.OmniParallelBatch` as the batch loader target and keep the recipe's remaining batch
arguments. `VLMTrainer` passes `mpipe_owner` to that loader. The recipe requires a vision tower, DP1, TP1, CP1,
disabled encoder parallelism, and singleton decoder HSDP shard groups.
[Batch owner wiring](https://github.com/mindspore-ai/hyper-parallel/blob/5cad4c37bb1bd43669af1592a358b3e525879614/hyper_parallel/trainer/vlm_trainer.py#L158-L192),
[training recipe](https://github.com/mindspore-ai/hyper-parallel/blob/5cad4c37bb1bd43669af1592a358b3e525879614/examples/training_demo/deepseek_v41/deepseek_v41_quick_start.md).

| Vision setup | Synchronization and backward |
| --- | --- |
| Frozen vision tower and aligner | Stage 0 broadcasts parameters and buffers after initialization or load. Remote owners return features only. |
| Trainable vision parameters | Stage 0 broadcasts trainable weights at the beginning of each optimizer step. Remote owners return features and replay inputs. Stage 0 replays the required forward and runs vision backward using feature gradients from the decoder. |

Stage 0 owns vision optimizer updates and checkpoint entries. MPipe trades replica memory, feature transfers, and
trainable-vision replay for a more balanced vision forward workload.
[MPipe implementation at `5cad4c37`](https://github.com/mindspore-ai/hyper-parallel/tree/5cad4c37bb1bd43669af1592a358b3e525879614/hyper_parallel/core/pipeline_parallel/mpipe).

## Scope and evidence

The cited Trainer integration covers eager PyTorch with `tie_word_embeddings: false`, deterministic data order,
`pp_shared_data` disabled, and DCP with `checkpoint.save_hf_weights: false`. The core schedules and MPipe Transpose
exist in the archive's master snapshot, where MPipe requires stages free of HSDP management and the VLM batch path
differs from the integration recipe. Use the PR revisions for the adapter and recipe.
[Core scheduler](../../../hyper_parallel/core/pipeline_parallel/scheduler.py),
[master MPipe implementation](../../../hyper_parallel/core/pipeline_parallel/mpipe),
[master snapshot](https://github.com/mindspore-ai/hyper-parallel/commit/e1b3c06caf684b4fdbfa34889b53d468fb86a9e8),
[Trainer integration PR #1680](https://github.com/mindspore-ai/hyper-parallel/pull/1680).

| Workload | Reported result |
| --- | --- |
| Eager PP at [`8291dd4f`](https://github.com/mindspore-ai/hyper-parallel/commit/8291dd4f6c0cc02231004d263e37432eb6adbfd4) | 63 unit tests and three two-process CPU/Gloo system test entries passed. Coverage included GPipe, 1F1B, Interleaved 1F1B, MPipe, and PP + HSDP. Text and multimodal loss, Indexer loss, owned gradients, and clipping matched the unsplit reference. |
| MPipe integration at [`5cad4c37`](https://github.com/mindspore-ai/hyper-parallel/commit/5cad4c37bb1bd43669af1592a358b3e525879614) | 67 relevant unit tests and three two-process CPU/Gloo system test entries passed. MPipe exercised owner broadcast, frozen and trainable vision, and two or three virtual chunks per rank. |
| Full-model ordinary 1F1B | PP8/EP32 on 256 Ascend NPUs completed 15 steps and exited normally on all 32 nodes. The run used 40 decoder layers, 32 vision layers, three DSpark sections, and 384 experts. |

The reference tests reuse the same weights and compare loss and stage-owned gradients against the unsplit model.
End-to-end acceptance remains open for the native balanced loader, the next optimizer step after DCP restore, and
throughput and peak-memory comparisons for MPipe at matched cuts and image workloads.
[Distributed validation worker](https://github.com/mindspore-ai/hyper-parallel/blob/5cad4c37bb1bd43669af1592a358b3e525879614/tests/torch/pipeline_parallel/trainer_pipeline_worker.py),
[MPipe RFC acceptance criteria](https://github.com/mindspore-ai/hyper-parallel/issues/1164).
