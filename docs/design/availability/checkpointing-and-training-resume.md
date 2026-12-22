# Checkpointing and Training Resume

Sources [checkpoint-resume RFC #646](https://github.com/mindspore-ai/hyper-parallel/issues/646) and [scenario generalization RFC #1179](https://github.com/mindspore-ai/hyper-parallel/issues/1179). The original PyTorch implementation was documented under `hyper_models` at `d5d168ce`. Current links point to its successor under `hyper_parallel`. The historical NPU results apply to the configurations described below.

## Design

A resumed training job needs model shards, optimizer slots, progress, scheduler state, the consumed data cursor and random state. `CheckpointerCallback` owns save and restore policy. `DistributedCheckpointer` implements the storage contract through DCP.

### Independent read and write paths

| `save_ckpt` | `restore_from` | Callback | Result |
| --- | --- | --- | --- |
| `true` | Unset | Registered | Start fresh and save. |
| `true` | `LATEST` or an explicit path | Registered | Restore and continue saving. |
| `false` | `LATEST` or an explicit path | Registered | Restore to start a new run without writing further checkpoints. |
| `false` | Unset | Absent | Disable both operations. |

These settings control training checkpoints. Hugging Face weight export has a separate `save_hf_weights` switch. The callback deduplicates concurrent save triggers by completed optimizer step.

| Hook | Behavior |
| --- | --- |
| `on_train_begin` | Log the configuration and, when requested, resolve the path, initialize optimizer slots, read the state and apply it before the train loop consumes data. |
| `on_step_end` | Save when `save_steps` divides the completed optimizer step and the step has not already been persisted. |
| `on_epoch_end` | Save when `save_epochs` divides the one-based epoch count. A simultaneous step trigger saves the step once. |
| `on_train_end` | Save an unsaved positive final step synchronously, even if periodic writes are asynchronous. Then drain any pending save. |

The restored `global_step` also initializes `_last_saved_step`. If there is no further training, finalization does not rewrite the just-restored step. Current master also supports a rank-consistent elapsed-time save trigger and retention of completed checkpoints.

### Six state buckets

| State | Save condition and content | Restore |
| --- | --- | --- |
| Model | Always capture the live model state. PEFT saves trainable parameters only. | Fill the sharded destination via DCP, then load the live state dict. Non-PEFT model keys are strict. |
| Optimizer | `save_optimizer` captures the state dicts of the configured optimizers. | Initialize slots for the relevant optimizer leaves, load available moments, and apply them to the live optimizers if `restore_optimizer` is enabled. |
| Progress | `save_train_state` captures `global_step` and `epoch`. | Apply them before the first resumed iteration. |
| Scheduler | `save_train_state` captures one or more LR scheduler state dicts. | Restore position so warmup or decay continues from the stored step. |
| DataLoader | `save_train_state` captures the consumed iterator checkpoint where available, then falls back to the loader state. | Restore the epoch and consumed cursor when the loader supports it. |
| RNG | `save_train_state` captures Torch CPU, accelerator and Python random state. | Restore each available stream. A CPU-only run has no accelerator RNG to apply. |

The last four buckets form `extra_state`. For ordinary optimizer slots, historical warm-up invoked a step with zero LR and weight decay, restored those settings in a `finally` path, and allowed `torch.zeros_like` through the DTensor dispatch guard. The purpose is to allocate the destination moments while preserving model values. Chained optimizers need initialization of their leaves. Current master also handles wrapper and optimizer-specific restore paths. An unused parameter can legitimately be missing optimizer state, while a required model key is an error. The original callback logs optimizer or scheduler list-count mismatches and restores the common prefix.

The data cursor must follow the last consumed batch. A prefetcher's live iterator may be ahead. Read the snapshot attached to the delivered batch when available. The original loader replayed and discarded the consumed prefix using its sampler, or recreated a shuffle from its private seed-plus-epoch generator. A change to DP world size or batch size can invalidate that cursor. In the original loader it was discarded with a warning. Such fallback is independent of any model or optimizer sharding compatibility guarantee.

### Layout, completion and recovery

The checkpoint directory contains `global_step_N/` with DCP metadata and rank shards. When `save_extra_state_per_rank` is true, additionally write `extra_state/extra_state_rank_{R}.pt`. Otherwise embed `extra_state` in the payload. DCP can deduplicate identical FQNs across ranks. Embedded state therefore requires equivalence of rank-owned values. Use per-rank files if the RNG or cursor differs by rank. Loading detects the written layout independently of the current save flag.

The backend serializes operations on the same checkpointer by waiting for a pending asynchronous save before another save or load. Publication follows persistence. The synchronous path writes the latest pointer on rank 0 after the distributed save and coordinates the other ranks. Current async completion publishes from the successful persist callback and propagates failed saves.

```mermaid
sequenceDiagram
    participant T as Trainer
    participant C as Trainer callback
    participant B as DCP checkpointer
    participant D as DCP storage
    T->>C: Complete a due optimizer step
    C->>C: Deduplicate and capture state
    C->>B: Save configured payload for step N
    B->>B: Wait for any earlier write
    B->>D: Write or embed<br/>extra state
    B->>D: Persist shards and<br/>completion marker
    D-->>B: Persistence complete
    B->>D: Publish latest pointer
    T->>C: Start with restore_from set
    C->>B: Resolve directory and<br/>load into skeleton
    B->>D: Detect layout and read state
    D-->>B: Restore shards and extra state
    B-->>C: Return validated payload
    C->>T: Apply state and resume
```

`LATEST` is case insensitive. Read `latest_checkpoint_iteration.txt` first. An absent, corrupt or incomplete target causes a scan for the greatest numbered complete directory. DCP metadata distinguishes a completed write from an interrupted directory. A missing explicit directory raises `FileNotFoundError`, while an empty `LATEST` search logs a warning and starts fresh. A requested embedded training-state skeleton initializes its step to a negative sentinel. Loading fails if DCP leaves the sentinel in place.

### Training position across revisions

The original RFC derived the loop position by dividing the stored completed step by steps per epoch, using a fallback for unsized input, then taking the remainder. For example, step 8 with five optimizer steps per epoch corresponds to epoch 1, offset 3. The first resumed epoch uses the offset and later epochs reset it. This was a separate calculation from the stored data cursor. A changed epoch length or unsupported loader could make them disagree and cause replay.

Current [TextTrainer](../../../hyper_parallel/trainer/text_trainer.py) and [VLMTrainer](../../../hyper_parallel/trainer/vlm_trainer.py) re-enter the persisted epoch. The checkpoint callback's diagnostic offset is `global_step - epoch * train_steps`, where `train_steps` counts optimizer steps in an epoch, not loader micro-batches. The loop and the loader use their restored state. For deliberate data replay, `restore_dataloader_state: false` can retain the configured loader start while restoring other training state. This differs from exact continuation.

## Configuration and programming interface

These are the original configuration defaults, except where a current addition is identified.

| Keys | Defaults and meaning |
| --- | --- |
| `save_ckpt`, `checkpoint_dir` | Saving enabled, directory `./checkpoints`. |
| `save_steps`, `save_epochs`, `is_async` | Periodic step saves off, each epoch enabled, synchronous mode. |
| `is_peft`, `save_optimizer`, `save_train_state` | Full model by default. Save optimizer and training state. |
| `save_extra_state_per_rank` | Per-rank files by default. |
| `restore_from`, `restore_optimizer`, `restore_train_state` | No restore unless a source is provided. Optimizer and extra state requested when restoring. |
| `model_save_format`, `save_consolidated`, `staging_dir`, `best_metric_key` | The original RFC reserves these for HF export. Its defaults are `safetensors`, `final`, unset and `default`. |
| `save_time_interval_minutes`, `save_total_limit`, `save_hf_weights`, `restore_dataloader_state` | Current extensions. Periodic elapsed-time saves, retention and HF export are off by default, and loader restore is on. |

```yaml
checkpoint:
  save_ckpt: true
  checkpoint_dir: ./outputs/training_demo/checkpoints
  save_steps: 10
  save_epochs: 1
  is_async: false
  save_optimizer: true
  save_train_state: true
  save_extra_state_per_rank: true
  restore_from: LATEST
  restore_optimizer: true
  restore_train_state: true
```

This example saves each rank’s RNG state and data cursor separately. Use `--checkpoint.restore_from=LATEST` or the path to a completed step directory. To load only model weights from a Trainer checkpoint, set `restore_optimizer` and `restore_train_state` to `false`. For initialization from a pretrained model, see [Hugging Face Model Weights Loading](huggingface-model-weights-loading.md).

The [checkpoint package](../../../hyper_parallel/components/checkpoint/__init__.py) exports `CheckpointingConfig`, `CheckpointerBase` and the registry API. The [backend factory](../../../hyper_parallel/components/checkpoint/registry.py) selects the storage backend, with DCP used by the standard [callback](../../../hyper_parallel/trainer/callbacks/checkpoint_callback.py).

## Compatibility and validation

A missing explicit restore directory raises `FileNotFoundError`. An empty `LATEST` search warns and starts fresh. Missing requested training state and missing non-PEFT model weights fail the restore. A mismatched optimizer or scheduler count warns and restores the matching prefix. A loader without compatible cursor state can replay the epoch. Exact continuation also depends on the same data order, topology and rank-specific random state.

The base RFC reports CPU coverage for cadence, strict restore, both extra-state layouts, cursor handling and async save. A four-device Ascend 910B3 run with TP2, FSDP2 shard2 and AdamW saved steps 10 and 15, restored step 15 through `LATEST`, and completed step 25 while continuing the LR schedule. The original Muon and TP/FSDP2 combination encountered a separate logical-size failure at optimizer step. Automated and multi-interruption coverage remained open in that RFC.

### Text and vision-language generalization

[RFC #1179](https://github.com/mindspore-ai/hyper-parallel/issues/1179) expands coverage to these eight-device EP8/FSDP8 recipes. The [example update](https://github.com/mindspore-ai/hyper-parallel/pull/1070) includes the associated configuration changes.

| Recipe | Tested model | Extra-state layout |
| --- | --- | --- |
| [Qwen3-MoE offline full training](../../../examples/training_demo/qwen3_moe/train_parallel_full_offline.yaml) | Full Qwen3-30B-A3B | Embedded |
| [DeepSeek-V4.1 online text](../../../examples/training_demo/deepseek_v41/train_deepseek_v41_online.yaml) | Cropped 0.638B model | Per rank |
| [DeepSeek-V4.1 online VLM](../../../examples/training_demo/deepseek_v41/train_deepseek_v41_vlm_online.yaml) | 24.54B model with text and vision layer divisors of two, 64 experts | Per rank |

Each recipe was exercised with synchronous and asynchronous save, full-state resume and weights-only restore. The report records matching SHA-256 for corresponding files and bit-identical resumed loss and gradient norm. It also records a Trainer attribute-access fix required by weights-only restore. The reported parity applies to these recipes and measurements. Repeated interruption across epochs and changes in layout or data still require their own acceptance.

Current reference points include the [configuration](../../../hyper_parallel/components/checkpoint/config.py), [DCP implementation](../../../hyper_parallel/components/checkpoint/dcp_checkpointer.py), [Trainer callback tests](../../../tests/ut/trainer/test_checkpoint_callback.py), [DCP tests](../../../tests/ut/components/checkpoint/test_dcp_checkpointer.py) and [distributed checkpoint guide](../../guide/high_availability/distributed_checkpoint.md).
