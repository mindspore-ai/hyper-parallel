# Sharded Pretrained Weight Loading

Source [RFC #1178](https://github.com/mindspore-ai/hyper-parallel/issues/1178). The HF loading implementation entered master through [PR #1232](https://github.com/mindspore-ai/hyper-parallel/pull/1232), merge `eb909ed8`.

## Motivation

Training-time replacements and sharding change parameter names, shapes and layouts. Loading whole HF tensors on every rank repeats host reads and conversions such as expert packing and QKV reordering. A pre-sharding Transformers `from_pretrained` can also read and convert weights that will be loaded again after sharding. `no_init_weights` and meta initialization control initialization or storage allocation and leave file I/O possible.

## Design

Build ordinary unquantized models from config on meta, retain original names and shapes in `SourceModelView`, apply high-performance replacements, shard and allocate target storage with `to_empty`. Materialize any externally owned weights, then load the rest of the HF checkpoint once. Keep a common path from HF source keys through name mapping and converters to replacement targets and their final shards.

### Weight initialization and loading

The flow translates the RFC's text diagram. Both readers use the same source view and conversion groups. Only the DCP path traces each eligible transformation into a local read plan.

```mermaid
flowchart TD
    HF["Read HF configuration and checkpoint index"] --> Meta["Construct model from config on Meta"]
    Meta --> Source["Record original names, shapes and conversion rules"]
    Source --> Replace["Apply high-performance module replacements"]
    Replace --> Shard["Shard model and allocate target storage with to_empty"]
    Shard --> External["Materialize externally owned parameters"]
    External --> Loader{"Select pretrained weights loader"}
    Loader -->|Legacy| Whole["Read full source tensors and run converters"]
    Whole --> Slice["Slice the converted result for the local target"]
    Loader -->|DCP| Trace["Trace converters and map source regions"]
    Trace --> Supported{"Valid and bounded region plan?"}
    Supported -->|Yes| Region["Read source regions intersecting the local target shard"]
    Supported -->|No| Deferred["DeferredRead runs the full tensor conversion"]
    Deferred --> Slice
    Slice --> Write["Write to live parameter storage"]
    Region --> Write
    Write --> Finalize["Merge local and external reports, resolve tied aliases and verify coverage"]
    Finalize --> Train["Build optimizer and begin training"]
```

### Reader and planner contracts

| Component | Responsibility |
| --- | --- |
| `HuggingFaceStorageReader` | Read conventional HF files/index and safetensors headers. A nonzero-offset rank shard cannot stand in for a whole source tensor. |
| `TorchShardedSafetensorsReader` | Read the distinct distributed rank-shard format with required metadata and coverage/overlap checks. |
| `RemapLoadPlanner`, `RemapBlock` | Map source regions into target regions and intersect with each local shard. |
| Region tensors and `DeferredRead` | Symbolically trace slicing, concatenation, stacking, transposition, reshape and QKV transforms. Fall back to real full-tensor conversion for unsupported or data-dependent operations, inconsistent results or plans over 65,536 regions. |
| `HFLoadPlanner`, `HuggingFaceCheckpointer`, `LoadReport` | Execute and report loading into live target storage. Share transformation and module replacement rules with legacy whole-tensor conversion and slicing. |

Exclude both externally materialized targets and their consumed source keys, such as those owned by Engram host. Combine the ordinary and external load reports, resolve legal tied-weight aliases and verify coverage of all model-owned parameters. A genuinely missing parameter fails strict loading.

V4.1 owns its checkpoint mapping and reuses Transformers conversion operators. Applying generic V4 mappings to the V4.1 visual attention, norms and gate bias caused ten missing targets under the reported Transformers 5.19 mapping change. The adapter keeps those mappings explicit. The V4.1 BF16 smoke recipe preserves original width, one text layer and two visual layers, and generates a filtered index with valid metadata over the original files plus smoke data for training and checkpoint save.

RFC #1178's title also tracks asynchronous broadcast and pipelined reads/broadcast. The body and numbers below substantiate region-aware loading. Replica broadcast is independently configurable and defaults off in the HF planner. Core DCP exposes broadcast batching. The measured loader speed ratio does not isolate the effect of async broadcast or pipelining.

## Trade-offs

Regional reads reduce duplicated host I/O and intermediate tensors when the conversion can be mapped to the target shard. Whole-tensor fallback covers unsupported transforms. Offline checkpoint conversion is an alternative with additional storage and an upfront conversion job. Report loaded and missing keys, region and fallback counts, host RSS and device peaks separately.

## Loader interface

The archived RFC used the existing launch flow and the optional `HYPER_PARALLEL_HF_LOADER` setting.

```bash
HYPER_PARALLEL_HF_LOADER=dcp bash examples/training_demo/qwen3_moe/run_parallel_full_offline.sh \
    /path/to/Qwen3-30B-A3B /path/to/packed-data
```

The RFC adds the two storage readers, `RemapLoadPlanner`, `RemapBlock` and `DeferredRead` to the DCP interface, and `HuggingFaceCheckpointer`, `HFLoadPlanner`, `LoadReport`, `load_hf_checkpoint` and `resolve_hf_loader` to the checkpoint loading API. The explicit loader argument wins over the environment variable. The issue's original default was legacy. The current default is checked below.

## Compatibility

The issue described legacy as the fallback at the time. Fetched master `e1b3c06c` resolves explicit `loader`, then `HYPER_PARALLEL_HF_LOADER`, then defaults to DCP. For example, set `HYPER_PARALLEL_HF_LOADER=legacy` to select the whole-tensor path for the offline Qwen3-MoE example. The ordinary unquantized public model entry remains `from_pretrained`, with loading deferred until after storage allocation. A model without HF weights takes the ordinary random-initialization path. The issue retained special legacy Transformers quantized initialization and rejected unsupported quantized DCP initialization explicitly. Those are boundaries of the reported implementation.

The issue moved HF loading APIs into the checkpoint component and flagged migration from prior model-package lazy exports of `CheckpointManager`, `DCPBackend` and `LoadReport`. Its historical `CheckpointManager.save_pretrained()` continued to handle export. HF initialization loads model weights. Optimizer and train-state restoration use the [checkpoint resume workflow](training-checkpoint-resume.md).

## Validation

| Scenario | Reported outcome | Scope |
| --- | --- | --- |
| CPU tests on changes based on `d355c160` | 66 tests and 124 subtests passed, one deselected | Header and remap validation, fallback, replacements and load ownership. |
| Expanded CPU regression after rebase | 80 tests and 99 subtests passed, one deselected | Includes Engram host and exclusion of external state. Counts overlap the first run. |
| Tiny HF model | Both loaders produced exact source values | Real model construction worked with the early Transformers read disabled. |
| V4.1 name compatibility | 53/53 targets matched, including exact agreement on the ten affected parameters | Replays the Transformers 5.19 name-mapping change. |
| Historical V4.1 NPU smoke | Ten steps and checkpoint save on eight Ascend 910B3 devices | Original width, one text layer and two visual layers, 384 experts. |
| Full Qwen3-30B-A3B | Ten steps per loader and 80 paired rank/step records | Identical raw loss and gradient norm for the comparison. |

The cropped DeepSeek-V4.1 run had 53 region reads and zero fallback reads per rank. The full Qwen3-30B-A3B comparison used eight Ascend 910B3 devices, FSDP8 and sequence length 4096. Both paths loaded 435 targets per rank and matched input hashes, LR, raw loss and gradient norm across all 80 rank/step pairs. These are source-reported runs on their cited revisions.

| Load metric, maximum across eight ranks | DCP | Legacy |
| --- | ---: | ---: |
| Slowest rank load time | 29.154 s | 116.247 s |
| Peak process RSS | 6.850 GiB | 5.316 GiB |
| Peak anonymous RSS | 2.267 GiB | 4.217 GiB |
| Peak file RSS | 4.594 GiB | 1.114 GiB |
| Peak NPU allocated | 7.114 GiB | 7.203 GiB |

Both runs prewarmed all source files. Timing synchronized the NPU at the checkpointer boundary, sampled RSS every 50 ms and reset the device allocation peak before loading. Maxima may come from different ranks or times. This single warm-cache comparison gave a 3.99× load-time ratio with lower anonymous RSS and higher total RSS for DCP.

The step-10 DCP save produced eight model shards, each with 435 F32 tensors and valid headers, data offsets and lengths. Shards totaled 122,128,910,592 bytes, and the directory including metadata and plan totaled 122,130,358,972 bytes. Optimizer/train-state save, resume and final file hash comparison were outside this run. Windows symlink testing, the complete hardware CI matrix, full V4.1 acceptance and repeated performance measurements remain open in the issue record.

## Implementation references

- [HF checkpointer and loader selection](../../../hyper_parallel/components/checkpoint/huggingface_checkpointer.py), [HF load planner](../../../hyper_parallel/components/checkpoint/huggingface_load_planner.py), [safetensors readers](../../../hyper_parallel/components/checkpoint/hf_storage.py) and [core DCP API](../../../hyper_parallel/core/distributed_checkpoint/api.py).
- [Shared load groups](../../../hyper_parallel/components/checkpoint/load_groups.py), [region tracing](../../../hyper_parallel/components/checkpoint/region_tensor.py), [remap planner](../../../hyper_parallel/components/checkpoint/remap_planner.py) and [V4.1 mapping](../../../hyper_parallel/models/deepseek_v41/adapter/conversion/checkpoint_mapping.py).
- [HF DCP system-test launcher](../../../tests/torch/distributed_checkpoint/test_dcp_hf_load.py), [external-target tests](../../../tests/ut/components/checkpoint/test_hf_external_targets.py) and [Qwen3-MoE offline launcher](../../../examples/training_demo/qwen3_moe/run_parallel_full_offline.sh).
