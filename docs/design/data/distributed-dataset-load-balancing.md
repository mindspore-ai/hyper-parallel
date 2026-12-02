# Distributed Dataset Load Balancing

Source [HyperParallel RFC #1155](https://github.com/mindspore-ai/hyper-parallel/issues/1155). The RFC documents native Trainer balancing and a separate external-step input path.

## Motivation and goals

Multimodal training combines text, image and video inputs whose costs differ even at the same physical token count. Attention work also depends on the lengths of the documents inside a pack. Synchronous data-parallel (DP) training waits for the slowest rank in each micro-batch round. Uneven work leaves some devices idle while others determine step time, and larger jobs make this imbalance more consequential.

The loader reorders samples and complete packs within a window of micro-batches to reduce the sum of the slowest-rank costs. It can prepare the next window while training uses the current one. The optimizer's sample set and accumulation boundaries are preserved.

## Architecture

The control plane selects and scores the work, and the data plane obtains the payloads and builds the batches. A native BatchSampler owns shuffle, DP slicing and optimizer-step boundaries. An external source supplies complete local steps on its separate path. The online native Reader can split records and assigns stable `SampleKey` values. Offline metadata is indexed in the same order as Dataset outputs. The planning inputs include the original reference bins, which remain available as the fallback.

```mermaid
flowchart TD
    subgraph Inputs["Data sources and sampling"]
        Dataset["Map-style Dataset"]
        Sampler["BatchSampler<br/>Shuffle, DP slice, step limits"]
        Offline["Offline metadata<br/>Dataset index order"]
        External["ExternalStepSource<br/>Complete local step"]
    end
    subgraph Control["Control plane"]
        Reader["Reader or source adapter<br/>Read, split, key samples"]
        Gather["Gather metadata<br/>Keep reference bins"]
        Cost["CostModel<br/>Score samples"]
        Planner["Planner and algorithm<br/>Pack, repair, schedule"]
        Validate["Check feasibility<br/>Apply the gain gate"]
        Plan["Publish a packing plan<br/>for each round"]
        Reader --> Gather --> Cost --> Planner --> Validate --> Plan
    end
    subgraph Data["Data plane"]
        Cache["Reader payload cache"]
        Direct["Offline metadata<br/>Constructor reads Dataset"]
        Route["Online payloads<br/>All-to-all per micro-batch"]
        Constructor["DataConstructor<br/>Order by plan, pack and collate"]
        Broadcast["H2D and peer broadcast"]
        Cache --> Route --> Constructor --> Broadcast
        Direct --> Constructor
    end
    subgraph Native["Native delivery"]
        Buffer["Current and next window<br/>Prefetch stream and events"]
        Trainer["Trainer consumes micro-batches"]
        Buffer --> Trainer
    end
    Dataset --> Reader
    Sampler --> Reader
    Offline -.-> Reader
    External -.-> Reader
    Dataset --> Direct
    Reader --> Cache
    Plan --> Direct
    Plan --> Route
    Broadcast --> Buffer
```

[Original architecture figure](https://github.com/user-attachments/assets/66408868-b05a-4e50-bcf9-61646854add6)

## Native planning and delivery

The producer can freeze up to `balance_window_size` sampler rounds, clipped at the optimizer-step and epoch boundaries. If gradient accumulation uses ten rounds and the window is three, the windows are 3, 3, 3 and 1. A final window requires complete distributed rounds. All ranks must enter collectives in the same order, including exhaustion.

```mermaid
flowchart TD
    Next["Producer requests the next micro-batch"] --> Queued{"Round plan already queued?"}
    Queued -->|Yes| Pop["Pop this round's plan"]
    Queued -->|No| Freeze["Freeze up to W sampler rounds within the step and epoch"]
    Freeze --> Complete{"Any complete distributed rounds?"}
    Complete -->|No| End["Propagate exhaustion and end epoch delivery"]
    Complete -->|Yes| Keys["Create SampleKeys and metadata<br/>Optionally split and keep reference bins"]
    Keys --> Gather["Gather metadata for the full window"]
    Gather --> Assign["Score samples, place greedily, repair<br/>Compare complete-pack schedules"]
    Assign --> Check["Verify capacity, sample conservation and window score"]
    Check --> Gain{"Relative gain strictly above threshold?"}
    Gain -->|Yes| Candidate["Accept candidate"]
    Gain -->|No| Reference["Keep original layout"]
    Candidate --> Dispatch["Distribute window plan<br/>Queue the per-round plans"]
    Reference --> Dispatch
    Dispatch --> Pop
```

[Original window-planning figure](https://github.com/user-attachments/assets/fb5feab9-f1a8-4377-90c1-007edd9e3cfa)

The default makespan objective sums the maximum rank cost in each round. Feasible longest-processing-time placement assigns heavier work first, considers only bins that can fit it, and can repair a limited number of placements or reschedule complete packs. An accepted plan preserves every selected sample occurrence exactly once, including repeated Dataset indices. When the baseline score is zero, a candidate gives no accepted improvement. Equal, worse or insufficient improvements keep the original plan. The native text repacker can score causal attention using squared independent document lengths, including the newly padded sequence. Padding and any hard packing budgets are accounted for when comparing layouts.

For online data, Readers exchange only each Constructor's selected keys and payloads. With indexed offline metadata, the target Constructor reads its samples directly. The Constructor validates keys, packs and collates in plan order, then stages H2D and broadcasts to its model-parallel peers.

[Original payload and delivery figure](https://github.com/user-attachments/assets/e0a18c04-40b7-41f6-9f23-9bf46aa114cd)

The figure shows the RFC's logical delivery sequence. In the [current native source](../../../hyper_parallel/data/distributed/native_source.py), Host preparation and the checkpoint exposed to the caller are distinct. Preparation can advance a private Reader cursor. The parent delivers a batch to peers and only then publishes the corresponding consumed checkpoint. Device prefetch retains pinned source buffers through the copy event and inserts a wait before the training stream consumes them. Speculative windows leave the consumed checkpoint at the last delivered batch.

## Configuration and integration

The [loader API](../../../hyper_parallel/data/distributed/api.py) takes the root device mesh, a `DistributedDatasetConfig` and either a native map-style Dataset with a BatchSampler or a pure-DP external-step source. Use a Reader callback for online metadata or an indexed metadata array aligned with the Dataset for offline mode. Native online splitting must keep each record reconstructible and preserve tokens, shifted labels and attention isolation. Model-parallel peers share the batch structure and field types through `model_batch_spec` when needed.

| Control | Contract |
| --- | --- |
| `seq_len`, `local_batch_size` | Positive pack capacity and number of packs per native rank and micro-batch. The external path counts bins in a source yield. |
| `balance_window_size`, `min_balance_gain` | Maximum planning window and strict minimum relative benefit. Equal or worse candidates retain the reference. |
| `packing_budgets`, `oversized_policy` | Optional per-pack hard resource limits. The fixed-length text repacker rejects oversized inputs. |
| `metadata_mode`, `broadcast_plan` | Select offline metadata or online extraction, and centralized or deterministic distributed native planning. |
| `communication_backend` | HCCL uses an NPU data plane. Gloo uses host communication with optional device staging. |
| `repack_sequences`, `pad_token_id` | Enable document-aware native text repacking and identify its padding ID. |

[Original API signature](https://github.com/user-attachments/assets/918c9be5-0e86-4947-b40d-751a5e331557) · [API table](https://github.com/user-attachments/assets/d27680df-d2fe-4323-99e8-f24f0c221c7b) · [Configuration table](https://github.com/user-attachments/assets/33cac96f-f073-4b02-81d4-6f0a2b1d0a98)

### Trainer configuration

The RFC's example uses a global batch of 12, a micro-batch of one, 262,144-token packs, a three-round window, the dataset's PAD ID 151645 and the default makespan policy with up to 64 repair pairs. Its screenshot places balancing settings under `dataset.data_config`. The [current Trainer builder](../../../hyper_parallel/data/batching/build_dataloader.py) requires the mapping at `dataloader.load_balance`, and the [current example](../../../examples/training_demo/qwen3/train_balanced.yaml) shows its placement with the remaining dataset inputs. This is the equivalent balancing block for that example:

```yaml
training:
  global_batch_size: 12
  micro_batch_size: 1
dataset:
  data_config:
    max_seq_len: 262144
dataloader:
  load_balance:
    repack_sequences: true
    pad_token_id: 151645
    balance_window_size: 3
    log_balance: true
    min_balance_gain: 0.0
  balancing_algorithm:
    _target_: hyper_parallel.data.distributed.FeasibleLPTBalancingAlgorithm
    objective: makespan
    max_repair_pairs: 64
```

Use `data_config.max_seq_len` or the transform's `max_seq_len` for 262,144 in the appropriate recipe, with both equal if both are supplied. Omit `dataloader.load_balance` to use ordinary loading. The window size limits planning within the existing accumulation sequence.

[Original Trainer YAML](https://github.com/user-attachments/assets/046144f2-9fa7-45c5-ab5c-4233653eaf2f)

## Scope and acceptance

The RFC qualifies native Trainer loading with co-located Reader and Constructor ranks, an unsharded Dataset, `drop_last=True` and PP disabled. The initial model scope is Qwen3 with variable-length TND attention on long sequences. DeepSeek-V4.1 requires separate model acceptance. The external-step path has its own [grouping and buffering contracts](../../../hyper_parallel/data/distributed/NODE_LOCAL_BALANCING.md).

| Area | Checks from the RFC |
| --- | --- |
| Planning | Conserve sample occurrences, enforce capacity and oversized policy, keep the reference on fallback, and compare total window gain. |
| Window and sampler | Cover one and multiple accumulation rounds, clipped windows, repeated indices, epoch tails and a 3+2 window. |
| Repacking | Preserve tokens, shifted labels and attention boundaries. Exercise the built-in packer and collator and indexed text records. |
| Prefetch and restore | Verify copy events and resource lifetime, reuse across epochs, recovery after partial delivery and explicit close. |
| Communication and API | Verify encode/decode, Reader-to-Constructor routing, both metadata modes and model-peer batch equality across Gloo and HCCL. |
| Logging and external path | Check disabled-by-default logging, report boundaries, hook scheduling and the external source contract. |

[Original self-test matrix](https://github.com/user-attachments/assets/8178b030-562d-4876-9f65-f6ea3c83a605)

Acceptance compares numerical results with the original packing and measures step time on the actual Qwen3 data mix. Report long-sequence performance with the selected window and active parallel dimensions. Repository checks live in [distributed-data unit tests](../../../tests/ut/distributed_data) and [distributed tests](../../../tests/torch/distributed_data). See the [planner](../../../hyper_parallel/data/distributed/planner.py), [balancing policy](../../../hyper_parallel/data/distributed/balancing_algorithm.py) and [cost model](../../../hyper_parallel/data/distributed/cost_model.py) for the implementation.
