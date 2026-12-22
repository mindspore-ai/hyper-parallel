# Distributed Dataset Load Balancing

Source [HyperParallel RFC #1155](https://github.com/mindspore-ai/hyper-parallel/issues/1155). The RFC documents native Trainer balancing and a separate external-step input path.

## Motivation and goals

Multimodal training combines text, image and video inputs whose costs differ even at the same physical token count. Attention work also depends on the lengths of the documents inside a pack. Synchronous data-parallel (DP) training waits for the slowest rank in each micro-batch round. Uneven work leaves some devices idle while others determine step time, and larger jobs make this imbalance more consequential.

The loader reorders samples and complete packs within a window of micro-batches to reduce the sum of the slowest-rank costs. It can prepare the next window while training uses the current one. The optimizer's sample set and accumulation boundaries are preserved.

## Architecture

The native `BatchSampler` shuffles and partitions indices across DP ranks. It fixes the sample
set for each optimizer step. The planner uses metadata to assign samples to ranks. The data
path then delivers the payloads for each assignment.

```mermaid
flowchart TD
    Sampler["BatchSampler<br/>window"] --> Online["Online reader<br/>Cache samples"]
    Sampler --> Offline["Offline reader<br/>Index metadata"]
    Online --> Plan["Plan across<br/>DP ranks"]
    Offline --> Plan
    Plan -->|Online| Route["Route cached<br/>samples"]
    Plan -->|Offline| Read["Read assigned<br/>indices"]
    Route --> Pack["Pack and collate<br/>in plan order"]
    Read --> Pack
    Pack --> Stage["Stage on device"]
    Stage --> Deliver["Broadcast and<br/>train"]
```

In online mode, the reader can split a record into independent samples. A `SampleKey`
identifies each occurrence, even if the same dataset index appears twice. In offline mode,
the metadata array follows dataset index order. Each constructor reads its assigned indices
directly, which avoids exchanging payloads.

An `ExternalStepSource` supplies complete local steps through a separate pure-DP path.
It balances within node-local groups and returns a complete collated step. The native path
above returns one micro-batch at a time.

[Original architecture figure](https://github.com/user-attachments/assets/66408868-b05a-4e50-bcf9-61646854add6)

## Native planning and delivery

The producer plans a new window when the queue of round plans is empty.
It takes up to `balance_window_size` rounds without crossing an optimizer-step or epoch
boundary. With ten accumulation rounds and a window size of three, the windows contain
3, 3, 3 and 1 rounds. All ranks must supply the same number of complete rounds. If every
reader is exhausted, delivery ends. Uneven exhaustion or an incomplete round is an error.

```mermaid
flowchart TD
    Window["Freeze window"] --> Gather["Gather sample<br/>metadata"]
    Gather --> Cost["Score samples"]
    Cost --> Assign["Pack and<br/>schedule"]
    Assign --> Compare["Validate and<br/>score plans"]
    Compare --> Gain{"Gain above<br/>threshold?"}
    Gain -->|Yes| Candidate["Use new plan"]
    Gain -->|No| Original["Keep original"]
    Candidate --> Queue["Queue one plan<br/>per round"]
    Original --> Queue
    Queue --> Pop["Pop next plan"]
```

[Original window-planning figure](https://github.com/user-attachments/assets/fb5feab9-f1a8-4377-90c1-007edd9e3cfa)

The default makespan objective sums the maximum rank cost in each round.
The planner compares the new layout with the original bins over the entire window.
It accepts the candidate only when `(original_cost - new_cost) / original_cost` exceeds
`min_balance_gain`. A zero baseline gives zero gain. A tie keeps the original bins.

Feasible longest-processing-time placement assigns heavier samples first to bins with
enough capacity. It can repair placements or reschedule whole packs. Each selected sample
occurrence must appear exactly once. For causal attention, the native text repacker can
score each independent document by its squared length and account for new padding.

The constructor packs and collates samples in plan order. The host can prepare the next
window while the current one trains. Device prefetch keeps pinned source buffers alive
until the copy completes. The training stream waits for that event before use, and the
current batch is broadcast to model-parallel peers at consumption.

[Original payload and delivery figure](https://github.com/user-attachments/assets/e0a18c04-40b7-41f6-9f23-9bf46aa114cd)

Prefetch can advance the [reader's private cursor](../../../hyper_parallel/data/distributed/native_source.py).
The [loader](../../../hyper_parallel/data/distributed/api.py) exposes a resumable checkpoint
only at a completed optimizer-step boundary. Preparing a future window never marks it as consumed.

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
