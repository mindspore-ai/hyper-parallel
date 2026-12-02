# Trainer Metrics Monitoring

Source [HyperParallel issue #1174](https://github.com/mindspore-ai/hyper-parallel/issues/1174), a follow-up to the training-debugging gap analysis in [issue #210](https://github.com/mindspore-ai/hyper-parallel/issues/210). The source was refreshed on November 2, 2026. Its metric definitions below describe the proposed acceptance contract.

## Background and goals

The Trainer already reports some loss, gradient norm and throughput values. Operators also need to locate a convergence failure by step, micro-batch, rank, pipeline stage or parameter. They need to know whether an expert route is skewed, a data feed is stalled or malformed, or Muon's Newton–Schulz iteration has produced an anomalous matrix. First-step sample summaries and input checks diagnose issues that prevent meaningful training. Model FLOPs utilization (MFU) helps identify inefficient runs. Terminal logs, TensorBoard and remote sinks should consume the same metric values.

## Accounting rules

- The scope is the Trainer under `hyper_parallel/trainer`. A capability in an underlying component does not imply that the Trainer collects or emits it.
- A global metric specifies the DP, CP, TP, PP or EP group used to aggregate it and the reduction operation. A local metric specifies the originating rank before its metric is aggregated. Give local and global values separate names.
- Define the loss denominator, including its DP/CP token normalization, and state whether auxiliary MoE loss, MTP loss or indexer loss is included.
- Distinguish valid tokens, padding, ignored labels and the physical tokens in a pack. Treat logical samples as a separate quantity and count a sample once across CP replicas.
- Use implementation-defined configuration keys. Mark a metric as unavailable when the runtime cannot measure it.

## Training and numerical stability

| Metric | Meaning and collection contract | Diagnostic use |
| --- | --- | --- |
| Step or global loss | Use the Trainer's reduced, token-normalized loss for the optimizer step and include named loss terms where applicable. Reuse its denominator and existing computation. | Convergence, regression and spike tracking. |
| Local or micro-batch loss | Read the rank's local step loss or raw micro-batch loss at the micro-step boundary. Sample selected ranks or at low frequency to avoid communication per micro-batch. | Bad samples, unexpected gradient accumulation and divergence between PP stages. |
| Local gradient norm | Inspect gradients after the training path's prescribed reductions and before the optimizer update. The norm is local before any further norm aggregation. Allow a parameter-name filter and specify whether expert parameters are included. | Rank-specific anomalies, exploding gradients or vanished gradients in a layer. |
| Global gradient norm | Reuse the norm used for gradient clipping. Declare the DP, TP, PP or other reduction domain as applicable. | Clipping threshold selection and reduction correctness. |
| Muon Newton–Schulz norm | Sample the iteration output before its temporary storage is overwritten. Optional pre-iteration and relative-change measurements use the same norm convention. Configure cadence, norm type and aggregation. | Numerical divergence and comparisons across precision and parallel configurations. |
| Loss and norm alarms | Detect NaN, Inf and configured threshold violations for loss, local/global gradient norms and the Newton–Schulz norm. Coordinate the configured action across participants. | Report or stop before invalid values propagate to weights. |

## Expert-parallel load

| Metric | Contract |
| --- | --- |
| Expert load | Use the effective token assignments observed at dispatch, by MoE layer and expert. Define how padding and capacity drops are treated. Preserve a histogram and the layer or global aggregation when supported. |
| Maximum load violation | Compute `max(expert_load) / mean(expert_load) - 1` from the same histogram. Define the empty-expert and empty-batch behavior so an empty load does not generate NaN. Keep EP and DP aggregation consistent across steps. |
| Dropped tokens | Report a count or rate only when the router exposes capacity drops. Keep routing behavior independent of metric collection. |

The load histogram distinguishes hot and cold experts, helps tune routing bias and indicates capacity pressure. Collection cadence controls communication and log volume.

## Data quality and pipeline behavior

| Metric or check | Collection and interpretation |
| --- | --- |
| Consumed samples | Count global logical samples after deduplicating CP replicas. Resume from counters consistent with the data-loader cursor. |
| Step and consumed tokens | Use the data loader's count when available. Document a fallback for each supported batch representation. Track valid, padding, ignored and packed tokens with explicit definitions. |
| Token frequency and repetition | Sample the effective token set. Record Top-N IDs and shares, unique-token fraction, maximum single-ID share and adjacent repetition rate. Allow rank, cadence and token-ID range controls. Treat special tokens separately and exclude padding and ignored positions by default. |
| Length distribution | Report minimum, maximum, mean and sampled or bucketed distributions of input, target and valid-token lengths. Avoid retaining large tensors every step. |
| Packing | Report packed sample count, document boundaries, maximum documents in a sequence and truncation/padding fractions. Require explicit packing metadata to distinguish original document boundaries. |
| Data latency | Measure batch acquisition, preprocessing/collation, host-to-device copy and wait separately. Preserve normal asynchronous behavior while timing. |
| Input validation | Check empty sequences, out-of-range token IDs, inconsistent labels and masks, batches with all labels ignored, extreme lengths and truncation. Fail promptly or warn as configured. Include rank, micro-batch, index and field in the diagnostic. |
| First-step rendering | With explicit configuration, record a limited, truncated and optionally redacted summary of real model input. Include prompt, response, label boundaries and mask summary on rank 0 or selected ranks. |

Top-N token counts and CSV export can follow the precedent cited in the RFC, with totals and repetition rates computed from the same sample. Debug output should avoid logging full sensitive examples.

## Performance and memory

MFU is an estimate. In the RFC's simplified formulation, multiply model FLOPs per token by global tokens per second and divide by device count times peak FLOPs per device. Publish raw and valid throughput alongside the estimate and identify the model and device assumptions. If a trusted model FLOP rate or device peak is unavailable, mark MFU unavailable. Full profiling is tracked separately.

Sample current and peak device allocated and reserved memory through the Trainer's device runtime where the backend exposes it. The design calls for a documented sample interval, optional peak reset, threshold alarms and deliberate cross-rank aggregation. Reduce selected ranks' min, max or spread when needed. CPU and unsupported runtimes may omit device metrics. Disabled or infrequent sampling is important for keeping additional synchronization low.

## Collection and output design

Collect each signal at its owner, then publish a shared optimizer-step record. Local sampling does not trigger global aggregation by default. A global metric should reuse the training path's existing result where possible. Per-sink formatting must preserve value, name, unit and scope. Support cadence, rank and parameter/layer filtering and sink selection. Attach step, rank, PP stage, micro-batch and parameter or layer when those identifiers are needed to locate an anomaly.

```mermaid
flowchart TD
    Data["Loader, batch metadata and input validation"] --> Collect["Optimizer-step metric record"]
    Loss["Micro-batch and normalized step loss"] --> Collect
    Optim["Clipping norm and Muon iteration output"] --> Collect
    Router["Expert dispatch histogram"] --> Collect
    Device["Throughput and device memory"] --> Collect
    Collect --> Scope["Record name, unit, scope and sampling context"]
    Scope --> Terminal["Terminal log"]
    Scope --> Board["TensorBoard sink"]
    Scope --> Remote["Remote sink"]
    Scope --> Policy{"Configured anomaly action?"}
    Policy -->|Yes| Coordinated["Coordinate warning or stop across ranks"]
```

The [environment meter](../../../hyper_parallel/trainer/callbacks/environ_meter_callback.py) currently publishes shared training and environment dictionaries, including selected loss, token, throughput and peak-memory metrics. Its optional TFLOP estimate is distinct from the proposed MFU ratio. The [logging callback](../../../hyper_parallel/trainer/callbacks/logging_callback.py) consumes the shared metrics, and the [MoE callback](../../../hyper_parallel/trainer/callbacks/moe_monitor_callback.py) handles the existing router integration. The remaining contract depends on feature-specific implementation. Full profiling, memory attribution, checkpoint orchestration and Trainer platform work are outside this design. Weight norms, optimizer moments and detailed attention statistics are follow-ups.

## Acceptance

| Area | Acceptance check |
| --- | --- |
| Loss and gradients | Independently reproduce formulas, denominators and reduction scopes on one device and DP, TP, PP, FSDP and hybrid configurations. Exercise local rank, stage and micro-batch identification. |
| Muon | Record the post-iteration norm and detect injected nonfinite values before they reach weights. |
| Expert loads | Compare per-layer counts and `max_vio` with an independent implementation for EP greater than one. Cover padding, explicit drops and empty experts. |
| Data | Reconcile consumed samples and tokens with the loader and its restored cursor. Recompute pack statistics and repetition measures and verify that a malformed batch is located. |
| First-step rendering | Check explicit enablement, one-time output, rank filtering and truncated or redacted content matching the actual input. |
| MFU | Recompute it independently from declared inputs and verify the unavailable case. |
| Sinks | Check identical metric values and consistent cadence and rank filtering wherever the metric is published. |
| Device memory | Check allocated and reserved values on one and multiple cards, peak reset, rank aggregation and threshold context. |
| Distributed and overhead | Compare the disabled path's collectives and synchronization with ordinary training. Exercise sampled collection and coordinated anomaly handling without deadlock. |

Current regression entry points include the [environment meter tests](../../../tests/ut/trainer/test_environ_meter_callback.py) and [terminal logging tests](../../../tests/ut/trainer/test_logging_callback.py).
