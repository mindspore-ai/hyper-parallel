# Router Load Balancing

Sequence-wise auxiliary loss balances expert selection within each logical sample. Modality-aware
correction bias adjusts selection from observed text and image loads. The two training controls
can be enabled independently in text and vision-language recipes.
[Source RFC #1162](https://github.com/mindspore-ai/hyper-parallel/issues/1162) · [Implementation PR #1067](https://github.com/mindspore-ai/hyper-parallel/pull/1067) · [GitCode !1717](https://gitcode.com/mindspore/hyper-parallel/merge_requests/1717)

## Sequence-wise auxiliary loss

For learned routing, compute selection frequencies from `TopK(scores)` on the raw, bias-free
scores. Let `E` be the expert count, `K` the number of selections per token, and `T_b` the number
of valid tokens in sample `b`. Compute the unweighted loss in FP32.

```text
p[t,i] = scores[t,i] / sum_j scores[t,j]
f[b,i] = valid selections of expert i in sample b / (K × T_b)
P[b,i] = mean of p[t,i] over valid tokens t in sample b
L_seq  = mean over nonempty b of (E × sum_i(f[b,i] × P[b,i]))
```

```mermaid
flowchart TD
    IDS["Top-k selections from raw scores"] --> FREQ["Per-sample selection frequency f"]
    RAW["Raw scores over all experts"] --> PROB["Normalize per token and average per sample to get P"]
    FREQ --> LOSS["E × sum of f × P per sample"]
    PROB --> LOSS
    LOSS --> MEAN["Average over nonempty samples"]
```

![Equations for the sequence balance loss, scaled expert selection frequency, and mean normalized expert score](https://github.com/user-attachments/assets/f9e3bbf1-4ea0-4fb4-9943-65ea4409fb14)

The original figure calls the expert count `N` and folds it into the selection frequency. Its
`α` scales the auxiliary gradient.
[Original balance-loss formula figure](https://github.com/user-attachments/assets/f9e3bbf1-4ea0-4fb4-9943-65ea4409fb14)

- Use the batch axis for ordinary `[B,S,H]` inputs and `cu_seq_lens` for packed inputs. Pass logical
  `sequence_ids`, the total `num_sequences`, and the optional valid-token `token_mask` to the router.
  Globally empty or fully masked inputs return differentiable zero.
- Weight samples equally within each microbatch. Inject the coefficient-weighted gradient through the
  routing weights using the same token, microstep, and parallel scaling as the main loss.
  `last_aux_loss` is the detached, unweighted observation.
  [Shared loss and gradient injection](../../../hyper_parallel/components/losses/aux_loss.py) · [Trainer scaling](../../../hyper_parallel/trainer/base.py)

## Modality-aware correction bias

Dispatch uses `TopK(scores + bias[modality])`. Gather weights from the raw scores and apply the
model's selection normalization and scaling. For each expert `i` and each modality `m` present
in the completed step, update the bias outside the optimizer.

```text
bias[m,i] += rate × sign(mean(load[m]) − load[m,i])
```

```mermaid
flowchart TD
    SCORES["Raw router scores"] --> ADD["Add the text or image bias"]
    ADD --> TOPK["Actual top-k dispatch IDs"]
    TOPK --> WEIGHTS["Gather and normalize selected raw scores"]
    SCORES --> WEIGHTS
    TOPK --> COUNTS["Backward counts valid dispatch IDs by modality"]
    COUNTS --> REDUCE["After all optimizers step, reduce accumulated counts"]
    REDUCE --> UPDATE["Update the bias of each present modality"]
    UPDATE --> CLEAR["Clear step counts"]
```

Backward accumulates `int64` counts across microbatches, so activation replay counts each consumed
dispatch once. The Trainer reduces those counts, updates after all optimizers finish, and clears
them. Custom loops call `MoEMonitorCallback.on_step_end()` once at the same boundary. An absent
modality keeps its bias. On resume, load the checkpoint's `bias` and, for multimodal routers,
`bias_vl`, and initialize transient counts to zero.
[Model router](../../../hyper_parallel/models/deepseek_v41/modeling_deepseek_v41.py) · [Modality update](../../../hyper_parallel/models/deepseek_v41/adapter/aux_loss.py) · [MoE callback](../../../hyper_parallel/trainer/callbacks/moe_monitor_callback.py)

## Statistics across parallel ranks

| Statistic | Reduction domain |
| --- | --- |
| Sequence counts and score sums | Context parallel (CP) and any tensor parallel (TP) axes that partition tokens of the same sample. Reduce score sums differentiably. |
| Step-end modality load | The data parallel (DP) axes plus the actual token-partition axes. Apply the reduced updates in the bias's DTensor placement. |

Slice sample IDs, the validity mask, and the image mask with the local tokens. Count each statistics
axis once, including when the EP dispatch group overlaps it. Empty ranks contribute zero
statistics and participate in the same reductions. Expert execution and fused replacements retain
these routing and lifecycle contracts.
[EP metadata and statistics](../../../hyper_parallel/models/deepseek_v41/adapter/distributed/moe_engram_expert_parallel.py) · [Bias utilities](../../../hyper_parallel/components/modules/moe/moe_utils.py) · [Gate family](../../../hyper_parallel/components/modules/moe/router.py) · [MegaMoE expert execution](megamoe-expert-execution.md)

## Configuration

At archive baseline `e1b3c06c`, the text and vision-language recipes set the following values.

```yaml
model:
  moe_aux_loss_coeff: 0.0001
  moe_router_bias_update_rate: 0.001
```

The builder defaults both options to zero and accepts finite, nonnegative values. Zero disables
the corresponding training update. Dispatch still uses any restored correction bias at zero
update rate. The builder maps the options to `router_aux_loss_coef` and `router_bias_update_rate`
on the model config. The original RFC builder used `router_aux_loss_coeff` and
`router_bias_update_rate` with the recipe values as defaults.
[Current builder](../../../hyper_parallel/models/deepseek_v41/adapter/validation/cropped_model.py) · [Original builder](https://github.com/mindspore-ai/hyper-parallel/blob/b4b9d81ab60088b7683a50fef75ac5330c5a8608/hyper_parallel/models/deepseek_v41/adapter/validation/cropped_model.py) · [Text recipe](../../../examples/training_demo/deepseek_v41/train_deepseek_v41_online.yaml) · [VLM recipe](../../../examples/training_demo/deepseek_v41/train_deepseek_v41_vlm_online.yaml)

## Validation and hardware acceptance

PR #1067 reported **137 targeted CPU tests and 86 subtests** passing. Its two-process CPU/Gloo
test passed on both ranks, covering cross-rank sums, an empty rank, and sharded bias updates.
The nonzero-bias regression checked that auxiliary values and gradients match the raw-score
reference while the actual dispatch loads reflect the bias.
[PR validation](https://github.com/mindspore-ai/hyper-parallel/pull/1067) · [Router regression](../../../tests/ut/auto_models/models/deepseek_v41/test_deepseek_v41_router_balance.py) · [Cross-rank test](../../../tests/torch/expert_parallel/test_router_aux_loss.py)

The RFC leaves full CP×TP×EP×FSDP training, NPU grouped GEMM, and joint-graph auxiliary gradients
for hardware acceptance. That acceptance includes checking the separate FSDP16 + EP16
meta-embedding initialization dependency. Compare step time, throughput, and peak memory with
both controls off, each enabled alone, and both enabled, using a fixed workload and layout.
