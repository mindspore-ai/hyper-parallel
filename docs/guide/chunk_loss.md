# Chunk Loss Usage and Qwen3-MoE Integration

**English** | [简体中文](chunk_loss.zh.md)

Chunk Loss reduces peak device memory during output projection and cross-entropy for language models with large vocabularies. It selects the current rank's
supervised hidden rows, then chunks LM Head computation, FP32 cross-entropy and first-order gradients without materializing the complete
`[batch, local_sequence, vocabulary]` logits.

The implementation has three layers:

- `components/losses/chunked_cross_entropy.py`: Model-independent chunked linear cross-entropy.
- `ChunkedCausalLMLoss` and Trainer wiring: Label handoff, local normalization, and model binding.
- `models/qwen3_moe/adapter/runtime/chunked_loss.py`: Qwen3-MoE-specific integration before the full LM Head.

## 1. Why Integration Must Happen Inside Model Forward

A normal causal-LM forward first executes:

```text
final hidden [B, S_local, H]
    -> lm_head
full logits [B, S_local, V]
    -> FP32 cross entropy
loss
```

Adding a loss only in `BaseTrainer.postforward()` is too late: the model has already materialized full logits and incurred the peak memory
usage. Deleting logits afterward cannot eliminate that peak. With Chunk Loss enabled, the Trainer first converts loss-only
labels into the model input protocol. The model-family adapter then obtains the final hidden states inside the root model's forward,
invokes the chunked loss directly, and skips the original full `lm_head(hidden_states)`.

The Qwen3-MoE adapter returns `ChunkedCausalLMOutput(logits=None)`. `ChunkedCausalLMLoss` checks
`logits is None` again, raising immediately if the model incorrectly returns to the full-logits path instead of silently degrading.

## 2. Inputs, Outputs, and Memory Complexity

The general interface is:

```python
from hyper_parallel.components.losses import chunked_cross_entropy

loss_sum = chunked_cross_entropy(
    hidden_states,
    targets,
    lm_head.weight,
    chunk_size=1024,
    ignore_index=-100,
)
```

| Parameter | Shape or type | Meaning |
| --- | --- | --- |
| `hidden_states` | `[B, S_local, H]`, floating | Final hidden states on the current rank |
| `targets` | `[B, S_local]`, `torch.long` | Target tokens already aligned with hidden states |
| `lm_head.weight` | `[V, H]`, floating | Full LM Head weights available for computation in the current root forward |
| `chunk_size` | positive `int` | Original sequence budget `C`; at most `B * C` selected rows per projection |
| `ignore_index` | `int` | Target value excluded from cross-entropy |

The interface returns a graph-connected FP32 scalar `loss_sum`. It does not normalize internally by DP, CP, micro-batch count, or token count.

The main output temporary in the ordinary path grows with `B * S_local * V`. Chunk Loss bounds this term to
`B * C * V`, while retaining the `dHidden [B, S_local, H]` required by upstream training and the accumulated
`dWeight [V, H]`:

| Item | Ordinary full logits | Chunk Loss |
| --- | --- | --- |
| Logits extent per computation | `[B, S_local, V]` | At most `[B * C, V]` |
| Main cross-entropy temporaries | `O(B * S_local * V)` | `O(B * C * V)` |
| Retained before outer backward | Full logits graph and required activations | `dHidden` and accumulated `dWeight` |
| Parameter/FSDP gradients | Required | Still required |

It addresses the sequence-length-dependent temporary peak at the large-vocabulary output stage. It does not eliminate model parameters, optimizer states,
FSDP all-gathered weights, or final parameter gradients.

## 3. Complete Forward and Backward Flow

Flatten aligned targets and build valid-row indices once per loss call. Reuse hidden states when every target
is valid; otherwise gather supervised rows before projection. For each chunk of at most `B * chunk_size` rows:

1. Project only selected hidden rows through the LM Head.
2. Convert logits to FP32 and compute summed CE.
3. Use `torch.func.grad_and_value` for the required first-order gradients.
4. Accumulate `dWeight` and scatter `dHidden` back to the original layout, leaving excluded rows zero.
5. Release chunk temporaries before processing the next chunk.

Fully ignored shards skip projection while returning connected zero loss and gradients for FSDP participation.
This is eager Torch: neither compilation nor Triton is required. Dynamic selection can synchronize the device once
per loss; it is not repeated for every chunk.

The custom autograd Function's outer backward does not regenerate logits. It multiplies the saved `dHidden` and
`dWeight` by the upstream scalar, returning them to the decoder graph and LM Head parameter respectively. This supports the Trainer's token
weighting and gradient accumulation without retaining a full logits graph.

Only inputs requiring gradients allocate accumulators. First-order gradients are supported; second-order gradients
are rejected. Accumulators retain the input/weight dtype and CE runs in FP32. Compaction changes chunk boundaries
and weight-gradient summation order, so low-precision comparisons should not require bitwise equality.

## 4. Trainer Configuration

Configure the loss explicitly at the `TrainerConfig` root:

```yaml
loss_fn:
  _target_: hyper_parallel.components.losses.ChunkedCausalLMLoss
  chunk_size: 1024
  ignore_index: -100
```

`BaseTrainer._build_loss()` constructs this module after model replacement, sharding, FSDP, loading, and dtype conversion, then invokes
its `bind_model(model, distributed_setup)`. The model adapter registry resolves the Qwen3-MoE provider
automatically; users do not need to patch forward manually in recipes.

For each micro-batch, the Trainer:

1. Receives separate `model_inputs` and `loss_inputs` from the get-batch runtime.
2. Calls `ChunkedCausalLMLoss.prepare_model_inputs()` to read pregenerated `shift_labels` and the loss mask from loss inputs.
3. Removes ordinary `labels` and `shift_labels` from model inputs to prevent Qwen's own eager loss computation.
4. Adds explicit `chunk_loss_*` arguments and calls the model.
5. Receives `loss_sum`, `valid_token_count`, optional MoE auxiliary loss, and `logits=None` from the Qwen adapter.
6. Computes the current rank's valid-token mean in the loss module.
7. Uses the existing `mean_global_loss()` for global token weighting across DP/CP and micro-batches.
8. Returns precomputed gradients to ordinary autograd and FSDP during backward.

Ordinary `ModelOutputLoss` also uses `prepare_model_inputs` to apply an independent `loss_mask` before model CE,
so its numerator agrees with Trainer token counting. It does not mutate the source batch or remove input tokens.
Custom losses implementing only `forward(model_output=..., labels=...)` keep their existing lifecycle.

The generic `chunked_cross_entropy` primitive allows custom `ignore_index` values. The Trainer's global token counting currently
uses the data layer's shared value `-100`, so `ChunkedCausalLMLoss` rejects other values during binding to keep local loss
and DP/CP token weighting statistics consistent.

## 5. Preshifted Label Contract

The default configuration requires `shift_labels`. This tensor already represents the next token predicted at each hidden-state position:

```text
hidden[:, 0:S, :] <-> shift_labels[:, 0:S]
```

Apply `loss_mask` to aligned targets before selecting hidden rows for projection. Unsupervised prompts remain
in the complete decoder computation. Shift targets globally before CP sharding to preserve boundary predictions.
With CP=1, `labels_are_shifted=false` explicitly permits raw labels and shifts their mask with them. CP>1 rejects
this local shift because the next-token target may belong to another rank.

## 6. Qwen3-MoE-Specific Behavior

The Qwen adapter activates only when inputs contain `chunk_loss_targets`. Ordinary inference and training without Chunk Loss still call
the original Qwen forward.

The Chunk Loss path:

1. Calls `model.model(...)` to obtain `last_hidden_state`.
2. Validates alignment between final hidden states and preshifted targets, and applies the loss mask.
3. Calls `chunked_cross_entropy` directly with `model.lm_head.weight`.
4. If `output_router_logits=true`, uses the framework token-choice helper with the same objective and coefficient.
   A 2D `router_attention_mask` excludes real padding; neither a 4D causal mask nor a supervision mask is suitable.
   Fully padded shards produce zero auxiliary loss and gradients;
5. Returns `ChunkedCausalLMOutput` with explicit `logits=None`.

The training path requires `use_cache=false`, `return_dict=true`, and `logits_to_keep=0`. The LM Head must currently be a
bias-free `torch.nn.Linear`. Adapter binding is idempotent, and calls without Chunk Loss arguments fall back to the original forward.

## 7. FSDP, CP, EP, and Current Limitations

The initial version supports ordinary DP/FSDP, CP, and EP combinations with TP=1, PP=1, and loss parallel disabled. These unsupported boundaries fail fast before the first
forward:

- TP>1: Vocabulary or hidden-dimension sharding requires distributed softmax/cross-entropy; a local shard cannot be treated as full weights.
- PP>1 without a model-owned pipeline partition: the final-stage loss protocol is unavailable.
- Loss parallel: This would duplicate the logits/softmax layout definition of the current full-vocabulary Chunk Loss.

The FSDP root forward covers the Qwen decoder and LM Head. Chunk Loss uses the unsharded
`lm_head.weight` before that forward returns. Its `dWeight` is still passed as the Parameter's gradient to the existing FSDP
reduce-scatter/reshard path, without copying parameters or bypassing FSDP gradient management.

LM Heads with bias, LoRA/DoRA/QLoRA, or custom projection semantics are not yet supported. Graph capture under
`torch.compile(fullgraph=true)` is also not guaranteed.

## 8. Tuning

Smaller `chunk_size` values reduce peak chunk-level logits memory but increase LM Head calls, cross-entropy calls, and Python scheduling overhead. Larger values
are generally faster but require more peak memory. Start at 1024, then tune using vocabulary size, local sequence length, and measurements on the target device.

## 9. Padding and SFT Execution Scope

`token_mask[B, S]` marks real input tokens, including unsupervised prompts. Packing, padding, CP slicing,
TP broadcast and monitoring preserve this field. Pre-padded external providers must supply it or a matching
tokenizer attention mask; ignored labels and EOS/pad IDs cannot identify padding reliably.
`loss_mask` and aligned targets separately determine which rows need LM-head projection.

The public `MoE(..., valid_token_mask=...)` compacts routed and shared expert inputs and restores output positions.
Its existing `token_mask` remains statistics-only. Model adapters must wire the new argument explicitly; replacing
an HF experts child alone does not enable skipping. V4.1 runtime supplies router validity for statistics/auxiliary
loss, while retaining DSA compression/indexer alignment blocks.

With CP=1, `PackedAttentionRuntime` builds `packed_token_selection` once per batch. NPU FA and the general attention
operator reuse its device indices and host lengths, omitting empty documents. Interior holes can be removed for
ordinary causal attention, but are rejected with sliding windows because removing them changes distances.
CP>1 keeps the physical layout until selections account for exchanged Q/K ownership.

[ms-swift](https://github.com/modelscope/ms-swift/blob/21a259877460dd0c967dcf6f52eed81e33d4359c/swift/trainers/mixin.py#L1323)
selects supervised positions through `logits_to_keep` in its supported single-sample path and trims a suffix in
other branches. [CCE](https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/utils.py)
also constructs valid-row indices. HyperParallel retains eager Torch and exact exclusion of ignored rows,
without importing CUDA/Triton kernels or approximate gradient filtering.

A local measurement on 2026-12-08 used one Ascend 910B3, BF16, `B=1, S=8192, H=5120, V=151936`, and
`chunk_size=1024`. Each path had one warm-up and three synchronized forward/backward measurements; medians follow.
Hidden states and targets were synthetic; supervised positions were randomly scattered. These times cover only the LM Head and loss, excluding the decoder/communication.

| Supervised rows | Previous eager chunk loss | Selected rows | Local speedup |
| --- | --- | --- | --- |
| 8192 / 100% | 258.83 ms | 259.07 ms | 1.00× |
| 2048 / 25% | 259.24 ms | 72.52 ms | 3.57× |
| 819 / about 10% | 259.44 ms | 37.12 ms | 6.99× |
| 0 | 259.16 ms | 9.47 ms | 27.36× |

Gradient initialization/replay remains even with no supervised rows. End-to-end speedup depends on the original
loss share, CP target imbalance and FSDP communication. Next validation should use a real SFT recipe before
extending model-specific MoE wiring, CP packed unpadding and selection before QKV projection.
