# Chunk Loss Usage and Qwen3-MoE Integration

**English** | [简体中文](chunk_loss.zh.md)

Chunk Loss reduces peak device memory during output projection and cross-entropy for language models with large vocabularies. It processes the current rank's
local sequence dimension in chunks for LM Head computation, FP32 cross-entropy, and first-order gradients, without ever materializing the complete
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
| `chunk_size` | positive `int` | Per-example limit `C`, up to `B * C` projected rows per chunk |
| `ignore_index` | `int` | Target value excluded from cross-entropy |
| `skip_ignored_tokens` | `bool`, default `True` | Skip ignored rows before the LM head in compatible eager calls |
| `fp32_accum` | `bool`, default `False` | Sum BF16/FP16 LM head weight gradients across chunks in FP32 |

The interface returns a graph-connected FP32 scalar `loss_sum`. It does not normalize internally by DP, CP, micro-batch count, or token count.

The main output temporary in the ordinary path grows with `B * S_local * V`. Chunk Loss bounds this term to
`B * C * V`, while retaining the `dHidden [B, S_local, H]` required by upstream training and the accumulated
`dWeight [V, H]`:

| Item | Ordinary full logits | Chunk Loss |
| --- | --- | --- |
| Logits extent per computation | `[B, S_local, V]` | At most `B * C * V` elements |
| Main cross-entropy temporaries | `O(B * S_local * V)` | `O(B * C * V)` |
| Retained before outer backward | Full logits graph and required activations | `dHidden` and accumulated `dWeight` |
| Parameter/FSDP gradients | Required | Still required |

It addresses the sequence-length-dependent temporary peak at the large-vocabulary output stage. It does not eliminate model parameters, optimizer states,
FSDP all-gathered weights, or final parameter gradients.

## 3. Complete Forward and Backward Flow

By default, eager Chunk Loss checks the aligned targets once per call. Fully supervised batches keep the
original sequence slices. When targets include `ignore_index`, the loss gathers supervised rows in order
and projects at most `B * chunk_size` rows at a time. Prompt tokens remain in the decoder context and can
receive gradients through attention from later tokens.

1. Project the current rows through the LM head and compute summed cross-entropy on FP32 logits.
2. For compatible single-example inputs, differentiate at the logits and compute `dHidden = dZ @ weight`
   and `dWeight = dZ.T @ hidden` as needed. The first contiguous weight gradient can serve as the accumulator.
   Batched inputs, tensor subclasses with custom dispatch, and autocast that changes the projection
   dtype use native linear backward to preserve dispatch and gradient dtypes. When the first
   native weight gradient is column-major and the accumulator is compatible, accumulate in storage
   order and restore the weight layout once.
3. Restore hidden gradients to their original positions. Ignored rows receive zero direct gradient from the head.
   Accumulate weight gradients in the weight dtype by default. Frozen inputs need no gradient buffers.
4. The outer backward applies the upstream scalar before converting the accumulated gradient to the weight dtype.
   Scaling large contiguous FP32 accumulators and large contiguous BF16 gradients on NPU uses tiles to bound
   temporary memory. This supports first-order gradients without recomputing logits.

When all local targets are ignored, eager compaction skips projection and returns connected zero gradients
for trainable inputs so FSDP can still reduce gradients. Selection can synchronize the device once per call.
Compaction can change chunk boundaries and low-precision rounding. For partially masked batches with
multiple examples and non-contiguous weights, keep the original sequence slices to preserve the native
reduction order. Tracing and compilation also use the original slices with `ignore_index`.

## 4. Trainer Configuration

Configure the loss explicitly at the `TrainerConfig` root:

```yaml
loss_fn:
  _target_: hyper_parallel.components.losses.ChunkedCausalLMLoss
  chunk_size: 1024
  ignore_index: -100
  skip_ignored_tokens: true
  fp32_accum: false
```

Keep `skip_ignored_tokens: true` for SFT batches with many masked labels. Set it to `false` to avoid
the dynamic index lookup and preserve the original projection slices, even on fully masked ranks.
Cross-entropy still excludes ignored labels. The option affects only the output head and works
independently of `fp32_accum`.

Set `fp32_accum: true` to keep small contributions when many chunks update the same LM head weight.
For multiple chunks and trainable BF16/FP16 weights, the private accumulator takes `4 * V * H` bytes instead of
`2 * V * H`. A frozen head or a call projecting at most one chunk needs no promotion. This option does not change
the projection inputs, FP32 cross-entropy, hidden gradients, token normalization, or FSDP reduction dtype.

For compatible single-example BF16 inputs on NPU, eager execution uses tiled `addmm_` into a contiguous FP32
accumulator. Other paths add each projection's weight gradient to the FP32 buffer. Those partial gradients
can already have rounded to the weight dtype, so the two paths need not produce identical values.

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

Ordinary `ModelOutputLoss` and custom losses implementing only `forward(model_output=..., labels=...)` are unaffected.
`bind_model` and `prepare_model_inputs` are optional lifecycle interfaces used only by model-integrated losses.

The generic `chunked_cross_entropy` primitive allows custom `ignore_index` values. The Trainer's global token counting currently
uses the data layer's shared value `-100`, so `ChunkedCausalLMLoss` rejects other values during binding to keep local loss
and DP/CP token weighting statistics consistent.

## 5. Preshifted Label Contract

The default configuration uses `shift_labels`. Each hidden state predicts the next token.

```text
hidden[:, 0:S, :] <-> shift_labels[:, 0:S]
```

The model adapter applies `loss_mask` by setting unsupervised targets to `ignore_index` before Chunk Loss.
With CP, shift targets before sharding so predictions at rank boundaries keep the correct targets.
At CP=1, `labels_are_shifted=False` lets the loss align raw labels and masks when `shift_labels` is absent.

## 6. Qwen3-MoE-Specific Behavior

The Qwen adapter activates only when inputs contain `chunk_loss_targets`. Ordinary inference and training without Chunk Loss still call
the original Qwen forward.

The Chunk Loss path:

1. Calls `model.model(...)` to obtain `last_hidden_state`.
2. Validates alignment between final hidden states and preshifted targets, and applies the loss mask.
3. Calls `chunked_cross_entropy` directly with `model.lm_head.weight`.
4. If `output_router_logits=true`, reuses Transformers' load-balancing loss and retains the original
   `router_aux_loss_coef`;
5. Returns `ChunkedCausalLMOutput` with explicit `logits=None`.

The training path requires `use_cache=false`, `return_dict=true`, and `logits_to_keep=0`. The LM Head must currently be a
bias-free `torch.nn.Linear`. Adapter binding is idempotent, and calls without Chunk Loss arguments fall back to the original forward.

## 7. FSDP, CP, EP, and Current Limitations

The initial version supports ordinary DP/FSDP, CP, and EP combinations with TP=1, PP=1, and loss parallel disabled. These unsupported boundaries fail fast before the first
forward:

- TP>1: Vocabulary or hidden-dimension sharding requires distributed softmax/cross-entropy; a local shard cannot be treated as full weights.
- PP>1: Final-stage loss inputs, token normalization, and stage output protocols are not yet integrated.
- Loss parallel: This would duplicate the logits/softmax layout definition of the current full-vocabulary Chunk Loss.

The FSDP root forward covers the Qwen decoder and LM Head. Chunk Loss uses the unsharded
`lm_head.weight` before that forward returns. Its `dWeight` is still passed as the Parameter's gradient to the existing FSDP
reduce-scatter/reshard path, without copying parameters or bypassing FSDP gradient management.

LM Heads with bias, LoRA/DoRA/QLoRA, or custom projection semantics are not yet supported. Graph capture under
`torch.compile(fullgraph=true)` is also not guaranteed.

## 8. Tuning

Smaller `chunk_size` values reduce peak chunk-level logits memory but increase LM Head calls, cross-entropy calls, and Python scheduling overhead. Larger values
are generally faster but require more peak memory. Start at 1024, then tune using vocabulary size, local sequence length, and measurements on the target device.
