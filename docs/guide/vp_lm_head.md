# Vocabulary parallel output head with a TP1 backbone

Use this eager training path when different ranks finish the decoder with **different tokens** and
the output weight is too large to unshard in full. Each vocabulary owner computes a local projection
for every supervised token in its group. The backbone keeps its existing DP and CP layout.

## Configure training

Merge this fragment into a four-rank local Qwen3 recipe with untied embeddings and pre-shifted labels.
Use the local HyperParallel model implementation. The same head is available on DeepSeek V4.1 with
DSpark disabled. Keep the usual model, data, optimizer and scheduler settings.

```yaml
accelerator:
  tp_size: 1
  pp_size: 1
  vp_size: 2
  vp_lm_head: native
  loss_parallel: false

fsdp_config:
  dp_shard_size: 4
  vdp_shard_size: 2
  reshard_after_forward: true
  mix_precision:
    param_dtype: bfloat16
    reduce_dtype: float32

training:
  loss_aggregation: token_weighted

loss_fn:
  _target_: hyper_parallel.components.losses.ChunkedCausalLMLoss
  labels_are_shifted: true
  chunk_size: 1024
```

Omit `vp_lm_head` to preserve the existing head. Configuring Engram with `vp_size` alone leaves
the output head unchanged. An enabled head shares the job's VP degree with any Engram tables.
The stage size and output vocabulary must both be divisible by `vp_size`. The number of ranks
per vocabulary owner must be divisible by `vdp_shard_size`.

| Value | Local projection | Saved projection |
| --- | --- | --- |
| `native` | Chunked matrix multiplication with FP32 normalization | Recompute |
| `ascendc` | BF16 Ascend C CCE on 910B | Recompute |
| `ascendc_full` | BF16 Ascend C CCE on 910B | BF16 local tiles |

The native backend requires no kernel extension. Both Ascend C modes need a separately installed
`ascendc_cce` build with the local vocabulary dispatcher operators `_vocab_forward` and `cce_grad`
and FP32 dX accumulator support. Install the extension wheel built for the active CANN,
PyTorch and torch-npu environment. An explicit accelerated selection fails if unavailable.

Use aligned int64 labels and exclude unsupervised positions with `-100` or the loss mask.
With CP, shift labels globally before splitting the sequence. This head provides first-order
training gradients and returns a local loss sum and token count. Inference logits, tied input
and output weights, DSpark, joint graph compilation and TP or PP greater than one are unsupported.

## Communication and memory

With the four-rank example, ranks 0 and 1 handle different vocabulary rows. They gather hidden
states and labels, reduce row maxima and then reduce the rescaled exponential sums and target
scores. Each returns only its own sources' losses. The backward sums dX across vocabulary shards
and returns the corresponding tokens to each source. Equal lengths use AllGather and ReduceScatter.
Unequal lengths use variable-size AllToAll in both directions, including ranks with no labels.

Ranks 0 and 2 handle **the same vocabulary range**. Their nested FSDP unit gathers only half the
vocabulary for computation and reduce-scatters the corresponding dW. Setting `vdp_shard_size: 1`
replicates each range and requires replica gradient synchronization. Avoid averaging the loss or
dW again over VP. The Trainer already accounts for the global token count.

For P peers with T supervised tokens each, the effective local projection is
`[P*T, H] @ [H, V/P]`. The unfolded weight shrinks by P. The full projection cache still holds
roughly `T*V` elements per rank before tile padding. The implementation retains compact inputs
until backward and accumulates multiple dW windows in FP32. Native uses `chunk_size` as an
aggregate row limit (at least one row per source) with a separate FP32 score budget. Ascend C
balances row windows against a 256 MiB FP32 dX budget and targets 256-row tiles. This bounds
one dX buffer only. Additional buffers can be live during communication overlap.

Benchmark whole steps with realistic supervised lengths. Compare the existing head, native VP
and the two CCE modes. Check the largest per-rank memory peak and slowest rank per step.
A smaller communication group can deliver less bandwidth even when it sends fewer bytes.
