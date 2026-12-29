# Ascend C Cut Cross Entropy (CCE)

This package builds the `ascendc_cce` backend for HyperParallel on Ascend 910B.
It supports local contiguous BF16 tensors, int64 labels,
summed FP32 loss and first-order backward. The default recomputes projection
tiles and retains no logits. Work buffers and output gradients still use memory.

Use a matching CANN toolkit and driver, PyTorch and torch-npu, Python development
headers, CMake 3.20 or later and a C++17 compiler. Source the toolkit's
`set_env.sh` in the build and training shells. From the HyperParallel checkout run

```bash
python -m pip install --no-build-isolation --no-deps ./extensions/ascendc_cce
python -c 'from ascendc_cce import cut_cross_entropy'
```

The standalone API takes hidden states, LM head weights and aligned labels in that order.

```python
from ascendc_cce import cut_cross_entropy

loss_sum = cut_cross_entropy(hidden_states, lm_head_weight, aligned_targets)
```

The previous function name `linear_cross_entropy` is an alias within this package.
For a checkout that used the earlier development wheel, install the renamed
extension and update direct imports. HyperParallel training YAML stays the same.

Use the same software versions on every rank. Rebuild after changing the PyTorch,
torch-npu or CANN ABI. An installation of HyperParallel alone leaves this extension
out. Select it explicitly in the training YAML.

```yaml
loss_fn:
  _target_: hyper_parallel.components.losses.ChunkedCausalLMLoss
ops:
  chunked_cross_entropy: ascendc
```

The standalone `cut_cross_entropy` function expects a complete vocabulary.
For a vocabulary-sharded output, enable the existing Trainer settings below
and use a bias-free column-parallel LM head. Rebuild the wheel on every rank.

```yaml
accelerator:
  tp_size: 2
  loss_parallel: true
  sequence_parallel: true
```

The Trainer passes the local weight after FSDP unsharding to the projection.
All TP ranks use the same global labels. HyperParallel merges the row maxima,
rescaled exponential sums and target scores across TP. It keeps dW local
to each vocabulary shard. With sequence parallelism, the loss gathers X and
reduce-scatters dX in windows of `chunk_size` local positions. For sparse
labels it packs supervised rows before the exchange. With multiple sources,
the largest supervised count sets the padded exchange size. When only one
sequence rank supplies supervised rows for the whole batch, the head uses
windowed broadcast of X and reduces FP32 dX to that rank without padding.
The kernel sees only valid rows. A batch with no valid targets allocates no projection cache.

Omitting `cce` selects recomputation. A byte allowance such as
`cce: {cache: 256MiB}` limits saved BF16 tiles per rank and invocation.
With `cce: {cache: full}` each rank stores its own padded vocabulary slice.
Use the rank-local V in the formulas below. With TP and ignored labels,
use one packed sequence containing all valid rows on this TP group.

Read `H` and `V` from the actual output weight `[V, H]`. An embedding table may
include extra rows beyond the tokenizer vocabulary. With no ignored labels the
default build charges `R = B * ceil(S / 256) * 256` physical rows. A bounded
cache saves whole vocabulary slabs of width `J` chosen internally. The saved
column count is `J * floor(min(V / 2, budget_bytes / (2 * R)) / J)`. A budget
smaller than a full slab retains nothing. Full caching rounds V up to 128.

## Supervise only the response

Set labels outside the supervised spans to `ignore_index` (default `-100`)
after aligning them to the hidden states. The operator uses the labels to
select rows, including disjoint spans across samples. Ignored rows contribute
zero loss and receive zero input gradients. This saves work in the output head
only. The model still needs the prompt to compute the response.

The default build can compact a local batch with at least 512 rows and
at least 256 ignored labels when H is below 65536. For rows wider than 8192
or not divisible by 16, compaction must reduce the physical tile count or
keep it unchanged while eliminating at least 512 rows from the gradient
computations. Widths not divisible by 16 also require a bounded aligned
stride. Other layouts use dense masked computation. No extra training
option is needed.

After compaction, compute `R` from the **total active count** across the
local batch. Round up to 256 rows. On a 20-group device, eight or more
tiles are rounded up to a multiple of four tiles. When every label is
ignored on the compact path, no projection cache is allocated.

## Full projection cache

To keep all logits for backward, set the following top-level keys.

```yaml
ops:
  chunked_cross_entropy: ascendc
cce:
  cache: full
```

Even a large byte budget retains at most half the vocabulary. Only `full`
retains every column. For the default build with no ignored labels, the
saved BF16 tensor takes `2 * R * ceil(V / 128) * 128` bytes per call.
With 4096 local tokens in one sequence and V = 163840 this is 1.25 GiB.
Both the forward allocation and the backward peak include this same tensor.

The projection multiplies BF16 inputs with FP32 accumulation and writes BF16
logits in every cache mode. The row maxima, exponential sums and loss use
FP32. Backward evaluates the softmax gradient in FP32 and rounds it to BF16
for the two matrix products. Each vocabulary slab owns disjoint dW rows and
reduces over all contributing tokens in FP32. The dX accumulator stays FP32
across slabs. Both gradients are written as BF16 before upstream scaling.
The kernel itself is local. For a standalone TP layout or sequence parallel
input, HyperParallel sums dX across TP in FP32 before rounding and scaling.
With replicated decoder outputs, the Trainer returns each rank's partial
dX to the existing decoder backward reduction. FSDP's reduction dtype
controls the subsequent parameter-gradient reduction over data ranks.
Choosing FP32 there cannot recover values rounded earlier in the operator.

For example, with B = 1, S = 4096, H = 2048 and V = 248320, a 256 MiB budget
stores 30720 columns (240 MiB). This skips about 12.4% of the backward
reprojection. Full caching takes 1940 MiB. The same budget covers a smaller
fraction at longer sequence lengths. Measure peak allocation over all live
microbatches before increasing it. Internal staging and slab selection need
no changes to the training configuration. Slab boundaries can affect BF16
gradient rounding.

The projection stays live through the CCE backward kernel. Autograd releases
its saved reference when the node finishes a normal backward pass. A retained
graph or a pending microbatch may keep a projection live during FSDP gradient
reduction. Measure the CCE backward and full training peaks on each rank
after warmup, using the intended reduction dtype and optimizer. An allocator
can keep released blocks reserved.

For long unaligned rows the backward kernel may pad the internal FP32 dX
row stride. This costs at most 255 extra floats per token in the default
build. W staging may occupy a future dW slab until all dX readers retire.
The returned gradients remain compact. Neither allocation counts against
the saved projection budget.

After installing the wheel, use an idle Ascend 910B to check backward staging,
ignored labels and cache modes. The reference test compares short sequences,
unaligned BF16 rows and weight windows with a full PyTorch projection and
cross entropy. From this directory run

```bash
python tests/check_backward_staging.py
python tests/check_compaction.py
python tests/check_masked_cache.py
python tests/check_projection_reference.py
```

The scheduler check needs only a C++ compiler. The CPU lifetime check
imports the installed package and replaces the device calls with stubs.
It covers two outstanding forwards and a backward with a retained graph.

```bash
mkdir -p build
c++ -std=c++17 -O2 csrc/test_schedule.cpp -o build/test_schedule && build/test_schedule
python tests/check_projection_lifetime.py
```
