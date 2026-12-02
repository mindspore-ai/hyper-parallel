# Known Hardware Specifications

Reference configurations for Phase 1. Confirm the deployment before using a
row; for other hardware, collect the job's configuration as described below.

## Key Concept

**Parallel sharding is per die, not per chip.** For multi-die chips, each die is an independent compute unit. `dies_per_node = dies_per_chip × chips_per_node` determines the effective device count.

## Hardware Table

| Device | dies/chip | chips/node | dies/node | Mem/die | bw_intra/die | bw_inter/die | BF16 TFLOPS/die |
|--------|-----------|------------|-----------|---------|--------------|--------------|-----------------|
| Ascend A2 | 1 | 8 | 8 | 64GB | 400 GB/s | 50 GB/s | 256 |
| Ascend A3(8 cards/node) | 2 | 8 | 16 | 64GB | 400 GB/s | 50 GB/s | 200 |
| Ascend A3(4 cards/node) | 2 | 4 | 8 | 64GB | 196 GB/s | 196 GB/s | 400 |
| Ascend 950DT | 2 | 8 | 16 | 72GB | 1000 GB/s | 100 GB/s | 250 |

> All bandwidth and memory values are **per die**. For multi-die chips, chip-level bandwidth is shared between dies.

For these A3 deployments, one physical card contains one two-die chip.

When the request only says A3, query the target nodes' physical card inventory:
8 cards/node selects the 16-die node specification; 4 cards/node selects the
8-die node specification. Confirm two dies per card and a homogeneous node group.
Logical device counts, container-visible devices, and training ranks alone do
not establish the physical card count. If inventory is unavailable, ask the
user. Only if the specification remains unspecified after that inquiry, use
8 cards / 16 dies per node and label it as an assumption.

These are reference values for the two specified deployments, not new
measurements. Confirm actual supernode membership and cross-supernode links
before pricing communication; the inter-node column does not establish that
the same bandwidth holds between supernodes.

## Hardware-Specific Strategy Guidelines

### Ascend A2 (1 die/chip, 64GB/die, 8 dies/node)

- HCCS intra-node (~400 GB/s), inter-node ~50 GB/s
- tp_size: 1, 2, 4, 8
- Prefer tp=8 for models > 13B
- Memory-constrained (64GB): aggressive FSDP or PP needed for large models

### Ascend A3(8 cards/node) (2 dies/card, 8 cards/node, 16 dies/node)

- Each die: 64GB memory and 200 TFLOPS BF16 reference peak.
- Per-die bandwidth: 400 GB/s intra-node and 50 GB/s inter-node.
- Node-local tp_size candidates: 1, 2, 4, 8, 16. Check model divisibility and measured communication cost.
- Do not reuse the 4-card/node deployment's timing calibration or allocator reserve measurements.

### Ascend A3(4 cards/node) (2 dies/card, 4 cards/node, 8 dies/node)

- Each chip has 2 dies, each die is an independent compute unit (~400 TFLOPS BF16)
- Per-die bandwidth: 196 GB/s intra-node and 196 GB/s inter-node (chip bandwidth shared by 2 dies)
- tp_size: up to 8 (all dies in the node), commonly 2, 4, or 8
- Same per-die memory as A2 (64GB) and the same 8 dies per node; this limit applies only to this A3 specification.

### Ascend 950DT (2 dies/chip, 72GB/die, 16 dies/node) — Atlas 950 Supernode

- Each chip has 2 dies, each die: 72GB HBM, ~250 TFLOPS BF16
- Per-die bandwidth: ~1000 GB/s intra-node, ~100 GB/s inter-node (chip bandwidth shared by 2 dies)
- Atlas 950 supernode: 8192 chips × 2 dies = 16384 dies, 160 cabinets, 16 PB/s total interconnect
- Per-chip memory bandwidth: 4 TB/s
- FP8: ~976 TFLOPS/chip (~488/die), FP4: ~1.95 PFLOPS/chip
- Supports BF16, FP8, MXFP8, HiF8, MXFP4, HiF4
- **Strategy implications**:
  - Ultra-high intra-node bandwidth makes TP overhead very low → TP=16 viable
  - 72GB/die + high bandwidth → can handle larger micro-batches, reducing PP bubble
  - Supernode scale (16384 dies) → large DP groups viable, FSDP communication well-overlapped
  - Consider FP8 training to leverage ~2× compute vs BF16
  - At supernode scale: prefer TP intra-node, PP/DP inter-node

### Other hardware: use the job's confirmed configuration

Obtain the following from the user's hardware configuration or environment
inspection, recording the source and units for each value:

- Physical cards and dies per card, logical devices visible to the job per
  node, and the actual allocated node/device count. Reconcile the physical
  inventory with container visibility and the launcher's device mapping.
- Memory capacity per logical device, currently available memory, and the
  task's memory budget. Capacity alone does not establish usable headroom.
- Node-local and cross-node link topology and effective bandwidth for the
  relevant collectives and message sizes. Use supplied measurements or an
  authorized communication probe; link type or advertised peak alone does
  not establish effective bandwidth.
- Supported dtypes and kernels from the installed runtime. If a utilization
  estimate needs peak compute, record the user's applicable per-device,
  per-dtype peak and its source separately from measured throughput.

Derive node-local TP/CP candidates from confirmed logical device counts and
placement, then check model divisibility and communication cost. Choose
micro-batches from the memory estimate and validate them on the target job.
Do not infer a fixed TP degree, communication overlap, or low-precision gain
from a product name or the size of an entire installation. Request missing
inputs before making estimates that depend on them; keep unmeasured bandwidth
and performance unverified.
