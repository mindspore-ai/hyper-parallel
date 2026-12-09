# Paris AllGather on Ascend A3

Set `HYPER_PARALLEL_PARIS_ALLGATHER=1` on every worker before launching the job.
Leave it unset or set it to `0` for the native HCCL baseline. Rank zero prints
`Paris all gather feature: ON` or `Paris all gather feature: OFF` once,
for the path selected by its first parameter AllGather call.

The experiment applies to FSDP parameter AllGather on multi-node HCCL jobs when
the shard process group contains the entire job in global rank order. Launch
with one process per visible die and the same number of processes per node.
Global ranks must be contiguous per node and device ordering must match across
nodes. Single-node jobs and other shard groups use the native path.

Paris groups equal local ranks across nodes for the first HCCL AllGather. The
second HCCL AllGather runs within each node, followed by a copy that restores
global rank order. With 16 ranks per node, the first two cross-node groups start
with ranks `[0, 16, 32, ...]` and `[1, 17, 33, ...]`. Physical link usage
depends on the actual HCCL topology and algorithm.

## Collective benchmark

Use your working CANN, PyTorch and torch_npu environment. Run
`python -m pip install -e .` from the checkout on each node.

On a single A3 server with four cards and eight visible dies, run the smoke test.
It should report `OFF` and verify native output ordering.

```bash
HYPER_PARALLEL_PARIS_ALLGATHER=1 torchrun --standalone --nproc-per-node=8 \
  examples/collectives/benchmark_paris_allgather.py --output allgather-smoke.csv
```

For 64 cards and 128 visible dies, the example assumes eight servers with
16 visible dies each. Use the actual number of hosts and visible dies per host.
Set a distinct `NODE_RANK` from 0 to 7 on each host and use the same
reachable `MASTER_ADDR` and base `MASTER_PORT` across hosts. Reserve that port
and the next one. Run both jobs on the same allocation.

```bash
for enabled in 0 1; do
  HYPER_PARALLEL_PARIS_ALLGATHER="$enabled" torchrun \
    --nnodes=8 --nproc-per-node=16 --node-rank="$NODE_RANK" \
    --master-addr="$MASTER_ADDR" --master-port="$((MASTER_PORT + enabled))" \
    examples/collectives/benchmark_paris_allgather.py --output "allgather-${enabled}.csv" || break
done
```

The [benchmark](../../examples/collectives/benchmark_paris_allgather.py)
warms up each payload size, verifies every rank's output, and writes one CSV on
rank zero. It reports the mean and median of the slowest rank's time per
iteration, including completion and any rank-order copy. Divide the `0` CSV's
mean by the `1` CSV's mean at the same payload size for speedup. The benchmark
uses BF16 and async launch followed by wait. Pass `--dtype float32` or `--sync`
to match another workload. Use `--sizes-kib` to match parameter shard or
communication bucket sizes. For a payload of `S` bytes per rank, `W` ranks
and `N` nodes, Paris uses up to `(W + N) × S` of intermediate tensor storage
per rank in addition to the output, so begin with the default small payloads.

## Training A/B

Set the local NPU device, then initialize the default process group with
`torch.distributed.init_process_group("hccl")`. Run the same checkpoint and
training configuration twice, with the switch set to `0` and then `1`.
Check the status line and confirm that the FSDP shard group uses HCCL and
spans all ranks. Compare matching steady-state step times and
peak NPU memory. To check the communication mechanism, use the same placement
in both profiles and compare HCCL algorithm, rank pairs, link type and the
timelines of both stages. Record whether the hosts share a logical supernode
and which transport HCCL uses.
