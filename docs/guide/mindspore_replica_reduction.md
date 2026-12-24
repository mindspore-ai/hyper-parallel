# MindSpore HSDP replica reduction

An optimizer that assigns each sharded parameter to a subset of replicas can consume the completed reduce-scatter output. This internal integration uses the MindSpore per-parameter path with communication fusion disabled. Ordinary HSDP parameters keep the existing reduction behavior.

Set `_hsdp_replica_reducer` on the sharded parameter before its first backward. The callback takes a local FP32 shard, handles SUM across the relevant replica groups, and returns a local FP32 main gradient on its owner and `None` on other replicas. For multiple microbatches set the callback's `microbatches` attribute and accept `previous` as a keyword. Accumulate on the owner and finish any outer reduction before computing the global norm. Replica counts for norms, clipping, parameter updates and publication belong to the optimizer integration.

For optional on-demand local shards, `_hsdp_shard_provider.materialize(param)` must make an independent input storage available before all-gather. The matching `release(param)` runs after waiting for the collective, before exposing the separate unsharded output. The provider must keep storage valid until that call. CPU parameter offload and local-only unshard do not support this provider.

This path assumes consistent ownership, group membership and collective order across ranks. A trainer must handle checkpoint layouts and skip-step consistency before enabling it in production.


## Replica reduction with a singleton shard axis

With a sharding degree of one, each replica already holds a complete local parameter.
The per-parameter path converts each local gradient to the reduction dtype and calls
the optimizer-owned reducer once per microbatch, bypassing regular all-reduce.
The same SUM and FP32 main-gradient requirements apply. Keep the weights resident
because this layout has no inner all-gather to materialize released weights.

## Coordinating asynchronous replica groups

For a single microbatch, the optimizer may queue a Reduce within each replica
group, followed by an AllReduce among the corresponding owners. It must retain
the local FP32 input until Reduce completes, and owners must also wait for
the outer sum before scaling, clipping or reading the gradient. An owner with
the same final gradient in several groups must account for that replication
when computing the global norm.

For resident weights with a singleton shard axis, the optimizer can attach a
shared `_hsdp_replica_publication` object to the participating parameters.
Local prefetch defers the read. At consumption, `wait_for_unshard()` calls
`ensure_ready(param)` before HSDP resets, casts or copies the input. If the
optimizer publishes a matrix in multiple AllGathers, it must wait for every
piece and restore the complete local matrix before returning. Incomplete
publication must raise an error so the consumer cannot read a partial update.
A repeated read during recomputation must see the same completed round.
