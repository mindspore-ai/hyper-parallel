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
