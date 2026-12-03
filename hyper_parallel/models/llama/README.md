# Native Hugging Face Llama integration

The adapter retains the Hugging Face architecture, parameter names and separate
projection matrices. It restores non-persistent RoPE buffers from the authoritative
HF constructor after materialization. Generic materialization also preserves tied
Parameter identities across `to_empty`.

Explicit activation checkpoint selections use model-owned complete decoder
regions. They change recomputation coverage, never model depth. Ordinary full
checkpointing retains the existing behavior unless regions are explicitly selected.

An optional, model-independent loss is available at
`hyper_parallel.components.losses.logits_chunked_cross_entropy.LogitsChunkedCausalLMLoss`.
It chunks FP32 cross-entropy while retaining the full native output projection and
its single backward reduction. It supports first-order training at TP1/CP1/PP1
without loss parallelism. Its memory benefit does not imply lower kernel latency.

The optional forward replacement factories and precomputed projection-chunk loss
adapter are experimental. They are disabled in the retained native execution path.
Do not infer precision acceptance from their availability.

Validation declares native state/output parity and runtime parameter probes.
A case ledger and actual numerical reports are required for any claimed parallel
layout. A passing single layout does not establish cross-layout equivalence.
