# FSDP wrapping and prefetching by model

**English** | [简体中文](fsdp_plan.zh.md)

Register a function as `fsdp_plan` in the model's `ModelAdapterSpec`. It receives the final model and returns a sequence of `FSDPUnitSpec` entries in the order in which the forward pass first calls each module. Each entry identifies a module that the model actually calls. The builder wraps the deepest children first, wraps the root last, and then sets up prefetching. The plan leaves the model's forward execution order unchanged.

## How to read the diagrams

In the forward pass, the module on the left triggers an AllGather for the parameters of the module on the right. In the backward pass, read each row from right to left. The arrows show prefetch requests. Use a profiler to measure how much communication overlaps with computation.

```text
Forward  ───────────────────────────────────────────────────────────►
         Layer 0                Layer 1                Layer 2
         Attention       ─────► Attention       ─────► Attention
         Router          ─────► Router          ─────► Router
         SharedExperts   ─────► SharedExperts   ─────► SharedExperts
         Experts         ─────► Experts         ─────► Experts
Backward ◄───────────────────────────────────────────────────────────
```

Each layer stack has one queue in execution order. The builder counts a fixed number of wrappers ahead for forward prefetching and back for backward prefetching. It computes the targets before installing hooks, without searching for matching roles. Separate `scope` values isolate vision, audio, and draft branches so that text-only requests avoid prefetching unused branches.

| Units in a regular layer | Offset at depth 1 |
| --- | ---: |
| Attention, dense MLP | 2 |
| Attention, router, experts | 3 |
| Attention, router, experts, shared experts | 4 |
| Wan self-attention, cross-attention, FFN | 3 |
| Individually wrapped vision or audio block | 1 |

The widest regular layer in the stack determines the base width. In a hybrid model, the dense prefix uses the MoE offset. Engram, PLE, the embedding, the final mixer, and the output head occupy positions in the queue without increasing the base width. If the embedding or head has no separate wrapper, prefetching starts at the first unit in that direction using the fixed offset. Units that have no earlier prefetch request gather their parameters on demand.

### Intermittent Engram layers and the dense-to-MoE transition

```text
Offset 3       [Embedding, G0 W0 A0 R0 E0, A1 R1 E1, G2 W2 A2 R2 E2, Head]

Forward start  Embedding → G0 W0 A0
Within layer   G0 → R0        W0 → E0
Across layers  A0 → A1        R0 → R1        E0 → E1
Enter Engram   A1 → G2        R1 → W2        E1 → A2
Final layer    G2 → R2        W2 → E2        A2 → Head
Backward start Head → E2 R2 A2
Backward       E2 → W2        R2 → G2        A2 → E1

Offset 4       [Embedding, A0 D0, A1 R1 E1 S1, A2 R2 E2 S2, Head]

Forward start  Embedding → A0 D0 A1 R1
Transition     A0 → E1        D0 → S1
MoE layers     A1 → A2        R1 → R2        E1 → E2        S1 → S2
Backward       S1 → D0        E1 → A0        R1 → Embedding
```

G and W denote the device-side Engram embedding and `wkv`, respectively. Their computation can overlap with the AllGathers for the router and experts in the same layer. In a hybrid model, the offset can span a short dense layer. The actual overlap depends on communication volume, compute time, and bandwidth contention.

### First and last units in Qwen3-MoE

```text
Forward   Embedding ──┬──► A0 ──► A1 ──► … ──► A47 ──► Head
                      ├──► R0 ──► R1 ──► … ──► R47
                      └──► E0 ──► E1 ──► … ──► E47

Backward  Head ───────┬──► E47 ──► … ──► E1 ──► E0 ──► Embedding
                      ├──► R47 ──► … ──► R1 ──► R0
                      └──► A47 ──► … ──► A1 ──► A0
```

With 48 layers, untied weights, and a separately called output head, the model has 146 child units plus the root. The embedding prefetches all units in the first layer. Attention in the last layer prefetches the head. During backward, the head prefetches the last layer in reverse order, and the first layer's experts prefetch the embedding. Other architectures use the same fixed offset at the ends of their queues.

The root owns tied embedding and head weights, head weights read directly by chunked loss, and normalization parameters outside the wrapped units. A normalization module inside a wrapped child belongs to its innermost enclosing wrapper.

### Chunked loss and the output head

The Trainer builds and wraps the model before binding the loss. For `ChunkedCausalLMLoss` and its Kimi subclasses, `DistributedSetup` reads the loss class's `reads_lm_head_weight` flag before model construction. With a single TP rank the Qwen3-MoE, Qwen3.5 text and vision, and Kimi K2.6 adapters pass `model.lm_head.weight` directly to `chunked_cross_entropy`. The plan keeps this weight at the root because those calls bypass the head's hooks. With vocabulary parallelism the adapters call the head module with targets. The sharding plan still owns the weight and the loss runs after FSDP gathers the TP-local shard. GLM5 Next also keeps the head at the root when MTP is enabled.

## Wrapping strategies by model

Read each row from left to right in execution order. A denotes attention, R the router, S shared experts, E routed experts, and D a dense MLP. Identical adjacent layers naturally align matching letters. The model implementation determines whether shared experts run before or after routing.

| Registered model or recipe | Order within a layer | Special units and prefetch behavior |
| --- | --- | --- |
| DeepSeek V2, V3, V3.2 | A D or A R E S | Keep the same offset across the dense-to-sparse transition. |
| DeepSeek V4.1 | Optional Engram, then A R E S | Queue device-side `embed` and `wkv` in execution order. Leave `HostEngramTable` unwrapped. Vision runs before text. DSpark stages have a separate scope. |
| GLM5 Next | A D or A R E S | Vision blocks have a separate scope. Appended MTP layers use their actual submodules. |
| Kimi K2.6 | A D or A R E S | Text embedding, vision patches, vision blocks, `mm_projector`, then language layers. |
| Kimi K3 | A and the layer's FFN, with R E S for sparse layers | Recognize `block_sparse_moe` and latent-space experts. |
| Qwen2-MoE | A D or A S R E | Shared experts run before the router. The small `shared_expert_gate` stays at the root. |
| Qwen3 | A D | A prefetches A and D prefetches D across layers. |
| Qwen3-MoE | A R E or A D | See the 48-layer example above. |
| Qwen3.5, Qwen3.5 Text, Qwen3.8 recipes | A D | Both `linear_attn` and `self_attn` count as A. |
| Qwen3.5-MoE, Qwen3.5-MoE Text, Qwen3.6-MoE recipes | A S R E or A D | Text embedding runs before the vision branch. Vision blocks prefetch independently. The root owns the vision `patch_embed` and `merger` modules. |
| Qwen3.8 Flash Next (`qwen4_exp_text`) | Optional PLE, then A S R E | Queue PLE in execution order. Wrap the final `hyper_connection_mixer` as one unit. |
| Qwen3-Omni | A R E or A S R E with shared experts | Give vision, audio, and each language stack separate scopes. Wrap `patch_embed` and `merger` individually. |
| Qwen3-VL-MoE | A R E | Vision blocks and text attention use separate scopes. |
| Qwen4-MoE, Qwen4-MoE Text | Optional PLE, then A S R E | PLE leaves the offset unchanged. |
| Wan 2.1 | Self-attention, cross-attention, FFN | attn1 → attn1, attn2 → attn2, ffn → ffn. |

The plan includes only instantiated modules. Vision and audio encoders use block-level wrappers. A layer whose submodules the builder cannot identify keeps a whole-layer wrapper. If the model indexes experts directly in a `ModuleList`, the callable MoE parent serves as the boundary so that its hooks run. The builder raises an error before installing hooks if the plan omits an expert that EP metadata requires it to wrap separately.

### Dense, multimodal, and diffusion models

```text
Dense       Attention 0   → Attention 1   → Attention 2
            Dense MLP 0   → Dense MLP 1   → Dense MLP 2

Hybrid      LinearAttn 0  → SelfAttn 1    → LinearAttn 2

Multimodal  Vision block 0 → Vision block 1 → Vision block 2
            Audio block 0  → Audio block 1  → Audio block 2
            Text layers follow the dense or MoE pattern above.

Wan         attn1 0       → attn1 1       → attn1 2
            attn2 0       → attn2 1       → attn2 2
            FFN 0         → FFN 1         → FFN 2
```

These examples show forward prefetching. Reverse each row for backward prefetching. Vision projections share the queue of the corresponding vision blocks. The final mixer enters the language queue at its execution position.

### Communication fusion for vision transformers

In eager training, the built-in multimodal plans set `FSDPUnitSpec.comm_fusion=True` for every independently wrapped vision transformer (ViT) unit. This includes vision blocks and separately wrapped patch embeddings, mergers, and vision norms. The Qwen3.5 and Qwen3.5-MoE plans keep the patch embedding and merger at the root, so those parameters follow the root policy.

With `comm_fusion: false`, ViT units still use fusion. Text, audio, external projectors, and the root follow the recipe. Use `comm_fusion_modules` to add units or `comm_fusion: true` to enable fusion everywhere. An explicit `wrapper_class` replaces the model plan, including its ViT selections.

## Recipe and custom plans

```yaml
fsdp_config:
  forward_prefetch_depth: 1
  backward_prefetch_depth: 1
  reduce_comm_interval: 3
  comm_fusion: false
```

For each direction, multiply the base width by the prefetch depth to get the offset. At depth 1, the offset spans one regular layer. The leading embedding in forward and the leading head in backward prefetch every target within that offset. Each remaining unit prefetches at most one target by default. Depth 0 disables prefetching in that direction, including explicit targets at either end.

ReduceScatter (RS) counts units in overall execution order. Its wait interval of 3 is independent of prefetch depth. The global switch or module selectors control communication fusion. Setting `wrapper_class` explicitly overrides the model plan and selects sequential prefetching. Models without a plan still use automatic discovery.

A new model can reuse [transformer_fsdp_plan](../../hyper_parallel/models/fsdp_plan.py) or return a complete list from its own spec. The following example covers a model with two attention modules.

```python
from hyper_parallel.distributed.fsdp_plan import FSDPUnitSpec


def get_fsdp_plan(model):
    return [
        FSDPUnitSpec("layers.0.attn", "attention", scope="layers"),
        FSDPUnitSpec("layers.1.attn", "attention", scope="layers"),
    ]
```

Pass `fsdp_plan=get_fsdp_plan` to `ModelAdapterSpec`. By default, the builder derives each unit's `forward_prefetch` and `backward_prefetch` targets from the fixed offset. A tuple specifies one or more target paths. An empty tuple disables prefetching for that unit in the given direction. Use paths from the final module tree, declare every target, and wrap each module only once. The forward pass must call every wrapped module through its module interface so the hooks run.
