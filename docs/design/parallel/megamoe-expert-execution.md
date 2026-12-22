# MegaMoE Expert Execution

MegaMoE fuses routed expert execution for BF16 MoE training on Ascend. Its Torch executor takes
the model's tokens, top-k IDs, routing weights, and current local expert weights. It manages
token reordering, one-sided communication, expert FFNs, weighted combine, and their backward
operations. [Source RFC #1121](https://github.com/mindspore-ai/hyper-parallel/issues/1121) · [November technical update](https://github.com/mindspore-ai/hyper-parallel/issues/1121#issuecomment-7094448473) · [HyperMulticore RFC #60](https://github.com/mindspore-ai/hyper-multicore/issues/60)

## Execution boundary

The model owns routing, auxiliary loss, correction bias, and shared experts. HyperParallel owns
expert parameters and their FSDP and optimizer lifecycle. The executor schedules communication and
compute and manages temporary resources. Its autograd path returns gradients for inputs, routing
weights, and both expert weight tensors.
[Router load balancing](router-load-balancing.md) · [MoonEP](moonep.md)

```mermaid
---
config:
  sequence:
    actorMargin: 20
    diagramMarginX: 12
    width: 115
    wrapPadding: 5
---
sequenceDiagram
    participant M as Model and router
    participant A as Expert module
    participant E as HyperMulticore
    participant T as Trainer
    M->>A: Tokens and original<br/>top-k IDs and weights
    A->>A: Read current<br/>FSDP-unsharded weights
    A->>E: Call executor with<br/>routes and local weights
    E->>E: Dispatch → gate/up<br/>→ SwiGLU
    E->>E: Down projection<br/>→ combine
    E-->>A: Routed output in<br/>original token order
    A-->>M: Routed expert result
    M->>T: Model result with<br/>shared experts combined
    T->>E: Routed output<br/>gradient from loss
    E-->>A: Gate/up and down<br/>weight gradients
    E-->>M: dX and dTopK
    A-->>T: Owner gradients<br/>after FSDP reduction
    T->>T: Update parameters<br/>and optimizer state
```

## Standalone executor API

Select the local NPU and initialize process groups before constructing the executor. An initialized
multi-rank job passes an explicit ordered EP group, including a singleton subgroup when applicable.
Expert ownership follows the group rank. With global expert count `E` and selections `K`, require
`1 ≤ K ≤ E` and `E` divisible by the EP size.

```python
from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, SwiGLUParameters

executor = MegaMoeExperts(
    hidden_size=hidden_size,
    intermediate_size=intermediate_size,
    num_experts=num_experts,
    top_k=top_k,
    ep_group=ep_group,
    precision="bf16",
    activation=SwiGLUParameters(clamp_limit=model_limit, clamp_after_silu=False),
    numerics_options=MegaMoeNumericsOptions(),
)
output = executor(hidden_states, topk_ids, topk_weights, expert_weights=(gate_up_weight, down_weight))
```

Let `H` be hidden width, `I` the expert intermediate width, `e = E / EP size` the number of local
experts, and `T` the product of the input's token dimensions. All call tensors are on the same NPU.

| Object | Contract |
| --- | --- |
| `hidden_states` | BF16 with shape `[*S,H]` and at least two dimensions. Ranks may have different or zero token rows. |
| `topk_ids` | INT32 or INT64 `[T,K]` with distinct valid global expert IDs in each row. |
| `topk_weights` | Differentiable floating-point `[T,K]` with the model's original normalization and scaling. |
| `expert_weights` | Required pair of current local BF16 weights, with gate and up packed together. |
| `tokens_per_expert` | Optional exact INT32 or INT64 `[E]` histogram of local IDs. The executor counts them by default. |
| Output | Routed expert result in the input's shape, dtype, and token order. |

| Layout | Gate/up | Down | Storage |
| --- | --- | --- | --- |
| EIO | `[e,H,2I]` | `[e,I,H]` | May copy noncontiguous inputs while preserving gradients to the originals. |
| EOI | `[e,2I,H]` | `[e,H,I]` | Requires contiguous weights. |

The executor binds the layout inferred from both weights on first use. Ranks and layers sharing
resources agree on the layout. Check expert order, gate/up packing, and values when converting
weights.

- **Activation.** Omit `activation` for ordinary SwiGLU. The optional `clamp_limit` must be finite,
  positive, and representable in FP32. Clamp gate from above before SiLU by default, or after SiLU
  with `clamp_after_silu=True`. Clamp up symmetrically.
- **Numerics.** `apply_probs_before_fc2=False` weights results after FC2. Setting it to `True` weights
  the BF16 activation before FC2. `partial_weight_grad_dtype=None` or `"native"` uses BF16 partial
  weight gradients. `"float32"` uses FP32.
- **Resources.** The executor derives row counts and temporary capacity from the current inputs.
  `MegaMoeExperts.share_execution_resources(executors)` shares scratch storage between compatible
  serial layers before first use. Each layer owns its weights and gradients. Establish cross-stream
  dependencies and use consistent call order across ranks. Finish in-flight work and backward graphs
  before calling `close()` or releasing the process groups.

The November API uses the standalone package and caller-supplied weights. The October in-tree
interface exposed `create_parameters` and fixed or bounded token capacities via `local_num_tokens`
or `max_local_num_tokens`. Use the interface for the pinned runtime when migrating.
[Standalone API and device matrix](https://github.com/mindspore-ai/hyper-multicore/blob/1065f23ed66929b45baa8c2de3168cd825862b35/docs/mega_moe.md) · [Build and install](https://github.com/mindspore-ai/hyper-multicore/blob/1065f23ed66929b45baa8c2de3168cd825862b35/docs/build.md) · [October in-tree guide](https://github.com/mindspore-ai/hyper-parallel/blob/f14812d645a631ca659e7235988f1da0c132855a/hyper_parallel/core/multicore/README.md)

## HyperParallel integration

The text and vision-language recipes replace the routed
expert module with `GroupedExperts` and set `megakernel: true`. Its MegaMoE member passes the
current canonical weights to the standalone executor. EP greater than one selects the fused
member, and EP=1 falls back to local grouped GEMM. The EP transport can use push or pull.
[Grouped-experts member](../../../hyper_parallel/components/modules/moe/grouped_experts/ep/ep_mega_grouped_experts.py) · [Text recipe](../../../examples/training_demo/deepseek_v41/train_deepseek_v41_online.yaml) · [VLM recipe](../../../examples/training_demo/deepseek_v41/train_deepseek_v41_vlm_online.yaml)

The November model-specific implementation paired `DeepseekV41MegaMoeExperts` with
`deepseek_v41_megamoe_compute_fn`. It used reversible transposes under the existing checkpoint names
`gate_up_proj` and `down_proj`. The owning module passes newly materialized weights on every
forward. DeepSeek V4.1 acceptance holds the model's upper gate clamp before SiLU, symmetric up
clamp, and post-FC2 weighting fixed. The native reference computes clamp and SwiGLU in FP32
before casting back for FC2. Use native BF16 partial weight gradients in the comparison.
[Archived model adapter](https://github.com/mindspore-ai/hyper-parallel/blob/e1b3c06caf684b4fdbfa34889b53d468fb86a9e8/hyper_parallel/models/deepseek_v41/adapter/distributed/megamoe.py) · [Paired forward](https://github.com/mindspore-ai/hyper-parallel/blob/e1b3c06caf684b4fdbfa34889b53d468fb86a9e8/hyper_parallel/models/deepseek_v41/adapter/distributed/moe_engram_expert_parallel.py) · [Model RFC #1339](https://github.com/mindspore-ai/hyper-parallel/issues/1339)

Use eager execution, standard expert placement, default tuning, and a native payload matched to
HyperMulticore, Torch, torch_npu, and CANN. The component guide lists `ascend910b`, `ascend910_93`,
and `ascend950` for BF16. The runtime uses one active ordered EP membership per process. The
initial model scope uses PP=1. TP greater than one requires sequence parallelism (SP), EP greater
than one, and TP-capable attention. Experts keep full H and I dimensions. Align CP, TP, and SP token
rows with validity masks, sequence IDs, and image metadata. Graph capture, concurrent submission,
and alternative precision and placement require separate qualification.

## Model acceptance

Compare native and MegaMoE in fresh Trainer processes with matching samples, logical parameters,
router settings, numerical policy, topology, and optimizer. Confirm the actual executor, native
payload, and activation before comparing. CPU stand-ins test adapter wiring. The November update
leaves full device Trainer acceptance pending.
[Component test guide](https://github.com/mindspore-ai/hyper-multicore/blob/1065f23ed66929b45baa8c2de3168cd825862b35/tests/README.md) · [Archived adapter tests](https://github.com/mindspore-ai/hyper-parallel/blob/e1b3c06caf684b4fdbfa34889b53d468fb86a9e8/tests/ut/auto_models/models/deepseek_v41/test_megamoe.py) · [Distributed model test](https://github.com/mindspore-ai/hyper-parallel/blob/e1b3c06caf684b4fdbfa34889b53d468fb86a9e8/tests/torch/multicore/test_deepseek_v41_megamoe.py)

| Scenario | Acceptance |
| --- | --- |
| Text and VLM | Run learned routing for at least 10 optimizer steps, starting with text W16/EP16 and VLM W8/EP8. Cover TP/SP, CP, and TP+CP for both. |
| FSDP and replay | Use W16/EP8/EDP2 and at least two microbatches. Check current weights, gradient sync, and one optimizer and bias update per step. Cover recompute off and selective recompute, plus full where supported. |
| Resume | Compare 10 continuous steps against 5+5 across a fresh-process restore. Verify parameters, optimizer, scheduler, RNG, router bias, step, and data position. |
| Target workload | Use the delivery weights and assets. Check short → long → short input and changing text/image mix, hot experts, multi-node completion, and clean resource release. |

At PP=1, world size `W = DP × CP × TP` and expert data parallelism is `EDP = W / EP`. Set
same-topology and cross-topology tolerances before testing. Compare loss and pre-clip grad norm
alongside routed output, input, router and expert gradients, updated parameters, and optimizer
state. Match tensors by logical expert and shard. To diagnose a divergence, compare isolated
MoE forward and backward with the same captured operands and repeat each implementation at
least three times to measure run-to-run variation.

### Performance and memory

The representative full-step target is `T_native / T_MegaMoE - 1 >= 0.20`. The October system
test's latency-ratio gate of ≤1.10 covers regression on its fixture. Measure the full-step target on
matched Trainer jobs with the native grouped GEMM and available permute/unpermute fusions.
Run native → MegaMoE → MegaMoE → native in fresh processes with profiling and diagnostics off.
The proposed windows are 20 warmup and 50 measured steps per run.

Take the maximum time across ranks for each step. Report mean, P50, and P95 and compute the speed
ratio from the full-window means. Count effective global tokens once across TP and CP copies.
Compare allocated and reserved memory, communication resources, and process HBM on all nodes
at equivalent lifecycle points.
[Joint test and performance protocol](https://github.com/mindspore-ai/hyper-parallel/issues/1121#issuecomment-7094448473) · [Diagnostics RFC #1117](https://github.com/mindspore-ai/hyper-parallel/issues/1117)
