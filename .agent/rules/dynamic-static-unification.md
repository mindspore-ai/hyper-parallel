---
name: dynamic-static-unification
description: Rules for dynamic/static graph unified code (one codebase serving both eager and graph capture)
paths:
  - hyper_parallel/compile/**
  - hyper_parallel/components/**
  - hyper_parallel/models/**
  - hyper_parallel/distributed/**
---

# Dynamic-Static Unification

## Scope And Principles

- Prefer a single code path serving both eager and graph mode (FX trace / graph capture). Dual-path branches (`if compiling:` / `if is_graph_mode:`) are acceptable only at a sanctioned seam — see Code Style.
- These rules bind **all** development, not only graph-mode work. Code written for eager today must default to the unified interfaces — functional ops, `differentiable_*` / funcol collectives (see Traceable Collectives), tensorized per-batch scalars — so that graph capture is a property of the entry point, not a rewrite of model code. Eager-only code that a tracer cannot consume is tech debt for the next graph-mode consumer.
- Dynamic-static unification is generally better achieved through **architectural boundaries** (out-of-graph seam, stateless metadata, shape staticization on the data side) than by patching eager code until it "also runs under the graph".
- Resolve graph-mode-hostile code in a fixed order: (1) one unified code path; (2) a sanctioned dual-path seam that keeps the static graph working (see Code Style); (3) only when no correct graph-mode implementation exists at all, gate by an explicit policy and fall back to eager (see Capability Gating).

## Code Style

- In-place writes that aot recompute would discard must be rewritten as functional equivalents; the change lands on the **same code**, which remains correct under eager.
- When a single code path is genuinely impossible, keep the static graph working via a **dual-path seam**: dispatch once through `_is_tracing_or_compiling()` (`hyper_parallel/core/utils/communication.py`) inside a shared helper, implement both branches with documented-equivalent semantics, and assert eager/graph parity with tests. The `differentiable_*` collectives wrappers are the canonical example. Do **not** scatter `torch.compiler.is_compiling()` checks through model code — that is path sprawl, not a seam.
- Data-dependent Python control flow is forbidden inside the graph (e.g., branching on `nonzero` / device tensor values); value-based dispatch, when required, happens at the out-of-graph seam.
- Python scalars that vary per batch (thresholds, ratios) must be tensorized before entering the graph, or lifted to compile-time constants with retrace conditions declared explicitly.
- Any check for "am I being captured" must go through `_is_tracing_or_compiling()`. `torch.compiler.is_compiling()` is `False` while the joint graph is traced, so a guard written with it does not fire in graph mode.

## Python Runs Once

In the joint graph, the Python of `train_fn` and of every `forward` executes only at trace time. Whatever it does to Python objects never happens again; only tensor operations are recorded and replayed.

- **Python state is frozen.** A counter or flag updated in `forward` (`self.calls += 1`) and a draw from `random` or `numpy.random` keep their trace-time value on every replay while eager moves on. Carry step-dependent values in registered buffers (see State And Inputs Are Graph Inputs) or as tensor inputs, and draw randomness from `torch` on the compute device so the replayed ops re-sample.
- **Logging runs once.** Print and log calls that read tensor values (`print(loss.item())`, `.tolist()`) run at trace time with symbolic placeholders (`loss zuf0`) and print nothing on replay. Log outside the traced function, in the training loop, and pass per-step metrics out through `loss_dict` as tensors. `item()` breaks capture only when its result is converted with `float()` / `bool()` or tested in `if` (`GuardOnDataDependentSymNode`); feeding it to a tensor op such as `torch._check_index` is the supported use.
- **Hooks and mode flags are baked in.** Register forward and backward hooks, and set `train()` / `eval()`, before the first capture. A hook registered afterwards never fires in the joint graph, and a model switched to `eval()` after capture still replays dropout — neither raises. A mode change needs a separately captured graph.
- **Never wrap tensor code in a bare `except Exception`.** The trace-time failure (for example the `GuardOnDataDependentSymNode` raised by `int(t.max())`) is caught, the fallback branch is recorded, and every later batch takes it. Let the error surface and fix the branch.

## State And Inputs Are Graph Inputs

- Only registered parameters and buffers, persistent or not, are threaded through the joint graph as inputs. A tensor kept in a plain module attribute is lifted as a **constant**: after `self.cached = new_tensor`, eager and Dynamo use the new tensor while the joint graph keeps the first one. Register it with `register_buffer` or `register_parameter`.
- Register every parameter and buffer before capture. A buffer registered lazily inside `forward` makes the next replay fail with `model has different parameter/buffer names than during tracing`. In-place updates of registered buffers, and a parameter or buffer object replaced after capture, are both followed by the graph.
- Input leaves must be tensors or Python `int` / `float` / `bool` / `str` / `None`. numpy scalars and arrays are rejected at trace time with `ValueError`; convert them at the data seam (`int(...)`, `torch.as_tensor(...)`).
- Python input leaves are constants as well. A scalar argument that changes per step is silently ignored by the static joint graph, rejected by the input guard under `dynamic`, and recompiled per value by Dynamo. `loss_dict` has the same contract: its values must be tensors, since a Python number is returned frozen at its trace-time value.

```python
# Before: Python state and an unregistered tensor — frozen at trace time in the joint graph
self.calls += 1
self.cached = torch.zeros(hidden, device=x.device)  # plain attribute: lifted as a constant

# After: registered state is a graph input, and its updates are replayed every step
self.register_buffer("calls", torch.zeros((), dtype=torch.long))
self.register_buffer("cached", torch.zeros(hidden), persistent=False)
self.calls.add_(1)
self.cached.mul_(0.9).add_(x.detach().mean(dim=0))
```

## Traceable Runtime Values

Apply these rules when writing or reviewing model and operator code, including features initially used only in eager training. Ask which values can change between two calls with identical input shapes. Token IDs, masks, routing decisions and per-peer receive lengths all depend on batch contents. Keep those dependencies explicit throughout the shared execution path.

- **Validation.** Express input invariants with traceable runtime checks. For index bounds, reduce the range predicate with `.all()` and pass its scalar result to `torch._check_index`. This accepts empty index tensors and preserves the index error for invalid inputs. Avoid consuming a device value in a Python branch such as `if int(ids.max()) >= limit`; that forces a host read in eager and can trigger `GuardOnDataDependentSymNode` during capture.
- **Control flow.** Python may select an implementation from fixed configuration or topology. When a tensor value selects between valid outcomes, express the selection with tensor operations where both alternatives are safe to evaluate, or use the boundary described in Code Style. Preserve valid empty inputs and zero-length partitions.
- **Sizes and communication.** Allocate fixed-size metadata from known topology. Compute counts from the current inputs and carry resulting payload lengths as symbolic sizes through shared helpers. For ragged EP exchange, use `ep_exchange_counts` and `ep_split_sizes` at the call site. A split list cached from the first batch can misroute later batches of exactly the same shape.
- **Shapes.** Ragged results produced by tensor ops — boolean-mask indexing, `nonzero`, `masked_select`, gathers with data-dependent indices — trace and replay correctly in static and dynamic joint graphs, including empty results. Capture fails when Python consumes a data-dependent size or value through `int()` / `float()` / `bool()`, `range()`, a dict key or an `if`, not when a tensor shape is ragged.
- **Dynamic dimensions.** Python branches and loops over input shapes (`if x.shape[0] > n`, `for row in x`) are safe in a static graph. On dimensions marked with `torch._dynamo.mark_dynamic` they specialize the graph, and a later batch that disagrees fails with `Graph input shape/stride violates the traced shape guards`. Under dynamic capture, express the choice with tensor ops (`torch.where`, reductions, `cumsum`) or move it to the data side with padding or bucketing.

### Example: EP-sharded Engram lookup

Each rank needs one count per peer. The group size determines the number of counters, while the current hash IDs determine their contents. Use the same bounds check, histogram and count exchange in eager and graph execution:

```python
torch._check_index(
    ((flat_ids >= 0) & (flat_ids < padded_num_embeddings)).all().item(),
    lambda: "Engram hash requested a row outside the padded table",
)
owner = torch.div(flat_ids, num_local_rows, rounding_mode="floor").long()
counts = owner.new_zeros(ep_size).scatter_add_(0, owner, torch.ones_like(owner))
received = ep_exchange_counts(counts, ep_group)
send_splits = ep_split_sizes(counts, flat_ids.numel())
recv_splits = ep_split_sizes(received)
```

Check owner-local IDs before indexing the local embedding as well. To test the routing contract, keep input shapes fixed and vary the IDs across batches. Include repeated IDs and a peer receiving zero rows. Replay the captured graph and compare outputs and embedding-weight gradients to eager using identical weights and upstream gradients.

## Traceable Collectives

- Eager collectives (`torch.distributed.all_reduce` / `all_gather_into_tensor` / `reduce_scatter_tensor` / `all_to_all_single`) are imperative and in-place: they return `None` and mutate their input. The joint tracer records the underlying `c10d` call but not the wait that the eager wrapper performs, and autograd never sees the collective. Replay therefore reads the buffer before the reduction completes: in a two-rank Gloo check the graph returned unreduced and partially reduced values on the two ranks, with no error.
- Replace them with the functional equivalents in `torch.distributed._functional_collectives` (funcol). They lower to registered `torch.ops._c10d_functional.*` ops with meta kernels, never mutate their input, and return the reduced tensor; eager execution stays correct because the result is an `AsyncCollectiveTensor` that waits on first access.

Rewrite pattern:

```python
import torch.distributed._functional_collectives as funcol

# Before: in-place eager collective — its completion wait is not traced, so replay can read unreduced data
reduced = tensor.contiguous()
torch.distributed.all_reduce(reduced, group=group)
return reduced

# After: one code path for eager and graph — functional, returns the reduced tensor
return funcol.all_reduce(tensor.contiguous(), "sum", group)
```

- Prefer the shared wrappers in `hyper_parallel/core/utils/communication.py`: they centralize the eager (`torch.distributed.nn.functional`) vs funcol seam behind `_is_tracing_or_compiling()` so call sites stay single-path.

| Wrapper (`core/utils/communication.py`) | Eager collective replaced | Funcol used under trace |
|------------------------------------------|---------------------------|-------------------------|
| `differentiable_all_reduce(data, op, group)` | `dist.all_reduce` (in-place) | `funcol.all_reduce(data, "sum", group)` |
| `differentiable_all_gather_concat(data, group, _, concat_dim)` | `dist_func.all_gather` (list) | `funcol.all_gather_single(data, concat_dim, group)` |
| `differentiable_reduce_scatter(data, dev_num, axis, op, group)` | `dist_func.reduce_scatter` | `funcol.reduce_scatter_single(data, "sum", axis, group)` |
| all-to-all (EP dispatch, `distributed/expert_parallel/collectives.py`; async variant `_AsyncA2ALazyBwd`) | `dist_func.all_to_all_single` | `funcol.all_to_all_single(x, out_splits, in_splits, group)` |

- Semantics to preserve when rewriting:
  - funcol takes the reduce op as a **string** (`"sum"` / `"product"` / `"max"` / `"min"` / `"avg"`); `_reduce_op_to_str` in `communication.py` maps `dist.ReduceOp` to these names.
  - funcol **returns a new tensor** — never expect the input argument to be updated; always use the return value (`t = funcol.all_reduce(t, "sum", group)`).
  - The eager result is an `AsyncCollectiveTensor`; materialize explicitly with `wait_async_tensor()` / `funcol.wait_tensor()` only when the wait must happen at a defined point (see also Streams rules in `distributed.md`).
- If PyTorch offers no funcol equivalent for a collective needed inside traced code, that is a capability-gating decision (warn once, fall back to eager as a whole) — not a reason to re-add eager collectives behind an `is_compiling()` branch.

## Custom Ops And autograd.Function

- A custom op needs a Meta or fake implementation to be traced at all. Without one the joint tracer raises `UnsupportedOperatorException` and Dynamo reports `Operator does not support running with fake tensors`. Register it next to the op (`lib.impl(..., "Meta")`, or `custom_op(...).register_fake(...)`).
- A Meta implementation is not enough for training. Without an autograd registration the op has no recorded backward: eager may still get gradients (for example when the backend kernel is written with differentiable ops), but the joint graph replays the correct loss with **zero gradients** — the tracer substitutes zeros for missing gradients. Register the backward with `torch.library.register_autograd`, or decompose the op into ATen ops. `hyper_parallel/auto_parallel/_layer_census.py` shows the complete pattern (`custom_op` + `register_fake` + `register_autograd`).
- `torch.autograd.Function` is traced in both directions, so its real `backward` runs inside the graph. `ctx` may hold Python constants and tensors from `save_for_backward`; it may not hold a value read from a tensor (`ctx.scale = float(x.mean())`), which fails like any other host read.

## Capability Gating And Fallback

- Gating is the **last resort**: it applies only when no correct graph-mode implementation exists — after single-path and sanctioned dual-path seam options have both been ruled out (see Scope And Principles). A dual-path seam that keeps the graph running is preferred over an eager fallback.
- Gate graph-unfriendly features by **capability**: a compile policy declares the support matrix (arch / parallel-strategy dimensions); unsupported combinations **warn loudly once and fall back to eager as a whole** — no silent degradation.
- Flag semantics stay identical across modes: one recipe serves all supported backend combinations.
- The replay contract must be documented: pytree structure, dtype, device, and static shapes of subsequent batches must match the first capture; contract changes require an explicit re-capture — never retrace automatically.

## Testing And Acceptance

- UTs for dynamic-static unification changes must cover: eager baseline numerics, graph-mode numerics, and parity assertions between the two (same inputs, same weights).
- Parity tests trace once and replay at least three batches of fixed shape with different contents, comparing loss and gradients at every step. Vary what the feature reads between batches: token IDs and masks for routing, Python-side state for features that must not depend on it.
- Assert gradients as well as loss. An op without an autograd registration produces the right loss with zero gradients.
- Runtime checks raise differently per mode: eagerly an `IndexError` carrying the message, in the graph `RuntimeError: Runtime assertion failed for expression ...`. Assert that both modes raise and accept either type; do not compare messages.
- For code compiled with `Module.compile`, run the same test once with `fullgraph=True` so that graph breaks and recompile-limit fallbacks become errors.
- Changes touching fallback strategy require gating-behavior tests (warn triggered, fallback path correct).
- Test authoring follows `.agent/rules/testing.md` and `.agent/rules/unit-test.md`; assertion style follows `.agent/rules/test-assertion-style.md`.
