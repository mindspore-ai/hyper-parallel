# Source-Level Parallel Code Generation

Source [HyperParallel issue #967](https://github.com/mindspore-ai/hyper-parallel/issues/967), covering the generated-execution design on [PR #966](https://github.com/mindspore-ai/hyper-parallel/pull/966). The flowchart translates the SVG in the [source review attachment](https://github.com/user-attachments/files/32549352/codegen_review.html). The final section describes the later, source-generation-only interface on master.

## Motivation and goals

The native path applies sharding plans and forward wrappers during training setup. Module replacement runs as model instances are constructed. Inspecting the original Transformers source alone therefore misses the effective parallel boundaries, collectives and high-performance module choices.

The RFC derives the plan from a single training YAML and expresses affected parts directly in generated modeling files. The bundle captures layouts, redistribution and replacement decisions. It remains auditable against the original source and should preserve native training semantics for the same configuration. It targets Transformers remote-code models and custom architectures registered through the model registry. An unsupported structure fails generation explicitly.

## Generation and runtime architecture

```mermaid
flowchart TD
    subgraph Generation["Offline generation from one training YAML"]
        YAML["Training YAML"]
        Resolve["Resolve Transformers modeling source"]
        Freeze["Freeze the plan with the native planner<br/>Use an offline mesh"]
        Emit["Lower boundaries and replacements through AST edits"]
        Verify["Check imports, structure and unexpected entries"]
        Bundle["Publish modeling source, metadata and diff atomically"]
        YAML --> Resolve --> Freeze --> Emit --> Verify --> Bundle
        Emit --> Identity["Artifact signature checks inputs for reuse"]
    end
    subgraph Runtime["Generated training path in the RFC branch"]
        Trainer["Trainer selects the generated backend"]
        Load["Import the generated modeling package"]
        Install["Compile frozen boundaries against the live mesh<br/>Bind instance-local state"]
        Execute["Train with shared redistribution and EP operators"]
        Framework["Runtime owns mesh, FSDP, PP, activation checkpointing and compile"]
        Trainer --> Load --> Install --> Execute --> Framework
    end
    Bundle -. "Validate identity and reuse" .-> Install
```

The RFC places the bundle in the model's `generated/` directory with `model.codegen_artifact_dir` as a branch-specific override. It contains generated modeling source, `codegen_meta.json`, a unified diff and any relative-import dependencies. The signature covers the canonical parallel spec, modeling source hash, Transformers version, model ID, generator and declaration digests, and structural fields such as layer, head and expert counts. A change to logging, training-step count or optimizer settings alone does not invalidate the bundle.

Preflight verifies the signature, generated file checksums, metadata fields, imports, lowered forms and coverage of trainable parameters. The selected modeling files import before any live mesh is bound. Publish only a complete bundle, leaving a diff that makes the generated changes reviewable.

## Source transformations and execution

| Transformation | Contract in the RFC branch |
| --- | --- |
| Boundary rewrite | Preserve the original compute as `_forward_impl`. The public forward performs entry communication, invokes compute, and applies exit communication. The emitter and preflight use the same form classifier. |
| Boundary forms | A boundary can be identity, explicitly lowered TP collectives, a region, or the generic redistribution path. On live-mesh mismatch the explicitly lowered form uses the generic engine for the same contract. An unresolvable boundary is an error. |
| Module replacement | Place substitutions at construction sites so fused attention, grouped experts or CP wrappers are constructed directly. Record substitutions as `module_overrides` in metadata. |
| Inline expert parallelism | Lower the routed all-to-all path and shared-expert work inside the target MoE forward, using the shared EP implementation. |
| Instance binding | Compile each frozen boundary once for the live mesh and bind the resulting plan to the module instance. Imported classes such as `nn.Linear` or `nn.Embedding` can use instance-local forward wrappers. |
| Deferred bias | For a row-wise reduction, suppress the bias inside the region and add it exactly once after reduction. Adding it before an all-reduce would count it on each TP rank. |
| Optional forward switches | The branch's `HP_CODEGEN_TOGGLE_FORWARD` mode retains the original forward and binds per-instance TP, CP and EP switches. It is an opt-in debug and parity mechanism with its own compatibility restrictions. |

```mermaid
sequenceDiagram
    participant C as Calling module
    participant E as Entry sharding and redistribution
    participant F as Original forward compute
    participant X as Exit sharding and redistribution
    C->>E: Supply arguments in declared input layout
    E->>F: Run compute with resolved local inputs
    F-->>X: Return outputs in compute layout
    X->>X: Apply output redistribution
    opt Deferred row-wise bias
        X->>X: Add bias once after the reduction
    end
    X-->>C: Return outputs in declared layout
```

A class can serve different roles at different FQNs. For example, a DeepSeek-V3 MLP class can be a TP boundary in a dense decoder layer and an ordinary shared expert under inlined EP. Rewriting the class forward would make the shared-expert instance expect an unbound boundary, producing `AttributeError`. The RFC proposes an explicit plan marker derived from the model structure. For a shared class, the installer wraps the boundary instances and leaves the other instances on the original forward. The planner still rejects genuinely unresolved classes. Checkpoint initialization separately needs a conversion rule for each substituted structure so every owned tensor loads under the right name and layout.

## RFC branch usage and evidence

The branch enabled generated training with a top-level `codegen: true` in the existing training YAML. Setting it to false or omitting it kept the native path and made the branch's generation and check commands no-ops. The reported cropped Qwen3-MoE example used this model block.

```yaml
codegen: true
model:
  _target_: examples.training_demo.qwen3_moe.cropped_qwen3_moe.build_cropped_qwen3_moe
  config_path: /path/to/Qwen3-30B-A3B
  num_hidden_layers: 4
  local_files_only: true
  torch_dtype: bfloat16
  attn_implementation: sdpa
```

For the `from_pretrained` path, `force_hf` took precedence and returned to the Transformers backend with a diagnostic. The `from_config` path used the codegen switch directly. Generation occurred between Trainer setup and model construction, using the same recipe as native training. The branch supported `python -m hyper_parallel.codegen --verbose generate --config <yaml>` and the corresponding `check` command. The expected training markers were a generated modeling import, the generated-module sharding message and successful optimizer-step and loss progression.

The issue records an eight-device Ascend cropped Qwen3-MoE comparison, and references Qwen3-MoE and DeepSeek-V4.1 artifacts at that revision. The review attachment adds these results from the codegen restructure branch.

| Check | Source-reported result |
| --- | --- |
| Unit tests at `9663e71c` | 189 tests and two subtests passed across 18 files, including preflight, lowering, switches, overrides, wrappers and CLI. |
| Dense Qwen3 deferred-bias regression | Four layers, TP2, attention bias and SDPA. All ten compared steps matched at log-print precision for loss, gradient norm, LR and total loss. The report also observed matching device peaks. |
| Qwen3-MoE generated bundle | TP2, CP2 and EP2. The report records ten matching steps for the evaluated artifact. |

The printed comparisons do not establish bitwise equality for intermediate tensors. The DeepSeek-V3 mixed dense/MoE model still needed the shared-class fix and a cropped end-to-end loss comparison. Model-dependent checkpoint rules, additional statically replaceable modules and a broader set of deterministic parity recipes were follow-up work.

## Current master interface

Master exposes an offline `generate` CLI and a best-effort rank-zero generation sidecar launched by [the training entry point](../../../scripts/train_lm.py). The sidecar has no distributed worker identity and native training continues if it fails. The [configuration resolver](../../../hyper_parallel/trainer/config/resolver.py) rejects the old training-side `codegen` flag. The historical `check` command and runtime selection in the diagram describe the source branch.

```bash
python -m hyper_parallel.codegen --verbose generate \
  --config examples/training_demo/qwen3_moe/train_parallel_online.yaml
```

The [Codegen user guide](../../guide/codegen.md) documents the current bundle and its use with multi-file model sources. The [native-observation build](../../../hyper_parallel/codegen/build.py), [artifact handling](../../../hyper_parallel/codegen/artifact.py), [CLI](../../../hyper_parallel/codegen/cli.py) and [sidecar](../../../hyper_parallel/codegen/train_sidecar.py) define the implemented entry points. The [Codegen test suite](../../../tests/ut/codegen) covers structure, dependencies, deterministic artifacts, boundary lowering and separation from native training.
