# Source-Level Parallel Code Generation

Codegen turns the module replacements and parallel strategies selected by a training YAML into
reviewable Python model source and unified diffs. The standard training scripts launch generation
in a separate process and continue training the native model. They never wait for the bundle or
import it to select a training backend.

The [original RFC](https://github.com/mindspore-ai/hyper-parallel/issues/967) and its
[design diagram](https://github.com/user-attachments/files/32549352/codegen_review.html) proposed a generated
training backend. The [native-plan implementation](https://github.com/mindspore-ai/hyper-parallel/commit/d6b500212af9793a698c468218e288c175df4514)
separated source generation from training.

## Motivation and goals

A model's original `forward` method shows the local computation. To understand what a training
recipe changes, a reviewer also needs to know which modules the builder replaced, where the
planner changed tensor layouts, and which wrappers the model factory installed. For example,
the same attention class can acquire a context-parallel wrapper in one recipe and retain its
original computation in another.

Codegen observes those decisions during model construction. This lets a reviewer trace a change
from a YAML override to a module path and then to the affected source, without loading checkpoint
weights, starting distributed workers, or running a training step.

## Generation and training architecture

```mermaid
flowchart TD
    YAML["Training YAML<br/>and overrides"] --> Launch["Training entry point"]
    Launch --> Native["Native training<br/>on all ranks"]
    Launch --> Rank["Sidecar on rank 0"]
    Rank --> CLI["Codegen CLI"]
    YAML -->|Offline| CLI
    CLI --> Mesh["Build logical<br/>meshes"]
    Mesh --> Build["Observe the<br/>meta build"]
    Build --> Snapshot["Capture the<br/>final snapshot"]
    Snapshot --> Publish["Publish source<br/>and diffs"]
    Publish --> Review["Inspect bundle"]
```

The [CLI](../../../hyper_parallel/codegen/cli.py) uses the Trainer's configuration parser.
Its only command is `generate`. Validation runs during generation, so there is no separate
`check` command. One process can inspect a multi-device recipe. The CLI rejects `WORLD_SIZE`
greater than one. The [configuration resolver](../../../hyper_parallel/trainer/config/resolver.py)
rejects the retired top-level `codegen` key even when its value is `false`.

Both [text training](../../../scripts/train_lm.py) and [vision-language training](../../../scripts/train_vl.py)
start the [sidecar](../../../hyper_parallel/codegen/train_sidecar.py) after parsing arguments and
before constructing the Trainer. Global rank 0 passes the YAML path and the same overrides to
the CLI. It removes the torchrun rank, world size and rendezvous settings from the child
environment. A monitor thread reports a nonzero exit. A launch failure or generation error
leaves native training running, while a configuration error in the parent fails before launch.

## Observing the model build

The [offline build](../../../hyper_parallel/codegen/build.py) infers the minimum world size
compatible with the configured degrees. It creates a logical data, context and tensor parallel
mesh, plus expert and vocabulary meshes when required. These meshes expose the dimensions the
planner needs without creating process groups. Generation builds only the configured model.
It skips the data pipeline, optimizer, scheduler and training loop.

```mermaid
sequenceDiagram
    participant B as Offline build
    participant F as Model factory
    participant S as Build session
    participant P as Sharding planner
    participant M as Artifact manager
    B->>F: Build with hooks<br/>and logical meshes
    F->>S: Record source and<br/>replacements
    F->>P: Plan sharding
    P-->>S: Record layouts<br/>and wrappers
    F-->>B: Return final model
    B->>S: Capture final forwards
    S->>M: Pass snapshot
    M-->>B: Return bundle paths
```

The [model build overlay](../../../hyper_parallel/codegen/model_build_overlay.py) constructs
parameters and buffers on the meta device. It records the defining Python file and the
replacements actually installed on module instances. A wildcard replacement rule can match
several layers, so its declaration alone cannot describe the resulting model.

The [planner overlay](../../../hyper_parallel/codegen/planner_overlay.py) reuses native sharding
rules and suppresses FSDP runtime setup. It can record replicated parameters left outside
communication boundaries. The [plan observation](../../../hyper_parallel/codegen/plan/observation.py)
captures input and output placements, module paths, source classes, inner wrappers and local
compute functions without executing distributed operations.

An outer model factory may still change a module's `forward` after the planner returns. The
[build session](../../../hyper_parallel/codegen/session.py) compares the final methods with the
ones observed during construction before publishing. A factory that returns a different model
root fails generation. The overlays restore the original build hooks on success and on error.

## Source transformations and runtime responsibilities

The [snapshot](../../../hyper_parallel/codegen/snapshot.py) holds the observations in memory.
The emitter maps module paths to their defining classes and uses the Python abstract syntax
tree to locate edits.

### Module replacement

The [replacement pass](../../../hyper_parallel/codegen/inline/replacement_pass.py) uses the
fully qualified names of matched modules to decide which constructors to change. For example,
a normalization rule can cover both `input_layernorm` and `post_attention_layernorm` in each
decoder layer as well as `model.norm`. If only some instances match, rewriting their shared
constructor could affect other layers. The emitter can defer replacement until the model
exists and target the selected paths individually. It also records aliases so that paths
sharing a module can keep sharing its replacement.

### Forward boundaries

The [boundary classifier](../../../hyper_parallel/codegen/plan/boundary_forms.py) examines
the layout changes at the entry and exit of a module. The
[forward emitter](../../../hyper_parallel/codegen/emit/parallel.py) checks whether the source
can express those changes. When several boundaries share one class-level `forward`, they
must agree on its layout contract. Conflicting contracts fail generation.

| Form | Selection and effect on the source |
| --- | --- |
| `identity` | Layouts already agree and no wrapper or local computation is required. Keep the original `forward`. |
| `tp_collective` | The transitions map to tensor-parallel collectives and the method signature and returns allow explicit calls. Emit `all_gather`, `all_reduce` or `reduce_scatter` where needed. |
| `generic` | Delegate redistribution to the instance's `_hp_boundary` when explicit TP calls cannot express the transition or fit the method signature. An inner wrapper also selects this form even if the layouts agree. |
| `region` | A recorded local compute function owns the computation, as in an expert-parallel MoE block. Preserve the selected computation and leave boundary binding to the runtime. |

For example, a tensor-parallel boundary can gather the sequence dimension before computation
and reduce-scatter the result back to that dimension. The [boundary tests](../../../tests/ut/codegen/test_boundary_lowering.py)
check the following generated call order.

```python
x = self._hp_tp.all_gather(x, dim=1)
outputs = self._forward_impl(x)
outputs = self._hp_tp.reduce_scatter(outputs, dim=1)
```

Here `_forward_impl` preserves the local computation. If the plan defers a row-wise bias,
the runtime suppresses it inside that computation and the generated forward adds it once
after the reduction. Adding the bias on every rank before summation would multiply it by
the tensor-parallel degree.

### Runtime binding

The generated files contain model definitions. Callers can use the internal
[generated model builder](../../../hyper_parallel/models/_generated/build_overlay.py) to select
a generated class and avoid applying its constructor replacements twice. The
[runtime binding step](../../../hyper_parallel/models/_generated/phase_c.py) uses a fresh
native plan and live meshes to bind communication helpers and per-instance state. The
standard training scripts do not enter this path.

## Bundle publication

The [artifact manager](../../../hyper_parallel/codegen/manager.py) generates a fresh bundle
on each invocation. The default location for a known model type is
`hyper_parallel/models/<model_type>/generated/`. Use `--output` to keep separate recipes
in separate directories. Publication replaces the entire destination, including any files
left over from an earlier run.

```text
generated/
├── __init__.py
├── modeling_<Model>_gen_npu.py
└── modeling_<Model>_gen_npu.py.diff
```

For a `derived` snapshot, the [bundle emitter](../../../hyper_parallel/codegen/emit/bundle.py)
renders the changes and follows relative imports for remote-code models. A bundle can include
several modeling files, their diffs and supporting files such as `configuration_*.py`.
The emitter updates imports to refer to the generated siblings. It checks Python syntax,
duplicate methods, recursive `_forward_impl` calls and whether recorded wrappers and local
computations appear in the generated sources.

For a `not_required` snapshot, the emitter still writes the model source, a package initializer
and a diff explaining that no patch was required. A replacement alone can require emission
even when there is no communication to insert.

The [publisher](../../../hyper_parallel/codegen/artifact.py) serializes writers with a lock,
stages the files in a sibling directory and replaces the previous bundle as a unit. If the
final rename fails, it attempts to restore the previous directory. The manager writes no
`codegen_meta.json` and performs no signature lookup for reuse. Regenerate after changing
the recipe, model source or replacement rules.

## Usage and verification

The [cropped Qwen3-MoE recipe](../../../examples/training_demo/qwen3_moe/train_parallel_online.yaml)
uses four decoder layers with TP, CP and EP degrees of two. Its factory reads a local
Hugging Face configuration. Replace the example model path with that directory and choose
a dedicated output directory.

```bash
python -m hyper_parallel.codegen --verbose generate \
  --config examples/training_demo/qwen3_moe/train_parallel_online.yaml \
  --model.config_path=/models/Qwen3-30B-A3B \
  --output ./outputs/qwen3_moe/generated
```

Start with the `.diff` file. Compare the normalization, attention and expert replacements
with the recipe's `plan_overrides`, then inspect the corresponding `forward` methods in the
generated Python files. The [Codegen user guide](../../guide/codegen.md) covers installation
and model source requirements.

| Contract | Test coverage |
| --- | --- |
| Entry points and isolation | [CLI arguments](../../../tests/ut/codegen/test_cli.py), [rank selection and child failures](../../../tests/ut/codegen/test_train_sidecar.py), [native training isolation](../../../tests/ut/codegen/test_native_isolation.py) |
| Model observation | [Logical meshes](../../../tests/ut/codegen/test_offline_build.py), [factory completion and hook restoration](../../../tests/ut/codegen/test_model_build_overlay.py) |
| Source and runtime | [Forward structure](../../../tests/ut/codegen/test_generated_structure.py), [live state binding](../../../tests/ut/codegen/test_generated_phase_c.py) |
| Publication | [Fresh emission](../../../tests/ut/codegen/test_snapshot_manager.py), [remote dependencies and complete directory replacement](../../../tests/ut/codegen/test_core_contracts.py) |

These checks establish what Codegen recorded and emitted. A successful sidecar run alone
provides no numerical comparison between native and generated model execution. That comparison
requires explicitly exercising both models with the same weights, inputs and parallel settings.
