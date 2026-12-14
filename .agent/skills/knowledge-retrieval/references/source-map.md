# Repository Knowledge Map

## Repository sources

Start with the [repository conventions](../../../../AGENTS.md), the
[workflow catalog](../../../AGENTS.md) and the applicable [rules](../../../rules/).
Check [public exports](../../../../hyper_parallel/__init__.py), the
[feature status](../../../../docs/feature_status.md) and [API docs](../../../../docs/api/)
against the selected revision. Trace a runnable [example](../../../../examples/)
through its caller to the implementation and tests.

### Training, inference and integration

| Question | Implementation | Tests or runnable example |
|---|---|---|
| Which Trainer runs the workload? | [Launch scripts](../../../../scripts/) → [text, VLM and DiT trainers](../../../../hyper_parallel/trainer/) → [runtime](../../../../hyper_parallel/trainer/runtime/) | [Trainer UT](../../../../tests/ut/trainer/) and [training demos](../../../../examples/training_demo/) |
| Where is an option interpreted? | [Configuration, parsing and resolution](../../../../hyper_parallel/trainer/config/) → [callbacks](../../../../hyper_parallel/trainer/callbacks/) and [monitor](../../../../hyper_parallel/trainer/runtime/monitor/) | [Monitor diagnostics](../../../../docs/trainer_monitor_diagnostics.md) and [override tests](../../../../tests/ut/trainer/test_config_overrides.py) |
| Where are tokens packed and distributed? | [Data pipelines](../../../../hyper_parallel/data/) → [batching](../../../../hyper_parallel/data/batching/) and [distributed loading](../../../../hyper_parallel/data/distributed/) | [Data UT](../../../../tests/ut/data/) and [distributed data ST](../../../../tests/torch/distributed_data/) |
| Which adapter owns a model? | [Model guide](../../../../hyper_parallel/models/README.md), [registry](../../../../hyper_parallel/models/registry.py), [adapter contract](../../../../hyper_parallel/models/adapter_spec.py), [Transformers builder](../../../../hyper_parallel/models/_transformers/model_builder.py) and [Diffusers](../../../../hyper_parallel/models/_diffusers/) | [Models](../../../../tests/ut/models/) and [build and sharding paths](../../../../tests/ut/auto_models/) |
| How is generated code produced? | [Code generation CLI](../../../../hyper_parallel/codegen/cli.py), [plans](../../../../hyper_parallel/codegen/plan/) and [emission](../../../../hyper_parallel/codegen/emit/) | [Codegen UT](../../../../tests/ut/codegen/) |
| Which operator runs? | [Component modules](../../../../hyper_parallel/components/modules/), [functional APIs](../../../../hyper_parallel/components/functional/) and [OpSelect catalog and registry](../../../../hyper_parallel/components/ops/) | [Components UT](../../../../tests/ut/components/) and [op ST](../../../../tests/torch/ops/) |
| How is a model compiled? | [Compiler](../../../../hyper_parallel/compile/compiler.py), [tracing](../../../../hyper_parallel/compile/tracer/), [pass configuration](../../../../hyper_parallel/compile/pass_config.py) and [passes](../../../../hyper_parallel/compile/passes/) | [Compile UT](../../../../tests/ut/compile/) and [ST](../../../../tests/torch/compile/) |
| Which layout should be tried? | [Auto-parallel](../../../../hyper_parallel/auto_parallel/) includes [config adapter](../../../../hyper_parallel/auto_parallel/config_adapter/), [`sapp_nd`](../../../../hyper_parallel/auto_parallel/sapp_nd/), [PPB](../../../../hyper_parallel/auto_parallel/sapp_ppb/) and [offload planning](../../../../hyper_parallel/auto_parallel/hyper_offload/) | [Search UT](../../../../tests/ut/auto_parallel/) and [ST](../../../../tests/torch/auto_parallel/) |
| How do jobs recover? | [High availability](../../../../hyper_parallel/high_availability/) and [worker recovery](../../../../hyper_parallel/trainer/runtime/worker_recovery.py) | [Recovery UT](../../../../tests/ut/high_availability/) and [ST](../../../../tests/torch/high_availability/) |
| How do prediction and generation differ? | [Generation, KV cache and sampling](../../../../hyper_parallel/infer/) and [prediction](../../../../hyper_parallel/infer/predict/) | [Inference UT](../../../../tests/ut/infer/), [generation](../../../../examples/generate/) and [prediction](../../../../examples/predict/) |
| What belongs to a host framework? | [Integrations](../../../../hyper_parallel/integration/) for LlamaFactory, Torch, VeOmni and verl | [Integration UT](../../../../tests/ut/integration/) and [Torch integration suites](../../../../tests/torch/integration/) |
| Where is validation tooling? | [Dry run](../../../../hyper_parallel/tools/dryrun/) and [model integration](../../../../hyper_parallel/tools/model_integration/) | [Tools UT](../../../../tests/ut/tools/) and [integration checks](../../../../tests/ut/model_integration/) |

### Distributed execution

Follow [strategy assembly](../../../../hyper_parallel/distributed/) from
[mesh](../../../../hyper_parallel/distributed/mesh.py) and [plan](../../../../hyper_parallel/distributed/plan.py)
to [application](../../../../hyper_parallel/distributed/apply.py) and the
[builder](../../../../hyper_parallel/distributed/_builder/). Inspect
[distributed UT](../../../../tests/ut/distributed/) for composition constraints.
For Trainer layouts, `resolve_parallel_layout` derives DP as `world_size / (TP × CP × PP)`.
EP partitions the ranks in a stage. Check dense and expert shard widths separately.

| Area | Implementation | Tests |
|---|---|---|
| DeviceMesh, DTensor, placements and redistribution | [DTensor](../../../../hyper_parallel/core/dtensor/) | [Layout UT](../../../../tests/ut/core/dtensor/), [redistribution UT](../../../../tests/ut/core/test_tensor_redistribution.py) and [DTensor ST](../../../../tests/torch/dtensor/) |
| Operator sharding | [Dispatch](../../../../hyper_parallel/core/shard/_op_dispatch.py), [implementations](../../../../hyper_parallel/core/shard/ops/) and [YAML](../../../../hyper_parallel/core/shard/ops/yaml/) | [Operator UT](../../../../tests/ut/core/shard/ops/), [case framework](../../../../tests/shard_ops/framework/) and [ST](../../../../tests/torch/shard/ops/) |
| Tensor parallelism | [Module API and styles](../../../../hyper_parallel/core/tensor_parallel/) and [distributed helpers](../../../../hyper_parallel/distributed/tensor_parallel/) | [TP UT](../../../../tests/ut/core/tensor_parallel/) and [ST](../../../../tests/torch/tensor_parallel/) |
| Expert, context and encoder parallelism | [Expert routing](../../../../hyper_parallel/distributed/expert_parallel/), [context execution](../../../../hyper_parallel/distributed/context_parallel/) and [encoder execution](../../../../hyper_parallel/distributed/encoder_parallel/) | [EP](../../../../tests/torch/expert_parallel/), [CP](../../../../tests/torch/context_parallel/) and [encoder ST](../../../../tests/torch/encoder_parallel/) |
| FSDP and HSDP | [Adapter](../../../../hyper_parallel/distributed/_builder/fsdp_adapter.py) and [sharding runtime](../../../../hyper_parallel/core/fully_shard/) | [FSDP UT](../../../../tests/ut/core/fully_shard/) and [ST](../../../../tests/torch/fully_shard/) |
| Pipeline parallelism | [Model partition](../../../../hyper_parallel/models/pipeline.py), [schedules, stages and P2P](../../../../hyper_parallel/core/pipeline_parallel/) | [Pipeline UT](../../../../tests/ut/core/pipeline_parallel/) and [ST](../../../../tests/torch/pipeline_parallel/) |
| Recompute and swap | [Plan and wrapper installation](../../../../hyper_parallel/distributed/activation_checkpoint.py) and [activation memory](../../../../hyper_parallel/core/activation_memory/) | [Activation UT](../../../../tests/ut/core/activation_memory/) and [ST](../../../../tests/torch/activation_memory/) |
| Optimizer and offload | [Builders and mixed precision](../../../../hyper_parallel/components/optim/) and [optimizers](../../../../hyper_parallel/core/optimizer/) | [Optimizer UT](../../../../tests/ut/core/optimizer/) and [swap ST](../../../../tests/torch/swap_optimizer/) |
| Checkpoint I/O | [Format adapters and weight mapping](../../../../hyper_parallel/components/checkpoint/) and [distributed checkpoint](../../../../hyper_parallel/core/distributed_checkpoint/) | [Checkpoint UT](../../../../tests/ut/core/distributed_checkpoint/) and [ST](../../../../tests/torch/distributed_checkpoint/) |
| Process groups and communication | [Group lifecycle](../../../../hyper_parallel/collectives/cc.py), [collectives](../../../../hyper_parallel/core/utils/communication.py) and [DTensor helpers](../../../../hyper_parallel/core/dtensor/_utils.py) | [Collectives UT](../../../../tests/ut/collectives/) and [process group ST](../../../../tests/torch/process_group/) |

## Official external sources

Use external sources when the repository does not answer the question.

| Question | Source |
|---|---|
| Framework documentation | HyperParallel and PyTorch documentation for the installed versions |
| Operator or CANN behavior | Official Ascend documentation and operator repositories |
| Released model architecture | Upstream model repository, including Hugging Face configuration |

## Common lookup paths

| Question | Search path |
|---|---|
| How is an option configured? | Find its field in `hyper_parallel/trainer/config/**`, then inspect runnable recipes. |
| Is a feature supported? | Check `docs/feature_status.md` and relevant documentation, then verify the implementation. |
| What does an error mean? | Search the exact message in skill references and then at its raise site. |
| What is the module contract? | Read the corresponding unit-test names and assertions. |
| Why is it implemented this way? | Read docstrings and the owning skill's design references. |

## Evidence requirements

- If documentation conflicts with implementation, report the conflict and
  use the implementation to describe current behavior.
- A matching line is a lead. Read the complete definition or test before
  answering.
- State when a capability cannot be found; do not invent an API.
