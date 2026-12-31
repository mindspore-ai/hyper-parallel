# HyperParallel Model Training

**English** | [简体中文](README.zh.md)

HyperParallel model training provides YAML-driven text and multimodal trainers. `parse_training_args()` parses YAML and CLI dotted overrides into `TrainerConfig`; `TextTrainer` or `VLMTrainer` then builds the training components and runs training according to that configuration. HyperParallel Core provides the underlying distributed tensors, model sharding, and collective communication.

## Entry Points

- See the [Installation Guide](../../docs/installation.md) for installation requirements, source build options, and CANN and communication environment configuration.
- See the [Project Quick Start](../../README.md#-quick-start) for training launch instructions.

For numerical validation and checkpoint recovery acceptance when integrating a new Hugging Face or custom model, see the [Model Integration Validation Guide](../../docs/guide/trainer/model_integration_validation.md).

## TrainerConfig Configuration

The current main Trainer path uses the following configuration sections in [`TrainerConfig`](../trainer/config/trainer.py#L47-L114):

| Configuration field | Purpose | Related documentation |
|---------------------|---------|-----------------------|
| `model` / `peft` | Model construction entry point, pretrained weights, dtype, attention implementation, and PEFT | — |
| `training` | Training steps, batches, random seed, gradient clipping, logging, and evaluation intervals | — |
| `accelerator` / `fsdp_config` | Parallel topology and FSDP/HSDP parameter sharding | — |
| `mixed_precision` | Trainer mixed-precision switches | — |
| `plan_overrides` | Replace model components or override parallel plans using module matching rules | — |
| `activation_checkpoint` | Activation recompute and swap | [Activation Checkpoint](../../docs/guide/activation_checkpoint.md) |
| `compile` | Model compilation | — |
| `dataset` / `dataloader` | Model assets, sample transformation, dataset reading, batch assembly, and model inputs | [Dataset / DataLoader](../data/README.md) |
| `loss_fn` / `optimizer` / `lr_scheduler` | Loss computation, parameter groups, optimizers, and learning rate policies | — |
| `checkpoint` | Save and restore models, optimizers, and training progress | [Distributed Checkpoint](../../docs/guide/high_availability/distributed_checkpoint.md) |
| `debug` / `profiler` / `wandb` | Data and numerical checks, profiling, and training metric reporting | — |

See [YAML Trainer Configuration](../../docs/guide/trainer/yaml_config.md) for field parsing, `Target`, and CLI dotted override rules, and the [Extension Guide](../../docs/guide/trainer/custom_component.md) for integrating external components.

## Declaring initializers

Set `ModelAdapterSpec.initialization` to a function returning an [InitializationPolicy](initialization.py).
It reads the source model before replacement and names targets in the final logical model.
Return `None` to keep the original initialization path. See [Kimi K3](kimi_k3/kimi_k3_spec.py)
and [Qwen3.5 text](qwen3_5/components/initialization.py).

Components can declare defaults relative to themselves through `initialization_rules()` or
`ModuleFamily.initialization`. For example, a component with three parameters could use

```python
from hyper_parallel.components.modules import initialization as init_rules

def initialization_rules(self):
    return {
        "proj.weight": init_rules.normal(mean=0.0, std=self.config.initializer_range),
        "proj.bias": init_rules.zeros(),
        "A_log": init_rules.uniform(a=0.01, b=16.0, take_log=True),
    }
```

[These declarations](../components/modules/initialization.py) also support `ones()` and `constant(value=...)`.
Model overrides take precedence over source rules, component defaults and leaf defaults, in that order.
The plan writes a tied tensor once after materialization and clears the embedding padding row on its owning shard.
Loaded and externally owned tensors are preserved.

For a formula based on shape or depth, compute its arguments and return a built-in declaration.
For other operations, `init_rules.custom(nn.init.orthogonal_)` accepts a callable such as a PyTorch initializer.
It must fill only the supplied tensor in place under `no_grad`, keep its storage and layout, and return it or `None`.
Avoid capturing model state and reuse one declaration for tied names. Custom initializers accept ordinary tensors
by default. Use `init_rules.custom(fn, supports_dtensor=True)` only if `fn` handles the DTensor directly,
including shard placement and random draws. The framework does not gather weights or roll back callback writes.

## Module Structure

```text
hyper_parallel/
├── models/          # Model-family adapters and recipes/train.yaml, public entry points, and _transformers construction
├── trainer/         # YAML parsing, TrainerConfig, component construction, training loops, and lifecycle
├── components/      # Optimizers, losses, checkpoints, high-performance modules/functional, and quantization
├── data/            # Dataset reading, sample transformations, and dataloaders
└── distributed/     # Distributed model construction, parallel plan application, and activation management
```

Each model family's replacement factories, CP/EP rules, and training entry points reside under `models/<family>/`. The repository currently ships `models/qwen3_moe/recipes/train.yaml`, `models/deepseek_v32/recipes/train.yaml`, `models/kimi_k26/recipes/train.yaml`, and `models/qwen3_omni/recipe/qwen3_omni_single.yaml`. The Kimi-K2.6 multimodal recipe targets four SuperPoDs / 512 devices; see the [Kimi-K2.6 model-family guide](kimi_k26/README.md). The Qwen3-Omni multimodal MoE recipe targets a single node / 8 devices (ScienceQA SFT); see the [Qwen3-Omni model-family guide (Chinese)](qwen3_omni/readme.md).
