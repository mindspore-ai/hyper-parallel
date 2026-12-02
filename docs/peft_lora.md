# Ordinary LoRA through Hyper model construction

LoRA is implemented natively in Hyper with ordinary Torch modules. No external `peft` package is
required for construction, training, unit tests or adapter transport. The historical `peft` configuration
and package names remain compatible; they name a capability, not a third-party runtime dependency.
The tested environment uses Torch/torch_npu 2.12.0 and Transformers 5.24.1.

## Build and train

Use the existing model facade and pass a mapping or Hyper-owned `LoraConfig` through `peft_config`:

```python
import torch
from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.components.peft import LoraConfig

model = HyperAutoModelForCausalLM.from_pretrained(
    "/path/to/base-checkpoint",
    peft_config=LoraConfig(
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        r=8,
        lora_alpha=8,
        lora_dropout=0.0,
        seed=42,
    ),
    torch_dtype=torch.float32,
    model_init_dtype="float32",
    local_files_only=True,
)
```

For distributed construction, pass the same `distributed_setup` used by existing Hyper examples.
The Trainer already forwards its top-level `peft` mapping to this facade. Injection occurs after module
replacement/freezing and before layout/FSDP. Only A/B parameters are trainable; the model root remains
the original model. Target lists match module names/suffixes; a string is a full-match regular expression.
Targets must resolve to `nn.Linear` modules. Inspect the final replaced model's projection names when
using an optimized attention implementation: that implementation must call the adapted modules.

Ordinary LoRA supports one adapter, bias `none` and standard initialization. A uses a deterministic,
isolated CPU generator; B starts at zero. Existing pretrained base keys are mapped to `base_layer`
and strictly checked. Missing base tensors remain errors. Unsupported LoRA variants fail explicitly.
Not selecting `peft_config` preserves the existing construction path. The native `LoraLinear` keeps
`base_layer` parameter identities, creates only A/B, and evaluates `base(x) + (alpha/r) * B(A(dropout(x)))`.
Neither the training loop nor the FSDP/optimizer implementations change.

Model construction continues to use the established `HyperAutoModelForCausalLM` and its existing
`from_pretrained` / `from_config` inputs, native HF forward outputs and device selection. LoRA is selected
through the existing `peft_config` / Trainer `peft` configuration. No extra HF-style facade or separate
device policy is introduced.

## Metadata and adapter weight access

Construction metadata and tensor state have separate accessors:

```python
from hyper_parallel.components.peft.injection import get_lora_build_state
from hyper_parallel.components.peft.state_dict import get_peft_model_state_dict

build_state = get_lora_build_state(model)
adapter_weights = get_peft_model_state_dict(model, adapter_name="default")
```

`get_lora_build_state` returns the configuration, canonical names and global shapes recorded on the model,
or `None` when LoRA is absent. Materialization reads this metadata from the model, so its original function
signature does not acquire a LoRA-specific parameter. Initializing missing A/B remains separate from
extracting their values; strict base checkpoint checks are preserved.

`get_peft_model_state_dict` is native Hyper code. It selects only the named adapter's A/B entries, including
frozen adapters, and strips the adapter-name suffix while preserving the module hierarchy. An optional
`state_dict=` accepts caller-provided canonical model state. Selection does not initialize, copy or gather
tensors; sharded entries remain sharded. Keys keep the model's native prefix. For standard adapter files,
use the export function below, which gathers only the selected tensors and adds the interchange prefix.

## Checkpoints and adapter exchange

For Trainer-controlled adapter checkpoints, configure:

```yaml
peft:
  target_modules: [q_proj, k_proj, v_proj, o_proj]
  r: 8
  lora_alpha: 8
checkpoint:
  save_ckpt: true
  is_peft: true
  is_async: false
  save_optimizer: true
  save_train_state: true
  save_extra_state_per_rank: true
  save_peft_adapter: true
  save_hf_weights: false
```

`is_peft` selects the existing trainable-only DCP payload. `save_peft_adapter` additionally writes a
standard PEFT `adapter/` directory. DCP restores optimizer/progress/RNG through the existing Trainer
mechanism; exported adapters contain weights and configuration only. For manual export, every
participating rank calls:

```python
from hyper_parallel.components.peft.state_dict import export_lora_adapter
export_lora_adapter(model, "/path/to/adapter")
```

Export gathers only A/B tensors. Standard PEFT can load this export using the corresponding base model.
An adapter export contains only the standard files:

```text
adapter/
├── adapter_config.json
└── adapter_model.safetensors
```

To load a standard ordinary Linear adapter, pass `peft_config={"adapter_path": "/path/to/adapter"}`
through the existing Hyper model entry. Construction reads the targets, rank, alpha and dropout from
`adapter_config.json`, installs the adapter before sharding, then loads its tensors after materialization.
Explicit runtime settings such as `adapter_name` and `seed` can be supplied in the same mapping.
Safetensors is preferred; a legacy `adapter_model.bin` is also accepted using Torch's weights-only reader.
No additional metadata file or third-party adapter package is required.

`LoraConfig.from_pretrained(directory)` reads configuration only; `save_pretrained(directory)` writes
configuration only. Use `export_lora_adapter` to save trained weights and configuration together, or
`load_lora_weights(model, directory)` to restore weights into an already built matching adapter.
The loader validates numerical configuration, effective target modules, all tensor names and shapes
before copying into live storage. Unsupported active variants are rejected; unrecognized wire metadata
emits a warning. Runtime configuration mappings remain strict about unknown options.

The declared base source is informational: moving a copy of the base checkpoint does not invalidate an
adapter. Select the correct base checkpoint/revision when loading; no base-weight hash is inferred.
Native DCP checkpoints also write `adapter_config.json` alongside their existing payload. Resume checks
the standard configuration and DCP's own tensor-name/shape metadata before restoring model or optimizer
state. Do not use full HF weight export as an adapter export, or merge the live distributed model.

## Compatibility and validation scope

The first implementation covers ordinary floating-point Linear LoRA and the FSDP lifecycle.
TP, CP, EP and PP sizes must be one. Codegen, recovery bootstrap, external model state and asynchronous
LoRA checkpointing are rejected. Quantized LoRA, expert-parameter LoRA, multiple adapters and DoRA
are outside this implementation. HSDP, other replacement combinations and graph compilation require
their own numerical qualification before production use.

The only new loading interface is an optional exact-name initialization mapping on the private checkpoint
finalizer. It is necessary to initialize newly inserted A/B tensors while preserving strict base-key checks.
It does not weaken the materialization hooks' prohibition on changing parameter storage. The only new
Trainer checkpoint option is `save_peft_adapter`, appended to preserve positional configuration arguments.
No distributed tensor, FSDP, optimizer, Trainer loop or parallel-strategy interface is changed.

Validation covers 115 CPU regression tests and three two-rank Ascend cases.
The acceptance suite covers explicit native FSDP wrapping in FP32/BF16 and automatic meta/FSDP construction
through the existing Hyper model entry in BF16. Each compares 20 steps against an independent explicit matrix-formula
reference and checks ten steps of checkpoint continuation. CPU tests additionally cover full recomputation
with a frozen base. These tests
use a two-layer scratch Qwen3-MoE with sequence length 16; they do not establish full-model convergence.
An external-library numerical oracle may be run separately outside this repository; it is not a package
or test-suite dependency.
