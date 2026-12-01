# Ordinary LoRA through Hyper model construction

Install the optional dependency with `pip install -e '.[peft]'`. The tested combination is
Torch/torch_npu 2.12.0, Transformers 5.24.1 and PEFT 0.18.1.

## Build and train

Use the existing model facade and pass a plain mapping through `peft_config`:

```python
import torch
from hyper_parallel.models import HyperAutoModelForCausalLM

model = HyperAutoModelForCausalLM.from_pretrained(
    "/path/to/base-checkpoint",
    peft_config={
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "r": 8,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "seed": 42,
    },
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
Not selecting `peft_config` preserves the existing construction path and does not import PEFT.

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
To initialize a new Hyper build from a Hyper-exported adapter, add
`adapter_path: /path/to/adapter` to the `peft_config` mapping. The in-place loader checks all names and
shapes before copying into live storage. It requires Hyper's `lora_manifest.json`; importing arbitrary
third-party adapters without this manifest is outside the current contract.

The versioned manifest checks adapter settings, canonical targets/shapes, base configuration and declared
base source. It does not hash all base weights. Retain the same base checkpoint/revision for reload.
Native DCP loading also rejects a checkpoint missing any expected adapter tensor. Do not use full HF
weight export as an adapter export, and do not merge the live distributed model for export.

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

See [lora_development.md](lora_development.md) for incremental verification and recorded acceptance results.
The acceptance suite covers explicit native FSDP wrapping in FP32/BF16 and automatic meta/FSDP construction
through `distributed_setup` in BF16. Each compares 20 steps against upstream PEFT and checks ten steps of
checkpoint continuation. CPU tests additionally cover full recomputation with a frozen base. These tests
use a two-layer scratch Qwen3-MoE with sequence length 16; they do not establish full-model convergence.
