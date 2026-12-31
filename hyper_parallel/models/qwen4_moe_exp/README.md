# Qwen4-MoE

English | [中文](README.zh.md)

The [local model](modeling_qwen4_moe.py) builds both the text decoder
(`qwen4_moe_text`) and the image-text model (`qwen4_moe`). Pass `model_factory=build_model` to select the local decoder, MoE and hyper-connection
forward paths. Omitting the factory selects the stock HF model. The adapter rebuilds text
and vision rotary buffers after meta construction. Persistent PLE hash tables
and offsets come from the checkpoint. Transformers handles numbered n-gram
shards and the fused expert layout. The main model excludes separate MTP weights.

The factory uses HP gated delta and sparse attention, gated residuals, routing,
grouped experts, SwiGLU and the LM head. Local PLE and vision blocks use HP
operators. Transformers provides configuration, checkpoint conversion, input
preprocessing and output handling. Use unpadded, unpacked batches with
`use_cache=False`. The demo selects native HP convolution, GDN and RoPE for
dilated PLE and small head dimensions. Other operators use backend dispatch.

## Run a small training example

The default repository lock uses Transformers 5.19, which lacks this family.
Use Python 3.12 in a separate environment with the example's version override.
The override deliberately supersedes the base package's Transformers upper bound.
For Ascend, use a matching TorchNPU and CANN environment.

```bash
demo=examples/training_demo/qwen4_moe_exp
uv --no-config venv --python 3.12 .venv-qwen4
source .venv-qwen4/bin/activate
uv --no-config pip install --overrides "$demo/override.txt" -e . torch==2.10.0 pytest
OMP_NUM_THREADS=2 python "$demo/train.py" --steps 3 --output /tmp/qwen4-tiny
python "$demo/train.py" --checkpoint /tmp/qwen4-tiny --steps 1
python -m pytest -q tests/ut/models/qwen4_moe_exp
```

The [example](../../../examples/training_demo/qwen4_moe_exp/train.py) trains two
layers on one synthetic batch. It exercises linear and indexed attention,
hyper-connections, PLE and routed/shared experts. Reloading starts a fresh
optimizer. The tiny run checks functionality only.

## Published checkpoint

Download just the configuration and index for a memory-light layout check.

```bash
hf download Qwen/Qwen4-35B-A3B config.json model.safetensors.index.json --local-dir /tmp/qwen4-layout
python examples/training_demo/qwen4_moe_exp/check_layout.py /tmp/qwen4-layout
```

For a complete local multimodal checkpoint, use the image-text entry point on
a host with enough memory for all weights and conversion buffers.

```python
from hyper_parallel.models import HyperAutoModelForImageTextToText
from hyper_parallel.models.qwen4_moe_exp.modeling_qwen4_moe import build_model

model = HyperAutoModelForImageTextToText.from_pretrained(
    "/path/to/Qwen4-35B-A3B", model_factory=build_model, attn_implementation="eager",
    config_overrides={"text_config": {"use_cache": False}}, local_files_only=True, trust_remote_code=False,
)
```

The [layout check](../../../examples/training_demo/qwen4_moe_exp/check_layout.py)
matched 1,435 released entries, including 128 PLE shards, and excluded 31 MTP
entries. It checks names and shard coverage only. CPU tests cover a small
image input, native text parity and local checkpoint loading. The text demo
also ran on one Ascend 910B3 with TorchNPU grouped matmul, token permutation,
SwiGLU and RMSNorm. The single-device example does not exercise distributed training.

## Fine-tune conversations with VLMTrainer

The [recipe](recipes/train_vl.yaml) launches `VLMTrainer` through
[train_vl.py](../../../scripts/train_vl.py).
`HyperAutoModelForImageTextToText.from_pretrained` passes the checkpoint
configuration to the local `build_model` factory. Both the vision encoder
and language decoder are loaded. Text-only conversations skip the vision
forward pass. Omni supervises the final assistant reply and masks prompt
and image positions.

Install `datasets`, Pillow and a torchvision build matching PyTorch.
Use a complete local checkpoint and prepare a separate processor directory
from the same revision, including its `tokenizer-compat` files.
The recipe selects the native `Qwen3VLProcessor` in Transformers 5.27.1
with remote code disabled.

```bash
export MODEL_DIR=/path/to/Qwen4-35B-A3B
export PROCESSOR_DIR=/path/to/new-processor-directory
mkdir -p "$PROCESSOR_DIR"
cp "$MODEL_DIR"/{config,processor_config,preprocessor_config,video_preprocessor_config}.json "$PROCESSOR_DIR/"
cp "$MODEL_DIR"/tokenizer-compat/{tokenizer.json,tokenizer_config.json,chat_template.jinja} "$PROCESSOR_DIR/"
```

Store one complete conversation per JSONL line. A text-only example follows.

```json
{"messages":[{"role":"user","content":[{"type":"text","text":"What is the capital of France?"}]},{"role":"assistant","content":[{"type":"text","text":"Paris."}]}]}
```

For image-text conversations, Omni resolves relative image paths from the JSONL file's directory.

```json
{"messages":[{"role":"user","content":[{"type":"image","image":"scene.png"},{"type":"text","text":"Describe the scene."}]},{"role":"assistant","content":[{"type":"text","text":"A boat on a lake."}]}]}
```

Use one unpadded, unpacked example per microbatch. The expanded sequence,
including image tokens, must fit within `max_seq_len`. Keep the modality
consistent across FSDP ranks at each step so that vision collectives run
in the same order. Separate text and image-text files are one way to do this.
Adjust `training.max_steps` (default limit of 100 steps) for the available
data and match the global batch size to the data parallel degree.

```bash
torchrun --standalone --nproc-per-node=8 scripts/train_vl.py \
  hyper_parallel/models/qwen4_moe_exp/recipes/train_vl.yaml \
  --model.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.model_assets.pretrained_model_name_or_path="$PROCESSOR_DIR" \
  --dataset.data_path=/path/to/messages.jsonl
```

The example uses eight-way FSDP, BF16 computation, FP32 gradient reduction
and full activation checkpointing. The standard loader combines the 128
published n-gram shards into a resident PLE table. The recipe freezes only
this table through `model.freeze_config`. Remove that setting to train the
table as well. The full BF16 table takes about 38.15 GiB per device during
the FSDP all-gather, even when frozen.

The recipe enables `optimizer.swap.enabled` to move eligible AdamW moments
to host memory between updates. Budget about 264 GiB across the eight ranks
for two FP32 moments of the trainable parameters, plus room for checkpoint
conversion and staging buffers. These estimates use the published model
shapes. Verify memory headroom on the target hardware before a full run.
