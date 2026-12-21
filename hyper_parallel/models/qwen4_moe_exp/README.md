# Qwen4-MoE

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
from hyper_parallel.models._transformers import HyperAutoModelForImageTextToText
from hyper_parallel.models.qwen4_moe_exp.modeling_qwen4_moe import build_model

model = HyperAutoModelForImageTextToText.from_pretrained(
    "/path/to/Qwen4-35B-A3B", model_factory=build_model, attn_implementation="eager",
)
```

The [layout check](../../../examples/training_demo/qwen4_moe_exp/check_layout.py)
matched 1,435 released entries, including 128 PLE shards, and excluded 31 MTP
entries. It checks names and shard coverage only. CPU tests cover a small
image input, native text parity and local checkpoint loading. The text demo
also ran on one Ascend 910B3 with TorchNPU grouped matmul, token permutation,
SwiGLU and RMSNorm. Full-weight execution, TP, CP, EP and multi-device FSDP
remain unverified.
