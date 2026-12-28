# Optimize a training recipe for multiple devices

Start with the bundled [Qwen2.5-7B recipe](../../../tests/ut/auto_parallel/parallelize/qwen2_5_7b_single.yaml).
You can generate and inspect an eight-device configuration on a CPU machine
without downloading model weights or training data. Only the optional training
step requires Ascend hardware.

## 1. Check your environment

Run the commands below from the **HyperParallel repository root**, where
`tests/` and `hyper_parallel/` are visible. The example YAML lives in the
source checkout. If you are setting up a new environment, follow the
[installation guide](../../../docs/installation.md) first.

With PyTorch and the project dependencies installed, install this checkout
in editable mode and check that Python can find the command.

```bash
python -m pip install -e .
python -m hyper_parallel.auto_parallel.parallelize --help
```

## 2. Generate an eight-device configuration offline

Copy this command into your shell. It reads the model dimensions from the
example YAML and searches for a layout for eight A2 devices with 64 GB each.

```bash
HF_HUB_OFFLINE=1 python -m hyper_parallel.auto_parallel.parallelize \
    --yaml tests/ut/auto_parallel/parallelize/qwen2_5_7b_single.yaml \
    --cards 8 --device A2 --device-memory-gb 64 \
    --no-census --out-dir /tmp/qwen2_5_7b_8cards
```

`HF_HUB_OFFLINE=1` prevents Hub downloads for this command. If the checkpoint
configuration is missing from the local cache, a warning about falling back
to `model.config_overrides` is expected. The example supplies those dimensions.
`--no-census` skips per-layer analysis, so the memory estimate may be low.

## 3. Inspect the output

```bash
ls /tmp/qwen2_5_7b_8cards
cat /tmp/qwen2_5_7b_8cards/report.md
cat /tmp/qwen2_5_7b_8cards/train_parallel.yaml
```

| File | What to check |
| --- | --- |
| `report.md` | Device count, memory budget, selected strategy, warnings and local checks |
| `train_parallel.yaml` | The new `accelerator`, `fsdp_config` and `activation_checkpoint` settings |
| `launch.sh` | The process count and the path to the generated YAML |

For example, you might see these lines in the report.

```text
- dp=1 tp=2 pp=4 cp=1 ep=1
- batch: global=8 micro=1 micro_batch_num=8
```

Here, tensor parallelism (TP) splits each pipeline stage across two devices.
Pipeline parallelism (PP) splits the model into four stages. Together they use
all eight devices, leaving one data-parallel replica (DP). The job accumulates
eight micro-batches of one sample to reach a global batch size of eight.
Context parallelism (CP) and expert parallelism (EP) are inactive in this layout.
The search may choose a different layout for your environment.

**The preview is complete.** The command leaves the single-device recipe
unchanged and does not start training.

## 4. Optional: run the example on eight A2 devices

The next command starts a real training job. Use a host with eight available
A2 devices, a configured CANN and torch-npu environment, and access to the
Qwen2.5-7B weights, tokenizer and WikiText dataset. The example sets
`training.max_steps` to 3. Review warnings first. Local checks cannot confirm
that training will fit in memory or that all model operations support the layout.

```bash
bash /tmp/qwen2_5_7b_8cards/launch.sh
```

## Use your own recipe

Start with a single-device or distributed AutoModels `train.yaml`. Keep your model,
dataset, dataloader and optimizer in that file. Set `training.global_batch_size`
and `dataset.data_config.max_seq_len` to positive integers. The micro-batch
size defaults to one.

```bash
python -m hyper_parallel.auto_parallel.parallelize --yaml train.yaml --cards 8
```

By default, the command writes to `parallel_8cards/` beside `train.yaml`.
It assumes A2 devices with 64 GB each and reserves 10 GB per device. Use
`--device`, `--device-memory-gb` and `--memory-reserve-gb` to match your hardware.
Leave out `--no-census` to enable per-layer analysis when the model configuration
is available. Multi-node runs require full nodes.

### Re-optimize a distributed recipe in place

For example, run the following after the eight-device preview to target four
A2 devices. This replaces the YAML, script and report in the same directory.
Choose a different `--out-dir` to keep the earlier outputs.

```bash
HF_HUB_OFFLINE=1 python -m hyper_parallel.auto_parallel.parallelize \
    --yaml /tmp/qwen2_5_7b_8cards/train_parallel.yaml \
    --cards 4 --device A2 --device-memory-gb 64 \
    --no-census --out-dir /tmp/qwen2_5_7b_8cards
```

The search keeps the model, data, optimizer, sequence length and global batch
size. It replaces the old parallel degrees, FSDP shard sizes and activation
checkpoint choices. It uses the default uniform pipeline schedule, disables
loss parallelism and resets vocabulary parallelism to one. Sequence parallelism
follows the tensor parallel degree. If the original micro-batch size cannot fit,
the search may retry with a micro-batch size of one. Check the new report before
launching.

### Python API

```python
from hyper_parallel.auto_parallel.parallelize import parallelize

result = parallelize(
    "train.yaml", cards=8, device="A2", device_memory_gb=64, out_dir="parallel_8cards"
)
print(result.paths)
```
