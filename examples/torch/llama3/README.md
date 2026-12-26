# Llama3-Style Examples (Torch: TP, FSDP2, and PP)

**English** | [简体中文](README.zh.md)

This directory contains small, runnable Llama3-style training examples for the HyperParallel Torch backend. The examples cover tensor parallelism (TP), sequence parallelism (SP), fully sharded data parallelism (`fully_shard`), and pipeline parallelism (PP).

## Files

| File | Description |
|------|-------------|
| `model.py` | Small Llama3 model and attention implementation. |
| `parallelize.py` | `parallelize_llama3()` TP+SP plan using Colwise/Rowwise parallel styles and sequence sharding. |
| `tensor_parallel_example.py` | TP-only training example on a one-dimensional mesh. |
| `fsdp_tp_example.py` | TP combined with `fully_shard` on a `(dp, tp)` mesh. |
| `pipeline.py` | Pipeline-stage construction and batch-splitting helpers. |
| `pp_example.py` | PP-only training with `Schedule1F1B`. |
| `pp_tp_example.py` | TP+SP applied inside each PP stage. |
| `demo_utils.py` | Distributed initialization and training-loop helpers; examples default to ten steps. |

## Environment

Follow the PyTorch, CANN, and HyperParallel requirements in [`examples/README.md`](../../README.md). Ensure the current checkout is installed or importable, along with `torch` and, on Ascend, `torch_npu`.

```bash
python -c "import hyper_parallel, torch; print(hyper_parallel.__file__, torch.__version__)"
```

## TP only

The process count must equal the TP degree. From the repository root, run the default two-rank example with:

```bash
torchrun --nnodes=1 --nproc_per_node=2 examples/torch/llama3/tensor_parallel_example.py
```

## TP + FSDP (`fully_shard`)

The total rank count is `world_size`. With TP degree `TP` (`LLAMA3_TP_SIZE`, default `2`), the DP/FSDP degree is `world_size / TP`, so `world_size` must be divisible by `TP`. The default four-rank run uses TP=2 and DP=2:

```bash
torchrun --nnodes=1 --nproc_per_node=4 examples/torch/llama3/fsdp_tp_example.py
```

| Variable | Meaning | Default |
|------|------|------|
| `LLAMA3_TP_SIZE` | Tensor-parallel degree | `2` |
| `LLAMA3_DEVICE_TYPE` | Device type, `npu` or `cuda` | `npu` |

## Pipeline parallelism (PP)

`pp_example.py` uses `Schedule1F1B` on a one-dimensional PP mesh. Rank 0 owns the token embedding and the final rank owns the final normalization and output layers. `world_size` must equal `LLAMA3_PP_SIZE` (default `2`):

```bash
torchrun --nnodes=1 --nproc_per_node=2 examples/torch/llama3/pp_example.py
```

The model must have at least one layer per PP stage (`n_layers >= pp_size`). The batch size must be divisible by the micro-batch count; the example uses batch size 8 and 4 micro-batches.

## PP + TP

`pp_tp_example.py` applies the TP+SP plan inside every PP stage on a `(pp, tp)` mesh. `world_size` must equal `LLAMA3_PP_SIZE * LLAMA3_TP_SIZE` (default `2 * 2 = 4`):

```bash
torchrun --nnodes=1 --nproc_per_node=4 examples/torch/llama3/pp_tp_example.py
```

The model must have at least one layer per PP stage. Both `n_heads` and `n_kv_heads` must be divisible by TP, and the sequence length must be divisible by TP.

| Variable | Meaning | Default |
|------|------|------|
| `LLAMA3_PP_SIZE` | Pipeline-parallel degree | `2` |
| `LLAMA3_TP_SIZE` | Tensor-parallel degree | `2` |
| `LLAMA3_DEVICE_TYPE` | Device type, `npu` or `cuda` | `npu` |
| `LLAMA3_NUM_STEPS` | Number of training steps | `10` |

## Constraints and notes

- TP+SP shards activations along sequence dimension 1, so sequence length must be divisible by TP.
- Both attention head counts, `n_heads` and `n_kv_heads`, must be divisible by TP.
- `parallelize_llama3` currently supports `enable_sequence_parallel=True`; the `False` mode is not implemented.
- In the training loop, use `SkipDTensorDispatch` for `loss.backward()` and `optimizer.step()` only; do not wrap the full forward pass.
- `fsdp_tp_example.py` sets the DTensor reduction operation to sum. Its ranks use identical random batches to smoke-test the combined stack; this is not a strict single-device numerical baseline.
- These examples use a small educational `Llama3DemoConfig`; numerical results and performance describe this repository's implementation.

All examples use ten training steps by default; set `LLAMA3_NUM_STEPS` to change the count.
