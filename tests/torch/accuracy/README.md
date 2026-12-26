# Llama3 Numerical Tests for Parallel Configurations

**English** | [简体中文](README.zh.md)

This directory compares the Llama3-style demo's single-device baseline with TP+FSDP training by checking the loss at every step. The local `model.py` and `parallelize.py` copies keep the torchrun worker self-contained.

## Files

| File | Description |
|------|-------------|
| `model.py` | Self-contained small Llama3 model used by the accuracy worker. |
| `parallelize.py` | TorchTitan-style TP+SP configuration. |
| `_test_llama3_accuracy.py` | torchrun worker for the single-device and TP+FSDP cases. |
| `test_llama3_accuracy.py` | Pytest launchers for the worker cases. |

## Numerical alignment

Each case trains for 10 steps and checks every loss with `rtol=1e-3, atol=1e-3`. The distributed and single-device trajectories align through these measures:

1. Every rank builds the model from the same seed; rank 0 broadcasts parameters and buffers so initialization is identical.
2. Every worker generates the same `(tokens, targets)` batch from a fixed seed, then rank 0 broadcasts it to all ranks.
3. Each rank computes sum-reduction cross-entropy on its `(B/dp, S)` batch slice. Summing partial losses over the DP group reconstructs the single-device sum-loss over the full batch.
4. FSDP gradient reduction uses `sum`, matching the aggregation of per-rank partial gradients from the sum-loss backward pass.
5. The scalar loss is replicated across TP ranks, so backward uses a `1.0 / tp_size` gradient seed to prevent counting the same gradient multiple times.

## Coverage

| Case | Processes | Mesh | Description |
|------|-----------|------|-------------|
| `test_single_card_baseline` | 1 | — | Reproducible single-device loss trajectory used as the reference. |
| `test_tp_fully_shard_matches_single_card` | 4 | `(dp=2, tp=2)` | Compare TP+FSDP training loss with the single-device baseline. |

## Run tests

Run from this directory. The launcher uses a relative worker filename, so pytest's working directory must match the launcher directory:

```bash
cd tests/torch/accuracy

# Single-device baseline (1 device).
pytest -s test_llama3_accuracy.py::test_llama3_single_card_baseline

# TP + FSDP (4 devices).
pytest -s test_llama3_accuracy.py::test_llama3_tp_fully_shard_accuracy
```

The parallel numerical check compares every step using `rtol=1e-3, atol=1e-3`.
