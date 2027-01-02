# Wall-WM bring-up (HyperParallel FSDP2 only)

This demo runs the Wall-WM model code ported to
`hyper_parallel/models/wall_wm` with **HyperParallel FSDP2**
(`hyper_parallel.core.fully_shard.fully_shard`), as a first bring-up step. It is
intentionally **not** a HyperParallel Trainer recipe yet: it reuses the wall-wm
data pipeline, loss, optimizer, and loop, and disables every performance
feature.

The DiT blocks, the action transformer, and the root module are sharded; the
frozen VAE / text encoders stay replicated (ignored by FSDP). TP/PP/CP/EP,
activation checkpointing, bf16 gradient reduction, cross-epoch prefetch, and
`torch.compile` are disabled.

## Layout

- `hyper_parallel/models/wall_wm/` — byte-identical copy of
  `wall_wm.model.{core,vga}` (port target, not modified).
- `train_fsdp.py` — redirects `wall_wm.model.core`/`vga` to the port, wraps the
  model bottom-up with HyperParallel `fully_shard`, then hands off to the
  wall-wm trainer entry.
- `run_fsdp.sh` / `train_fsdp.yaml` — launcher and FSDP-only config.

## Prerequisites

- 8 Ascend NPUs, CANN + `torch_npu` working.
- wall-wm source available at `WALL_WM_SRC` (default
  `/home/s00816710/wall-wm-src`); the port reuses its `config`, `utils`,
  `distributed`, and `trainer` packages.
- Wan2.2-TI2V-5B weights under `$WAN_ROOT/Wan-AI` and an xDataset at
  `$XDATASET_PATH`.

## Run

```bash
cd /path/to/hyper-parallel
bash examples/training_demo/wall_wm/run_fsdp.sh
```

Common overrides:

```bash
NPROC_PER_NODE=8 MASTER_PORT=29571 \
WALL_WM_SRC=/abs/wall-wm WAN_ROOT=/abs/weights XDATASET_PATH=/abs/xDataset \
bash examples/training_demo/wall_wm/run_fsdp.sh
```

The console log is mirrored to `output/training_demo/wall_wm/run_fsdp.log`;
per-rank logs go to `$WALL_WM_SRC/outputs/<model.output_path>/ckpt/logs/`.

## Expected output

```
[wall_wm] FSDP backend: HyperParallel fully_shard
[HP-FSDP2] fully_shard pipe.dit.blocks.0 .. 29
[HP-FSDP2] fully_shard pipe.action_transformer
[HP-FSDP2] fully_shard root module; setup complete
[FSDP Train] Step 0: {'train_loss': 0.561177..., 'video_loss': 0.561177...,
                      'video_grad_norm': 5.6765..., 'video_param_norm': 2019.47...,
                      'action_param_norm': 950.53..., 'total_param_norm': 2231.99...}
```

## Notes

- HyperParallel DTensors are not torch DTensors, so the wall-wm norm helpers are
  replaced with local-shard sums plus an all-reduce in `train_fsdp.py`.
  Gradient clipping is disabled via `enable_grad_clip: false`.
- With the bundled single-episode data, one epoch yields one step; the
  `vga_post_training` video/action alternation keys off `batch_idx`, which the
  wall-wm trainer keeps at 0, so only the video branch runs. Increase
  `hyperparams.num_epoch` to run more steps.
- Checkpointing is off for this short run, so no weights are saved.
- If HBM is tight when enabling more layers/views, set
  `model.use_gradient_checkpointing` and `distributed.use_gradient_checkpointing`
  to `true` (a memory trade-off, not required for this smoke).
