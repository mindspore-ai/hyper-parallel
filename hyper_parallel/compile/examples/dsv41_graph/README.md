# DeepSeek V4.1 Graph Training

## One-command training on eight Ascend NPUs

See the [A3 single-node validation report](../../../../docs/benchmarks/dsv41_a3_8npu_validation.zh.md)
for the four-layer, 64-expert, 4K eager and GraphCompiler comparison.

Inside the training container, run this from the repository root:

```bash
bash hyper_parallel/compile/examples/dsv41_graph/run_dsv41.sh
```

The launcher defaults to 40 decoder layers and 16 routed experts per layer.
It trains the DeepSeek V4.1 text demo from
random initialization on WikiText-2 for up to 30 optimizer steps. It uses
BF16, GraphCompiler, FSDP4, TP2 with sequence parallelism, and EP2. The
launcher uses the Python, PyTorch, torch_npu, and CANN/HCCL environment
already configured in your shell. It prepares the model, tokenizer, Engram
assets, and training data from the bundled files. Asset preparation and
training run offline. Engram uses reduced tables and a head dimension of 32
at either depth.

Both launchers accept `--num_layers 4` (also `--num-layers 4`) for the
four-layer validation model and `--eager` to disable GraphCompiler. For
example, start a short four-layer eager run with:

```bash
bash hyper_parallel/compile/examples/dsv41_graph/run_dsv41.sh \
    --num_layers 4 --eager --steps 2
```

The launchers default to `PET_LOCAL_RANKS_FILTER=0` and
`HCCL_OP_EXPANSION_MODE=AI_CPU`. An explicit environment value overrides
either default. In a two-node run, node 1 saves its worker output to files,
so global rank 0 is the default worker output shown on the console.

```bash
# Run a two-step smoke test with AdamW.
bash hyper_parallel/compile/examples/dsv41_graph/run_dsv41.sh --optimizer adam --steps 2

# Run with Muon and your own UTF-8 JSONL dataset (one {"text": "..."} object per line).
bash hyper_parallel/compile/examples/dsv41_graph/run_dsv41.sh --dataset /path/to/train.jsonl --lr 0.0002
```

Muon is the default. It uses AdamW for parameters outside its matrix groups.
Both `--optimizer adam` and `--optimizer adamw` select AdamW for all trainable
parameters. `--lr` sets the learning rate for every group. Set
`ASCEND_RT_VISIBLE_DEVICES` to select eight devices. The launcher prints a
fresh directory under `output/dsv41_graph/`. The name uses UTC in the form
`run_dsv41.YYYYMMDD_HHMMSS_microsecondsZ`, with a node suffix for a two-node run.
Each directory contains the resolved
`train.yaml` and per-rank logs under `logs/`. See [asset sources and
licenses](assets/README.md).

## Profiling and output location

```bash
bash hyper_parallel/compile/examples/dsv41_graph/run_dsv41.sh \
    --profile --output-dir /path/to/dsv41-runs
```

`--profile` enables Ascend Level1 profiling on global rank 0 for optimizer
step 20. The trace is collected and exported automatically. Profiling is
off by default. When overriding `--steps`, use at least 20 with `--profile`.

`--output-dir` (also `--output_dir`) sets the root for the run directory.
Relative paths are resolved from the directory where you invoke the
script. Each run creates a separate `run_dsv41.*` directory containing the
worker logs under `logs/` and, with profiling enabled, the trace under
`profile/rank_0/`. Both options work with the two-node script. Each node
writes its own logs, and node 0 writes the global rank 0 trace.

## Shared step 0 weights for precision comparisons

Run these commands from the same working directory. The first command saves
the model before the first forward pass, then runs five optimizer steps in
eager mode.
Both subsequent runs load the same model weights and seed and start a new
training session.

```bash
bash hyper_parallel/compile/examples/dsv41_graph/run_dsv41.sh --num_layers 4 --save_ckpt
bash hyper_parallel/compile/examples/dsv41_graph/run_dsv41.sh --num_layers 4 --load_ckpt --eager
bash hyper_parallel/compile/examples/dsv41_graph/run_dsv41.sh --num_layers 4 --load_ckpt
```

`./saved_ckpt/step_0` selects the latest successfully saved initial model.
Re-saving publishes a new snapshot and keeps earlier snapshots in
`./saved_ckpt/`. The directory is relative to the directory used to invoke
the script. `--output-dir` continues to control the training logs and profiles.
Use the same model depth when loading, and match the dataset and training
options across runs when comparing numerics. The optimizer, scheduler and
data iterator start fresh with `--load_ckpt`.

`--save_ckpt` and `--load_ckpt` are mutually exclusive. The save run accepts
`--steps 5` and requires profiling to be off. The load run supports the
regular step, profile, optimizer and execution-mode options. Omitting both
flags starts from random initialization.

Both flags also work with the two-node launcher. Pass the same checkpoint
flag on both nodes and invoke both launchers from a shared working directory
so every rank can access `./saved_ckpt`.

The terminal reports the mean step time and mean tokens per second over the
last 20 completed optimizer steps. Shorter runs emit a warning.

## Two nodes with eight Ascend NPUs each

See the [A5 two-node validation report](../../../../docs/benchmarks/dsv41_a5_2node_validation.zh.md)
for the 40-layer, 4K, 100-step eager and GraphCompiler comparison.

Check out the same revision and activate your training environment on both
machines. Run the same script on both machines with node 0's reachable IP
address and the same TCP port. Set the rank to `0` on the first machine
and `1` on the second. For example, if node 0's IP is `10.0.0.10`:

```bash
# Node 0
bash hyper_parallel/compile/examples/dsv41_graph/run_dsv41_2node.sh \
    --master-addr 10.0.0.10 --node-rank 0 --master-port 29500 --steps 2

# Node 1
bash hyper_parallel/compile/examples/dsv41_graph/run_dsv41_2node.sh \
    --master-addr 10.0.0.10 --node-rank 1 --master-port 29500 --steps 2
```

The two torchrun agents use a [static rendezvous][torchrun] with 16 workers.
The first agent waits for its peer. The training mesh uses FSDP8, TP2/SP,
EP2, and expert EDP8, with a global batch size of 16. Both machines prepare
their own assets, training cache, and logs using local storage. Use matching
training arguments on both machines, including identical JSONL contents if
you supply `--dataset`. Both optimizers are available.

Node 1 must be able to reach the rendezvous IP and port on node 0 from its
training environment. HCCL also needs connectivity between the selected
network interfaces on both nodes. Configure the local `HCCL_IF_IP` on each
node if your environment requires explicit interface selection. The
rendezvous address stays the same in both commands. See the
[HCCL network configuration reference][hccl-if-ip].

[torchrun]: https://github.com/pytorch/pytorch/blob/main/torch/distributed/run.py
[hccl-if-ip]: https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/hcclug/docs/en/user_guide/hccl_env/HCCL_IF_IP.md

## Recipe details

This example runs native `TextTrainer` / `GraphCompiler` training on eight Ascend
NPUs with **FSDP4 + TP2/SP + EP2** (expert EDP4), BF16, sequence length 2304,
micro batch size 1, global batch size 8, and 30 Muon optimizer steps. Full
recomputation, dataset packing,
DSA Compressor, and Indexer are enabled; CP and PP are disabled.

The recipe was validated with a four-layer, 16-expert, text-only model with reduced
Engram capacity. The AutoModel recipe reads a prepared model configuration. The training-demo recipe
crops the architecture from the release configuration at startup. By default, `load_base_model: false`
randomly initializes weights; pretrained checkpoints must be supplied separately.

## Resources and Launch

Install the project and its compatible PyTorch, torch_npu, and CANN/HCCL dependencies.
BF16 eager and graph execution require a CANN installation that provides the
`aclnnMhcPost` and `aclnnMhcPostBackward` operators.
Run the following commands from the repository root and check that the import
points to this checkout:

```bash
pip install -e .
python -c 'import hyper_parallel; print(hyper_parallel.__file__)'
```

### AutoModel recipe with a prepared model configuration

Use [train_deepseek_v41_graph_fsdp_tp_ep.yaml](train_deepseek_v41_graph_fsdp_tp_ep.yaml)
with the AutoModel launcher below. The supplied model configuration determines
the layer count, expert count and compression layout.

Prepare a local model configuration, its matching tokenizer and Engram assets,
and a **WikiText dataset**. Set their paths using the environment variables or
YAML fields below.

| Resource | Shell environment variable | YAML field |
| --- | --- | --- |
| Model directory containing `config.json` | `MODEL_DIR` | `model.pretrained_model_name_or_path` |
| Matching tokenizer directory | `TOKENIZER_DIR` | `dataset.model_assets.tokenizer.pretrained_model_name_or_path` |
| WikiText dataset path | `WIKITEXT_TRAIN_FILE` | `dataset.data_path` |
| Matching Engram assets JSON | `ENGRAM_ASSETS_FILE` | `model.config_overrides.v41_engram_assets_path` |

Use absolute paths. The Engram assets must match the model's table sizes and
tokenizer mapping. `ENGRAM_ASSETS_FILE` is optional when the model configuration
already contains a valid assets path. The launcher uses local resources and does
not download or convert models, tokenizers, or datasets.

Launch with the Shell script:

```bash
MODEL_DIR=/path/to/model \
TOKENIZER_DIR=/path/to/tokenizer \
WIKITEXT_TRAIN_FILE=/path/to/wikitext-train.jsonl \
ENGRAM_ASSETS_FILE=/path/to/engram.json \
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
MASTER_PORT=29743 \
bash hyper_parallel/compile/examples/dsv41_graph/run_deepseek_v41_graph.sh
```

`CONFIG=/path/to/job.yaml` selects another AutoModel-style YAML; `OUTPUT_LOG` changes the default
`output/dsv41_graph/train.log`. Append CLI overrides such as
`--training.train_iters=10`. For eager mode, append
`--compile.enabled=false --compile.use_joint_graph=false`.

The script requires the model, tokenizer, and WikiText environment variables and
uses them to override the YAML paths. It defaults to `NPROC_PER_NODE=8`, `TP_SIZE=2`, and `EP_SIZE=2`, derives the FSDP/EDP
degrees, and enables SP when TP is greater than 1.
Set `TP_SIZE=1` for FSDP8+EP2, or also `EP_SIZE=1` for pure FSDP8. Explicit CLI
arguments at the end take precedence over the script's generated arguments.

To configure resources entirely in YAML, copy the supplied YAML, edit the fields
in the table, and invoke the training entry point directly:

```bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
HCCL_OP_EXPANSION_MODE=HOST HCCL_DETERMINISTIC=true \
HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_EXEC_TIMEOUT=600 \
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python -m torch.distributed.run --nproc_per_node=8 --master_port=29743 \
  scripts/train_lm.py /path/to/job.yaml
```

Keep `model.torch_dtype` and `model_init_dtype` consistent when changing precision.

### Training-demo recipe with a release configuration

Use [train_demo_graph_muon.yaml](train_demo_graph_muon.yaml) with the
`examples.training_demo.train_text` entry point. Its model builder selects
four layers and 16 routed experts, retaining the original backbone width.
The YAML enables the joint graph, full recomputation, Muon, FSDP4, EP2,
TP2/SP and WikiText packing into 2304-token rows. Layer 2 supplies compressed
keys and Indexer metadata.

1. Prepare a local copy of the DeepSeek-V4.1-Flash release's `config.json`,
   `tokenizer.json` and `tokenizer_config.json`. Random initialization only
   requires these configuration and tokenizer files.
2. Generate the Engram assets from the **original** release directory. Then
   prepare a separate training configuration with Engram head dimension 32.
   Run these commands from the repository root, substituting your release path.

   ```bash
   RELEASE_DIR=/path/to/DeepSeek-V4.1-Flash
   ASSETS=output/dsv41_graph/demo_assets
   mkdir -p "$ASSETS/model"
   python -m hyper_parallel.models.deepseek_v41.tools.prepare_deepseek_v41_assets \
     --model-dir "$RELEASE_DIR" --output "$ASSETS/engram_d8.json" \
     --bucket-base 64 --parameter-divisor 8 --table-pad-multiple 2
   python - "$RELEASE_DIR/config.json" "$ASSETS/model/config.json" <<'PY_CONFIG'
   import json, sys
   from pathlib import Path
   config = json.loads(Path(sys.argv[1]).read_text())
   config["text_config"]["engram_head_dim"] = 32
   Path(sys.argv[2]).write_text(json.dumps(config, indent=2))
   PY_CONFIG
   cp "$RELEASE_DIR"/tokenizer{,_config}.json "$ASSETS/model/"
   ```

3. Put WikiText training JSONL (one `{"text": "..."}` object per line) at
   `output/datasets/wikitext-train.jsonl`. For other locations edit
   `dataset.data_path`, `model.config_path`, `model.engram_assets_path` and
   `dataset.model_assets.tokenizer.pretrained_model_name_or_path` in the YAML.
4. Select eight available devices in the training environment and launch:

   ```bash
   python -m torch.distributed.run --standalone --nproc_per_node=8 \
     --module examples.training_demo.train_text \
     hyper_parallel/compile/examples/dsv41_graph/train_demo_graph_muon.yaml
   ```

## Muon with Graph Training

The default YAML uses Muon for eligible matrix parameters and AdamW for fallback
parameters. Forward/backward run in the joint graph; optimizer updates remain eager.
The optimizer binds final TP/EP/FSDP layouts after compilation. FP32 optimizer
views share model storage; optional FP32 main weights own only the local shard.

Muon and FP32 main weights require compiler layouts to restore optimizer state.
For a fresh GraphCompiler run that loads only model weights, set
`checkpoint.restore_optimizer: false`, `checkpoint.restore_train_state: false`,
and `checkpoint.restore_dataloader_state: false`. Set
`optimizer.swap.enabled: false` when using Muon or FP32 main weights in this mode.

All participating ranks bind at the first optimizer step in the same order.
Binding validates local parameters and shapes before Muon builds metadata using
collectives. A collective failure requires restarting the distributed job.
The parameter objects, storage and compiler layout must stay fixed after
binding. Rebuild the trainer if recompilation or a device move replaces them.
In-process worker recovery is available for eager training.

## Compressor, Indexer, and Packing

Edit the existing YAML entries while retaining its other settings. Model-level
DSA fields can be set in `config.json` or `model.config_overrides`; layer indices
are zero-based.

| Setting | Four-layer example | Purpose |
| --- | --- | --- |
| `v41_compress_ratios` | `[0, 0, 2, 2]` | Per-layer compression; 0 disables that layer's compressed branch. |
| `v41_kv_source_layer_ids` | `[2]` | Compressor KV producer; later compressed layers reuse its bank. |
| `v41_index_source_layer_ids` | `[2]` | Indexer producer layers. |
| `index_topk` | `512` | Maximum number of selected compressed keys. |
| `v41_indexer_loss_coeff` | `0.001` | Indexer KL loss weight; 0 disables the loss, not key selection. |

Keep source layers valid when changing model depth or compression. The runtime
adapter's `compress_ratios: [1, 2]` must cover all active model compression ratios;
it prepares metadata rather than enabling the model's Compressor itself.

Packing is configured through `TokenBatchLoader`, the V4.1 text transform, and the
runtime adapter. Set `dataset.data_config.max_seq_len` to change the per-row
token budget. With `dataloader.collate_fn.pad_to_length: true`, the collator
pads every packed row to that length.

Set `dataset.data_transform.sample_alignment_size` to the least common multiple
of active compression ratios (2 here). Packed document boundaries flow through
`cu_seq_lens` / `packed_seq_params` to isolate documents and build compressed-key
metadata. Keep `attention_mode: compressed` and `DeepseekV41Runtime`; packing is
not controlled by a single boolean flag.
