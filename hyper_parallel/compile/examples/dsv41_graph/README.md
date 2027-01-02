# DeepSeek V4.1 Graph Training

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
YAML fields below. These training resources are not bundled with this example.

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
`--training.max_steps=10`. For eager mode, append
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
HCCL_DETERMINISTIC=true \
HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_EXEC_TIMEOUT=600 \
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python -m torch.distributed.run --nproc_per_node=8 --master_port=29743 \
  scripts/train_lm.py /path/to/job.yaml
```

Keep `model.torch_dtype` and `model_init_dtype` consistent when changing precision.

### Low-precision CSA2 attention and routed experts

Use [train_deepseek_v41_graph_mxfp8.yaml](train_deepseek_v41_graph_mxfp8.yaml)
with the prepared model, tokenizer, WikiText and Engram paths above. The example
uses two ranks, 2304 tokens, full activation recomputation and Muon. Match
`compress_ratios` and `sample_alignment_size` to your model. Select idle devices
and keep the CANN default for HCCL expansion on Ascend 950.

```bash
EXAMPLE=hyper_parallel/compile/examples/dsv41_graph
CONFIG="$EXAMPLE/train_deepseek_v41_graph_mxfp8.yaml" \
NPROC_PER_NODE=2 TP_SIZE=1 EP_SIZE=1 EDP_SIZE=1 ASCEND_RT_VISIBLE_DEVICES=0,1 \
bash "$EXAMPLE/run_deepseek_v41_graph.sh"
```

The recipe uses `training.low_precision.enabled` and the `experts_mxfp8` dtype
scheme. A `plan_overrides` rule selects the unfused `GroupedExperts` member at
`model.layers.*.mlp.experts`. Omit the Hugging Face source class for native
DSV4.1 experts. Use BF16 parameters, FP32 main weights, FP32 gradient reduction
and `fsdp_config.comm_fusion: false` as in the example. For a BF16 baseline,
append `--training.low_precision.enabled=false` to skip both replacement rules and cache quantization.
Only weight AllGather carries packed FP8 data and E8M0 scales. Gradient
ReduceScatter and replica AllReduce use the configured reduction dtype.
For a four-rank run with two shard and two replica ranks, change
`NPROC_PER_NODE` to 4, `EDP_SIZE` to 2 and the visible devices, then append
`--fsdp_config.dp_shard_size=2`. To compare against eager, append
`--compile.enabled=false --compile.use_joint_graph=false`.

Graph lowering shares the FP32 optimizer master with the model parameter.
Each update temporarily rounds one shard to BF16 before refreshing the packed
MXFP8 cache. Model checkpoints export BF16, optimizer checkpoints retain FP32,
and graph execution refreshes the cache after in-place model loads.
Use the default `load_state_dict(assign=False)` to keep the optimizer references intact.
Avoid writes through `parameter.data` that bypass version tracking.

The default policy uses separate row and column data and scales. Set
`training.low_precision.dtype_schemes.experts_mxfp8.enable_2d_quantization`
to `true` for shared 32x32 weight data with two scale layouts. This requires
`npu_dynamic_block_mx_quant`. Each AllGather sends only the fields used by
that graph region. With resharding and no recomputation, forward gathers rows
and backward gathers columns for input gradients. With full recomputation,
the backward gather can supply both directions. Without resharding, both
regions can use a single gather. Activations and output gradients keep per-expert column
quantization so scale blocks cannot span expert boundaries.

The second rule selects `q_b_proj`, `o_b_proj`, `indexer.q_b_proj` and `kv_proj`
under `model.layers.*.self_attn`. Only layers with an owned Indexer use its
projection. MXFP8 Linear requires 32-aligned matrix dimensions and, with FSDP
sharding, 64-aligned output rows per shard. For example, a 320-row `q_a_proj`
can be added with one shard, but splitting it into two 160-row shards cuts a
scale tile. `o_a_proj` uses its weight directly in grouped BMM and cannot be
selected as a Linear. Other projections retain their configured precision.

Change the attention rule's `linear_format` to `hif8` to use HiF8 projections.
The quantizer reduces a per-matrix maximum over the FSDP shard group in FP32.
The two directions use the same quantized data and tensorwise scale. This
setting is independent of the experts' MXFP8 format and 2D weight option.

The cache policies are also independent. `indexer_qk` enables MXFP4 query/key
quantization, `main_kv` packs E2M1 with an E4M3 scale per 16 values, and
`swa_kv` uses E4M3 with an E8M0 scale per 32 values. The latter two also
accept `scale_format: e8m7`. Omit a cache entry to leave that bank unchanged.
For cache-only training, keep the direct cache entries and remove both
replacement rules and the expert scheme. Cache quantization alone needs no
persistent weight storage.

Keep PP, Inductor and ACLGraph disabled for graph weight quantization.
The combined recipe uses TP=CP=EP=1 and even expert shards.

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
   python -m hyper_parallel.models.deepseek_v41.engram_assets \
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

## Experimental MegaMoe Training

Install and activate a HyperMulticore wheel that provides
`MegaMoeExperts.forward_fx()`, such as the 0.5.0 wheel built from
[`7aebef6`](https://github.com/mindspore-ai/hyper-multicore/commit/7aebef68b24d936100b2bd17e27538683aa96033).
Use a wheel compatible with the active CANN, Torch and torch_npu builds. Copy the training-demo YAML and use two NPU ranks
with dense FSDP2, EP2, EDP1, TP1, CP1 and PP1. Set the global batch size to 2,
disable sequence parallelism, and use BF16 for the model and expert weights.
Start with activation checkpointing and FSDP overlap disabled.

In `plan_overrides`, replace the ordinary EP method rule and add the expert
module rule below. Keep the other model, data and layout rules from the demo.

```yaml
- match: model.layers.*.mlp.forward
  when: ep
  replace:
    kind: method
    implementation:
      _target_: hyper_parallel.models.deepseek_v41.adapter.distributed.moe_engram_expert_parallel.deepseek_v41_megamoe_compute_fn
- match: model.layers.*.mlp.experts
  replace:
    kind: module
    implementation:
      _target_: hyper_parallel.models.deepseek_v41.adapter.distributed.megamoe.DeepseekV41MegaMoeExperts
      dispatch_mode: push
```

Set `compile.enabled: true` and `compile.use_joint_graph: true` for
GraphCompiler. The MegaMoe replacement selects HyperMulticore's
`forward_fx()` automatically. Its forward saves activation and routing state
for the official backward operator, which receives the expert weights
re-gathered by FSDP. This path requires BF16 push with expert placement disabled
and applies router weights before FC2. Eager training still applies router
weights after FC2. Remove `use_fx` or `recompute_in_backward` from existing
replacement configs and account for the router weighting when comparing
eager and graph loss or resuming training.

For an eight-rank smoke test, keep FSDP4, TP2, EP2, EDP4 and sequence
parallelism with a global batch size of 8. Set `model.num_routed_experts: 16`
and `dataset.data_config.max_seq_len: 512` in the demo YAML. Use the default FX
backend and keep FSDP overlap disabled.

## Muon with Graph Training

The default YAML uses Muon for eligible matrix parameters and AdamW for fallback
parameters. Forward/backward run in the joint graph; optimizer updates remain eager.
The optimizer binds final TP/EP/FSDP layouts after compilation. FP32 optimizer
views share model storage; optional FP32 main weights own only the local shard.

Muon and FP32 main weights require compiler layouts to restore optimizer state.
For a fresh GraphCompiler run that loads only model weights, set
`checkpoint.restore_optimizer: false`, `checkpoint.restore_train_state: false`,
and `checkpoint.restore_dataloader_state: false`.

Set `optimizer.swap.enabled: true` to offload optimizer state between updates.
For Muon or FP32 main weights, the Trainer wraps the optimizer leaves once the
graph has bound the final shards and any deferred optimizer restore has finished.
Leave `optimizer.swap.state_keys` unset to swap Muon momentum and both AdamW
moments. FP32 main weights stay on device. When enabling
`optimizer.fp32_main_params`, set `fsdp_config.mix_precision.reduce_dtype: float32`.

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

## Multimodal joint graph training

Run the self-contained two-rank Ascend smoke test from the repository root
after installing HyperParallel and the training and test dependencies.

```bash
python -m pytest -vs tests/st/compile/test_deepseek_v41_graph_training.py::test_deepseek_v41_vlm_graph_training
```

The worker generates local images, a tokenizer and a small random model.
It exercises VLMTrainer, Omni packing, the native ViT, the aligner, joint
forward/backward, FSDP2 and EP2 with one expert replica. After two updates, it checks that the second
batch reuses the graph, inserts distinct images at the current token positions
and updates vision, projector and language weights.

To adapt the text graph recipe, follow the worker's `_configure_images`.
Enable vision, use the VLM dataset and Omni loader, declare the three
image marker parameters as replicated over TP and supply all active DSA
compression ratios to DeepseekV41Runtime. Set both `compile.enabled` and
`compile.use_joint_graph` to true. Use complete decoder sequences with
TP, CP and PP degrees of one and encoder parallelism disabled.

Both eager and compiled VLM training use the same `ImageLayout` prepared by
`DeepseekV41Runtime`. The layout keeps the ordered image grids and
current destination positions. Both modes encode each image independently,
append a newline to each projected row and insert the complete image blocks
with one `index_copy`. Expanding newlines separately for each image preserves
the original gradient reduction order. Eager sequence shards and routed
features keep their local token-span handling.

Each compiled graph expects a fixed number of images with the same ordered
ViT and projected grid dimensions on each replay. Pixels and token offsets
can change. Group samples by this layout before training. A different grid
changes the input tree and requires a separate graph. The smoke test covers
FP32 with two images per sample and does not require a pretrained checkpoint.
