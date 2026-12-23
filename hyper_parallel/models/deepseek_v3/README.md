# DeepSeek-V3 native training guide

**English** | [简体中文](README.zh.md)

`modeling_deepseek_v3.py` constructs the decoder directly from HyperParallel normalization,
SwiGLU and MLA components. Transformers supplies the configuration, grouped
router and loss interface. Attention, routed experts, MLP, normalization and RoPE
are constructed through public module families with one shared logical build context. `force_hf=true` selects HF construction.

The [quick start](#3-quick-start) runs three steps on a four-layer model without a checkpoint.
It includes a local sample generator for environments without a training dataset.

## 1. Layout and implementation

```text
deepseek_v3/
├── modeling_deepseek_v3.py
├── deepseek_v3_spec.py
├── __init__.py
├── components/
│   ├── __init__.py
│   └── moe.py
├── recipe/
│   ├── deepseek_v3.yaml         # Published dimensions
│   ├── deepseek_v3_crop.yaml    # Default four-layer model
│   ├── compat/mla_ulysses.yaml  # HF MLA CP example
│   └── run.sh
├── README.md
└── README.zh.md
```

The model identity is `deepseek_v3` / `DeepseekV3ForCausalLM`.
Q/KV latent projections are concatenated into `linear_qkv`; the remaining backbone,
router and expert weights retain HF semantics. Loading handles individual released experts
and packed experts, and export reverses the conversions. Non-persistent RoPE buffers
are rebuilt after meta materialization and do not become checkpoint state.

V3 selects dense/MoE layers with `first_k_dense_replace`. MLA retains YaRN scaling
and interleaved/half-split RoPE. DeepSeek-V2 keeps its independent registration and shared sharding rules.

`deepseek_v3_spec.py` owns model registration and parameter sharding rules.
`modeling_deepseek_v3.py` translates static RoPE settings; the spec materialization callback restores HF fallback buffers.
`load_model` explicitly passes the native model factory; ordinary HyperAuto calls keep HF construction.
`run.sh` selects a recipe and sets the distributed topology. Codegen writes source to its output directory.

Public families choose local/CP attention and local/EP experts from `context`;
the main recipe contains no base-component replacement rules.
The model owns its CausalLM forward and retains the HF loss interface.
Static default, linear and YaRN RoPE are supported.

MLA settings are `mla_strategy`, `mla_overlap`, `ulysses_cp_size` and `mla_kv_exchange`
under `model.config_overrides`. The separate `recipe/compat/mla_ulysses.yaml` remains an HF replacement example.

`components/moe.py` combines the HF grouped router with public `GroupedExperts` and a shared `MLP`.
The router keeps `e_score_correction_bias` as a buffer and honors HF normalization for top-1 routing.
Attention follows the builder dtype used by the other layers. The main recipe sets `model_init_dtype` to FP32.

The HF config class describes the original architecture. Fused projections and stacked experts
require model-specific mappings in `_hp_weight_conversions`. HF export reads `_weight_conversions`,
which records only the conversions used by the loaded checkpoint and may be empty.

## 2. Environment, configuration sources and training data

The requested target stack is **CANN 9.2, Torch/torch-npu 2.13, Transformers 5.19**.
See [installation](../../../docs/installation.md) and the
[uv/Docker development environment](../../../docs/contributing/dev_environment.md).
Activate CANN and verify device availability with `npu-smi info`. Install the dependencies in
[requirements.txt](../../../requirements.txt), including `datasets` for WikiText and Parquet.

```bash
python -m pip install -e . --no-deps
python -c "import hyper_parallel; print(hyper_parallel.__file__)"
```

### Model sources

Both recipes use [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json) and the
[tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V3/tree/e815299b0bcbac849fa540c768ef21845365c9eb) from `deepseek-ai/DeepSeek-V3` at revision
`e815299b0bcbac849fa540c768ef21845365c9eb`. With `load_base_model: false`, training starts from random parameters
and fetches only configuration and tokenizer files. The recipes clear the checkpoint's FP8 storage metadata
with `quantization_config: null` and disable the KV cache with `use_cache: false`.

| Recipe | Dense + MoE layers | Hidden size | Heads | Routed / active experts | Token limit | Steps |
| --- | --- | --- | --- | --- | --- | --- |
| [Default crop](recipe/deepseek_v3_crop.yaml) | 1 + 3 | 512 | 8 | 16 / 2 | 512 | 3 |
| [Full dimensions](recipe/deepseek_v3.yaml) | 3 + 58 | 7168 | 128 | 256 / 8 | 4096 | 1000 |

This repository defines the crop in `model.config_overrides` to exercise dense, MoE and attention layers.
It retains the published vocabulary size (129280) and KV-LoRA rank (512). Sequence lengths, step counts
and parallelism are example training settings.

### Data source

Like [Qwen3](../qwen3/recipe/qwen3.yaml), both recipes read the `train` split of
[Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext), subset `wikitext-103-raw-v1`.
The Online pipeline tokenizes and packs the `text` field and produces shifted targets.
The recipes use `repeat: true`, `sampler_type: cyclic` and `training.epochs=1`. Set the step limit with
`training.max_steps`. The first run requires Hub access or cached assets.

## 3. Quick start

Run from the repository root. The first two commands train the crop on one and eight devices respectively.
The third previews the full configuration. Plan memory and parallelism before launching the full model,
even with random weights.

```bash
bash hyper_parallel/models/deepseek_v3/recipe/run.sh --single
bash hyper_parallel/models/deepseek_v3/recipe/run.sh --distributed
DRY_RUN=1 bash hyper_parallel/models/deepseek_v3/recipe/run.sh --distributed --full
```

Single-device training uses GBS1 and MBS1. Eight devices use TP2 × CP2 × DP2, EP4 × EDP2, GBS4 and MBS1.
Both use FP32 initialization, BF16 parameter computation, FP32 gradient reduction and FP32 main parameters.
The launcher defaults to eight processes. Override the count with `NPROC_PER_NODE=1|8`.
Set `OUTPUT_DIR` to change the default `outputs/<recipe>/1p` or `8p` directory. Trailing Trainer options take precedence.

### Local configuration and data

Set `DEEPSEEK_SOURCE` for both config and tokenizer, or `DEEPSEEK_DATA` for a single JSONL or Parquet file.
Each option independently defaults to the Hub. The launcher clears the Hub subset name with
`--dataset.data_config.config_name=null` for local data.

Use the Hugging Face CLI on a connected machine to download just three files.
For offline runs, copy the directory and point `model_dir` at the copy.

```bash
model_dir="$PWD/assets/DeepSeek-V3"
hf download deepseek-ai/DeepSeek-V3 config.json tokenizer.json tokenizer_config.json \
  --revision e815299b0bcbac849fa540c768ef21845365c9eb \
  --local-dir "$model_dir"
```

Without a dataset, generate a temporary JSONL file with one nonempty `text` string per record.
This run uses only local files.

```bash
sample_dir=$(mktemp -d)
python - <<'PYTHON' > "$sample_dir/train.jsonl"
import json
for i in range(128):
    print(json.dumps({"text": f"Document {i}. " + "The river runs east through a valley of pine trees. " * 16}))
PYTHON

HF_HUB_OFFLINE=1 DEEPSEEK_SOURCE="$model_dir" DEEPSEEK_DATA="$sample_dir/train.jsonl" \
  bash hyper_parallel/models/deepseek_v3/recipe/run.sh --single
```

For a short run on real text, download the first WikiText training shard. The default Hub source uses the entire split.

```bash
shard=wikitext-103-raw-v1/train-00000-of-00002.parquet
hf download Salesforce/wikitext "$shard" --repo-type dataset --local-dir "$PWD/assets/wikitext"
DEEPSEEK_SOURCE="$model_dir" DEEPSEEK_DATA="$PWD/assets/wikitext/$shard" \
  bash hyper_parallel/models/deepseek_v3/recipe/run.sh --single
```

### Existing local weights

The two positional arguments select the full recipe, use the local `config.json` dimensions and enable
`load_base_model=true`. Supply matching configuration, tokenizer and compatible floating-point weights.
Clearing quantization metadata does not convert FP8 weights to BF16.

```bash
bash hyper_parallel/models/deepseek_v3/recipe/run.sh --single /path/to/model /path/to/train.jsonl \
  --training.max_steps=3
```

Append `--model.force_hf=true` to select HF construction. Match initial weights, GBS, seed and global samples
before comparing factories or topologies. Generate distributed source in a single process with the command below.
Append `--model.pretrained_model_name_or_path="$model_dir"` to use local configuration.

```bash
python -m hyper_parallel.codegen --verbose generate \
  --config hyper_parallel/models/deepseek_v3/recipe/deepseek_v3_crop.yaml \
  --accelerator.tp_size=2 --accelerator.cp_size=2 \
  --accelerator.ep_size=4 --accelerator.loss_parallel=true \
  --fsdp_config.dp_shard_size=2 --fsdp_config.edp_shard_size=2 \
  --training.global_batch_size=4
```

See the [Codegen guide](../../../docs/guide/codegen.md) for artifact details.

## 4. Checkpoints and validation

The crop disables saving. The full recipe saves model, optimizer and training state every 250 steps.
Resume using `--checkpoint.restore_from=/path/to/checkpoint`, preserving initial model,
data, batch, seed and optimizer settings. A weight-export round trip does not validate
resumption of complete training state.

`model_integration.mode=runtime` enables structured evidence in the experiment output.
Compare HF versus HP, uninterrupted versus resumed training, deterministic repeats and
same-topology performance/memory separately. Record loss, pre-clipping gradient norm,
global input hash, valid tokens, learning rate, steady-state latency, throughput and peak
allocated/reserved memory. Use the task's precision criteria; separate warmup from steady state.

CPU tests use reference implementations at accelerator kernel boundaries. Single-NPU tests exercise the MLA kernels.

Use a separate `OUTPUT_DIR` per run and retain the raw logs and configuration.

1. Run the CPU tests and single-device smoke test below. Check both launch commands with `DRY_RUN=1`.
2. For a model that fits all three runs, compare single-device HF, single-device HP and eight-device HP
   with `--training.global_batch_size=4 --training.max_steps=50`. Match global input hashes,
   valid tokens and learning rates before comparing loss and pre-clipping gradient norms.
3. Train on eight devices for 500 steps with `--checkpoint.save_ckpt=true --checkpoint.save_steps=250`.
   Resume from step 250 with `--training.max_steps=500`
   and compare steps 251 through 500. Repeat from scratch with the same seed to check determinism.
4. Test larger microbatches, recomputation, swap and topology changes on resume separately.
   Run at least 2000 steps for stability. Compare throughput, latency and peak memory after warmup
   on matching hardware, data and topology.

| Check | Evidence from this change |
| --- | --- |
| BF16 checkpoint and main YAML | CPU load with both factories, FP32 parameter check and logits/loss comparison |
| Direct forward/backward, dense/MoE, grouped routing, RoPE | Two-layer CPU configurations versus HF on identical weights, including all available parameter gradients |
| Released-format loading, native export, HF reload | Real temporary CPU checkpoints and tensor-by-tensor conversion checks |
| Meta/RoPE rebuilding and packed-document isolation | CPU regression tests |
| Codegen, MLA components and model construction | Focused unit tests; no real distributed numerical acceptance implied |
| Trainer crop | Local official config and tokenizer, random weights, three steps on both one and eight NPUs with synthetic JSONL and WikiText samples |
| Current-stack single-NPU BF16 smoke | V3 completed three forward/backward and SGD steps with the existing MLA and GroupedExperts |
| Released weights, real data, distributed precision, training-state resume, deterministic repeats, 2000-step stability | Pending target assets, acceptance criteria and matching runtime stack |
| Same-topology performance, memory and target CANN kernels | Pending measurements; no publishable curves yet |

```bash
python -m pytest -q tests/ut/models/test_native_deepseek_v3.py \
  tests/ut/distributed/context_parallel/test_mla_context_parallel.py \
  tests/ut/codegen/test_mla_context_parallel_compat.py
```

The hardware smoke uses Torch/torch-npu 2.12, CANN 9.1 and Transformers 5.19 with random
weights and synthetic tokens: one device, BF16, SGD, 3 steps. It explicitly converts the
standalone model to BF16 and does not validate the Trainer's FP32-main-parameter policy.
The configuration has 2 layers (1 dense + 1 MoE), hidden=64, vocabulary=128, sequence=16,
4 attention heads, Q-LoRA=32, KV-LoRA=512, NoPE/RoPE/value dimensions=128/64/128,
8 routed experts, router top-k=2 and 1 shared expert. This establishes functional kernel execution,
not released-weight precision or same-topology performance.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python -m pytest -q tests/torch/models/test_native_deepseek_v3.py
```

Small configurations and synthetic inputs validate only the exercised structure and
mathematics. They do not establish convergence or performance of the released model.
Generate comparison figures with the requested TrainingLogParser only after retaining real logs.

## 5. Limitations and remaining acceptance

- The native entry is for training and requires a positive `q_lora_rank`; KV caching and attention-weight output are unsupported.
- The CausalLM backbone follows HF semantics. Extra released MTP layers retain the current ignored-weight policy; MTP training is not claimed.
- MLA head counts must satisfy TP/CP strategy divisibility; variants without Q-LoRA are outside native construction.
- Recipes expose FSDP/TP/CP/EP composition; PP is not integrated. Recompute, swap, MBS>1,
  different global batches, resized jobs and checkpoint resumption across layouts each need
  their own hardware validation.
- The launcher supports one node with 1 or 8 processes.
  Larger allocations require a separately planned recipe.
