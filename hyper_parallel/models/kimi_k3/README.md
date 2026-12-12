# Kimi K3 model integration

Kimi K3 construction uses the checkpoint's Transformers remote model classes, keeping its multimodal input path, decoder, Attention Residual flow, and output behavior upstream-owned. The `ModelAdapterSpec` replaces compatible source modules during build: KDA, gated MLA, the SiTU member of `MLP`, and the causal-LM head use existing HyperParallel families; latent routed MoE and temporal MoonViT use Kimi-owned families under `models/kimi_k3/components`. Kimi's RMSNorm replacement preserves the source rounding order and provides a reset hook for meta initialization.

The shared gated-MLA members retain the source's separate Q/KV down-projection matrices. Kimi's MLA adapter takes the attention output from the shared `(output, weights)` result and exposes a single output to its decoder. The Kimi latent-MoE family preserves separate SiTU gate, up and down weights for every expert. Vision projection uses the reusable `SpatialPatchProjection` family.

Gated MLA supports TP and TP with pure-Ulysses CP through the shared MLA
parameter layout. BF16 module regressions cover TP2, TP4 and TP2/CP2, including
SP, packed sequences, overlap and activation recomputation. KV-AllGather/hybrid
CP still requires TP1. See the [Gated MLA support and tests](../../components/modules/attention/gated_multi_latent_attention/README.md).

## Eight-device training example

Set `K3_SOURCE` to a trusted local source, tokenizer and processor snapshot of
Kimi K3 at revision `c7945ea0e737dcaddd22c68ddb7639b1407c081c`. The
[example](../../../examples/training_demo/kimi_k3/train_vlm.yaml) uses
randomly initialized weights, eight decoder layers and two visual blocks.
It generates 80 short rows with two documents per row, padding, text, images
and three-frame clips. The built-in sample generator needs no external training data.

```bash
export K3_SOURCE=/path/to/local/kimi-k3
export HCCL_DETERMINISTIC=true OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
torchrun --standalone --nproc-per-node=8 scripts/train_vl.py \
  examples/training_demo/kimi_k3/train_vlm.yaml
```

The example uses TP2 with SP, CP2, EP4, dense FSDP4 and expert FSDP2. It
writes a checkpoint after five optimizer steps and stops after ten. To resume,
point `checkpoint.restore_from` to `./output/kimi_k3_demo/global_step_5`,
enable `restore_optimizer`, `restore_train_state` and
`restore_dataloader_state`, and retain the global step limit of ten.
Use the native Trainer. Automatic Codegen cannot yet lower the dynamic source
wrapper and its separate text and visual source files.

## FP32 row-parallel reduction

Set `model.config_overrides.fp32_row_parallel: true` when loading K3 through
`HyperAutoModelForCausalLM.from_pretrained`. For `from_config`, set
`config.fp32_row_parallel = True` on the top-level K3 config. The option is
disabled by default and takes effect with TP and sequence parallelism.

KDA and Gated MLA output projections and the dense and shared SiTU down
projections take BF16 activations and sharded BF16 weights. Their local GEMM
returns FP32. The existing TP reduce-scatter sums the FP32 partials and the
output boundary converts the sequence shard to BF16. The Ascend path uses
TorchNPU's BF16-input, FP32-output `torch.mm` and BF16 GEMMs for its local
input and weight gradients.

Training-mode latent MoE records K3's sigmoid-router top-(k+1) cutoff histograms.
HyperParallel Trainer commits the accumulated bias update after each completed
optimizer step. DCP saves the router biases with model weights and the QB update
counters with Trainer state. Standalone training loops can call
`register_kimi_quantile_balancing_hook(optimizer, model)` and save the balancer
training state alongside the model.

For packed text, configure `TextParallelBatch` with
`KimiK3PackedRuntime` under `runtime_input_adapter` and provide shifted labels.
For image and text training, use the K3 preprocessor with the usual VLM Trainer
and Omni loader. The adapter expands image placeholders before packing, so
image feature offsets, document boundaries and shifted targets share one token
coordinate system.

```yaml
dataset:
  data_transform:
    _target_: hyper_parallel.models.kimi_k3.omni_transform.KimiK3OmniTransform
dataloader:
  collate_fn:
    _target_: hyper_parallel.data.batching.build_omni_collate_fn
    pad_to_length: false
  get_batch:
    _target_: hyper_parallel.data.batching.OmniParallelBatch
    runtime_input_adapter:
      _target_: hyper_parallel.models.kimi_k3.packed_runtime.KimiK3PackedRuntime
```


## Latent MoE parallel execution

`KimiLatentMoE(module=source_moe, mesh=mesh_context)` supports TP, CP and EP,
including their composition. The mesh belongs to the training job; the module
borrows its groups and never creates an independent rank topology.

- TP with EP=1 shards each routed expert's intermediate dimension. Shared
  experts use column/row TP in both EP modes, with explicit autograd collectives.
- CP processes each rank's sequence shard locally. Dense parameter gradients
  require the training framework's DP/CP synchronization, as for other families.
- EP dispatches ordered top-k slots through the existing `EPContext` all-to-all.
  Each projection uses a three-dimensional parameter with an expert axis at
  dimension zero. Ordinary `Shard(0)` places complete experts on each EP rank.
  With SP enabled, the MoE boundary declares `Shard(1)` on TP and dispatches
  the rank's local token slice directly. Shared experts gather the sequence
  at their input and reduce-scatter the partial output back to SP. With EP=1,
  the routed experts gather latent tokens for their TP-sharded projections.
  The full model requires SP when TP is enabled. Standalone family tests
  can still exercise replicated TP inputs.
- QB aggregates the disjoint dense data/context token domains. It includes the
  TP axis when SP assigns distinct tokens to each rank. HyperParallel's
  recompute contexts prevent a second histogram observation. An explicit optimizer
  hook `process_group` overrides the inferred groups.

### Collective MoonEP

Set `config.text_config.moonep = True` before model construction to use
HyperParallel's `MoonEPContext` with EP greater than one. The training
example exposes this as `model.moonep`. Ordinary EP remains the default.
Each forward builds a plan from global slot counts on the existing EP mesh.
The three SiTU projections stay on their home ranks under `Shard(0)`.
After FSDP unsharding, the forward exchanges temporary weight rows for
remote compute. Autograd sends their gradients back to the home ranks.
The source rank applies the FP32 top-k weights once after combine. Replica
weights and dispatch plans do not enter the checkpoint.

The optional `config.text_config.moonep_replica_capacity` limits remote
experts per rank and defaults to the home expert count. An infeasible plan
raises an error. The collective planner uses a host histogram. The NPU
BF16/FP16 expert path uses Grouped GEMM for all three projections. CPU,
FP32 and empty groups use the per-expert reference path.

The expert count must be divisible by EP size. TP requires divisible routed
intermediate width when EP=1 and divisible shared intermediate width when a
shared branch exists. Constructing with sizes alone does not bind communication:
Parallel forward requires the public mesh/planner application path.

HF loading and original-format export convert between numbered expert keys such
as `experts.0.w1.weight` and the packed `experts.w1` parameter. Trainer DCP saves
the runtime layout. Checkpoints with older numbered expert keys need the model
weights and optimizer state converted before resuming with EP enabled.

The distributed regression compares against the unsharded FP32 native MoE with
identical initial weights and deterministic inputs. It checks outputs, input
and parameter gradients, global gradient norms, optimizer updates and global QB.
It includes empty receiving ranks, uneven token counts, padding, two accumulated
micro-batches, activation recomputation, and local checkpoint replay with
momentum and QB state. Run on eight NPUs:

```bash
KIMI_MOE_STEPS=100 HCCL_DETERMINISTIC=true OMP_NUM_THREADS=1 \
  torchrun --standalone --nproc-per-node=8 -m pytest -sxq \
  tests/torch/expert_parallel/_test_kimi_latent_moe.py
```

`KIMI_MOE_CASES` accepts JSON arrays `[tp, cp, ep, sp]`. The optional
last flag defaults to false. Defaults cover CP2, EP2, TP2/SP with EP1 and
EP2, and TP2/SP/CP2/EP4. For EP greater than one, `KIMI_MOONEP=both`
runs both transports. Use `0` for ordinary EP or `1` for MoonEP alone.
`KIMI_MOE_REPORT_DIR` optionally
records every rank's loss/gradient trace. The worker explicitly sums dense
DP/CP and expert EDP gradients in place of a training framework's reducer.

The previous per-expert EP layout was validated on 2026-12-07 with eight
Ascend 910B3 devices, Torch/torch_npu 2.13
and CANN 9.2: all six configurations `[2,1,1]`, `[1,2,1]`, `[1,1,2]`,
`[2,2,4]`, `[4,2,2]`, `[1,1,8]` passed 100 optimizer steps. The maximum
absolute output, loss and parameter-gradient differences were `8.345e-07`,
`5.960e-08` and `1.192e-07` respectively. Every rank replayed steps 51–100
from its step-50 checkpoint with exactly equal loss, grad_norm and final weights.
These figures use the FP32 synthetic module test described above.

The expert-axis layout was checked on 2026-12-10 with the four-device MoE
regression and the eight-layer K3 Trainer crop. The former
`TP2 + EP2 + edp_shard_size=2` construction failure completed three AdamW steps
and replayed step 3 from DCP. A converted checkpoint from the previous layout
replayed step 3 on eight devices with identical loss, pre-clip gradient norm
and model tensor values.

Attention Residual keeps Kimi's source-owned block history and parameter names, while its mixing computation delegates to HyperParallel's shared `block_attention_residuals` implementation. `attn_res_backend` may select `eager` or `ascendc`; the latter requires the optional CANN operator package.

The remote Kimi text source imports FLA while defining KDA classes. A scoped compatibility context supplies those constructor and state interfaces during source loading. Training executes KDA through HyperParallel after replacement. Loading the released checkpoint and validating full-scale accuracy and performance remain separate acceptance steps.
