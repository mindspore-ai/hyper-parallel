# Kimi K3 integration notes

## Review follow-up on 2026-12-12

The PR is based on upstream `01ac4f08`. The [training example](../../examples/training_demo/kimi_k3/train_vlm.yaml)
exercises the native Trainer, including temporal pooling and checkpointing. See
[model setup](../../hyper_parallel/models/kimi_k3/README.md) for the pinned source and launch commands.

* TP uses sequence parallelism. The router consumes each local sequence slice once.
  EP shards the stacked expert axis. Ordinary EP remains the default and MoonEP
  is opt-in. Both use grouped SiTU projections for nonempty NPU BF16/FP16 inputs.
* The embedding wrapper preserves the original forward and translates the padding
  row to its local index. QB excludes padding, and packed causal targets stop at
  document boundaries before CP slicing. Checkpoint state tracks model parts.
* KDA preserves the adopted output gate. Vision construction reads the original
  configuration and accounts for temporal pooling when counting projector outputs.
  FSDP groups optional vision and nested experts separately from decoder blocks.

### Module checks

The targeted unit suite passed 219 tests. On eight NPUs, eight MoE configurations
passed ten FP32 optimizer steps and checkpoint replay. The maximum absolute output
and parameter-gradient errors were `3.58e-7` and `3.73e-8`. Two-device MoonEP
tests also replayed steps 51–100 from step 50 with matching logged metrics and weights.
NPU BF16 grouped projections matched the per-expert reference for balanced, skewed,
partially empty and all-empty inputs, including gradients.

The 27-layer eager vision and projector comparison against the pinned HF source
matched all 339 forward, 338 activation-gradient and 169 parameter/input-gradient
checks on the image and three-frame fixture. SDPA changed the result and remains
outside this parity claim. Two-device KDA Ulysses and two- and four-device gated
MLA passed. The four-device KDA state test failed on both upstream and the PR
at the same `k_conv1d.weight[405, 0, 2]` gradient (1 of 2,048 entries, absolute
difference `3.815e-6` against `2e-6`). An earlier PR run also saw a state-core
forward difference of `4.883e-4`. It did not recur in the paired rerun.
The test tolerances remain unchanged.

### Trainer comparison

These are paired diagnostic runs on a randomly initialized crop with eight
decoder layers and two visual blocks, using a common weight snapshot, fresh
AdamW state, BF16 computation, FP32 row reductions on TP, seed 99173 and global
batch size 8. The eight-device topology uses DP2, TP2 with SP, CP2, EP4, dense
FSDP4 and expert FSDP2. HCCL determinism was enabled and Torch deterministic
algorithms ran in warning mode. Samples and supervised positions were checked
before comparing the logged loss and pre-clipping global gradient norm.
A step is flagged if it exceeds both the absolute and relative limits for
a metric (0.005 and 0.5% for loss, 0.125 and 1% for gradient norm).

| 100 updates against one device | Peak relative loss error | Peak relative norm error | Flagged norm steps |
| --- | ---: | ---: | ---: |
| WikiText, packed TND | 0.06756% | 0.88803% | 0 |
| SimpleVQA and WikiText, MoonEP | 0.28711% | 5.92075% | 50 |

The mixed run used 400 images, 400 text rows and 26,003 supervised targets.
Loss stayed within the diagnostic limits. **Mixed training gradient parity
remains open.** The peak norm error was 6.20768% using ordinary EP, and 6.48887%
with MoonEP and TP1/CP1. Neither switching off MoonEP nor removing TP/CP solved it.
Starting the single-device control from the eight-device step-90 model and AdamW
state reduced the peak difference over steps 91–100 from 5.327% to 2.588%.
This implicates accumulated trajectory differences without identifying a unique cause.

Two complete eight-device mixed runs reproduced the logged loss and gradient
norm at each of the 100 steps. The latest step-90 DCP replay matched steps
91–100, including input hashes, learning rate and sampled QB counters. One
earlier replay differed at steps 99 and 100 (final loss delta +0.00105 and norm
delta -0.064). Exact repeatability across restarts is still unproven.

The native Trainer runs without generated artifacts. Optional code generation
cannot yet locate the remote model constructors across source files. Full-size
released weights and throughput are outside this crop comparison.

## Earlier implementation history

The notes below include the former RaggedShard implementation, superseded by
expert-axis sharding.

The initial draft built a second Kimi text and multimodal model inside HyperParallel. It duplicated the upstream model graph and placed Kimi-only paths across a generic-looking adapter tree. This has been replaced with the PR #1652 integration pattern: load the checkpoint's remote model classes and declare source-path replacements in `kimi_k3_spec.py`.

| Issue | Resolution / current boundary |
| --- | --- |
| Existing draft owned Kimi config, decoder, image fusion, Attention Residual, and model forward code | Removed the duplicate configuration/model/vision implementations. The upstream source retains the decoder, image fusion, block history, and parameter names; its Attention Residual calculation uses the shared HyperParallel functional implementation. |
| Existing KDA and gated-MLA integration duplicated shared attention algorithms | The spec uses the shared `KimiDeltaAttention` family and Kimi adapters over the shared gated MLA members. The adapters unpack the attention output for the source decoder and retain independent latent projections. |
| Kimi latent experts do not map to the generic packed-expert boundary | Added the model-owned `KimiLatentMoE` family under `models/kimi_k3/components`; it adopts router/expert source parameters and uses shared router and SiTU implementations. |
| Kimi temporal vision is not the generic axial vision architecture | Kept its complete implementation in the model-owned `components/vision.py`; the projector is provided through `SpatialPatchProjection`. |
| Remote Transformers imports moved `OutputRecorder`, and current mask APIs may differ | Added a source-import hook and local compatibility binding before remote source construction. |
| The active Torch 2.13 environment has no `fla-core` | Recorded as an environment limitation. Upstream Kimi source imports FLA symbols while defining KDA classes; full remote-model construction and checkpoint loading remain to be verified with the target model dependencies installed. |

The initial migration tests covered family registration and path declarations, loading with a stand-in source class, KDA and latent MoE parameter adoption, and grouped vision-projector outputs and gradients. The Trainer acceptance below exercised the remote source with randomly initialized crop weights.

## Trainer acceptance and repair

The acceptance run at `fdf01baa` used an eight-layer K3 crop from HF revision
`c7945ea0e737dcaddd22c68ddb7639b1407c081c`, WikiText and SimpleVQA. It resolved
19 mesh configurations. The logs are retained locally under
`output/kimi_k3_matrix_fdf01baa/`.

| Reproduced issue | First observed evidence |
| --- | --- |
| AttnRes projection parameters were absent from the sharding plan | `logs/all_pristine_tnd.log` records 17 uncovered parameters on all eight ranks. |
| KDA adopted state was left uninitialized after materialization | `logs/unmodified_init_probe.log` records invalid `A_log` and output norm weights in all six KDA layers. |
| Embedding initialization used a global padding row on local storage | `logs/mixed_diag_layout_tnd.log` and `logs/fsdp2_forward_diag_bsnd.log` record row 163839 on a shard of 81920 rows. |
| Trainer labels and packed metadata did not reach the right consumers | `logs/single_layout_diag_v3_tnd.log` records rejection of `shift_labels`. `logs/wiktext_layout_inner_v3.log` shows the causal-LM wrapper losing packed metadata. `logs/cp2_forward_diag_tnd.log` shows the CP MLA member rejecting KDA metadata. |
| Static FSDP prefetch crossed a conditional branch | `logs/fsdp2_forward_diag_bsnd_v2.log` records decoder backward prefetching the projector in a text-only batch and aborting before the optimizer. |
| QB required manual optimizer and checkpoint wiring | The single-card image diagnostic used a manual optimizer hook. Trainer continuation also needs QB state via its training checkpoint lifecycle. |
| Expert checkpoint shapes differed across EP ranks | `kimi_k3_trainer_repair/logs/all8_tnd_resume.log` records a saved shape of `(16384,)` and a destination shape of `(0,)` for an expert weight on a non-owner rank. |
| Dense KDA CP gradient tolerance was exceeded | `logs/kda_state_component_4npu.log` and `logs/kda_state_upstream_4npu.log` show the same gradient delta and index on the PR and its upstream base. |

### Repair implementation

1. Declare replicated parameter layouts on the AttnRes projection leaves.
   A replicated naming role alone did not create a planner boundary.
2. Initialize adopted KDA convolution, recurrent state and output norm only
   when their source parameters are on meta. Initialize the adopted MoE router
   at the same lifecycle boundary. Map the embedding padding row into its
   owning storage slice during initialization and into the owning local vocab
   during TP lookup.
3. Add a prepared-training forward on the existing HF model subclass. The
   forward uses the source decoder and HyperParallel LM head, sends document
   bounds to both attention types, keeps recurrent state metadata at KDA, and
   uses the Trainer's aligned targets for loss.
4. Expand source-processor image placeholders before packing. Keep image starts
   in global token coordinates and resolve the projected feature rows for each
   CP/TP slice. Packed alignment padding remains a separate attention segment
   and is excluded from target loss and QB statistics.
5. Keep vision, decoder and nested expert units in separate FSDP prefetch chains.
   Run EP expert computation through the wrapped expert container so FSDP
   materialization and gradient hooks execute. Permit the no-op singleton
   expert FSDP shard placement next to RaggedShard and account for ragged
   expert shards in global gradient clipping. Fused AdamW updates the owned flat
   storage and skips empty non-owner slots while retaining DCP layouts for the
   parameters and moments. Preserve the original expert matrix shape when the
   builder unwraps its DTensor for local execution. FSDP uses that shape to
   rebuild its persistent layout on both owner and non-owner ranks. DCP can then
   write matrix regions from owners and construct an empty read plan for the
   local storage on non-owners.
6. Commit QB after Trainer optimizer updates and keep its per-layer completed
   update counters in DCP Trainer state. The usual model checkpoint already
   carries the expert correction biases.

The native Trainer entry points are `scripts/train_lm.py` and
`scripts/train_vl.py`. Repair logs, exact recipes, and checkpoints are under
`output/kimi_k3_trainer_repair/`. The repair runs use the existing offline
replay data and source checkout. Temporary diagnosis-only model forwarding,
padding-index removal, and disabled prefetch are absent from the acceptance
recipes.

### Native Trainer verification

The runs below used Ascend 910B3, Torch and torch_npu 2.13, and CANN 9.2.
The crop has eight decoder layers, six KDA layers, two gated MLA layers,
Attention Residual, dense SiTU, seven latent MoE layers, the vision tower
and the projector. Parallel runs used the standard FSDP prefetch and kept
`debug.check_fsdp_runtime=true` for the combined acceptance cases.

| Trainer and input | Parallelism and result | Local evidence under `output/kimi_k3_trainer_repair/` |
| --- | --- | --- |
| `TextTrainer`, WikiText BSND | Single device and FSDP2 each completed one update | `logs/bsnd_single_v2.log`, `logs/bsnd_fsdp2_v3.log` |
| `TextTrainer`, WikiText TND | TP2 and CP2 each completed one update. Packed offsets and local CP segments were logged. | `logs/tnd_tp2_v3.log`, `logs/tnd_cp2_v2.log` |
| `TextTrainer`, WikiText variable-length TND | Eight devices with DP2, FSDP2, TP2, CP2 and EP4 completed three updates, with a successful DCP save from all ranks at step 2. The step-3 loss was `12.202822457107843`. | `logs/all8_tnd_dcp_fixed.log`, `evidence/all8_tnd_dcp_fixed/cases/runtime/metrics.jsonl` |
| `TextTrainer`, WikiText BSND | The same eight-device topology completed one update with 1,020 supervised targets and loss `12.1938`. | `logs/all8_bsnd.log` |
| `TextTrainer`, WikiText short TND | The same eight-device topology completed 100 updates at 64 tokens per packed sample, with fully functional K3 layers and DCP saves at steps 50 and 100. The last step logged loss `12.0198` and gradient norm `17.8876`. | `logs/all8_tnd_100.log`, `checkpoint_100/` |
| `TextTrainer`, WikiText 512-token TND | The same topology also completed 100 updates on the original variable-length documents, with 1,020 targets per step and DCP saves at steps 50 and 100. The last step logged loss `12.1003` and gradient norm `6.45613`. All seven QB counters reached 100 on every rank. | `logs/all8_tnd_512_100.log`, `all8_tnd_512_100_checks.json` |
| `VLMTrainer`, packed SimpleVQA | Single device and CP2 each completed one update with real pixels. | `logs/vlm_single_v3.log`, `logs/vlm_image_cp2.log` |
| `VLMTrainer`, mixed WikiText and SimpleVQA | Four devices with DP2, FSDP2 and CP2 completed an update with image pixels on ranks 0–1 and pure text on ranks 2–3. The step used 66 supervised targets and had finite loss `12.303`. | `logs/vlm_mixed_real.log` |
| `VLMTrainer`, mixed WikiText and SimpleVQA | The eight-device DP2, FSDP2, TP2, CP2 and EP4 topology completed an update with real image pixels on one data-parallel lane and pure text on the other. The step used 66 supervised targets and logged loss `12.1671` and gradient norm `27.2293`. | `logs/vlm_mixed_all8.log`, `evidence/vlm_mixed_all8/cases/runtime/metrics.jsonl` |
| `TextTrainer`, single-device DCP and QB | Resuming step 1 reproduced the step-2 input SHA-256, loss and pre-clip gradient norm exactly. The seven QB counters advanced from 1 to 2 without manual hooks. | `qb_resume_comparison.json` |
| `TextTrainer`, eight-device DCP and QB | All ranks restored step 2 and completed step 3. The step-3 input hash, loss and gradient norm (`6.690092086791992`) exactly matched the continuous run. All 836 model chunks and all 1,564 shared optimizer chunks were bitwise equal. Restore also allocated 108 zero-moment chunks for parameters that had no saved gradients. All seven QB counters advanced from 2 to 3 on every rank. | `logs/all8_tnd_resume_fixed.log`, `all8_dcp_resume_comparison.json` |

The targeted regression suites passed for K3, RaggedShard, FSDP2 metadata and
Trainer checkpointing (119 tests and 58 subtests in `logs/repaired_final_ut.log`).
The warning-assertion test in
`test_clip_grad_layout.py` raises `ModuleNotFoundError: torchvision` in this
environment while `unittest` inspects the Transformers lazy modules.

The separate Codegen sidecar reports a missing `KimiRMSNorm` inline declaration
even when the native eager Trainer exits successfully. The four-device KDA
component gradient tolerance discrepancy also remains reproducible on upstream
`5f347895`. The accepted EP4 configurations use `edp_shard_size=1`.

### Ten-step topology comparison

Single-device, FSDP2 and TP2+CP2 runs loaded the model weights from the same
eight-device step-2 DCP, initialized fresh optimizer state, and processed the
same 20 WikiText rows in order. Each row contained 24- and 40-token documents.
The logs matched the dataset's token and shifted-label hashes, including the
two CP slices that cut through the second document.

| Candidate relative to single device | Mean absolute loss error | Mean relative pre-clip gradient-norm error |
| --- | ---: | ---: |
| FSDP2 | 0.00012 | 0.0163% |
| TP2+CP2 | 0.00557 | 15.9% |

The latter case has an unresolved numerical discrepancy. The first-step
single-device and CP2 norms were `15.0367` and `15.0368`. TP2 alone reproduced
`17.3531`, close to the combined case's `17.3530`. The first embedding output
matched exactly. The first KDA output differed by `0.281%` relative L2. The
first observed routing change was two of 64 tokens in decoder layer index 2.
See `cross_topology_comparison.json`, `tp_first_step_activations.json` and the
`logs/compare_*.log` files for the original comparison.

### TP2 first-step diagnosis

The follow-up used commit `c8b02bcc`, the same step-2 DCP weights and WikiText
rows as the topology comparison, and the original BF16 AscendC recipe.
Diagnostic hooks and artifacts are under
`output/kimi_k3_trainer_repair/tp_localize/`. The hooks do not change the
checked-in Trainer.

1. **First forward difference.** Embedding, layer-0 RMSNorm, Q/K/V
   projection, short convolutions, KDA recurrence and output gating are
   bitwise equal after concatenating the TP head shards. The first difference
   appears at the layer-0 KDA row-parallel `o_proj`. The two rounded BF16 local
   products reproduce the TP Trainer output exactly when added. Offline FP32
   products and accumulation followed by a BF16 cast reproduce the dense
   output within `9.54e-7` maximum absolute error for both microbatches.
   See `single_vs_tp2.json` and `row_reduce_reconstruction.json`.
2. **First backward difference.** Forcing the same MoE expert choices left
   the TP2 norm at `17.3373` versus `15.0367`. Replaying the single-device
   attention, MLP, MoE and LM-head outputs with their original backward
   graphs made the loss and logit gradients identical but left the TP2 norm
   at `17.3270`. The two LM-head input gradients each carry a vocabulary
   shard's contribution. Their average matches the reference within
   `0.212%` relative L2, while each rank's gradient differs by about `100%`.
   The non-SP LM-head template declares an identity input transition, so no
   activation-gradient collective is inserted there. A diagnostic TP
   average at this boundary lowered the aligned norm to `15.3858`.
3. **Decoder input gradients.** After the LM-head adjustment, the first
   backward divergence between TP ranks is at KDA layer index 6. The query,
   key and value projections consume a replicated decoder activation, while
   each rank differentiates only through its local heads. Adding the input
   gradient average at the decoder attention and dense MLP boundaries made
   both ranks' sampled activation gradients equal and reduced the aligned
   norm to `14.8091`.
4. **Expert parameter gradients.** After the boundary adjustments, the
   routed and shared expert matrices retained almost exactly one quarter of
   the reference squared gradient norm per matrix, or about half the norm.
   The custom TP `_ReduceFromTP` returns its incoming adjoint unchanged,
   while the source-layout FSDP path applies a `1 / TP` factor for replicated
   loss. The model's TP-sharded expert weights therefore receive the factor
   without the corresponding sum of TP loss adjoints. Replicated latent
   projections and attention weights are already close to the reference.
   Scaling only the TP-sharded expert weight gradients by two brought the
   aligned TP2 norm to `15.0325`, compared with `15.0367` on one device.

The ten-step replay preserved learned routing and matched all 20 input and
shifted-label hashes on each TP rank. The initial model weights came from
the same DCP, and every run started with a fresh optimizer.

| TP2 variant compared with one device | Mean absolute loss error | Mean relative pre-clip gradient-norm error |
| --- | ---: | ---: |
| Original Trainer | 0.00587 | 15.674% |
| Diagnostic LM-head and decoder input gradient averages | 0.00535 | 1.357% |
| Input gradient averages and diagnostic expert weight rescaling | 0.00460 | 0.406% |

See `tp2_10step_diagnostic_comparison.json` for the individual logged steps.

These first results use production-mode TP2 with SP disabled, CP1, EP1 and
replicated loss. The post-backward expert scaling probe is outside the production
optimizer and FSDP implementations.

First-step logs are `tp2.log:1041`, `tp2_frozen_route.log:1041`,
`tp2_aligned_backward.log:1041` and `tp2_aligned_expert_scale.log`. See
`aligned_backward_adjoint_comparison.json` for both TP ranks and
`single_boundaries_vs_tp2_aligned_head_decoder_average_v3.json` for per-weight
gradient norm contributions. `run.sh` and `probe.py` reproduce the runs from
the repository root.

### Parallel-mode follow-up

The follow-up used the same checkpoint, initial optimizer state and 20 WikiText
rows. Logs and diagnostic scripts are under
`output/kimi_k3_trainer_repair/tp_followup/`.

| Configuration | Ten-step pre-clip norm mean relative error | Finding |
| --- | ---: | --- |
| TP2 with vocab-parallel loss and diagnostic gradient corrections | 0.444% | The LM head requires a sum. The existing row-parallel backward still sums incoming adjoints, so a blanket SUM at every input amplified the first-step norm to 189.823. The scoped diagnostic used a decoder input average and compensated the duplicated parameter adjoints. |
| TP2+EP2, original | 16.185% | The combined case reproduced the TP discrepancy at EP2. |
| TP2+EP2, diagnostic boundary and shared-expert corrections | 0.764% | Routed expert matrices stay on EP owners, so the diagnostic skips TP rescaling for them. Both DP lanes replayed the same input rows as the one-device reference. |
| TP2 with SP, original | 2.829% | First-step loss was 12.1918 versus 12.1570 on one device. The first output difference relative to TP2 without SP was latent MoE in decoder layer index 1. |
| TP2 with SP, diagnostic MoE gather/scatter and replicated-gradient scaling | 0.309% | First-step norm was 15.0574 versus 15.0367 on one device. The ten-step mean absolute loss error dropped from 0.02373 to 0.00492. |

`minimal.py` reproduces the collective distinction with two Gloo ranks and a
4-by-4 linear. The all-gather adjoint already adds two replicated loss
contributions, so averaging its two input-gradient shards recovers the dense
reference. For vocab-parallel loss the sum recovers the reference. The generic
row-parallel output all-reduce doubles each rank's input gradient when the
incoming adjoint is already replicated. See `minimal.log` and `comparison.json`.

SP and non-SP TP2 matched through layer-1 attention and agreed on layer-1
expert IDs after reassembling the token slices. Layer-1 MoE output then differed
by 88.58% relative L2. Its boundary declares TP-replicated tokens on both
sides. The preceding SP block supplies different token slices to each rank,
so the expert TP all-reduce adds contributions for different tokens. Gathering
the token sequence before MoE and slicing its result made the layer-1 MoE
output bitwise equal to TP2 without SP. In the diagnostic backward, using a
slice-only input adjoint kept TP-sharded expert norms near the reference and
left replicated routing and latent projection gradients about twice as large.
Correcting the latter in the probe produced the ten-step result above. See
`sp_boundary_comparison.json`, `sp_gradient_groups.json` and `comparison.json`.

Other unresolved cases:

- **Codegen.** Native observation emits 34 `KimiRMSNorm` replacements. The
  inherited `nn.RMSNorm` constructor has `normalized_shape`, while Codegen's
  construct-mode detection expects `hidden_size` and `eps`. Its fallback tries
  a source-wrapping constructor and leaves all 34 replacements unresolved.
  Supplying a diagnostic compatible signature advanced generation to a second
  error, where the patch engine could not find constructor call sites such as
  `KimiDeltaAttention`, `KimiMLAAttention` and `KimiSparseMoeBlock` in the root
  modeling file. The language definitions reside in the imported
  `modeling_kimi_linear.py`. See `codegen.log` and `codegen_ctor_probe.log`.
- **Expert data parallel sharding.** A 4-device TP2+EP2 run with
  `edp_shard_size=2` stopped during construction on all ranks. RaggedShard
  rejects a second non-singleton regular shard axis. Prior 8-device runs used
  `edp_shard_size=1`. See `tp2_ep2_edp2.log`.
- **Four-device KDA halo regression.** The narrow dense-versus-packed halo
  replay reproduced exactly one AscendC `k_conv1d.weight` excess with error
  `3.814697265625e-6`, for P2P, all-gather and recursive doubling alike. Forward
  outputs matched in all three cases. The common path is the native ShortConv
  backward, which passes `BSND` for dense and `TND` for packed to
  `causal_conv1d_bwd`. The eager convolution probe eliminated this specific
  `k_conv1d.weight` excess but introduced other gradient differences. See
  `kda_halo.log`.

### Reproduce the eight-device Trainer acceptance

Run from the repository root. The launcher below selects the existing test
environment and invokes the standard Trainer script through `torchrun`.

```bash
repair="$PWD/output/kimi_k3_trainer_repair"
matrix="$PWD/output/kimi_k3_matrix_fdf01baa/configs_pristine"
"$repair/run_text.sh" 0,1,2,3,4,5,6,7 13300 21300 all8_tnd_dcp_rerun 8 \
  "$matrix/all_tnd_varlen.yaml" --training.train_iters=3 --training.global_batch_size=2 \
  --debug.check_fsdp_runtime=true --checkpoint.save_ckpt=true --checkpoint.save_steps=2 \
  --checkpoint.checkpoint_dir="$repair/checkpoint_all8_dcp_rerun"
"$repair/run_text.sh" 0,1,2,3,4,5,6,7 13400 21400 all8_tnd_resume_rerun 8 \
  "$matrix/all_tnd_varlen.yaml" --training.train_iters=3 --training.global_batch_size=2 \
  --debug.check_fsdp_runtime=true --checkpoint.save_ckpt=true --checkpoint.save_steps=3 \
  --checkpoint.restore_from="$repair/checkpoint_all8_dcp_rerun/global_step_2" \
  --checkpoint.checkpoint_dir="$repair/checkpoint_all8_resume_rerun"
HP_REPAIR_TIMEOUT=1800 "$repair/run_long.sh" 0,1,2,3,4,5,6,7 15100 23100 all8_tnd_512_100_rerun 8 \
  "$matrix/all_tnd_varlen.yaml" --training.train_iters=100 --training.logging_steps=5 \
  --training.global_batch_size=2 --debug.check_fsdp_runtime=true --model_integration.mode=build \
  --checkpoint.save_ckpt=true --checkpoint.save_steps=50 \
  --checkpoint.checkpoint_dir="$repair/checkpoint_512_100_rerun"
```
