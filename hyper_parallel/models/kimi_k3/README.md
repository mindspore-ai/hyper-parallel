# Kimi K3 model integration

Kimi K3 construction uses the checkpoint's Transformers remote model classes, keeping its multimodal input path, decoder, Attention Residual flow, and output behavior upstream-owned. The `ModelAdapterSpec` replaces compatible source modules during build: KDA, gated MLA, SiTU MLP, RMSNorm, and the causal-LM head use existing HyperParallel families; latent routed MoE and temporal MoonViT use Kimi-owned families under `models/kimi_k3/components`.

The shared gated-MLA family retains the source's separate Q/KV down-projection matrices and tensor-return contract. The Kimi latent-MoE family adopts source expert and router parameters while preserving each expert's independent matrices. Vision projection uses the reusable `SpatialPatchProjection` family.

Training-mode latent MoE records K3's sigmoid-router top-(k+1) cutoff histograms. Register `register_kimi_quantile_balancing_hook(optimizer, model, process_group=None)` once for each optimizer so the accumulated expert biases update after optimizer steps. QB histogram and update-count state is exposed by each latent-MoE module's `quantile_balancer.state_dict()` and must be saved/restored as a training-state sidecar; it is not part of the HF model `state_dict`.

Attention Residual keeps Kimi's source-owned block history and parameter names, while its mixing computation delegates to HyperParallel's shared `block_attention_residuals` implementation. `attn_res_backend` may select `eager` or `ascendc`; the latter requires the optional CANN operator package.

The remote Kimi text source imports `fla-core` while defining KDA classes. That dependency is required to construct the upstream source model, even though HyperParallel replaces its KDA forward path afterward. This checkout's Torch 2.13 environment does not have `fla-core`, so focused adapter tests run locally, but loading the complete remote model and checkpoint must be validated in the target runtime with the model dependencies installed. No pretrained weights or full-scale accuracy/performance results are included here.
