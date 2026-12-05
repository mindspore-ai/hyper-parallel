# Kimi K3 integration notes

The initial draft built a second Kimi text and multimodal model inside HyperParallel. It duplicated the upstream model graph and placed Kimi-only paths across a generic-looking adapter tree. This has been replaced with the PR #1652 integration pattern: load the checkpoint's remote model classes and declare source-path replacements in `kimi_k3_spec.py`.

| Issue | Resolution / current boundary |
| --- | --- |
| Existing draft owned Kimi config, decoder, image fusion, Attention Residual, and model forward code | Removed the duplicate configuration/model/vision implementations. The upstream source retains the decoder, image fusion, block history, and parameter names; its Attention Residual calculation uses the shared HyperParallel functional implementation. |
| Existing KDA and gated-MLA integration duplicated shared attention algorithms | The spec now targets public `KimiDeltaAttention` and `GatedMultiLatentAttention` families. It requests the source-compatible tensor return and independent latent projections for MLA. |
| Kimi latent experts do not map to the generic packed-expert boundary | Added the model-owned `KimiLatentMoE` family under `models/kimi_k3/components`; it adopts router/expert source parameters and uses shared router and SiTU implementations. |
| Kimi temporal vision is not the generic axial vision architecture | Kept its complete implementation in the model-owned `components/vision.py`; the projector is provided through `SpatialPatchProjection`. |
| Remote Transformers imports moved `OutputRecorder`, and current mask APIs may differ | Added a source-import hook and local compatibility binding before remote source construction. |
| The active Torch 2.13 environment has no `fla-core` | Recorded as an environment limitation. Upstream Kimi source imports FLA symbols while defining KDA classes; full remote-model construction and checkpoint loading remain to be verified with the target model dependencies installed. |

Focused local tests cover family registration/path declarations, source-model loader behavior with a stand-in source class, KDA source parameter adoption, trainable latent-MoE source adoption, and grouped vision-projector outputs/gradients. No pretrained weights were downloaded; no large-model precision, multi-rank, or performance experiments were run.
