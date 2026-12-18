# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Native HF Glm5Next composition with compact sparse attention metadata."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextForConditionalGeneration as HFGlm5NextForConditionalGeneration,
    Glm5NextModel as HFGlm5NextModel, Glm5NextPreTrainedModel,
    Glm5NextTextModel as HFGlm5NextTextModel, Glm5NextTextForgetGate, Glm5NextVisionModel,
    Glm5NextTextDecoderLayer, Glm5NextTextHyperConnection,
)

from hyper_parallel.components.functional.linear_attention_convolution import (
    fused_causal_conv1d, packed_causal_conv1d, run_causal_short_conv, validate_causal_convolution,
)
from hyper_parallel.components.modules.attention.kimi_delta_attention.cp_kimi_delta_attention import (
    CPKimiDeltaAttentionModule,
)
from hyper_parallel.components.modules.attention.kimi_delta_attention.kimi_delta_attention import (
    KimiDeltaAttentionModule,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.layer_adapter import adopt_source_parameters
from hyper_parallel.components.functional.mhc_pre import mhc_pre

from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_sparse_attention import (
    KPoolSparseAttentionModule,
)
from hyper_parallel.components.modules.vision import (
    PerceptionConvProjector,
    VisionRMSNorm,
    build_vision_module,
    merge_visual_embeddings,
)
from hyper_parallel.components.ops import mhc_post


def is_pluggable_vision_config(vision_config: Any) -> bool:
    """Return True when ``vision_config`` selects a pluggable vision arch such as ``siglip2``."""
    if vision_config is None:
        return False
    arch = (
        vision_config.get("vision_arch")
        if isinstance(vision_config, Mapping)
        else getattr(vision_config, "vision_arch", None)
    )
    return isinstance(arch, str) and bool(arch) and arch != "glm5_next"


def _normalize_glm5_image_grid_hw(
    image_grid_hw: torch.Tensor | None,
    image_grid_thw: torch.Tensor | None,
) -> torch.Tensor | None:
    """Normalize optional ``image_grid_thw`` (T==1) to ``image_grid_hw`` for SigLIP2."""
    if image_grid_hw is not None:
        return image_grid_hw
    if image_grid_thw is None:
        return None
    if image_grid_thw.ndim != 2 or image_grid_thw.shape[1] != 3:
        raise ValueError(f"image_grid_thw must have shape [N, 3], got {tuple(image_grid_thw.shape)}")
    if not bool((image_grid_thw[:, 0] == 1).all().item()):
        raise NotImplementedError("SigLIP2 pluggable vision supports single-frame images (T=1) only")
    return image_grid_thw[:, 1:].contiguous()


class _GlmKDASource:
    """Retain the combined convolution and nested forget-gate checkpoint paths.

    Only source ownership and convolution channel views differ from KDA. The
    recurrent operator, its backward and CP scheduling remain in the common KDA.
    """

    def _adopt_source(self, module: nn.Module) -> None:
        """Retain original modules and expose only the attributes needed by shared KDA."""
        owners = ("q_proj", "k_proj", "v_proj", "conv1d", "forget_gate", "b_proj",
                  "g_a_proj", "g_b_proj", "o_norm", "o_proj")
        adopt_source_parameters(self, module, owners)
        self.num_heads = self.num_k_heads = self.num_v_heads = module.num_heads
        self.head_dim = self.head_k_dim = self.head_v_dim = module.head_dim
        self.key_dim = self.value_dim = self.num_heads * self.head_dim
        self.hidden_size, self.layer_idx = module.hidden_size, module.layer_idx
        self.lower_bound = self.gate_lower_bound = module.forget_gate.safe_gate_lower_bound
        self.safe_gate, self.allow_neg_eigval, self.use_short_conv = True, False, True
        self._returns_tuple = False

    @property
    def A_log(self) -> nn.Parameter:  # pylint: disable=invalid-name
        """Expose the existing gate parameter without registering a second owner."""
        return self.forget_gate.A_log

    @property
    def dt_bias(self) -> nn.Parameter:
        """Expose the original nested bias for the shared KDA kernel."""
        return self.forget_gate.dt_bias

    def _validate_local_contract(self) -> None:
        validate_causal_convolution(self.conv1d)
        if self.backend not in ("eager", "triton", "ascendc"):
            raise ValueError("KDA backend must be eager, triton or ascendc")
        if self.backend != "eager" and (self.head_dim != 128 or self.chunk_size != 64):
            raise ValueError("Fused GLM KDA requires K=V=128 and chunk_size=64")
        if self.lower_bound is None or self.lower_bound >= 0:
            raise ValueError("GLM KDA requires its lower-bounded gate")

    def project_state_gates(self, hidden_states: torch.Tensor) -> tuple:
        """Return the nested forget projection and beta before the shared state kernel."""
        return (self.forget_gate.f_b_proj(self.forget_gate.f_a_proj(hidden_states)), self.b_proj(hidden_states))

    def convolve_inputs(self, operands: tuple, info: Any) -> tuple:
        """Apply the source's single depthwise convolution before splitting Q/K/V."""
        mixed = run_causal_short_conv(torch.cat(operands, dim=-1), self.conv1d,
                                      sequence_info=info, backend=self.conv_backend)
        return mixed.split((self.key_dim, self.key_dim, self.value_dim), dim=-1)


class GlmKimiDeltaAttentionModule(_GlmKDASource, KimiDeltaAttentionModule):
    """GLM parameter ownership with the unchanged single-device KDA computation."""


class CPGlmKimiDeltaAttentionModule(_GlmKDASource, CPKimiDeltaAttentionModule):
    """Reuse KDA pure Ulysses; slice the GLM combined convolution by Q/K/V bank."""

    def __init__(self, *, module: nn.Module, backend: str = "eager", module_fqn: str = "",
                 context: Any = None, ulysses_degree: None = None) -> None:
        """Keep pure Ulysses explicit when the planner constructs this member directly."""
        super().__init__(module=module, backend=backend, module_fqn=module_fqn,
                         context=context, ulysses_degree=ulysses_degree)

    def _convolve_local_heads(self, operands: tuple, info: Any) -> tuple:
        query, key, value, gate, beta = operands
        convolved = []
        conv = self.conv1d
        for bank, tensor in enumerate((query, key, value)):
            channels = tensor.shape[-1]
            start = (bank * self.cp_size + self.cp_rank) * channels
            weight = conv.weight.narrow(0, start, channels)
            bias = None if conv.bias is None else conv.bias.narrow(0, start, channels)
            if info is not None:
                output = packed_causal_conv1d(tensor, conv, info, weight=weight, bias=bias, backend=self.conv_backend)
            elif self.conv_backend != "eager":
                output = fused_causal_conv1d(tensor, weight, bias, backend=self.conv_backend,
                                             dilation=conv.dilation[0])
            else:
                output = torch.conv1d(tensor.transpose(1, 2), weight, bias, stride=conv.stride,
                                      padding=conv.padding, dilation=conv.dilation, groups=channels)
                output = F.silu(output[:, :, :tensor.shape[1]].transpose(1, 2))
            convolved.append(output)
        return *convolved, gate, beta


class Glm5NextFusedHyperConnection(Glm5NextTextHyperConnection):
    """Preserve HF coefficient owners while using Ascend C pre/Sinkhorn backward."""

    def __init__(self, source: Glm5NextTextHyperConnection) -> None:
        """Adopt initialized HF parameters without allocating a second copy."""
        nn.Module.__init__(self)  # pylint: disable=non-parent-init-called
        self.input_norm = source.input_norm
        self.fn, self.base, self.scale = source.fn, source.base, source.scale
        self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps = source.hc_mult, source.hc_sinkhorn_iters, source.hc_eps

    def forward(self, hidden_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the HF order: post gates, residual matrix, collapsed input."""
        collapsed, post, comb, _ = mhc_pre(
            hidden_streams.flatten(2), self.fn, self.scale, self.base, self.hc_mult,
            sinkhorn_iters=self.hc_sinkhorn_iters, norm_eps=self.input_norm.variance_epsilon,
            hc_eps=self.hc_eps, backend="cann")
        return post, comb, collapsed


class Glm5NextFusedDecoderLayer(Glm5NextTextDecoderLayer):
    """Use the source decoder equations with fused mHC before and after each block."""

    def __init__(self, source: Glm5NextTextDecoderLayer) -> None:
        """Reuse source blocks and replace only the mHC execution boundary."""
        nn.Module.__init__(self)  # pylint: disable=non-parent-init-called
        self.block_type, self.hidden_size = source.block_type, source.hidden_size
        for name, child in source.named_children():
            self.add_module(name, Glm5NextFusedHyperConnection(child)
                            if isinstance(child, Glm5NextTextHyperConnection) else child)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None, cache: Any = None, use_cache: bool = False,
                position_embeddings: Any = None, prev_topk_indices: torch.Tensor | None = None,
                **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Keep the original recurrent/sparse branch and shared discrete route handoff."""
        residual = hidden_states
        post, comb, hidden_states = self.attn_hc(hidden_states)
        hidden_states = self.input_layernorm(hidden_states)
        topk_indices = None
        if self.block_type == "linear_attention":
            hidden_states = self.self_attn(hidden_states=hidden_states, cache=cache,
                                           attention_mask=attention_mask, **kwargs)
        else:
            hidden_states, _, topk_indices = self.self_attn(
                hidden_states=hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                cache=cache, use_cache=use_cache, position_embeddings=position_embeddings,
                prev_topk_indices=prev_topk_indices, **kwargs)
        streams = self.attn_hc.hc_mult
        hidden_states = mhc_post(hidden_states, residual.flatten(2), post, comb, streams).unflatten(
            -1, (streams, self.hidden_size))
        residual = hidden_states
        post, comb, hidden_states = self.ffn_hc(hidden_states)
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        hidden_states = mhc_post(hidden_states, residual.flatten(2), post, comb, streams).unflatten(
            -1, (streams, self.hidden_size))
        return hidden_states, topk_indices


class Glm5NextTextModel(HFGlm5NextTextModel):
    """Keep the HF decoder and forward document boundaries to the attention family."""

    def __init__(self, config: Any) -> None:
        """Build the HF layer tree, optionally binding fused mHC equations."""
        super().__init__(config)
        backend = getattr(config, "mhc_backend", "eager")
        if backend not in ("eager", "cann"):
            raise ValueError("GLM mhc_backend must be eager or cann")
        if backend == "cann":
            self.layers = nn.ModuleList(Glm5NextFusedDecoderLayer(layer) for layer in self.layers)

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Preserve HF's decay initialization after sharded meta materialization."""
        if isinstance(module, Glm5NextTextForgetGate):
            if module.safe_gate_lower_bound is not None:
                module.A_log.zero_()
            else:
                module.A_log.uniform_(1.0, 16.0)
                decay = module.A_log.to_local() if hasattr(module.A_log, "to_local") else module.A_log
                decay.log_()
            module.dt_bias.uniform_(math.log(1e-3), math.log(1e-1))
            # These elementwise transforms need no collective. Apply them to the
            # local shard; expm1 has no Hyper DTensor dispatch registration.
            bias = module.dt_bias.to_local() if hasattr(module.dt_bias, "to_local") else module.dt_bias
            dt = bias.exp().clamp_min(1e-4)
            bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            return
        super()._init_weights(module)

    def forward(self, *args: Any, attention_mask: Any = None, **kwargs: Any) -> Any:
        """Bypass dense mask construction only for the integrated sparse text path."""
        packed = any(kwargs.get(name) is not None for name in ("actual_seq_len", "cu_seq_lens_q", "cu_seq_lens_k"))
        indexed = [layer for layer in self.layers if layer.block_type != "linear_attention"]
        sparse = bool(indexed) and all(isinstance(layer.self_attn, KPoolSparseAttentionModule) for layer in indexed)
        if packed and (not sparse or len(indexed) != len(self.layers)):
            raise ValueError("Packed recurrent-layer reset has not been integrated")
        if sparse:
            # Unpadded recurrent layers accept None; only the original HF indexer needs a dense token mask.
            if attention_mask is not None:
                raise ValueError("Sparse training uses cumulative document boundaries, not custom masks")
            if kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
                raise ValueError("Sparse training does not support KV cache")
            attention_mask = dict.fromkeys(self.config.layer_types)
        # These belong to the enclosing HF LM loss, not attention or its kernels.
        kwargs.pop("shift_labels", None)
        kwargs.pop("num_items_in_batch", None)
        return super().forward(*args, attention_mask=attention_mask, **kwargs)


class Glm5NextModel(HFGlm5NextModel):
    """Preserve the vision/text composition with optional pluggable SigLIP2 vision replacement."""

    def __init__(self, config: Any) -> None:
        """Construct each submodel once, swapping ``self.visual`` when ``vision_arch`` opts in."""
        # Skip the stock constructor: it would allocate a second vision/text tree.
        Glm5NextPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self._uses_pluggable_vision = is_pluggable_vision_config(getattr(config, "vision_config", None))
        if self._uses_pluggable_vision:
            self.visual = build_vision_module(
                config.vision_config,
                llm_hidden_size=int(config.text_config.hidden_size),
            )
        else:
            self.visual = Glm5NextVisionModel._from_config(config.vision_config)
        self.language_model = Glm5NextTextModel._from_config(config.text_config)
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Keep pluggable vision norm and projector initialization intact during HF post_init."""
        if isinstance(module, VisionRMSNorm):
            nn.init.ones_(module.weight)
            return
        if isinstance(module, PerceptionConvProjector):
            module.init_weights()
            return
        super()._init_weights(module)

    def _should_force_dummy_vision(self) -> bool:
        """Keep autograd connected on all-empty batches when language is frozen and vision trains."""
        if not self._uses_pluggable_vision:
            return False
        return (
            self.visual.has_trainable_params()
            and not any(param.requires_grad for param in self.language_model.parameters())
        )

    def _build_1d_position_ids(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Build sequential 1D position IDs expanded to mRoPE 3-axis layout when required."""
        positions_1d = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
        rope_scaling = getattr(self.config.text_config, "rope_scaling", None)
        uses_mrope = isinstance(rope_scaling, Mapping) and "mrope_section" in rope_scaling
        if uses_mrope:
            return positions_1d.unsqueeze(0).expand(3, -1, -1).contiguous()
        return positions_1d.contiguous()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run native HF multimodal forward, or the decoupled SigLIP2 + Encoder-DP path."""
        encoder_parallel_plan = kwargs.pop("encoder_parallel_plan", None)
        image_grid_hw = kwargs.pop("image_grid_hw", None)
        if not self._uses_pluggable_vision:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                **kwargs,
            )

        if pixel_values_videos is not None or video_grid_thw is not None:
            raise NotImplementedError("SigLIP2 pluggable vision currently supports image inputs only")
        resolved_grid_hw = _normalize_glm5_image_grid_hw(image_grid_hw, image_grid_thw)

        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("either input_ids or inputs_embeds must be provided")
            inputs_embeds = self.language_model.get_input_embeddings()(input_ids)

        vis_out = self.visual(
            pixel_values,
            resolved_grid_hw,
            encoder_parallel_plan=encoder_parallel_plan,
            force_dummy_on_empty=self._should_force_dummy_vision(),
        )
        if input_ids is not None:
            image_token_id = int(getattr(self.config, "image_token_id", 154854))
            inputs_embeds = merge_visual_embeddings(
                inputs_embeds,
                input_ids,
                vis_out.features,
                image_token_id,
                grad_anchor=vis_out.grad_anchor,
            )
        elif vis_out.grad_anchor is not None:
            inputs_embeds = inputs_embeds + vis_out.grad_anchor.to(dtype=inputs_embeds.dtype) * 0.0

        if position_ids is None:
            position_ids = self._build_1d_position_ids(
                inputs_embeds.shape[0],
                inputs_embeds.shape[1],
                inputs_embeds.device,
            )
        return self.language_model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


class Glm5NextForConditionalGeneration(HFGlm5NextForConditionalGeneration):
    """Retain the HF LM and multimodal forward with optional pluggable SigLIP2 vision."""

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> Any:
        """Use the HF construction lifecycle through the framework's native-model API."""
        return cls._from_config(config, **kwargs)

    def __init__(self, config: Any) -> None:
        """Use the original HF parameter names and initialization lifecycle."""
        # Skip the stock constructor: it would allocate a second vision/text tree.
        Glm5NextPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        for name in ("linear_attention_backend", "mhc_backend"):
            if hasattr(config, name):
                setattr(config.text_config, name, getattr(config, name))
        self.model = Glm5NextModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.router_aux_loss_coef = config.text_config.router_aux_loss_coef
        self.num_experts = config.text_config.num_local_experts
        self.num_experts_per_tok = config.text_config.num_experts_per_tok
        self.post_init()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Forward optional ``image_grid_hw`` and ``encoder_parallel_plan`` through the HF head."""
        if not getattr(self.model, "_uses_pluggable_vision", False):
            kwargs.pop("image_grid_hw", None)
            kwargs.pop("encoder_parallel_plan", None)
            return super().forward(*args, **kwargs)
        return super().forward(*args, **kwargs)
