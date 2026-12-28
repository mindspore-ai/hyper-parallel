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

from functools import wraps
from inspect import signature
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextForConditionalGeneration as HFGlm5NextForConditionalGeneration,
    Glm5NextModel as HFGlm5NextModel, Glm5NextPreTrainedModel,
    Glm5NextTextModel as HFGlm5NextTextModel, Glm5NextTextForgetGate, Glm5NextTextMoE,
    Glm5NextVisionModel as HFGlm5NextVisionModel,
)

from hyper_parallel.components.losses.chunked_cross_entropy import chunked_cross_entropy
from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_indexer import KPoolIndexer
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsModule
from hyper_parallel.core.utils.communication import differentiable_all_reduce
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderLocalInputs
from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelPlan
from hyper_parallel.models.materialization import register_rebuildable_buffer

from .components.kpool_attention import build_kpool_attention
from .components.linear_attention import GlmKimiDeltaAttention
from .components.mhc import Glm5NextFusedDecoderLayer
from .components.moe import Glm5NextTrainingMoE
from .components.mtp import Glm5NextMTP
from .components.vision_parallel import Glm5NextVisionParallelMixin

_HF_MODEL_FORWARD = signature(HFGlm5NextModel.forward)
_HF_FORWARD = signature(HFGlm5NextForConditionalGeneration.forward)


def _kl_metadata(kwargs: dict[str, Any]) -> tuple | None:
    """Carry global row counts across CP and any local mask into each indexer."""
    if kwargs.get("document_counts") is not None:
        return kwargs["cu_seq_lens_q"], kwargs["document_counts"][0]
    mask = kwargs.get("kl_query_mask")
    counts = kwargs.get("lm_row_counts")
    if mask is None and counts is None:
        return None
    return mask, kwargs.get("kl_valid_count"), counts


def _validate_mtp_loss(kwargs: dict[str, Any], external_count: bool) -> None:
    """Require document counts when packed boundaries are supplied."""
    unsupported = ("actual_seq_len", "cu_seq_lens", "cu_seq_lens_q", "cu_seq_lens_k")
    documents = kwargs.get("document_counts")
    if external_count or (documents is None and any(kwargs.get(key) is not None for key in unsupported)):
        raise ValueError("GLM MTP expects continuous rows with token-weighted local loss")


def _document_weights(documents: torch.Tensor, offsets: list[int], language: nn.Module,
                      targets: torch.Tensor) -> torch.Tensor:
    """Expand per-document MTP weights and select this CP rank's tokens."""
    weights = documents[0].float() / documents[1].clamp_min(1)
    repeats = weights.new_tensor(offsets, dtype=torch.long).diff()
    row_weights = weights.repeat_interleave(repeats, output_size=offsets[-1]).unsqueeze(0)
    context = getattr(language.layers[-1].self_attn, "cp_context", None)
    if context is not None:
        row_weights = row_weights.narrow(1, context.rank * targets.size(1), targets.size(1))
    return row_weights


def _mtp_loss(head: nn.Linear, prediction: torch.Tensor, targets: torch.Tensor, vocab_size: int,
              row_weights: torch.Tensor | None = None) -> torch.Tensor:
    """Use the TP head boundary for global logits and recompute only one chunk at a time."""
    if head.weight.size(0) == vocab_size and row_weights is None:
        return chunked_cross_entropy(prediction, targets.contiguous(), head.weight, chunk_size=256)

    def chunk_loss(hidden: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
        """Compute summed global cross entropy for a single token chunk.

        Args:
            hidden: Local chunk of prediction states.
            labels: Corresponding global vocabulary IDs.
            weights: Optional token weights in the same gathered TP order.
        """
        logits = head(hidden).float()
        if row_weights is None:
            return F.cross_entropy(logits.flatten(0, 1), labels.reshape(-1), reduction="sum")
        values = F.cross_entropy(logits.flatten(0, 1), labels.reshape(-1), reduction="none")
        if weights is not None:
            return (values.view_as(labels) * weights).sum()
        return (values.view_as(labels).sum(1) * row_weights).sum()

    # The head gathers each chunk in TP-rank order. Slice the same interval
    # from every sequence shard before flattening the labels for that call.
    local_length = prediction.size(1)
    if targets.size(1) % local_length:
        raise ValueError("GLM MTP targets must cover complete sequence shards")
    by_rank = targets.unflatten(1, (-1, local_length))
    width = max(1, 256 // (by_rank.size(1) * prediction.size(0)))
    chunks = by_rank.split(width, dim=2)
    weights = [None] * len(chunks)
    if row_weights is not None and row_weights.ndim == 2:
        weights = [part.flatten(1) for part in row_weights.reshape_as(by_rank).split(width, dim=2)]
    return sum(checkpoint(chunk_loss, hidden, labels.flatten(1), weight, use_reentrant=False)
               for hidden, labels, weight in zip(prediction.split(width, dim=1), chunks, weights))


def _merge_vision_rows(embeddings: torch.Tensor, plan: EncoderParallelPlan,
                       image_inputs: EncoderLocalInputs) -> torch.Tensor:
    """Inject features into the decoder interval selected by the shared routing plan."""
    layout = plan.decoder_layout
    start, stop = layout.global_start, layout.global_stop
    layout.validate_hidden(embeddings)
    if layout.tp_size > 1 or layout.sequence_parallel:
        # TP embeddings and SP slices may alias tensors needed by autograd.
        embeddings = embeddings.clone()
    records, anchor = plan.encode_and_route(image_inputs)
    # Route records use global positions, while the decoder consumes only its local CP/SP interval.
    for item, feature in records:
        feature_start = item.decoder_token_start + item.feature_row_start
        lo = max(feature_start, start)
        hi = min(feature_start + feature.shape[0], stop)
        if lo < hi:
            source = feature[lo - feature_start:hi - feature_start]
            embeddings[item.batch_index, lo - start:hi - start] = source.to(embeddings)
    # Keep the encoder's backward collectives live on ranks with no routed rows.
    return embeddings + anchor.to(embeddings)


def _zero_embedding_padding_row(module: nn.Embedding, padding_idx: int) -> None:
    """Zero the local shard row holding the global padding token id."""
    weight = module.weight
    num_embeddings = getattr(module, "num_embeddings", weight.shape[0])
    if padding_idx < 0:
        padding_idx += num_embeddings
    if padding_idx < 0 or padding_idx >= num_embeddings:
        return
    local_weight = weight.to_local() if hasattr(weight, "to_local") else weight
    if local_weight.ndim == 0 or local_weight.shape[0] == 0:
        return
    global_rows = weight.shape[0] if hasattr(weight, "shape") and len(weight.shape) > 0 else num_embeddings
    local_offset = 0
    mesh = getattr(weight, "device_mesh", None)
    placements = getattr(weight, "placements", None)
    if hasattr(weight, "to_local") and mesh is not None and placements is not None:
        for axis, placement in enumerate(placements):
            is_shard_dim0 = getattr(placement, "is_shard", lambda *_args: False)(0)
            if not is_shard_dim0 or getattr(placement, "dim", None) != 0:
                continue
            try:
                shard_count = mesh.get_device_num_along_axis(axis)
                shard_rank = mesh.get_local_rank(axis)
                if hasattr(placement, "local_range"):
                    local_start, _ = placement.local_range(shard_rank)
                elif getattr(placement, "uneven_shard", False):
                    from hyper_parallel.core.dtensor.layout import infer_ceil_chunk_range
                    local_start, _ = infer_ceil_chunk_range(global_rows, shard_count, shard_rank)
                else:
                    from hyper_parallel.core.dtensor.layout import infer_balanced_chunk_range
                    local_start, _ = infer_balanced_chunk_range(global_rows, shard_count, shard_rank)
                local_offset = local_start
                break
            except (AttributeError, RuntimeError, ValueError):
                local_offset = 0
                break
    local_row = padding_idx - local_offset
    if 0 <= local_row < local_weight.shape[0]:
        local_weight[local_row].fill_(0)


class Glm5NextTextModel(HFGlm5NextTextModel):
    """Keep the HF decoder and forward document boundaries to the attention family."""

    def __init__(self, config: Any) -> None:
        """Build the HF layer tree, optionally binding fused mHC equations."""
        super().__init__(config)
        self.sequence_input = nn.Identity()
        config.use_cache = False
        config.kpool_layout = getattr(config, "kpool_layout", "expanded")
        kda_cp = getattr(config, "kda_cp", None) or {}
        if kda_cp and "ulysses_degree" not in kda_cp:
            kda_cp = {"ulysses_degree": 1, **kda_cp}
        for layer in self.layers:
            if layer.block_type == "linear_attention":
                layer.self_attn = GlmKimiDeltaAttention(module=layer.self_attn, **kda_cp)
            else:
                layer.self_attn = build_kpool_attention(layer.self_attn)
        backend = getattr(config, "mhc_backend", "eager")
        if backend not in ("eager", "cann"):
            raise ValueError("GLM mhc_backend must be eager or cann")
        if backend == "cann":
            for index, layer in enumerate(self.layers):
                self.layers[index] = Glm5NextFusedDecoderLayer(layer)

        if getattr(config, "mtp_weight", 0.0):
            if getattr(config, "num_nextn_predict_layers", 1) != 1:
                raise ValueError("GLM MTP requires exactly one next-token prediction layer")
            self.layers.append(Glm5NextMTP(config))
            self.post_init()

        if getattr(config, "use_grouped_experts", True):
            for layer in self.layers:
                if isinstance(layer.mlp, Glm5NextTextMoE):
                    layer.mlp = Glm5NextTrainingMoE(layer.mlp, config.num_hidden_layers)

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Preserve HF's decay initialization after sharded meta materialization."""
        if isinstance(module, nn.Embedding):
            padding_idx = getattr(module, "_hp_padding_idx", module.padding_idx)
            if padding_idx is not None:
                saved_padding_idx = module.padding_idx
                module.padding_idx = None
                try:
                    super()._init_weights(module)
                finally:
                    module.padding_idx = saved_padding_idx
                _zero_embedding_padding_row(module, int(padding_idx))
                return
        if isinstance(module, KPoolIndexer):
            module.index_kpool_compress_ape.zero_()
            module.index_kpool_compress_gate.fill_(1)
            return
        if isinstance(module, GroupedExpertsModule):
            module.gate_up_proj.normal_(std=self.config.initializer_range)
            module.down_proj.normal_(std=self.config.initializer_range)
            return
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
        if kwargs.get("actual_seq_len") is not None:
            raise ValueError("GLM packed training requires leading-zero cu_seq_lens")
        if attention_mask is not None:
            if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
                raise ValueError("GLM training expects a two-dimensional token mask")
            torch._assert_async(  # pylint: disable=protected-access
                (attention_mask == 1).all(), "GLM training requires unpadded sequences",
            )
        if kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
            raise ValueError("Sparse training does not support KV cache")
        attention_mask = dict.fromkeys(self.config.layer_types)
        metadata = _kl_metadata(kwargs)
        for name in ("kl_query_mask", "kl_valid_count", "lm_row_counts", "document_counts"):
            kwargs.pop(name, None)
        if metadata is not None:
            for kind in attention_mask:
                if kind != "linear_attention":
                    attention_mask[kind] = metadata
        # These belong to the enclosing HF LM loss, not attention or its kernels.
        kwargs.pop("shift_labels", None)
        kwargs.pop("num_items_in_batch", None)
        capture = kwargs.pop("mtp_states", None)
        embeddings = kwargs.get("inputs_embeds")
        if embeddings is not None:
            local = self.sequence_input(embeddings)
            # SP destinations are local to this TP rank. Slice once at the
            # standard decoder boundary before writing the routed rows.
            routed = kwargs.pop("glm_sp_vision", None)
            if routed is not None:
                local = _merge_vision_rows(local, *routed)
            kwargs["inputs_embeds"] = local
        outputs = super().forward(*args, attention_mask=attention_mask, **kwargs)
        if capture is not None:
            capture.update(hidden=outputs[0], embeddings=embeddings)
        return outputs


class Glm5NextVisionModel(Glm5NextVisionParallelMixin, HFGlm5NextVisionModel):
    """HF vision tower plus the Encoder Parallel bridge surface.

    The mixin is applied at class-definition time, so every submodule name and
    ``state_dict`` key stays identical to the HF tower; Encoder-CP only adds
    methods and never rewrites the forward path.
    """


class Glm5NextModel(HFGlm5NextModel):
    """Preserve the vision/text composition and specialize only the text decoder."""

    def __init__(self, config: Any) -> None:
        """Construct each HF submodel once, preserving checkpoint paths."""
        # Skip the stock constructor: it would allocate a second vision/text tree.
        Glm5NextPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.visual = Glm5NextVisionModel._from_config(config.vision_config)
        rotary = self.visual.rotary_pos_emb
        with torch.device("cpu"):
            frequencies, _ = rotary.compute_axial_rope_parameters(config.vision_config)
        for name in ("inv_freq", "original_inv_freq"):
            register_rebuildable_buffer(rotary, name, value=frequencies)
        self.language_model = Glm5NextTextModel._from_config(config.text_config)
        self.post_init()

    def _encoder_parallel_embeddings(
        self, input_ids: torch.Tensor, plan: EncoderParallelPlan, image_inputs: EncoderLocalInputs,
    ) -> torch.Tensor:
        """Merge this rank's image rows into its decoder embeddings.

        Args:
            input_ids: Token IDs already partitioned by the decoder CP rank.
            plan: Encoder Parallel plan for this microbatch.
            image_inputs: Image patches prepared for the current encoder rank.

        Returns:
            CP-local decoder embeddings with routed vision features in the image slots.
        """
        return _merge_vision_rows(self.get_input_embeddings()(input_ids), plan, image_inputs)

    @wraps(HFGlm5NextModel.forward)
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Inject Encoder-CP embeddings and hand every other call to HF.

        Args:
            *args: Positional arguments of the HF model forward.
            **kwargs: HF model keyword arguments plus the two encoder fields.
        """
        plan = kwargs.pop("encoder_parallel_plan", None)
        image_inputs = kwargs.pop("encoder_parallel_inputs", None)
        if plan is None or not plan.active:
            if image_inputs is not None:
                raise ValueError("encoder_parallel_inputs requires an active encoder plan")
            return super().forward(*args, **kwargs)
        bound = _HF_MODEL_FORWARD.bind(self, *args, **kwargs)
        arguments = bound.arguments
        input_ids = arguments.get("input_ids")
        if input_ids is None or image_inputs is None:
            raise ValueError("active GLM Encoder Parallel requires token IDs and local image patches")
        if (arguments.get("pixel_values") is not None or arguments.get("pixel_values_videos") is not None
                or arguments.get("mm_encoder_outputs") is not None):
            raise ValueError("GLM Encoder Parallel expects image patches from the encoder transport only")
        if plan.decoder_layout.sequence_parallel:
            # HF embeds the full CP row. Only the text model sees the SP-local
            # tensor, so transfer the plan without prematurely slicing the row.
            return super().forward(*args, glm_sp_vision=(plan, image_inputs), **kwargs)
        arguments["input_ids"] = None
        arguments["inputs_embeds"] = self._encoder_parallel_embeddings(input_ids, plan, image_inputs)
        return HFGlm5NextModel.forward(*bound.args, **bound.kwargs)


class Glm5NextForConditionalGeneration(HFGlm5NextForConditionalGeneration):
    """Retain the HF LM and multimodal forward with optional document isolation."""

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> Any:
        """Use the HF construction lifecycle through the native-model API.

        Args:
            config: Composite GLM configuration.
            **kwargs: Transformers construction options such as dtype.
        """
        return cls._from_config(config, **kwargs)

    def __init__(self, config: Any) -> None:
        """Use the original HF parameter names and initialization lifecycle."""
        # Skip the stock constructor: it would allocate a second vision/text tree.
        Glm5NextPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        for name in ("mhc_backend", "indexer_loss_coeff", "mtp_weight", "kpool_layout"):
            if hasattr(config, name):
                setattr(config.text_config, name, getattr(config, name))
        self.mtp_weight = getattr(config.text_config, "mtp_weight", 0.0)
        if not math.isfinite(self.mtp_weight) or self.mtp_weight < 0:
            raise ValueError("mtp_weight must be finite and nonnegative")
        self.model = Glm5NextModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False,
                                 dtype=self.model.language_model.embed_tokens.weight.dtype)
        self.router_aux_loss_coef = config.text_config.router_aux_loss_coef
        self.num_experts = config.text_config.num_local_experts
        self.num_experts_per_tok = config.text_config.num_experts_per_tok
        self.post_init()

    def _prepare_omni_inputs(self, kwargs: dict[str, Any], empty_shard: bool) -> None:
        """Select local features while preserving the HF placeholder check and loss API."""
        indices = kwargs.pop("image_feature_indices", None)
        plan = kwargs.get("encoder_parallel_plan")
        if indices is not None and plan is not None:
            raise ValueError("Native image indices cannot be combined with an encoder plan")
        if indices is not None:
            images = self.model.get_image_features(
                kwargs.pop("pixel_values"), kwargs.pop("image_grid_thw"), return_dict=True,
            )
            features = torch.cat(images.pooler_output, dim=0)
            images.pooler_output = (features.index_select(0, indices),)
            kwargs["mm_encoder_outputs"] = {"image": images}
        routed_cp = plan is not None and plan.active and plan.decoder_layout.cp_size > 1
        if indices is not None or empty_shard or (routed_cp and "shift_labels" in kwargs):
            if "num_items_in_batch" in kwargs:
                raise ValueError("GLM Omni CP requires token-weighted local loss")
            kwargs["num_items_in_batch"] = kwargs["shift_labels"].ne(-100).sum().clamp_min(1)

    def _validate_local_mtp(self, plan: EncoderParallelPlan | None) -> None:
        """Require globally prepared MTP targets when the sequence is split."""
        if plan is not None and plan.active and plan.decoder_layout.sequence_parallel:
            raise ValueError("GLM SP vision training with MTP requires Glm5NextOmniBatch(mtp=True)")
        if getattr(self.model.language_model.layers[-1].self_attn, "cp_context", None) is not None:
            raise ValueError("GLM MTP under CP requires globally aligned Glm5NextBatch inputs")

    @wraps(HFGlm5NextForConditionalGeneration.forward)
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Preserve the HF call and add one auxiliary loss only during labeled training."""
        external_count = kwargs.get("num_items_in_batch") is not None
        empty_shard = kwargs.pop("empty_lm_shard", False)
        self._prepare_omni_inputs(kwargs, empty_shard)
        next_ids = kwargs.pop("mtp_input_ids", None)
        targets = kwargs.pop("mtp_labels", None)
        counts = kwargs.pop("mtp_counts", None)
        mtp_rows = kwargs.pop("mtp_row_counts", None)
        if not self.training or not self.mtp_weight:
            return super().forward(*args, **kwargs)
        labels = kwargs.get("labels")
        if args and labels is None:
            labels = _HF_FORWARD.bind(self, *args, **kwargs).arguments.get("labels")
        if labels is None:
            return super().forward(*args, **kwargs)
        _validate_mtp_loss(kwargs, external_count)
        offsets = kwargs.get("cu_seq_lens_q")
        documents = kwargs.get("document_counts")
        return_dict = kwargs.pop("return_dict", self.config.return_dict)
        # Capture only this invocation's final hidden state and fused input, without retaining all layers.
        states = {}
        outputs = super().forward(*args, **kwargs, mtp_states=states, return_dict=True)
        language = self.model.language_model
        shifted = kwargs.get("shift_labels")
        row_weights = None
        if all(value is None for value in (targets, next_ids, counts)):
            self._validate_local_mtp(kwargs.get("encoder_parallel_plan"))
            source, offset = (labels, 2) if shifted is None else (shifted, 1)
            targets = F.pad(source, (0, offset), value=-100)[:, offset:]
            next_embedding = F.pad(states["embeddings"][:, 1:], (0, 0, 0, 1))
            denominator = targets.ne(-100).sum().clamp_min(1)
        else:
            if any(value is None for value in (targets, next_ids, counts, shifted)):
                raise ValueError("Provide shift_labels, mtp_input_ids, mtp_labels and mtp_counts together")
            next_embedding = language.embed_tokens(next_ids)
            # Trainer weights each rank by its LM tokens. Convert that weight to a global MTP mean.
            lm_total, mtp_total = counts.float().clamp_min(1).unbind()
            local_tokens = shifted.ne(-100).sum().clamp_min(1)
            if documents is not None:
                row_weights = _document_weights(documents, offsets, language, targets)
                denominator = local_tokens
            elif mtp_rows is None:
                denominator = local_tokens * mtp_total / lm_total
            else:
                # Match separate forwards even when the second shift drops a different
                # fraction of each row's LM labels. Both counts precede the CP cut.
                row_weights = kwargs["lm_row_counts"].float() / mtp_rows.clamp_min(1)
                denominator = local_tokens
        next_embedding = language.sequence_input(next_embedding)
        prediction = language.layers[-1](states["hidden"], next_embedding, padding=_kl_metadata(kwargs),
                                        offsets=offsets)
        loss_sum = _mtp_loss(self.lm_head, prediction, targets, language.config.vocab_size, row_weights)
        if empty_shard and getattr(language.layers[-1].self_attn, "cp_context", None) is not None:
            # A shard with zero LM weight may still predict across the boundary at t+2.
            # Sum before Trainer weighting to keep that target and its backward gradient.
            context = language.layers[-1].self_attn.cp_context
            loss_sum = differentiable_all_reduce(loss_sum, "sum", context.mesh.get_group())
            denominator = counts[1 if row_weights is None else 0].clamp_min(1)
        outputs.loss = outputs.loss + self.mtp_weight * loss_sum / denominator
        return outputs if return_dict else outputs.to_tuple()
