# Copyright 2026-2027 Huawei Technologies Co., Ltd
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
"""Model-owned forward installation for Qwen dense and MoE VLM CP."""

from collections.abc import Mapping
from functools import partial, wraps
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional

from hyper_parallel.components.modules.common.rms_norm import OffsetRMSNormModule
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderFeature
from hyper_parallel.models import HyperAutoModelForImageTextToText
from hyper_parallel.models.qwen3_5.components.chunk_loss import _chunk_loss_forward
from hyper_parallel.models.qwen3_5.components.encoder_parallel import QwenVisionBridge
from hyper_parallel.models.qwen3_5.data.batch import QwenVLMCPInputs
from hyper_parallel.models.replacement import module_replacement


def placeholder_vision_anchor(model: Any) -> torch.Tensor | None:
    """Run the vision tower once on a placeholder image and return a zero-scaled anchor.

    Under data parallelism, a rank whose micro-batch has no image would otherwise skip
    the vision tower while image ranks enter its FSDP collectives and block. Calling the
    tower after the input embedding keeps the collective order identical on every rank;
    the output is scaled by zero, so loss values and gradients stay unchanged.

    Args:
        model: Qwen VLM conditional-generation model.

    Returns:
        A zero-valued tensor connected to the vision tower, or ``None`` without one.
    """
    visual = getattr(getattr(model, "model", None), "visual", None)
    config = getattr(visual, "config", None)
    if not isinstance(visual, nn.Module) or config is None:
        return None
    dim = config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size
    pixel_values = torch.zeros((4, dim), dtype=visual.dtype, device=next(visual.parameters()).device)
    grid_thw = torch.tensor([[1, 2, 2]], dtype=torch.long, device=pixel_values.device)
    features = visual(pixel_values, grid_thw=grid_thw, return_dict=True).pooler_output
    return features.sum() * 0.0


def _placeholder_vision_required(kwargs: dict[str, Any]) -> bool:
    """Return whether this rank needs a placeholder for multi-rank backward."""
    if not (torch.is_grad_enabled() and dist.is_initialized() and dist.get_world_size() > 1):
        return False
    return (kwargs.get("pixel_values") is None and kwargs.get("pixel_values_videos") is None
            and kwargs.get("mm_encoder_outputs") is None and kwargs.get("encoder_parallel_plan") is None)


def _attach_vision_anchor(output: Any, anchor: torch.Tensor | None) -> Any:
    """Connect the placeholder anchor to the forward output so its backward runs FSDP hooks."""
    if anchor is None:
        return output
    if getattr(output, "loss_sum", None) is not None:
        output.loss_sum = output.loss_sum + anchor
    elif getattr(output, "loss", None) is not None:
        output.loss = output.loss + anchor
    elif getattr(output, "logits", None) is not None:
        output.logits = output.logits + anchor
    return output


def _run_with_placeholder_vision(model: Any, impl: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Run ``impl`` and, on text-only DP ranks, add the placeholder vision anchor."""
    if not _placeholder_vision_required(kwargs):
        return impl(*args, **kwargs)
    model._hp_placeholder_vision_pending = True  # pylint: disable=protected-access
    model._hp_placeholder_vision_anchor = None  # pylint: disable=protected-access
    try:
        output = impl(*args, **kwargs)
        return _attach_vision_anchor(output, model._hp_placeholder_vision_anchor)  # pylint: disable=protected-access
    finally:
        model._hp_placeholder_vision_pending = False  # pylint: disable=protected-access
        model._hp_placeholder_vision_anchor = None  # pylint: disable=protected-access


def select_local_image_features(records: list[EncoderFeature], geometry: QwenVLMCPInputs,
                               hidden: torch.Tensor, input_ids: torch.Tensor,
                               image_token_id: int) -> torch.Tensor:
    """Insert only image rows intersecting this rank's global token interval.

    Args:
        records: Image work items paired with their encoded features.
        geometry: Global token interval assigned to this CP rank.
        hidden: Local text embeddings receiving image features.
        input_ids: Local token IDs identifying image placeholders.
        image_token_id: Token ID used for image placeholders.

    Returns:
        Local embeddings with image placeholders replaced by image features.
    """
    layout = geometry.layout
    start, stop = geometry.start, geometry.stop
    if layout is not None:
        input_ids = layout.localize(input_ids)
        start, stop = layout.global_start, layout.global_stop
    if hidden.shape[:2] != input_ids.shape:
        raise ValueError("Embedding output must match the decoder CP/SP token interval")
    rows = []
    for item, features in sorted(records, key=lambda record: (record[0].batch_index, record[0].decoder_token_start)):
        begin = max(start, item.decoder_token_start)
        end = min(stop, item.decoder_token_start + item.output_rows)
        if begin < end:
            rows.append(features[begin - item.decoder_token_start:end - item.decoder_token_start])
    mask = input_ids.eq(image_token_id).unsqueeze(-1).expand_as(hidden)
    features = torch.cat(rows).to(hidden.dtype) if rows else hidden.new_empty((0, hidden.shape[-1]))
    if int(mask[..., 0].sum()) != features.shape[0]:
        raise ValueError("CP-local image placeholders do not match routed image features")
    return hidden.masked_scatter(mask, features)


def _validate_cp_forward_inputs(model: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    """Check the supported uncached CP forward arguments."""
    if args or kwargs.get("use_cache") or kwargs.get("past_key_values") is not None:
        raise ValueError("Qwen VLM CP supports keyword-only uncached training")
    router_enabled = kwargs.get("output_router_logits")
    if router_enabled is None:
        router_enabled = getattr(getattr(model.config, "text_config", model.config), "output_router_logits", False)
    if router_enabled:
        raise NotImplementedError("Qwen VLM CP does not yet aggregate router auxiliary loss")
    if kwargs.get("return_dict") is False:
        raise ValueError("Qwen VLM CP requires return_dict=True")
    logits_to_keep = kwargs.get("logits_to_keep", 0)
    if isinstance(logits_to_keep, torch.Tensor) or logits_to_keep != 0:
        raise ValueError("Qwen VLM CP requires logits_to_keep=0")


def install_qwen_vlm_cp_forward(model: Any, *, cp_enabled: bool = True, mixed_batches: bool = False) -> None:
    """Keep the HF decoder/head, replacing only image insertion and CP loss alignment.

    Args:
        model: Conditional-generation model receiving the batch forward adapter.
        mixed_batches: Run placeholder vision on text-only distributed ranks.
        cp_enabled: Whether the decoder uses context parallelism.
    """
    if getattr(model, "_hp_qwen_vlm_forward_installed", False):
        raise ValueError("Qwen VLM CP forward is already installed")
    original_forward = model.forward
    # Only the encoder runtime installs the ordinary image insertion wrapper.
    bridge = QwenVisionBridge(model, install_forward=False)

    def run_local(impl: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if mixed_batches:
            return _run_with_placeholder_vision(model, impl, args, kwargs)
        return impl(*args, **kwargs)

    @wraps(original_forward)
    def forward(*args: Any, **kwargs: Any) -> Any:
        """Run the local decoder slice under the outer FSDP forward hooks."""
        geometry = kwargs.pop("vlm_cp_inputs", None)
        if geometry is None:
            return run_local(original_forward, args, kwargs)
        if bool((geometry.input_ids[~geometry.attention_mask.bool()] == model.config.image_token_id).any()):
            raise ValueError("Qwen VLM CP padding must not contain image placeholders")
        plan = kwargs.pop("encoder_parallel_plan", None)
        local_inputs = kwargs.pop("encoder_parallel_inputs", None)
        images = () if plan is not None else bridge.parse_images({**kwargs, "vlm_global_input_ids": geometry.input_ids})
        if geometry.cp_size == 1 and not (geometry.layout and geometry.layout.sequence_parallel):
            if "chunk_loss_targets" in kwargs:
                return run_local(partial(_chunk_loss_forward, model), (), kwargs)
            return run_local(original_forward, args, kwargs)
        token_types = geometry.token_type_ids
        if token_types is None:
            token_types = geometry.input_ids.eq(model.config.image_token_id).long()
        positions, _ = model.model.get_rope_index(
            input_ids=geometry.input_ids, mm_token_type_ids=token_types,
            image_grid_thw=kwargs.get("image_grid_thw"), attention_mask=geometry.attention_mask,
        )
        _validate_cp_forward_inputs(model, args, kwargs)
        kwargs["use_cache"] = False
        input_ids = kwargs.pop("input_ids")
        kwargs.pop("labels", None)
        kwargs.pop("mm_token_type_ids", None)
        kwargs.pop("attention_mask", None)
        hidden = model.get_input_embeddings()(input_ids)
        if plan is not None:
            records, anchor = plan.encode_and_route(local_inputs if local_inputs is not None else kwargs)
        elif images:
            visual = model.model.visual
            features = visual(kwargs["pixel_values"].to(visual.dtype),
                              grid_thw=kwargs["image_grid_thw"], return_dict=True).pooler_output
            records, offset = [], 0
            for item in images:
                records.append((item, features[offset:offset + item.output_rows]))
                offset += item.output_rows
            # A CP rank may own no image rows but must participate in vision backward/FSDP.
            anchor = features.sum() * 0.0
        elif mixed_batches and _placeholder_vision_required(kwargs):
            records, anchor = [], placeholder_vision_anchor(model)
        else:
            records, anchor = [], None
        hidden = select_local_image_features(records, geometry, hidden, input_ids, model.config.image_token_id)
        for field in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "position_ids"):
            kwargs.pop(field, None)
        forward_impl = original_forward
        chunked = "chunk_loss_targets" in kwargs
        if chunked:
            # Use the VLM loss adapter directly so either binding order is safe.
            forward_impl = partial(_chunk_loss_forward, model)
        output = forward_impl(
            input_ids=None, inputs_embeds=hidden,
            position_ids=positions[..., geometry.start:geometry.stop].contiguous(),
            attention_mask={"full_attention": None, "linear_attention": None}, **kwargs,
        )
        if chunked:
            return _attach_vision_anchor(output, anchor)
        # Sum/clamped count keeps empty-supervision ranks finite, including their gradients.
        targets = geometry.targets.reshape(-1)
        output.loss = functional.cross_entropy(output.logits.float().reshape(-1, output.logits.shape[-1]),
                                               targets, ignore_index=-100, reduction="sum")
        output.loss = output.loss / targets.ne(-100).sum().clamp_min(1)
        return _attach_vision_anchor(output, anchor)

    model.forward = forward
    embedding = model.get_input_embeddings() if mixed_batches else None
    if isinstance(embedding, nn.Module):
        def _after_embedding(module: Any, inputs: Any, output: Any) -> None:
            del module, inputs, output
            if getattr(model, "_hp_placeholder_vision_pending", False):
                anchor = placeholder_vision_anchor(model)
                if anchor is not None:
                    model._hp_placeholder_vision_anchor = anchor  # pylint: disable=protected-access

        model._hp_placeholder_vision_hook = embedding.register_forward_hook(_after_embedding)  # pylint: disable=protected-access
    model._hp_qwen_vlm_bridge = bridge  # pylint: disable=protected-access
    # Exercise the shared internal integration contract; no public equivalent exists.
    model._hp_vlm_cp_enabled = cp_enabled  # pylint: disable=protected-access
    model._hp_qwen_vlm_forward_installed = True  # pylint: disable=protected-access


def build_qwen_vlm(pretrained_model_name_or_path: str, *, distributed_setup: Any = None,
                   **kwargs: Any) -> Any:
    """Build a Qwen VLM and install its CP forward independently of batching.

    Args:
        pretrained_model_name_or_path: Model checkpoint path.
        distributed_setup: Shared parallel setup with the decoder CP degree.
        **kwargs: Arguments forwarded to the standard image-text model builder.

    Returns:
        The model-owned batch adapter, retaining the native forward for CP=1.
    """
    # HF-only recipes can load the shared CP path independently of the native decoder.
    from hyper_parallel.models.qwen3_5.modeling_qwen3_5 import load_model  # pylint: disable=C0415

    model = load_model(
        pretrained_model_name_or_path, distributed_setup=distributed_setup, **kwargs,
    )
    if model.config.model_type != "qwen3_5":
        raise ValueError("build_qwen_vlm requires a Qwen3.5 dense multimodal model")
    mesh = getattr(distributed_setup, "mesh_context", None)
    cp_enabled = mesh is not None and (mesh.cp_size > 1 or mesh.sequence_parallel)
    install_qwen_vlm_cp_forward(model, cp_enabled=cp_enabled)
    return model


def build_hf_qwen_vlm(pretrained_model_name_or_path: str, *, distributed_setup: Any = None,
                   **kwargs: Any) -> Any:
    """Build a Qwen VLM and install its CP forward independently of batching.

    Args:
        pretrained_model_name_or_path: Model checkpoint path.
        distributed_setup: Shared parallel setup with the decoder CP degree.
        **kwargs: Arguments forwarded to the standard image-text model builder.

    Returns:
        The HF model with mixed-batch vision handling and optional CP slicing.
    """
    model = HyperAutoModelForImageTextToText.from_pretrained(
        pretrained_model_name_or_path, distributed_setup=distributed_setup, **kwargs,
    )
    if model.config.model_type not in ("qwen3_5", "qwen3_5_moe"):
        raise ValueError("build_qwen_vlm requires a Qwen dense or MoE multimodal model")
    cp_enabled = distributed_setup is not None and distributed_setup.mesh_context.cp_size > 1
    install_qwen_vlm_cp_forward(model, cp_enabled=cp_enabled, mixed_batches=True)
    if getattr(model.config, "hp_vl40_fast_path", False) is True:
        # Keep the MoE adapter optional for dense HF builds.
        from hyper_parallel.models.qwen3_5_moe.qwen3_5_moe_spec import (
            configure_vlm_training,
        )

        configure_vlm_training(model, getattr(distributed_setup, "mesh_context", None))
    return model


@module_replacement
def replace_offset_norm(*, module: nn.Module, module_fqn: str, context: Mapping[str, Any]) -> nn.Module:
    """Keep HF's zero-centered initialization when replacing a meta-device RMSNorm."""
    norm = OffsetRMSNormModule(module=module, module_fqn=module_fqn, context=context)
    norm._hp_reset_after_materialization = True
    return norm


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


class _SpatialRoPE(torch.autograd.Function):
    """Apply the original FP32 spatial RoPE to both heads. The position tables are constant."""

    @staticmethod
    def forward(ctx, qkv, cos, sin):
        if cos.requires_grad or sin.requires_grad:
            raise ValueError("Expected fixed spatial embeddings")
        ctx.save_for_backward(cos, sin)
        qk = qkv[:, :2].float()
        y = (qk * cos + _rotate_half(qk) * sin).to(qkv.dtype)
        return y[:, 0], y[:, 1], qkv[:, 2]

    @staticmethod
    def backward(ctx, dq, dk, dv):
        cos, sin = ctx.saved_tensors
        g = torch.stack((dq, dk), 1).float()
        dx = (g * cos - _rotate_half(g * sin)).to(dv.dtype)
        return torch.cat((dx, dv.unsqueeze(1)), 1), None, None


def _attend(q, k, v, scale):
    """The sole sequence occupies the whole unpadded patch axis."""
    args = [x.transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
    y = functional.scaled_dot_product_attention(*args, attn_mask=None, is_causal=False, scale=scale, dropout_p=0.0)
    return y.transpose(1, 2).contiguous().view(q.shape[0], -1)


class SingleImageAttention(nn.Module):
    """Unmasked spatial SDPA for one real or placeholder image, preserving the HF projections."""

    def __init__(self, source: nn.Module) -> None:
        super().__init__()
        if source.config._attn_implementation != "sdpa" or source.attention_dropout:
            raise ValueError("Single-image attention requires SDPA without dropout")
        self.qkv, self.proj = source.qkv, source.proj
        self.num_heads, self.head_dim = source.num_heads, source.head_dim
        self.scaling = source.scaling
        self.tables = {}
        self.first_block = True
        self.train(source.training)

    def forward(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None, **kwargs: Any,
    ) -> torch.Tensor:
        """Validate coverage once per tower invocation and reuse its constant spatial tables."""
        del max_seqlen
        n = hidden_states.size(0)
        if position_embeddings is None:
            raise ValueError("Single-image attention requires spatial position embeddings")
        cos, sin = position_embeddings
        if kwargs.get("attention_mask") is not None or cu_seqlens.numel() != 2:
            raise ValueError("Expected one unmasked image per rank")
        if self.first_block:
            if cu_seqlens.tolist() != [0, n] or cos.shape != (n, self.head_dim) or sin.shape != cos.shape:
                raise ValueError("Unexpected sequence coverage")
            if cos.requires_grad or sin.requires_grad:
                raise ValueError("Expected fixed spatial tables")
            self.tables.update(
                edges=cu_seqlens, count=n, cos=cos[:, None, None].float(), sin=sin[:, None, None].float(),
            )
        elif cu_seqlens is not self.tables.get("edges") or n != self.tables["count"]:
            raise RuntimeError("Image metadata changed during the vision tower")
        qkv = self.qkv(hidden_states).view(n, 3, self.num_heads, self.head_dim)
        q, k, value = _SpatialRoPE.apply(qkv, self.tables["cos"], self.tables["sin"])
        return self.proj(_attend(q, k, value, self.scaling))


@module_replacement
def replace_single_image_attention(*, module: nn.Module, module_fqn: str, context: Mapping[str, Any]) -> nn.Module:
    """Bind the one-image attention implementation at model construction."""
    del module_fqn, context
    return SingleImageAttention(module)
