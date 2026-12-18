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
"""Reusable FSDP2, activation-checkpointing, and modality-freeze policies for pluggable vision."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from torch import nn

from hyper_parallel.core.activation_memory.wrapper import CheckpointWrapper
from hyper_parallel.components.modules.vision.interface import PluggableVisionModule


def _resolve_pluggable_vision(model: nn.Module, prefix: str = "model.visual") -> PluggableVisionModule | None:
    """Return the mounted :class:`PluggableVisionModule` at ``prefix``, or ``None``."""
    module_by_fqn = dict(model.named_modules())
    candidate = module_by_fqn.get(prefix)
    if isinstance(candidate, PluggableVisionModule):
        return candidate
    return None


def get_vision_fsdp_wrap_modules(model: nn.Module, prefix: str = "model.visual") -> tuple[str, ...]:
    """Return disjoint FSDP2 child units for the pluggable SigLIP2 vision subsystem.

    Wraps ``embeddings``, each ``encoder.layers.{i}``, optional ``post_layernorm``,
    and the entire ``projector`` as separate FSDP units so freezing one modality never
    shares an FSDP bucket with another and resolution grouping inside ``projector``
    always runs under a single unshard/reshard cycle.
    """
    visual = _resolve_pluggable_vision(model, prefix)
    if visual is None:
        return ()
    module_by_fqn = dict(model.named_modules())
    units: list[str] = []

    embeddings_fqn = f"{prefix}.vision_tower.embeddings"
    if embeddings_fqn in module_by_fqn:
        units.append(embeddings_fqn)

    layer_prefix = f"{prefix}.vision_tower.encoder.layers."
    layer_depth = layer_prefix.count(".")
    layer_fqns = [
        fqn for fqn in module_by_fqn
        if fqn.startswith(layer_prefix) and fqn.count(".") == layer_depth
    ]
    units.extend(layer_fqns)

    post_ln_fqn = f"{prefix}.vision_tower.post_layernorm"
    post_ln = module_by_fqn.get(post_ln_fqn)
    if post_ln is not None and any(True for _ in post_ln.parameters()):
        units.append(post_ln_fqn)

    projector_fqn = f"{prefix}.projector"
    if projector_fqn in module_by_fqn:
        units.append(projector_fqn)

    return tuple(units)


def get_vision_fsdp_excluded_subtrees(model: nn.Module, prefix: str = "model.visual") -> tuple[str, ...]:
    """Keep the pluggable vision subtree outside automatic HF decoder-container discovery."""
    if _resolve_pluggable_vision(model, prefix) is None:
        return ()
    return (prefix,)


def order_vision_first_fsdp_units(
    model: nn.Module,
    module_fqns: Sequence[str],
    *,
    prefix: str = "model.visual",
) -> tuple[str, ...]:
    """Order visual FSDP child units ahead of language layers to match forward execution."""
    visual_fqns = get_vision_fsdp_wrap_modules(model, prefix)
    if not visual_fqns:
        return tuple(module_fqns)
    selected = set(module_fqns)
    ordered = [fqn for fqn in visual_fqns if fqn in selected]
    ordered_set = set(ordered)
    ordered.extend(fqn for fqn in module_fqns if fqn not in ordered_set)
    return tuple(ordered)


def configure_vision_activation_checkpointing(model: nn.Module, prefix: str = "model.visual") -> None:
    """Enforce ``early_stop=False`` on checkpointed vision encoder blocks for FSDP replay alignment."""
    visual = _resolve_pluggable_vision(model, prefix)
    if visual is None:
        return
    encoder = getattr(visual.vision_tower, "encoder", None)
    layers = getattr(encoder, "layers", None)
    if layers is None:
        return
    for layer in layers:
        if isinstance(layer, CheckpointWrapper):
            layer.checkpoint_kwargs["early_stop"] = False


def get_default_vlm_freeze_groups(
    model: nn.Module,
    *,
    vision_prefix: str = "model.visual",
    language_prefixes: Sequence[str] = ("model.language_model", "lm_head"),
) -> dict[str, tuple[str, ...]]:
    """Return logical ``vision`` / ``projector`` / ``language`` freeze prefixes present on ``model``.

    Args:
        model: Built multimodal or text model.
        vision_prefix: Root FQN where :class:`PluggableVisionModule` is mounted.
        language_prefixes: Candidate root FQNs belonging to the language subsystem.

    Returns:
        Mapping from logical modality name to exact existing module FQN prefixes.
    """
    module_by_fqn = dict(model.named_modules())
    groups: dict[str, tuple[str, ...]] = {}

    if _resolve_pluggable_vision(model, vision_prefix) is not None:
        tower_fqn = f"{vision_prefix}.vision_tower"
        projector_fqn = f"{vision_prefix}.projector"
        if tower_fqn in module_by_fqn:
            groups["vision"] = (tower_fqn,)
        if projector_fqn in module_by_fqn:
            groups["projector"] = (projector_fqn,)

    existing_lang = tuple(fqn for fqn in language_prefixes if fqn in module_by_fqn)
    if existing_lang:
        groups["language"] = existing_lang
    return groups


def validate_fsdp_only_parallelism(axis_sizes: dict[str, Any] | Any, *, context_name: str) -> None:
    """Reject TP, CP, EP, and PP > 1 for models using FSDP + Encoder-DP vision training."""
    unsupported = {
        axis: int(axis_sizes.get(axis, 1))
        for axis in ("tp", "cp", "ep", "pp")
        if int(axis_sizes.get(axis, 1)) != 1
    }
    if unsupported:
        raise ValueError(
            f"{context_name} supports FSDP and Encoder-DP rebalance only (tp=cp=ep=pp=1); "
            f"got unsupported parallel axes: {unsupported}"
        )


__all__ = [
    "configure_vision_activation_checkpointing",
    "get_default_vlm_freeze_groups",
    "get_vision_fsdp_excluded_subtrees",
    "get_vision_fsdp_wrap_modules",
    "order_vision_first_fsdp_units",
    "validate_fsdp_only_parallelism",
]
