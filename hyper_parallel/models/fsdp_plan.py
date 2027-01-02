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
"""Build ordered FSDP wrapping plans from model modules."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from hyper_parallel.components import modules as hp_modules
from hyper_parallel.distributed.fsdp_plan import FSDPUnitSpec


_LAYER = re.compile(r"(?P<stack>(?:.*\.)?(?:layers|blocks|transformer_blocks|stages))\.\d+$")
_VISION = frozenset(("visual", "vision", "vision_tower", "vision_model"))
_ENCODERS = _VISION | {"audio_tower", "audio_encoder"}
_ATTENTION = ("self_attn", "linear_attn", "attention", "attn", "attn1", "self_attention")
_FFN = ("mlp", "feed_forward", "ffn", "ff", "moe", "block_sparse_moe")


def _child(modules, parent, names):
    return next((f"{parent}.{name}" for name in names if f"{parent}.{name}" in modules), None)


def _moe_units(modules, path, shared_first):
    """List dense or routed feed-forward units in the execution order of the model."""
    experts = _child(modules, path, ("experts", "routed_experts"))
    if experts is None:
        return [(path, "dense_mlp")]
    router = _child(modules, path, ("gate", "router"))
    shared = _child(modules, path, ("shared_experts", "shared_expert"))
    # A ModuleList is indexed directly and never runs FSDP forward hooks.
    if type(modules[experts]).__name__ == "ModuleList":
        return [(path, "moe")]
    units = [(router, "router"), (experts, "experts")]
    units.insert(0 if shared_first else 2, (shared, "shared_experts"))
    return units


def _layer_units(modules, path, shared_first):
    """Resolve Engram, attention and feed-forward wrapping boundaries."""
    engram = _child(modules, path, ("engram", "ple"))
    units = []
    if engram:
        embed = _child(modules, engram, ("embed",))
        wkv = _child(modules, engram, ("wkv",))
        if wkv:
            if embed and type(modules[embed]).__name__ != "HostEngramTable":
                units.append((embed, "engram_embed"))
            units.append((wkv, "engram_wkv"))
        else:
            units.append((engram, "engram"))
    units.append((_child(modules, path, _ATTENTION), "attention"))
    units.append((_child(modules, path, ("cross_attn", "attn2")), "cross_attention"))
    mlp = _child(modules, path, _FFN)
    if mlp:
        units.extend(_moe_units(modules, mlp, shared_first))
    return [(name, role) for name, role in units if name] or [(path, "block")]


def _module_paths(model):
    paths = {}
    modules = {}
    for name, module in model.named_modules():
        clean = ".".join(part for part in name.split(".") if part != "_checkpoint_wrapped_module")
        paths.setdefault(clean, name)
        modules[clean] = module
    return paths, modules


def _terminal_units(model, modules):
    """Keep tied tables and functional chunk-loss heads owned by the root."""
    aliases = defaultdict(int)
    for _, parameter in model.named_parameters(remove_duplicate=False):
        aliases[id(parameter)] += 1
    chunked = getattr(model, "_hp_loss_reads_head_weight", False) or any(
        key.endswith("_chunk_loss_bound") and value for key, value in vars(model).items()
    )
    direct_head = chunked or getattr(model, "mtp_weight", 0) or getattr(model, "dspark", None) is not None
    for name, module in modules.items():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in ("embed_tokens", "lm_head"):
            continue
        if leaf == "lm_head" and direct_head:
            continue
        if all(aliases[id(param)] == 1 for param in module.parameters()):
            yield name, "embedding" if leaf == "embed_tokens" else "head"


def _is_vision(path: str) -> bool:
    """Match a vision tower by path component, independently of its wrapper class."""
    return not _VISION.isdisjoint(path.split("."))


def _mtp_scopes(modules):
    """Keep optional depths separate even when a prediction layer is appended to the trunk."""
    scopes = {}
    for path, module in modules.items():
        if isinstance(module, hp_modules.MultiTokenPrediction):
            stack = f"{path}.layers" if path else "layers"
            for index, _ in module.layers.named_children():
                scopes[f"{stack}.{index}"] = stack
        elif isinstance(module, hp_modules.MTPLayer):
            scopes.setdefault(path, path)
    return scopes


def _mtp_units(paths, modules, scopes, shared_first):
    """Use the model's attention and MoE boundaries within each prediction depth."""
    for path, scope in scopes.items():
        block = path
        if isinstance(modules[path], hp_modules.MTPLayer):
            block = f"{path}.mtp_block" if path else "mtp_block"
        for name, role in _layer_units(modules, block, shared_first):
            if role == "block":
                # The opaque decoder may be parameterless. Wrap the callable depth instead.
                if path:
                    name = path
                elif next(modules[block].parameters(), None) is None:
                    name = "eh_proj"
            yield FSDPUnitSpec(paths[name], role, scope)


def _stack_units(modules, shared_first, mtp_scopes):
    """Yield wrapping units with their stack scope, keeping encoder blocks intact."""
    for path in modules:
        match = _LAYER.fullmatch(path)
        if not match or path in mtp_scopes:
            continue
        stack = match["stack"]
        if not _ENCODERS.isdisjoint(stack.split(".")):
            yield path, "encoder_block", stack
        else:
            for name, role in _layer_units(modules, path, shared_first):
                yield name, role, stack


def _terminal_scope(name, stacks):
    """Join input/output units to their language stack without crossing optional branches."""
    parent = name.rpartition(".")[0]
    candidates = [stack for stack in stacks if not parent or stack.startswith(parent + ".")]
    return candidates[0] if len(candidates) == 1 else ""


def transformer_fsdp_plan(
    model: Any, *, shared_first: bool = False, vision_first: bool = False,
) -> list[FSDPUnitSpec]:
    """Build a complete plan with separate prefetch scopes for optional prediction branches.

    Args:
        model: Final model tree, including any checkpoint wrappers.
        shared_first: Schedule shared experts before the router and routed experts.
        vision_first: Schedule the encoder before language embeddings.
    """
    paths, modules = _module_paths(model)
    mtp_scopes = _mtp_scopes(modules)
    layers = list(_stack_units(modules, shared_first, mtp_scopes))
    stacks = {scope for _, role, scope in layers if role != "encoder_block" and not scope.endswith("stages")}
    terminals = [FSDPUnitSpec(paths[n], role, _terminal_scope(n, stacks))
                 for n, role in _terminal_units(model, modules)]
    embeddings = [unit for unit in terminals if unit.role == "embedding"]
    heads = [unit for unit in terminals if unit.role == "head"]
    encoder, decoder, draft = [], [], []
    for name, role, scope in layers:
        unit = FSDPUnitSpec(paths[name], role, scope, comm_fusion=_is_vision(scope))
        if role == "encoder_block":
            encoder.append(unit)
        elif scope.endswith("stages"):
            draft.append(unit)
        else:
            decoder.append(unit)
    vision_stacks = {unit.scope for unit in encoder if _is_vision(unit.scope)}
    for name in modules:
        if name.endswith(("visual.patch_embed", "vision.patch_embed", "vision_tower.patch_embed")):
            scope = _terminal_scope(name, vision_stacks)
            encoder.insert(0, FSDPUnitSpec(paths[name], "patch_embed", scope, comm_fusion=True))
        elif name.endswith(("visual.merger", "vision.norm", "model.aligner", "mm_projector")):
            scope = _terminal_scope(name, vision_stacks)
            # Standalone cross-modal projectors are outside the vision transformer.
            encoder.append(FSDPUnitSpec(paths[name], name.rsplit(".", 1)[-1], scope,
                                        comm_fusion=_is_vision(name)))
        elif name in ("hyper_connection_mixer", "model.hyper_connection_mixer"):
            decoder.append(FSDPUnitSpec(paths[name], "mixer", _terminal_scope(name, stacks)))
    start = encoder + embeddings if vision_first else embeddings + encoder
    return start + decoder + heads + draft + list(_mtp_units(paths, modules, mtp_scopes, shared_first))


def shared_first_fsdp_plan(model: Any) -> list[FSDPUnitSpec]:
    """Qwen variants execute shared experts before routing."""
    return transformer_fsdp_plan(model, shared_first=True)


def vision_first_fsdp_plan(model: Any) -> list[FSDPUnitSpec]:
    """Run the encoder before the text embedding."""
    return transformer_fsdp_plan(model, vision_first=True)
