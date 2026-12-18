# Copyright 2025-2026 Huawei Technologies Co., Ltd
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
# pylint: disable=missing-apache-license-header
"""adapter_spec: ModelAdapterSpec — the shared model-adapter data contract.

One ``ModelAdapterSpec`` per model family declares the architecture
identity and the family's adapter providers (structure replacements,
attention contract, checkpoint mapping, model-specific TP/CP/EP rules).
The generic builders receive the spec through ``models/registry.py`` —
they never branch on model class names themselves (05 §15.9 step 1,
adjust doc §4/§7.2). This module holds only the data contract, never
model-class-name branches.

Provider fields stay ``None`` until the family's adapter modules land
(Qwen3-MoE: replacements/attention in M2, distributed rules in M3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass(frozen=True)
class ModelAdapterSpec:
    """Architecture identity + adapter providers for one model family.

    Attributes:
        architecture: HF ``config.architectures[0]`` (e.g.
            ``"Qwen3MoeForCausalLM"``); native (non-HF) models register
            their own model class name here.
        model_type: HF ``config.model_type`` (e.g. ``"qwen3_moe"``) — the
            registry lookup key.
        replacements: provider returning the family's module-replacement
            declarations (pointing at the generic high-performance
            ``modules`` entries — never re-implementing kernels).
        attention: provider returning the family's attention contract
            (parameter names, mask/cache/forward adaptation).
        checkpoint: provider returning family-specific checkpoint
            key/layout mappings, when the generic mapping is insufficient.
        checkpoint_export: optional callback accepting an export model view, gathered
            state dictionary and optional original-format flag (None selects the
            adapter default), returning the adapted state and resolved flag before
            generic conversion. Must not mutate live model state.
        materialization: provider accepting the constructed model and registering
            deterministic derived buffers or state hooks before sharding and
            ``to_empty()``. This supports unmodified native HF model classes.
        context_parallel: provider returning the family's CP wrappers.
        expert_parallel: provider returning the family's EP compute
            factories.
        sharding_rules: provider returning the family's planner naming-rule
            overrides — ``[(pattern | [patterns], ParamRole), ...]`` checked
            before the default naming rules in Phase 1 (e.g. DeepSeek MLA's
            replicated down-projections). Lives here so the generic planner
            never carries per-family knowledge.
        fsdp_wrap_modules: provider accepting the built model and returning
            exact module FQNs that form additional FSDP child units. Use this
            for non-decoder execution branches such as a vision tower or
            multimodal projector; the generic HF decoder discovery remains the
            default when this provider is absent.
        fsdp_excluded_subtrees: provider returning exact module FQNs whose
            subtrees must not be interpreted as HF decoder containers. The
            adapter may still declare nested FSDP units inside those branches.
        fsdp_execution_order: provider accepting the built model and every
            selected child-unit FQN, then returning their first-forward
            execution order. This lets conditional multimodal models override
            module-registration order for FSDP communication prefetching.
        activation_checkpointing: optional post-install provider for model-specific
            replay invariants. It receives the built model after activation checkpoint
            wrappers have been installed and must return ``None``.
        validation: lazy provider returning the family's ``ModelValidationSpec``.
            Normal training never calls it; authoritative repositories and
            validation-only dependencies therefore stay outside import paths.
        loss: provider returning model-family output-loss adapters that must
            intercept the model before a full terminal output is materialized.
        encoder_parallel: lazy provider returning construction-time visual
            replacement/isolation rules and a factory for a model-bound
            Encoder-DP/Encoder-CP bridge.
        sharding: provider returning complete module-owned parameter and activation layouts.
        native_parallel: provider declaring explicit CP/EP stage protocols without replacing modules.
        codegen: lazy provider for model-owned source compatibility and source
            renderers used only while exporting a generated bundle.
        dit: provider returning a DiT-family construction adapter. Diffusers
            model classes remain upstream-owned; the adapter only resolves
            config, checkpoint, and condition-model contracts.
        pipeline_parallel: provider declaring explicit pipeline-parallel stage specs.
        freeze_groups: optional provider accepting the constructed model and returning
            a mapping from logical modality names (e.g. ``vision``, ``projector``,
            ``language``) to tuples of exact module FQN prefixes for declarative
            boolean ``freeze_config`` rules.
        microbatch_sum_metrics: Diagnostic names that represent totals across
            micro-batches, such as token counts.
        stock_model_patches: no-arg callable applying the family's idempotent
            fixes to the installed stock Transformers modeling classes before
            a model is constructed (e.g. NPU-kernel workarounds for defects
            the upstream modeling still ships). The shared auto-model resolves
            the family through the registry and calls this provider, so the
            shared path never imports family code directly.
    """

    architecture: str
    model_type: str
    replacements: Optional[Callable[..., Any]] = None
    attention: Optional[Callable[..., Any]] = None
    checkpoint: Optional[Callable[..., Any]] = None
    materialization: Optional[Callable[..., Any]] = None
    external_state: Optional[Callable[..., Any]] = None
    context_parallel: Optional[Callable[..., Any]] = None
    expert_parallel: Optional[Callable[..., Any]] = None
    sharding_rules: Optional[Callable[..., Any]] = None
    fsdp_wrap_modules: Optional[Callable[..., Any]] = None
    fsdp_excluded_subtrees: Optional[Callable[..., Any]] = None
    fsdp_execution_order: Optional[Callable[..., Any]] = None
    activation_checkpointing: Optional[Callable[[Any], None]] = None
    validation: Optional[Callable[..., Any]] = None
    loss: Optional[Callable[..., Any]] = None
    encoder_parallel: Optional[Callable[..., Any]] = None
    checkpoint_export: Optional[Callable[..., tuple[dict[str, Any], bool]]] = None
    codegen: Optional[Callable[..., Any]] = None
    sharding: Optional[Callable[..., Any]] = None
    native_parallel: Optional[Callable[..., Any]] = None
    dit: Optional[Callable[..., Any]] = None
    pipeline_parallel: Optional[Callable[..., Any]] = None
    freeze_groups: Optional[Callable[[Any], Any]] = None
    microbatch_sum_metrics: tuple[str, ...] = ()
    stock_model_patches: Optional[Callable[[], None]] = None
