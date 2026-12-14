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
"""Configuration for the ``optimized_modules`` dictionary on the model config."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional


@dataclass
class SharedExpertConfig:
    """Layout and SwiGLU overrides for the shared expert."""

    preserve_source_layout: Optional[bool] = None  # Keep separate gate/up/down projections.
    swiglu_limit: Optional[float] = None  # Unset follows the source; nonpositive disables clipping.
    activation_dtype: Optional[Literal["input", "float32"]] = None


@dataclass
class GroupedExpertsOptions:
    """SwiGLU precision override when adopting packed experts."""

    activation_dtype: Optional[Literal["input", "float32"]] = None


@dataclass
class GateConfig:
    """Implementation used by the Gate family."""

    implementation: Literal["local", "mega"] = "local"


@dataclass
class ScoreCorrectedTopKRouterConfig:
    """Return protocol expected by the caller of the corrected router."""

    source_contract: Literal["ids_weights", "logits_weights_ids"] = "ids_weights"


@dataclass
class PipelinedMhcConfig:
    """Implementation and tiling options for pipelined mHC."""

    shifted: bool = False
    megakernel: bool = False  # Requires shifted.
    token_tile: int = 32  # Positive number of token rows per tile.


@dataclass
class MegaMhcConfig:
    """Backend used by the MegaMhc family."""

    backend: Literal["torch", "fused"] = "torch"


@dataclass
class OptimizedModulesConfig:
    """Defaults for the dictionary on the Transformers model config."""

    shared_expert: SharedExpertConfig = field(default_factory=SharedExpertConfig)
    grouped_experts: GroupedExpertsOptions = field(default_factory=GroupedExpertsOptions)
    gate: GateConfig = field(default_factory=GateConfig)
    score_corrected_topk_router: ScoreCorrectedTopKRouterConfig = field(default_factory=ScoreCorrectedTopKRouterConfig)
    pipelined_mhc: PipelinedMhcConfig = field(default_factory=PipelinedMhcConfig)
    mega_mhc: MegaMhcConfig = field(default_factory=MegaMhcConfig)


def _get_option(owner: Any, name: str) -> Any:
    return owner.get(name) if isinstance(owner, Mapping) else getattr(owner, name, None)


def resolve_optimized_modules(*model_configs: Any) -> dict[str, Any]:
    """Prefer the root config, then the current layer and its nearest parents.

    Args:
        model_configs: Model configurations ordered from the current layer to the root.

    Returns:
        The effective settings without modifying the supplied model configs.
    """
    settings = asdict(OptimizedModulesConfig())
    # The last config is the root. Apply it last so its non-null values win.
    if model_configs:
        model_configs = (model_configs[-1], *model_configs[:-1])
    for config in reversed(model_configs):
        options = _get_option(config, "optimized_modules")
        if options is None:
            continue
        for name, current in settings.items():
            value = _get_option(options, name)
            if value is None:
                continue
            for key in current:
                override = _get_option(value, key)
                if override is not None:
                    current[key] = override
    return settings
