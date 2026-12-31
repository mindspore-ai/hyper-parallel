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
"""registry: model discovery — architecture → model entry / adapter provider.

Owns ``MODEL_ARCH_MAPPING`` (HF architecture → custom model class, moved
here from ``_transformers/registry.py`` in M1) and the ``ModelAdapterSpec``
registry. This module is a Models-shared mechanism (adjust doc §7.2):

- no Trainer/Data/Optimizer configuration is stored here;
- ``recipes/train.yaml`` is never parsed here;
- CP/EP schemes are never guessed from class names;
- HF config resolution stays in ``_transformers`` (config resolver);
- native models may register a model class directly, without an HF
  ``PretrainedConfig``.

Importing this module must not import Trainer/Data or any concrete model
package. Family registrations are discovered automatically by directory
convention: ``models/<family>/adapter/registration.py`` existing (and
self-registering on import) is all a new family needs — this module is
never edited when a family is added. Discovery itself is a filesystem scan
(no imports); the family's registration module is imported lazily on first
lookup.
"""

import importlib
import logging
import re
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from hyper_parallel.models.adapter_spec import ModelAdapterSpec

logger = logging.getLogger(__name__)

# OrderedDict: arch_name → (module_path, class_name)
# Lazy-loaded — only imported on first access.
MODEL_ARCH_MAPPING = OrderedDict([])


def register_custom_model(
        architecture: str,
        module_path: str,
        class_name: str,
) -> None:
    """Register one lazily imported custom model implementation.

    Args:
        architecture: Exact value stored in ``config.architectures[0]``.
        module_path: Importable module containing the model class.
        class_name: Model class exported by ``module_path``.

    Raises:
        ValueError: If the architecture is empty or already has a different
            registration.
    """
    if not all(isinstance(value, str) and value for value in (architecture, module_path, class_name)):
        raise ValueError("custom model registration values must be non-empty strings")
    entry = (module_path, class_name)
    existing = MODEL_ARCH_MAPPING.get(architecture)
    if existing is not None and tuple(existing[:2]) != entry:
        raise ValueError(
            f"conflicting custom model registration for {architecture!r}: "
            f"{existing!r} vs {entry!r}"
        )
    MODEL_ARCH_MAPPING[architecture] = entry
    _resolve_custom_model_cls.cache_clear()


@lru_cache(maxsize=128)
def _resolve_custom_model_cls(arch_name: str) -> Optional[type]:
    """Lazy-load model class from MODEL_ARCH_MAPPING.

    Returns None → fall back to HF native.
    """
    entry = MODEL_ARCH_MAPPING.get(arch_name)
    if entry is None:
        return None
    module_path, class_name = entry[0], entry[1]
    try:
        module = importlib.import_module(module_path)
        return getattr(module, class_name)
    except (ImportError, AttributeError) as e:
        logger.warning(
            "Failed to load custom model %s from %s: %s. Falling back to HF native.",
            class_name, module_path, e,
        )
        return None


# ────────────────────────────────────────────────────────────────────────────
# ModelAdapterSpec registry (model_type → spec); families self-register from
# their adapter/registration.py, discovered automatically by directory
# convention (models/<family>/adapter/registration.py).
# ────────────────────────────────────────────────────────────────────────────
MODEL_ADAPTER_REGISTRY = {}

# normalized lookup key (see _normalize_family_key) → spec.model_type
_FAMILY_ALIASES: Dict[str, str] = {}

# Provider-directory aliases: normalized lookup key → family directory whose
# registration module also registers this identity. This covers both shared
# adapters (DeepSeek-V2 reuses DeepSeek-V3) and nested HF config identities
# (Qwen3.5 text reuses the Qwen3.5 family adapter).
_FAMILY_DIR_ALIASES = {
    "deepseekv2": "deepseek_v3",
    # DeepSeek-V4.1 keeps the upstream Transformers ``deepseek_v4`` config
    # identity while HyperParallel owns it under ``models/deepseek_v41/``.
    "deepseekv4": "deepseek_v41",
    "qwen35text": "qwen3_5",
    "qwen4exptext": "qwen4_exp",
    # Wan 2.1: checkpoints keep the upstream ``wan`` model_type while the
    # family lives under ``models/wan2_1/``. The architecture spelling does
    # not strip to the model_type, so it needs its own discovery alias.
    "wan": "wan2_1",
    "wantransformer3dmodel": "wan2_1",
    # Kimi-K2.6: the K2.6 checkpoint keeps the native Transformers
    # ``model_type``/architecture spelling (kimi_k25) while the family is
    # registered from ``models/kimi_k26/``.
    "kimik25": "kimi_k26",
    "qwen35moetext": "qwen3_5_moe",
    "qwen4moe": "qwen4_moe_exp",
    "qwen4moetext": "qwen4_moe_exp",
    # Qwen3-Omni: the HF checkpoint's ``model_type`` (qwen3_omni_moe) carries
    # the MoE suffix the family directory ``models/qwen3_omni/`` does not —
    # the family also covers Qwen2.5-Omni's thinker forward.
    "qwen3omnimoe": "qwen3_omni",
}

# A provider directory normally does not rename the copied upstream modeling
# source. K2.6 is the exception: the checkpoint intentionally retains the K2.5
# protocol, while the exported artifact represents the K2.6 family.
_ARTIFACT_MODEL_TYPE_ALIASES = {
    "kimik25": "kimi_k26",
}


def validate_model_type(model_type: str) -> str:
    """Validate a model identity before using it as a directory component.

    Args:
        model_type: Untrusted model identity, without any implicit string conversion.

    Returns:
        The unchanged ASCII model identity.

    Raises:
        ValueError: If the identity is empty, not a string, or contains path syntax.
    """
    if (
        not isinstance(model_type, str)
        or re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", model_type) is None
        or ".." in model_type
        or model_type.endswith(".")
    ):
        raise ValueError(
            "model_type must be a single directory name containing only ASCII "
            "letters, digits, underscores, hyphens or isolated dots, starting with "
            "a letter, digit or underscore, without '..' or a trailing dot; "
            f"got {model_type!r}"
        )
    return model_type


def family_dir_for_model_type(model_type: str) -> str:
    """Map an HF ``model_type`` onto the library family directory name.

    Checkpoints may keep an upstream Transformers spelling that differs from
    the library family directory (e.g. K2.6 reports ``kimi_k25`` while the
    family lives under ``models/kimi_k26``). Consumers that anchor per-model
    assets to the family directory — the codegen bundle layout in
    particular — must normalize through this mapping so the CLI and the
    trainer agree on one location.

    Args:
        model_type: Model identity or a supported family alias.

    Returns:
        A validated family directory name, preserving safe unknown identities.

    Raises:
        ValueError: If the identity or its mapped directory is not a safe model type.
    """
    model_type = validate_model_type(model_type)
    key = model_type.replace("_", "").replace("-", "").lower()
    return validate_model_type(_FAMILY_DIR_ALIASES.get(key, model_type))


def artifact_model_type(model_type: str) -> str:
    """Return the public model identity used in generated artifact filenames.

    Args:
        model_type: Model identity or a supported artifact alias.

    Returns:
        A validated public model identity.

    Raises:
        ValueError: If the identity or its mapped value is not a safe model type.
    """
    model_type = validate_model_type(model_type)
    key = model_type.replace("_", "").replace("-", "").lower()
    return validate_model_type(_ARTIFACT_MODEL_TYPE_ALIASES.get(key, model_type))

# normalized family directory name → registration module path; built lazily.
_DISCOVERED_PROVIDERS: Optional[Dict[str, str]] = None

_ARCH_SUFFIXES = (
    "forcausallm", "forconditionalgeneration",
    "forsequenceclassification", "forimagetexttotext",
)


def _normalize_family_key(name: str) -> str:
    """Canonical lookup key: lowercase, separators removed, HF task suffix
    stripped — so the architectures spelling (``deepseekv3``), the model_type
    spelling (``deepseek_v3``) and the class spelling
    (``DeepseekV3ForCausalLM``) all resolve to the same family."""
    key = name.lower().replace("_", "").replace("-", "")
    for suffix in _ARCH_SUFFIXES:
        if key.endswith(suffix):
            key = key[: -len(suffix)]
            break
    return key


def _discover_family_providers() -> Dict[str, str]:
    """Scan ``models/*/adapter/registration.py`` once (filesystem only — no
    family code is imported)."""
    global _DISCOVERED_PROVIDERS  # pylint: disable=global-statement
    if _DISCOVERED_PROVIDERS is None:
        providers = {}
        models_dir = Path(__file__).resolve().parent
        for child in sorted(models_dir.iterdir()):
            if not child.is_dir():
                continue
            if not child.name.isidentifier():
                continue
            if child.name.startswith("_"):
                continue
            spec_files = sorted(child.glob("*_spec.py"))
            if len(spec_files) > 1:
                raise ValueError(f"model directory {child.name!r} contains multiple MODEL_SPEC entry files")
            if spec_files:
                module_path = f"{__package__}.{child.name}.{spec_files[0].stem}"
                keys = (child.name, spec_files[0].stem.removesuffix("_spec"))
                for key in keys:
                    normalized = _normalize_family_key(key)
                    if normalized in providers and providers[normalized] != module_path:
                        raise ValueError(f"conflicting model spec discovery for {key!r}")
                    providers[normalized] = module_path
            elif (child / "adapter" / "registration.py").is_file():
                providers[_normalize_family_key(child.name)] = (
                    f"{__package__}.{child.name}.adapter.registration"
                )
        _DISCOVERED_PROVIDERS = providers
    return _DISCOVERED_PROVIDERS


def register_model_adapter(spec: ModelAdapterSpec) -> None:
    """Register one family's adapter spec (idempotent; conflicts fail fast).

    Args:
        spec: Model family provider declaration to register.
    """
    existing = MODEL_ADAPTER_REGISTRY.get(spec.model_type)
    if existing is not None and existing != spec:
        raise ValueError(
            f"conflicting adapter spec for model_type {spec.model_type!r}: "
            f"{existing!r} vs {spec!r}"
        )
    MODEL_ADAPTER_REGISTRY[spec.model_type] = spec
    # Task suffix removal can collapse a text and a multimodal architecture.
    _FAMILY_ALIASES.setdefault(spec.architecture, spec.model_type)
    for alias in (
            _normalize_family_key(spec.model_type),
            _normalize_family_key(spec.architecture),
    ):
        _FAMILY_ALIASES.setdefault(alias, spec.model_type)


def get_model_adapter(model_type: str) -> Optional[ModelAdapterSpec]:
    """Return the family's adapter spec, lazy-importing its registration.

    Accepts any spelling — model_type (``deepseek_v3``), HF architecture
    (``DeepseekV3ForCausalLM``) or the canonical arch name used by the
    planner (``deepseekv3``).

    Args:
        model_type: Registered model family or architecture spelling.
    """
    spec = MODEL_ADAPTER_REGISTRY.get(model_type)
    if spec is None:
        canonical = _FAMILY_ALIASES.get(model_type) or _FAMILY_ALIASES.get(_normalize_family_key(model_type))
        if canonical is not None:
            spec = MODEL_ADAPTER_REGISTRY.get(canonical)
    if spec is None:
        key = _normalize_family_key(model_type)
        providers = _discover_family_providers()
        family_dir = _FAMILY_DIR_ALIASES.get(key)
        module_path = providers.get(
            key if family_dir is None else _normalize_family_key(family_dir)
        )
        if module_path is not None:
            provider = importlib.import_module(module_path)
            if module_path.endswith("_spec"):
                declared = getattr(provider, "MODEL_SPEC", None)
                if not isinstance(declared, ModelAdapterSpec):
                    raise TypeError(f"{module_path}.MODEL_SPEC must be ModelAdapterSpec")
                registered = MODEL_ADAPTER_REGISTRY.get(declared.model_type)
                if registered is not None and registered is not declared:
                    raise ValueError(f"conflicting canonical MODEL_SPEC for {declared.model_type!r}")
                register_model_adapter(declared)
            spec = MODEL_ADAPTER_REGISTRY.get(model_type)
        if spec is None:
            canonical = _FAMILY_ALIASES.get(model_type) or _FAMILY_ALIASES.get(key)
            if canonical is not None:
                spec = MODEL_ADAPTER_REGISTRY.get(canonical)
    return spec


def resolve_model_adapter(model: Any) -> Optional[ModelAdapterSpec]:
    """Resolve an adapter from a constructed model's configuration identity.

    Args:
        model: Model carrying a configuration with model type or architecture.

    Returns:
        Registered adapter, or ``None`` when the model has no provider.
    """
    if hasattr(model, "_hp_model_adapter_spec"):
        return model._hp_model_adapter_spec  # pylint: disable=protected-access
    config = getattr(model, "config", None)
    identities = (getattr(config, "model_type", None), *(getattr(config, "architectures", None) or ()))
    for identity in identities:
        if identity:
            spec = get_model_adapter(identity)
            if spec is not None:
                return spec
    return None


def is_registered_custom_model(model: Any) -> bool:
    """Match the exact source implementation without importing optional modeling code.

    Args:
        model: Original model before wrapping. HF and custom implementations may
            share an architecture identifier while owning different initializers.
    """
    spec = resolve_model_adapter(model)
    cls = type(model)
    return spec is not None and MODEL_ARCH_MAPPING.get(spec.architecture) == (cls.__module__, cls.__name__)
