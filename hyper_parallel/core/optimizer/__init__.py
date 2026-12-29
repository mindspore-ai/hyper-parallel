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
"""HyperParallel optimizer module."""
from importlib import import_module as _import_module  # pylint: disable=invalid-name

from functools import partial
import inspect
import logging
from typing import Any, Callable, Dict, List, Optional

from hyper_parallel.core.optimizer.swap_optimizer import (
    SwapOptimizer,
    SwapOptimizerConfig,
    swap_optimizer,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Optimizer implementations import torch at module load. Keep them off the
# eager path so importing the package does not pull in torch.
_SHARDING_EXPORTS = {
    "ReplicaDedupConfig": ".replica_dedup_planner",
    "ReplicaDedupSizes": ".replica_dedup_planner",
    "OptimizerLeaf": ".replica_dedup_planner",
    "OptimizerPipeline": ".optimizer_pipeline",
    "ShardingPolicy": ".replica_dedup_planner",
    "StateSpec": ".replica_dedup_planner",
    "ShardedOptimizer": ".replica_dedup_optimizer",
    "build_sharded_optimizer": ".replica_dedup_optimizer",
}
_LAZY_EXPORTS = {
    **_SHARDING_EXPORTS,
    "AdamW": ".adamw",
    "Muon": ".muon",
    "Sinkhorn": ".sinkhorn",
    "ChainedOptimizer": ".optimizer",
    "detect_dtensor_backend": ".dtensor_compat",
}


def __getattr__(name):  # pylint: disable=invalid-name
    """Lazily import torch-only optimizer symbols."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = _import_module(_LAZY_EXPORTS[name], __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():  # pylint: disable=invalid-name
    """Include lazy torch-only optimizer exports in ``dir()``."""
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


def _load_torch_optimizer_runtime():
    """Import torch-only optimizer helpers used by the factory APIs."""
    # pylint: disable=import-outside-toplevel
    from hyper_parallel.core.optimizer.adamw import AdamW
    from hyper_parallel.core.optimizer.dtensor_compat import detect_dtensor_backend
    from hyper_parallel.core.optimizer.muon import Muon, _resolve_ns_coefficients
    from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer

    return AdamW, Muon, ChainedOptimizer, detect_dtensor_backend, _resolve_ns_coefficients


def _effective_optimizer_config(
    optimizer_class: Any,
    configured_values: Dict[str, Any],
    runtime_optimizer: Any,
) -> Dict[str, Any]:
    """Merge constructor defaults, user values, and resolved runtime defaults."""
    signature = inspect.signature(optimizer_class.__init__)
    effective_config = {}
    for name, parameter in signature.parameters.items():
        if name not in {"self", "params"} and parameter.default is not inspect.Parameter.empty:
            effective_config[name] = parameter.default
    effective_config.update(configured_values)
    effective_config.update(runtime_optimizer.defaults)
    if hasattr(runtime_optimizer, "hsdp_replica_count"):
        effective_config["hsdp_replica_count"] = runtime_optimizer.hsdp_replica_count
    return effective_config


def _filter_optimizer_config(
        optimizer_name: str,
        optimizer_class: Any,
        configured_values: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Normalize prefixed YAML keys and remove unsupported constructor args."""
    prefix = f"{optimizer_name}_"
    normalized_config = {
        key[len(prefix):] if key.startswith(prefix) else key: value
        for key, value in (configured_values or {}).items()
    }
    allowed_keys = (
        inspect.signature(optimizer_class.__init__).parameters.keys()
        - {"self", "params"}
    )
    allowed_keys = set(allowed_keys) | set(getattr(optimizer_class, "ADDITIONAL_CONFIG_KEYS", ()))
    filtered_config = {
        key: value
        for key, value in normalized_config.items()
        if key in allowed_keys
    }
    excluded_keys = normalized_config.keys() - allowed_keys
    if excluded_keys:
        logger.info_rank0(
            "Excluded %s config: %s",
            optimizer_name,
            list(excluded_keys),
        )
    return filtered_config


def _build_configured_optimizer(
        optimizer_name: str,
        optimizer_class: Any,
        param_groups: Any,
        configured_values: Dict[str, Any],
) -> tuple[Any, Callable]:
    """Return a configured leaf and its matching constructor for independent stages."""
    factory = partial(optimizer_class, **configured_values)
    optimizer = factory(param_groups)
    logger.info_rank0(
        f"Effective {optimizer_name} config: %s",
        _effective_optimizer_config(
            optimizer_class,
            configured_values,
            optimizer,
        ),
    )
    return optimizer, factory


def _configure_muon_gram_ns(optimizer: Any, resolve_coefficients: Callable[..., Any], backend: str) -> None:
    """Bind the optional Gram callback from fully resolved Muon parameter groups."""
    if optimizer.zeropower_fn is not None:
        raise ValueError(f"muon_ns_backend={backend!r} cannot be combined with an explicit zeropower_fn")
    schedules = []
    for group in optimizer.param_groups:
        steps = group["ns_steps"]
        if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
            raise ValueError(f"Gram Muon ns_steps must be a positive integer, got {steps!r}")
        schedule = resolve_coefficients(steps, group["ns_variant"], group["ns_coefficients"])
        if steps > len(schedule):
            raise ValueError(f"Gram Muon ns_steps={steps} exceeds the {len(schedule)} coefficient groups")
        schedules.append(schedule)
    coefficients = max(schedules, key=len)
    epsilon = optimizer.param_groups[0]["ns_epsilon"]
    for group, schedule in zip(optimizer.param_groups, schedules):
        if schedule != coefficients[:len(schedule)] or group["ns_epsilon"] != epsilon:
            raise ValueError(
                f"muon_ns_backend={backend!r} requires compatible coefficient prefixes and the same "
                "ns_epsilon across Muon parameter groups"
            )
    # Optional CUDA dependencies stay off the native factory and optimizer import paths.
    gram_module = _import_module("hyper_parallel.components.functional.gram_newton_schulz")
    optimizer.zeropower_fn = gram_module.make_gram_newton_schulz(
        coefficients, epsilon=epsilon, use_kernels=False if backend == "gram" else None,
    )


def get_hyper_optimizer(
        model: Any,
        muon_params: List[Dict[str, Any]],
        adamw_params: List[Dict[str, Any]],
        muon_kwargs: Optional[Dict[str, Any]] = None,
        adamw_kwargs: Optional[Dict[str, Any]] = None,
        *,
        muon_ns_backend: str = "native",
        sinkhorn_params: Optional[List[Dict[str, Any]]] = None,
        sinkhorn_kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    """Create a chained Muon + AdamW optimizer with optional Sinkhorn groups.

    Args:
        model: The neural network model.
        muon_params: Param groups for Muon. Empty list disables Muon.
        adamw_params: Param groups for AdamW. Empty list disables AdamW.
        muon_kwargs: Dedicated configurations dict for Muon. When wrapped by
            ``ShardedOptimizer``, ``muon_hsdp_replica_count`` supplies the fallback
            group size for domains without an explicit ``dedup_size`` across the chain.
        adamw_kwargs: Dedicated configurations dict for AdamW.
        muon_ns_backend: ``"native"`` (default) preserves the configured Muon callback.
            ``"gram"`` uses the upstream Torch path on CPU/CUDA. ``"gram_quack"``
            enables Quack on Hopper/Blackwell CUDA and falls back to Torch on CPU
            or other CUDA devices. Both bind the effective Muon group settings,
            require compatible coefficient prefixes and one epsilon across groups,
            and reject a manual ``zeropower_fn``. Ignored without Muon parameters.
        sinkhorn_params: Optional Sinkhorn groups. Empty or None disables Sinkhorn.
        sinkhorn_kwargs: Dedicated configurations dict for Sinkhorn.

    Example:
        from hyper_parallel.core.optimizer import get_hyper_optimizer

        _adamw_legacy = {
            'adamw_lr': 1e-3,
            'adamw_weight_decay': 1e-2,
            'adamw_betas': (0.9, 0.95),
            'adamw_eps': 1e-8,
            'fused': True
        }
        _muon_legacy = {
            'muon_lr': 2e-2,
            'muon_weight_decay': 0.1,
            'muon_momentum': 0.95,
            'muon_ns_steps': 5,
            'muon_ns_variant': 'asym5',
            'muon_nesterov': True,
        }

        optimizer = get_hyper_optimizer(
            model=model,
            muon_params=muon_groups,
            adamw_params=adamw_groups,
            adamw_kwargs=_adamw_legacy,
            muon_kwargs=_muon_legacy,
        )

        optimizer.step()
    """
    if muon_ns_backend not in ("native", "gram", "gram_quack"):
        raise ValueError(f"muon_ns_backend must be 'native', 'gram', or 'gram_quack', got {muon_ns_backend!r}")
    AdamW, Muon, ChainedOptimizer, detect_dtensor_backend, resolve_coefficients = _load_torch_optimizer_runtime()

    filtered_adamw_config = _filter_optimizer_config("adamw", AdamW, adamw_kwargs)
    filtered_muon_config = _filter_optimizer_config("muon", Muon, muon_kwargs)
    optimizers = {}
    factories = {}
    detect_dtensor_backend(adamw_params or sinkhorn_params or [], muon_params)

    if adamw_params:
        optimizers["adamw"], factories["adamw"] = _build_configured_optimizer(
            "adamw",
            AdamW,
            adamw_params,
            filtered_adamw_config,
        )

    if muon_params:
        optimizers["muon"], factories["muon"] = _build_configured_optimizer(
            "muon",
            Muon,
            muon_params,
            filtered_muon_config,
        )
        if muon_ns_backend != "native":
            _configure_muon_gram_ns(optimizers["muon"], resolve_coefficients, muon_ns_backend)
        logger.info_rank0("Muon NS backend selection: %s", muon_ns_backend)

    if sinkhorn_params:
        sinkhorn_class = __getattr__("Sinkhorn")
        filtered_sinkhorn_config = _filter_optimizer_config("sinkhorn", sinkhorn_class, sinkhorn_kwargs)
        optimizers["sinkhorn"], factories["sinkhorn"] = _build_configured_optimizer(
            "sinkhorn", sinkhorn_class, sinkhorn_params, filtered_sinkhorn_config,
        )

    return ChainedOptimizer(model, optimizers, flatten=len(optimizers) > 1, stage_factories=factories)


__all__ = [
    *_SHARDING_EXPORTS,
    'SwapOptimizer',
    'SwapOptimizerConfig',
    'get_hyper_optimizer',
    'swap_optimizer',
]
