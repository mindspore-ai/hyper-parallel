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
"""HyperAutoModel classes — HF-compatible model interface.

Following design doc 01_hf_compatibility_layer.md §6.
Stub — provides from_pretrained/from_config as entry points.
"""

import importlib
import json
import logging
import os
from collections.abc import Mapping
from typing import Any, Literal, Optional, Union

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSequenceClassification,
    PretrainedConfig,
    PreTrainedModel,
)

# ``AutoModelForMultimodalLM`` was introduced in transformers 5.x. On older
# installs the omni-class architectures map instead under
# ``AutoModelForTextToWaveform`` (MODEL_FOR_TEXT_TO_WAVEFORM_MAPPING_NAMES).
# Pick whichever the installed transformers exposes so
# ``HyperAutoModelForMultimodalLM`` resolves a valid HF parent on both.
try:
    from transformers import AutoModelForMultimodalLM  # pylint: disable=import-outside-toplevel
except ImportError:  # pragma: no cover - depends on installed transformers version
    from transformers import (  # pylint: disable=import-outside-toplevel
        AutoModelForTextToWaveform as AutoModelForMultimodalLM,
    )

from hyper_parallel.components.checkpoint.huggingface_checkpointer import resolve_hf_loader
from hyper_parallel.components.checkpoint.weight_verifier import verify_hf_weights as check_hf_weights
from hyper_parallel.components.modules.module_family import _family_model_config_scope
from hyper_parallel.models._transformers.model_builder import (
    _init_model,
    apply_model_infrastructure,
    instantiate_infrastructure,
)
from hyper_parallel.models._transformers.config_resolver import (
    get_hf_config, get_hf_generation_config, get_is_hf_model,
)
from hyper_parallel.models.module_build import (
    attach_build_context, build_module_context, construct_family_model, resolve_effective_model_spec,
)
from hyper_parallel.distributed.compile import _normalize_compile_config
from hyper_parallel.distributed.mesh import DistributedSetup
from hyper_parallel.models.build_options import (  # pylint: disable=syntax-error
    CompileConfig,
    get_device_id,
    get_device_type,
)
from hyper_parallel.components.checkpoint.quantized_hf_storage import supports_hf_dequantization
from hyper_parallel.models.registry import get_model_adapter

logger = logging.getLogger(__name__)


def _current_device() -> torch.device:
    """Return the current accelerator device, or CPU when no accelerator exists."""
    device_type = get_device_type()
    if device_type == "cpu":
        return torch.device("cpu")
    return torch.device(device_type, get_device_id())


_CONFIG_ONLY_KWARGS = {
    "cache_dir",
    "config_path",
    "force_download",
    "ignore_mismatched_sizes",
    "local_files_only",
    "proxies",
    "resume_download",
    "revision",
    "subfolder",
    "token",
    "trust_remote_code",
    "use_auth_token",
}

_REMOVED_ACTIVATION_OPTIONS = {
    "activation_checkpoint_selection",
    "activation_swap",
    "allow_cache_entry_mutation",
    "swap_inputs",
}


def _reject_removed_activation_options(kwargs: dict[str, Any]) -> None:
    """Reject legacy activation options before they reach model constructors."""
    removed_options = sorted(set(kwargs) & _REMOVED_ACTIVATION_OPTIONS)
    if removed_options:
        option_names = ", ".join(removed_options)
        auxiliary_verb = "has" if len(removed_options) == 1 else "have"
        raise ValueError(
            f"{option_names} {auxiliary_verb} been removed; "
            "use the structured activation_checkpoint configuration"
        )


def _model_init_kwargs(
    kwargs: dict[str, Any],
    *,
    load_base_model: bool,
) -> dict[str, Any]:
    """Drop config/download-only kwargs when constructing directly from config."""
    if load_base_model:
        return dict(kwargs)
    return {
        key: value
        for key, value in kwargs.items()
        if key not in _CONFIG_ONLY_KWARGS
    }


def _requires_quantized_initialization(
    hf_config: Any,
    explicit_quantization: Any,
    *,
    load_base_model: bool,
) -> bool:
    """Distinguish quantized model construction from DCP decoding into float parameters."""
    stored_quantization = getattr(hf_config, "quantization_config", None) if load_base_model else None
    quantized_init = explicit_quantization is not None or stored_quantization is not None
    if load_base_model and quantized_init and resolve_hf_loader() == "dcp":
        if explicit_quantization is not None or not supports_hf_dequantization(stored_quantization):
            raise ValueError(
                "DCP pretrained loading does not support quantized initialization; "
                "checkpoint decoding requires a supported format in the checkpoint's own config"
            )
        # Storage decoding produces floating-point parameters, not quantized model modules.
        return False
    return quantized_init


def _model_init_context(is_meta_device: bool) -> Any:
    """Resolve version-dependent initialization helpers when constructing a model."""
    # Preserve deferred imports for Transformers versions that moved no_init_weights.
    # pylint: disable=import-outside-toplevel
    from contextlib import nullcontext
    from transformers.modeling_utils import ContextManagers
    try:
        from transformers.modeling_utils import no_init_weights
    except ImportError:
        from transformers.initialization import no_init_weights
    from hyper_parallel import init_empty_weights
    # pylint: enable=import-outside-toplevel

    return ContextManagers([no_init_weights(), init_empty_weights()]) if is_meta_device else nullcontext()


def _apply_config_overrides(target: Any, overrides: Mapping[str, Any]) -> None:
    """Recursively apply mapping overrides to a config object."""
    for name, value in overrides.items():
        current = getattr(target, name, None)
        if isinstance(value, Mapping) and current is not None and hasattr(current, "__dict__"):
            _apply_config_overrides(current, value)
        else:
            setattr(target, name, value)


def _load_pretrained_config(
        pretrained_model_name_or_path: str,
        attn_implementation: str,
        torch_dtype: Union[str, torch.dtype],
        config_overrides: Optional[dict[str, Any]],
        kwargs: dict[str, Any],
        *,
        config: Optional[PretrainedConfig] = None,
) -> PretrainedConfig:
    """Load the HF configuration with call-time overrides."""
    if config is not None:
        _apply_config_overrides(config, config_overrides or {})
        if torch_dtype != "auto":
            config.torch_dtype = torch_dtype
        # Mirror AutoConfig.from_pretrained(..., attn_implementation=...).
        config._attn_implementation = attn_implementation  # pylint: disable=protected-access
        return config
    config_kwargs = {name: value for name, value in kwargs.items()
                     if name not in {"model_factory", "model_spec"}}
    config_kwargs.update(config_overrides or {})
    config = get_hf_config(pretrained_model_name_or_path, attn_implementation, torch_dtype, **config_kwargs)
    # HF applies kwargs only to attributes it already knows. Explicit adapter
    # metadata must survive too, without replacing converted nested HF configs.
    for name, value in (config_overrides or {}).items():
        if not hasattr(config, name):
            setattr(config, name, value)
    return config


def _validate_weight_check_options(verify_hf_weights: Optional[str], load_base_model: bool) -> None:
    """Require pretrained loading when verification is requested."""
    if verify_hf_weights is not None and not load_base_model:
        raise ValueError("verify_hf_weights requires load_base_model=True")


def _prepare_pretrained_build(
        distributed_setup: DistributedSetup,
        compile_config: Optional[CompileConfig],
        pretrained_model_name_or_path: str,
        attn_implementation: str,
        torch_dtype: Union[str, torch.dtype],
        config_overrides: Optional[dict[str, Any]],
        kwargs: dict[str, Any],
        force_hf: bool,
        config: Optional[PretrainedConfig] = None,
) -> tuple[Any, Any, PretrainedConfig, bool]:
    """Prepare infrastructure, HF configuration and model-path selection."""
    # ② Instantiate infrastructure
    sharding_planner, fsdp2_manager = instantiate_infrastructure(
        distributed_setup=distributed_setup,
        device=_current_device(),
        compile_config=compile_config,
    )

    # ③ Get HF config
    hf_config = _load_pretrained_config(
        pretrained_model_name_or_path, attn_implementation, torch_dtype, config_overrides, kwargs,
        config=config,
    )
    # ④ Determine model path
    is_hf_model = get_is_hf_model(hf_config, force_hf)

    return sharding_planner, fsdp2_manager, hf_config, is_hf_model


def _apply_deferred_generation_config(
    model: Any,
    pretrained_model_name_or_path: Any,
    hf_config: Any,
    generation_config: Any,
    defer_hf_load: bool,
    kwargs: dict[str, Any],
) -> None:
    """Restore the generation config deferred while config-first loading builds on meta."""
    if not defer_hf_load or getattr(model, "generation_config", None) is None:
        return
    generation_kwargs = dict(kwargs)
    generation_kwargs.setdefault("_commit_hash", getattr(hf_config, "_commit_hash", None))
    resolved = get_hf_generation_config(
        pretrained_model_name_or_path, generation_config, **generation_kwargs,
    )
    if resolved is not None:
        model.generation_config = resolved


def _resolve_module_construction(kwargs, hf_config, distributed_setup, dtype, compile_config):
    """Consume model construction arguments and create one shared build context."""
    factory = kwargs.pop("model_factory", None)
    spec = resolve_effective_model_spec(hf_config, kwargs.pop("model_spec", None))
    context = build_module_context(
        distributed_setup, device=_current_device(), dtype=dtype, model_spec=spec, config=hf_config,
        graph_compiler=compile_config is not None and compile_config.selects_graph_compiler(),
    )
    return factory, context


class _BaseHyperAutoModelClass:
    """Shared from_pretrained / from_config logic.

    Following design doc 01 §6.1-6.2.
    """

    @classmethod
    def _from_pretrained_parent_class(cls, *args, **kwargs):
        """Delegate to the parent HuggingFace AutoModel class.

        Used by the HF-native path in _init_model so that the model is loaded
        through the standard transformers checkpoint logic.
        """
        # Mixin: `super()` resolves to the HF AutoModel base at runtime (see
        # HyperAutoModelForCausalLM etc. below), which provides from_pretrained.
        return super().from_pretrained(*args, **kwargs)  # pylint: disable=E1101

    @classmethod
    def _from_config_parent_class(cls, *args, **kwargs):
        """Delegate to the parent Hugging Face AutoModel ``from_config`` path."""
        parent_classes = (
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoModelForSequenceClassification,
            AutoModelForMultimodalLM,
        )
        for parent_class in parent_classes:
            if issubclass(cls, parent_class):
                return parent_class.from_config(*args, **kwargs)
        raise TypeError(f"{cls.__name__} has no supported Hugging Face AutoModel parent")

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        *model_args: Any,
        distributed_setup: Optional[DistributedSetup] = None,
        peft_config: Optional[Any] = None,
        torch_dtype: Union[str, torch.dtype] = "auto",
        attn_implementation: str = "sdpa",
        force_hf: bool = False,
        validate_placement: bool = False,
        qat_config: Optional[Any] = None,
        fp8_config: Optional[Any] = None,
        compile_config: Optional[Union[CompileConfig, dict]] = None,
        freeze_config: Optional[Any] = None,
        activation_checkpoint: Optional[Any] = None,
        model_init_dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None,
        config_overrides: Optional[dict[str, Any]] = None,
        config: Optional[PretrainedConfig] = None,
        load_base_model: bool = True,
        verify_hf_weights: Optional[str] = None,
        **kwargs: Any,
    ) -> PreTrainedModel:
        """HF-compatible from_pretrained entry point.

        Unquantized models are constructed from configuration on meta, then
        the selected HF loader loads their finalized parameters once.

        Args:
            pretrained_model_name_or_path: HF checkpoint path or model identifier.
            *model_args: Positional arguments for model construction.
            config: Optional already-loaded HF config to reuse instead of reloading it.
            verify_hf_weights: Optional report directory for checking all loaded shards
                against a local HF checkpoint before the first forward. All ranks must opt in.
            **kwargs: Additional model construction and HF configuration arguments.

        Returns:
            Constructed and parallelized pretrained model.
        Following design doc 01 §6.2:
        ① resolve distributed_setup → MeshContext
        ② instantiate_infrastructure → ShardingPlanner + FSDP2Manager
        ③ AutoConfig.from_pretrained → hf_config
        ④ get_is_hf_model → custom/HF path
        ⑤ _build_model → meta + shard + load
        """
        _reject_removed_activation_options(kwargs)
        _validate_weight_check_options(verify_hf_weights, load_base_model)
        compile_config = _normalize_compile_config(compile_config, empty_dict_as_none=True)
        if distributed_setup is None:
            distributed_setup = DistributedSetup()
        mesh = distributed_setup.mesh_context
        prepared = _prepare_pretrained_build(
            distributed_setup,
            compile_config,
            pretrained_model_name_or_path,
            attn_implementation,
            torch_dtype,
            config_overrides,
            kwargs,
            force_hf,
            config=config,
        )
        sharding_planner, fsdp2_manager, hf_config, is_hf_model = prepared
        # ⑤ Build model
        model = cls._build_model(
            pretrained_model_name_or_path,
            *model_args,
            is_hf_model=is_hf_model,
            hf_config=hf_config,
            mesh=mesh,
            sharding_planner=sharding_planner,
            fsdp2_manager=fsdp2_manager,
            peft_config=peft_config,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            validate_placement=validate_placement,
            load_base_model=load_base_model,
            force_hf=force_hf,
            distributed_setup=distributed_setup,
            qat_config=qat_config,
            fp8_config=fp8_config,
            compile_config=compile_config,
            freeze_config=freeze_config,
            activation_checkpoint=activation_checkpoint,
            model_init_dtype=model_init_dtype,
            **kwargs,
        )
        if verify_hf_weights is not None:
            check_hf_weights(model, pretrained_model_name_or_path, verify_hf_weights,
                             phase="after_load_before_first_forward")
        return model

    @classmethod
    def from_config(  # pylint: disable=unused-argument
        cls,
        config: PretrainedConfig,
        *model_args: Any,
        distributed_setup: Optional[DistributedSetup] = None,
        device_mesh: Optional[Any] = None,
        peft_config: Optional[Any] = None,
        torch_dtype: Union[str, torch.dtype] = "auto",
        attn_implementation: str = "sdpa",
        validate_placement: bool = False,
        qat_config: Optional[Any] = None,
        fp8_config: Optional[Any] = None,
        compile_config: Optional[Union[CompileConfig, dict]] = None,
        freeze_config: Optional[Any] = None,
        activation_checkpoint: Optional[Any] = None,
        model_init_dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None,
        **kwargs: Any,
    ) -> PreTrainedModel:
        """Build model from PretrainedConfig (no weight loading).

        Following design doc 01 §6.1.

        No checkpoint is loaded, so the from-config random initialization path
        is preserved.

        Args:
            config: Resolved HF model configuration.
            *model_args: Positional arguments for the native model constructor.
            distributed_setup: Resolved job parallel setup.
            device_mesh: Optional existing device mesh.
            peft_config: Optional adapter configuration.
            torch_dtype: Model parameter dtype.
            attn_implementation: Native attention backend selection.
            validate_placement: Enable placement validation.
            qat_config: Optional quantization-aware training configuration.
            fp8_config: Optional FP8 configuration.
            compile_config: Optional compilation settings.
            freeze_config: Optional parameter-freezing rules.
            activation_checkpoint: Activation checkpointing policy.
            model_init_dtype: Random initialization dtype before mixed precision.
            **kwargs: Additional model or infrastructure construction arguments.

        Returns:
            Materialized model with the requested infrastructure applied.
        """
        _reject_removed_activation_options(kwargs)
        compile_config = _normalize_compile_config(compile_config, empty_dict_as_none=True)
        if distributed_setup is None:
            distributed_setup = DistributedSetup()
        mesh = distributed_setup.mesh_context

        sharding_planner, fsdp2_manager = instantiate_infrastructure(
            distributed_setup=distributed_setup,
            device=_current_device(),
            compile_config=compile_config,
        )
        is_hf_model = get_is_hf_model(config, force_hf=False)

        return cls._build_model(
            None,
            *model_args,
            is_hf_model=is_hf_model,
            hf_config=config,
            mesh=mesh,
            sharding_planner=sharding_planner,
            fsdp2_manager=fsdp2_manager,
            peft_config=peft_config,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            validate_placement=validate_placement,
            load_base_model=False,
            distributed_setup=distributed_setup,
            qat_config=qat_config,
            fp8_config=fp8_config,
            compile_config=compile_config,
            freeze_config=freeze_config,
            activation_checkpoint=activation_checkpoint,
            model_init_dtype=model_init_dtype,
            **kwargs,
        )

    @classmethod
    def _build_model(
        cls,
        pretrained_model_name_or_path,
        *model_args,
        is_hf_model,
        hf_config,
        mesh,
        sharding_planner,
        fsdp2_manager,
        peft_config,
        torch_dtype,
        attn_implementation,
        validate_placement,
        load_base_model,
        distributed_setup=None,
        qat_config=None,
        fp8_config=None,
        compile_config: Optional[CompileConfig] = None,
        freeze_config=None,
        activation_checkpoint: Optional[Any] = None,
        model_init_dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None,
        **kwargs,
    ) -> PreTrainedModel:
        """Core model building orchestration.

        Following design doc 01 §6.3:
        Step 1: Determine meta device
        Step 2: Build model (meta or real device)
        Step 3-12: apply_model_infrastructure (PEFT, QAT, ShardingPlan,
        activation checkpoint, FSDP2, load, layer compile)
        """
        _reject_removed_activation_options(kwargs)
        force_hf = bool(kwargs.pop("force_hf", False))
        # Step 1: Determine meta device (inline world-size probe: auto_models
        # must not import the trainer runtime).
        world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        quantized_init = _requires_quantized_initialization(
            hf_config, kwargs.get("quantization_config"), load_base_model=load_base_model,
        )
        defer_hf_load = load_base_model and not quantized_init
        generation_config = kwargs.pop("generation_config", None) if defer_hf_load else None
        is_meta_device = (
            world_size > 1 or not is_hf_model or defer_hf_load
        ) and not quantized_init

        model_factory, module_context = _resolve_module_construction(
            kwargs, hf_config, distributed_setup, model_init_dtype or torch_dtype, compile_config,
        )
        init_ctx = _model_init_context(is_meta_device)

        # Step 2: Config-first construction defers pretrained I/O until after sharding.
        init_pretrained_path = (
            pretrained_model_name_or_path if load_base_model and not defer_hf_load else None
        )
        init_kwargs = _model_init_kwargs(
            dict(kwargs),
            load_base_model=init_pretrained_path is not None,
        )
        with init_ctx, _family_model_config_scope(module_context.get("module_configs", ())):
            if model_factory is not None:
                if model_args:
                    raise ValueError("model_factory uses config and context, not additional positional model arguments")
                if quantized_init:
                    raise ValueError("model_factory requires config-first floating-point initialization")
                model = construct_family_model(model_factory, hf_config, context=module_context)
            else:
                _, model = _init_model(
                    cls, init_pretrained_path, hf_config, attn_implementation,
                    torch_dtype, is_hf_model, *model_args, **init_kwargs,
                )
                attach_build_context(model, module_context)
                # Stock HF model under force_hf must not inherit the family's module-owned layouts.
                model._hp_force_hf = force_hf  # pylint: disable=protected-access

        _apply_deferred_generation_config(
            model, pretrained_model_name_or_path, hf_config, generation_config, defer_hf_load, kwargs,
        )

        # Step 3-12: Apply infrastructure
        model = apply_model_infrastructure(
            model,
            mesh=mesh,
            sharding_planner=sharding_planner,
            fsdp2_manager=fsdp2_manager,
            peft_config=peft_config,
            qat_config=qat_config,
            fp8_config=fp8_config,
            freeze_config=freeze_config,
            compile_config=compile_config,
            is_meta_device=is_meta_device,
            is_hf_model=is_hf_model,
            device=_current_device(),
            load_base_model=load_base_model,
            pretrained_path=pretrained_model_name_or_path,
            validate_placement=validate_placement,
            distributed_setup=distributed_setup,
            activation_checkpoint=activation_checkpoint,
            model_init_dtype=model_init_dtype,
        )

        model.train()
        return model


class HyperAutoModelForCausalLM(_BaseHyperAutoModelClass, AutoModelForCausalLM):
    """Hyper-Parallel CausalLM — equivalent to AutoModelForCausalLM.

    Following design doc 01 §6.1.
    """


class HyperAutoModelForImageTextToText(_BaseHyperAutoModelClass, AutoModelForImageTextToText):
    """Hyper-Parallel VLM — equivalent to AutoModelForImageTextToText."""


class HyperAutoModelForSequenceClassification(_BaseHyperAutoModelClass, AutoModelForSequenceClassification):
    """Hyper-Parallel SequenceClassification."""


def _resolve_dit_provider(provider: Any = None, model_type: Optional[str] = None) -> Any:
    """Resolve a DiT provider from an explicit path or model-family spec."""
    if provider is None:
        if not model_type:
            raise ValueError("DiT AutoModel requires model_type or model_provider")
        adapter_spec = get_model_adapter(model_type)
        if adapter_spec is None or adapter_spec.dit is None:
            raise ValueError(f"No DiT provider registered for model_type={model_type!r}")
        return adapter_spec.dit()
    if isinstance(provider, str):
        parts = provider.split(".")
        for split_at in range(len(parts), 0, -1):
            try:
                value = importlib.import_module(".".join(parts[:split_at]))
            except ModuleNotFoundError as exc:
                if exc.name == ".".join(parts[:split_at]) or ".".join(parts[:split_at]).startswith(f"{exc.name}."):
                    continue
                raise
            for attribute in parts[split_at:]:
                value = getattr(value, attribute)
            return value
        raise ImportError(f"Unable to import DiT model provider {provider!r}")
    return provider


resolve_dit_provider = _resolve_dit_provider


class HyperAutoModelForDiT(_BaseHyperAutoModelClass):
    """Generic AutoModel facade for Diffusers-style DiT families.

    A family-specific provider owns config/checkpoint format and model class;
    this facade owns only the shared HyperParallel build lifecycle.
    """

    @classmethod
    def from_pretrained(  # pylint: disable=arguments-differ
        cls,
        pretrained_model_name_or_path: Optional[str] = None,
        *,
        model_provider: Any = None,
        model_type: Optional[str] = None,
        distributed_setup: Optional[DistributedSetup] = None,
        peft_config: Optional[Any] = None,
        torch_dtype: Union[str, torch.dtype] = "bfloat16",
        attn_implementation: str = "sdpa",
        activation_checkpoint: Optional[Any] = None,
        compile_config: Optional[Union[CompileConfig, dict]] = None,
        model_init_dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None,
        validate_placement: bool = False,
        transformer_subfolder: Optional[str] = "transformer",
        config_path: Optional[str] = None,
        task: str = "t2v",
        **kwargs: Any,
    ) -> torch.nn.Module:
        """Resolve a provider and run the common DiT construction pipeline."""
        _reject_removed_activation_options(kwargs)
        compile_config = _normalize_compile_config(compile_config, empty_dict_as_none=True)
        provider = _resolve_dit_provider(model_provider, model_type)
        if distributed_setup is None:
            raise ValueError("DiT AutoModel requires distributed_setup from BaseTrainer")
        prepare = getattr(provider, "prepare", None)
        if callable(prepare):
            prepare(distributed_setup, peft_config=peft_config, **kwargs)
        config, checkpoint_path = provider.resolve_pretrained(
            pretrained_model_name_or_path,
            transformer_subfolder=transformer_subfolder,
            config_path=config_path,
            task=task,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            **kwargs,
        )
        planner, fsdp = instantiate_infrastructure(
            distributed_setup=distributed_setup, device=_current_device()
        )
        world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        is_meta_device = checkpoint_path is not None or world_size > 1
        from contextlib import nullcontext  # pylint: disable=import-outside-toplevel
        from transformers.modeling_utils import ContextManagers  # pylint: disable=import-outside-toplevel
        try:
            from transformers.modeling_utils import no_init_weights  # pylint: disable=import-outside-toplevel
        except ImportError:
            from transformers.initialization import no_init_weights  # pylint: disable=import-outside-toplevel
        from hyper_parallel import init_empty_weights  # pylint: disable=import-outside-toplevel
        init_ctx = ContextManagers([no_init_weights(), init_empty_weights()]) if is_meta_device else nullcontext()
        with init_ctx:
            if checkpoint_path is not None:
                model = provider.build_model(config)
            else:
                build_from_config = getattr(provider, "build_from_config", provider.build_model)
                model = build_from_config(config)
        model = apply_model_infrastructure(
            model,
            mesh=distributed_setup.mesh_context,
            sharding_planner=planner,
            fsdp2_manager=fsdp,
            peft_config=peft_config,
            compile_config=compile_config,
            is_meta_device=is_meta_device,
            is_hf_model=True,
            device=_current_device(),
            load_base_model=checkpoint_path is not None,
            pretrained_path=checkpoint_path,
            validate_placement=validate_placement,
            distributed_setup=distributed_setup,
            activation_checkpoint=activation_checkpoint,
            model_init_dtype=model_init_dtype,
        )
        model.train()
        return model

    @classmethod
    def from_config(  # pylint: disable=arguments-differ
        cls,
        config: Any,
        *,
        model_provider: Any = None,
        model_type: Optional[str] = None,
        distributed_setup: Optional[DistributedSetup] = None,
        peft_config: Optional[Any] = None,
        compile_config: Optional[Union[CompileConfig, dict]] = None,
        activation_checkpoint: Optional[Any] = None,
        model_init_dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None,
        validate_placement: bool = False,
        **kwargs: Any,
    ) -> torch.nn.Module:
        """Build a DiT model from a provider-owned config."""
        _reject_removed_activation_options(kwargs)
        compile_config = _normalize_compile_config(compile_config, empty_dict_as_none=True)
        provider = _resolve_dit_provider(model_provider, model_type)
        if distributed_setup is None:
            raise ValueError("DiT AutoModel requires distributed_setup from BaseTrainer")
        prepare = getattr(provider, "prepare", None)
        if callable(prepare):
            prepare(distributed_setup, peft_config=peft_config, **kwargs)
        planner, fsdp = instantiate_infrastructure(
            distributed_setup=distributed_setup, device=_current_device()
        )
        is_meta_device = (
            torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        ) > 1
        from contextlib import nullcontext  # pylint: disable=import-outside-toplevel
        from transformers.modeling_utils import ContextManagers  # pylint: disable=import-outside-toplevel
        try:
            from transformers.modeling_utils import no_init_weights  # pylint: disable=import-outside-toplevel
        except ImportError:
            from transformers.initialization import no_init_weights  # pylint: disable=import-outside-toplevel
        from hyper_parallel import init_empty_weights  # pylint: disable=import-outside-toplevel
        init_ctx = ContextManagers([no_init_weights(), init_empty_weights()]) if is_meta_device else nullcontext()
        with init_ctx:
            build_from_config = getattr(provider, "build_from_config", provider.build_model)
            model = build_from_config(config, **kwargs)
        model = apply_model_infrastructure(
            model,
            mesh=distributed_setup.mesh_context,
            sharding_planner=planner,
            fsdp2_manager=fsdp,
            peft_config=peft_config,
            compile_config=compile_config,
            is_meta_device=is_meta_device,
            is_hf_model=True,
            device=_current_device(),
            load_base_model=False,
            validate_placement=validate_placement,
            distributed_setup=distributed_setup,
            activation_checkpoint=activation_checkpoint,
            model_init_dtype=model_init_dtype,
        )
        model.train()
        return model


class HyperAutoModelForMultimodalLM(_BaseHyperAutoModelClass, AutoModelForMultimodalLM):
    """Hyper-Parallel multimodal LM — equivalent to AutoModelForMultimodalLM.

    Covers architectures registered in Transformers' multimodal-LM mapping that
    the image-text-to-text / causal-LM auto classes do not cover (e.g.
    ``*OmniMoeForConditionalGeneration`` thinker/talker wrappers).
    The HF-native path (``force_hf=True``) loads the stock Transformers model.

    Some ``*ForConditionalGeneration`` wrappers in this class are
    generation-only: they expose ``generate`` but no training ``forward`` —
    the trainable module is the ``thinker`` submodule, which computes the LM
    loss from ``labels``. When audio output is disabled the talker/code2wav
    are not built, so the wrapper holds only the thinker. The owning family
    adapter applies any required stock-modeling fixes (delegating
    ``forward``, packed audio, patch-embed Linear, deepstack masks) through
    its registered ``stock_model_patches`` provider.
    """

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> PreTrainedModel:
        """Apply family stock-model patches, then load via the shared path.

        The patch set is family-scoped and idempotent; families without a
        patch module are untouched (the import is guarded on the model type
        resolving to a registered family).
        """
        _apply_family_model_patches(*args, **kwargs)
        return super().from_pretrained(*args, **kwargs)


def _apply_family_model_patches(*args: Any, **kwargs: Any) -> None:
    """Run the target family's stock-model patch set, when one exists.

    Resolves the family from the ``from_pretrained`` source (the HF
    checkpoint id or config) through the model registry; a family that
    registers no ``stock_model_patches`` provider (the default for every
    family) is a no-op. This keeps the shared auto-model free of per-family
    knowledge: the registry, not this module, decides what runs.

    The source may arrive positionally or as the
    ``pretrained_model_name_or_path`` keyword — config-driven trainers
    (Hydra ``_target_: ...from_pretrained``) build the call from a mapping.
    """
    source = args[0] if args else kwargs.get("pretrained_model_name_or_path")
    if source is None:
        return
    model_type = _resolve_model_type_hint(source)
    if model_type is None:
        return
    adapter = get_model_adapter(model_type)
    if adapter is None:
        return
    patches = getattr(adapter, "stock_model_patches", None)
    if patches is None:
        return
    patches()


def _resolve_model_type_hint(source: Any) -> Optional[str]:
    """Best-effort model_type/architecture hint from a ``from_pretrained`` arg.

    A string is treated as a checkpoint path: its ``config.json`` (when
    readable) provides ``model_type``/``architectures``; the directory name
    is the fallback hint. An HF ``PretrainedConfig`` (or any object exposing
    ``model_type`` / ``architectures``) is read directly.
    """
    hints = []
    if isinstance(source, str):
        hints.append(source.rstrip("/").split("/")[-1])
        config_path = os.path.join(source, "config.json")
        try:
            with open(config_path, encoding="utf-8") as handle:
                summary = json.load(handle)
        except (OSError, ValueError):
            summary = None
        if isinstance(summary, dict):
            model_type = summary.get("model_type")
            if isinstance(model_type, str):
                hints.append(model_type)
            for architecture in summary.get("architectures") or []:
                if isinstance(architecture, str):
                    hints.append(architecture)
    else:
        config = getattr(source, "config", source)
        model_type = getattr(config, "model_type", None)
        if isinstance(model_type, str):
            hints.append(model_type)
        for architecture in getattr(config, "architectures", None) or []:
            if isinstance(architecture, str):
                hints.append(architecture)
    for hint in hints:
        if get_model_adapter(hint) is not None:
            return hint
    return None
