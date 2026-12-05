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
"""HF config resolution (01 §5; 05 stage-5 item 4).

HF config parsing and model-family discovery must not share one registry:
the family registry lives in ``models/registry.py`` (M1, adjust doc §7.2),
while this module owns the HF-side config helpers that decide between the
HF native implementation and a Hyper-Parallel custom implementation.
"""

__all__ = [
    "get_hf_config",
    "get_hf_generation_config",
    "get_is_hf_model",
]

from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

from transformers import AutoConfig, GenerationConfig, PretrainedConfig
from transformers.utils import GENERATION_CONFIG_NAME, cached_file

from hyper_parallel.models.registry import (
    _resolve_custom_model_cls,
    get_model_adapter,
)


def get_is_hf_model(config: PretrainedConfig, force_hf: bool = False) -> bool:
    """Determine whether to use HF native implementation.

    Returns:
        True: Use HF native AutoModel.from_pretrained()
        False: Use Hyper-Parallel custom implementation
    """
    if force_hf:
        return True
    architectures = getattr(config, "architectures", []) or []
    arch_name = architectures[0] if architectures else ""
    # Family registration is intentionally lazy. Model construction is the
    # first operation that requires the concrete implementation, so discover
    # the adapter here before consulting its custom-model registration.
    identities = (getattr(config, "model_type", ""), arch_name)
    for identity in identities:
        if identity and get_model_adapter(identity) is not None:
            break
    return _resolve_custom_model_cls(arch_name) is None


def get_hf_config(
    path: str,
    attn_implementation: str = "sdpa",
    torch_dtype: Any = "auto",
    **kwargs: Any,
) -> PretrainedConfig:
    """Wrap AutoConfig.from_pretrained with unified attn_implementation/dtype injection.

    Following design doc 01 §5.1.
    """
    config_kwargs = dict(kwargs)
    config_kwargs.setdefault("attn_implementation", attn_implementation)
    if torch_dtype != "auto":
        # `dtype` is the name Transformers >= 5 uses for this argument; passing
        # `torch_dtype` here still works but logs a deprecation warning on every
        # load.
        config_kwargs.setdefault("dtype", torch_dtype)
    return AutoConfig.from_pretrained(path, **config_kwargs)


def get_hf_generation_config(
    path: str,
    generation_config: Optional[GenerationConfig] = None,
    **kwargs: Any,
) -> Optional[GenerationConfig]:
    """Load optional pretrained generation defaults without reading model weights.

    Args:
        path: Model repository or local directory containing generation_config.json.
        generation_config: Explicit HF configuration, copied without accessing the repository.
        **kwargs: HF download settings; model-constructor arguments are ignored.

    Returns:
        Independent generation configuration, or None when the optional file is absent.

    Raises:
        ValueError: The explicit configuration has an unsupported type.
        OSError: The existing configuration cannot be accessed or parsed.
    """
    if generation_config is not None:
        if not isinstance(generation_config, GenerationConfig):
            raise ValueError("generation_config must be a transformers.GenerationConfig")
        return deepcopy(generation_config)
    download_fields = (
        "cache_dir", "force_download", "local_files_only", "token", "revision",
        "subfolder", "proxies", "_commit_hash",
    )
    download_kwargs = {name: kwargs[name] for name in download_fields if name in kwargs}
    if "token" not in download_kwargs and "use_auth_token" in kwargs:
        download_kwargs["token"] = kwargs["use_auth_token"]
    resolved_file = cached_file(
        path, GENERATION_CONFIG_NAME, _raise_exceptions_for_missing_entries=False, **download_kwargs,
    )
    if resolved_file is None:
        return None
    resolved_path = Path(resolved_file)
    return GenerationConfig.from_pretrained(
        resolved_path.parent, config_file_name=resolved_path.name, local_files_only=True,
    )
