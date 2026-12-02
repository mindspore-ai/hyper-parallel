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
"""HF-shaped model entry for Hyper-owned native adapter workflows."""

from typing import Any

import torch
from transformers import PretrainedConfig, PreTrainedModel

from hyper_parallel.models._transformers.auto_model import HyperAutoModelForCausalLM
from hyper_parallel.models._transformers.device_scope import construction_device
from hyper_parallel.models.build_options import get_device_id, get_device_type


def _constructor_options(kwargs: dict) -> torch.device:
    """Consume HF placement/dtype controls before invoking the Hyper builder."""
    dtype = kwargs.pop("dtype", None)
    if dtype is not None:
        kwargs["torch_dtype"] = dtype
    mapping = kwargs.pop("device_map", None)
    if isinstance(mapping, dict):
        if set(mapping) != {""}:
            raise NotImplementedError("This model entry supports a single-device device_map only")
        mapping = mapping[""]
    if mapping is None:
        setup = kwargs.get("distributed_setup")
        context = getattr(setup, "mesh_context", None)
        mesh = getattr(context, "device_mesh", None)
        device_type = getattr(mesh, "device_type", "cpu")
        if device_type != "cpu":
            return torch.device(device_type, get_device_id())
        return torch.device("cpu")
    if isinstance(mapping, int):
        return torch.device(get_device_type(), mapping)
    if mapping in ("auto", "balanced", "balanced_low_0", "sequential"):
        raise NotImplementedError("Automatic device_map inference dispatch is not supported by this training entry")
    return torch.device(mapping)


class AutoModelForCausalLM(HyperAutoModelForCausalLM):
    """Hyper model construction with HF defaults and Hyper-owned adapter construction.

    Native adapter injection precedes parallel wrapping in Hyper construction.
    The Hyper-prefixed facade retains its original defaults.
    """

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, *model_args: Any, **kwargs: Any) -> PreTrainedModel:
        """Build through Hyper, default to CPU/eval, and keep adapter construction inside Hyper.

        Args:
            pretrained_model_name_or_path: HF model identifier or local checkpoint.
            *model_args: Native model construction arguments.
            **kwargs: HF loading controls and supported Hyper construction options.

        Returns:
            Materialized model with native adapters injected before configured sharding.
        """
        device = _constructor_options(kwargs)
        with construction_device(device):
            model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        return model.eval()

    @classmethod
    def from_config(cls, config: PretrainedConfig, **kwargs: Any) -> PreTrainedModel:
        """Build a training-mode model with the same config-only entry as HF.

        Args:
            config: Native Transformers model configuration.
            **kwargs: Construction controls, including dtype.

        Returns:
            Materialized model with native adapters injected before configured sharding.
        """
        device = _constructor_options(kwargs)
        with construction_device(device):
            return super().from_config(config, **kwargs)
