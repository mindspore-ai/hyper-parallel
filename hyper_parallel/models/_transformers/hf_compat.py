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

from transformers import PretrainedConfig, PreTrainedModel

from hyper_parallel.models._transformers.auto_model import HyperAutoModelForCausalLM


def _constructor_options(kwargs: dict) -> None:
    """Normalize dtype while retaining Hyper's existing device selection."""
    dtype = kwargs.pop("dtype", None)
    if dtype is not None:
        kwargs["torch_dtype"] = dtype
    if kwargs.pop("device_map", None) is not None:
        raise NotImplementedError("device_map overrides are unsupported; placement follows Hyper's distributed setup")


class AutoModelForCausalLM(HyperAutoModelForCausalLM):
    """HF-shaped model names with Hyper-owned device selection and adapters.

    Native adapter injection precedes parallel wrapping in Hyper construction.
    The Hyper-prefixed facade retains its original defaults.
    """

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, *model_args: Any, **kwargs: Any) -> PreTrainedModel:
        """Build through Hyper, return eval mode, and retain its device selection.

        Args:
            pretrained_model_name_or_path: HF model identifier or local checkpoint.
            *model_args: Native model construction arguments.
            **kwargs: HF loading controls and supported Hyper construction options.

        Returns:
            Materialized model with native adapters injected before configured sharding.
        """
        _constructor_options(kwargs)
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
        _constructor_options(kwargs)
        return super().from_config(config, **kwargs)
