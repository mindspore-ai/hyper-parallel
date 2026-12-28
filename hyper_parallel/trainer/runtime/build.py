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
"""Shared model and text input factories for training and standalone prediction."""

from functools import partial
from typing import Any, Callable

from hyper_parallel.trainer.config import TrainerConfig


def model_builder(config: TrainerConfig) -> Callable:
    """Bind the recipe's model target, including its weight loader and precision policy.

        Args:
            config: Training recipe containing model construction and precision options.
    """
    return partial(
        config.model.build,
        peft_config=config.peft,
        activation_checkpoint=config.activation_checkpoint,
        compile_config=config.compile,
        model_init_dtype=config.model_init_dtype,
    )


def build_text_tokenizer(config: TrainerConfig) -> Any:
    """Build the configured tokenizer, defaulting to the model directory.

        Args:
            config: Training recipe containing tokenizer and model targets.
    """
    target = config.dataset.model_assets.tokenizer
    if target is None:
        return None
    if getattr(target, "pretrained_model_name_or_path", None):
        return target.build()
    return target.build(pretrained_model_name_or_path=config.model.pretrained_model_name_or_path)


def build_text_batch(
        config: TrainerConfig, *, mesh_context: Any, dataloader_context: Any, device: Any, tokenizer: Any,
) -> Any:
    """Construct the configured text batch runtime, including nested input adapters.

        Args:
            config: Recipe containing the batch target and dataset input settings.
            mesh_context: Model parallel layout.
            dataloader_context: Batch ownership and transport policy.
            device: Target device for batch tensors.
            tokenizer: Tokenizer providing special token IDs.
    """
    if config.dataloader is None or config.dataloader.get_batch is None:
        raise ValueError("dataloader.get_batch must define a batching runtime target")
    return config.dataloader.get_batch.build(
        mesh_context=mesh_context,
        dataloader_context=dataloader_context,
        device=device,
        tokenizer=tokenizer,
        data_config=getattr(config.dataset, "data_config", {}),
        pp_shared_data=bool(getattr(config.dataloader, "pp_shared_data", False)),
    )
