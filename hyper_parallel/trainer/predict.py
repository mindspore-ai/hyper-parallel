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
"""Build a standalone text Predictor from a resolved training recipe."""

from __future__ import annotations

import inspect
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch

from hyper_parallel.components.ops import ops
from hyper_parallel.components.optim.quantized_parameters import refresh_quantized_parameters
from hyper_parallel.data.parallel import DataLoaderParallelContext
from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.infer import GenerationConfig
from hyper_parallel.infer.predict import Predictor
from hyper_parallel.infer.predict.batching import EncodedRequest
from hyper_parallel.models._transformers.model_builder import validate_model_init_dtype
from hyper_parallel.models.build_options import get_device_type, get_torch_device
from hyper_parallel.trainer.callbacks.checkpoint_callback import build_recipe_checkpointer, resolve_checkpoint_path
from hyper_parallel.trainer.config import TrainerConfig, normalize_distributed_setup_overrides
from hyper_parallel.trainer.runtime.build import build_text_batch, build_text_tokenizer, model_builder


def _placement(device: torch.device) -> AbstractContextManager:
    """Select the accelerator used by the training loader and its forward kernels."""
    return nullcontext() if device.type == "cpu" else get_torch_device().device(device)


class _RecipePredictor(Predictor):
    """Generate complete prefixes with the model and input builder created from one recipe."""

    _full_prefix = True

    def __init__(
            self, *args: Any, backends: dict[str, str], batch_runtime: Any,
            **kwargs: Any,
    ) -> None:
        """Bind the configured model, batch runtime and operator choices."""
        super().__init__(*args, **kwargs)
        self._backends = dict(backends)
        self.get_batch = batch_runtime
        if kwargs.get("generation_config") is None or self.generation_config.use_cache is None:
            self.generation_config.use_cache = False

    def _generation_inputs(self, batch: list[EncodedRequest], config: GenerationConfig) -> dict[str, Any]:
        """Pass equal-length logical rows to the recipe's prefix builder."""
        return {
            "input_ids": torch.tensor([item.token_ids for item in batch], device=self.device, dtype=torch.long),
            "prepare_inputs": self.get_batch.build_prediction_inputs,
        }

    def predict(self, inputs: str | dict | list[str | dict], **generation_kwargs: Any) -> list[dict[str, Any]]:
        """Apply the same operator choices during prediction as during model construction.

        Args:
            inputs: Text prompts or message requests in the usual Predictor format.
            **generation_kwargs: Per-call generation options, with caching disabled.

        Returns:
            Completions in request order.
        """
        with ops.use_backends(self._backends), _placement(self.device):
            return super().predict(inputs, **generation_kwargs)


def _build_model(config: TrainerConfig, setup: DistributedSetup) -> torch.nn.Module:
    """Use the training target's base weights and optionally restore a complete DCP model."""
    checkpoint = config.checkpoint
    if checkpoint.restore_from is None:
        load_base = inspect.signature(config.model.callable).parameters.get("load_base_model")
        default = load_base.default if load_base is not None else True
        if getattr(config.model, "load_base_model", default) is False:
            raise ValueError("Prediction requires model.load_base_model=True or checkpoint.restore_from")
        return model_builder(config)(distributed_setup=setup)

    if checkpoint.is_peft or checkpoint.partial_load_mode in {"model", "all"}:
        raise ValueError("Prediction requires a complete model checkpoint")
    reader = build_recipe_checkpointer(checkpoint)
    path = resolve_checkpoint_path(reader, checkpoint.restore_from, checkpoint.checkpoint_dir)
    model = model_builder(config)(distributed_setup=setup)
    payload = {"model": model.state_dict()}
    reader.load(path, payload)
    model.load_state_dict(payload["model"], strict=True)
    validate_model_init_dtype(model, config.model_init_dtype)
    refresh_quantized_parameters(model)
    return model


def build_predictor(
        config: TrainerConfig, *, device: torch.device | str | None = None, tokenizer: Any = None,
        **predictor_kwargs: Any,
) -> Predictor:
    """Build one full text model without initializing a trainer, dataset or optimizer.

    Args:
        config: Resolved training recipe with single-device compatible model options.
            The model target loads its base weights. When checkpoint.restore_from
            is set, the training checkpointer restores model weights only.
        device: Model and input device. Defaults to the current training device.
        tokenizer: Optional existing tokenizer, otherwise use the training target.
        **predictor_kwargs: Predictor settings such as batch_size and bucket_by_length.

    Returns:
        A predictor using the recipe's batch runtime and complete-prefix generation.
    """
    if tokenizer is None:
        if config.dataset is None or config.dataset.model_assets.tokenizer is None:
            raise ValueError("Prediction requires a tokenizer or dataset.model_assets.tokenizer")
        tokenizer = build_text_tokenizer(config)
    backend = get_device_type()
    device = torch.device(device or backend)
    if device.type not in {backend, "cpu"}:
        raise ValueError(f"The training model loader uses the {backend} backend")
    if device.type != "cpu" and device.index is None:
        device = torch.device(backend, get_torch_device().current_device())
    setup = DistributedSetup.from_config(config, MeshContext(), strategy_enabled=False)
    normalize_distributed_setup_overrides(setup, config)
    get_batch = build_text_batch(
        config, mesh_context=setup.mesh_context, dataloader_context=DataLoaderParallelContext(),
        device=device, tokenizer=tokenizer,
    )
    with ops.use_backends(config.ops), _placement(device):
        if not callable(getattr(get_batch, "build_prediction_inputs", None)):
            raise TypeError("dataloader.get_batch must provide build_prediction_inputs(input_ids)")
        model = _build_model(config, setup)
        if next(model.parameters()).device != device:
            model.to(device)
    return _RecipePredictor(
        model.eval(), tokenizer, backends=config.ops, batch_runtime=get_batch, device=device,
        **predictor_kwargs,
    )
