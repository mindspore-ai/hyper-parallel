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
from dataclasses import replace
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel import DTensor
from hyper_parallel.components.checkpoint.load_groups import target_layout
from hyper_parallel.components.ops import ops
from hyper_parallel.components.optim.quantized_parameters import refresh_quantized_parameters
from hyper_parallel.data.parallel import create_dataloader_parallel_context
from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.infer import GenerationConfig
from hyper_parallel.infer.parallel import PredictionParallel
from hyper_parallel.infer.predict import Predictor
from hyper_parallel.infer.predict.batching import EncodedRequest
from hyper_parallel.models._transformers.model_builder import validate_model_init_dtype
from hyper_parallel.models.build_options import get_device_type, get_torch_device
from hyper_parallel.trainer.callbacks.checkpoint_callback import build_recipe_checkpointer, resolve_checkpoint_path
from hyper_parallel.trainer.config import TrainerConfig, normalize_distributed_setup_overrides
from hyper_parallel.trainer.runtime.build import build_text_batch, build_text_tokenizer, model_builder
from hyper_parallel.trainer.runtime.distributed import create_distributed_setup_from_config


def _placement(device: torch.device) -> AbstractContextManager:
    """Select the accelerator used by the training loader and its forward kernels."""
    return nullcontext() if device.type == "cpu" else get_torch_device().device(device)


class _RecipePredictor(Predictor):
    """Generate complete prefixes with the model and input builder created from one recipe."""

    _full_prefix = True

    def __init__(
            self, *args: Any, backends: dict[str, str], batch_runtime: Any,
            parallel: PredictionParallel | None,
            **kwargs: Any,
    ) -> None:
        """Bind the configured model, batch runtime and operator choices."""
        super().__init__(*args, **kwargs)
        self._backends = dict(backends)
        self.get_batch = batch_runtime
        if kwargs.get("generation_config") is None or self.generation_config.use_cache is None:
            self.generation_config.use_cache = False
        self._alignment = getattr(batch_runtime, "prediction_alignment", 1)
        self.parallel = parallel

    def _plan(
            self, inputs: str | dict | list[str | dict], generation_kwargs: dict[str, Any],
    ) -> tuple[list[list[EncodedRequest]], list[GenerationConfig]]:
        """Check the complete plan within each replica before entering the first forward."""
        try:
            batches, configs = super()._plan(inputs, generation_kwargs)
        except Exception:
            if self.parallel is not None:
                self.parallel.check_plan(None, self.device)
            raise
        if self.parallel is not None:
            plan = [
                ([(item.request.input_id, item.request.ordinal, item.token_ids) for item in batch],
                 replace(config, rng=None))
                for batch, config in zip(batches, configs)
            ]
            self.parallel.check_plan(plan, self.device)
        return batches, configs

    def _generation_inputs(self, batch: list[EncodedRequest], config: GenerationConfig) -> dict[str, Any]:
        """Pass equal-length logical rows to the recipe's prefix builder."""
        return {
            "input_ids": torch.tensor([item.token_ids for item in batch], device=self.device, dtype=torch.long),
            "prepare_inputs": self.get_batch.build_prediction_inputs,
            "prediction_parallel": self.parallel,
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
    state = model.state_dict()
    # Detached state_dict tensors lose the planner's source layout. Give DCP
    # the same storage with global coordinates, then restore plain local weights.
    views = dict(state)
    for name, parameter in model.named_parameters(remove_duplicate=False):
        layout = target_layout(parameter)
        if name in state and layout is not None and not isinstance(state[name], DTensor):
            views[name] = DTensor.from_local_with_layout(state[name], layout)
    reader.load(path, {"model": views})
    model.load_state_dict(state, strict=True)
    validate_model_init_dtype(model, config.model_init_dtype)
    refresh_quantized_parameters(model)
    return model


def _replica_for_recipe(mesh: MeshContext, batch: Any, model: torch.nn.Module) -> PredictionParallel | None:
    """Check the recipe's input partition against its model mesh before sampling."""
    if max(mesh.tp_size, mesh.cp_size, mesh.ep_size, mesh.vp_size) == 1:
        return None
    context = getattr(batch, "parallel_context", None)
    if context is None or (
            context.cp_world_size, context.tp_world_size, context.cp_rank, context.tp_rank
    ) != (mesh.cp_size, mesh.tp_size, mesh.cp_rank, mesh.tp_rank):
        raise ValueError("The configured batch runtime must match the prediction mesh")
    vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)
    return PredictionParallel(mesh, vocab_size)


def build_predictor(
        config: TrainerConfig, *, device: torch.device | str | None = None, tokenizer: Any = None,
        parallel: bool = False, **predictor_kwargs: Any,
) -> Predictor:
    """Build a text model without initializing a trainer, dataset or optimizer.

    Args:
        config: Resolved training recipe with the desired model options.
            The model target loads its base weights. When checkpoint.restore_from
            is set, the training checkpointer restores model weights only.
        device: Model and input device. Defaults to the current training device.
        tokenizer: Optional existing tokenizer, otherwise use the training target.
        parallel: Build the configured mesh in an initialized process group.
            All ranks in a model replica must call predict with the same requests.
            The caller owns process group initialization and teardown.
        **predictor_kwargs: Predictor settings such as batch_size and bucket_by_length.

    Returns:
        A predictor using the recipe's batch runtime and complete-prefix generation.
    """
    if parallel and not dist.is_initialized():
        raise ValueError("parallel=True requires an initialized process group")
    if parallel and config.accelerator.pp_size > 1:
        raise ValueError("Parallel prediction requires pp_size=1")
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
    with ops.use_backends(config.ops), _placement(device):
        mesh = create_distributed_setup_from_config(config).mesh_context if parallel else MeshContext()
        setup = DistributedSetup.from_config(config, mesh, strategy_enabled=False)
        normalize_distributed_setup_overrides(setup, config)
        get_batch = build_text_batch(
            config, mesh_context=mesh, dataloader_context=create_dataloader_parallel_context(mesh, tp_source_rank=None),
            device=device, tokenizer=tokenizer,
        )
        if not callable(getattr(get_batch, "build_prediction_inputs", None)):
            raise TypeError("dataloader.get_batch must provide build_prediction_inputs(input_ids)")
        model = _build_model(config, setup)
        if next(model.parameters()).device != device:
            model.to(device)
    return _RecipePredictor(
        model.eval(), tokenizer, backends=config.ops, batch_runtime=get_batch, device=device,
        parallel=_replica_for_recipe(mesh, get_batch, model), **predictor_kwargs,
    )
