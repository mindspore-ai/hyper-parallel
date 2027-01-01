# Copyright 2025-2026 Bytedance Ltd. and/or its affiliates
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Base Trainer class for distributed training.

This module provides the BaseTrainer class which serves as the foundation
for all trainer implementations. Subclasses can override specific methods
to customize training behavior.

Features:
    - Callback system for extensible training hooks
    - Distributed training support
    - Gradient accumulation
    - Checkpointing
"""

from __future__ import annotations

import json
import logging
import os
import sys
from abc import ABC
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import replace
from functools import partial, wraps
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.stateful import Stateful
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import Dataset
from transformers import PretrainedConfig, PreTrainedModel, PreTrainedTokenizerBase
from transformers.modeling_outputs import ModelOutput

from hyper_parallel import DTensor, HSDPModule, SkipDTensorDispatch
from hyper_parallel.trainer.runtime.timers import configure_timers, get_timers
from hyper_parallel.auto_parallel.auto_offload import OffloadSession
from hyper_parallel.core.optimizer import ReplicaDedupConfig, ShardedOptimizer
from hyper_parallel.core.optimizer.optimizer import defer_replica_planning
from hyper_parallel.core.tensor_parallel import loss_parallel
from hyper_parallel.core.utils import clip_grad_norm_
from hyper_parallel.high_availability.group_registry import is_recovery_enabled
from hyper_parallel.trainer.config import (
    OptimizerSwapConfig,
    TrainerConfig,
    normalize_distributed_setup_overrides,
    save_configs,
)
from hyper_parallel.data.dataset_logging import enable_dataset_logging
from hyper_parallel.data.batching import (
    OmniPackingLoader, OmniParallelBatch, RepeatingDataLoader, RuntimeInputAdapter, TokenBatchLoader, build_dataloader,
)
from hyper_parallel.data.parallel import DataLoaderParallelContext, create_dataloader_parallel_context
from hyper_parallel.trainer.runtime.distributed import (
    all_reduce,
    get_global_rank_safe,
    get_local_rank_safe,
    get_world_size_safe,
)
from hyper_parallel.trainer.runtime.distributed import (
    create_distributed_setup_from_config,
    destroy_process_group,
    initialize_distributed,
)
from hyper_parallel.trainer.runtime.logging import setup_logging
from hyper_parallel.trainer.runtime.loss_aggregation import count_loss_token
from hyper_parallel.trainer.runtime.metrics import mean_global_loss
from hyper_parallel.core.host_affinity.host_affinity_configuration import affinity_from_env
from hyper_parallel.core.host_affinity.cpu_affinity_initialization import initialize_affinity
from hyper_parallel.components.losses.aux_loss import aux_loss_scale_context, bind_aux_loss_scale
from hyper_parallel.trainer.callbacks.moe_monitor_callback import MoEMonitorCallback
from hyper_parallel.components.ops import ops
from hyper_parallel.trainer.runtime.pipeline import TrainerPipeline
from hyper_parallel.models._transformers.loss_parallel import causal_lm_loss_parallel
from hyper_parallel.models._transformers.model_builder import _validate_optimize_dtype
from hyper_parallel.models.external_state import get_model_external_state
from hyper_parallel.models.registry import resolve_model_adapter
from hyper_parallel.components.losses.model_output import ModelOutputLoss
from hyper_parallel.core.optimizer import (
    ChainedOptimizer,
    SwapOptimizerConfig,
    swap_optimizer,
)
from hyper_parallel.components.optim.mixed_precision_optimizer import (
    Float16OptimizerWithFloat16Params,
    MixedPrecisionOptimizer,
)
from hyper_parallel.components.optim.quantized_parameters import prepare_quantized_parameters
from hyper_parallel.trainer.runtime import fsdp as fsdp_runtime
from hyper_parallel.trainer.runtime import model_integration as model_integration_runtime
from hyper_parallel.trainer.runtime.data_iterator import HyperIter
from hyper_parallel.trainer.runtime.logging import enable_third_party_logging
from hyper_parallel.trainer.runtime.memory import empty_cache, print_device_mem_info
from hyper_parallel.trainer.runtime.memory_profiler import memory_profiler
from hyper_parallel.trainer.runtime.random import enable_high_precision_for_bf16, set_seed
from hyper_parallel.trainer.runtime.device import (  # pylint: disable=syntax-error
    get_device_type,
    is_device_runtime_simulated,
    get_torch_device,
    synchronize,
)

from hyper_parallel.trainer.runtime.monitor.session import MonitorSession
from hyper_parallel.trainer.callbacks import (
    EnvironMeterCallback,
    EvaluateCallback,
    GarbageCollectionCallback,
    LoggingCallback,
    ProfilerCallback,
    StressDetectCallback,
    CheckpointerCallback,
    TrainerState,
)
from hyper_parallel.trainer.callbacks.cpu_affinity_callback import CpuAffinityCallback
from hyper_parallel.trainer.runtime.worker_recovery import (
    recovery_constructor,
    recovery_epoch_initialized,
    recovery_optimizer_update,
    recovery_train_loop,
    recovery_train_initialized,
    recovery_train_step,
)

logger = logging.getLogger(__name__)


def _uses_quantized_weights(config: TrainerConfig) -> bool:
    """Resolve persistent weight management from active configuration declarations."""
    if config.training.low_precision.enabled:
        return True
    return any(
        entry.replace is not None and entry.replace.kind == "module" and entry.when != "low_precision"
        and getattr(entry.replace.implementation, "uses_quantization", False)
        for entry in getattr(config, "plan_overrides", ())
    )

if TYPE_CHECKING:
    from hyper_parallel.compile.compiler import GraphCompiler
    from hyper_parallel.data.text.chat_template import ChatTemplate
    from hyper_parallel.data.distributed import BalancingAlgorithm, CostModel
    from hyper_parallel.data.distributed.schema import SampleMetadata


def _resolve_replica_dedup(
    config: TrainerConfig, mesh: Any, persistent_quantized_weights: bool,
) -> Optional[ReplicaDedupConfig]:
    """Decide before construction whether the optimizer can defer replica planning."""
    dedup = getattr(config.optimizer, "replica_dedup", None)
    if not isinstance(dedup, ReplicaDedupConfig) or not dedup.enabled or mesh is None:
        return None
    expert_axes = getattr(mesh.fsdp_moe_mesh, "mesh_dim_names", None) or ()
    if not (mesh.dp_replicate_size > 1 or "edp_replicate" in expert_axes or mesh.vdp_replicate_size > 1):
        return None
    builder = getattr(config.optimizer.target, "callable", None)
    if getattr(builder, "supports_replica_dedup", False) is not True:
        logger.info("Optimizer builder %s uses its native replica handling.", builder)
        return None
    if persistent_quantized_weights or config.optimizer.swap.enabled or is_recovery_enabled():
        logger.warning("Optimizer swap, quantized weights or live recovery require the original optimizer path.")
        return None
    return dedup


def _needs_optimizer_layouts(
    config: TrainerConfig, optimizer: ChainedOptimizer, sharded: bool, persistent_quantized_weights: bool,
) -> bool:
    """Identify optimizers that must wait for the graph compiler's parameter layouts."""
    if not config.compile.selects_graph_compiler():
        return False
    if persistent_quantized_weights:
        raise ValueError("Quantized weights require eager FSDP parameter management")
    return sharded or config.optimizer.fp32_main_params or any(
        getattr(leaf, "is_muon", False) for leaf in optimizer.chained_optimizers
    )


def _to_swap_optimizer_config(config: OptimizerSwapConfig) -> SwapOptimizerConfig:
    """Translate the trainer-facing swap section into the core swap config.

    Args:
        config: Resolved ``optimizer.swap`` configuration section.

    Returns:
        The backend-neutral swap configuration consumed by ``swap_optimizer``.
    """
    return SwapOptimizerConfig(
        swap_times=config.swap_times,
        state_keys=config.state_keys,
        min_numel=config.min_numel,
        # ``None`` means "leave it to the backend default", not "off": the core
        # config declares ``packed_swap: bool = True``, so pass that default
        # through rather than letting ``None`` read as a hard False.
        packed_swap=True if config.packed_swap is None else config.packed_swap,
    )


def _attach_optimizer_swap(optimizer: Any, config: OptimizerSwapConfig) -> Any:
    """Attach optimizer-state swap to the Adam, AdamW and Muon leaves of ``optimizer``.

    Every YAML optimizer target returns a ``ChainedOptimizer`` of leaf
    optimizers -- also for a single AdamW -- and the fp32 main-parameter wrapper
    keeps the same leaf containers. Wrap the concrete leaves in place so the
    outer optimizer and scheduler retain their parameter groups.

    Args:
        optimizer: Optimizer built by the configured target, optionally already
            wrapped for fp32 main parameters.
        config: Resolved ``optimizer.swap`` configuration section.

    Returns:
        The optimizer carrying swap-wrapped leaves. A leaf the swap runtime does
        not support fails here, before the first training step.
    """
    swap_config = _to_swap_optimizer_config(config)
    chained = optimizer.optimizer if isinstance(optimizer, MixedPrecisionOptimizer) else optimizer
    if not isinstance(chained, ChainedOptimizer):
        return swap_optimizer(optimizer, swap_config)

    names = list(chained.optimizers_dict)
    leaves = [swap_optimizer(chained.optimizers_dict[name], swap_config) for name in names]
    # In place: the fp32 main-parameter wrapper aliases both containers.
    chained.chained_optimizers[:] = leaves
    for name, leaf in zip(names, leaves):
        chained.optimizers_dict[name] = leaf
    return optimizer


def _add_model_extra_metrics(
    trainer: BaseTrainer, outputs: ModelOutput, loss_dict: dict[str, torch.Tensor],
) -> None:
    """Append model diagnostics without replacing the aggregated losses."""
    extra_metrics = getattr(outputs, "extra_metrics", None)
    if extra_metrics is None:
        model = getattr(trainer, "model", None)
        extra_metrics = getattr(model, "pending_extra_metrics", None)
        if extra_metrics is not None:
            model.pending_extra_metrics = None
    if extra_metrics:
        for name, value in extra_metrics.items():
            if name not in loss_dict:
                loss_dict[name] = value.detach().float()


def guard_router_step(function: Callable) -> Callable:
    """Discard router state before error recovery can retry a failed optimizer step.

    Args:
        function: Complete training step, including all microbatches and optimizers.
    """
    @wraps(function)
    def _guarded(trainer, *args, **kwargs):
        try:
            return function(trainer, *args, **kwargs)
        except BaseException:
            monitor = getattr(getattr(trainer, "base", trainer), "moe_monitor", None)
            if monitor is not None:
                monitor.abort_router_step()
            raise

    return _guarded


def _read_step_losses(rows: list[tuple[torch.Tensor, dict]]) -> tuple[float, dict]:
    """Read detached scalar outputs together, preserving Python's original summation order."""
    totals = defaultdict(float)
    loss = 0.0
    flat = [v.detach().reshape(()) for main, metrics in rows for v in (main, *metrics.values())]
    # Mixed devices and non-floating metrics need their original scalar conversion.
    if all(v.is_floating_point() and v.device == flat[0].device for v in flat):
        values = iter(torch.stack(flat).tolist())
    else:
        values = (v.item() for v in flat)
    for _, metrics in rows:
        loss += next(values)
        for name in metrics:
            totals[name] += next(values)
    return loss, totals


class BaseTrainer(Stateful, ABC):
    """
    Base trainer class for distributed model training.

    This class provides the core training infrastructure including:
    - Distributed initialization and parallelism setup
    - Model, optimizer, and scheduler initialization
    - Training step execution with gradient accumulation
    - Checkpointing and fault tolerance
    - Metrics logging

    Subclasses can override the following methods to customize behavior:
    - `_build_distributed_setup()`: Connect AutoModel DistributedSetup/MeshContext
    - `_build_model()`: Connect AutoModel from_pretrained/parallelize
    - `_build_model_assets()`: Build tokenizer/processor assets
    - `_build_data_transform()`: Build modality-specific sample transforms
    - `forward_backward_step()`: Customize forward/backward logic
    - `train_step()`: Customize training step execution
    - `train()`: Train the model

    Callback Hooks:
        The trainer calls callback methods at various stages:
        - evaluate_callback: evaluation callback
        - environ_meter_callback: shared step metrics and monitor finalization
        - checkpoint_callback: checkpointing callback
    """

    # Core configs
    config: TrainerConfig
    device: torch.device
    # Attached at runtime by the model-integration pipeline (the Omni dataset builder sets
    # ``data_transform``, the integration adapter attaches ``get_batch`` and
    # ``num_micro_batches``): bare annotations, which assign nothing, so runtime behaviour is
    # unchanged -- they exist so the type checker sees the contract this class reads.
    data_transform: Any
    get_batch: Any
    num_micro_batches: int

    # AutoModel distributed setup.
    # These objects have one owner: ``../build_options.py`` and
    # ``../components/distributed/mesh.py``. Trainer code consumes them but must
    # not create a second DeviceMesh or a VeOmni ParallelState.
    dist_info: Any
    distributed_setup: Any
    mesh_context: Any
    device_mesh: Any
    moe_mesh: Any

    # Data
    train_dataset: Dataset
    data_transform: Any
    collate_fn: Any
    get_batch: Any
    dataloader_context: DataLoaderParallelContext | None = None
    train_dataloader: Any = None
    num_micro_batches: int

    # Model
    model: PreTrainedModel = None
    model_parts: Optional[List[torch.nn.Module]] = None
    pipeline_runtime: Optional[TrainerPipeline] = None
    hsdp_model_parts: List[torch.nn.Module] = []
    fsdp_runtime_diagnostics: Optional[fsdp_runtime.FSDPRuntimeDiagnostics] = None
    model_integration: Optional[model_integration_runtime.ModelIntegrationSession] = None
    model_config: PretrainedConfig = PretrainedConfig()
    tokenizer: PreTrainedTokenizerBase = None
    processor: Any = None
    chat_template: Optional[ChatTemplate] = None
    model_assets: List[Any] = []

    # Training components
    optimizer = None
    lr_scheduler: LRScheduler = None
    loss_fn: Optional[torch.nn.Module] = None

    # Training context
    model_fwd_context: Any
    model_bwd_context: Any
    _is_last_microbatch: bool = False

    # # Runtime metrics, controlled by trace_callback
    # environ_meter: helper.EnvironMeter  # see in trace_callback.EnvironMeterCallback
    # step_env_metrics: Dict[str, Any]  # flops, tokens, etc
    # step_train_metrics: Dict[str, Any]  # loss, grad_norm, lr, etc

    # # Checkpointer
    # checkpointer: CheckpointerBase  # see in checkpoint_callback.CheckpointerCallback

    # Callback system
    state: TrainerState

    # Default seed when training.seed is omitted.
    default_seed: int = 42

    @recovery_constructor
    def __init__(self, config: TrainerConfig) -> None:
        """
        Initialize the trainer.

        Args:
            args: Global Arguments
                Should have attributes: model, data, train
                model: ModelArguments
                data: DataArguments
                train: TrainingArguments
        """

        self.config: TrainerConfig = config

        self._cpu_session = None
        try:
            self._initialize_trainer()
        except BaseException:
            if self._cpu_session is not None:
                self._cpu_session.close()
            raise

    def _initialize_trainer(self) -> None:
        """Build the trainer under the worker affinity session."""
        # General setup owns distributed initialization as its first stage.
        # ``_build_distributed_setup`` remains a reserved backend hook; the
        # trainer only defines its contract here.
        self._setup()
        timers = get_timers()
        memory_profiler.reset(
            self.config.memory,
            global_rank=self.global_rank,
            tp_rank=self.mesh.tp_rank,
            dp_rank=self.mesh.dp_rank,
        )

        # Reserved atomic model-build interface.
        #
        # Owner:
        #   - ``../_transformers/auto_model.py::HyperAutoModel*.from_pretrained``
        #   - ``../_transformers/model_builder.py`` for materialization,
        #     checkpoint loading, PEFT/quantization, and parallelize.
        #
        # Contract:
        #   - consume the ``DistributedSetup`` created above;
        #   - set ``model`` and the resolved checkpoint ``model_config``;
        #   - return a materialized, weight-loaded, already-parallelized model;
        #   - never call a second trainer-side ``build_parallelize_model``.
        self._build_model()
        self._build_loss()

        # Build trainer-owned data components after the model finalizes parameters and sharding.
        timers("data_build").start()
        self._build_model_assets()
        self._build_data_transform()
        self._build_dataset()
        self._build_collate_fn()
        self._build_dataloader()
        self._compute_train_iters()
        timers("data_build").stop()

        self._build_optimizer()
        self.model_integration.attach_optimizer(self.optimizer)
        self._build_lr_scheduler()
        self._build_training_context()
        self._init_callbacks()

    def _setup(self):
        """Initialize logging, distributed state, and the local device."""
        self.config.training.validate_gc()
        # log args
        setup_logging()
        # Reject malformed feature lists before distributed setup or any offload allocations.
        affinity = affinity_from_env(os.environ)
        if "HP_AFFINITY_CONF" in os.environ:
            logger.info("Requested host affinity cpu=%s memory_local=%s", affinity.cpu_mode, affinity.memory_local)
        if affinity.cpu_mode and get_device_type() == "npu":
            self._cpu_session = initialize_affinity(affinity.cpu_mode)
        timers = configure_timers(self.config.monitor.enabled)
        self.monitor = MonitorSession(self)

        # Initialize distributed process group
        backend = getattr(self.config.training, "backend", "nccl")
        if backend == "hccl" and self.config.training.enable_full_determinism:
            # HCCL reads this when creating communicators, before set_seed runs below.
            os.environ["HCCL_DETERMINISTIC"] = "true"
        timers("distributed_init").start()
        initialize_distributed(backend=backend)
        timers("distributed_init").stop()

        self.local_rank = get_local_rank_safe()
        self.global_rank = get_global_rank_safe()
        self.world_size = get_world_size_safe()
        if self.config.monitor.enabled and self.config.monitor.datasets.log_level:
            enable_dataset_logging(self.config.monitor.datasets.log_level)

        if self.config.training.seed is None:
            self.config.training.seed = self.default_seed

        if self.global_rank == 0:
            logger.info(
                "Trainer config:\n%s",
                json.dumps(self.config.to_dict(), indent=2),
            )

        # init distributed environment
        device_str = f"{get_device_type()}:{self.local_rank}"
        get_torch_device().set_device(device_str)
        self.device = torch.device(device_str)

        logger.info("Process rank: %s, world size: %s", self.global_rank, self.world_size)

        # Register distributed_setup; the Trainer-side desugar fills its
        # normalized plan_overrides/module_replacements (05 §15.2.6) so the
        # AutoModels build pipeline never sees raw YAML PlanOverride DTOs.
        timers("process_groups").start()
        self.distributed_setup = create_distributed_setup_from_config(self.config)
        timers("process_groups").stop()
        normalize_distributed_setup_overrides(self.distributed_setup, self.config)
        self.mesh = self.distributed_setup.mesh_context
        self.device_mesh = self.mesh.device_mesh
        self.dp_cp_mesh = self.mesh.dp_cp_mesh

        self.monitor.initialize()

        # Set random seed
        set_seed(self.config.training.seed, self.config.training.enable_full_determinism)

        # Enable high precision for bf16
        enable_high_precision_for_bf16()

        # Enable third party logging
        if self.local_rank == 0:
            enable_third_party_logging()

        # Save arguments
        if self.global_rank == 0:
            save_configs(self.config, self.config.checkpoint.checkpoint_dir)

    def _combine_pipeline_chunks(self, build: Callable) -> torch.nn.Module:
        """Build the remaining virtual stages and register the rank's training parameters."""
        local_count = self.config.pipeline.local_stage_count
        if local_count == 1 and self.config.pipeline.schedule != "mpipe":
            return self.model
        spec = resolve_model_adapter(self.model).pipeline_parallel()
        if spec.combine_chunks is None:
            raise ValueError("The model pipeline adapter must support virtual chunks for interleaved training")
        parts = [self.model]
        for index in range(1, local_count):
            setup = replace(self.distributed_setup, pipeline_chunk_index=index)
            parts.append(build(distributed_setup=setup))
        return spec.combine_chunks(tuple(parts), self.mesh.pp_mesh.get_group())

    def _build_model(self) -> None:
        """Build the model and derive Trainer-owned runtime state."""
        self.peft_config = self.config.peft
        ops.set_backends(getattr(self.config, "ops", {}))
        build = partial(
            self.config.model.build,
            peft_config=self.peft_config,
            activation_checkpoint=self.config.activation_checkpoint,
            compile_config=self.config.compile,
            # The final dtype is applied inside the atomic build (05 stage-5
            # item 5); the Trainer no longer patches it afterwards.
            model_init_dtype=self.config.model_init_dtype,
        )
        self._finalize_model_build(build)

    def _finalize_model_build(self, build: Callable) -> None:
        """Validate parameter dtypes and derive Trainer-owned model runtime state."""
        timers = get_timers()
        timers("model_build").start()
        self.model = build(distributed_setup=self.distributed_setup)
        if self.config.accelerator.pp_size > 1 and not self.config.compile.selects_graph_compiler():
            if getattr(self.model, "_hp_pipeline_partition", None) is None:
                raise ValueError("Eager Trainer PP requires a model factory that installs a pipeline partition")
            self.model = self._combine_pipeline_chunks(build)
        timers("model_build").stop()
        _validate_optimize_dtype(
            self.model,
            fp32_main_params=self.config.optimizer.fp32_main_params,
        )
        self.model_config = self.model.config
        if getattr(self, "monitor", None) is not None:
            self.monitor.bind_model()
        if self.global_rank == 0:
            logger.info(
                "Model config:\n%s",
                json.dumps(self.model.config.to_dict(), indent=2),
            )
        if self.config.accelerator.loss_parallel:
            for part in getattr(self.model, "parts", (self.model,)):
                part.loss_function = causal_lm_loss_parallel
        model_parts = getattr(self.model, "parts", None)
        self.model_parts = list(model_parts) if model_parts is not None else [self.model]
        self.hsdp_model_parts = [
            model_part
            for model_part in self.model_parts
            if isinstance(model_part, HSDPModule)
        ]
        self.model_integration = model_integration_runtime.build_model_integration_session(
            self.model,
            self.config,
            self.global_rank,
            self.mesh,
        )

        self.fsdp_runtime_diagnostics = (
            fsdp_runtime.build_fsdp_runtime_diagnostics(self.hsdp_model_parts)
            if getattr(self.config.debug, "check_fsdp_runtime", False)
            else None
        )

    def _build_loss(self) -> None:
        """Build the configured loss module or use the model-output default."""
        loss_fn = (
            self.config.loss_fn.build()
            if self.config.loss_fn is not None
            else ModelOutputLoss()
        )

        if not isinstance(loss_fn, torch.nn.Module):
            raise ValueError("config.loss_fn must build a torch.nn.Module")

        self.loss_fn = loss_fn
        # Model-integrated objectives may need to intercept the model before its
        # ordinary forward materializes an otherwise avoidable output tensor.
        loss_model_binding_hook = getattr(self.loss_fn, "bind_model", None)

        if callable(loss_model_binding_hook):
            for part in getattr(self.model, "parts", (self.model,)):
                loss_model_binding_hook(part, self.distributed_setup)

    def _build_model_assets(self) -> None:
        """Require a concrete Trainer to build modality-specific model assets."""
        raise NotImplementedError("Concrete Trainer must implement _build_model_assets")

    def _build_data_transform(self) -> None:
        """Require a concrete Trainer to build its sample transform."""
        raise NotImplementedError("Concrete Trainer must implement _build_data_transform")

    def _build_dataset(self) -> None:
        """Build and assign one Dataset or a train-validation-test tuple."""
        data_config = getattr(self.config.dataset, "data_config", {})
        self.dataloader_context = create_dataloader_parallel_context(
            self.mesh,
            data_index_cache=bool(data_config.get("data_index_cache", False)),
            shared_storage=(
                False if is_device_runtime_simulated()
                else not bool(data_config.get("no_shared_storage", False))
            ),
            tp_source_rank=(
                None
                if is_device_runtime_simulated()
                or self.config.dataloader.load_balance is not None
                else 0
            ),
        )
        dataset_result = self.config.dataset.build(
            transform=self.data_transform,
            tokenizer=self.tokenizer,
            mesh_context=self.mesh,
            training_config=self.config.training,
            sampler_type=self.config.dataloader.sampler_type,
            dataloader_context=self.dataloader_context,
        )

        if isinstance(dataset_result, tuple) and len(dataset_result) == 3:
            self.train_dataset, self.valid_dataset, self.test_dataset = dataset_result
            return

        self.train_dataset = dataset_result
        self.valid_dataset = self.test_dataset = None

    def _build_collate_fn(self) -> None:
        """Require a concrete Trainer to build its micro-batch collator."""
        raise NotImplementedError("Concrete Trainer must implement _build_collate_fn")

    def _build_dataloader(
            self,
            *,
            metadata_fn: Callable[[Any], SampleMetadata] | None = None,
            cost_model: CostModel | None = None,
            balancing_algorithm: BalancingAlgorithm | None = None,
    ) -> None:
        """Build and assign train, validation, and test dataloaders."""
        split_names = ("train", "valid", "test")
        datasets = (self.train_dataset, self.valid_dataset, self.test_dataset)
        data_config = getattr(self.config.dataset, "data_config", {})
        online_data = self._get_data_source_type() == "online"
        max_seq_len = data_config["max_seq_len"]

        if online_data and getattr(self.config.dataloader, "repeat", None) is False:
            raise ValueError(
                "Online epochs/max_steps requires dataloader.repeat=true; omit it to use the Online default"
            )

        dataloaders, batch_samplers = build_dataloader(
            self.config.dataloader,
            datasets=datasets,
            collate_fn=self.collate_fn,
            mesh_context=self.mesh,
            training_config=self.config.training,
            data_config=data_config,
            max_seq_len=max_seq_len,
            default_seed=self.default_seed,
            metadata_fn=metadata_fn,
            model_config=self.model_config,
            cost_model=cost_model,
            balancing_algorithm=balancing_algorithm,
        )

        for split_name, dataloader, batch_sampler in zip(split_names, dataloaders, batch_samplers):
            setattr(self, f"{split_name}_dataloader", dataloader)
            setattr(self, f"{split_name}_batch_sampler", batch_sampler)

        if online_data and data_config.get("repeat", True):
            if self.train_dataloader is not None:
                if isinstance(self.train_dataloader, (TokenBatchLoader, OmniPackingLoader)):
                    self.train_dataloader.repeat = True
                else:
                    self.train_dataloader = RepeatingDataLoader(self.train_dataloader)

            # The loader checkpoints the source pass and its native sampler together.
            self.train_batch_sampler = None

    def attach_model_integration_data_pipeline(self) -> None:
        """Attach the final data pipeline through one shared Trainer path."""
        self.model_integration.attach_data_pipeline(
            runtime_adapter=getattr(self.get_batch, "runtime_input_adapter", None),
            get_batch=self.get_batch,
            model_assets=tuple(self.model_assets),
        )

    # Explicit step plans define an epoch unless an unsized loader needs a fallback.
    train_steps_is_fallback = False

    def _compute_train_iters(self) -> None:
        """Normalize configured limits into total steps, steps per epoch, and epoch count."""
        self.train_steps_is_fallback = False
        source_type = self._get_data_source_type()

        if source_type == "online":
            train_iters, train_steps = self._compute_online_train_iters()
        else:
            train_iters, train_steps = self._compute_offline_train_iters()

        self.train_iters = train_iters
        self.train_steps = train_steps
        self.train_epochs = (self.train_iters + self.train_steps - 1) // self.train_steps
        logger.info("Training plan: total_steps=%s, steps_per_epoch=%s, epochs=%s",
                    self.train_iters, self.train_steps, self.train_epochs)

    def _get_data_source_type(self) -> str:
        """Resolve the required text source type or the intrinsically Online Omni runtime."""
        batch_target = self.config.dataloader.get_batch

        if batch_target is None:
            raise ValueError("dataloader.get_batch must define a batching runtime target")

        batch_factory = batch_target.callable

        if isinstance(batch_factory, type) and issubclass(batch_factory, OmniParallelBatch):
            source_type = "online"
        else:
            source_type = batch_target.source_type

        return source_type

    def _compute_online_train_iters(self) -> tuple[int, int]:
        """Convert Online epochs/max_steps into optimizer-step limits.

        Example:
            ``training: {epochs: 2, max_steps: 100}`` and
            ``dataset: {data_config: {repeat: true}}`` produce 200 total steps,
            100 steps per epoch, and therefore two epochs. Repeat defaults to true.

        Returns:
            Total optimizer steps and optimizer steps per epoch.
        """
        training = self.config.training

        if training.epochs is None or training.max_steps is None:
            raise ValueError("Online requires training.epochs and training.max_steps")

        if self.config.dataset.data_config.get("repeat", True) is not True:
            raise ValueError("Online epochs/max_steps requires dataset.data_config.repeat=true")

        train_iters = training.epochs * training.max_steps
        train_steps = training.max_steps
        return train_iters, train_steps

    def _offline_micro_batches_per_epoch(self) -> int:
        """Use the TP source's loader length, or zero for an unknown epoch size."""
        try:
            count = len(self.train_dataloader)
        except TypeError:
            count = 0

        # TP peers can receive batches without owning a loader. Share the count
        # before deriving both the optimizer-step boundary and its fallback flag.
        context = self.dataloader_context
        if context is not None and context.tp_world_size > 1 and context.tp_source_rank is not None:
            size = torch.tensor([count], dtype=torch.int64, device=self.device)
            dist.broadcast(size, group=context.tp_group, group_src=context.tp_source_rank)
            count = int(size.item())
        return count

    def _compute_offline_train_iters(self) -> tuple[int, int]:
        """Convert Offline train_iters/train_samples into optimizer-step limits.

        Example:
            ``training: {train_iters: 100, global_batch_size: 16}`` or
            ``training: {train_samples: 1600, global_batch_size: 16}`` produces
            100 total steps. With 40 loader batches and four micro-batches per
            update, each epoch provides ten steps, yielding ten epochs.

        Returns:
            Total optimizer steps and optimizer steps per epoch. Non-Online
            training entries retain their existing total-run calculation.
        """
        training = self.config.training

        if training.epochs is not None:
            raise ValueError("epochs/max_steps is only supported for online; offline uses train_iters/train_samples")

        if training.train_iters is not None and training.train_samples is not None:
            raise ValueError("configure only one of training.train_iters and training.train_samples")

        if training.train_iters is None and training.train_samples is None:
            raise ValueError("configure one of training.train_iters or training.train_samples")

        train_iters = training.train_iters

        if training.train_samples is not None:
            train_iters = training.train_samples // training.global_batch_size

        if train_iters <= 0:
            raise ValueError("training configuration must produce at least one train iteration")

        micro_batches_per_epoch = self._offline_micro_batches_per_epoch()

        if micro_batches_per_epoch:
            train_steps = micro_batches_per_epoch // self.num_micro_batches

            if train_steps <= 0:
                raise ValueError("train DataLoader must provide one complete optimizer step per epoch")

        else:
            # Preserve the legacy plan for loaders whose length is not known.
            self.train_steps_is_fallback = True
            train_steps = train_iters

        return train_iters, train_steps

    _optimizer_needs_layouts = False

    def _build_optimizer(self) -> None:
        """Build the configured optimizer with the runtime model context."""
        config: TrainerConfig = self.config
        self._optimizer_needs_layouts = False
        self._pending_optimizer_swap: Optional[OptimizerSwapConfig] = None
        monitor = getattr(self, "monitor", None)
        persistent_quantized_weights = _uses_quantized_weights(config)
        external = get_model_external_state(self.model)
        dedup = _resolve_replica_dedup(config, getattr(self, "mesh", None), persistent_quantized_weights)
        sharded = dedup is not None

        if external is not None:
            if persistent_quantized_weights:
                raise ValueError("Quantized weights require the native FSDP optimizer path")
            def wrap_dense(dense_raw: Any) -> Any:
                """Wrap dense parameters in FP32 main and optional state swap.

                Args:
                    dense_raw: Constructed dense optimizer.
                """
                if monitor is not None:
                    monitor.bind_optimizer(dense_raw)
                if sharded:
                    return ShardedOptimizer(dense_raw, dedup, config.optimizer.fp32_main_params)
                dense = (
                    Float16OptimizerWithFloat16Params(dense_raw, self.model)
                    if config.optimizer.fp32_main_params else dense_raw
                )

                if config.optimizer.swap.enabled:
                    dense = _attach_optimizer_swap(dense, config.optimizer.swap)

                return dense

            with defer_replica_planning() if sharded else nullcontext():
                self.optimizer = external.build_optimizer(config.optimizer, wrap_dense=wrap_dense)
            return

        with defer_replica_planning() if sharded else nullcontext():
            optimizer = config.optimizer.target.build(model=self.model).get_optimizer()
        if monitor is not None:
            monitor.bind_optimizer(optimizer)
        if _needs_optimizer_layouts(config, optimizer, sharded, persistent_quantized_weights):
            optimizer.defer_parameter_binding()
            self._optimizer_needs_layouts = True
        if sharded:
            self.optimizer = ShardedOptimizer(optimizer, dedup, config.optimizer.fp32_main_params)
            return
        self.optimizer = (
            Float16OptimizerWithFloat16Params(optimizer, self.model)
            if config.optimizer.fp32_main_params else optimizer
        )
        if persistent_quantized_weights:
            prepare_quantized_parameters(self.model)
        if config.optimizer.swap.enabled:
            if self._optimizer_needs_layouts:
                # Swap slots must refer to the final parameter views and any restored state.
                self._pending_optimizer_swap = config.optimizer.swap
            else:
                self.optimizer = _attach_optimizer_swap(self.optimizer, config.optimizer.swap)

    def _build_lr_scheduler(self) -> None:
        """Build the learning rate scheduler with the configured iteration budget."""
        config: TrainerConfig = self.config
        scheduler_iters = config.training.lr_scheduler_iters or self.train_iters

        if scheduler_iters <= 0:
            raise ValueError("training.lr_scheduler_iters must be positive when configured")

        lr_scheduler = config.lr_scheduler.build(
            optimizer=self.optimizer,
            train_iters=scheduler_iters,
        )
        self.lr_scheduler = lr_scheduler.get_lr_scheduler()

    def _build_training_context(self):
        """Build training context for distributed training."""
        if self.config.accelerator.loss_parallel:
            tp_mesh = self.device_mesh["tp"]
            self.model_fwd_context = partial(loss_parallel, mesh=tp_mesh)
        else:
            self.model_fwd_context = nullcontext()
        self.model_bwd_context = nullcontext()
        offload = self.config.auto_offload
        self.auto_offload_context = nullcontext()
        if offload.enable:
            self.auto_offload_context = OffloadSession(offload)
            logger.info("AutoOffload enabled: peak planner with communication masking; %s", offload)
        self.graph_compiler: Optional[GraphCompiler] = None

        # DiT owns a separate backward path. PP and compiled trainers also
        # control the backward boundary outside the eager microbatch loop.
        self._forward_loss_factor = self._configure_backward_loss_scale()

    def _configure_backward_loss_scale(self) -> float:
        """Move the manager's uniform gradient average to the eager backward scalar."""
        if (self.loss_fn is None or self.mesh.pp_size != 1 or self.config.compile.enabled
                or not isinstance(self.model, HSDPModule)):
            return 1.0
        mesh = self.mesh
        replicas = mesh.dp_size * mesh.cp_size * (1 if mesh.loss_parallel else mesh.tp_size)
        external = get_model_external_state(self.model)
        if replicas <= 1 or (external is not None and getattr(external, "loss_replica_divisor", None) != replicas):
            return 1.0
        units = [module for module in self.model.modules() if isinstance(module, HSDPModule)]
        # A hand-wrapped unit or a custom reduction setting vetoes the entire migration.
        if any(getattr(unit, "_hp_fsdp_loss_divisor", None) != replicas for unit in units):
            return 1.0
        for unit in units:
            unit.set_reduce_op_type("sum", recurse=False)
            unit.set_gradient_scaling_factor(None)
            # Both public setters invalidate the contract. This pair preserves the global mean.
            unit._hp_fsdp_loss_divisor = replicas  # pylint: disable=protected-access
        return 1.0 / replicas

    def _build_graph_compiler(self) -> None:
        """Build the optional joint-graph compiler for this trainer runtime."""

        if not self.config.compile.selects_graph_compiler():
            return
        # Keep eager trainers independent of the graph compiler and its pass import tree.
        from hyper_parallel.compile.compiler import GraphCompiler  # pylint: disable=C0415

        self.graph_compiler = GraphCompiler(
            model=self.model,
            train_fn=self._graph_train_fn,
            trainer_config=self.config,
            device=self.device,
            mesh_context=self.mesh,
            source_shard_info=getattr(self.model, "_source_shard_info", None),
        )
        batch_runtime = getattr(self, "get_batch", None)
        runtime_adapter = getattr(batch_runtime, "runtime_input_adapter", None)
        if isinstance(runtime_adapter, RuntimeInputAdapter):
            runtime_adapter.configure_graph_inputs(self.config.compile, model=self.model, batch_runtime=batch_runtime)

        # PpPass removes foreign-stage modules from the live model. Align the
        # pre-compile optimizer before any update or checkpoint save so its
        # parameter groups only name parameters the pruned model still owns.
        optimizer = getattr(self, "optimizer", None)
        if self.graph_compiler.pass_config.pp_enabled and optimizer is not None:
            optimizers = optimizer if isinstance(optimizer, (list, tuple)) else [optimizer]
            self.graph_compiler.add_post_compile_hook(
                lambda: self.graph_compiler.prune_optimizer_parameters(optimizers)
            )

    def _graph_train_fn(
            self,
            model: torch.nn.Module,
            model_inputs: Dict[str, Any],
            labels: Optional[torch.Tensor],
            current_token_counts: Dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Capture forward/loss with explicit runtime token counts."""
        model_fwd_context = (
            self.model_fwd_context()
            if callable(self.model_fwd_context)
            else self.model_fwd_context
        )
        with model_fwd_context:
            outputs = model(**model_inputs, use_cache=False)
        # Counts must be graph inputs: packed lengths and ignored-label counts
        # can vary even when tensor shapes happen to match the first batch.
        loss, loss_dict = self.postforward(
            outputs, labels,
            current_token_counts=current_token_counts,
        )
        return loss, loss_dict

    def _init_callbacks(self):
        """Initialize callbacks."""
        dp_cp_mesh = self.mesh.dp_cp_mesh
        self.moe_monitor = MoEMonitorCallback(
            self.model,
            dp_group=dp_cp_mesh.get_group() if dp_cp_mesh is not None else None,
            tp_group=self.device_mesh["tp"].get_group() if self.mesh.sequence_parallel else None,
        )
        self.state = TrainerState()
        adapter = resolve_model_adapter(self.model)
        self.environ_meter_callback = EnvironMeterCallback(
            self, microbatch_sum_metrics=() if adapter is None else adapter.microbatch_sum_metrics,
        )
        self.logging_callback = LoggingCallback(self)
        self.evaluate_callback = EvaluateCallback(self)
        self.garbage_collection_callback = GarbageCollectionCallback(self)
        self.profiler_callback = ProfilerCallback(self)
        self._callbacks = [
            self.environ_meter_callback,
            self.logging_callback,
            self.evaluate_callback,
            self.garbage_collection_callback,
            self.profiler_callback,
        ]
        if self.config.stress_detect.op_stress_detect.detection_interval > 0:
            self.stress_detect_callback = StressDetectCallback(self)
            self._callbacks.append(self.stress_detect_callback)
        # Registered to save, to restore, or both --- the two are independent, so
        # a run that only loads an existing checkpoint still needs the callback.
        if (
            self.config.checkpoint.save_ckpt
            or self.config.checkpoint.save_hf_weights
            or self.config.checkpoint.restore_from is not None
        ):
            self.checkpoint_callback = CheckpointerCallback(self)
            self._callbacks.append(self.checkpoint_callback)
        else:
            logger.info(
                "Checkpointing is inactive (save_ckpt=false, save_hf_weights=false, "
                "restore_from=None); "
                "no checkpoint callback registered."
            )

        affinity_mode = affinity_from_env(os.environ).cpu_mode
        if affinity_mode is not None and get_device_type() == "npu":
            self.cpu_affinity_callback = CpuAffinityCallback(self, mode=affinity_mode)
            self._callbacks.append(self.cpu_affinity_callback)

    @recovery_train_initialized
    def on_train_begin(self) -> None:
        """Run all registered callbacks at the start of training."""
        # During process recovery, callbacks must not depend on collective communication.
        # If collectives are required, process recovery must be adapted for that scenario.
        for callback in self._callbacks:
            callback.on_train_begin(self.state)
        if getattr(self, "monitor", None) is not None:
            self.monitor.start_output()

    def on_train_end(self) -> None:
        """Run all registered callbacks at the end of training."""
        for callback in self._callbacks:
            callback.on_train_end(self.state)
        if getattr(self, "monitor", None) is not None:
            self.monitor.close()

    def on_epoch_begin(self) -> None:
        """Run all registered callbacks at the start of an epoch."""
        for callback in self._callbacks:
            callback.on_epoch_begin(self.state)

    def on_epoch_end(self) -> None:
        """Run all registered callbacks at the end of an epoch."""
        for callback in self._callbacks:
            callback.on_epoch_end(self.state)

    def on_step_begin(self, **kwargs: Any) -> None:
        """Run all registered callbacks at the start of a training step."""
        step = self.state.global_step if "micro_batches" in kwargs else self.state.global_step + 1
        get_timers().step = step
        if getattr(self, "monitor", None) is not None:
            self.monitor.begin_step(step)
        for callback in self._callbacks:
            callback.on_step_begin(self.state, **kwargs)

    def on_micro_step_begin(self, micro_batch: Dict[str, Any], **kwargs: Any) -> None:
        """Run all registered callbacks before one forward-backward micro step.

        Args:
            micro_batch: Prepared inputs for the current micro step.
            **kwargs: Additional callback context.
        """
        monitor = getattr(self, "monitor", None)
        if monitor is not None:
            monitor.forward_active = True
        for callback in self._callbacks:
            callback.on_micro_step_begin(self.state, micro_batch, **kwargs)

    def on_micro_step_end(self, loss_dict: Dict[str, torch.Tensor], **kwargs: Any) -> None:
        """Run all registered callbacks after one forward-backward micro step.

        Args:
            loss_dict: Named losses and metrics returned by the completed micro step.
            **kwargs: Additional callback context.
        """
        for callback in self._callbacks:
            callback.on_micro_step_end(self.state, loss_dict=loss_dict, **kwargs)

    def on_step_end(
        self,
        loss: Optional[float] = None,
        loss_dict: Optional[Dict[str, Any]] = None,
        grad_norm: Optional[float] = None,
    ) -> None:
        """Run all registered callbacks at the end of a training step.

        Args:
            loss: Aggregated loss for the optimizer step.
            loss_dict: Named loss values for the optimizer step.
            grad_norm: Gradient norm measured before the optimizer update.
        """
        if self.state.global_step == 1:
            self._print_step_one_op_backends()
        for callback in self._callbacks:
            callback.on_step_end(self.state, loss=loss, loss_dict=loss_dict, grad_norm=grad_norm)

    def _print_step_one_op_backends(self) -> None:
        """Print the first step's operator backends to stderr on global rank zero."""
        local_usage = ops.used_backends()
        world_size = get_world_size_safe()
        reports = [local_usage]
        if world_size > 1:
            # Some operators only run on pipeline stages or modality ranks other than rank zero.
            reports = [()] * world_size
            dist.all_gather_object(reports, local_usage)
        if get_global_rank_safe() == 0:
            usage = sorted({entry for report in reports for entry in report})
            if usage:
                rows = [("Op", "Variant", "Backend"), *usage]
                widths = [max(len(value) for value in column) for column in zip(*rows)]
                rows.insert(1, tuple("-" * width for width in widths))
                table = "\n".join(
                    "  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip()
                    for row in rows
                )
                # Use the config log stream so torchrun applies the same worker prefix.
                print(f"Fused operator backends used in training step 1\n\n{table}", file=sys.stderr, flush=True)

    def preforward(self, micro_batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Preprocess micro batches before forward pass.

        Tensors are moved to ``self.device`` non-blockingly. Nested dicts
        (e.g. ``multimodal_metadata`` emitted by ``PackingCollator``) are
        recursed so inner tensor values land on the device too; Python ints
        / lists / etc. pass through unchanged.

        Args:
            micro_batch: Batch fields to move to the training device.

        Returns:
            Batch fields with tensors moved to the training device.
        """

        def _to_device(v: Any) -> Any:
            if isinstance(v, torch.Tensor):
                return v.to(self.device, non_blocking=True)

            if isinstance(v, dict):
                return {k: _to_device(vv) for k, vv in v.items()}

            return v

        # chunk_mbs_config = getattr(self.config.training, "chunk_mbs_config", None)
        # self._chunk_mbs_ranges = build_chunk_mbs_ranges(micro_batch, chunk_mbs_config)
        if getattr(self, "monitor", None) is not None and "input_ids" in micro_batch:
            # Text get-batch records the canonical source before its distributed transfer.
            if not hasattr(self, "get_batch"):
                self.monitor.record_component("dataset", self, {"batch": micro_batch})
        micro_batch = {k: _to_device(v) for k, v in micro_batch.items()}  # type: ignore
        # if getattr(self, "LOG_SAMPLE", True):
        #     self.LOG_SAMPLE = False
        return micro_batch

    def postforward(
            self, outputs: ModelOutput, labels: Optional[torch.Tensor],
            *,
            current_token_counts: Dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Postprocess model outputs after forward pass.

        Args:
            outputs: Model outputs consumed by the configured loss.
            labels: Labels associated with the current micro-batch.
            current_token_counts: Per-loss token counts for the current micro-batch.

        Returns:
            Backward loss and named globally aggregated loss values.
        """
        monitor = getattr(self, "monitor", None)
        if monitor is not None and not torch.compiler.is_compiling():
            monitor.forward_active = False
        # The default empty-shard guard must use the same aligned supervision
        # count as loss weighting, including already-shifted packed targets.
        if isinstance(self.loss_fn, ModelOutputLoss):
            local_loss = self.loss_fn(
                model_output=outputs, labels=labels,
                valid_token_count=current_token_counts.get("foundation_tokens"),
            )
        else:
            local_loss = self.loss_fn(model_output=outputs, labels=labels)
        if (monitor is not None and getattr(self, "graph_compiler", None) is None
                and not torch.compiler.is_compiling()):
            monitor.record_loss(local_loss, current_token_counts)
        # Names are static graph metadata; diagnostics added below are not losses.
        self.loss_names = tuple(local_loss) if isinstance(local_loss, dict) else ("foundation_loss",)
        # Every foundation-family objective receives the same external token weight.
        # Bind each branch before backward can reach its independently injected losses.
        foundation_losses = (
            (value for key, value in local_loss.items() if key.split("_loss", maxsplit=1)[0] == "foundation")
            if isinstance(local_loss, dict) else (local_loss,)
        )
        for foundation_loss in foundation_losses:
            if foundation_loss is not None:
                bind_aux_loss_scale(foundation_loss)
        loss_dict: Dict[str, torch.Tensor] = mean_global_loss(
            local_loss,
            current_token_counts,
            device_mesh=self.mesh,
        )
        loss = torch.stack(list(loss_dict.values())).sum()
        # Finalize the backward loss before appending log-only diagnostics.
        _add_model_extra_metrics(self, outputs, loss_dict)
        # Log-only outputs share the eager/graph path without entering backward loss.
        moe_monitor = getattr(self, "moe_monitor", None)
        if moe_monitor is not None:
            # Every participating rank must enter collectives before rank-local logging.
            moe_monitor.after_forward(is_last_micro_batch=self._is_last_microbatch)
            aux_loss = moe_monitor.last_mean_aux_loss
            if aux_loss is not None:
                loss_dict["router_aux_loss"] = aux_loss
        return loss, loss_dict

    def _prepare_micro_batch(
            self,
            micro_batch: dict[str, torch.Tensor],
            loss_inputs: Optional[dict[str, torch.Tensor]] = None,
            *,
            graph_inputs: bool = False,
            preforwarded: bool = False,
    ) -> tuple[dict[str, Any], Any]:
        """Move one micro-batch to the device and resolve its model inputs.

        Args:
            micro_batch: Inputs forwarded to the model.
            loss_inputs: Loss-only labels and masks from the get-batch runtime.
            graph_inputs: Whether the batch feeds the graph compiler (which
                additionally runs the runtime input adapter).
            preforwarded: Whether ``micro_batch``/``loss_inputs`` already live
                on the device. The pipeline whole-step path preforwards once to
                count tokens and fire the micro-step callback, then reuses the
                result here instead of moving the same tensors twice.

        Returns:
            The prepared model inputs and the labels for the loss.
        """
        if not preforwarded:
            micro_batch = self.preforward(micro_batch)
        # TextTrainer passes loss-only fields separately. Keep the legacy
        # BaseTrainer/VLM one-dictionary call contract working as well.
        if loss_inputs is None:
            loss_inputs = {
                name: micro_batch[name]
                for name in ("labels", "shift_labels", "loss_mask")
                if name in micro_batch
            }
        elif not preforwarded:
            loss_inputs = self.preforward(loss_inputs)
        labels = loss_inputs.get("labels", micro_batch.get("labels"))

        # A model-integrated loss can translate the public batch fields into
        # model-family protocol arguments before the model forward starts.
        prepare_model_inputs = getattr(
            self.loss_fn,
            "prepare_model_inputs",
            None,
        )
        if callable(prepare_model_inputs):
            micro_batch = prepare_model_inputs(micro_batch, loss_inputs)
        channel_loss_callback = getattr(self, "channel_loss_callback", None)
        if channel_loss_callback is not None:
            channel_loss_callback.strip_model_inputs(micro_batch)
        self.model_integration.record_batch(micro_batch, loss_inputs)
        if graph_inputs:
            if hasattr(self, "collate_fn"):
                mark_inputs = getattr(self.collate_fn, "mark_dynamic_inputs", None)
                if callable(mark_inputs) and self.graph_compiler.dynamic:
                    mark_inputs(micro_batch, labels)
            runtime_adapter = getattr(getattr(self, "get_batch", None), "runtime_input_adapter", None)
            if runtime_adapter is not None:
                micro_batch = runtime_adapter.prepare_graph_inputs(micro_batch)
        return micro_batch, labels

    def forward_backward_step(
            self,
            micro_batch: dict[str, torch.Tensor],
            loss_inputs: Optional[dict[str, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run forward and backward computation for one micro batch.

        Custom loops that prepare router statistics outside train_step must call
        moe_monitor.abort_router_step() if they abandon the optimizer step.

        Args:
            micro_batch: Inputs forwarded to the model.
            loss_inputs: Loss-only labels and masks from the get-batch runtime. If
                omitted, the legacy single-dictionary path is preserved.

        Returns:
            Backward loss and the named globally aggregated loss mapping.
        """
        for name, count in self.current_token_counts.items():
            self.step_token_counts[name] = self.step_token_counts.get(name, 0) + count.detach()
        channel_loss_callback = getattr(self, "channel_loss_callback", None)
        micro_step_context = (
            channel_loss_callback.micro_step_context(self.state, micro_batch)
            if channel_loss_callback is not None
            else nullcontext()
        )
        offload_context = getattr(self, "auto_offload_context", nullcontext())
        # Loss families without a foundation hook still need the migrated FSDP multiplier.
        factor = getattr(self, "_forward_loss_factor", 1.0)
        with offload_context, micro_step_context, aux_loss_scale_context(scale=factor):
            micro_batch, labels = self._prepare_micro_batch(
                micro_batch, loss_inputs, graph_inputs=self.graph_compiler is not None
            )

            if self.graph_compiler is not None:
                if self.config.training.empty_cache_before_backward:
                    logger.warning(
                        "training.empty_cache_before_backward is ignored in graph compiler mode "
                        "because forward and backward execute in one joint graph"
                    )
                # The traced ``loss_dict`` values flow back as extra graph
                # outputs (emitted after the gradients), so the logging
                # metrics keep per-key parity with the eager path.
                loss, loss_dict = self.graph_compiler.forward_backward(
                    model_inputs=micro_batch,
                    labels=labels,
                    current_token_counts=self.current_token_counts,
                )
            else:
                model_fwd_context = (
                    self.model_fwd_context()
                    if callable(self.model_fwd_context)
                    else self.model_fwd_context
                )
                with model_fwd_context:
                    outputs: ModelOutput = self.model(**micro_batch, use_cache=False)

                # with use_parallel_state("base"):
                loss, loss_dict = self.postforward(
                    outputs, labels,
                    current_token_counts=self.current_token_counts,
                )
                prefetch_plan = getattr(self.train_dataloader, "prefetch_plan", None)
                if callable(prefetch_plan):
                    prefetch_plan()  # pylint: disable=not-callable  # Guarded dynamic hook.
                # The loss graph owns everything required for backward. Releasing
                # the model output here avoids retaining large vocabulary logits
                # until the whole backward pass finishes.
                del outputs
                if self.config.training.empty_cache_before_backward:
                    empty_cache()

                # Keep the reported numerator unchanged and scale only the backward graph.
                backward_loss = loss if factor == 1.0 else loss * factor
                with self.model_bwd_context:
                    backward_loss.backward()
            prefetch = getattr(self.train_dataloader, "prefetch", None)
            if callable(prefetch):
                prefetch()  # pylint: disable=not-callable  # Guarded dynamic hook.

            del micro_batch
            return loss, loss_dict

    @property
    def graph_pipeline_enabled(self) -> bool:
        """Whether the graph compiler drives pipeline parallelism this run."""
        compiler = getattr(self, "graph_compiler", None)
        return compiler is not None and compiler.pass_config.pp_enabled

    def pipeline_forward_backward(
            self, batches: Iterator[tuple[dict, dict]], count: int,
    ) -> tuple[float, dict[str, float]]:
        """Run one optimizer step through the pipeline partition.

        The eager path hands the micro-batches to the model-owned
        ``TrainerPipeline``; the graph path runs them through one compiled
        graph call, where the installed PP schedule pipelines them. Both keep
        the per-micro-batch bookkeeping (token counts, micro-step callbacks)
        on the Trainer.

        Args:
            batches: Model and loss inputs for the local data-parallel replica.
            count: Number of microbatches to schedule.

        Returns:
            The summed step objective and the summed named loss metrics.
        """
        if self.graph_pipeline_enabled:
            return self._graph_pipeline_forward_backward(batches, count)
        if self.pipeline_runtime is None:
            self.pipeline_runtime = TrainerPipeline(self)
        return self.pipeline_runtime.run(batches, count)

    def _graph_pipeline_forward_backward(
            self, batches: Iterator[tuple[dict, dict]], count: int,
    ) -> tuple[float, dict[str, float]]:
        """Run one optimizer step's micro-batches through one graph PP call.

        The installed schedule pipelines every micro-batch of the step, so the
        whole step goes into a single graph call. Per-micro-batch bookkeeping
        (token counts, micro-step callbacks) stays on the Trainer, exactly like
        the eager runtime.

        Args:
            batches: Model and loss inputs for the local data-parallel replica.
            count: Number of microbatches to schedule.

        Returns:
            The summed step objective and the summed named loss metrics.
        """
        if getattr(self, "channel_loss_callback", None) is not None:
            # A channel-scoped loss context must wrap each microbatch's forward.
            # Graph PP runs the whole optimizer step inside one graph call, so
            # there is no per-microbatch forward to enter the context around;
            # fail clearly instead of passing a ``None`` batch to the callback.
            raise ValueError(
                "graph pipeline parallelism cannot drive per-microbatch channel "
                "loss contexts (the whole optimizer step runs inside one graph "
                "call); disable channel loss or run eager pipeline parallelism"
            )
        offload_context = getattr(self, "auto_offload_context", nullcontext())
        prepared: list[dict[str, Any]] = []
        with offload_context, aux_loss_scale_context():
            for _ in range(count):
                micro_batch, loss_inputs = next(batches)
                # Eager pipeline preforwards before counting tokens and
                # invoking the micro-step callback; mirror that here so token
                # counts and callbacks see device tensors. The prepared batch is
                # reused below (``preforwarded=True``) so tensors move once.
                micro_batch = self.preforward(micro_batch)
                loss_inputs = self.preforward(loss_inputs)
                self.current_token_counts = count_loss_token(loss_inputs)
                for name, value in self.current_token_counts.items():
                    self.step_token_counts[name] = (
                        self.step_token_counts.get(name, 0) + value.detach()
                    )
                self.on_micro_step_begin({
                    **micro_batch,
                    **loss_inputs,
                    "token_count": self.current_token_counts["foundation_tokens"],
                })
                model_inputs, labels = self._prepare_micro_batch(
                    micro_batch, loss_inputs, graph_inputs=True, preforwarded=True
                )
                prepared.append({
                    "model_inputs": model_inputs,
                    "labels": labels,
                    "current_token_counts": self.current_token_counts,
                })
            loss, loss_dict, rows = self.graph_compiler.forward_backward_micro_batches(
                prepared
            )
            for row in rows:
                self.on_micro_step_end(row)
        prefetch = getattr(self.train_dataloader, "prefetch", None)
        if callable(prefetch):
            prefetch()
        totals = {name: float(value.item()) for name, value in loss_dict.items()}
        return float(loss.item()), totals

    def prepare_micro_step(self, micro_step: int, num_micro_steps: int) -> None:
        """Prepare a microbatch before calling forward_backward_step.

        Args:
            micro_step: Zero-based index in this optimizer step.
            num_micro_steps: Number of microbatches in this optimizer step.
        """
        self.model_reshard(micro_step, num_micro_steps)
        self.configure_fsdp_gradient_sync(micro_step, num_micro_steps)
        self.begin_fsdp_runtime_diagnostics(micro_step)
        self._is_last_microbatch = micro_step == num_micro_steps - 1
        monitor = getattr(self, "moe_monitor", None)
        if (monitor is not None and self.loss_fn is not None and self.mesh.pp_size == 1
                and self.graph_compiler is None and not self.config.compile.enabled):
            monitor.begin_microbatch()

    def model_reshard(self, micro_step: int, num_micro_steps: int) -> None:
        """Reshard model after backward pass; policy lives in ``runtime/fsdp.py``.

        Args:
            micro_step: Zero-based micro-step index.
            num_micro_steps: Number of micro-steps in the optimizer step.
        """
        fsdp_runtime.model_reshard(self.hsdp_model_parts, self.config.fsdp_config, micro_step, num_micro_steps)

    def _configure_fsdp_gradient_sync(self, micro_step: int, num_micro_steps: int):
        """Configure FSDP gradient synchronization; policy lives in ``runtime/fsdp.py``."""
        replica_sync = fsdp_runtime.configure_fsdp_gradient_sync(
            self.hsdp_model_parts,
            self.config.fsdp_config,
            self.mesh.dp_replicate_size,
            micro_step,
            num_micro_steps,
        )
        compiler = getattr(self, "graph_compiler", None)
        if compiler is not None:
            compiler.set_requires_replica_sync(replica_sync, new_step=micro_step == 0)
            if compiler.pass_config.defer_shard_reduction:
                compiler.set_microbatch(micro_step, num_micro_steps)

    def configure_fsdp_gradient_sync(self, micro_step: int, num_micro_steps: int) -> None:
        """Configure FSDP gradient synchronization for an external training loop.

        Args:
            micro_step: Zero-based micro-step index.
            num_micro_steps: Number of micro-steps in the optimizer step.
        """
        self._configure_fsdp_gradient_sync(micro_step, num_micro_steps)

    def begin_fsdp_runtime_diagnostics(self, micro_step: int) -> None:
        """Begin observing one FSDP forward/backward micro-step when enabled.

        Args:
            micro_step: Microbatch index.
        """
        if self.fsdp_runtime_diagnostics is not None:
            self.fsdp_runtime_diagnostics.begin_micro_step(
                self.state.global_step,
                micro_step,
            )

    def validate_fsdp_runtime_before_optimizer(self) -> None:
        """Fail before optimizer updates when FSDP prefetch state is unsafe."""
        if self.fsdp_runtime_diagnostics is not None:
            self.model_integration.record_fsdp_trace(
                self.fsdp_runtime_diagnostics.trace_evidence()
            )
            self.fsdp_runtime_diagnostics.validate_before_optimizer_step()

    def begin_loss_step(self) -> None:
        """Reset scalar counters before reading the next optimizer step."""
        self.step_token_counts = {}

    def _loss_denominator(self) -> float:
        """Return the optimizer-step valid-token count across DP/CP."""
        family = self.loss_names[0].split("_loss", maxsplit=1)[0]
        count = self.step_token_counts[f"{family}_tokens"].detach().clone()
        mesh = self.mesh.dp_cp_mesh
        if mesh is not None and mesh.size() > 1:
            count = all_reduce(count.to(self.device), op="sum", group=mesh.get_group())
        else:
            count = count.item()
        return max(count, 1)

    @torch.no_grad()
    def loss_normalize(self, loss: float, loss_dict: Dict[str, float], *, denominator: float | None = None) -> float:
        """Normalize Trainer-owned gradients and loss metrics before clipping.

        External providers expose their owned parameters through ``parameters``
        and normalize those gradients in ``prepare_optimizer_step`` instead.

        Args:
            loss: Summed step objective before token normalization.
            loss_dict: Step loss metrics, normalized in place.
            denominator: Optional precomputed valid-token count.
        """
        if denominator is None:
            denominator = self._loss_denominator()
        external = get_model_external_state(self.model)
        excluded = {id(param) for param in external.parameters.values()} if external is not None else set()
        with SkipDTensorDispatch():
            for parameter in self.model.parameters():
                if id(parameter) in excluded:
                    continue
                grad = getattr(parameter, "main_grad", None)
                if grad is None:
                    grad = parameter.grad
                if grad is not None:
                    if isinstance(grad, DTensor):
                        grad = grad.to_local()
                    grad.div_(denominator)
        for name in self.loss_names:
            if name not in loss_dict and self.graph_pipeline_enabled:
                # Graph PP can drop loss_dict metrics it cannot export; the
                # loss scalar and gradient normalization still apply. The eager
                # path keeps surfacing a genuinely missing metric as KeyError.
                continue
            loss_dict[name] /= denominator
        return loss / denominator

    def prepare_optimizer_step(self, loss: float, loss_dict: Dict[str, float]) -> tuple[float, Any]:
        """Normalize the step objective before clipping and optimizer preparation.

        Args:
            loss: Summed step objective before token normalization.
            loss_dict: Step loss metrics, normalized in place.

        Returns:
            Normalized loss and the global gradient norm before clipping.
        """
        if self._optimizer_needs_layouts:
            self.optimizer.bind_parameter_layouts(self.graph_compiler.optimizer_parameter_layouts)
            # The post-compile restore hook may already have bound and loaded the raw leaves.
            if self._pending_optimizer_swap is not None:
                self.optimizer = _attach_optimizer_swap(self.optimizer, self._pending_optimizer_swap)
                self._pending_optimizer_swap = None
        denominator = self._loss_denominator()
        loss = self.loss_normalize(loss, loss_dict, denominator=denominator)
        return loss, self.clip_grad_norm(gradient_divisor=denominator)

    def clip_grad_norm(self, *, gradient_divisor: float = 1.0) -> Any:
        """Run pre-optimizer diagnostics and clipping in their required order."""
        self.model_integration.after_backward_before_clip()
        self.validate_fsdp_runtime_before_optimizer()
        max_grad_norm = self.config.training.max_grad_norm
        external = get_model_external_state(self.model)

        if external is not None:
            factor = getattr(self, "_forward_loss_factor", 1.0)
            if isinstance(factor, float) and factor != 1.0:
                gradient_divisor *= factor
            preparation = external.prepare_optimizer_step(
                max_norm=max_grad_norm, gradient_divisor=gradient_divisor)
            self.model_integration.after_clip(preparation.post_clip_norm)
            return preparation.global_norm
        grad_norm: Any = 0.0
        post_clip_norm = None
        compiler = getattr(self, "graph_compiler", None)
        clip_kwargs = {"parameter_layouts": compiler.parameter_layouts} if compiler is not None else {}
        if self.pipeline_runtime is not None or self.graph_pipeline_enabled:
            clip_kwargs["pp_group"] = self.mesh.pp_mesh.get_group()
        if max_grad_norm > 0:
            grad_norm = clip_grad_norm_(self.model, max_grad_norm, **clip_kwargs)

            if self.model_integration.runtime_enabled:
                grad_norm_value = (
                    float(grad_norm.item())
                    if isinstance(grad_norm, torch.Tensor)
                    else float(grad_norm)
                )
                clip_coefficient = min(
                    float(max_grad_norm) / (grad_norm_value + 1.0e-6),
                    1.0,
                )
                post_clip_norm = grad_norm_value * clip_coefficient
        elif self.model_integration.runtime_enabled:
            grad_norm = clip_grad_norm_(self.model, float("inf"), **clip_kwargs)
            post_clip_norm = grad_norm

        self.model_integration.after_clip(post_clip_norm)
        return grad_norm

    @recovery_optimizer_update
    def step_optimizers_and_schedulers(self) -> None:
        """Step every optimizer and scheduler, then expose the final state."""
        optimizers = self.optimizer if isinstance(self.optimizer, list) else [self.optimizer]
        for optimizer in optimizers:
            # Keep zeros_like dispatched so lazily created optimizer states retain DTensor metadata.
            with SkipDTensorDispatch(no_skip={torch.zeros_like}):
                optimizer.step()
            optimizer.zero_grad()
        moe_monitor = getattr(self, "moe_monitor", None)
        if moe_monitor is not None:
            moe_monitor.on_step_end()
        self.model_integration.after_optimizer()

        schedulers = (
            self.lr_scheduler
            if isinstance(self.lr_scheduler, list)
            else ([self.lr_scheduler] if self.lr_scheduler is not None else [])
        )
        for scheduler in schedulers:
            scheduler.step()

    def _end_model_integration_step(self, metrics: Dict[str, Any]) -> None:
        """Persist structured step metrics and global input identity."""

        if not self.model_integration.runtime_enabled:
            return

        resolved_metrics = dict(metrics)
        optimizers = self.optimizer if isinstance(self.optimizer, list) else [self.optimizer]
        learning_rates = []
        for optimizer in optimizers:
            inner = getattr(optimizer, "optimizer", optimizer)
            leaves = getattr(inner, "chained_optimizers", (inner,))
            for leaf in leaves:
                learning_rates.extend(
                    group.get("lr")
                    for group in getattr(leaf, "param_groups", ())
                    if group.get("lr") is not None
                )

        if learning_rates:
            resolved_metrics["lr"] = float(learning_rates[0])

        token_counts = getattr(self, "step_token_counts", {})
        token_values = []
        for value in token_counts.values():
            token_values.append(float(value.item() if torch.is_tensor(value) else value))

        if token_values:
            resolved_metrics["tokens"] = sum(token_values)

        resolved_metrics["samples"] = self.config.training.global_batch_size
        self.model_integration.end_step(resolved_metrics)

    @recovery_train_step
    @guard_router_step
    def train_step(
        self,
        data_iterator: Any,
    ) -> Dict[str, float]:
        """Execute one optimizer update from the next dataloader batch.

        Args:
            data_iterator: Iterator providing the next micro-batches.

        Returns:
            Aggregated loss and gradient norm.
        """
        memory_profiler.step()
        micro_batches: List[Dict[str, Any]] = next(data_iterator)
        self.state.global_step += 1

        self.on_step_begin(micro_batches=micro_batches)
        self.model_integration.begin_step(self.state.global_step)

        # Forward and backward for each micro batch
        synchronize()

        total_loss = 0.0
        total_loss_dict = defaultdict(int)

        # token num for fixed_ce_loss in postforward
        self.begin_loss_step()
        num_micro_steps = len(micro_batches)
        if getattr(self.model, "_hp_pipeline_partition", None) is not None or self.graph_pipeline_enabled:
            batches = ((batch, {name: batch[name] for name in ("labels", "shift_labels", "loss_mask")
                                if name in batch}) for batch in micro_batches)
            total_loss, total_loss_dict = self.pipeline_forward_backward(batches, num_micro_steps)
        else:
            # forward and backward pass with gradient_accumulationsteps
            compiler = getattr(self, "graph_compiler", None)
            deferred_losses = [] if compiler is not None and compiler.pass_config.defer_shard_reduction else None
            for micro_step, micro_batch in enumerate(micro_batches):
                self.prepare_micro_step(micro_step, num_micro_steps)
                loss: torch.Tensor
                loss_dict: Dict[str, torch.Tensor]
                # token num for fixed_ce_loss in postforward
                self.current_token_counts = count_loss_token(micro_batch)
                loss, loss_dict = self.forward_backward_step(micro_batch)
                self.on_micro_step_end(loss_dict)

                if deferred_losses is not None:
                    deferred_losses.append((loss, loss_dict))
                    continue
                total_loss += loss.item()
                for k, v in loss_dict.items():
                    total_loss_dict[k] += v.item()
            if deferred_losses:
                total_loss, total_loss_dict = _read_step_losses(deferred_losses)

        total_loss, grad_norm = self.prepare_optimizer_step(total_loss, total_loss_dict)
        self.step_optimizers_and_schedulers()

        grad_norm_value = grad_norm.item() if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
        self._end_model_integration_step({"loss": total_loss, "grad_norm": grad_norm_value})
        self.on_step_end(loss=total_loss, loss_dict=total_loss_dict, grad_norm=grad_norm_value)
        return {
            "loss": total_loss,
            "grad_norm": grad_norm_value,
        }

    def abort_profilers(self) -> None:
        """Release process-local profiling resources while preserving a training error."""
        placement = getattr(self, "cpu_affinity_callback", None)
        if placement is not None:
            placement.close()
        try:
            memory_profiler.abort()
        # Cleanup must also preserve the training error if interrupted.
        except BaseException:  # pylint: disable=broad-exception-caught
            logger.exception("Failed to stop memory profiling while aborting training.")
        profiler_callback = getattr(self, "profiler_callback", None)
        if profiler_callback is not None:
            try:
                profiler_callback.close()
            # Cleanup must also preserve the training error if interrupted.
            except BaseException:  # pylint: disable=broad-exception-caught
                logger.exception("Failed to stop performance profiling while aborting training.")

    def destroy_distributed(self) -> None:
        """Synchronize all ranks and tear down the distributed process group."""
        placement = getattr(self, "cpu_affinity_callback", None)
        if placement is not None:
            placement.close()
        graph_compiler = getattr(self, "graph_compiler", None)
        if graph_compiler is not None:
            graph_compiler.close()
        if not dist.is_available() or not dist.is_initialized():
            return

        empty_cache()
        dist.barrier()

        synchronize()
        destroy_process_group()

    @recovery_epoch_initialized
    def _initialize_train_epoch(self, epoch: int, start_epoch: int) -> None:
        """Prepare the native epoch iterator and dispatch epoch callbacks."""
        if epoch != start_epoch:
            self.train_dataloader.set_epoch(epoch)
            self.data_iterator = HyperIter(
                self.train_dataloader,
                use_background_prefetcher=self.config.dataloader.use_background_prefetcher,
            )
        self.state.epoch = epoch
        self.on_epoch_begin()

    @recovery_train_loop
    @GarbageCollectionCallback.manage_gc
    def train(self) -> None:
        """Run the configured training loop."""
        offload_context = getattr(self, "auto_offload_context", None)
        try:
            config: TrainerConfig = self.config
            self.on_train_begin()
            self.data_iterator = HyperIter(
                self.train_dataloader,
                use_background_prefetcher=config.dataloader.use_background_prefetcher,
            )
            logger.info(
                "Rank%s Start training. Global step: %s. Train iters: %s. Start epoch: %s. Train epochs: %s.",
                self.local_rank, self.state.global_step, self.train_iters, self.state.epoch, self.train_epochs,
            )

            try:
                start_epoch = self.state.epoch
                for epoch in range(start_epoch, self.train_epochs):
                    self._initialize_train_epoch(epoch, start_epoch)

                    start_step = self.state.global_step - epoch * self.train_steps
                    train_steps = min(self.train_steps, self.train_iters - epoch * self.train_steps)
                    for _ in range(start_step, train_steps):
                        try:
                            self.train_step(self.data_iterator)
                        except StopIteration:
                            logger.info(
                                "epoch:%s Dataloader finished with drop_last %s",
                                epoch,
                                config.dataloader.drop_last,
                            )
                            break

                    self.on_epoch_end()
                    self.state.epoch = epoch + 1

                    print_device_mem_info(f"VRAM usage after epoch {epoch + 1}")

                    if config.dataloader.use_background_prefetcher:
                        self.data_iterator.stop()

                memory_profiler.stop()
                self.on_train_end()
            finally:
                if config.dataloader.use_background_prefetcher:
                    self.data_iterator.stop()

        except BaseException:
            try:
                memory_profiler.stop()
            # Snapshot export must preserve the training error even if interrupted.
            except BaseException:  # pylint: disable=broad-exception-caught
                logger.exception("Failed to save memory snapshot after training error.")
            finally:
                self.abort_profilers()
                if getattr(self, "monitor", None) is not None:
                    self.monitor.close()
            if isinstance(offload_context, OffloadSession):
                try:
                    offload_context.close()
                # Preserve the causal training error if session cleanup fails.
                except BaseException:  # pylint: disable=broad-exception-caught
                    logger.exception("Failed to close the AutoOffload session after training error.")
            raise

        if isinstance(offload_context, OffloadSession):
            offload_context.close()
        synchronize()

        self.destroy_distributed()
