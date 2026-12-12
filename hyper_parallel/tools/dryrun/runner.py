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
"""Standalone FakeTensor dry-run orchestrator for the HyperModels LLM Trainer."""

import logging
import re
from pathlib import Path
from typing import Any, Iterator, Optional, Tuple, Union

import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily

from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.tools.dryrun.config import DryRunConfig, resolve_dryrun_config
from hyper_parallel.tools.dryrun.data_adapter import DryRunDataAdapter, collect_tensor_leaves
from hyper_parallel.tools.dryrun.memory_tracker import LogicalMemoryTracker, write_memory_snapshot
from hyper_parallel.tools.dryrun.ops import register_builtin_fake_ops, unsupported_operator_hint
from hyper_parallel.tools.dryrun.patches import (
    FakeHostScalarShim,
    fsdp_device_context,
    install_dryrun_patches,
    install_tp_cross_entropy_replay,
    model_build_context,
    token_count_scalar_context,
)
from hyper_parallel.tools.dryrun.runtime import (
    DryRunRuntime,
    fake_process_group,
    resolve_target_device,
    select_simulation_device,
    simulation_runtime_context,
)
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.config import TrainerConfig, normalize_distributed_setup_overrides
from hyper_parallel.trainer.runtime import memory_profiler as memory_profiler_module
from hyper_parallel.trainer.runtime.random import set_seed
from hyper_parallel.trainer.text_trainer import TextTrainer

logger = logging.getLogger(__name__)


class HyperModelsDryRunRunner:
    """Orchestrate FakeTensor model build, training-loop execution, and memory snapshots."""

    def __init__(
            self,
            config: TrainerConfig,
            runtime: Optional[DryRunRuntime] = None,
    ) -> None:
        """Store configuration and install process-local dry-run patches."""
        self.config = config
        self._runtime = runtime
        self._stage = "validation"
        self._target_device = "cpu"
        self._simulation_device = "cpu"
        self._resolved_dtype = torch.get_default_dtype()  # pylint: disable=assignment-from-no-return
        install_dryrun_patches()

    @staticmethod
    def _check_torch_version() -> None:
        """Require the FakeTensor collective tracking available in PyTorch 2.7."""
        match = re.match(r"^(\d+)\.(\d+)", torch.__version__)
        version = tuple(int(part) for part in match.groups()) if match else (0, 0)
        if version < (2, 7):
            raise RuntimeError(
                "HyperModelsDryRunRunner requires PyTorch >= 2.7, found "
                f"{torch.__version__}"
            )

    def _get_runtime(self) -> DryRunRuntime:
        """Return the validated ``torchrun`` worker identity."""
        if self._runtime is None:
            self._runtime = DryRunRuntime.from_torchrun_env()
        return self._runtime

    def _validate_config(self) -> DryRunConfig:
        """Validate dry-run settings, unsupported feature boundaries, and topology."""
        self._check_torch_version()
        dry_run = resolve_dryrun_config(self.config.dry_run)
        self.config.dry_run = dry_run
        runtime = self._get_runtime()
        dry_run.validate(world_size=runtime.world_size)
        if dry_run.rank_id != runtime.rank:
            raise ValueError(
                f"dry_run.rank_id {dry_run.rank_id} is not the rank this worker plays "
                f"({runtime.rank}); the CLI skips the other workers, so a mismatched pair "
                "would simulate another rank's shards under this rank's snapshot directory"
            )
        if self.config.training.micro_batch_size < 1:
            raise ValueError("training.micro_batch_size must be >= 1")
        self._validate_unsupported_features()
        self._validate_topology(runtime)
        return dry_run

    def _validate_unsupported_features(self) -> None:
        """Reject configurations whose memory lifetimes the tracker cannot represent."""
        ac_cfg = getattr(self.config, "activation_checkpoint", None)
        activation_checkpoint = getattr(ac_cfg, "mode", None)
        if activation_checkpoint not in (None, "off", "none", "full", "selective", "hybrid"):
            raise NotImplementedError(
                f"LLM Dry-run does not support activation checkpoint mode {activation_checkpoint!r}"
            )
        if getattr(
                self.config.fsdp_config,
                "activation_checkpointing",
                None,
        ) not in (False, None, "off", "none"):
            raise NotImplementedError("LLM Dry-run does not support FSDP activation checkpointing")
        if getattr(getattr(self.config, "hyper_offload", None), "enable", False):
            raise NotImplementedError("LLM Dry-run does not support hyper_offload")
        if self.config.peft is not None:
            raise NotImplementedError("LLM Dry-run does not support PEFT model mutation")
        if self.config.compile.enabled:
            raise NotImplementedError("LLM Dry-run does not support torch.compile")
        if self.config.accelerator.pp_size != 1:
            raise NotImplementedError("Dry-run does not support pipeline parallelism")

    def _validate_topology(self, runtime: DryRunRuntime) -> None:
        """Validate the configured parallel topology against the launched world size."""
        accelerator = self.config.accelerator
        topology_sizes = {
            "tp_size": accelerator.tp_size,
            "cp_size": accelerator.cp_size,
            "ep_size": accelerator.ep_size,
            "pp_size": accelerator.pp_size,
            "dp_shard_size": self.config.fsdp_config.dp_shard_size,
            "edp_shard_size": self.config.fsdp_config.edp_shard_size,
        }
        invalid_sizes = {
            name: size
            for name, size in topology_sizes.items()
            if not isinstance(size, int) or isinstance(size, bool) or size < 1
        }
        if invalid_sizes:
            raise ValueError(f"Dry-run parallel sizes must be positive integers, got {invalid_sizes}")
        non_dp_size = accelerator.tp_size * accelerator.cp_size * accelerator.pp_size
        if runtime.world_size % non_dp_size:
            raise ValueError(
                f"WORLD_SIZE {runtime.world_size} is not divisible by TP*CP*PP size {non_dp_size}"
            )
        dp_size = runtime.world_size // non_dp_size
        fsdp_domain_size = dp_size * max(1, accelerator.cp_size)
        if fsdp_domain_size % self.config.fsdp_config.dp_shard_size:
            raise ValueError(
                f"DP+CP size {fsdp_domain_size} is not divisible by "
                f"dp_shard_size {self.config.fsdp_config.dp_shard_size}"
            )
        expert_domain_size = dp_size * accelerator.cp_size * accelerator.tp_size
        if expert_domain_size % accelerator.ep_size:
            raise ValueError(
                f"expert domain size {expert_domain_size} is not divisible by ep_size {accelerator.ep_size}"
            )
        expert_dp_size = expert_domain_size // accelerator.ep_size
        if expert_dp_size % self.config.fsdp_config.edp_shard_size:
            raise ValueError(
                f"expert DP size {expert_dp_size} is not divisible by "
                f"edp_shard_size {self.config.fsdp_config.edp_shard_size}"
            )

    @staticmethod
    def _snapshot_path(dry_run: DryRunConfig, runtime: DryRunRuntime) -> Optional[str]:
        """Resolve the rank-local snapshot output path, or ``None`` if unconfigured."""
        if dry_run.snapshot.path is None:
            return None
        return str(
            Path(dry_run.snapshot.path).expanduser()
            / f"rank_{runtime.rank}"
            / "memory.pickle"
        )

    @staticmethod
    def _prewarm_standard_meshes(mesh_context: MeshContext) -> None:
        """Materialize child meshes used by the non-pipeline training path."""
        meshes = [mesh_context.device_mesh, mesh_context.fsdp_non_moe_mesh]
        for axis in ("dp", "cp", "tp"):
            meshes.append(mesh_context.device_mesh[axis])
        active_names = tuple(
            axis
            for axis, size in (("cp", mesh_context.cp_size), ("tp", mesh_context.tp_size))
            if size > 1
        )
        if active_names:
            active_mesh = mesh_context.device_mesh[active_names]
            meshes.append(active_mesh)
            meshes.extend(active_mesh[axis] for axis in active_names)
        if mesh_context.dp_cp_mesh is not None:
            meshes.append(mesh_context.dp_cp_mesh)
        dense_selector: Union[str, Tuple[str, str]] = "fsdp_shard"
        if mesh_context.dp_replicate_size > 1:
            dense_selector = ("fsdp_replicate", "fsdp_shard")
        meshes.append(mesh_context.fsdp_non_moe_mesh[dense_selector])
        if mesh_context.fsdp_moe_mesh is not None:
            meshes.extend((mesh_context.fsdp_moe_mesh, mesh_context.fsdp_moe_mesh["ep"]))
            expert_selector: Union[str, Tuple[str, str]] = "edp_shard"
            if "edp_replicate" in mesh_context.fsdp_moe_mesh.mesh_dim_names:
                expert_selector = ("edp_replicate", "edp_shard")
            meshes.append(mesh_context.fsdp_moe_mesh[expert_selector])
        for mesh in meshes:
            for mesh_dim in range(mesh.ndim):
                mesh.get_group(mesh_dim)

    def _build_distributed_setup(
            self,
            runtime: DryRunRuntime,
            device_type: str,
    ) -> DistributedSetup:
        """Build the standard non-pipeline mesh and sharding setup."""
        accelerator = self.config.accelerator
        tp_size = accelerator.tp_size
        cp_size = accelerator.cp_size
        dp_size = runtime.world_size // (tp_size * cp_size)
        dp_shard_size = self.config.fsdp_config.dp_shard_size
        dp_replicate_size = dp_size * cp_size // dp_shard_size
        mesh_context = MeshContext(
            dp_size=dp_size,
            dp_replicate_size=dp_replicate_size,
            dp_shard_size=dp_shard_size,
            edp_shard_size=self.config.fsdp_config.edp_shard_size,
            tp_size=tp_size,
            cp_size=cp_size,
            pp_size=1,
            ep_size=accelerator.ep_size,
            sequence_parallel=bool(accelerator.sequence_parallel),
            loss_parallel=bool(accelerator.loss_parallel),
        )
        mesh_context.build_meshs(device_type, runtime.world_size)
        mesh_context.dp_rank = mesh_context.device_mesh.get_local_rank("dp")
        mesh_context.tp_rank = mesh_context.device_mesh.get_local_rank("tp")
        mesh_context.cp_rank = mesh_context.device_mesh.get_local_rank("cp")
        mesh_context.ep_rank = (
            mesh_context.fsdp_moe_mesh.get_local_rank("ep")
            if mesh_context.fsdp_moe_mesh is not None
            else 0
        )
        mesh_context.pp_rank = 0
        self._prewarm_standard_meshes(mesh_context)
        fsdp_enabled = (
            dp_shard_size > 1
            or dp_replicate_size > 1
            or self.config.fsdp_config.edp_shard_size > 1
        )
        return DistributedSetup(
            mesh_context=mesh_context,
            strategy_config=self.config.fsdp_config if fsdp_enabled else None,
            plan_overrides=self.config.plan_overrides,
            low_precision_config=getattr(self.config.training, "low_precision", None),
            fp32_main_params=self.config.optimizer.fp32_main_params,
        )

    def _build_target_model(self, setup: DistributedSetup) -> nn.Module:
        """Build the configured model through the deferred shape-only path."""
        with model_build_context():
            return self.config.model.build(
                distributed_setup=setup,
                peft_config=self.config.peft,
                activation_checkpoint=self.config.activation_checkpoint,
                compile_config=self.config.compile,
                model_init_dtype=self.config.model_init_dtype,
            )

    def _record_model_dtype(self, model: nn.Module) -> None:
        """Record the effective floating dtype from the built model."""
        self._resolved_dtype = next(
            (tensor.dtype for tensor in model.parameters() if tensor.is_floating_point()),
            torch.get_default_dtype(),
        )

    def _materialize_fake_model(self, model: nn.Module) -> nn.Module:
        """Materialize meta parameters/buffers as FakeTensors without assigning values."""
        simulation_device = self._get_runtime().torch_device(self._simulation_device)
        fake_parameter = next(
            (param for param in model.parameters() if hasattr(param, "fake_mode")),
            None,
        )
        if fake_parameter is None:
            model.to_empty(device=simulation_device)
            return model
        converter = fake_parameter.fake_mode.fake_tensor_converter.meta_converter
        tensor_memo = converter.tensor_memo
        tensor_memo.clear()
        converter.tensor_memo = {}
        try:
            model.to_empty(device=simulation_device)
        finally:
            converter.tensor_memo = tensor_memo
        return model

    @staticmethod
    def _initialize_flat_buffers(model: nn.Module) -> None:
        """Materialize enabled zero-copy FSDP flat shards before tracking."""
        visited_states = set()
        for module in model.modules():
            scheduler = getattr(module, "hsdp_scheduler", None)
            state = getattr(scheduler, "hsdp_state", None)
            if state is None or id(state) in visited_states:
                continue
            visited_states.add(id(state))
            state.lazy_init()
            param_group = getattr(state, "param_group", None)
            if param_group is not None and param_group.enable_zero_copy:
                param_group._init_all_gather_buckets()
                for bucket in param_group.all_gather_buckets:
                    bucket.init_flat_param_buffer(param_group.device)

    def _prepare_base(
            self,
            setup: DistributedSetup,
            model: nn.Module,
            fake_mode: FakeTensorMode,
    ) -> BaseTrainer:
        """Assemble native trainer stages around the value-free model."""
        runtime = self._get_runtime()
        simulation_device = runtime.torch_device(self._simulation_device)
        base = BaseTrainer.__new__(BaseTrainer)
        base.config = self.config
        base.local_rank = runtime.local_rank
        base.global_rank = runtime.rank
        base.world_size = runtime.world_size
        base.device = simulation_device
        base.distributed_setup = setup
        base.mesh = setup.mesh_context
        base.device_mesh = base.mesh.device_mesh
        base.dp_cp_mesh = base.mesh.dp_cp_mesh
        if self.config.training.seed is None:
            self.config.training.seed = base.default_seed
        set_seed(
            self.config.training.seed,
            self.config.training.enable_full_determinism,
        )
        base.model = model
        base._finalize_model_build()
        base._build_loss()

        trainer = TextTrainer.__new__(TextTrainer)
        trainer.base = base
        base.device = torch.device("cpu")
        try:
            with unset_fake_temporarily():
                trainer._build_model_assets()
                trainer._build_data_transform()
                base._build_dataset()
                trainer._build_collate_fn()
                base._build_dataloader()
                if getattr(base, "train_dataloader", None) is None:
                    raise ValueError("Dry-run requires a configured training dataloader")
                trainer._build_get_batch()
        finally:
            base.device = simulation_device

        adapter = DryRunDataAdapter(
            base.get_batch,
            vocab_size=int(base.model.config.vocab_size),
            tp_size=base.mesh.tp_size,
            fake_mode=fake_mode,
            device=simulation_device,
        )
        base.get_batch = adapter
        base._dryrun_data_adapter = adapter
        base.attach_model_integration_data_pipeline()
        base._compute_train_iters()
        base._build_optimizer()
        base.model_integration.attach_optimizer(base.optimizer)
        if self.config.lr_scheduler is not None:
            base._build_lr_scheduler()
        else:
            base.lr_scheduler = None
        base._build_training_context()
        base._build_graph_compiler()
        base._init_callbacks()
        return base

    def _execute_step(self, base: BaseTrainer) -> dict[str, Any]:
        """Run the unmodified TextTrainer loop under logical memory tracking."""
        self._initialize_flat_buffers(base.model)
        tracker = LogicalMemoryTracker(
            self._simulation_device,
            self._get_runtime().torch_device(self._simulation_device).index or 0,
            stack_depth=self.config.dry_run.snapshot.stack_depth,
        )
        trainer = TextTrainer.__new__(TextTrainer)
        trainer.base = base
        adapter = base._dryrun_data_adapter
        scalar_shim = FakeHostScalarShim()
        adapter.scalar_shim = scalar_shim
        if bool(getattr(base.mesh, "loss_parallel", False)):
            adapter.tp_replay = install_tp_cross_entropy_replay(
                0, (0,) * base.mesh.tp_size,
            )
        with (
            tracker,
            scalar_shim,
            token_count_scalar_context(adapter.current_token_counts, scalar_shim),
        ):
            tracker.track(self._existing_tensors(base))
            trainer.train()
        snapshot = tracker.snapshot()
        snapshot["metadata"] = self._metadata(
            base,
            num_micro_batches=base.num_micro_batches,
            steps=base.state.global_step,
        )
        return snapshot

    @staticmethod
    def _existing_tensors(base: BaseTrainer) -> Iterator[torch.Tensor]:
        """Seed pre-step model and optimizer storages into the memory tracker."""
        yield from base.model.parameters()
        yield from base.model.buffers()
        optimizers = getattr(base.optimizer, "chained_optimizers", None)
        if optimizers is None:
            optimizers = base.optimizer if isinstance(base.optimizer, list) else [base.optimizer]
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                yield from group["params"]
            yield from collect_tensor_leaves(optimizer.state)

    def _metadata(
            self,
            base: BaseTrainer,
            num_micro_batches: Optional[int] = None,
            steps: Optional[int] = None,
    ) -> dict[str, Any]:
        """Build reproducibility metadata embedded in the memory snapshot."""
        runtime = self._get_runtime()
        adapter = getattr(base, "_dryrun_data_adapter", None)
        metadata = {
            "model": type(base.model).__name__,
            "torch_version": str(torch.__version__),
            "rank": runtime.rank,
            "world_size": runtime.world_size,
            "local_rank": runtime.local_rank,
            "target_device": self._target_device,
            "simulation_device": self._simulation_device,
            "initialization_device": "meta",
            "weights_loaded": False,
            "model_dtype": str(self._resolved_dtype),
            "batch_shapes": adapter.last_batch_shapes if adapter is not None else {},
            "token_counts": dict(adapter.last_token_counts) if adapter is not None else {},
            "batches_consumed": adapter.batch_count if adapter is not None else 0,
            "parallel": {
                "dp": base.mesh.dp_size,
                "dp_replicate": base.mesh.dp_replicate_size,
                "dp_shard": base.mesh.dp_shard_size,
                "tp": base.mesh.tp_size,
                "cp": base.mesh.cp_size,
                "ep": base.mesh.ep_size,
                "pp": base.mesh.pp_size,
            },
            "reshard_after_forward": self.config.fsdp_config.reshard_after_forward,
            "comm_fusion": self.config.fsdp_config.comm_fusion,
        }
        if num_micro_batches is not None:
            metadata["num_micro_batches"] = num_micro_batches
        if steps is not None:
            metadata["steps"] = steps
        return metadata

    def _run_simulation(
            self,
            runtime: DryRunRuntime,
            fake_mode: FakeTensorMode,
            snapshot_path: Optional[str],
    ) -> dict[str, Any]:
        """Execute the native training loop over FakeTensors and persist its snapshot."""
        simulation_device = runtime.torch_device(self._simulation_device)
        try:
            self._stage = "distributed_setup"
            with fake_process_group(runtime):
                setup = self._build_distributed_setup(runtime, self._simulation_device)
                normalize_distributed_setup_overrides(setup, self.config)

                self._stage = "model_build"
                with fake_mode:
                    with fsdp_device_context(simulation_device):
                        model = self._build_target_model(setup)
                    self._record_model_dtype(model)
                    self._stage = "materialize"
                    model = self._materialize_fake_model(model)
                    base = self._prepare_base(setup, model, fake_mode)
                    self._stage = "fake_step"
                    snapshot = self._execute_step(base)

            if snapshot_path is not None:
                self._stage = "snapshot_generation"
                write_memory_snapshot(snapshot, snapshot_path)
                logger.info("HyperModels Dry-run memory snapshot: %s", snapshot_path)
            return snapshot
        except Exception as error:
            plugin_hint = unsupported_operator_hint(error)
            if plugin_hint is not None:
                raise RuntimeError(
                    f"HyperModels Dry-run failed during {self._stage}: {plugin_hint}"
                ) from error
            raise RuntimeError(
                f"HyperModels Dry-run failed during {self._stage}: {error}"
            ) from error

    def run(self) -> dict[str, Any]:
        """Run the configured training steps, write the rank-local snapshot, and return it."""
        dry_run = self._validate_config()
        runtime = self._get_runtime()
        memory_profiler_module.memory_profiler.reset(
            None, global_rank=runtime.rank, tp_rank=0, dp_rank=0,
        )
        register_builtin_fake_ops()
        snapshot_path = self._snapshot_path(dry_run, runtime)
        self._target_device = resolve_target_device(dry_run.target_device)
        self._simulation_device = select_simulation_device(self._target_device)
        fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
        with simulation_runtime_context(self._simulation_device):
            return self._run_simulation(runtime, fake_mode, snapshot_path)


__all__ = ["HyperModelsDryRunRunner"]
