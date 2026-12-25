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
"""Aggregate trainer configuration tree.

Split from ``auto_models/trainer/config.py`` in stage 7 (05 §15.2.5);
class name, fields and defaults are unchanged.
"""

from dataclasses import dataclass, field, fields
from typing import Any, List, Literal, Optional

from hyper_parallel.models.build_options import CompileConfig, FSDP2Config
from hyper_parallel.models.pipeline import PipelineConfig
from hyper_parallel.components.checkpoint.config import CheckpointingConfig
from hyper_parallel.high_availability.config import HighAvailabilityConfig
from hyper_parallel.components.ops.catalog import builtin_registry

from hyper_parallel.trainer.config.monitor import MonitorConfig
from hyper_parallel.trainer.config.data import DataLoaderConfig, DatasetConfig
from hyper_parallel.auto_parallel.auto_offload.api.config import AutoOffloadConfig
from hyper_parallel.trainer.config.optimization import (
    MixedPrecisionConfig,
    OptimizerConfig,
)
from hyper_parallel.trainer.config.parallelism import (
    AcceleratorConfig,
    ActivationCheckpointConfig,
    PlanOverride,
)
from hyper_parallel.trainer.config.target import Target, _serialize_config_value
from hyper_parallel.trainer.config.stress_detect import StressDetectConfig
from hyper_parallel.trainer.config.dry_run import DryRunConfig
from hyper_parallel.trainer.config.training import (
    DebugConfig,
    MemoryConfig,
    ModelIntegrationConfig,
    ProfilingConfig,
    TrainingConfig,
)


@dataclass
class TrainerConfig:
    """Resolved component tree; runtime objects are built by the task trainer."""

    model: Target[Any]
    optimizer: OptimizerConfig

    lr_scheduler: Optional[Target[Any]] = None
    loss_fn: Optional[Target[Any]] = None
    # Final floating-point dtype after model weights are loaded or initialized
    # from scratch. None preserves the dtype produced by the initialization path.
    model_init_dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # parallelism configs
    accelerator: AcceleratorConfig = field(default_factory=AcceleratorConfig)
    fsdp_config: FSDP2Config = field(default_factory=FSDP2Config)
    plan_overrides: List[PlanOverride] = field(default_factory=list)
    mixed_precision: MixedPrecisionConfig = field(
        default_factory=MixedPrecisionConfig
    )
    activation_checkpoint: Optional[ActivationCheckpointConfig] = None
    auto_offload: AutoOffloadConfig = field(default_factory=AutoOffloadConfig)
    compile: CompileConfig = field(default_factory=CompileConfig)

    # data
    dataset: Optional[DatasetConfig] = None
    dataloader: Optional[DataLoaderConfig] = None
    packed_sequence: Optional[Any] = None

    checkpoint: CheckpointingConfig = field(default_factory=CheckpointingConfig)
    high_availability: HighAvailabilityConfig = field(default_factory=HighAvailabilityConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    model_integration: ModelIntegrationConfig = field(default_factory=ModelIntegrationConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    profiler: ProfilingConfig = field(default_factory=ProfilingConfig)
    stress_detect: StressDetectConfig = field(default_factory=StressDetectConfig)
    dry_run: Optional[DryRunConfig] = None
    """Simulation block. ``None`` means a real run; its presence enables the
    simulation and selects the fake backend. Fields default to level 1, rank 0
    and world size 8 (see ``hyper_parallel.trainer.config.dry_run``)."""
    magi: Optional[Any] = None
    peft: Optional[Any] = None
    ops: dict[str, str] = field(default_factory=dict)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)

    def _validate_auto_offload(self) -> None:
        """Validate offload combinations with compilation, PP, and activation swapping."""
        if not self.auto_offload.enable:
            return
        if self.compile.enabled or self.accelerator.pp_size > 1:
            raise ValueError("auto_offload requires eager training without pipeline parallelism")
        checkpoint = self.activation_checkpoint
        if (checkpoint is not None and checkpoint.mode in ("selective", "hybrid")
                and checkpoint.selective is not None and checkpoint.selective.swap_regions):
            raise ValueError("auto_offload cannot be combined with activation swapping")

    def _validate_pipeline(self) -> None:
        """Validate pipeline schedules, topology, and checkpoint export."""
        graph_mode = self.compile.selects_graph_compiler()
        if graph_mode and self.accelerator.vp_size > 1:
            raise ValueError("Graph compilation does not yet support vp_size > 1")
        pipeline_parallel = self.accelerator.pp_size > 1
        if self.compile.enabled and not graph_mode and pipeline_parallel:
            raise ValueError("compile is not supported together with pipeline parallelism")
        if self.pipeline.schedule == "mpipe":
            self._validate_mpipe(pipeline_parallel and not graph_mode)
        elif self.pipeline.schedule == "interleaved_1f1b" and not pipeline_parallel:
            raise ValueError("interleaved_1f1b requires pp_size > 1")
        self._validate_graph_pipeline_topology(graph_mode, pipeline_parallel)
        if self.checkpoint.save_hf_weights and pipeline_parallel:
            raise ValueError(
                "HF export cannot gather pipeline stages. Use "
                "checkpoint.save_ckpt for DCP"
            )

    def _validate_graph_pipeline_topology(
        self, graph_mode: bool, pipeline_parallel: bool
    ) -> None:
        """Encoder parallelism still requires a single pipeline stage."""
        if not (graph_mode and pipeline_parallel):
            return
        if self.accelerator.encoder_parallel.enabled:
            raise ValueError(
                "graph-mode pipeline parallelism cannot be combined with encoder "
                "parallelism, which requires pp_size=1"
            )

    def _validate_mpipe(self, eager_pipeline: bool) -> None:
        """Validate the eager-only MPipe VLM topology constraints."""
        if not eager_pipeline:
            raise ValueError("mpipe requires eager Trainer PP with pp_size > 1")
        if (self.accelerator.tp_size != 1 or self.accelerator.cp_size != 1
                or self.accelerator.encoder_parallel.enabled):
            raise ValueError("MPipe VLM training requires TP1, CP1 and encoder_parallel disabled")

    def _validate_dry_run(self) -> None:
        """Select the fake backend and run the refusals owned by this level.

        The levels patch different steps, so each level carries its own
        validation: level 1 only replaces peer-dependent runtime steps and
        refuses the settings below that need peers; level 0's FakeTensor
        patches have their own limits and validate themselves inside
        ``HyperModelsDryRunRunner``. Keeping the level branches explicit means
        a level never inherits another level's extra checks.
        """
        if self.dry_run is None:
            if self.training.backend == "fake":
                raise ValueError(
                    "training.backend='fake' is selected by the dry_run block and "
                    "must not be set on its own. Add a dry_run block (for example "
                    "--dry_run.rank_id=<rank>) to simulate one rank, or name a real "
                    "backend (nccl, hccl or gloo)."
                )
            return
        # Asking for a simulation *is* asking for the fake backend: the block only
        # says which rank of which world this process is, and a real collective
        # would immediately contradict it. A recipe names the backend its platform
        # really uses (hccl on Ascend, nccl on CUDA, gloo on CPU); every one of
        # them is upgraded in place.
        if self.training.backend != "fake":
            self.training.backend = "fake"
        if not isinstance(self.dry_run, DryRunConfig):
            # A resolved recipe always carries the typed block; the level-0
            # runner's legacy config, when constructed directly, has no level
            # and keeps the runner's own validation.
            return
        if self.dry_run.level == 1:
            self._validate_level_one_dry_run()

    def _validate_level_one_dry_run(self) -> None:
        """Reject level-1 settings whose patch set cannot supply peer values."""
        if self.accelerator.pp_size > 1:
            # A single fake process only stands for one pipeline stage, so a
            # "successful" run would silently mean stage 0 alone.
            raise ValueError(
                "training.backend='fake' supports pp_size == 1 only "
                f"(got accelerator.pp_size={self.accelerator.pp_size}). "
                "Pipeline-parallel questions need a real distributed run."
            )
        if self.accelerator.encoder_parallel.enabled:
            # The encoder batch transport exchanges batches through peers a
            # single fake process cannot supply; non-source buffers stay empty.
            raise ValueError(
                "accelerator.encoder_parallel.enabled=true is not supported with "
                "dry_run: the encoder batch transport needs peers; set "
                "encoder_parallel.enabled=false to simulate."
            )
        # Both settings ask for peers a dry run does not have: the async persist
        # child waits for one plan file per rank, and load balancing coordinates
        # the data pipeline across ranks.
        for setting, selected, fix in (
            ("checkpoint.is_async", self.checkpoint.is_async,
             "set checkpoint.is_async=false"),
            (
                "dataloader.load_balance",
                self.dataloader is not None and self.dataloader.load_balance is not None,
                "remove dataloader.load_balance",
            ),
        ):
            if selected:
                raise ValueError(
                    f"{setting} needs peers that a dry run does not have: {fix}, "
                    "or remove the dry_run block."
                )
        # Loading matches read plans across every rank of the job, and a dry run
        # is a single process: what it would read back is undefined.
        if self.checkpoint.restore_from is not None:
            raise ValueError(
                "checkpoint.restore_from cannot be used with dry_run: loading "
                "matches read plans across every rank of the job, and a dry run "
                "is one process. Remove checkpoint.restore_from to simulate, or "
                "run for real."
            )

    def __post_init__(self) -> None:
        """Validate combinations that span multiple config sections."""
        builtin_registry.validate_selections(self.ops)
        self._validate_dry_run()
        if (
            self.compile.enabled
            and not self.compile.selects_graph_compiler()
            and self.activation_checkpoint is not None
            and self.activation_checkpoint.mode != "off"
        ):
            raise ValueError(
                "compile.enabled=true is not supported with activation_checkpoint.mode="
                f"{self.activation_checkpoint.mode}"
            )
        self._validate_auto_offload()
        self._validate_pipeline()
        reduce_dtype = self.fsdp_config.mix_precision.reduce_dtype
        if self.optimizer.fp32_main_params and reduce_dtype != "float32":
            raise ValueError(
                "optimizer.fp32_main_params=true requires "
                "fsdp_config.mix_precision.reduce_dtype='float32'; "
                f"got {reduce_dtype!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the resolved trainer configuration for logging."""
        return {
            config_field.name: _serialize_config_value(
                getattr(self, config_field.name)
            )
            for config_field in fields(self)
        }


def save_configs(config: TrainerConfig, output_dir: str) -> None:
    """Accept trainer config persistence requests without writing files.

    Args:
        config: Resolved trainer configuration.
        output_dir: Intended configuration output directory.
    """
    del config, output_dir
