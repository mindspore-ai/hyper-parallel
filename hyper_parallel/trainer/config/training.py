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
"""Training-loop, memory, integration, and profiler configuration sections."""

from dataclasses import dataclass, field
from typing import Literal, Optional

from hyper_parallel.components.quantization.config import LowPrecisionConfig


@dataclass
class MfuConfig:
    """Opt-in model-FLOPs utilization reporting with the PaLM formula.

    ``enabled`` adds per-device achieved model TFLOPS to the step metrics and
    the progress line. MFU — and HFU, when every decoder layer is recomputed
    and/or an extra executed-work term is declared — is reported only when
    ``peak_tflops_per_device`` states the device's dense peak for the
    training precision; no peak is assumed.

    ``hfu_extra_tflops_per_step`` is an operator-derived per-device estimate
    of additional executed work per step (optimizer Newton–Schulz iterations,
    router fix-ups, selective recompute), in TFLOPs, added to the HFU
    numerator; record its derivation wherever the run is reported.

    The ``target_*`` fields turn acceptance requirements into verdicts:
    utilizations and throughput are met at or above their target, step time
    at or below. Every logged step is judged, and the training-end summary
    states each target's mean, met-step count, and verdict. Utilization
    targets require the peak; an HFU target additionally requires full
    recompute or the extra term, or it could never be measured.

    See ``docs/trainer_mfu_reporting.md`` for the reported metrics, the
    convention behind them and the cases that report nothing.
    """

    enabled: bool = False
    peak_tflops_per_device: Optional[float] = None
    hfu_extra_tflops_per_step: Optional[float] = None
    target_mfu_percent: Optional[float] = None
    target_hfu_percent: Optional[float] = None
    target_tokens_per_s_per_device: Optional[float] = None
    target_step_time_s: Optional[float] = None


@dataclass
class TrainingConfig:
    """Training-loop parameters exposed by the initial YAML schema."""

    train_iters: Optional[int] = None
    train_samples: Optional[int] = None
    epochs: Optional[int] = None
    max_steps: Optional[int] = None
    """Online optimizer-step limit per epoch; used together with ``epochs``."""
    lr_scheduler_iters: Optional[int] = None
    eval_iters: int = 0

    global_batch_size: int = 8
    micro_batch_size: int = 1

    backend: Literal["nccl", "hccl", "gloo", "fake"] = "nccl"
    """Distributed backend. "fake" replaces collectives with local no-ops
    while compute stays real; the world size is ``WORLD_SIZE`` and pp_size must
    be 1. It is not written by hand: enabling the ``dry_run`` block upgrades
    whatever real backend the recipe names (``hccl`` on Ascend, ``nccl``/``gloo``
    elsewhere) to "fake", and "fake" without that block is rejected."""
    max_grad_norm: float = 1.0
    init_device: Literal["meta", "cpu", "cuda", "npu"] = "meta"
    loss_aggregation: Literal["token_weighted", "rank_average"] = "token_weighted"
    seed: Optional[int] = None
    enable_full_determinism: bool = False
    gc_steps: int = 0
    empty_cache_steps: int = 0
    empty_cache_before_backward: bool = False
    eval_steps: int = 0
    eval_epochs: int = 0
    logging_steps: int = 1
    low_precision: LowPrecisionConfig = field(default_factory=LowPrecisionConfig)
    mfu: MfuConfig = field(default_factory=MfuConfig)

    def __post_init__(self) -> None:
        """Keep explicit epoch plans separate from legacy global run limits."""

        if self.epochs is None and self.max_steps is None:
            return

        for name in ("epochs", "max_steps"):
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"training.{name} must be a positive integer; configure epochs and max_steps together")

        if self.train_iters is not None or self.train_samples is not None:
            raise ValueError("training.epochs/max_steps cannot be combined with train_iters/train_samples")


@dataclass
class DebugConfig:
    """Independent Trainer-side FSDP runtime diagnostics."""

    check_fsdp_runtime: bool = False


@dataclass
class ModelIntegrationConfig:
    """Enable model-integration checks at one well-defined lifecycle scope.

    ``build`` validates the final module tree, sharding ownership, data
    contract, optimizer layout, and checkpoint coverage. ``runtime`` includes
    those checks and records one-step input, gradient, shared-state, and layout
    evidence. Output location and probe selection are framework policy rather
    than user-tunable training semantics.
    """

    mode: Literal["off", "build", "runtime"] = "off"

    def __post_init__(self) -> None:
        """Reject ambiguous validation scopes at the configuration boundary."""
        if self.mode not in ("off", "build", "runtime"):
            raise ValueError(
                "model_integration.mode must be one of: off, build, runtime"
            )


@dataclass
class MemoryConfig:
    """Configure allocator memory-history snapshots during training.

    Args:
        enable: Whether allocator history recording is enabled.
        start_step: First session-relative step included in the snapshot; zero includes model construction.
        end_step: Last session-relative step included in the snapshot.
        save_path: Directory used for snapshot files.
        dump_ranks: Global ranks that write snapshot files.
        stacks: Stack information recorded by the allocator.
        mem_info: Whether peak allocator statistics are logged before each step.
    """

    enable: bool = False
    start_step: int = 1
    end_step: int = 2
    save_path: str = "./memory_snapshot"
    dump_ranks: list[int] = field(default_factory=lambda: [0])
    stacks: Literal["python", "all"] = "all"
    mem_info: bool = False


@dataclass
class ProfilingAnalysisConfig:
    """Configure Ascend NPU trace analysis after collection.

    Args:
        enable: Whether collected data is automatically analyzed.
        async_mode: Whether automatic analysis runs asynchronously; ignored when disabled.
    """

    enable: bool = True
    async_mode: bool = False


@dataclass
class ProfilingConfig:
    """Configure bounded PyTorch profiler collection during training.

    HyperParallel groups these options under ``TrainerConfig.profiler``, so
    their names describe only the option itself rather than repeating a
    ``profile_`` prefix.

    Args:
        enable: Whether profiler collection is enabled.
        start_step: First training step included in the profile.
        stop_step: Last training step included in the profile.
        warmup_steps: Number of warmup steps immediately before ``start_step``; must be smaller than it.
        memory: Whether tensor memory events are collected.
        rank_ids: Explicit ranks that collect a profile. ``None`` or an empty list selects all ranks.
        output_path: Output root. Each rank writes under ``profile/rank_<rank>``.
        level: Ascend collection level, from 0 through 2. ``None`` selects level 0.
        with_stack: Whether Python stack traces are collected.
        data_simplification: Whether torch-npu removes selected auxiliary CANN data after export.
        analysis: Ascend NPU automatic trace analysis options; ignored on CPU/CUDA.
    """

    enable: bool = False
    start_step: int = 1
    stop_step: int = 10
    warmup_steps: int = 0
    memory: bool = True
    rank_ids: Optional[list[int]] = None
    output_path: Optional[str] = None
    level: Optional[int] = 1
    with_stack: bool = False
    data_simplification: bool = False
    analysis: ProfilingAnalysisConfig = field(default_factory=ProfilingAnalysisConfig)
