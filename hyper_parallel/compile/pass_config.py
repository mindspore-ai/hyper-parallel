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
"""
Parallel Configuration - Graph-mode parallel configuration.

Pure configuration dataclass: no environment probes. Whether FSDP actually
runs is decided by ``fsdp_enabled`` here (the user's intent) AND the runtime
distributed guard inside ``FSDPPass`` (which still early-returns on
``world_size == 1``). The previous ``fsdp_enabled`` property returned
``dist.is_initialized() and world_size > 1`` — that turned on FSDP whenever
distributed was initialized, leaving no way to run pure-TP / pure-PP graph
mode. The explicit field fixes that. Pipeline-parallel (``pp_enabled``)
follows the same contract: intent here, runtime guard in ``PpPass``.

Note:
    TP / SP / LP are deliberately NOT configurable here: their collectives
    are baked into module boundary forwards by the automodel flow (shared
    with eager mode), and no graph pass consumes them. ``PassConfig`` only
    drives what the graph passes actually execute.
"""

__all__ = [
    "PassConfig",
    "GradientReduction",
    "PP_SCHEDULES",
    "INDUCTOR_MODES",
    "INDUCTOR_BACKENDS",
    "ACLGRAPH_MODES",
    "DP_MODES",
    "AC_MODES",
    "normalize_dp_mode",
    "build_pass_config_from_trainer_config",
]

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple


# Pipeline schedule names accepted by ``pp_schedule``. Kept torch-free here so
# the config dataclass stays importable anywhere; ``pp_schedule``'s registry
# (which does import torch) must expose exactly these keys.
PP_SCHEDULES = ("gpipe", "1f1b", "interleaved_1f1b", "vpp")

# Backend compilation modes for the terminal ``InductorPass``:
#   "off"      - no Inductor compilation (graph runs as plain FX nodes)
#   "regional" - compile tagged compute regions; collectives and
#                side-effectful nodes stay eager (see InductorPass)
#   "full"     - compile the whole joint graph as one Inductor region
INDUCTOR_MODES = ("off", "regional", "full")

# Inductor backend selection for terminal compilation. ``default`` keeps the
# running torch/torch_npu device backend; ``dvm`` requires torch_npu's DVM
# Inductor backend to have been selected via ``TORCHINDUCTOR_NPU_BACKEND=dvm``
# before torch_npu was imported.
INDUCTOR_BACKENDS = ("default", "dvm")

ACLGRAPH_MODES = ("off", "static", "dynamic")

# Schedule names that can drive multiple virtual stages per physical rank.
_INTERLEAVED_SCHEDULES = ("interleaved_1f1b", "vpp")

# Data-parallel modes, mirroring simplefsdp's ``data_parallel`` modes:
#   "fsdp" -> fully_shard        (Shard(0) on the fsdp axis)
#   "ddp"  -> replicate          (Replicate; grads all-reduced)
#   "hsdp" -> hybrid_shard       (Replicate x Shard(0); rs + all-reduce)
DP_MODES = ("fsdp", "ddp", "hsdp")

# simplefsdp / fully_shard spellings accepted as aliases.
_DP_MODE_ALIASES = {
    "fully_shard": "fsdp",
    "replicate": "ddp",
    "hybrid_shard": "hsdp",
}

# Static-graph activation-memory modes mirror ``ActivationCheckpointConfig``:
#   "off"       - save every forward activation (no recompute pass)
#   "full"      - recompute every checkpoint-scoped module op in backward
#   "selective" - eager-aligned target selection: recompute only the declared
#                 module/region targets, save everything else
#   "hybrid"    - full recompute and selective targets on disjoint layers
AC_MODES = ("off", "full", "selective", "hybrid")


def normalize_dp_mode(mode: str) -> str:
    """Return the canonical DP mode for ``mode`` (accepts simplefsdp aliases).

    Args:
        mode: Requested DP mode spelling.

    Returns:
        The canonical ``DP_MODES`` entry.

    Raises:
        ValueError: When ``mode`` is not a string or is unknown.
    """
    if not isinstance(mode, str):
        raise ValueError(f"dp_mode must be a string, got {type(mode).__name__}")
    key = mode.strip().lower()
    return _DP_MODE_ALIASES.get(key, key)


@dataclass(frozen=True)
class GradientReduction:
    """Reduction operation and a divisor independent of the communication mesh.

    The divisor is applied before communication, matching eager FSDP's
    reduction-precision scaling and its singleton-group behavior.
    """

    reduce_op: Literal["avg", "sum"] = "avg"
    divisor: int = 1

    def __post_init__(self) -> None:
        if self.reduce_op not in ("avg", "sum"):
            raise ValueError("Gradient reduction must be 'avg' or 'sum'")
        if isinstance(self.divisor, bool) or not isinstance(self.divisor, int) or self.divisor < 1:
            raise ValueError("Gradient divisor must be a positive integer")

    @property
    def scale(self) -> Optional[float]:
        """Return the pre-reduction multiplier, or None for an identity scale."""
        return 1.0 / self.divisor if self.divisor > 1 else None



@dataclass
class PassConfig:
    """Parallel configuration for graph-mode FSDP (+ optional TP / SP / PP) training.

    Attributes:
        enable_overlap: Drive ``AutoOverlapPass`` to move ``wait_tensor`` for
            communication/compute overlap.
        fsdp_bucketing: Fuse compatible FSDP all-gathers and reduce-scatters before
            overlap. Python-only, disabled by default; configure before compilation.
        fsdp_bucket_modules: Optional module FQN groups, produced by
            ``build_module_bucket_plans`` or supplied as a list of paths/groups.
            None groups by immediate parameter parents; an empty list selects nothing.
            All ranks in each FSDP group must use the same configuration.
        fsdp_allgather_prefetch: Prefetch forward/backward FSDP all-gathers
            and delay their wait/view nodes independently of enable_overlap.
        fsdp_overlap_grad_reduce: Advance backward reduce-scatter launches and
            delay their waits independently of parameter prefetch and enable_overlap.
        max_in_flight_gb: GiB of early FSDP all-gather replicas before first use,
            shared across anchors in each phase. Uses PyTorch's overlap scheduler
            naming and binary units. Zero disables early launches, not wait sinking.
        fsdp_enabled: Drive ``FSDPPass`` (data-parallel partitioning: parameter
            all_gather + gradient reduction + live-model sharding, selected by
            ``dp_mode``). ``False`` skips data parallelism entirely — set this
            for pure-TP / pure-PP graph-mode runs. ``FSDPPass`` itself still
            early-returns when distributed is not initialized or
            ``world_size == 1``, so single-card runs are a no-op regardless.
        fsdp_reshard_after_forward: Drive the FSDP reshard optimization.
            When ``True`` (default, matching FSDP's ``reshard_after_forward``)
            ``FSDPPass`` sinks each param's all_gather to its first forward
            use, frees the replicated full parameter once its last forward
            reader is done, and — when the backward still needs it — inserts a
            fresh all_gather plus a rematerialization of the saved forward
            views just before the first backward consumer. Peak memory then
            tracks the forward working set instead of the sum of all
            replicated parameters. Set ``False`` to keep every gathered
            parameter resident for the whole joint graph (previous behavior).
        fsdp_degree: Size of the FSDP group. ``None`` (default) means
            "resolve at runtime": the trainer back-fills it from the
            automodel ``MeshContext`` (TP+FSDP hybrid, where the FSDP group
            is a proper sub-group of the world), and ``FSDPPass`` falls back
            to ``world_size`` for the FSDP-only path. Mutating this after
            construction is supported but discouraged — prefer passing the
            resolved degree at construction time (see ``GraphTrainer``).
            For ``dp_mode="hsdp"`` this is the *shard* axis degree.
        dp_mode: Data-parallel mode, one of ``DP_MODES``: ``"fsdp"``
            (fully_shard, the default), ``"ddp"`` (replicate; no parameter
            sharding, gradients all-reduced), or ``"hsdp"`` (hybrid_shard;
            parameters replicated on the ``dp_replicate`` axis and sharded on
            the ``fsdp`` axis, gradients reduce-scattered then all-reduced).
            simplefsdp spellings ``"fully_shard"`` / ``"replicate"`` /
            ``"hybrid_shard"`` are accepted as aliases and normalized.
        dp_replicate_degree: Size of the replicate axis for ``"ddp"`` /
            ``"hsdp"``. ``None`` means "resolve at runtime" (from the mesh,
            or ``world_size // fsdp_degree`` for HSDP / ``world_size`` for
            DDP). Kept separate from ``fsdp_degree`` (the shard axis) so an
            HSDP mesh is unambiguous.
        pp_enabled: Drive ``PpPass`` (pipeline-parallel graph split). When
            ``True`` the joint fwd+bwd graph is sliced to this rank's stage
            along module-FQN boundaries declared in ``GraphParallelPlan``, cross-stage
            activations are exchanged via P2P ``isend``/``irecv``, and a
            self-contained pipeline schedule is installed as a ``call_module``
            stub inside the rewritten graph, so the trainer needs no PP
            wiring. ``PpPass`` early-returns when distributed is not
            initialized or ``world_size == 1``.
        pp_degree: Number of pipeline-parallel ranks (physical stages).
            ``None`` means "resolve at runtime": pure-PP resolves it from
            ``world_size``; the PP+DP hybrid resolves it from the 2-D
            ``(pp, DP)`` mesh built by ``GraphCompiler._init_pp_dp_mesh``
            (which also back-fills ``fsdp_degree`` /
            ``dp_replicate_degree``), subject to
            ``pp_degree * dp_degree == world_size``.
        pp_chunks: Number of virtual pipeline stages per physical rank.
            ``1`` (default) is the classic single-stage-per-rank layout used
            by ``"gpipe"`` / ``"1f1b"``. Values ``> 1`` enable VPP
            (interleaved 1F1B): the model is split into
            ``pp_degree * pp_chunks`` virtual stages, rank ``r`` owns virtual
            stages ``r, r + pp_degree, ...``, and the ``"interleaved_1f1b"``
            schedule pipelines the virtual stages. Requires
            ``pp_schedule`` to be an interleaved schedule.
        pp_microbatch_size: Number of samples per microbatch for the
            pipeline schedule. The per-step batch size (the leading dim of
            the trainer's input tensor) must be divisible by this. ``1`` means
            one sample per microbatch (maximum pipeline concurrency, most
            P2P traffic); larger values trade bubble size for fewer P2P
            round-trips.
        pp_schedule: Pipeline schedule name, one of ``PP_SCHEDULES``.
            ``"gpipe"`` (default) runs all forwards before all backwards
            (simplest ordering, largest bubble). ``"1f1b"`` interleaves one
            backward per forward in steady state, shrinking the pipeline
            bubble and freeing each microbatch's activations as soon as its
            backward runs (GPipe retains all of them until the sweep ends);
            it requires ``num_microbatches >= pp_degree``.
            ``"interleaved_1f1b"`` (alias ``"vpp"``) is the VPP schedule: it
            supports ``pp_chunks > 1`` virtual stages per rank and uses the
            classic interleaved-1F1B warmup / steady / cooldown order.
            ``PpPass`` resolves the name to a schedule class via
            ``pp_schedule.get_schedule_class``.
        inductor_mode: Terminal backend compilation for the joint graph, one
            of ``INDUCTOR_MODES``. ``"off"`` (default) runs the graph as
            plain FX nodes; ``"regional"`` compiles tagged compute regions
            with TorchInductor while keeping communication collectives and
            side-effectful nodes (e.g. the FSDP reshard storage free) eager;
            ``"full"`` compiles the whole joint graph as one region. Both
            compiling modes force ``eager_numerics.division_rounding`` on
            torch builds that provide it (2.11+) so compiled code stays
            bitwise-equal to eager, and restore the positional calling
            convention afterwards. Requires a torch with Inductor. With
            pipeline parallel enabled, ``PpPass`` runs first and this pass
            compiles each stage's forward/backward subgraph
            independently (both modes); cross-stage fusion is inherently
            impossible because the schedule's P2P sits between the stages.
        inductor_backend: Inductor backend to use for terminal compilation, one
            of ``INDUCTOR_BACKENDS``. ``"default"`` keeps the running
            torch/torch_npu device backend. ``"dvm"`` selects torch_npu's DVM
            backend and requires ``inductor_mode`` to be ``"regional"`` or
            ``"full"``, torch >= 2.10, and ``TORCHINDUCTOR_NPU_BACKEND=dvm``
            set before ``torch_npu`` is imported. Graph mode only declares DVM
            support for torch 2.10+; older builds keep the default backend.
        inductor_configs: Optional Inductor config overrides passed to the
            compiled regions (keys validated by ``torch._inductor.config``),
            e.g. ``{"reorder_for_peak_memory": True}``. ``"full"`` mode
            always sets ``reorder_for_peak_memory=True`` unless overridden.
        ac_mode: Static-graph activation-memory mode for
            ``ActivationCheckpointPass`` and ``CpuOffloadPass``, one of
            ``AC_MODES``. It mirrors ``ActivationCheckpointConfig.mode``.
            ``"full"`` recomputes selected layers except exact full save/swap
            exclusions; ``"selective"`` applies exact recompute/swap targets;
            ``"hybrid"`` combines both on disjoint layers.
        ac_full_save_regions: Layer-relative modules excluded from full
            recompute and retained on device.
        ac_full_swap_regions: Layer-relative modules excluded from full
            recompute and offloaded by ``CpuOffloadPass``.
        ac_full_group_swap: The trainer full-swap copy-fusion preference.
            Graph mode records it but issues individual ``ao::`` transfers.
        ac_full_cpu_pool_mb: Optional host-memory capacity for the full-swap
            domain, in MiB.
        ac_selective_recompute_regions: Layer-relative selective recompute
            targets as ``(module_path, layer_indices)`` pairs, mirroring
            ``activation_checkpoint.selective.recompute``. Selective and
            hybrid modes may set this.
        ac_selective_recompute_modules: Model-root-relative selective recompute
            module paths, mirroring model-level selective ``recompute``
            targets.
        ac_selective_swap_regions: Layer-relative selective swap targets.
        ac_selective_group_swap: The trainer selective-swap copy-fusion
            preference. Graph mode records it but issues individual transfers.
        ac_selective_cpu_pool_mb: Optional host-memory capacity for the
            selective-swap domain, in MiB.
        ac_layer_count: Optional layer selector: checkpoint only the first
            ``ac_layer_count`` discovered transformer blocks (the same
            HuggingFace-marker discovery the eager path uses). Mutually
            exclusive with ``ac_layer_indices`` and with target-based
            ``"selective"``.
        ac_layer_indices: Optional explicit zero-based indices into the
            discovered transformer blocks; only nodes inside the selected
            blocks recompute. Mutually exclusive with ``ac_layer_count`` and
            with target-based ``"selective"``.
        ac_save_forward_all_gather: Save forward (TP/SP/CP) all-gathers instead
            of replaying them during backward recompute. Graph-mode only;
            defaults to ``True``, so static-graph recompute does not duplicate
            a forward collective. FSDP parameter all-gathers are inserted after
            this pass and are unaffected. Set ``False`` to replay the
            all-gather, trading communication for less retained memory.
        offload_budget_gb: Host-memory budget, in GiB per rank, for activations
            selected by ``CpuOffloadPass``. Tensors are selected largest-first
            until the budget is exhausted; ``0`` means unlimited. A configured
            trainer ``cpu_pool`` is an additional per-swap-domain limit.
        offload_prefetch_n_layers: Move each backward reload this many swap
            regions earlier to overlap H2D copies with preceding backward
            compute. ``0`` keeps the reload immediately before its consumer.
            Graph-mode only.
        aclgraph_mode: NPU joint-graph capture: ``"off"`` (default),
            ``"static"`` (reject changed replay inputs), or ``"dynamic"``
            (coordinate recapture across ranks). Host work stays eager.
            Requires Inductor compilation and PP to be disabled.
        aclgraph_max_capture_regions: Maximum number of captured device regions.
            Zero preserves every eligible region. Positive values retain the
            largest regions by FX node count and leave the rest eager.
        aclgraph_min_capture_nodes: Minimum FX node count for a complete device
            region after storage-free admission. Smaller regions stay eager
            before applying the maximum region budget. Zero disables this filter.

    Note:
        ``fsdp_enabled`` / ``pp_enabled`` no longer probe
        ``torch.distributed``. The distributed-initialized check moved into
        the respective passes' ``run`` (their original location) so this
        dataclass stays torch-free and importable anywhere.
    """

    enable_overlap: bool = True
    fsdp_enabled: bool = True
    fsdp_reshard_after_forward: bool = True
    fsdp_degree: Optional[int] = None
    dp_mode: str = "fsdp"
    dp_replicate_degree: Optional[int] = None
    pp_enabled: bool = False
    pp_degree: Optional[int] = None
    pp_chunks: int = 1
    pp_microbatch_size: int = 1
    pp_schedule: str = "gpipe"
    fsdp_bucketing: bool = False
    fsdp_bucket_modules: Optional[
        list[str | list[str]] | tuple[tuple[str, ...], ...]
    ] = None
    fsdp_allgather_prefetch: bool = True
    fsdp_overlap_grad_reduce: bool = True
    max_in_flight_gb: float = 0.25
    inductor_mode: str = "off"
    inductor_backend: str = "default"
    inductor_configs: Optional[Dict[str, Any]] = None
    ac_mode: str = "off"
    ac_layer_count: Optional[int] = None
    ac_layer_indices: Optional[List[int]] = None
    ac_full_save_regions: Optional[List[Tuple[str, List[int]]]] = None
    ac_full_swap_regions: Optional[List[Tuple[str, List[int]]]] = None
    ac_full_group_swap: bool = True
    ac_full_cpu_pool_mb: Optional[int] = None
    ac_selective_recompute_regions: Optional[List[Tuple[str, List[int]]]] = None
    ac_selective_recompute_modules: Optional[List[str]] = None
    ac_selective_swap_regions: Optional[List[Tuple[str, List[int]]]] = None
    ac_selective_group_swap: bool = True
    ac_selective_cpu_pool_mb: Optional[int] = None
    ac_save_forward_all_gather: bool = True
    offload_budget_gb: float = 64.0
    offload_prefetch_n_layers: int = 1
    aclgraph_mode: str = "off"
    aclgraph_max_capture_regions: int = 0
    aclgraph_min_capture_nodes: int = 0

    def __post_init__(self) -> None:
        self.dp_mode = normalize_dp_mode(self.dp_mode)
        self.validate()

    def validate(self) -> None:
        """Sanity-check invariants; also re-run after manual field mutation.

        Raises:
            ValueError: On a non-positive explicit ``fsdp_degree`` /
                ``pp_degree``, a non-positive ``pp_microbatch_size``, an
                unknown ``pp_schedule`` / ``dp_mode``, or a non-positive
                ``dp_replicate_degree``, or ``pp_chunks > 1`` with a
                non-interleaved schedule, or an invalid activation
                checkpointing mode / layer selector.
        """
        self._validate_flags()
        self._validate_dp()
        self._validate_pp()
        self._validate_ac()
        self._validate_offload()
        self._validate_aclgraph()

    @property
    def ac_recompute_enabled(self) -> bool:
        """Return whether the activation configuration selects recompute."""
        if self.ac_mode in ("full", "hybrid"):
            return True
        return bool(
            self.ac_selective_recompute_regions
            or self.ac_selective_recompute_modules
        )

    @property
    def ac_swap_enabled(self) -> bool:
        """Return whether the activation configuration selects graph swap."""
        return bool(self.ac_full_swap_regions or self.ac_selective_swap_regions)

    def _validate_ac(self) -> None:
        """Validate the activation checkpointing mode and layer selectors."""
        if not isinstance(self.ac_mode, str) or self.ac_mode not in AC_MODES:
            raise ValueError(f"ac_mode must be one of {AC_MODES}, got {self.ac_mode!r}")
        if not isinstance(self.ac_save_forward_all_gather, bool):
            raise ValueError("ac_save_forward_all_gather must be a bool")
        self._validate_ac_layer_count()
        self._validate_ac_layer_indices()
        if self.ac_layer_count is not None and self.ac_layer_indices is not None:
            raise ValueError(
                "ac_layer_count and ac_layer_indices are mutually exclusive; "
                "set exactly one"
            )
        self._validate_ac_full()
        self._validate_ac_selective()

    def _validate_ac_full(self) -> None:
        """Validate full recompute and exclusion targets."""
        regions = self.ac_full_save_regions or ()
        swap_regions = self.ac_full_swap_regions or ()
        if self.ac_mode not in ("full", "hybrid"):
            if regions or swap_regions:
                raise ValueError(
                    "ac_full_save_regions / ac_full_swap_regions require "
                    "ac_mode='full' or 'hybrid'"
                )
            if self.ac_layer_count is not None or self.ac_layer_indices is not None:
                raise ValueError(
                    "ac_layer_count / ac_layer_indices require ac_mode='full' or 'hybrid'"
                )
            return
        if self.ac_mode == "hybrid" and (
            self.ac_layer_count is None and self.ac_layer_indices is None
        ):
            raise ValueError(
                "ac_mode='hybrid' requires ac_layer_count or ac_layer_indices "
                "for its full recompute layers"
            )
        for region in (*regions, *swap_regions):
            self._validate_selective_region(region)
        self._validate_unique_region_paths(regions, "ac_full_save_regions")
        self._validate_unique_region_paths(swap_regions, "ac_full_swap_regions")
        self._validate_region_conflicts(
            regions,
            swap_regions,
            "ac_full_save_regions and ac_full_swap_regions",
        )
        self._validate_nested_regions(
            (*regions, *swap_regions),
            "ac_full_save_regions / ac_full_swap_regions",
        )
        selected = set(self.ac_layer_indices or ())
        if self.ac_layer_count is not None:
            selected = set(range(self.ac_layer_count))
        if self.ac_layer_indices is not None or self.ac_layer_count is not None:
            outside = sorted(
                layer_index
                for _, layer_indices in (*regions, *swap_regions)
                for layer_index in layer_indices
                if layer_index not in selected
            )
            if outside:
                raise ValueError(
                    "full save/swap regions select layers outside the full "
                    "recompute layers: "
                    f"{outside}"
                )

    def _validate_ac_selective(self) -> None:
        """Validate eager-aligned selective module/region targets."""
        regions = self.ac_selective_recompute_regions
        modules = self.ac_selective_recompute_modules
        swap_regions = self.ac_selective_swap_regions
        if modules is not None and not isinstance(modules, list):
            raise ValueError(
                "ac_selective_recompute_modules must be None or a list of "
                "exact dotted module paths"
            )
        if self.ac_mode not in ("selective", "hybrid"):
            if regions is not None or modules is not None or swap_regions is not None:
                raise ValueError(
                    "ac_selective_recompute_regions / "
                    "ac_selective_recompute_modules / ac_selective_swap_regions "
                    "require ac_mode='selective' or 'hybrid'"
                )
            return
        if self.ac_mode == "selective" and (
            self.ac_layer_count is not None or self.ac_layer_indices is not None
        ):
            raise ValueError(
                "ac_mode='selective' selects layers through its targets; "
                "ac_layer_count / ac_layer_indices are not allowed"
            )
        if not regions and not modules and not swap_regions:
            raise ValueError(
                f"ac_mode={self.ac_mode!r} requires at least one selective "
                "recompute or swap target"
            )
        for region in regions or ():
            self._validate_selective_region(region)
        for region in swap_regions or ():
            self._validate_selective_region(region)
        for module_path in modules or ():
            self._validate_selective_module(module_path)
        self._validate_unique_region_paths(
            regions or (),
            "ac_selective_recompute_regions",
        )
        self._validate_unique_region_paths(
            swap_regions or (),
            "ac_selective_swap_regions",
        )
        self._validate_unique_module_paths(
            modules or (),
            "ac_selective_recompute_modules",
        )
        self._validate_region_conflicts(
            regions or (),
            swap_regions or (),
            "ac_selective_recompute_regions and ac_selective_swap_regions",
        )
        self._validate_nested_regions(
            (*(regions or ()), *(swap_regions or ())),
            "ac_selective_recompute_regions / ac_selective_swap_regions",
        )
        if self.ac_mode == "hybrid":
            full_layers = set(self.ac_layer_indices or range(self.ac_layer_count or 0))
            overlap = sorted(
                full_layers
                & {
                    layer_index
                    for _, layer_indices in (*(regions or ()), *(swap_regions or ()))
                    for layer_index in layer_indices
                }
            )
            if overlap:
                raise ValueError(
                    "ac_mode='hybrid' requires disjoint full and selective layers; "
                    f"overlap={overlap}"
                )

    @staticmethod
    def _validate_region_conflicts(
        left: Any,
        right: Any,
        fields: str,
    ) -> None:
        """Reject identical layer/path targets across two region sets."""
        left_pairs = {
            (layer_index, module_path)
            for module_path, layer_indices in left
            for layer_index in layer_indices
        }
        right_pairs = {
            (layer_index, module_path)
            for module_path, layer_indices in right
            for layer_index in layer_indices
        }
        conflicts = sorted(left_pairs & right_pairs)
        if conflicts:
            raise ValueError(f"{fields} conflict on {conflicts[0]}")

    @staticmethod
    def _validate_nested_regions(regions: Any, fields: str) -> None:
        """Reject ancestor/descendant region targets on the same layer."""
        by_layer: Dict[int, List[str]] = {}
        for module_path, layer_indices in regions:
            for layer_index in layer_indices:
                by_layer.setdefault(layer_index, []).append(module_path)
        for layer_index, module_paths in by_layer.items():
            for index, module_path in enumerate(module_paths):
                for other_path in module_paths[index + 1:]:
                    if module_path.startswith(
                        f"{other_path}."
                    ) or other_path.startswith(f"{module_path}."):
                        raise ValueError(
                            f"{fields} have nested targets on layer {layer_index}: "
                            f"{module_path!r} and {other_path!r}"
                        )

    @staticmethod
    def _validate_unique_region_paths(regions: Any, field: str) -> None:
        """Reject one layer-relative path declared more than once."""
        paths = [module_path for module_path, _ in regions]
        duplicate = next(
            (path for index, path in enumerate(paths) if path in paths[:index]),
            None,
        )
        if duplicate is not None:
            raise ValueError(f"{field} contains duplicate module path {duplicate!r}")

    @staticmethod
    def _validate_unique_module_paths(module_paths: Any, field: str) -> None:
        """Reject duplicate or nested model-root module targets."""
        paths = list(module_paths)
        for index, module_path in enumerate(paths):
            if module_path in paths[:index]:
                raise ValueError(
                    f"{field} contains duplicate module path {module_path!r}"
                )
            for other_path in paths[index + 1:]:
                if module_path.startswith(
                    f"{other_path}."
                ) or other_path.startswith(f"{module_path}."):
                    raise ValueError(
                        f"{field} has nested targets {module_path!r} and "
                        f"{other_path!r}"
                    )

    @staticmethod
    def _validate_selective_region(region: Any) -> None:
        """Validate one ``(module_path, layer_indices)`` selective target."""
        if not isinstance(region, (list, tuple)) or len(region) != 2:
            raise ValueError(
                "activation regions must be a non-empty list of "
                f"(module_path, layer_indices) pairs, got {region!r}"
            )
        module_path, layer_indices = region
        if not PassConfig._is_exact_module_path(module_path):
            raise ValueError(
                "activation region entry must name an exact dotted module path, "
                f"got {region!r}"
            )
        if not isinstance(layer_indices, (list, tuple)) or not layer_indices:
            raise ValueError(
                "ac_selective_recompute_regions entry must list layer indices, "
                f"got {region!r}"
            )
        for index in layer_indices:
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError(
                    "activation region layer indices must be "
                    f"non-negative integers, got {region!r}"
                )
        if len(set(layer_indices)) != len(layer_indices):
            raise ValueError(
                "activation region layer indices must not contain duplicates, "
                f"got {region!r}"
            )

    @staticmethod
    def _validate_selective_module(module_path: Any) -> None:
        """Validate one model-root selective module target."""
        if not PassConfig._is_exact_module_path(module_path):
            raise ValueError(
                "ac_selective_recompute_modules must be a non-empty list of "
                f"exact dotted module paths, got {module_path!r}"
            )

    @staticmethod
    def _is_exact_module_path(module_path: Any) -> bool:
        """Return whether a value is an exact normalized dotted module path."""
        return (
            isinstance(module_path, str)
            and bool(module_path)
            and module_path == module_path.strip()
            and all(module_path.split("."))
            and not any(character in module_path for character in "*?[]")
        )

    def _validate_ac_layer_count(self) -> None:
        """Validate the optional prefix layer selector."""
        if self.ac_layer_count is not None and (
            isinstance(self.ac_layer_count, bool)
            or not isinstance(self.ac_layer_count, int)
            or self.ac_layer_count < 0
        ):
            raise ValueError(
                "ac_layer_count must be None or a non-negative integer, "
                f"got {self.ac_layer_count!r}"
            )

    def _validate_ac_layer_indices(self) -> None:
        """Validate the optional explicit layer index selector."""
        indices = self.ac_layer_indices
        if indices is None:
            return
        invalid = (
            not isinstance(indices, list)
            or not indices
            or any(
                isinstance(index, bool) or not isinstance(index, int) or index < 0
                for index in indices
            )
        )
        if invalid:
            raise ValueError(
                "ac_layer_indices must be None or a non-empty list of "
                f"non-negative integers, got {indices!r}"
            )
        if len(set(indices)) != len(indices):
            raise ValueError(
                f"ac_layer_indices must not contain duplicates, got {indices!r}"
            )

    def _validate_offload(self) -> None:
        """Validate graph-mode activation swap tuning and domain options."""
        value = self.offload_budget_gb
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("offload_budget_gb must be a finite non-negative number")
        prefetch = self.offload_prefetch_n_layers
        if isinstance(prefetch, bool) or not isinstance(prefetch, int) or prefetch < 0:
            raise ValueError("offload_prefetch_n_layers must be a non-negative integer")
        for name in ("ac_full_group_swap", "ac_selective_group_swap"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        for name in ("ac_full_cpu_pool_mb", "ac_selective_cpu_pool_mb"):
            pool_mb = getattr(self, name)
            if pool_mb is not None and (
                isinstance(pool_mb, bool) or not isinstance(pool_mb, int) or pool_mb <= 0
            ):
                raise ValueError(f"{name} must be a positive integer MiB or None")

    def _validate_aclgraph(self) -> None:
        """Validate capture mode and the initial joint-FX execution boundary."""
        count = self.aclgraph_max_capture_regions
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("aclgraph_max_capture_regions must be a non-negative integer")
        minimum = self.aclgraph_min_capture_nodes
        if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 0:
            raise ValueError("aclgraph_min_capture_nodes must be a non-negative integer")
        if self.aclgraph_mode not in ACLGRAPH_MODES:
            raise ValueError(f"aclgraph_mode must be one of {ACLGRAPH_MODES}, got {self.aclgraph_mode!r}")
        if self.aclgraph_mode != "off" and (self.pp_enabled or self.inductor_mode != "off"):
            raise ValueError("ACLGraph currently requires pp_enabled=False and inductor_mode='off'")

    def _validate_flags(self) -> None:
        """Validate boolean flags and the overlap memory budget."""
        for name in (
            "fsdp_bucketing",
            "fsdp_allgather_prefetch",
            "fsdp_overlap_grad_reduce",
        ):
            value = getattr(self, name)
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a bool")
        if self.fsdp_bucket_modules is not None and not isinstance(
            self.fsdp_bucket_modules, (list, tuple)
        ):
            raise ValueError(
                "fsdp_bucket_modules must be None or a list/tuple of module groups"
            )
        value = self.max_in_flight_gb
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("max_in_flight_gb must be a finite non-negative number")
        self._validate_inductor()

    def _validate_inductor(self) -> None:
        """Validate the Inductor compilation mode and config overrides."""
        if not isinstance(self.inductor_mode, str) or (
            self.inductor_mode.lower() not in INDUCTOR_MODES
        ):
            raise ValueError(
                f"inductor_mode must be one of {INDUCTOR_MODES}, "
                f"got {self.inductor_mode!r}"
            )
        # Canonicalize to one spelling so the pass's mode dispatch cannot be
        # defeated by an accepted-but-unnormalized value like "FULL".
        self.inductor_mode = self.inductor_mode.lower()
        if not isinstance(self.inductor_backend, str) or (
            self.inductor_backend.lower() not in INDUCTOR_BACKENDS
        ):
            raise ValueError(
                f"inductor_backend must be one of {INDUCTOR_BACKENDS}, "
                f"got {self.inductor_backend!r}"
            )
        self.inductor_backend = self.inductor_backend.lower()
        if self.inductor_backend == "dvm" and self.inductor_mode == "off":
            raise ValueError(
                "inductor_backend='dvm' requires inductor_mode='regional' or "
                "'full'; DVM is a terminal Inductor backend"
            )
        if self.inductor_configs is not None and (
            not isinstance(self.inductor_configs, dict)
            or not all(isinstance(key, str) for key in self.inductor_configs)
        ):
            raise ValueError(
                "inductor_configs must be None or a dict of "
                "torch._inductor.config option names (str) to values"
            )

    def _validate_dp(self) -> None:
        """Validate the tensor-parallel and data-parallel degrees."""
        if self.fsdp_degree is not None and self.fsdp_degree < 1:
            raise ValueError(
                f"fsdp_degree must be None or a positive int, got {self.fsdp_degree}"
            )
        if self.dp_mode not in DP_MODES:
            raise ValueError(
                f"dp_mode must be one of {DP_MODES} "
                f"(aliases: {tuple(_DP_MODE_ALIASES)}), got {self.dp_mode!r}"
            )
        if self.dp_replicate_degree is not None and self.dp_replicate_degree < 1:
            raise ValueError(
                f"dp_replicate_degree must be None or a positive int, "
                f"got {self.dp_replicate_degree}"
            )

    def _validate_pp(self) -> None:
        """Validate the pipeline-parallel degree, microbatch size, and schedule."""
        if self.pp_degree is not None and self.pp_degree < 1:
            raise ValueError(
                f"pp_degree must be None or a positive int, got {self.pp_degree}"
            )
        if self.pp_chunks < 1:
            raise ValueError(f"pp_chunks must be >= 1, got {self.pp_chunks}")
        if self.pp_microbatch_size < 1:
            raise ValueError(
                f"pp_microbatch_size must be >= 1, got {self.pp_microbatch_size}"
            )
        if not isinstance(self.pp_schedule, str) or (
            self.pp_schedule.lower() not in PP_SCHEDULES
        ):
            raise ValueError(
                f"pp_schedule must be one of {PP_SCHEDULES}, got {self.pp_schedule!r}"
            )
        if (
            self.pp_chunks > 1
            and self.pp_schedule.lower() not in _INTERLEAVED_SCHEDULES
        ):
            raise ValueError(
                f"pp_chunks={self.pp_chunks} requires an interleaved schedule "
                f"(one of {_INTERLEAVED_SCHEDULES}), got {self.pp_schedule!r}"
            )


def _selective_recompute_targets(
    selective_config: Any,
) -> Tuple[Optional[List[Tuple[str, List[int]]]], Optional[List[str]]]:
    """Normalize a selective config's recompute targets for the graph pass."""
    if selective_config is None:
        return None, None
    regions = [
        (region.module_path, list(region.layers))
        for region in getattr(selective_config, "recompute_regions", ())
    ]
    modules = [
        target.module_path
        for target in getattr(selective_config, "recompute_modules", ())
    ]
    return (regions or None), (modules or None)


def _region_targets(config: Any, attribute: str) -> Optional[List[Tuple[str, List[int]]]]:
    """Project normalized layer-relative region specs onto pass fields."""
    if config is None:
        return None
    regions = [
        (region.module_path, list(region.layers))
        for region in getattr(config, attribute, ())
    ]
    return regions or None


def _full_recompute_layer_indices(full_config: Any) -> Optional[List[int]]:
    """Read the full-mode layer selector from a full config.

    Prefers the normalized ``recompute_layers`` field. Duck-typed configs that
    only carry the raw ``recompute_layer`` list are accepted when it already
    holds integer indices; range strings must go through
    ``FullCheckpointConfig`` so ``recompute_layers`` is normalized first.
    """
    if full_config is None:
        return None
    recompute_layers = getattr(full_config, "recompute_layers", None)
    if recompute_layers is not None:
        return list(recompute_layers) or None
    recompute_layer = getattr(full_config, "recompute_layer", None)
    if not recompute_layer:
        return None
    if any(
        isinstance(index, bool) or not isinstance(index, int)
        for index in recompute_layer
    ):
        raise ValueError(
            "activation_checkpoint.full.recompute_layer contains ranges; pass a "
            "resolved FullCheckpointConfig so recompute_layers is normalized"
        )
    return list(recompute_layer)


def _project_activation_checkpoint(
    ac_config: Any,
) -> Dict[str, Any]:
    """Project the normalized trainer activation-memory configuration."""
    projected = {
        "ac_mode": "off",
        "ac_layer_indices": None,
        "ac_full_save_regions": None,
        "ac_full_swap_regions": None,
        "ac_full_group_swap": True,
        "ac_full_cpu_pool_mb": None,
        "ac_selective_recompute_regions": None,
        "ac_selective_recompute_modules": None,
        "ac_selective_swap_regions": None,
        "ac_selective_group_swap": True,
        "ac_selective_cpu_pool_mb": None,
    }
    if ac_config is None or getattr(ac_config, "mode", None) in (None, "off"):
        return projected
    ac_mode = getattr(ac_config, "mode", None)
    if ac_mode not in AC_MODES:
        raise ValueError(
            f"activation_checkpoint.mode must be one of {AC_MODES}, got {ac_mode!r}"
        )
    projected["ac_mode"] = ac_mode
    if ac_mode in ("full", "hybrid"):
        full_config = getattr(ac_config, "full", None)
        projected.update(
            ac_layer_indices=_full_recompute_layer_indices(full_config),
            ac_full_save_regions=_region_targets(full_config, "save_regions"),
            ac_full_swap_regions=_region_targets(full_config, "swap_regions"),
            ac_full_group_swap=bool(getattr(full_config, "group_swap", True)),
            ac_full_cpu_pool_mb=getattr(full_config, "cpu_pool_mb", None),
        )
    if ac_mode in ("selective", "hybrid"):
        selective_config = getattr(ac_config, "selective", None)
        recompute_regions, recompute_modules = _selective_recompute_targets(
            selective_config
        )
        projected.update(
            ac_selective_recompute_regions=recompute_regions,
            ac_selective_recompute_modules=recompute_modules,
            ac_selective_swap_regions=_region_targets(
                selective_config, "swap_regions"
            ),
            ac_selective_group_swap=bool(
                getattr(selective_config, "group_swap", True)
            ),
            ac_selective_cpu_pool_mb=getattr(
                selective_config, "cpu_pool_mb", None
            ),
        )
    return projected


def build_pass_config_from_trainer_config(
    config: Any,
    *,
    fsdp_enabled: Optional[bool] = None,
    enable_overlap: bool = False,
) -> PassConfig:
    """Project trainer topology intent onto graph-mode pass config.

    This helper stays in the pass-config module because it computes the
    graph-pass surface from the trainer topology without altering runtime
    objects. Accepting ``Any`` keeps this module importable without the
    trainer package. Only fields the graph passes actually consume are
    projected: TP / SP / LP topology (``accelerator.tp_size`` /
    ``sequence_parallel`` / ``loss_parallel``) is owned by the automodel
    flow and deliberately not copied.

    The trainer ``activation_checkpoint`` section is projected without changing
    its meaning: full recompute layers, full save/swap exclusions, selective
    recompute/swap targets, hybrid mode, and swap pool options all reach the
    graph passes. The graph pass owns offload instead of eager wrappers.
    The graph-only ``compile.offload_budget_gb`` and
    ``compile.offload_prefetch_n_layers`` knobs are projected too, so Trainer
    YAML can tune the offload budget instead of being pinned to the 64 GiB
    default. ``compile.dvm`` selects the DVM Inductor backend and upgrades the
    terminal pass to ``regional`` mode; see ``PassConfig.inductor_backend``.

    Args:
        config: Trainer topology (e.g. a ``TrainerConfig``); only the
            ``fsdp_config``, ``compile`` and ``activation_checkpoint``
            surfaces are read.
        fsdp_enabled: Overrides the sharded-DP intent derived from
            ``config.fsdp_config`` when provided.
        enable_overlap: Value for the legacy ``AutoOverlapPass`` switch.

    Returns:
        The graph-mode ``PassConfig`` for this trainer topology.
    """
    compile_config = getattr(config, "compile", None)
    if fsdp_enabled is None:
        fsdp_enabled = (
            config.fsdp_config.dp_shard_size > 1
            or config.fsdp_config.edp_shard_size > 1
        )
    fsdp_degree = config.fsdp_config.dp_shard_size if fsdp_enabled else None

    activation_config = _project_activation_checkpoint(
        getattr(config, "activation_checkpoint", None)
    )

    dvm_enabled = getattr(compile_config, "dvm", False)
    if dvm_enabled is None:
        dvm_enabled = False
    if not isinstance(dvm_enabled, bool):
        raise ValueError(f"compile.dvm must be a bool, got {dvm_enabled!r}")
    return PassConfig(
        enable_overlap=enable_overlap,
        fsdp_enabled=fsdp_enabled,
        fsdp_degree=fsdp_degree,
        fsdp_reshard_after_forward=getattr(
            config.fsdp_config, "reshard_after_forward", True
        ),
        fsdp_allgather_prefetch=getattr(
            compile_config, "fsdp_allgather_prefetch", True
        ),
        fsdp_overlap_grad_reduce=getattr(
            compile_config, "fsdp_overlap_grad_reduce", True
        ),
        max_in_flight_gb=getattr(compile_config, "max_in_flight_gb", 0.25),
        inductor_mode="regional" if dvm_enabled else "off",
        inductor_backend="dvm" if dvm_enabled else "default",
        **activation_config,
        ac_layer_count=None,
        offload_budget_gb=getattr(compile_config, "offload_budget_gb", 64.0),
        offload_prefetch_n_layers=getattr(
            compile_config, "offload_prefetch_n_layers", 1
        ),
        aclgraph_mode=getattr(compile_config, "aclgraph_mode", "off"),
        aclgraph_max_capture_regions=getattr(compile_config, "aclgraph_max_capture_regions", 0),
        aclgraph_min_capture_nodes=getattr(compile_config, "aclgraph_min_capture_nodes", 0),
    )
