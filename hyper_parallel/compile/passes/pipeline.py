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
Pass Pipeline - Pass Orchestrator

Automatically builds Pass execution order based on parallel configuration.

Execution Order:
1. Basic optimization: DeadCodeElimination, CanonicalizeGraph
2. Activation checkpointing: ActivationCheckpointPass (``ac_mode`` != off)
   runs on the plain joint graph BEFORE FSDPPass, so recomputed duplicates
   are ordinary forward ops when the FSDP collectives are inserted (their
   ``autograd_backward`` tag makes FSDPPass count them as backward
   consumers and re-gather parameters for them). Running AC after FSDP
   would make recompute read sharded placeholders. The same pass also emits
   the configured ``activation_checkpoint.*.swap`` host-offload chain, so swap
   regions are decided together with recompute/save and no separate offload
   pass is needed.
3. Execution layer:
   - FSDPPass (FSDP)
   - FsdpBucketingPass (opt-in AG/RS fusion; supports FSDP with PP disabled).
   - PpPass (pipeline-parallel stage split) — runs AFTER FSDPPass: the FSDP
     collectives are value-level FX nodes that follow the data flow, so the
     stage slices inherit this stage's all_gather/reduce_scatter untouched
     while foreign stages' collectives are simply never copied. Splitting
     first would hand FSDPPass two subgraphs and a loss-less output list,
     breaking its grad-index contract.
4. Communication-compute overlap: AutoOverlapPass, then FsdpOverlapPass
   (independent FSDP all-gather prefetch and gradient overlap).
   For non-PP FSDP FX, GraphCompiler appends GradientAccumulationPass
   here so it consumes the final scheduled and waited gradient edges.
5. Pipeline split: PpPass runs last among the graph-level passes, after
   every graph-level pass. It replaces the joint graph with a schedule stub,
   moving the collectives into the schedule's per-stage submodules where a
   graph-level pass can no longer reach them. Running it last keeps the
   non-PP pass order untouched and still lets FsdpOverlapPass reorder the
   FSDP collectives before the split.
6. Backend compilation: InductorPass is TERMINAL (``inductor_mode`` != off).
   It lowers the graph — or its tagged compute regions — to TorchInductor
   kernels; afterwards the FX graph is a wrapper around the compiled callable
   and no further graph-level pass may run. When PpPass already split the
   graph, the pass compiles each per-stage forward/backward subgraph owned by
   the installed schedule instead of the (compute-less) stub.
7. NPU capture: ACLGraphPass wraps the final scheduled FX regions and keeps
   host work eager. It requires Inductor compilation and PP to be disabled.
"""

__all__ = ["PassPipeline"]

from typing import TYPE_CHECKING, Any, List

from ..gradient_accumulation import GradientWindow, mark_full_gradients
from ..pass_config import PassConfig
from .activation_checkpoint import ActivationCheckpointPass
from .base import GraphPass
from .aclgraph_pass import ACLGraphPass
from .bucketing.bucketing_pass import FsdpBucketingPass
from .inductor_pass import InductorPass
from .overlap.schedule import AutoOverlapPass, FsdpOverlapPass
from .parallel.fsdp_pass import FSDPPass, SourceGradientReductionPass
from .parallel.pp_pass import PpPass

if TYPE_CHECKING:
    from torch import fx


class PassPipeline:
    """Pass Pipeline Orchestrator.

    Automatically builds Pass execution order based on parallel configuration.
    """

    def __init__(self, pass_config: PassConfig) -> None:
        """Initialize the pipeline with a parallel config.

        Args:
            pass_config: Parallel configuration driving pass selection.
        """
        self.config: PassConfig = pass_config
        self.passes: List[GraphPass] = []

    def build(self) -> "PassPipeline":
        """Build Pass Pipeline."""
        self.config.validate()
        # 1. Basic optimization
        self.passes.append(DeadCodeEliminationPass())
        self.passes.append(CanonicalizeGraphPass())

        # 2. Activation checkpointing: recompute duplicates must exist while
        # the graph is still plain (no collectives yet), so FSDPPass inserts
        # parameter all-gathers / backward re-gathers around them.
        if self.config.ac_mode != "off":
            self.passes.append(ActivationCheckpointPass())

        # 3. Execution layer: Parallel dimension partitioning
        if getattr(self.config, "fsdp_enabled", False):
            self.passes.append(FSDPPass())
            # Bound FSDP units select eager communication fusion at run time.
            self.passes.append(FsdpBucketingPass())
        else:
            # Without dense DP, TP/CP source layouts still need scaling and
            # replicated-axis gradient all-reduce before the PP split.
            self.passes.append(SourceGradientReductionPass())

        # 4. Communication-compute overlap optimization
        if getattr(self.config, "enable_overlap", False):
            self.passes.append(AutoOverlapPass())
        if self.config.fsdp_allgather_prefetch or self.config.fsdp_overlap_grad_reduce:
            self.passes.append(FsdpOverlapPass())

        # 5. Pipeline split must run last: it replaces the joint graph with a
        # schedule stub, moving the collectives into the schedule's per-stage
        # submodules. Every graph-level pass (notably FsdpOverlapPass) must
        # therefore see the collectives before the split.
        if getattr(self.config, "pp_enabled", False):
            self.passes.append(PpPass())

        # 6. Terminal backend compilation: after this the FX graph wraps the
        # compiled callable and no further FX-graph-level pass may run.
        if self.config.inductor_mode != "off":
            self.passes.append(InductorPass())

        # Capture the final scheduled FX regions; replay bypasses Python nodes.
        if self.config.aclgraph_mode != "off":
            self.passes.append(ACLGraphPass())

        return self

    def run(
        self,
        graph_module: "fx.GraphModule",
        **kwargs: Any,
    ) -> "fx.GraphModule":
        """Execute all Passes against ``graph_module`` using the pipeline's config.

        The pipeline is built from a single ``PassConfig``
        (``from_config`` / ``__init__``); that same config drives every
        pass. If a caller needs to run the same pipeline against a
        different config, build a new pipeline.

        Args:
            graph_module: The FX GraphModule to transform.
            **kwargs: Extra keyword arguments forwarded to every pass
                (e.g. ``model`` / ``fsdp_group_name``).

        Returns:
            The transformed graph module.
        """
        config = self.config
        for graph_pass in self.passes:
            if isinstance(graph_pass, FSDPPass) and "delay_gradient_sync" in kwargs:
                mark_full_gradients(graph_module, delay=kwargs["delay_gradient_sync"])
            graph_module = graph_pass.run(graph_module, config, **kwargs)
        return graph_module

    @classmethod
    def from_config(cls, config: PassConfig) -> "PassPipeline":
        """Create Pipeline from configuration.

        Args:
            config: Parallel configuration driving pass selection.

        Returns:
            The built pipeline, ready to ``run``.
        """
        return cls(config).build()


class GradientAccumulationPass(GraphPass):
    """Consume final gradient edges after all communication scheduling passes."""

    name = "gradient_accumulation"

    def __init__(self, names: list[str], unused: set[str], delay: bool, retain: bool, use_main: bool) -> None:
        self.names = names
        self.unused = unused
        self.delay = delay
        self.retain = retain
        self.use_main = use_main
        self.window = None

    def run(self, graph_module: "fx.GraphModule", pass_config: PassConfig, **kwargs: Any) -> "fx.GraphModule":
        """Build replay variants once from the scheduled FX module."""
        self.window = GradientWindow(graph_module, self.names, self.unused, self.delay, self.retain, self.use_main)
        return graph_module


class DeadCodeEliminationPass(GraphPass):
    """Dead code elimination Pass."""

    name = "dead_code_elimination"

    def run(
        self,
        graph_module: "fx.GraphModule",
        pass_config: PassConfig,
        **kwargs: Any,
    ) -> "fx.GraphModule":
        """Eliminate dead nodes and recompile the graph.

        Args:
            graph_module: The FX GraphModule to transform.
            pass_config: Parallel configuration (unused by this pass).
            **kwargs: Extra pass kwargs (unused).

        Returns:
            The transformed graph module.
        """
        graph_module.graph.eliminate_dead_code()
        graph_module.recompile()
        return graph_module


class CanonicalizeGraphPass(GraphPass):
    """Graph canonicalization Pass."""

    name = "canonicalize_graph"

    def run(
        self,
        graph_module: "fx.GraphModule",
        pass_config: PassConfig,
        **kwargs: Any,
    ) -> "fx.GraphModule":
        """Lint and recompile the graph to a canonical form.

        Args:
            graph_module: The FX GraphModule to transform.
            pass_config: Parallel configuration (unused by this pass).
            **kwargs: Extra pass kwargs (unused).

        Returns:
            The transformed graph module.
        """
        graph_module.graph.lint()
        graph_module.recompile()
        return graph_module
