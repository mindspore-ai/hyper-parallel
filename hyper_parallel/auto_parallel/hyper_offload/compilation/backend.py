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
"""Standalone torch.compile adapter for the HyperOffload FX pass."""

from __future__ import annotations

from collections.abc import Callable

from torch import fx
from torch._dynamo.backends.common import aot_autograd
from torch._functorch.aot_autograd import make_boxed_func
from torch._inductor.compile_fx import compile_fx_inner
from torch._inductor.decomposition import select_decomp_table
from torch.fx.experimental.proxy_tensor import make_fx

from hyper_parallel.auto_parallel.hyper_offload.api.config import OffloadConfig
from .fx_pass import HyperOffloadPass


class OffloadBackend:
    """A torch.compile backend that offloads saved activations using static sizes.

    Pass an instance as ``torch.compile(model, backend=backend, dynamic=False)``.
    Do not wrap compiled execution in OffloadSession. The default graph compiler
    lowers the transformed graphs with Inductor.
    Accelerator copies use pinned host memory and dedicated transfer streams
    by default. Communication masking and prefetch positions are chosen by
    config.planner (PeakResidencyPlanner by default), exactly as for eager.

    Args:
        config: Device and host activation budgets.
        compiler: FX compiler for both graphs, or "inductor" / "aot_eager".
            The ATen execution option supports functional bring-up on accelerators
            without requiring an optimized kernel compiler.
        async_transfers: Offload on a dedicated stream with event dependencies.
        min_offload_bytes: Keep smaller activations resident to avoid transfer
            launch overhead. This may leave the requested device budget unmet.
    """

    def __init__(
        self, config: OffloadConfig, compiler: Callable | str | None = None, *, min_offload_bytes: int = 0,
        async_transfers: bool = True,
    ) -> None:
        """Create the pass and retain the caller's graph compiler."""
        self.offload_pass = HyperOffloadPass(
            config, min_offload_bytes=min_offload_bytes, async_transfers=async_transfers,
        )
        if compiler is None or compiler == "inductor":
            self.compiler = self._compile_graph
        elif compiler == "aot_eager":
            self.compiler = self._compile_aten_graph
        elif callable(compiler):
            self.compiler = compiler
        else:
            raise ValueError("compiler must be 'inductor', 'aot_eager', or an FX compiler callable")
        self.plans = self.offload_pass.plans
        self._backend = aot_autograd(
            fw_compiler=self.compiler, bw_compiler=self.compiler, partition_fn=self.offload_pass,
        )

    @staticmethod
    def _compile_graph(graph: fx.GraphModule, example_inputs: list) -> Callable:
        # The pass adds copy operators after AOTAutograd's decomposition stage.
        # Lower those operators, then compile the already-partitioned graph.
        # The outer Inductor entry would repeat AOTAutograd and its boxing.
        lowered = make_fx(graph, decomposition_table=select_decomp_table(), tracing_mode="fake")(*example_inputs)
        return compile_fx_inner(lowered, example_inputs)

    @staticmethod
    def _compile_aten_graph(graph: fx.GraphModule, example_inputs: list) -> Callable:
        del example_inputs
        return make_boxed_func(graph.forward)

    def __call__(self, graph: fx.GraphModule, example_inputs: list) -> Callable:
        """Compile a Dynamo graph with statically planned activation placement."""
        return self._backend(graph, example_inputs)
