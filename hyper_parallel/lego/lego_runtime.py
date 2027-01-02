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
"""Eager multimodal training, independent of the optimizer and model family."""

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any, ContextManager

import torch
from torch.utils.checkpoint import checkpoint

from hyper_parallel.lego.lego_bridge import FeatureBridge
from hyper_parallel.lego.lego_config import LegoConfig
from hyper_parallel.lego.lego_profiler import LegoProfiler
from hyper_parallel.lego.lego_schedule import StageOperation, StepPlan, compile_plan
from hyper_parallel.lego.lego_stage import LegoAdapter, Microbatch, StageInputs
from hyper_parallel.models.registry import resolve_model_adapter


class LegoRuntime:
    """Schedule one complete window. The caller owns loss scaling and optimizer updates."""

    def __init__(self, adapter: LegoAdapter, config: LegoConfig) -> None:
        """Bind the adapter to a reusable scheduler without keeping window state."""
        self.adapter = adapter
        self.config = config
        self._stages = {stage.name: stage for stage in adapter.stages}

    @classmethod
    def from_model(cls, model: torch.nn.Module, config: LegoConfig) -> "LegoRuntime":
        """Resolve the model-owned factory through the existing adapter registry.

        Args:
            model: Built model bound to a registered adapter.
            config: Execution options for the selected model.

        For Qwen3-Omni, the returned runtime binds vision and audio to the same model.
        Neither tower runs during binding.
        """
        adapter = getattr(model, "_hp_lego_adapter", None)
        if adapter is not None:
            return cls(adapter, config)
        spec = resolve_model_adapter(model)
        if spec is None or spec.lego is None:
            raise ValueError("The selected model has no ModelAdapterSpec.lego factory")
        return cls(spec.lego(model), config)

    def plan(self, count: int, *, training: bool = True) -> StepPlan:
        """Validate the schedule before reading any data.

        Args:
            count: Number of decoder microbatches.
            training: Include backward operations when true.

        For a single vision stage of width 2, plan(2, training=False) returns
        one vision forward followed by decode 0 and decode 1.
        """
        return compile_plan(self.adapter, self.config, count, training=training)

    def _run_encoder(self, operation, batches, sources, bridge):
        """Run a group and publish its outputs. For vision (0, 1), the bridge receives
        one output mapping for batch 0 and one for batch 1. Returns None.
        """
        encoder_batches = [batches[index] for index in operation.indices]
        upstream_features = [bridge.consume(operation.stage, index, sources) for index in operation.indices]
        encode = self._stages[operation.stage].forward
        if bridge.training and self.config.feature_policy == "recompute":
            outputs = checkpoint(encode, encoder_batches, upstream_features, use_reentrant=False)
        elif bridge.training and bridge.offload:
            # Autograd owns the tower's internal activations. The bridge owns its outputs.
            with torch.autograd.graph.save_on_cpu():
                outputs = encode(encoder_batches, upstream_features)
        else:
            outputs = encode(encoder_batches, upstream_features)
        bridge.publish(operation, outputs)

    @staticmethod
    def _run_decoder(operation, decoder_step, sources, bridge):
        """For decode (1,), pass microbatch 1 and its upstream features to decoder_step.
        Collect feature gradients in training and return the callback's result.
        """
        index = operation.indices[0]
        features = bridge.consume(operation.stage, index, sources)
        result = decoder_step(index, features)
        if bridge.training:
            bridge.collect(operation.stage, index)
        return result

    def run_window(
        self,
        batches: Sequence[Microbatch],
        decoder_step: Callable[[int, StageInputs], Any],
        *,
        step: int = 0,
        rank: int = 0,
        training: bool = True,
        op_context: Callable[[StageOperation], ContextManager] = lambda op: nullcontext(),
    ) -> list[Any]:
        """Execute the compiled plan and return decoder results in input order.

        In training, decoder_step must backpropagate each differentiable loss before returning.
        A frozen decoder can still propagate gradients to its inputs. A text-only
        microbatch with no trainable path can return its metrics without backward.
        Pass features to adapter.build_decoder_inputs on the original prepared model inputs.
        Return detached metrics, never large live logits. On failure the caller
        must discard partial parameter gradients before retrying.

        Args:
            batches: Model inputs in decoder order.
            decoder_step: Callback taking a microbatch index and its incoming features.
            step: Optimizer step number for profiling.
            rank: Process rank for profiling.
            training: Run backward operations and collect feature gradients.
            op_context: Context factory for per-operation runtime hooks.

        If decoder_step returns a detached loss per call, four microbatches give
        [loss0, loss1, loss2, loss3] in either schedule, regardless of encoder grouping.
        """
        plan = self.plan(len(batches), training=training)
        config = self.config
        bridge = FeatureBridge(plan, training, config.feature_policy == "cpu_offload")
        profiler = LegoProfiler(config.trace_dir, step, rank, config.schedule, config.feature_policy)
        decoder_results = []
        try:
            with torch.set_grad_enabled(training):
                for operation in plan.operations:
                    source_stages = plan.inputs[operation.stage]
                    with profiler.record(operation), op_context(operation):
                        if operation.kind == "forward":
                            self._run_encoder(operation, batches, source_stages, bridge)
                        elif operation.kind == "decode":
                            result = self._run_decoder(operation, decoder_step, source_stages, bridge)
                            decoder_results.append(result)
                        elif operation.kind == "backward":
                            bridge.backward(operation)
                        else:
                            raise ValueError(f"Unknown LEGO operation: {operation.kind}")
            bridge.finish()
            profiler.finish(plan, training)
            return decoder_results
        finally:
            bridge.clear()
