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
"""Per-window feature ownership and explicit vector-Jacobian products."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Optional

import torch
from torch.autograd.graph import GradientEdge, get_gradient_edge

from hyper_parallel.lego.lego_schedule import StageOperation, StepPlan
from hyper_parallel.lego.lego_stage import StageInputs, StageOutputs


@dataclass
class _SavedFeature:
    """Keep the original graph edge after the last reader releases the value."""

    value: Optional[torch.Tensor]
    device: torch.device
    edge: Optional[GradientEdge]
    grad: Optional[torch.Tensor] = None


class FeatureBridge:
    """Separate encoder and consumer graphs for one optimizer window.

    publish saves each original edge. consume makes independent leaf tensors.
    collect sums their gradients. backward feeds those sums to the saved edges.
    """

    def __init__(self, plan: StepPlan, training: bool, offload: bool) -> None:
        """Count downstream consumers for each stage in this window."""
        self.training = training
        self.offload = offload
        self._consumer_counts = Counter(source for sources in plan.inputs.values() for source in sources)
        self._unread_counts: dict[tuple[str, int], int] = {}
        self._saved_outputs: dict[tuple[str, int], dict[str, _SavedFeature]] = {}
        self._consumer_leaves: dict[tuple[str, int], StageInputs] = {}

    def _store(self, value: torch.Tensor) -> torch.Tensor:
        value = value.detach()
        return value.cpu() if self.offload else value

    def publish(self, operation: StageOperation, outputs: Sequence[StageOutputs]) -> None:
        """Retain the original gradient edges even when the values move to CPU.

        Args:
            operation: Encoder group producing the output tensors.
            outputs: One port mapping per microbatch in group order.

        Publishing [{"image": x}, {"video": y}] for vision (0, 1) makes y
        available as the video feature of microbatch 1. Returns None.
        """
        if not isinstance(outputs, Sequence):
            raise TypeError(f"{operation.stage} must return one port mapping per microbatch")
        if len(outputs) != len(operation.indices):
            raise ValueError(f"{operation.stage} returned {len(outputs)} samples for {operation.indices}")
        for index, outputs_by_name in zip(operation.indices, outputs):
            key = operation.stage, index
            if key in self._saved_outputs:
                raise RuntimeError(f"Duplicate LEGO output: {key}")
            if not isinstance(outputs_by_name, Mapping):
                raise TypeError(f"Expected a port mapping at {operation.stage}[{index}]")
            saved_features = {}
            for name, value in outputs_by_name.items():
                if not isinstance(name, str) or not name or not isinstance(value, torch.Tensor):
                    raise TypeError(f"Expected a named tensor at {operation.stage}[{index}].{name}")
                # A frozen projection can still have a trainable upstream encoder.
                # Follow the actual tensor graph, even when this stage owns no trainable weights.
                edge = get_gradient_edge(value) if self.training and value.requires_grad else None
                saved_features[name] = _SavedFeature(self._store(value), value.device, edge)
            self._saved_outputs[key] = saved_features
            self._unread_counts[key] = self._consumer_counts[operation.stage]

    def consume(self, consumer: str, index: int, sources: tuple[str, ...]) -> StageInputs:
        """Separate consumers get separate leaves so each contribution is checked once.

        Args:
            consumer: Stage receiving the features.
            index: Window-local microbatch index.
            sources: Upstream stages required by this consumer.

        For decoder 1 with sources ("vision", "audio"), a video with sound
        gives {"vision": {"video": video_leaf}, "audio": {"audio": audio_leaf}}.
        """
        if (consumer, index) in self._consumer_leaves:
            raise RuntimeError(f"Duplicate LEGO consumer: {consumer}[{index}]")
        features = {}
        for source in sources:
            key = source, index
            if key not in self._unread_counts:
                raise RuntimeError(f"Unavailable LEGO output: {key}")
            saved_features = self._saved_outputs[key]
            features[source] = {
                name: saved.value.to(saved.device).detach().requires_grad_(saved.edge is not None)
                for name, saved in saved_features.items()
            }
            self._release_after_read(key)
        if self.training:
            self._consumer_leaves[consumer, index] = features
        return features

    def _release_after_read(self, key):
        self._unread_counts[key] -= 1
        if self._unread_counts[key]:
            return
        del self._unread_counts[key]
        if self.training:
            for saved in self._saved_outputs[key].values():
                saved.value = None
        else:
            del self._saved_outputs[key]

    def collect(self, consumer: str, index: int) -> None:
        """Accumulate fan-out gradients by source port, independent of arrival order.

        Args:
            consumer: Stage that completed backward.
            index: Microbatch whose leaf gradients are ready.

        After decoder 1 backward, collect("decoder", 1) adds the video leaf's
        gradient to vision[1].video and clears the leaf gradient. Returns None.
        """
        if (consumer, index) not in self._consumer_leaves:
            raise RuntimeError(f"No outstanding LEGO consumer: {consumer}[{index}]")
        inputs = self._consumer_leaves.pop((consumer, index))
        for source, outputs_by_name in inputs.items():
            for name, leaf in outputs_by_name.items():
                if not leaf.requires_grad:
                    continue
                if leaf.grad is None and leaf.numel():
                    raise RuntimeError(f"Missing gradient: {source}[{index}].{name} -> {consumer}")
                feature_grad = self._store(leaf.grad if leaf.grad is not None else torch.zeros_like(leaf))
                saved_feature = self._saved_outputs[source, index][name]
                if saved_feature.grad is None:
                    saved_feature.grad = feature_grad
                else:
                    saved_feature.grad = saved_feature.grad + feature_grad
                leaf.grad = None

    def backward(self, operation: StageOperation) -> None:
        """Backpropagate all outputs of a shared encoder graph in one autograd call.

        Args:
            operation: Encoder group whose consumers have all completed.

        For vision (0, 1), use both saved feature gradients in one backward call.
        This accumulates tower parameter gradients and retires both entries. Returns None.
        """
        gradient_edges, feature_gradients = [], []
        for index in operation.indices:
            if (operation.stage, index) in self._unread_counts:
                raise RuntimeError(f"Outstanding LEGO consumers: {operation.stage}[{index}]")
            for name, saved_feature in self._saved_outputs.pop((operation.stage, index)).items():
                if saved_feature.edge is not None:
                    if saved_feature.grad is None:
                        raise RuntimeError(f"Unconsumed gradient: {operation.stage}[{index}].{name}")
                    gradient_edges.append(saved_feature.edge)
                    feature_gradients.append(saved_feature.grad.to(saved_feature.device))
        if gradient_edges:
            torch.autograd.backward(gradient_edges, feature_gradients)
        for index in operation.indices:
            self.collect(operation.stage, index)

    def finish(self) -> None:
        """Check for outstanding backward work before returning to the optimizer."""
        if self._consumer_leaves or self._saved_outputs or self._unread_counts:
            raise RuntimeError("Incomplete LEGO gradient window")

    def clear(self) -> None:
        """Release references after evaluation, successful backward or an exception."""
        self._unread_counts.clear()
        self._consumer_leaves.clear()
        self._saved_outputs.clear()
