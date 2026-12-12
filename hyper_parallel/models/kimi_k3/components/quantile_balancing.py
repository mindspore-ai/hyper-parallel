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
"""Persistent histogram state and optimizer-step updates for Kimi quantile balancing."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from hyper_parallel.core.dtensor.dtensor import DTensor, distribute_tensor


class KimiQuantileBalancer:
    """Estimate mean-centered expert correction biases from top-k cutoff histograms."""

    def __init__(self, num_experts: int, top_k: int, num_bins: int = 1000) -> None:
        """Initialize an empty persistent histogram for sigmoid top-k routing."""
        if num_experts < 2 or not 0 < top_k < num_experts:
            raise ValueError("Kimi quantile balancing requires 0 < top_k < num_experts")
        if num_bins < 1:
            raise ValueError("num_bins must be positive")
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_bins = num_bins
        self.required_bias_histogram: torch.Tensor | None = None
        self.update_count = 0

    @torch.no_grad()
    def observe(
        self,
        scores: torch.Tensor,
        cutoff_scores: torch.Tensor,
        expert_bias: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> None:
        """Accumulate the required-bias distribution for one training micro-batch."""
        if scores.ndim != 2 or scores.shape[1] != self.num_experts:
            raise ValueError("scores must have shape [tokens, num_experts]")
        if cutoff_scores.shape != (scores.shape[0],):
            raise ValueError("cutoff_scores must have shape [tokens]")
        if expert_bias.shape != (self.num_experts,):
            raise ValueError("expert_bias must have shape [num_experts]")
        if scores.shape[0] == 0:
            return

        if self.required_bias_histogram is None:
            self.required_bias_histogram = torch.zeros(
                self.num_experts,
                self.num_bins,
                dtype=torch.int64,
                device=scores.device,
            )
        elif self.required_bias_histogram.device != scores.device:
            self.required_bias_histogram = self.required_bias_histogram.to(scores.device)

        bias = expert_bias.detach().float()
        lower_bound = bias.min() - 1.0
        bin_width = (bias.max() - bias.min() + 2.0) / self.num_bins
        required_bias = cutoff_scores.detach().float().unsqueeze(1) - scores.detach().float()
        bin_indices = torch.floor((required_bias - lower_bound) / bin_width).to(torch.int64)
        bin_indices = bin_indices.clamp_(0, self.num_bins - 1).transpose(0, 1)
        updates = torch.ones_like(bin_indices, dtype=self.required_bias_histogram.dtype)
        if padding_mask is not None:
            if padding_mask.shape != (scores.shape[0],):
                raise ValueError("padding_mask must have shape [tokens]")
            updates.mul_((~padding_mask).to(device=updates.device, dtype=updates.dtype).unsqueeze(0))
        self.required_bias_histogram.scatter_add_(1, bin_indices, updates)

    @torch.no_grad()
    def commit(self, expert_bias: torch.Tensor, process_group: Any = None, *, process_groups: tuple = ()) -> bool:
        """Apply one histogram-derived bias update and clear accumulated observations.

        Returns:
            Whether the bias was updated. If a process group is supplied, its
            ranks must own disjoint token shards for this router.
        """
        if expert_bias.shape != (self.num_experts,):
            raise ValueError("expert_bias must have shape [num_experts]")
        if self.required_bias_histogram is None:
            return False
        histogram = self.required_bias_histogram.clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            groups = (process_group,) if process_group is not None else process_groups
            for group in groups:
                if torch.distributed.get_world_size(group) > 1:
                    torch.distributed.all_reduce(histogram, group=group)
        if not bool(histogram.sum()):
            self.required_bias_histogram.zero_()
            return False

        counts = histogram.sum(dim=-1)
        target_count = counts.float() * (self.top_k / self.num_experts)
        cumulative = histogram.cumsum(dim=-1)
        target_rank = target_count.ceil().to(torch.int64)
        target_bin = (cumulative < target_rank.unsqueeze(-1)).sum(dim=-1)
        target_bin = target_bin.clamp_(0, self.num_bins - 1)
        selected_count = histogram.gather(1, target_bin.unsqueeze(1)).squeeze(1)
        before_count = cumulative.gather(1, target_bin.unsqueeze(1)).squeeze(1) - selected_count
        fraction = (target_count - before_count.float()) / selected_count.clamp_min(1).float()

        bias = expert_bias.full_tensor() if isinstance(expert_bias, DTensor) else expert_bias
        bias = bias.detach().float()
        bin_width = (bias.max() - bias.min() + 2.0) / self.num_bins
        quantile_position = target_bin.float() + fraction
        next_bias = (quantile_position - quantile_position.mean()) * bin_width
        next_bias = next_bias.to(expert_bias.dtype)
        if isinstance(expert_bias, DTensor):
            local_bias = distribute_tensor(next_bias, expert_bias.device_mesh, expert_bias.placements).to_local()
            expert_bias.to_local().copy_(local_bias)
        else:
            expert_bias.copy_(next_bias)
        self.required_bias_histogram.zero_()
        self.update_count += 1
        return True

    def state_dict(self) -> dict[str, Any]:
        """Return QB training state for an explicit model checkpoint sidecar."""
        histogram = self.required_bias_histogram
        return {
            "required_bias_histogram": None if histogram is None else histogram.detach().cpu().clone(),
            "update_count": self.update_count,
        }

    def load_state_dict(self, state_dict: dict[str, Any], *, device: torch.device | None = None) -> None:
        """Restore QB sidecar state after loading the model parameter checkpoint."""
        if set(state_dict) != {"required_bias_histogram", "update_count"}:
            raise ValueError("Unsupported Kimi QB checkpoint state")
        histogram = state_dict["required_bias_histogram"]
        if histogram is not None and tuple(histogram.shape) != (self.num_experts, self.num_bins):
            raise ValueError("Kimi QB checkpoint histogram shape is incompatible")
        self.required_bias_histogram = (
            None if histogram is None else histogram.to(device=device or histogram.device, dtype=torch.int64).clone()
        )
        self.update_count = int(state_dict["update_count"])


def commit_kimi_quantile_balancing(model: nn.Module, process_group: Any = None) -> None:
    """Commit each K3 router exactly once after a completed optimizer step."""
    for module in model.modules():
        balancer = getattr(module, "quantile_balancer", None)
        if isinstance(balancer, KimiQuantileBalancer):
            balancer.commit(
                module.gate.e_score_correction_bias,
                process_group=process_group,
                process_groups=getattr(module, "quantile_process_groups", ()),
            )


def register_kimi_quantile_balancing_hook(
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    process_group: Any = None,
) -> Any:
    """Commit Kimi router biases after successful optimizer updates.

    The optional process group is supplied to each balancer's ``commit`` method
    when distributed training needs to aggregate disjoint token-shard histograms.
    Otherwise mesh-bound families automatically aggregate across their dense
    data/context axes, excluding replicated TP tokens.
    """
    if not any(isinstance(getattr(module, "quantile_balancer", None), KimiQuantileBalancer)
               for module in model.modules()):
        return None
    if not hasattr(optimizer, "register_step_post_hook"):
        raise ValueError("Kimi quantile balancing requires optimizer step post-hook support")

    def update_biases(
        optimizer: torch.optim.Optimizer,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        del optimizer, args, kwargs
        commit_kimi_quantile_balancing(model, process_group)

    return optimizer.register_step_post_hook(update_biases)


__all__ = ["KimiQuantileBalancer", "register_kimi_quantile_balancing_hook"]
