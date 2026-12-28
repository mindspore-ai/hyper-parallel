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
"""Model-parallel handoffs for full-prefix text generation."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.infer.sampler import sample_next_token
from hyper_parallel.infer.utils import GenerationConfig, prepare_logits_for_sampling


def _replica_group(mesh: MeshContext) -> dist.ProcessGroup:
    """Use the enclosing model group, leaving independent DP replicas alone."""
    dense = mesh.cp_size * mesh.tp_size
    size = max(dense, mesh.ep_size, mesh.vp_size)
    if mesh.pp_size != 1 or any(size % degree for degree in (dense, mesh.ep_size, mesh.vp_size)):
        raise ValueError("Prediction requires pp_size=1 and nested CP×TP, EP and VP groups")
    if size == mesh.ep_size:
        return mesh.fsdp_moe_mesh["ep"].get_group()
    if size == mesh.vp_size:
        return mesh.vp_mesh.get_group()
    if mesh.tp_size == 1:
        return mesh.cp_mesh.get_group()
    if mesh.cp_size == 1:
        return mesh.device_mesh["tp"].get_group()
    return mesh.device_mesh[("cp", "tp")].flatten("predict_cp_tp").get_group()


class PredictionParallel:
    """Coordinate one model replica using the same mesh as the training forward."""

    def __init__(self, mesh: MeshContext, vocab_size: int) -> None:
        """Bind model collectives without creating a global process group.

        Args:
            mesh: Training mesh used to build and shard the model.
            vocab_size: Global vocabulary width before TP sharding.
        """
        if mesh.device_mesh is None or not dist.is_initialized():
            raise ValueError("Parallel prediction requires an initialized training mesh")
        if not isinstance(vocab_size, int) or vocab_size <= 0:
            raise ValueError("Parallel prediction requires model.config.vocab_size")
        self.mesh = mesh
        self.vocab_size = vocab_size
        self.cp_group = mesh.cp_mesh.get_group() if mesh.cp_size > 1 else None
        self.tp_group = mesh.device_mesh["tp"].get_group() if mesh.tp_size > 1 else None
        self.group = _replica_group(mesh)
        self.leader = dist.get_global_rank(self.group, 0)

    def check_plan(self, plan: Any, device: torch.device) -> None:
        """Check all batch boundaries, tokens and options before any rank enters forward.

        Args:
            plan: Ordered, RNG-independent prediction plan, or None on a local error.
            device: Local collective device.
        """
        # A fixed-size collective also works for empty or invalid requests.
        digest = sha256(repr(plan).encode()).digest() if plan is not None else bytes(32)
        local = torch.tensor(list(digest), dtype=torch.int32, device=device)
        copies = [torch.empty_like(local) for _ in range(dist.get_world_size(self.group))]
        dist.all_gather(copies, local, group=self.group)
        if plan is not None and not torch.stack(copies).eq(local).all():
            raise ValueError("All ranks in a prediction group must provide the same valid requests and options")

    def last_logits(
            self, logits: torch.Tensor, sequences: torch.Tensor, config: GenerationConfig,
    ) -> torch.Tensor:
        """Gather only real final-token scores across CP and vocab-sharded TP.

        Args:
            logits: CP-local dense or packed logits.
            sequences: Logical unpadded prompt rows, including generated tokens.
            config: Engine sampling settings.
        """
        batch, width = sequences.shape
        cp_size, tp_size = self.mesh.cp_size, self.mesh.tp_size
        padded = width + (-width % (cp_size * tp_size))
        local_width = padded // cp_size
        if logits.ndim != 3 or logits.shape[:2] not in ((batch, local_width), (1, batch * local_width)):
            raise ValueError("Expected CP-local logits matching dense or flattened prediction inputs")
        sharded = logits.size(-1) != self.vocab_size
        if sharded and logits.size(-1) * tp_size != self.vocab_size:
            raise ValueError("Expected full or evenly TP-sharded vocabulary logits")

        # In a packed batch different requests can end on different ranks.
        rows = torch.arange(batch, device=logits.device)
        if logits.size(0) == 1:
            positions = rows * padded + width - 1
            local = logits[0, positions % logits.size(1)]
        else:
            positions = torch.full_like(rows, width - 1)
            local = logits[:, (width - 1) % local_width].contiguous()
        handoff = replace(
            config,
            context_logits_rank=positions // logits.size(1) if cp_size > 1 else None,
            context_process_group=self.cp_group,
            gather_logits=sharded,
            logits_process_group=self.tp_group,
        )
        return prepare_logits_for_sampling(local, handoff).unsqueeze(1)

    def sample(self, logits: torch.Tensor, history: torch.Tensor, config: GenerationConfig) -> torch.Tensor:
        """Sample once and keep every participant on the same EOS and length path.

        Args:
            logits: Full vocabulary scores for the real last tokens.
            history: Complete logical token rows.
            config: Generation settings, including the leader's RNG.
        """
        tokens = history.new_empty((history.size(0), 1), dtype=torch.long)
        if dist.get_rank() == self.leader:
            try:
                tokens.copy_(sample_next_token(logits, history, config))
            except Exception:
                # Release followers even when the leader's sampler fails.
                dist.broadcast(tokens.fill_(-1), src=self.leader, group=self.group)
                raise
        dist.broadcast(tokens, src=self.leader, group=self.group)
        if (tokens < 0).any():
            raise RuntimeError("Prediction group leader failed to sample a token")
        return tokens
