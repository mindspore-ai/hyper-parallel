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
"""CPU Gloo worker for DSpark's cross-shard window and teacher-forced targets."""
from types import SimpleNamespace
from typing import Optional

import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel import init_device_mesh
from hyper_parallel.components.modules import RotaryEmbedding
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence,
)
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.distributed.module_binding import MeshBinding, ParallelBinding
from hyper_parallel.models.deepseek_v41.components.dspark import DeepseekV41DSpark
from tests.torch.utils import init_dist_gloo


class _Projection(nn.Linear):
    """Token-local FFN to isolate the CP communication from expert routing."""

    def forward(self, hidden_states: torch.Tensor, input_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Apply the projection to all draft slots.

        Args:
            hidden_states: Local draft activations.
            input_ids: Unused token IDs in the MoE interface.
        """
        del input_ids
        return super().forward(hidden_states)


def _drafter(cp, tp=1):
    """Build identical small draft models with only the sequence topology changed."""
    torch.manual_seed(7)
    config = SimpleNamespace(
        hidden_size=16, num_attention_heads=2, head_dim=8, q_lora_rank=8, o_groups=2, o_lora_rank=4,
        hc_mult=2, hc_sinkhorn_iters=4, hc_eps=1e-6, rms_norm_eps=1e-6, initializer_range=0.02,
        vocab_size=32, v41_dspark_depth=1, v41_dspark_block_size=4, v41_dspark_window=6,
        v41_dspark_noise_token_id=31, v41_dspark_markov_rank=4, v41_dspark_target_layer_ids=(1,),
        v41_dspark_confidence_coeff=0.1, v41_dspark_loss_chunk_size=5,
    )
    rotary = RotaryEmbedding(config=SimpleNamespace(
        dim=4, base=10000.0, rope_type="default", factor=1.0, attention_factor=1.0,
        max_position_embeddings=32, mrope_section=(),
    ))
    context = {"cp_size": cp, "tp_size": tp, "sequence_parallel": tp > 1}
    return DeepseekV41DSpark(config, lambda *, module_fqn: _Projection(16, 16), rotary, context=context)


def _run(model, head, batch, boundaries, rank, cp, tp=1):
    """Weight each local objective by its valid backbone token count as in training."""
    model.zero_grad(set_to_none=True)
    ids, labels, hidden, embeds = batch
    cp_length = ids.shape[1] // cp
    cp_start = (rank // tp) * cp_length
    cp_part = slice(cp_start, cp_start + cp_length)
    length = cp_length // tp
    part = slice(rank * length, (rank + 1) * length)
    packed = None
    if boundaries:
        packed = SharedCompressedPackedSequence(torch.tensor(boundaries), cp_start, cp_length, ids.shape[1])
    local_labels = labels[:, cp_part] if labels is not None else None
    loss, metrics = model([hidden[:, part]], ids[:, cp_part], local_labels, embeds[:, part], head, packed)
    weight = cp_length if local_labels is None else (local_labels != IGNORE_INDEX).sum()
    (loss * weight).backward()
    gradients = torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])
    return loss.detach(), metrics, gradients


def test_dspark_cp():
    """
    Feature: DSpark CP boundary exchange.
    Description: Cover crossing and aligned documents, uneven supervision and an empty shard.
    Expectation: Summed gradients and counts, plus loss on every rank, match CP=1.
    """
    rank = init_dist_gloo()
    size = dist.get_world_size()
    cp_sizes = (1, 2) if size == 2 else (2,)
    for cp in cp_sizes:
        _check_sequence_layout(rank, cp, size // cp)


def _check_sequence_layout(rank, cp, tp):
    """Keep labels replicated within TP while sharding embeddings and the frozen vocabulary."""
    mesh = init_device_mesh("cpu", (cp, tp), mesh_dim_names=("cp", "tp"))
    local = _drafter(1)
    sharded = _drafter(cp, tp)
    binding = MeshBinding(SimpleNamespace(device_mesh=mesh, tp_size=tp, sequence_parallel=tp > 1))
    cp_context = CPContext(mesh["cp"]) if cp > 1 else None
    sharded.sequence.bind_parallel(ParallelBinding(binding, cp_context=cp_context))
    head = nn.Linear(16, 32, bias=False)
    local_head = nn.Linear(16, 32 // tp, bias=False)
    local_head.weight = nn.Parameter(head.state_dict()["weight"].chunk(tp)[rank % tp])
    ids = torch.arange(1, 17).unsqueeze(0)
    hidden, embeds = torch.randn(2, 1, 16, 16)
    masked = ids.clone()
    masked[:, 8:] = IGNORE_INDEX
    for bounds, labels in ((None, None), ([0, 3, 12, 16], masked), ([0, 8, 16], ids), ([0, 2, 11, 16], ids)):
        batch = ids, labels, hidden, embeds
        expected_loss, expected_metrics, expected_grad = _run(local, head, batch, bounds, 0, 1)
        loss, metrics, grad = _run(sharded, local_head, batch, bounds, rank, cp, tp)
        assert local_head.weight.grad is None, f"expected a frozen head, got {local_head.weight.grad}"
        if cp > 1:
            dist.all_reduce(metrics["dspark_supervised_tokens"], group=mesh["cp"].get_group())
        dist.all_reduce(grad)
        torch.testing.assert_close(loss, expected_loss)
        torch.testing.assert_close(metrics, expected_metrics)
        torch.testing.assert_close(grad, expected_grad, atol=2e-5, rtol=1e-5)
