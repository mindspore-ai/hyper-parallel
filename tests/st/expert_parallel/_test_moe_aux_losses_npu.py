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
"""8-card Ascend NPU (HCCL) verification for all four MoE load-balancing strategies.

Validates exact numerical parity (forward metric, parameter/input gradients,
expert bias updates, and tracker resets) against single-card full-batch oracles:
  1. ``aux_loss`` (DeepSeek-V3/V4 per-layer Switch auxiliary loss)
  2. ``seq_aux_loss`` (DeepSeek-V3/V4 per-sequence auxiliary loss)
  3. ``global_aux_loss`` (Qwen3 global-batch auxiliary loss across GA steps)
  4. ``loss-free`` (dynamic expert bias + coalesced sync)
"""
from __future__ import annotations

from copy import deepcopy
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.nn import functional as F
import torch_npu  # pylint: disable=unused-import

from hyper_parallel import fully_shard
from hyper_parallel.components.losses.aux_loss import (
    aux_loss_scale_context,
    bind_aux_loss_scale,
)
from hyper_parallel.components.modules.moe.moe_utils import sync_and_update_expert_biases
from hyper_parallel.components.modules.moe.router import (
    GateModule,
    routing_scores,
    select_topk_scores,
)
from hyper_parallel.core.activation_memory.api import checkpoint, checkpoint_wrapper
from hyper_parallel.core.activation_memory.recompute_state import is_recomputing
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache, init_device_mesh
from hyper_parallel.core.dtensor.dtensor import DTensor, SkipDTensorDispatch, distribute_tensor
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.trainer.callbacks.moe_monitor_callback import MoEMonitorCallback


def _init_npu_dist() -> tuple[torch.device, int, int]:
    """Initialize an 8-card HCCL process group and bind the local NPU device."""
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", local_rank)
    torch.npu.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group(backend="hccl")
    return device, dist.get_rank(), dist.get_world_size()


def _make_gate(
    device: torch.device,
    *,
    hidden_size: int = 16,
    num_experts: int = 8,
    top_k: int = 2,
    scoring_func: str = "softmax",
    load_balancing_type: str | list[str] = "aux_loss",
    aux_loss_coeff: float | list[float] = 0.05,
    enable_expert_bias: bool = False,
    bias_update_rate: float = 0.0,
    dtype: torch.dtype = torch.float32,
    seed: int = 2026,
) -> GateModule:
    """Construct a deterministic GateModule on NPU."""
    torch.manual_seed(seed)
    config = SimpleNamespace(
        hidden_size=hidden_size,
        num_experts=num_experts,
        top_k=top_k,
        scoring_func=scoring_func,
        routed_scaling_factor=1.25,
        initializer_range=0.02,
        moe_router_load_balancing_type=load_balancing_type,
        moe_aux_loss_coeff=aux_loss_coeff,
        moe_router_enable_expert_bias=enable_expert_bias,
        moe_router_bias_update_rate=bias_update_rate,
    )
    gate = GateModule(config=config)
    torch.nn.init.normal_(gate.weight, std=0.5)
    return gate.to(device=device, dtype=dtype)


def _oracle_switch_aux_loss(
    logits: torch.Tensor,
    *,
    scoring_func: str,
    num_experts: int,
    top_k: int,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact single-card Switch / per-layer aux_loss reference (unbiased top-k)."""
    scores = routing_scores(logits.float(), scoring_func)
    probs = scores / scores.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    selected = scores.detach().topk(top_k, dim=-1, sorted=False).indices
    valid = (
        torch.ones(scores.shape[0], device=scores.device, dtype=torch.float32)
        if token_mask is None
        else token_mask.reshape(-1).float()
    )
    counts = torch.zeros(num_experts, device=scores.device, dtype=torch.float32).scatter_add(
        0, selected.to(torch.long).reshape(-1), valid.unsqueeze(-1).expand(-1, top_k).reshape(-1),
    )
    fraction = counts / counts.sum().clamp_min(1.0)
    mean_prob = (probs * valid.unsqueeze(-1)).sum(dim=0) / valid.sum().clamp_min(1.0)
    return num_experts * (fraction * mean_prob).sum()


def _oracle_seq_aux_loss(
    logits: torch.Tensor,
    sequence_ids: torch.Tensor,
    num_sequences: int,
    *,
    scoring_func: str,
    num_experts: int,
    top_k: int,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact single-card per-sequence seq_aux_loss reference (unbiased top-k)."""
    scores = routing_scores(logits.float(), scoring_func)
    probs = scores / scores.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    selected = scores.detach().topk(top_k, dim=-1, sorted=False).indices
    valid = (
        torch.ones(scores.shape[0], device=scores.device, dtype=torch.bool)
        if token_mask is None
        else token_mask.reshape(-1)
    )
    one_hot = F.one_hot(selected.to(torch.long), num_experts).sum(dim=1).float()  # pylint: disable=not-callable
    length = (valid.sum() // num_sequences).float().clamp_min(1.0)
    terms = []
    for seq_id in range(num_sequences):
        mask = ((sequence_ids.reshape(-1) == seq_id) & valid).unsqueeze(-1)
        counts = (one_hot * mask).sum(dim=0)
        terms.append(torch.dot(counts, (probs * mask).sum(dim=0)))
    return num_experts * torch.stack(terms).mean() / (top_k * length.square())


def _run_aux_loss_8cards(device: torch.device, rank: int, world_size: int) -> None:
    """Case 1: 8-card DP=2 x CP=2 x TP=2 per-layer aux_loss with zero-backward-comm check."""
    assert world_size == 8, f"Expected 8 NPUs, got {world_size}"
    mesh = init_device_mesh("npu", (2, 2, 2), mesh_dim_names=("dp", "cp", "tp"))
    dp_idx = mesh.get_local_rank("dp")
    cp_idx = mesh.get_local_rank("cp")
    tp_idx = mesh.get_local_rank("tp")
    seq_shard_idx = cp_idx * 2 + tp_idx
    seq_groups = (mesh["cp"].get_group(), mesh["tp"].get_group())

    for dtype, atol, rtol in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 2e-2)):
        for ckpt_mode in ("none", "non_reentrant", "reentrant"):
            # Two layers in the same microstep share 1 scalar backward all_reduce per axis group.
            layer0 = _make_gate(
                device, scoring_func="softmax", load_balancing_type="aux_loss",
                aux_loss_coeff=0.08, dtype=dtype, seed=101,
            )
            layer1 = _make_gate(
                device, scoring_func="sigmoid", load_balancing_type="aux_loss",
                aux_loss_coeff=0.12, dtype=dtype, seed=202,
            )
            ref0 = deepcopy(layer0)
            ref1 = deepcopy(layer1)

            # Full sequence per DP replica has 16 tokens split across 4 (CP x TP) shards.
            # Shard 3 is intentionally all-masked (empty valid shard) on DP=1 to test edge handling.
            gen = torch.Generator(device="cpu").manual_seed(3000 + dp_idx)
            full_hidden_cpu = torch.randn(16, 16, generator=gen, dtype=dtype)
            full_mask_cpu = torch.tensor(
                [True, True, False, True, True, True, True, False,
                 True, False, True, True, True, True, False, True],
                dtype=torch.bool,
            )
            if dp_idx == 1:
                full_mask_cpu[12:16] = False

            shard_start = seq_shard_idx * 4
            shard_end = shard_start + 4
            local_hidden = full_hidden_cpu[shard_start:shard_end].to(device).requires_grad_(True)
            local_mask = full_mask_cpu[shard_start:shard_end].to(device)
            # Uneven per-rank scalar loss scale (simulates token-weighted FSDP / BaseTrainer).
            rank_scale = float(0.15 + 0.05 * ((rank + 1) % 4))

            def _run_layer(gate: GateModule, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
                _, weights, _ = gate(x, token_mask=mask, sequence_partition_groups=seq_groups)
                return weights

            with aux_loss_scale_context():
                if ckpt_mode == "none":
                    w0 = _run_layer(layer0, local_hidden, local_mask)
                    w1 = _run_layer(layer1, local_hidden, local_mask)
                elif ckpt_mode == "non_reentrant":
                    w0 = checkpoint(_run_layer, layer0, local_hidden, local_mask, use_reentrant=False)
                    w1 = checkpoint(_run_layer, layer1, local_hidden, local_mask, use_reentrant=False)
                else:
                    w0 = checkpoint(_run_layer, layer0, local_hidden, local_mask, use_reentrant=True)
                    w1 = checkpoint(_run_layer, layer1, local_hidden, local_mask, use_reentrant=True)
                monitor = MoEMonitorCallback(torch.nn.ModuleList([layer0, layer1]))
                with patch("torch.distributed.all_reduce", wraps=dist.all_reduce) as reductions:
                    monitor.sync_aux_loss_metrics()
                    monitor.sync_aux_loss_metrics()
                shapes = [tuple(call.args[0].shape) for call in reductions.call_args_list]
                assert shapes == [(2,), (2,)], f"Expected two packed CP/TP reductions, got {shapes}"
                local_loss = (w0.sum() + w1.sum()) * 0.0
                bind_aux_loss_scale(local_loss)
                if ckpt_mode == "none":
                    with patch(
                        "hyper_parallel.components.losses.aux_loss.dist.all_reduce",
                        wraps=dist.all_reduce,
                    ) as reduce_calls:
                        (local_loss * rank_scale).backward()
                    all_reduce_calls = [tuple(call.args[0].shape) for call in reduce_calls.call_args_list]
                    # Across 2 layers and 2 sequence axes (CP, TP), backward reduces the scalar scale ONCE per axis.
                    assert all_reduce_calls == [(), ()], (
                        f"Expected 2 cached scalar backward all_reduces across 2 layers, got {all_reduce_calls}"
                    )
                else:
                    (local_loss * rank_scale).backward()

            # Reduce parameter grads across all 8 ranks (average over world_size).
            for param in (layer0.weight, layer1.weight):
                dist.all_reduce(param.grad)
                param.grad.div_(world_size)

            # Single-card exact oracle over both DP replicas.
            # On each DP replica d, effective combined scale across its 4 (CP x TP) shards is sum(rank_scale).
            ref_total = torch.zeros((), device=device, dtype=torch.float32)
            local_dp_ref_hidden = None
            expected_aux0_dp = None
            expected_aux1_dp = None
            for d in range(2):
                gen_d = torch.Generator(device="cpu").manual_seed(3000 + d)
                h_d = torch.randn(16, 16, generator=gen_d, dtype=dtype).to(device).requires_grad_(True)
                m_d = torch.tensor(
                    [True, True, False, True, True, True, True, False,
                     True, False, True, True, True, True, False, True],
                    dtype=torch.bool,
                )
                if d == 1:
                    m_d[12:16] = False
                m_d = m_d.to(device)
                # Global ranks belonging to DP replica d are d*4 .. d*4+3 (with (2,2,2) layout).
                replica_scale_sum = sum(0.15 + 0.05 * ((d * 4 + s + 1) % 4) for s in range(4))
                logits0 = F.linear(h_d.float(), ref0.weight.float())  # pylint: disable=not-callable
                logits1 = F.linear(h_d.float(), ref1.weight.float())  # pylint: disable=not-callable
                aux0 = _oracle_switch_aux_loss(
                    logits0, scoring_func="softmax", num_experts=8, top_k=2, token_mask=m_d,
                )
                aux1 = _oracle_switch_aux_loss(
                    logits1, scoring_func="sigmoid", num_experts=8, top_k=2, token_mask=m_d,
                )
                if d == dp_idx:
                    local_dp_ref_hidden = h_d
                    expected_aux0_dp = aux0.detach()
                    expected_aux1_dp = aux1.detach()
                ref_total = ref_total + (replica_scale_sum / world_size) * (0.08 * aux0 + 0.12 * aux1)
            ref_total.backward()

            torch.testing.assert_close(
                layer0.last_aux_loss.float().cpu(), expected_aux0_dp.float().cpu(),
                atol=atol, rtol=rtol, msg=f"aux0 dtype={dtype} ckpt={ckpt_mode}",
            )
            torch.testing.assert_close(
                layer1.last_aux_loss.float().cpu(), expected_aux1_dp.float().cpu(),
                atol=atol, rtol=rtol, msg=f"aux1 dtype={dtype} ckpt={ckpt_mode}",
            )
            torch.testing.assert_close(
                layer0.weight.grad.float().cpu(), ref0.weight.grad.float().cpu(),
                atol=atol, rtol=rtol, msg=f"grad0 dtype={dtype} ckpt={ckpt_mode}",
            )
            torch.testing.assert_close(
                layer1.weight.grad.float().cpu(), ref1.weight.grad.float().cpu(),
                atol=atol, rtol=rtol, msg=f"grad1 dtype={dtype} ckpt={ckpt_mode}",
            )
            # Local hidden.grad is un-averaged across world_size, so multiply oracle hidden.grad by world_size.
            expected_local_h_grad = local_dp_ref_hidden.grad[shard_start:shard_end] * world_size
            torch.testing.assert_close(
                local_hidden.grad.float().cpu(), expected_local_h_grad.float().cpu(),
                atol=atol, rtol=rtol, msg=f"hgrad dtype={dtype} ckpt={ckpt_mode}",
            )


def _run_seq_aux_loss_8cards(device: torch.device, world_size: int) -> None:
    """Case 2: 8-card DP=2 x CP=4 packed variable-length seq_aux_loss with a token mask."""
    assert world_size == 8, f"Expected 8 NPUs, got {world_size}"
    mesh = init_device_mesh("npu", (2, 4), mesh_dim_names=("dp", "cp"))
    dp_idx = mesh.get_local_rank("dp")
    cp_idx = mesh.get_local_rank("cp")
    cp_group = mesh["cp"].get_group()

    for scoring_func in ("sqrtsoftplus", "sigmoid"):
        for ckpt_mode in ("none", "non_reentrant", "reentrant"):
            gate = _make_gate(
                device, scoring_func=scoring_func, load_balancing_type="seq_aux_loss",
                aux_loss_coeff=0.1, dtype=torch.float32, seed=405,
            )
            ref = deepcopy(gate)

            # 16 tokens split across 4 CP ranks (4 tokens each), 3 logical sequences:
            # seq 0 spans all 4 ranks; seq 1 spans ranks 0-1; seq 2 lives only on rank 2;
            # rank 3 has all-masked tokens on DP=1.
            gen = torch.Generator(device="cpu").manual_seed(5000 + dp_idx)
            full_hidden = torch.randn(16, 16, generator=gen, dtype=torch.float32)
            full_seq_ids = torch.tensor(
                [0, 1, 0, 1,   1, 0, 1, 0,   2, 2, 0, 2,   0, 0, 0, 0],
                dtype=torch.int64,
            )
            full_mask = torch.tensor(
                [True, True, True, False,  True, True, False, True,
                 True, True, True, True,   True, False, True, True],
                dtype=torch.bool,
            )
            if dp_idx == 1:
                full_mask[12:16] = False

            s0, s1 = cp_idx * 4, (cp_idx + 1) * 4
            local_hidden = full_hidden[s0:s1].to(device).requires_grad_(True)
            local_seq_ids = full_seq_ids[s0:s1].to(device)
            local_mask = full_mask[s0:s1].to(device)
            rank_scale = 0.25

            def _fwd(x: torch.Tensor, mask: torch.Tensor, sids: torch.Tensor,
                     router: GateModule = gate) -> torch.Tensor:
                _, w, _ = router(
                    x, token_mask=mask, sequence_ids=sids, num_sequences=3,
                    sequence_partition_groups=(cp_group,),
                )
                return w

            with aux_loss_scale_context():
                if ckpt_mode == "none":
                    weights = _fwd(local_hidden, local_mask, local_seq_ids)
                elif ckpt_mode == "non_reentrant":
                    weights = checkpoint(_fwd, local_hidden, local_mask, local_seq_ids, use_reentrant=False)
                else:
                    weights = checkpoint(_fwd, local_hidden, local_mask, local_seq_ids, use_reentrant=True)
                MoEMonitorCallback(gate).sync_aux_loss_metrics()
                local_loss = weights.sum() * 0.0
                bind_aux_loss_scale(local_loss)
                (local_loss * rank_scale).backward()

            dist.all_reduce(gate.weight.grad)
            gate.weight.grad.div_(world_size)

            ref_total = torch.zeros((), device=device, dtype=torch.float32)
            expected_aux = None
            ref_hidden_dp = None
            for d in range(2):
                gen_d = torch.Generator(device="cpu").manual_seed(5000 + d)
                h_d = torch.randn(16, 16, generator=gen_d, dtype=torch.float32).to(device).requires_grad_(True)
                m_d = full_mask.clone()
                if d == 0:
                    m_d[12:16] = torch.tensor([True, False, True, True])
                else:
                    m_d[12:16] = False
                m_d = m_d.to(device)
                logits_d = F.linear(h_d, ref.weight)  # pylint: disable=not-callable
                aux_d = _oracle_seq_aux_loss(
                    logits_d, torch.zeros_like(full_seq_ids, device=device), 1,
                    scoring_func=scoring_func, num_experts=8, top_k=2,
                    token_mask=m_d,
                )
                if d == dp_idx:
                    expected_aux = aux_d.detach()
                    ref_hidden_dp = h_d
                # Each DP replica has 4 CP ranks with rank_scale=0.25 -> sum = 1.0; divided by world_size=8.
                ref_total = ref_total + (4 * rank_scale / world_size) * (0.1 * aux_d)
            ref_total.backward()

            torch.testing.assert_close(gate.last_aux_loss.cpu(), expected_aux.cpu(), atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(gate.weight.grad.cpu(), ref.weight.grad.cpu(), atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(
                local_hidden.grad.cpu(), (ref_hidden_dp.grad[s0:s1] * world_size).cpu(), atol=1e-5, rtol=1e-4,
            )


def _run_global_aux_loss_8cards(device: torch.device, rank: int, world_size: int) -> None:
    """Case 3: 8-card DP=4 x CP=2 Qwen3 global_aux_loss across GA microbatches & 2 optimizer steps."""
    assert world_size == 8, f"Expected 8 NPUs, got {world_size}"
    mesh = init_device_mesh("npu", (4, 2), mesh_dim_names=("dp", "cp"))
    dp_group = mesh["dp"].get_group()
    cp_group = mesh["cp"].get_group()
    global_groups = (dp_group, cp_group)

    for dtype, atol, rtol in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 2e-2)):
        for ckpt_mode in ("none", "non_reentrant", "reentrant"):
            gate = _make_gate(
                device, scoring_func="softmax", load_balancing_type="global_aux_loss",
                aux_loss_coeff=0.06, dtype=dtype, seed=707,
            )
            ref = deepcopy(gate)
            gate.dp_groups = (dp_group,)
            gate.sequence_partition_groups = (cp_group,)
            assert gate.global_partition_groups == global_groups
            assert gate.global_tokens_per_expert.dtype == torch.int64
            assert gate.ga_steps.dtype == torch.int64
            assert gate.global_tokens_per_expert.device == device

            model_wrapper = torch.nn.ModuleList([gate])
            callback = MoEMonitorCallback(model=model_wrapper, dp_group=dp_group, cp_group=cp_group)

            # Run 2 full optimizer steps: Step 0 has 3 GA microbatches, Step 1 has 2 GA microbatches.
            for step_idx, num_microbatches in enumerate((3, 2)):
                gate.zero_grad(set_to_none=True)
                ref.zero_grad(set_to_none=True)
                oracle_cum_counts = torch.zeros(8, device=device, dtype=torch.int64)

                for mb_idx in range(num_microbatches):
                    # 8 ranks x 6 tokens = 48 global tokens per microbatch.
                    gen = torch.Generator(device="cpu").manual_seed(9000 + step_idx * 100 + mb_idx)
                    full_hidden = torch.randn(48, 16, generator=gen, dtype=dtype)
                    full_mask = (torch.arange(48) + mb_idx + step_idx) % 5 != 0
                    # Make rank 7 fully masked on mb_idx == 1 to verify empty shard safety.
                    if mb_idx == 1:
                        full_mask[42:48] = False

                    local_hidden = full_hidden[rank * 6:(rank + 1) * 6].to(device).requires_grad_(True)
                    local_mask = full_mask[rank * 6:(rank + 1) * 6].to(device)
                    mb_scale = 1.0 / num_microbatches

                    def _fwd(x: torch.Tensor, mask: torch.Tensor, router: GateModule = gate) -> torch.Tensor:
                        _, w, _ = router(x, token_mask=mask)
                        return w

                    with aux_loss_scale_context():
                        if ckpt_mode == "none":
                            weights = _fwd(local_hidden, local_mask)
                        elif ckpt_mode == "non_reentrant":
                            weights = checkpoint(_fwd, local_hidden, local_mask, use_reentrant=False)
                        else:
                            weights = checkpoint(_fwd, local_hidden, local_mask, use_reentrant=True)
                        callback.sync_aux_loss_metrics()
                        local_loss = weights.sum() * 0.0
                        bind_aux_loss_scale(local_loss)
                        (local_loss * mb_scale).backward()

                    # Verify running tracker state on every rank after each microbatch.
                    assert int(gate.ga_steps.item()) == mb_idx + 1, (
                        f"ckpt={ckpt_mode} step={step_idx} mb={mb_idx}: expected ga_steps={mb_idx + 1}, "
                        f"got {int(gate.ga_steps.item())}"
                    )

                    # Exact single-card Qwen3 global-batch oracle for this microbatch.
                    ref_h = full_hidden.to(device).requires_grad_(True)
                    ref_m = full_mask.to(device)
                    ref_logits = F.linear(ref_h.float(), ref.weight.float())  # pylint: disable=not-callable
                    ref_scores = routing_scores(ref_logits, "softmax")
                    ref_probs = ref_scores / ref_scores.sum(dim=-1, keepdim=True)
                    ref_selected = ref_scores.detach().topk(2, dim=-1).indices
                    mb_counts = torch.zeros(8, device=device, dtype=torch.int64).scatter_add(
                        0, ref_selected.reshape(-1),
                        ref_m.to(torch.int64).unsqueeze(-1).expand(-1, 2).reshape(-1),
                    )
                    oracle_cum_counts = oracle_cum_counts + mb_counts
                    avg_counts = oracle_cum_counts.float() / float(mb_idx + 1)
                    fraction = avg_counts / (2 * ref_m.float().sum().clamp_min(1.0))
                    valid_f = ref_m.float()
                    mean_prob = (ref_probs * valid_f.unsqueeze(-1)).sum(dim=0) / valid_f.sum().clamp_min(1.0)
                    expected_global_aux = 8.0 * (fraction * mean_prob).sum()
                    (expected_global_aux * 0.06 * mb_scale).backward()

                    torch.testing.assert_close(gate.global_tokens_per_expert.cpu(), oracle_cum_counts.cpu())
                    torch.testing.assert_close(
                        gate.last_aux_loss.float().cpu(), expected_global_aux.detach().float().cpu(),
                        atol=atol, rtol=rtol,
                    )
                    # Local hidden.grad sees sum(mb_scale across 8 ranks) = 8 * mb_scale before DP avg.
                    expected_local_h_grad = ref_h.grad[rank * 6:(rank + 1) * 6] * world_size
                    torch.testing.assert_close(
                        local_hidden.grad.float().cpu(), expected_local_h_grad.float().cpu(),
                        atol=atol, rtol=rtol,
                    )

                # After all GA microbatches, DDP/FSDP averages weight.grad across all 8 ranks.
                dist.all_reduce(gate.weight.grad)
                gate.weight.grad.div_(world_size)
                torch.testing.assert_close(
                    gate.weight.grad.float().cpu(), ref.weight.grad.float().cpu(), atol=atol, rtol=rtol,
                )

                # Step end callback MUST reset global trackers cleanly before Step 1.
                callback.on_step_end()
                assert int(gate.ga_steps.item()) == 0
                assert torch.equal(
                    gate.global_tokens_per_expert.cpu(), torch.zeros(8, dtype=torch.int64),
                )


def _run_loss_free_8cards(device: torch.device, rank: int, world_size: int) -> None:
    """Case 4: 8-card DP=4 x CP=2 loss-free + coalesced sync + DTensor bias + combined aux."""
    assert world_size == 8, f"Expected 8 NPUs, got {world_size}"
    mesh = init_device_mesh("npu", (4, 2), mesh_dim_names=("dp", "cp"))
    dp_group = mesh["dp"].get_group()
    cp_group = mesh["cp"].get_group()
    sync_groups = (dp_group, cp_group)

    # Layer 0: pure loss-free with correction bias.
    layer0 = _make_gate(
        device, scoring_func="sigmoid", load_balancing_type="none", aux_loss_coeff=0.0,
        enable_expert_bias=True, bias_update_rate=0.01, seed=801,
    )
    # Layer 1: combined loss-free + seq_aux_loss + activation checkpointing.
    layer1 = _make_gate(
        device, scoring_func="sqrtsoftplus", load_balancing_type="seq_aux_loss", aux_loss_coeff=0.05,
        enable_expert_bias=True, bias_update_rate=0.005, seed=802,
    )
    # Layer 2: loss-free with FSDP-like DTensor Shard(0) bias across DP mesh.
    layer2 = _make_gate(
        device, scoring_func="sigmoid", load_balancing_type="none", aux_loss_coeff=0.0,
        enable_expert_bias=True, bias_update_rate=0.02, seed=803,
    )
    # Layer 3: frozen loss-free (rate=0.0) & Layer 4: eval-mode router (both must keep bias unchanged).
    layer3 = _make_gate(
        device, scoring_func="sigmoid", load_balancing_type="none", aux_loss_coeff=0.0,
        enable_expert_bias=True, bias_update_rate=0.0, seed=804,
    )
    layer4 = _make_gate(
        device, scoring_func="sigmoid", load_balancing_type="none", aux_loss_coeff=0.0,
        enable_expert_bias=True, bias_update_rate=0.01, seed=805,
    )
    layer4.eval()

    with torch.no_grad():
        layer0.bias.copy_(torch.linspace(-0.2, 0.2, 8, device=device))
        layer1.bias.copy_(torch.tensor([0.8, -0.6, 0.4, -0.5, 0.3, -0.2, 0.1, -0.7], device=device))
        layer2.bias.copy_(torch.linspace(0.3, -0.3, 8, device=device))
        layer3.bias.copy_(torch.full((8,), 0.42, device=device))
        layer4.bias.copy_(torch.full((8,), -0.25, device=device))

    ref0, ref1, ref2 = deepcopy(layer0), deepcopy(layer1), deepcopy(layer2)

    for layer in (layer0, layer1, layer2, layer3, layer4):
        layer.dp_groups = (dp_group,)
        layer.sequence_partition_groups = (cp_group,)
        layer.expert_bias_update_groups = sync_groups

    # 8 ranks x 6 tokens = 48 global tokens across 2 GA microbatches.
    expected_counts = [torch.zeros(8, device=device, dtype=torch.int64) for _ in range(3)]
    for mb_idx, ckpt_reentrant in enumerate((False, True)):
        gen = torch.Generator(device="cpu").manual_seed(11000 + mb_idx)
        full_hidden = torch.randn(48, 16, generator=gen, dtype=torch.float32)
        full_mask = (torch.arange(48) + mb_idx) % 7 != 0
        # 2 sequences per DP replica (12 tokens split across 2 CP ranks -> 6 tokens per rank).
        dp_idx = mesh.get_local_rank("dp")
        local_hidden = full_hidden[rank * 6:(rank + 1) * 6].to(device).requires_grad_(True)
        local_mask = full_mask[rank * 6:(rank + 1) * 6].to(device)
        local_seq_ids = torch.tensor([0, 0, 0, 1, 1, 1], device=device, dtype=torch.int64)

        def _fwd_l1(x: torch.Tensor, mask: torch.Tensor, sids: torch.Tensor) -> torch.Tensor:
            _, w, _ = layer1(
                x.view(2, 3, -1), token_mask=mask.view(2, 3), sequence_ids=sids.view(2, 3), num_sequences=2,
                sequence_partition_groups=(cp_group,),
            )
            return w

        with aux_loss_scale_context():
            _, w0, _ = layer0(local_hidden, token_mask=local_mask)
            w1 = checkpoint(_fwd_l1, local_hidden, local_mask, local_seq_ids, use_reentrant=ckpt_reentrant)
            _, w2, _ = layer2(local_hidden, token_mask=local_mask)
            _, w3, _ = layer3(local_hidden, token_mask=local_mask)
            with torch.no_grad():
                layer4(local_hidden.detach(), token_mask=local_mask)
            MoEMonitorCallback(layer1).sync_aux_loss_metrics()
            local_loss = (w0.sum() + w1.sum() + w2.sum() + w3.sum()) * 0.0
            bind_aux_loss_scale(local_loss)
            (local_loss * 0.5).backward()

        # Verify Layer 0 has no aux loss and Layer 1 has exact unbiased seq_aux_loss.
        assert layer0.last_aux_loss is None
        dp_start = dp_idx * 12
        dp_h = full_hidden[dp_start:dp_start + 12].to(device)
        dp_m = full_mask[dp_start:dp_start + 12].to(device)
        dp_sids = torch.cat([local_seq_ids, local_seq_ids])
        expected_l1_aux = _oracle_seq_aux_loss(
            F.linear(dp_h, ref1.weight), dp_sids, 2,  # pylint: disable=not-callable
            scoring_func="sqrtsoftplus", num_experts=8, top_k=2,
            token_mask=dp_m,
        )
        torch.testing.assert_close(layer1.last_aux_loss.cpu(), expected_l1_aux.detach().cpu(), atol=1e-5, rtol=1e-4)

        # Accumulate exact global dispatch counts for oracle bias updates.
        full_h_dev = full_hidden.to(device)
        full_m_dev = full_mask.to(device).to(torch.int64)
        for idx, ref_gate in enumerate((ref0, ref1, ref2)):
            ref_scores = routing_scores(F.linear(full_h_dev, ref_gate.weight), ref_gate.scoring_func)  # pylint: disable=not-callable
            _, ref_idx = select_topk_scores(
                ref_scores, top_k=2, correction_bias=ref_gate.bias,
            )
            expected_counts[idx].scatter_add_(
                0, ref_idx.to(torch.int64).reshape(-1),
                full_m_dev.unsqueeze(-1).expand(-1, 2).reshape(-1),
            )

    # Shard Layer 2's bias as FSDP DTensor Shard(0) over dp mesh before syncing!
    layer2.bias = torch.nn.Parameter(distribute_tensor(layer2.bias, mesh["dp"], [Shard(0)]), requires_grad=False)

    # Coalesced multi-layer bias sync must stack Layers 0, 1, 2 into 1 all_reduce per axis group (2 total).
    reduce_shapes = []
    orig_all_reduce = dist.all_reduce

    def _track_all_reduce(tensor, *args, **kwargs):
        reduce_shapes.append(tuple(tensor.shape))
        return orig_all_reduce(tensor, *args, **kwargs)

    with patch("hyper_parallel.components.modules.moe.moe_utils.dist.all_reduce", side_effect=_track_all_reduce):
        sync_and_update_expert_biases([layer0, layer1, layer2, layer3, layer4])

    # Layers 0, 1, 2 are active (stacked [3, 8]); Layer 3 (rate=0.0) & Layer 4 (eval) are skipped.
    assert reduce_shapes == [(3, 8), (3, 8)], (
        f"Expected 2 coalesced all_reduces of shape (3, 8) (DP + CP), got {reduce_shapes}"
    )

    # Verify exact oracle bias on every rank + identical across all 8 NPUs.
    for idx, (layer, ref_gate, rate) in enumerate(((layer0, ref0, 0.01), (layer1, ref1, 0.005), (layer2, ref2, 0.02))):
        counts_f = expected_counts[idx].float()
        expected_bias = ref_gate.bias + rate * (counts_f.mean() - counts_f).sign()
        actual_bias = (
            layer.bias.redistribute(mesh["dp"], [Replicate()]).to_local()
            if hasattr(layer.bias, "redistribute")
            else layer.bias
        )
        torch.testing.assert_close(actual_bias.cpu(), expected_bias.cpu(), atol=1e-6, rtol=1e-6)
        gathered = [torch.zeros_like(actual_bias) for _ in range(world_size)]
        dist.all_gather(gathered, actual_bias.contiguous())
        for r in range(1, world_size):
            torch.testing.assert_close(gathered[0].cpu(), gathered[r].cpu(), atol=0.0, rtol=0.0)
        assert torch.equal(layer.tokens_per_expert.cpu(), torch.zeros(8, dtype=torch.int64))

    # Frozen (rate=0.0) and eval layers keep their exact initial biases and zeroed counters.
    torch.testing.assert_close(layer3.bias.cpu(), torch.full((8,), 0.42))
    assert torch.equal(layer3.tokens_per_expert.cpu(), torch.zeros(8, dtype=torch.int64))
    torch.testing.assert_close(layer4.bias.cpu(), torch.full((8,), -0.25))
    assert torch.equal(layer4.tokens_per_expert.cpu(), torch.zeros(8, dtype=torch.int64))


def _run_bind_parallel_8cards(device: torch.device, rank: int, world_size: int) -> None:
    """Case 5: Verify GateModule.bind_parallel auto-wires DP x CP x TP groups on 8 NPUs."""
    assert world_size == 8, f"Expected 8 NPUs, got {world_size}"
    mesh = init_device_mesh("npu", (2, 2, 2), mesh_dim_names=("dp", "cp", "tp"))
    mesh_context = SimpleNamespace(device_mesh=mesh, sequence_parallel=True, ep_size=1)
    binding = SimpleNamespace(mesh_binding=SimpleNamespace(mesh_context=mesh_context))

    gate = _make_gate(
        device, scoring_func="softmax", load_balancing_type="global_aux_loss",
        aux_loss_coeff=0.05, enable_expert_bias=True, bias_update_rate=0.01, seed=909,
    )
    gate.bind_parallel(binding)
    assert len(gate.dp_groups) == 1
    assert len(gate.sequence_partition_groups) == 2
    assert len(gate.global_partition_groups) == 3
    assert len(gate.expert_bias_update_groups) == 3

    gen = torch.Generator(device="cpu").manual_seed(12345)
    full_hidden = torch.randn(32, 16, generator=gen)
    local_hidden = full_hidden[rank * 4:(rank + 1) * 4].to(device).requires_grad_(True)
    with aux_loss_scale_context():
        _, weights, _ = gate(local_hidden)
        loss = weights.sum() * 0.0
        bind_aux_loss_scale(loss)
        loss.backward()
    # All 8 ranks must agree on the raw counts without synchronizing logging metrics.
    gathered_counts = [torch.zeros_like(gate.global_tokens_per_expert) for _ in range(world_size)]
    dist.all_gather(gathered_counts, gate.global_tokens_per_expert.contiguous())
    for r in range(1, world_size):
        assert torch.equal(gathered_counts[0].cpu(), gathered_counts[r].cpu())
    assert int(gate.global_tokens_per_expert.sum().item()) == 32 * 2


def _run_list_aux_losses_8cards(device: torch.device, world_size: int) -> None:
    """Case 6: Megatron list [aux_loss, seq_aux_loss, global_aux_loss] + loss-free under HP recompute."""
    assert world_size == 8, f"Expected 8 NPUs, got {world_size}"
    mesh = init_device_mesh("npu", (2, 2, 2), mesh_dim_names=("dp", "cp", "tp"))
    dp_idx = mesh.get_local_rank("dp")
    cp_idx = mesh.get_local_rank("cp")
    tp_idx = mesh.get_local_rank("tp")
    seq_shard_idx = cp_idx * 2 + tp_idx
    dp_group = mesh["dp"].get_group()
    seq_groups = (mesh["cp"].get_group(), mesh["tp"].get_group())
    global_groups = (dp_group, *seq_groups)

    for use_reentrant in (False, True):
        gate = _make_gate(
            device,
            scoring_func="sigmoid",
            load_balancing_type=["aux_loss", "seq_aux_loss", "global_aux_loss"],
            aux_loss_coeff=[0.04, 0.06, 0.08],
            enable_expert_bias=True,
            bias_update_rate=0.01,
            seed=999,
        )
        with torch.no_grad():
            gate.bias.copy_(torch.tensor([0.3, -0.2, 0.4, -0.3, 0.2, -0.1, 0.1, -0.4], device=device))
        ref = deepcopy(gate)
        gate.dp_groups = (dp_group,)
        gate.sequence_partition_groups = seq_groups
        assert gate.global_partition_groups == global_groups
        gate.expert_bias_update_groups = global_groups
        callback = MoEMonitorCallback(torch.nn.ModuleList([gate]), dp_group=dp_group)

        oracle_global_counts = torch.zeros(8, device=device, dtype=torch.int64)
        oracle_dispatch_counts = torch.zeros(8, device=device, dtype=torch.int64)
        num_microbatches = 2
        mb_scale = 1.0 / num_microbatches

        for mb_idx in range(num_microbatches):
            # 2 DP replicas x 16 tokens each = 32 global tokens; 4 (CP x TP) shards x 4 tokens per DP replica.
            gen_all = torch.Generator(device="cpu").manual_seed(14000 + mb_idx)
            all_hidden = torch.randn(2, 16, 16, generator=gen_all, dtype=torch.float32)
            full_seq_ids = torch.tensor(
                [0, 0, 1, 1,  0, 1, 0, 1,  1, 1, 0, 0,  0, 1, 1, 0],
                dtype=torch.int64,
            )
            all_mask = torch.ones(2, 16, dtype=torch.bool)
            all_mask[0, [2, 9]] = False
            all_mask[1, [5, 14]] = False

            s0, s1 = seq_shard_idx * 4, (seq_shard_idx + 1) * 4
            local_hidden = all_hidden[dp_idx, s0:s1].to(device).requires_grad_(True)
            local_mask = all_mask[dp_idx, s0:s1].to(device)
            local_seq_ids = full_seq_ids[s0:s1].to(device)
            recompute_flags: list[bool] = []

            def _make_fwd(router: GateModule, flags: list[bool]):
                def _fwd(x: torch.Tensor, mask: torch.Tensor, sids: torch.Tensor) -> torch.Tensor:
                    flags.append(is_recomputing())
                    _, w, _ = router(x, token_mask=mask, sequence_ids=sids, num_sequences=2)
                    return w
                return _fwd

            fwd_fn = _make_fwd(gate, recompute_flags)

            with aux_loss_scale_context():
                weights = checkpoint(fwd_fn, local_hidden, local_mask, local_seq_ids, use_reentrant=use_reentrant)
                callback.sync_aux_loss_metrics()
                local_loss = weights.sum() * 0.0
                bind_aux_loss_scale(local_loss)
                (local_loss * mb_scale).backward()

            assert recompute_flags == [False, True], (
                f"use_reentrant={use_reentrant} mb={mb_idx}: expected [False, True], got {recompute_flags}"
            )
            assert int(gate.ga_steps.item()) == mb_idx + 1

            # Build exact single-card oracle over all 32 global tokens (2 DP replicas x 16 tokens).
            ref_h = all_hidden.reshape(32, 16).to(device).requires_grad_(True)
            ref_m = all_mask.reshape(32).to(device)
            ref_logits = F.linear(ref_h, ref.weight)  # pylint: disable=not-callable
            ref_scores = routing_scores(ref_logits, "sigmoid")
            ref_probs = ref_scores / ref_scores.sum(dim=-1, keepdim=True)
            ref_unbiased_ids = ref_scores.detach().topk(2, dim=-1, sorted=False).indices
            mb_global_counts = torch.zeros(8, device=device, dtype=torch.int64).scatter_add(
                0, ref_unbiased_ids.reshape(-1),
                ref_m.to(torch.int64).unsqueeze(-1).expand(-1, 2).reshape(-1),
            )
            oracle_global_counts = oracle_global_counts + mb_global_counts
            avg_counts = oracle_global_counts.float() / float(mb_idx + 1)
            fraction = avg_counts / (2 * ref_m.float().sum().clamp_min(1.0))
            valid_f = ref_m.float()
            mean_prob = (ref_probs * valid_f.unsqueeze(-1)).sum(dim=0) / valid_f.sum().clamp_min(1.0)
            expected_global = 8.0 * (fraction * mean_prob).sum()

            # Per-DP aux_loss and seq_aux_loss (4 CPxTP ranks per DP replica sum mb_scale -> 4 * mb_scale).
            ref_objective = expected_global * 0.08 * mb_scale
            expected_dp_aux = None
            expected_dp_seq = None
            for d in range(2):
                logits_d = ref_logits[d * 16:(d + 1) * 16]
                mask_d = ref_m[d * 16:(d + 1) * 16]
                aux_d = _oracle_switch_aux_loss(
                    logits_d, scoring_func="sigmoid", num_experts=8, top_k=2, token_mask=mask_d,
                )
                seq_d = _oracle_seq_aux_loss(
                    logits_d, torch.zeros_like(full_seq_ids, device=device), 1,
                    scoring_func="sigmoid", num_experts=8, top_k=2, token_mask=mask_d,
                )
                if d == dp_idx:
                    expected_dp_aux = aux_d.detach()
                    expected_dp_seq = seq_d.detach()
                ref_objective = ref_objective + (4.0 * mb_scale / world_size) * (0.04 * aux_d + 0.06 * seq_d)
            ref_objective.backward()

            # Dispatch counts for loss-free bias update (biased selection).
            _, ref_dispatch_ids = select_topk_scores(
                ref_scores.detach(), top_k=2, correction_bias=ref.bias,
            )
            oracle_dispatch_counts.scatter_add_(
                0, ref_dispatch_ids.to(torch.int64).reshape(-1),
                ref_m.to(torch.int64).unsqueeze(-1).expand(-1, 2).reshape(-1),
            )

            torch.testing.assert_close(gate.global_tokens_per_expert.cpu(), oracle_global_counts.cpu())
            torch.testing.assert_close(
                gate.last_aux_losses["aux_loss"].cpu(), expected_dp_aux.cpu(), atol=1e-5, rtol=1e-4,
            )
            torch.testing.assert_close(
                gate.last_aux_losses["seq_aux_loss"].cpu(), expected_dp_seq.cpu(), atol=1e-5, rtol=1e-4,
            )
            torch.testing.assert_close(
                gate.last_aux_losses["global_aux_loss"].cpu(), expected_global.detach().cpu(), atol=1e-5, rtol=1e-4,
            )
            torch.testing.assert_close(
                gate.last_aux_loss.cpu(),
                (expected_dp_aux + expected_dp_seq + expected_global.detach()).cpu(),
                atol=1e-5, rtol=1e-4,
            )
            local_slice_start = dp_idx * 16 + s0
            expected_local_h_grad = ref_h.grad[local_slice_start:local_slice_start + 4] * world_size
            torch.testing.assert_close(local_hidden.grad.cpu(), expected_local_h_grad.cpu(), atol=1e-5, rtol=1e-4)

        dist.all_reduce(gate.weight.grad)
        gate.weight.grad.div_(world_size)
        torch.testing.assert_close(gate.weight.grad.cpu(), ref.weight.grad.cpu(), atol=1e-5, rtol=1e-4)

        means_by_type = callback.last_mean_aux_losses_by_type
        assert set(means_by_type.keys()) == {"aux_loss", "seq_aux_loss", "global_aux_loss"}
        callback.on_step_end()
        counts_f = oracle_dispatch_counts.float()
        expected_bias = ref.bias + 0.01 * (counts_f.mean() - counts_f).sign()
        torch.testing.assert_close(gate.bias.cpu(), expected_bias.cpu(), atol=1e-6, rtol=1e-6)
        assert int(gate.ga_steps.item()) == 0
        assert torch.equal(gate.global_tokens_per_expert.cpu(), torch.zeros(8, dtype=torch.int64))
        assert torch.equal(gate.tokens_per_expert.cpu(), torch.zeros(8, dtype=torch.int64))


class _DenseRoutedExperts(torch.nn.Module):
    """Exact FP32 routed experts for multi-step E2E FSDP/recompute self-consistency checks."""

    def __init__(self, num_experts: int, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.w1 = torch.nn.Parameter(torch.empty(num_experts, hidden, intermediate))
        self.w2 = torch.nn.Parameter(torch.empty(num_experts, intermediate, hidden))
        torch.nn.init.normal_(self.w1, std=0.05)
        torch.nn.init.normal_(self.w2, std=0.05)

    def forward(self, hidden_states: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, orig_shape[-1])
        out = torch.zeros_like(x)
        for k in range(indices.shape[-1]):
            eid = indices[:, k].long()
            h = F.silu(torch.bmm(x.unsqueeze(1), self.w1[eid])).squeeze(1)
            y = torch.bmm(h.unsqueeze(1), self.w2[eid]).squeeze(1)
            out = out + y * weights[:, k:k + 1]
        return out.reshape(orig_shape)


class _MiniMoEBlock(torch.nn.Module):
    """One MoE residual block combining LayerNorm, GateModule, and dense experts."""

    def __init__(self, gate_cfg: SimpleNamespace) -> None:
        super().__init__()
        self.norm = torch.nn.LayerNorm(32)
        self.gate = GateModule(config=gate_cfg)
        self.experts = _DenseRoutedExperts(8, 32, 48)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        _, weights, indices = self.gate(h)
        return x + self.experts(h, indices, weights)


class _MiniMoELM(torch.nn.Module):
    """Two-layer MoE LM for multi-step E2E FSDP x recompute self-consistency."""

    def __init__(self, gate_cfg: SimpleNamespace) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(64, 32)
        self.layers = torch.nn.ModuleList([_MiniMoEBlock(gate_cfg) for _ in range(2)])
        self.head = torch.nn.Linear(32, 64, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


def _run_e2e_training_config(
    device: torch.device,
    rank: int,
    world_size: int,
    dp_mesh,
    gate_cfg: SimpleNamespace,
    *,
    use_fsdp: bool,
    recompute_mode: str,
    single_card: bool = False,
) -> tuple[list[float], dict[str, torch.Tensor]]:
    """Train _MiniMoELM for 2 AdamW steps x 2 GA microbatches and return CE losses and full params."""
    dp_group = dp_mesh["dp"].get_group()
    torch.manual_seed(2026)
    model = _MiniMoELM(gate_cfg).to(device)
    with torch.no_grad():
        for idx, layer in enumerate(model.layers):
            torch.nn.init.normal_(layer.gate.weight, std=0.3)
            if getattr(layer.gate, "bias", None) is not None:
                layer.gate.bias.copy_(torch.linspace(-0.15, 0.15, 8, device=device) * (idx + 1))
    if not single_card:
        for layer in model.layers:
            layer.gate.dp_groups = (dp_group,)
            layer.gate.expert_bias_update_groups = (dp_group,)
    if recompute_mode != "none":
        use_reentrant = recompute_mode == "reentrant"
        for idx, layer in enumerate(model.layers):
            model.layers[idx] = checkpoint_wrapper(layer, use_reentrant=use_reentrant)
    if use_fsdp:
        for layer in model.layers:
            fully_shard(layer, mesh=dp_mesh, reshard_after_forward=True)
        fully_shard(model, mesh=dp_mesh, reshard_after_forward=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0, foreach=False)
    monitor = MoEMonitorCallback(model, dp_group=None if single_card else dp_group)
    ce_losses: list[float] = []

    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        step_ce = torch.zeros((), device=device, dtype=torch.float32)
        for mb in range(2):
            if use_fsdp:
                is_last = mb == 1
                model.set_requires_gradient_sync(is_last)
                model.set_is_last_backward(is_last)
            gen = torch.Generator(device="cpu").manual_seed(7000 + step * 100 + mb)
            global_in = torch.randint(0, 64, (16, 8), generator=gen)
            global_tgt = torch.randint(0, 64, (16, 8), generator=gen)
            inp = global_in.to(device) if single_card else global_in[rank * 2:(rank + 1) * 2].to(device)
            tgt = global_tgt.to(device) if single_card else global_tgt[rank * 2:(rank + 1) * 2].to(device)
            with aux_loss_scale_context():
                logits = model(inp)
                monitor.sync_aux_loss_metrics()
                ce = F.cross_entropy(logits.reshape(-1, 64), tgt.reshape(-1))
                bind_aux_loss_scale(ce)
                (ce * 0.5).backward()
            step_ce = step_ce + ce.detach() * 0.5
        if not single_card and not use_fsdp:
            for param in model.parameters():
                if param.grad is not None:
                    dist.all_reduce(param.grad, group=dp_group)
                    param.grad.div_(world_size)
        if not single_card:
            dist.all_reduce(step_ce, group=dp_group)
            step_ce.div_(world_size)
        ce_losses.append(float(step_ce.item()))
        with SkipDTensorDispatch():
            optimizer.step()
        monitor.on_step_end()

    params: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        clean_name = name.replace("._wrapped_module.", ".")
        tensor = param.detach()
        if isinstance(tensor, DTensor):
            tensor = tensor.redistribute(dp_mesh, [Replicate()]).to_local()
        params[clean_name] = tensor.float().cpu().clone()
    return ce_losses, params


def _run_e2e_fsdp_recompute_self_consistency_8cards(
    device: torch.device,
    rank: int,
    world_size: int,
) -> None:
    """Case 7: 8-card E2E MoE self-consistency across FSDP on/off x HP recompute modes."""
    assert world_size == 8, f"Expected 8 NPUs, got {world_size}"
    dp_mesh = init_device_mesh("npu", (8,), mesh_dim_names=("dp",))
    mode_specs = (
        ("global_aux_loss", "softmax", "global_aux_loss", 0.05, False, 0.0, True),
        ("loss_free", "sigmoid", "none", 0.0, True, 0.01, True),
        (
            "list_all", "sigmoid", ["aux_loss", "seq_aux_loss", "global_aux_loss"],
            [0.03, 0.05, 0.07], True, 0.01, False,
        ),
    )
    configs = (
        ("dp_no_ckpt", False, "none"),
        ("dp_ckpt_non_reentrant", False, "non_reentrant"),
        ("dp_ckpt_reentrant", False, "reentrant"),
        ("fsdp_no_ckpt", True, "none"),
        ("fsdp_ckpt_non_reentrant", True, "non_reentrant"),
        ("fsdp_ckpt_reentrant", True, "reentrant"),
    )
    for mode_name, scoring, lb_type, coeff, en_bias, bias_lr, check_1card in mode_specs:
        gate_cfg = SimpleNamespace(
            hidden_size=32, num_experts=8, top_k=2, scoring_func=scoring,
            routed_scaling_factor=1.5, normalize_topk=True, sorted_indices=False,
            initializer_range=0.05, moe_router_load_balancing_type=lb_type,
            moe_aux_loss_coeff=coeff, moe_router_enable_expert_bias=en_bias,
            moe_router_bias_update_rate=bias_lr,
        )
        base_ce, base_params = (
            _run_e2e_training_config(
                device, rank, world_size, dp_mesh, gate_cfg,
                use_fsdp=False, recompute_mode="none", single_card=True,
            )
            if check_1card
            else _run_e2e_training_config(
                device, rank, world_size, dp_mesh, gate_cfg,
                use_fsdp=False, recompute_mode="none", single_card=False,
            )
        )
        for cfg_name, use_fsdp, recomp in configs:
            if not check_1card and cfg_name == "dp_no_ckpt":
                continue
            ce, params = _run_e2e_training_config(
                device, rank, world_size, dp_mesh, gate_cfg,
                use_fsdp=use_fsdp, recompute_mode=recomp, single_card=False,
            )
            dist.barrier()
            for step_idx, (a, b) in enumerate(zip(base_ce, ce)):
                assert abs(a - b) <= 1e-4, f"{mode_name}/{cfg_name} step {step_idx} CE diff: {a} vs {b}"
            for pname, expected in base_params.items():
                torch.testing.assert_close(
                    params[pname], expected, atol=1e-4, rtol=1e-4,
                    msg=f"{mode_name}/{cfg_name} param {pname} mismatch",
                )


def test_npu_all_four_moe_load_balancing_8cards() -> None:
    """Run all four MoE load-balancing verification suites in one 8-card HCCL session."""
    device, rank, world_size = _init_npu_dist()
    try:
        _run_aux_loss_8cards(device, rank, world_size)
        dist.barrier()
        clear_device_mesh_cache()
        if rank == 0:
            print("[PASS] 8-card NPU aux_loss (DP=2 x CP=2 x TP=2, FP32/BF16, HP ckpt, zero-bwd-comm)", flush=True)

        _run_seq_aux_loss_8cards(device, world_size)
        dist.barrier()
        clear_device_mesh_cache()
        if rank == 0:
            print("[PASS] 8-card NPU seq_aux_loss (DP=2 x CP=4, packed seqs, HP ckpt)", flush=True)

        _run_global_aux_loss_8cards(device, rank, world_size)
        dist.barrier()
        clear_device_mesh_cache()
        if rank == 0:
            print(
                "[PASS] 8-card NPU global_aux_loss (DP=4 x CP=2, 3+2 GA steps, FP32/BF16, HP ckpt, callback reset)",
                flush=True,
            )

        _run_loss_free_8cards(device, rank, world_size)
        dist.barrier()
        clear_device_mesh_cache()
        if rank == 0:
            print("[PASS] 8-card NPU loss-free + coalesced sync + DTensor bias", flush=True)

        _run_bind_parallel_8cards(device, rank, world_size)
        dist.barrier()
        clear_device_mesh_cache()
        if rank == 0:
            print("[PASS] 8-card NPU GateModule.bind_parallel auto-wiring (DP=2 x CP=2 x TP=2)", flush=True)

        _run_list_aux_losses_8cards(device, world_size)
        dist.barrier()
        clear_device_mesh_cache()
        if rank == 0:
            print(
                "[PASS] 8-card NPU Megatron list [aux+seq+global]+loss-free (HP ckpt reentrant=False/True)",
                flush=True,
            )

        _run_e2e_fsdp_recompute_self_consistency_8cards(device, rank, world_size)
        dist.barrier()
        clear_device_mesh_cache()
        if rank == 0:
            print(
                "[PASS] 8-card NPU E2E multi-layer MoE FSDP x HP recompute 6-way self-consistency",
                flush=True,
            )
    finally:
        clear_device_mesh_cache()
        if dist.is_initialized():
            dist.destroy_process_group()
