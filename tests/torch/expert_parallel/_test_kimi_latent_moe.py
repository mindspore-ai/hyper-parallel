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
"""Numerical ownership tests for the real Kimi latent-MoE family planner."""
from copy import deepcopy
from datetime import timedelta
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from hyper_parallel import init_device_mesh
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.core.activation_memory.recompute_state import create_recompute_contexts
from hyper_parallel.distributed.expert_parallel.moonep_context import MoonEPContext
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.distributed._builder.applier import build_expert_mesh
from hyper_parallel.models.kimi_k3.components.independent_experts import PackedExpertsModule
from hyper_parallel.models.kimi_k3.components.latent_moe import (
    KimiLatentMoE, KimiLatentMoEModule, register_kimi_quantile_balancing_hook,
)


def config():
    """Keep latent normalization, SiTU, shared experts and sigmoid QB active."""
    return SimpleNamespace(
        hidden_size=16, num_experts=8, num_experts_per_token=2, hidden_act="situ",
        routed_expert_hidden_size=8, latent_moe_use_norm=True, moe_intermediate_size=16,
        activation_situ_beta=4.0, activation_situ_linear_beta=25.0,
        moe_router_activation_func="sigmoid", num_expert_group=1, topk_group=1,
        moe_renormalize=True, routed_scaling_factor=1.0, num_shared_experts=2, rms_norm_eps=1e-6,
        quantile_balance_num_bins=128,
    )


def _expected_shard(tensor, name, tp, tp_rank):
    if tp > 1 and name.startswith(("experts.", "shared_experts.")):
        return tensor.chunk(tp, dim=1 if name.endswith(("w2.weight", "down_proj.weight")) else 0)[tp_rank]
    return tensor


def _sync_grads(candidate, mesh, expert_mesh, ep, sp):
    for name, parameter in candidate.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            if parameter.numel() == 0:
                continue
            raise AssertionError(f"missing gradient for {name}")
        if name.startswith("experts.") and ep > 1:
            if expert_mesh["edp"].size() > 1:
                dist.all_reduce(parameter.grad, group=expert_mesh["edp"].get_group())
        else:
            for axis in ("dp", "cp"):
                if mesh[axis].size() > 1:
                    dist.all_reduce(parameter.grad, group=mesh[axis].get_group())
            if sp and not name.startswith(("experts.", "shared_experts.")):
                dist.all_reduce(parameter.grad, group=mesh["tp"].get_group())


class ParallelComparison:
    """Keep the unsharded reference, real planner output and optimizer states together."""

    def __init__(self, device, tp, cp, ep, sp, moonep):
        self.device, self.tp, self.cp, self.ep = device, tp, cp, ep
        self.sp = sp
        self.tokens_per_cp = 6 if sp else 5
        self.dp = dist.get_world_size() // (tp * cp)
        self.mesh = init_device_mesh(device.type, (self.dp, cp, tp), mesh_dim_names=("dp", "cp", "tp"))
        self.expert_mesh = build_expert_mesh(self.mesh, ep) if ep > 1 else None
        self.context = MeshContext(device_mesh=self.mesh, tp_size=tp, cp_size=cp, ep_size=ep,
                                   fsdp_moe_mesh=self.expert_mesh, sequence_parallel=sp)
        self.dp_rank, self.cp_rank, self.tp_rank = (self.mesh[axis].get_local_rank() for axis in ("dp", "cp", "tp"))
        self.ep_rank = self.expert_mesh["ep"].get_local_rank() if self.expert_mesh is not None else 0
        torch.manual_seed(17391)
        self.reference = KimiLatentMoEModule(config=config()).to(device).float().train()
        # Force all tokens to two experts initially, leaving entire EP ranks empty.
        self.reference.gate.e_score_correction_bias.data[2:] = -10
        self.template = deepcopy(self.reference)
        self.template.config.moonep = moonep
        self.candidate, self.candidate_opt = self.new_candidate()
        self.reference_opt = self.optimizer(self.reference)
        self.compare_parameters()

    @staticmethod
    def optimizer(model):
        """Use momentum so checkpoint replay tests optimizer state as well as weights."""
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, foreach=False)
        register_kimi_quantile_balancing_hook(optimizer, model)
        return optimizer

    def new_candidate(self):
        """Build and shard a fresh model through the public family API."""
        model = KimiLatentMoE(module=deepcopy(self.template), mesh=self.context).train()
        if self.sp:
            spec = get_family_build_info(model).layout.sharding
            assert spec.in_src["hidden_states"]["tp"] == spec.in_dst["hidden_states"]["tp"] == Shard(1)
            assert spec.out_src["output"]["tp"] == spec.out_dst["output"]["tp"] == Shard(1)
            if self.ep > 1:
                assert spec.params["experts.w1"] == {"ep": Shard(0)}
        return model, self.optimizer(model)

    def reference_slice(self, name, *, gradient=False):
        """Read a packed expert shard or a dense/TP slice from the independent reference."""
        if self.ep > 1 and name.startswith("experts."):
            projection = name.split(".")[-1]
            local_count = self.reference.num_experts // self.ep
            first = self.ep_rank * local_count
            matrices = [
                self.reference.get_parameter(f"experts.{index}.{projection}.weight")
                for index in range(first, first + local_count)
            ]
            return torch.stack([matrix.grad if gradient else matrix for matrix in matrices])
        parameter = self.reference.get_parameter(name)
        return _expected_shard(parameter.grad if gradient else parameter, name, self.tp, self.tp_rank)

    def local(self, tensor, *, split_tp=True):
        """Select the CP interval followed by the SP slice when enabled."""
        start = self.cp_rank * self.tokens_per_cp
        local = tensor[self.dp_rank:self.dp_rank + 1, start:start + self.tokens_per_cp]
        return local.chunk(self.tp, dim=1)[self.tp_rank] if self.sp and split_tp else local

    def compare_parameters(self):
        """Check every local expert and dense parameter, including QB bias."""
        for name, parameter in self.candidate.named_parameters():
            target = self.reference_slice(name)
            torch.testing.assert_close(parameter, target, atol=2e-6, rtol=5e-5)

    def compare_gradients(self):
        """Check every parameter gradient against its complete-input reference slice."""
        error = 0.0
        for name, parameter in self.candidate.named_parameters():
            if not parameter.requires_grad or parameter.numel() == 0:
                continue
            target = self.reference_slice(name, gradient=True)
            torch.testing.assert_close(parameter.grad, target, atol=2e-6, rtol=5e-5)
            error = max(error, (parameter.grad - target).abs().max().item())
        return error

    def grad_norm(self):
        """Count each global gradient element once across the real ownership meshes."""
        squared = torch.zeros((), device=self.device, dtype=torch.float32)
        for name, parameter in self.candidate.named_parameters():
            if parameter.grad is None:
                continue
            if name.startswith("experts.") and self.ep > 1:
                replicas = self.expert_mesh["edp"].size()
            else:
                sharded_tp = name.startswith(("experts.", "shared_experts."))
                replicas = self.dp * self.cp * (1 if sharded_tp else self.tp)
            squared += parameter.grad.float().square().sum() / replicas
        dist.all_reduce(squared)
        return squared.sqrt()

    def backward(self, step, micro, compare):
        """Exercise odd token counts, padding, accumulation and activation recomputation."""
        generator = torch.Generator().manual_seed(98123 + step * 2 + micro)
        inputs = torch.randn(self.dp, self.cp * self.tokens_per_cp, 16, generator=generator).to(self.device)
        padding = torch.zeros(inputs.shape[:2], device=self.device, dtype=torch.bool)
        padding[:, -1] = True
        local = self.local(inputs).clone().requires_grad_()
        actual = checkpoint(self.candidate, local, padding_mask_T=self.local(padding, split_tp=False),
                            use_reentrant=False, context_fn=create_recompute_contexts)
        loss = actual.square().sum() / inputs.numel() / 2
        loss.backward()
        output_error = 0.0
        ref_loss = torch.zeros_like(loss)
        if compare:
            ref_input = inputs.detach().clone().requires_grad_()
            expected = self.reference(ref_input, padding_mask_T=padding)
            torch.testing.assert_close(actual, self.local(expected), atol=2e-6, rtol=3e-5)
            ref_loss = expected.square().mean() / 2
            ref_loss.backward()
            torch.testing.assert_close(local.grad, self.local(ref_input.grad), atol=2e-6, rtol=5e-5)
            output_error = (actual - self.local(expected)).abs().max().item()
        return loss.detach(), output_error, ref_loss.detach()

    def compare_histogram(self):
        """Check token counts directly so duplicate recompute observations cannot hide."""
        histogram = self.candidate.quantile_balancer.required_bias_histogram.clone()
        for group in self.candidate.quantile_process_groups:
            dist.all_reduce(histogram, group=group)
        torch.testing.assert_close(histogram, self.reference.quantile_balancer.required_bias_histogram,
                                   atol=0, rtol=0)

    def step(self, step, compare=True):
        """Compare a complete optimizer step, aggregating only disjoint token statistics."""
        self.candidate_opt.zero_grad(set_to_none=True)
        self.reference_opt.zero_grad(set_to_none=True)
        losses, errors, ref_losses = zip(*(self.backward(step, micro, compare) for micro in range(2)))
        loss = sum(losses)
        for group in self.candidate.quantile_process_groups:
            dist.all_reduce(loss, group=group)
        _sync_grads(self.candidate, self.mesh, self.expert_mesh, self.ep, self.sp)
        grad_norm = self.grad_norm()
        grad_error = self.compare_gradients() if compare else 0.0
        if compare:
            torch.testing.assert_close(loss, sum(ref_losses), atol=2e-6, rtol=5e-5)
            self.compare_histogram()
            ref_norm = sum(p.grad.float().square().sum() for p in self.reference.parameters()
                           if p.grad is not None).sqrt()
            torch.testing.assert_close(grad_norm, ref_norm, atol=2e-6, rtol=5e-5)
        self.candidate_opt.step()
        if compare:
            self.reference_opt.step()
            self.compare_parameters()
        return {"step": step + 1, "loss": loss.item(), "grad_norm": grad_norm.item(),
                "reference_loss": sum(ref_losses).item(),
                "max_grad_abs": grad_error, "max_output_abs": max(errors)}

    def save(self, path):
        """Write local model, momentum and explicit QB sidecar to disk."""
        torch.save({"model": self.candidate.state_dict(), "optimizer": self.candidate_opt.state_dict(),
                    "qb": self.candidate.quantile_balancer.state_dict()}, path)

    def restore(self, path):
        """Reload into a newly constructed/sharded module with fresh optimizer hooks."""
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.candidate, self.candidate_opt = self.new_candidate()
        self.candidate.load_state_dict(state["model"])
        self.candidate_opt.load_state_dict(state["optimizer"])
        self.candidate.quantile_balancer.load_state_dict(state["qb"], device=self.device)


def _case(device, tp, cp, ep, sp=False, *, moonep, steps, tmp_path):
    trial = ParallelComparison(device, tp, cp, ep, sp, moonep)
    case_name = f"tp{tp}_cp{cp}_ep{ep}" + ("_sp" if sp else "")
    if trial.template.config.moonep:
        assert isinstance(trial.candidate.ep_context, MoonEPContext)
        case_name += "_moonep"
    checkpoint_path = tmp_path / f"{case_name}.pt"
    middle = max(1, steps // 2)
    rows = []
    for step in range(steps):
        rows.append(trial.step(step))
        if step + 1 == middle:
            trial.save(checkpoint_path)
    final_state = deepcopy(trial.candidate.state_dict())
    trial.restore(checkpoint_path)
    for step in range(middle, steps):
        replay = trial.step(step, compare=False)
        for metric in ("loss", "grad_norm"):
            assert replay[metric] == rows[step][metric], (step, metric, replay, rows[step])
    for name, value in trial.candidate.state_dict().items():
        torch.testing.assert_close(value, final_state[name], atol=0, rtol=0)
    assert trial.candidate.quantile_balancer.update_count == steps
    report = {"rank": dist.get_rank(), "tp": tp, "cp": cp, "ep": ep, "dp": trial.dp, "sp": sp,
              "steps": steps, "moonep": moonep, "max_grad_abs": max(item["max_grad_abs"] for item in rows),
              "max_output_abs": max(item["max_output_abs"] for item in rows),
              "expert_parameter_numel": sum(p.numel() for p in trial.candidate.experts.parameters()),
              "qb_updates": steps, "resume_exact": True, "status": "PASS", "trace": rows}
    destination = os.getenv("KIMI_MOE_REPORT_DIR")
    if destination:
        Path(destination).mkdir(parents=True, exist_ok=True)
        report_path = Path(destination) / f"{case_name}_rank{dist.get_rank()}.json"
        report_path.write_text(json.dumps(report, indent=2))
    del report["trace"]
    print(json.dumps(report), flush=True)
    dist.barrier()


def _check_bf16_expert_kernel(device):
    """Compare NPU grouped SiTU to the three native projections, including empty groups."""
    torch.manual_seed(99173)
    cfg = config()
    cfg.routed_expert_hidden_size = cfg.moe_intermediate_size = 128
    cfg.num_experts = 4
    experts = KimiLatentMoEModule(config=cfg).experts.to(device, torch.bfloat16)
    packed = PackedExpertsModule(experts, 0.02)
    for counts in ([32] * 4, [0, 48, 3, 13], [0] * 4, [2, 1, 0, 0]):
        experts.zero_grad()
        packed.zero_grad()
        inputs = torch.randn(sum(counts), 128, device=device, dtype=torch.bfloat16, requires_grad=True)
        reference = inputs.detach().clone().requires_grad_()
        actual = packed(inputs, torch.tensor(counts, device=device))
        expected = experts(reference, counts)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(inputs.grad, reference.grad)
        for name in ("w1", "w2", "w3"):
            weights = torch.stack([getattr(module, name).weight.grad for module in experts])
            torch.testing.assert_close(packed.get_parameter(name).grad, weights)


def test_parallel_latent_moe(tmp_path):
    """Compare local/full weights, every gradient, optimizer steps and global QB."""
    use_npu = os.getenv("KIMI_MOE_DEVICE", "npu") == "npu"
    if use_npu:
        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device(f"npu:{os.environ['LOCAL_RANK']}" if use_npu else "cpu")
    dist.init_process_group("hccl" if use_npu else "gloo", timeout=timedelta(seconds=180))
    try:
        if use_npu:
            _check_bf16_expert_kernel(device)
        cases = json.loads(os.getenv("KIMI_MOE_CASES", "[[1,2,1],[1,1,2],[2,1,1,true],[2,1,2,true],[2,2,4,true]]"))
        selection = os.getenv("KIMI_MOONEP", "both")
        enabled = {"0": (False,), "1": (True,), "both": (False, True)}[selection]
        for case in cases:
            for moonep in enabled if case[2] > 1 else (False,):
                _case(device, *case, moonep=moonep, steps=int(os.getenv("KIMI_MOE_STEPS", "10")), tmp_path=tmp_path)
    finally:
        dist.destroy_process_group()
