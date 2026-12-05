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
"""Validate the V4.1 VLM optimizer ownership recipe without external model assets."""

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from hyper_parallel.components.modules import Gate, GroupedExperts, PipelinedMhc
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.components.modules.engram.host_optimizer import HostSparseOptimizerCoordinator
from hyper_parallel.components.modules.moe.grouped_experts.ep.eplb_grouped_experts import EPLBGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.optim.mixed_precision_optimizer import Float16OptimizerWithFloat16Params
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.optimizer.sinkhorn import Sinkhorn
from hyper_parallel.distributed.module_binding import _build_ep_context
from hyper_parallel.trainer.callbacks.expert_migrate_callback import (
    ExpertMigrateCallback, _migration_tensors, _optimizer_leaves, _parameter_owner,
)
from hyper_parallel.trainer.config.resolver import resolve_config
from hyper_parallel.trainer.config.trainer import TrainerConfig


def _eplb_recipe_config() -> TrainerConfig:
    """Resolve the V4.1 recipe's optimizer and module-family settings without external assets.

    Returns:
        Ordinary EP and local Gate/mHC configuration for the CPU optimizer ownership test.
    """
    # CI distributes the tests independently of examples; retain the relevant recipe settings here.
    raw = {
        "model": {"_target_": "torch.nn.Identity"},
        "accelerator": {"tp_size": 1, "cp_size": 4, "ep_size": 8},
        "fsdp_config": {"edp_shard_size": 1, "mix_precision": {"reduce_dtype": "float32"}},
        "optimizer": {
            "_target_": "hyper_parallel.components.optim.Sinkhorn",
            "fp32_main_params": True,
            "muon_config": {
                "lr": 2.6e-4, "weight_decay": 0.1, "momentum": 0.95, "nesterov": True,
                "ns_steps": 5, "ns_variant": "asym5", "matched_adamw_rms": 0.18,
                "reshape_fn": {
                    "_target_": "hyper_parallel.models.deepseek_v41.adapter.optim.headwise_muon.build_reshape_fn",
                    "attention_head_dim": 512, "indexer_head_dim": 128,
                },
            },
            "sinkhorn_config": {
                "lr": 2.6e-4, "momentum": 0.95, "nesterov": True, "steps": 11,
                "tau": 1e-3, "eps": 1e-20, "correction": 0.18,
                "param_groups": [{"param_patterns": [r"\.engram\.embed\.weight$"], "lr": 1.3e-3}],
            },
            "adamw_config": {
                "lr": 2.6e-4, "weight_decay": 0.1, "betas": [0.9, 0.95], "eps": 1e-20,
                "param_patterns": [r"\.engram\.[qk]_weight$"],
            },
        },
        "plan_overrides": [
            {
                "match": "model.layers.*.mlp.experts",
                "replace": {"kind": "module", "implementation": {
                    "_target_": "hyper_parallel.components.modules.GroupedExperts",
                    "megakernel": False, "enable_expert_relocation": True,
                    "expert_relocation_initial_iteration": 20, "expert_relocation_freq": 50,
                    "print_expert_load": False,
                }},
            },
            {
                "match": ["model.layers.*.attn_hc", "model.layers.*.ffn_hc"],
                "replace": {"kind": "module", "implementation": {
                    "_target_": "hyper_parallel.components.modules.PipelinedMhc",
                    "shifted": True, "megakernel": False,
                }},
            },
            {
                "match": "model.layers.*.mlp.gate",
                "replace": {"kind": "module", "implementation": {
                    "_target_": "hyper_parallel.components.modules.Gate", "megakernel": False,
                }},
            },
        ],
    }
    return resolve_config(raw)


def _recipe_model(config):
    """Build small real family members with the recipe's topology and replacement requests."""
    model = nn.Module()
    model.model = nn.Module()
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.engram = nn.Module()
    layer.engram.embed = nn.Embedding(7, 8, sparse=True)
    layer.engram.q_weight = nn.Parameter(torch.ones(8, 8))
    layer.engram.k_weight = nn.Parameter(torch.ones(8, 8))
    model.model.layers = nn.ModuleList([layer])
    model.lm_head = nn.Linear(8, 7, bias=False)
    model.norm = nn.LayerNorm(8)
    sources = {
        "GroupedExperts": GroupedExperts(config=GroupedExpertsConfig(16, 8, 12, num_layers=40, top_k=6)),
        "Gate": Gate(config=SimpleNamespace(hidden_size=8, num_experts=16, top_k=6,
                                            scoring_func="sqrtsoftplus", routed_scaling_factor=1.25,
                                            initializer_range=.02)),
        "PipelinedMhc": PipelinedMhc(config=SimpleNamespace(num_stream=4, hidden_size=8, sinkhorn_iters=20,
                                                          hc_eps=1e-6, norm_eps=1e-6, use_gamma=False)),
    }
    members = {}
    for entry in config.plan_overrides:
        if entry.replace is None:
            continue
        request = entry.replace.implementation
        name = request.to_dict()["_target_"].rsplit(".", 1)[-1]
        if name in sources:
            members[name] = request.build(module=sources[name], context={"ep_size": config.accelerator.ep_size})
    layer.mlp.experts, layer.mlp.gate = members["GroupedExperts"], members["Gate"]
    layer.attn_hc = members["PipelinedMhc"]
    model.bfloat16()
    experts = layer.mlp.experts
    for name, parameter in list(experts.named_parameters()):
        setattr(experts, name, nn.Parameter(parameter[:2].clone()))
    mesh = SimpleNamespace(ndim=1, size=lambda: 8, get_local_rank=lambda: 0)
    context = _build_ep_context(SimpleNamespace(axis_mesh=lambda _name: mesh), experts.parallel_module_spec())
    experts.bind_parallel(SimpleNamespace(mesh_binding=None, ep_context=context))
    context.map_experts(torch.arange(16))
    context.validate_collectively = MagicMock()
    context.update_expert_load_history = MagicMock()
    context.relocate = MagicMock()
    return model, members


class TestEPLBTrainingRecipe(unittest.TestCase):
    """Keep Sinkhorn, local mHC and Host Engram outside the expert-only restriction."""

    def test_vlm_recipe_optimizer_ownership_and_step(self) -> None:
        """Feature: V4.1 VLM recipe with ordinary EP EPLB.
        Description: Resolve self-contained V4.1 optimizer and module settings and build FP32 main optimizer state.
        Expectation: Local Gate/mHC, Sinkhorn and the Host coordinator coexist with Muon-owned experts.
        """
        config = _eplb_recipe_config()
        for host in (False, True):
            with self.subTest(host=host):
                model, members = _recipe_model(config)
                self.assertIs(type(members["GroupedExperts"]), EPLBGroupedExperts)
                self.assertEqual(get_family_build_info(members["GroupedExperts"]).resolved.variant, "ep")
                self.assertEqual(get_family_build_info(members["Gate"]).resolved.variant, "local")
                self.assertEqual(get_family_build_info(members["PipelinedMhc"]).resolved.variant, "shifted")
                self.assertEqual(members["PipelinedMhc"].hc_sinkhorn_iters, 20)
                embedding = model.model.layers[0].engram.embed.weight
                excluded = [id(embedding)] if host else []
                chain = config.optimizer.target.build(model=model, excluded_param_ids=excluded).get_optimizer()
                self.assertIsInstance(chain.optimizers_dict["sinkhorn"], Sinkhorn)
                dense = Float16OptimizerWithFloat16Params(chain, model)
                optimizer = (HostSparseOptimizerCoordinator(dense, torch.optim.SparseAdam([embedding]), {})
                             if host else dense)
                callback = ExpertMigrateCallback(model, optimizer)
                callback.validate_trainer(config)
                self.assertEqual(callback.module_names, ["model.layers.0.mlp.experts"])
                leaves, main = _optimizer_leaves(optimizer)
                experts = members["GroupedExperts"]
                for parameter in experts.parameters():
                    owner, _ = _parameter_owner(parameter, main[parameter], leaves)
                    self.assertIsInstance(owner, Muon)
                loss = sum(parameter.float().square().mean() for parameter in model.parameters()
                           if id(parameter) not in excluded)
                loss.backward()
                if host:
                    optimizer.state = "PREPARED"
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                rows, _ = _migration_tensors(experts, optimizer)
                self.assertEqual(len(rows), 6)
                callback.on_step_end(1)
                self.assertEqual(callback.last_step, 1)
                non_expert = [parameter for parameter in model.parameters()
                              if all(parameter is not expert for expert in experts.parameters())]
                before = [parameter.detach().clone() for parameter in non_expert]
                with patch(
                    "hyper_parallel.core.optimizer.optimizer.get_current_device", return_value=torch.device("cpu")
                ):
                    callback.on_step_end(20)
                experts.ep_context.relocate.assert_called_once()
                for parameter, expected in zip(non_expert, before):
                    torch.testing.assert_close(parameter, expected)
