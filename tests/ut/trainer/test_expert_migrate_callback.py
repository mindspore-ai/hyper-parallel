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
"""Optimizer, cadence and checkpoint contracts for periodic expert relocation."""

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.optim.mixed_precision_optimizer import Float16OptimizerWithFloat16Params
from hyper_parallel.core.activation_memory.recompute_state import create_recompute_contexts, get_recompute_state
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.distributed.expert_parallel.eplb_context import EPLBContext
from hyper_parallel.trainer.callbacks.checkpoint_callback import CheckpointerCallback
from hyper_parallel.trainer.callbacks.expert_migrate_callback import (
    ExpertMigrateCallback, _materialized_optimizer_state, _migration_tensors,
)
from hyper_parallel.trainer.state import TrainerState


def _member(dtype=torch.float32):
    """Build local expert storage without distributed setup or accelerator imports."""
    member = GroupedExperts(config=GroupedExpertsConfig(4, 3, 5, num_layers=1), context={"ep_size": 2},
                            enable_expert_relocation=True, expert_relocation_initial_iteration=2,
                            expert_relocation_freq=3).to(dtype=dtype)
    for name, parameter in list(member.named_parameters()):
        setattr(member, name, nn.Parameter(parameter[:2].clone()))
    mesh = SimpleNamespace(ndim=1, size=lambda: 2, get_local_rank=lambda: 0)
    context = EPLBContext(mesh, **member.parallel_module_spec().options)
    context.validate_collectively = MagicMock()
    context.update_expert_load_history = MagicMock()
    context.relocate = MagicMock()
    member.bind_parallel(SimpleNamespace(mesh_binding=None, ep_context=context))
    context.map_experts(torch.arange(4))
    return member


class TestExpertMigrateCallback(unittest.TestCase):
    """Exercise actual optimizers and checkpoint hooks with mocked communication."""

    def test_recompute_resources_preserve_shared_expert_metadata(self) -> None:
        """Feature: Shared expert overlap with EPLB recomputation.
        Description: Share an invocation with EPContext's existing context-keyed overlap metadata.
        Expectation: Both checkpoint modes keep dictionaries and route observation flags independent.
        """
        context = _member().ep_context
        ids = torch.tensor([[0, 1]])
        for forward_grad in (True, False):
            with self.subTest(forward_grad=forward_grad):
                forward, recompute = create_recompute_contexts()
                with torch.set_grad_enabled(forward_grad), forward:
                    get_recompute_state().get_resource(context, dict)["shape"] = (1, 3)
                    context.prepare_routes(ids)
                with torch.enable_grad(), recompute:
                    shared = get_recompute_state().get_resource(context, dict)
                    _, observation = context.prepare_routes(ids)
                    self.assertEqual(shared["shape"], (1, 3))
                    self.assertEqual(observation[1], not forward_grad)

    def test_adam_and_muon_master_state(self) -> None:
        """Feature: Mixed precision optimizer relocation.
        Description: Collect AdamW moments and Muon momentum through the existing wrappers.
        Expectation: Model weights, FP32 main weights and optimizer rows retain their identities.
        """
        for optimizer_type, rows_per_param in ((torch.optim.AdamW, 4), (AdamW, 4), (Muon, 3)):
            with self.subTest(optimizer=optimizer_type):
                member = _member(torch.bfloat16)
                # Avoid torch_npu's device probe when choosing kernels for this CPU-only test.
                options = {"foreach": False, "fused": False} if optimizer_type is torch.optim.AdamW else {}
                leaf = optimizer_type(member.parameters(), lr=.01, **options)
                chained = ChainedOptimizer(member, {"experts": leaf})
                optimizer = Float16OptimizerWithFloat16Params(chained, member)
                for parameter in member.parameters():
                    parameter.grad = torch.ones_like(parameter)
                optimizer.step()
                optimizer.zero_grad()
                rows, _ = _migration_tensors(member, optimizer)
                self.assertEqual(len(rows), rows_per_param * 2)
                for parameter, index in zip(member.parameters(), (0, rows_per_param)):
                    self.assertIs(rows[index], parameter)
                    self.assertIs(rows[index + 1], optimizer.optimizer_param_by_model_param[parameter])
                if optimizer_type is Muon:
                    with patch.object(leaf, "_broadcast_state_fused_for_ckpt") as broadcast, \
                            patch.object(leaf, "cleanup_synced_state") as cleanup:
                        with self.assertRaisesRegex(RuntimeError, "failed"):
                            with _materialized_optimizer_state(optimizer):
                                raise RuntimeError("failed")
                        broadcast.assert_called_once()
                        cleanup.assert_called_once()

    def test_cadence_and_validation(self) -> None:
        """Feature: Step-end relocation scheduling.
        Description: Advance initial=2/frequency=3 and supply uncleared gradients or unsupported storage.
        Expectation: Only steps 2/5 relocate and invalid state fails before transfer.
        """
        member = _member()
        optimizer = torch.optim.AdamW(member.parameters())
        callback = ExpertMigrateCallback(member, optimizer)
        for step in range(1, 7):
            callback.on_step_end(step)
        self.assertEqual(member.ep_context.relocate.call_count, 2)
        with self.assertRaisesRegex(ValueError, "increasing"):
            callback.on_step_end(6)
        member.gate_up_proj.grad = torch.ones_like(member.gate_up_proj)
        with self.assertRaisesRegex(ValueError, "clear gradients"):
            _migration_tensors(member, optimizer)
        member.gate_up_proj.grad = None
        optimizer.state[member.gate_up_proj]["exp_avg"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "complete"):
            _migration_tensors(member, optimizer)
        with self.assertRaisesRegex(ValueError, "AdamW or Muon"):
            _migration_tensors(member, torch.optim.SGD(member.parameters(), lr=.01))
        chained = ChainedOptimizer(member, {"experts": optimizer})
        chained.defer_parameter_binding()
        with self.assertRaisesRegex(ValueError, "unflattened"):
            _migration_tensors(member, chained)

    def test_checkpoint_canonicalization_and_history(self) -> None:
        """Feature: Canonical checkpoint compatibility.
        Description: Save relocated experts via Trainer and restore callback progress/history.
        Expectation: Canonicalization precedes serialization and extra_state preserves logical observations.
        """
        member = _member()
        callback = ExpertMigrateCallback(member, torch.optim.AdamW(member.parameters()))
        context = member.ep_context
        context.relocated = True
        with self.assertRaisesRegex(ValueError, "restore_expert_placement"):
            member.state_dict()
        def _restore(*_args):
            context.relocated = False
        context.relocate.side_effect = _restore
        context.expert_load_history.copy_(torch.tensor([10., 20., 30., 40.]))
        context.expert_load_history_cnt = 3
        callback.last_step = 4
        trainer = SimpleNamespace(model=member, expert_migrate=callback, train_dataloader=None,
                                  lr_scheduler=None, state=TrainerState(global_step=4))
        checkpointer = object.__new__(CheckpointerCallback)
        checkpointer.trainer = trainer
        checkpointer._is_peft = False
        checkpointer._restore_dataloader_state = False
        saved_model = checkpointer._model_state_dict()
        self.assertEqual(set(saved_model), {"gate_up_proj", "down_proj"})
        self.assertFalse(context.relocated)
        with patch("hyper_parallel.trainer.callbacks.checkpoint_callback.get_device_rng_state", return_value=None):
            extra = checkpointer._collect_extra_state(trainer.state)
        callback.last_step = 0
        context.expert_load_history.zero_()
        with patch("hyper_parallel.trainer.callbacks.checkpoint_callback.set_device_rng_state"):
            checkpointer._apply_extra_state(extra)
        self.assertEqual(callback.last_step, 4)
        self.assertEqual(context.expert_load_history_cnt, 3)
        torch.testing.assert_close(context.expert_load_history, torch.tensor([10., 20., 30., 40.], dtype=torch.float64))
        self.assertEqual(context.num_tokens_per_expert.sum().item(), 0)

        def _export(path: str) -> bool:
            """Verify the manager only sees canonical weights."""
            del path
            self.assertFalse(context.relocated)
            return False

        context.relocated = True
        checkpointer._hf_checkpoint_manager = MagicMock()
        checkpointer._hf_checkpoint_manager.save_pretrained.side_effect = _export
        checkpointer._save_hf_checkpoint("unused", 4)
        checkpointer._hf_checkpoint_manager.save_pretrained.assert_called_once()
        self.assertFalse(context.relocated)

    def test_mapping_and_trainer_limits(self) -> None:
        """Feature: Invalid routing and checkpoint combinations.
        Description: Use negative logical IDs and asynchronous checkpointing.
        Expectation: Invalid IDs cannot wrap and asynchronous checkpointing fails before training.
        """
        member = _member()
        with self.assertRaises(IndexError):
            member.ep_context.map_experts(torch.tensor([-1]))
        config = SimpleNamespace(optimizer=SimpleNamespace(swap=SimpleNamespace(enabled=False)),
                                 checkpoint=SimpleNamespace(save_ckpt=True, is_async=True))
        callback = ExpertMigrateCallback(member, torch.optim.AdamW(member.parameters()))
        with self.assertRaisesRegex(ValueError, "synchronous checkpointing"):
            callback.validate_trainer(config)

    def test_print_only_accepts_other_optimizers(self) -> None:
        """Feature: Independent expert load observation.
        Description: Enable logging with relocation disabled and an unsupported expert optimizer.
        Expectation: Logging succeeds without migration-specific optimizer or Trainer validation.
        """
        member = _member()
        context = member.ep_context
        context.enable_expert_relocation = False
        context.print_expert_load = True
        callback = ExpertMigrateCallback(member, torch.optim.SGD(member.parameters(), lr=.01))
        callback.validate_trainer(SimpleNamespace())
        with patch("hyper_parallel.distributed.expert_parallel.eplb_context.logger.info") as logged:
            callback.on_step_end(2)
        logged.assert_called_once()
        context.relocate.assert_not_called()
