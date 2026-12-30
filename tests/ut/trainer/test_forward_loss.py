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
"""Regression tests for moving uniform FSDP scaling to the backward loss."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.distributed import ReduceOp

from examples.torch.module_family.config import GateConfig
from hyper_parallel import fully_shard
from hyper_parallel.components.modules import Gate
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh, clear_device_mesh_cache
from hyper_parallel.core.dtensor.placement_types import Replicate
from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.config.training import TrainingConfig


def _trainer(*, replicate=1, tp=1, cp=1, parallel=False, fused=False, ignore=False, external=None):
    """Build real root/child FSDP units on a logical four-rank data domain."""
    trainer = BaseTrainer.__new__(BaseTrainer)
    trainer.config = SimpleNamespace(
        accelerator=SimpleNamespace(loss_parallel=False), compile=SimpleNamespace(enabled=False),
        auto_offload=SimpleNamespace(enable=False),
    )
    trainer.loss_fn = nn.Identity()
    model = nn.Module()
    model.layer = nn.Linear(8, 8, bias=False)
    model.weight = nn.Parameter(torch.ones(8, 8))
    ignored = {model.weight} if ignore else None
    if external is not None:
        model._hp_external_state = SimpleNamespace(parameters={"weight": model.weight}, loss_replica_divisor=external)
    config = FSDP2Config(wrapper_class=["Linear"], comm_fusion=fused)
    with (patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0),
          patch.object(DeviceMesh, "get_group", return_value=None),
          patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh", return_value=torch.device("cpu"))):
        mesh = DeviceMesh("cpu", torch.arange(4 * tp).view(replicate, 4 // replicate, tp),
                          mesh_dim_names=("fsdp_replicate", "fsdp_shard", "tp"), _init_backend=False)
        trainer.mesh = MeshContext(fsdp_non_moe_mesh=mesh, dp_size=4 // cp, cp_size=cp, tp_size=tp,
                                   dp_shard_size=4 // replicate, dp_replicate_size=replicate, loss_parallel=parallel)
        source = {"weight": ((Replicate(),), mesh["tp"])} if tp > 1 or cp > 1 else None
        trainer.model = FSDP2Manager(config, trainer.mesh).parallelize(model, source, ignored_params=ignored)
    return trainer


class TestForwardLoss(unittest.TestCase):
    """Verify the reduction contract and the trainer-owned scalar."""

    def setUp(self) -> None:
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)

    def test_avg_and_source_layout_reductions(self) -> None:
        """Move both AVG and source SUM to the loss across two successive initializations."""
        for options, divisor in (({}, 4), ({"replicate": 2}, 4), ({"cp": 2}, 4),
                                 ({"tp": 2, "cp": 2}, 8), ({"tp": 2, "parallel": True}, 4)):
            for fused in (False, True):
                with self.subTest(options=options, fused=fused):
                    trainer = _trainer(fused=fused, **options)
                    states = [unit.hsdp_scheduler.hsdp_state for unit in (trainer.model, trainer.model.layer)]
                    source = "tp" in options or "cp" in options
                    for state in states:
                        target = state.param_group if fused else state.hsdp_params[0]
                        self.assertEqual(state.reduce_op_type, ReduceOp.SUM if source else ReduceOp.AVG)
                        self.assertEqual(target.gradient_scaling_factor, 1. / divisor if source else None)
                    for _ in range(2):
                        trainer._build_training_context()
                        self.assertEqual(trainer._forward_loss_factor, 1. / divisor)
                        for state in states:
                            self.assertEqual(state.reduce_op_type, ReduceOp.SUM)
                            target = state.param_group if fused else state.hsdp_params[0]
                            self.assertIsNone(target.gradient_scaling_factor)

    def test_training_context_fallbacks(self) -> None:
        """PP, compilation and a separate backward path retain their existing contexts."""
        for pp_size, compiling, loss_fn in ((2, False, nn.Identity()), (1, True, nn.Identity()), (1, False, None)):
            trainer = _trainer()
            trainer.mesh.pp_size = pp_size
            trainer.config.compile.enabled = compiling
            trainer.loss_fn = loss_fn
            trainer._build_training_context()
            self.assertEqual(trainer._forward_loss_factor, 1.)
            self.assertEqual(trainer.model.layer.hsdp_scheduler.hsdp_state.reduce_op_type, ReduceOp.AVG)

    def test_external_and_ignored_parameters(self) -> None:
        """Only external parameters using the same divisor may bypass FSDP."""
        for external, factor in ((None, 1.), (8, 1.), (4, .25)):
            trainer = _trainer(ignore=True, external=external)
            trainer._build_training_context()
            self.assertEqual(trainer._forward_loss_factor, factor)
            expected = ReduceOp.SUM if factor == .25 else ReduceOp.AVG
            self.assertEqual(trainer.model.layer.hsdp_scheduler.hsdp_state.reduce_op_type, expected)

    def test_manual_wrapper_and_mismatched_domains(self) -> None:
        """A raw fully_shard root or a different AVG domain must retain the default reduction."""
        trainer = _trainer()
        for replicas in (1, 8):
            trainer.mesh.dp_size = replicas
            trainer._build_training_context()
            self.assertEqual(trainer._forward_loss_factor, 1.)
            self.assertEqual(trainer.model.layer.hsdp_scheduler.hsdp_state.reduce_op_type, ReduceOp.AVG)
        trainer.mesh.dp_size = 4
        with (patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0),
              patch.object(DeviceMesh, "get_group", return_value=None),
              patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh", return_value=torch.device("cpu"))):
            mesh = trainer.mesh.fsdp_non_moe_mesh["fsdp_shard"]
            trainer.model = fully_shard(nn.Linear(8, 8), mesh=mesh)
        trainer._build_training_context()
        self.assertEqual(trainer._forward_loss_factor, 1.)
        self.assertEqual(trainer.model.hsdp_scheduler.hsdp_state.reduce_op_type, ReduceOp.AVG)

    def test_custom_child_preserves_the_whole_model(self) -> None:
        """Explicit changes to either public reduction setting must veto migration before any writes."""
        for change_op in (False, True):
            trainer = _trainer(cp=2)
            child = trainer.model.layer
            if change_op:
                child.set_reduce_op_type("avg")
            else:
                child.set_gradient_scaling_factor(.125)
            trainer._build_training_context()
            self.assertEqual(trainer._forward_loss_factor, 1.)
            self.assertEqual(trainer.model.hsdp_scheduler.hsdp_state.hsdp_params[0].gradient_scaling_factor, .25)
            state = child.hsdp_scheduler.hsdp_state
            self.assertEqual(state.reduce_op_type, ReduceOp.AVG if change_op else ReduceOp.SUM)
            self.assertEqual(state.hsdp_params[0].gradient_scaling_factor, .25 if change_op else .125)

    def test_gate_auxiliary_gradient_follows_loss_scale(self) -> None:
        """Feature: Injected gradients on non-foundation objectives.
        Description: Compare an image-only loss and a bound foundation loss using one router.
        Expectation: Both scale the task and auxiliary gradients exactly once.
        """
        trainer = BaseTrainer.__new__(BaseTrainer)
        trainer.device = torch.device("cpu")
        trainer.config = SimpleNamespace(training=TrainingConfig())
        trainer.model_integration = Mock()
        trainer.mesh = SimpleNamespace(dp_cp_mesh=None, sequence_parallel=False, dp_size=1, cp_size=1)
        trainer.model_fwd_context = nullcontext()
        trainer.model_bwd_context = nullcontext()
        trainer.graph_compiler = None
        trainer.loss_fn = lambda model_output, labels: model_output
        trainer.current_token_counts = {"foundation_tokens": torch.tensor(3), "image_decoder_tokens": torch.tensor(3)}
        settings = SimpleNamespace(moe_aux_loss_coeff=.2, moe_router_load_balancing_type="aux_loss")
        gate = Gate(config=GateConfig(4, 4, 1, scoring_func="softmax", normalize_topk=False),
                    context={"module_configs": (settings,)})
        with torch.no_grad():
            gate.weight.copy_(torch.eye(4))

        def _gradient(name, factor):
            gate.zero_grad(set_to_none=True)
            trainer.model = Mock(spec=nn.Module, side_effect=lambda input_ids, **_: {name: gate(input_ids)[1].sum()})
            trainer._forward_loss_factor = factor
            trainer.begin_loss_step()
            trainer.forward_backward_step({"input_ids": torch.eye(4)[[0, 0, 2]]})
            return gate.weight.grad.clone()

        for name in ("foundation_loss", "image_decoder_loss"):
            with self.subTest(name=name):
                reference = _gradient(name, 1.)
                self.assertGreater(gate.last_aux_loss.item(), 0)
                torch.testing.assert_close(_gradient(name, .25), reference * .25, rtol=0, atol=0)

    def test_trainer_scales_only_backward_and_compensates_external_divisor(self) -> None:
        """Keep both reported numerators and scale all task gradients exactly once."""
        trainer = BaseTrainer.__new__(BaseTrainer)
        trainer.device = torch.device("cpu")
        weight = nn.Parameter(torch.tensor(2.0))
        trainer.model = Mock(
            spec=nn.Module, return_value={"foundation_loss": weight.square(), "foundation_loss_mtp": weight * 1.0}
        )
        trainer.model_integration = Mock()
        trainer.mesh = SimpleNamespace(dp_cp_mesh=None, sequence_parallel=False, dp_size=1, cp_size=1)
        trainer.config = SimpleNamespace(training=TrainingConfig())
        trainer.model_fwd_context = nullcontext()
        trainer.model_bwd_context = nullcontext()
        trainer.graph_compiler = None
        trainer.loss_fn = lambda model_output, labels: model_output
        trainer._forward_loss_factor = .25
        trainer.begin_loss_step()
        trainer.current_token_counts = {"foundation_tokens": torch.tensor(1)}
        loss, metrics = trainer.forward_backward_step({"input_ids": torch.ones(1)})
        self.assertEqual(loss.item(), 6.)
        self.assertEqual(metrics["foundation_loss"].item(), 4.)
        torch.testing.assert_close(weight.grad, torch.tensor(5. / 4))
        external = Mock()
        trainer.fsdp_runtime_diagnostics = None
        with patch("hyper_parallel.trainer.base.get_model_external_state", return_value=external):
            trainer.clip_grad_norm(gradient_divisor=12.)
        external.prepare_optimizer_step.assert_called_once_with(max_norm=1., gradient_divisor=3.)
