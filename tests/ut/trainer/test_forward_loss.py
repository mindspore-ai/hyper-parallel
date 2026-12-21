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
"""Regression coverage for forward-end scaling and grouped router counts."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.distributed import ReduceOp

from examples.torch.module_family.config import GateConfig
from hyper_parallel.components.losses.aux_loss import aux_loss_scale_context, bind_aux_loss_scale
from hyper_parallel.components.losses.router_counts import active_router_counts, batch_router_counts
from hyper_parallel.components.modules import Gate
from hyper_parallel.core.activation_memory.api import checkpoint
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.callbacks.moe_monitor_callback import MoEMonitorCallback
from hyper_parallel.trainer.config.training import TrainingConfig
from hyper_parallel.trainer.runtime.forward_loss import move_fsdp_scale_to_loss
from tests.ut.trainer.test_aux_loss_scaling import AuxiliaryModel


def _unit(layer, factor, fused=False):
    """Represent one source-layout unit without requiring a device process group."""
    state = SimpleNamespace(
        hsdp_params=[SimpleNamespace(sharded_param=p, gradient_scaling_factor=factor) for p in layer.parameters()],
        param_group=SimpleNamespace(gradient_scaling_factor=factor) if fused else None,
        reduce_op_type=ReduceOp.SUM, set_gradient_scaling_factor=Mock(),
    )
    layer.hsdp_scheduler = SimpleNamespace(hsdp_state=state)
    return state


def _gate():
    """Use all three losses, including the cross-microbatch global tracker."""
    settings = SimpleNamespace(moe_router_load_balancing_type=["aux_loss", "seq_aux_loss", "global_aux_loss"],
                               moe_aux_loss_coeff=[.1, .2, .3])
    gate = Gate(config=GateConfig(4, 4, 2, scoring_func="softmax", normalize_topk=False),
                context={"module_configs": (settings,)})
    gate.sequence_partition_groups = ("cp",)
    return gate


class TestForwardLoss(unittest.TestCase):
    """Verify the reduction contract and the trainer-owned scalar."""

    def test_source_scaling_domains(self) -> None:
        """Feature: Loss replica axes.
        Description: Cover DSV4.1 TP1 CP4 and Qwen3 TP2 CP2 with and without loss parallelism.
        Expectation: Fused and individual SUM reductions both shed exactly one common factor.
        """
        for dp, cp, tp, parallel, replicas in ((4, 4, 1, False, 16), (2, 2, 2, True, 4), (2, 2, 2, False, 8)):
            mesh = SimpleNamespace(dp_size=dp, cp_size=cp, tp_size=tp, loss_parallel=parallel)
            model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
            states = [_unit(layer, 1. / replicas, bool(i)) for i, layer in enumerate(model)]
            self.assertEqual(move_fsdp_scale_to_loss(model, mesh), 1. / replicas)
            for state in states:
                state.set_gradient_scaling_factor.assert_called_once_with(None)

    def test_eager_training_automatically_batches_and_scales(self) -> None:
        """The standard trainer enables both optimizations without extra configuration."""
        trainer = BaseTrainer.__new__(BaseTrainer)
        trainer.config = SimpleNamespace(
            training=TrainingConfig(), accelerator=SimpleNamespace(loss_parallel=False),
            compile=SimpleNamespace(enabled=False), auto_offload=SimpleNamespace(enable=False),
        )
        trainer.mesh = SimpleNamespace(pp_size=1, dp_size=2, cp_size=1, tp_size=1, loss_parallel=False)
        trainer.loss_fn = nn.Identity()
        trainer.model = nn.ModuleList([_gate(), _gate()])
        state = _unit(trainer.model, .5)
        trainer._build_training_context()
        state.set_gradient_scaling_factor.assert_called_once_with(None)
        self.assertEqual(trainer._forward_loss_factor, .5)
        with patch("torch.distributed.all_reduce") as reduce:
            with trainer.model_fwd_context():
                for gate in trainer.model:
                    gate(torch.eye(4))
                reduce.assert_not_called()
            reduce.assert_called_once()
        self.assertIsNone(active_router_counts())

    def test_training_context_fallbacks(self) -> None:
        """PP, compilation and a separate backward path retain their existing contexts."""
        for pp_size, compiling, loss_fn in ((2, False, nn.Identity()), (1, True, nn.Identity()), (1, False, None)):
            trainer = BaseTrainer.__new__(BaseTrainer)
            trainer.config = SimpleNamespace(
                accelerator=SimpleNamespace(loss_parallel=False), compile=SimpleNamespace(enabled=compiling),
                auto_offload=SimpleNamespace(enable=False),
            )
            trainer.mesh = SimpleNamespace(pp_size=pp_size, dp_size=2, cp_size=1, tp_size=1, loss_parallel=False)
            trainer.model = _gate()
            trainer.loss_fn = loss_fn
            state = _unit(trainer.model, .5)
            trainer._build_training_context()
            state.set_gradient_scaling_factor.assert_not_called()
            self.assertEqual(trainer._forward_loss_factor, 1.)
            with trainer.model_fwd_context:
                self.assertIsNone(active_router_counts())

    def test_batching_does_not_require_fsdp(self) -> None:
        """An unwrapped MoE model still batches counts without scaling the loss."""
        trainer = BaseTrainer.__new__(BaseTrainer)
        trainer.config = SimpleNamespace(
            accelerator=SimpleNamespace(loss_parallel=False), compile=SimpleNamespace(enabled=False),
            auto_offload=SimpleNamespace(enable=False),
        )
        trainer.model = _gate()
        trainer.mesh = SimpleNamespace(pp_size=1, dp_size=2, cp_size=1, tp_size=1, loss_parallel=False)
        trainer.loss_fn = nn.Identity()
        trainer._build_training_context()
        self.assertEqual(trainer._forward_loss_factor, 1.)
        with trainer.model_fwd_context():
            self.assertIsNotNone(active_router_counts())

    def test_failed_validation_is_atomic(self) -> None:
        """Feature: Mixed reduction safety.
        Description: Try uncovered parameters, different factors and AVG units.
        Expectation: No partially reconfigured trainer remains.
        """
        mesh = SimpleNamespace(dp_size=2, cp_size=1, tp_size=1, loss_parallel=False)
        model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
        first = _unit(model[0], .5)
        self.assertEqual(move_fsdp_scale_to_loss(model, mesh), 1.)
        for op, factor in ((ReduceOp.SUM, .25), (ReduceOp.AVG, .5)):
            second = _unit(model[1], factor)
            second.reduce_op_type = op
            self.assertEqual(move_fsdp_scale_to_loss(model, mesh), 1.)
            second.set_gradient_scaling_factor.assert_not_called()
        _unit(model[1], .5)
        model._hp_external_state = SimpleNamespace(loss_replica_divisor=4)
        self.assertEqual(move_fsdp_scale_to_loss(model, mesh), 1.)
        first.set_gradient_scaling_factor.assert_not_called()

    def test_trainer_scales_all_branches(self) -> None:
        """Feature: End-of-forward scaling.
        Description: Use the real eager trainer path with independent router and indexer branches.
        Expectation: Gradients share the factor and reported losses keep their original values.
        """
        trainer = BaseTrainer.__new__(BaseTrainer)
        trainer.device = torch.device("cpu")
        trainer.model = AuxiliaryModel(True, True)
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
        for param, expected in zip(trainer.model.parameters(), (5., 6., 8.)):
            torch.testing.assert_close(param.grad, torch.tensor(expected / 4))
        external = Mock()
        trainer.fsdp_runtime_diagnostics = None
        with patch("hyper_parallel.trainer.base.get_model_external_state", return_value=external):
            trainer.clip_grad_norm(gradient_divisor=12.)
        external.prepare_optimizer_step.assert_called_once_with(max_norm=1., gradient_divisor=3.)

    def test_batched_counts_match_reference(self) -> None:
        """Feature: Count-only aggregation across layers.
        Description: Mask two microbatches differently, including a completely masked row.
        Expectation: Fewer collectives preserve metrics, local gradients and cumulative state.
        """
        torch.manual_seed(71)
        gates = nn.ModuleList([_gate(), _gate()])
        data = [torch.randn(2, 3, 4) for _ in range(2)]
        masks = [torch.zeros(2, 3, dtype=torch.bool), torch.tensor([[1, 1, 1], [1, 0, 1]], dtype=torch.bool)]

        def _run(batched: bool) -> list[torch.Tensor]:
            gates.zero_grad(set_to_none=True)
            for gate in gates:
                gate.reset_global_aux_loss_tracker()
            monitor = MoEMonitorCallback(gates)
            result = []
            for inputs, mask in zip(data, masks):
                x = inputs.clone().requires_grad_()
                with aux_loss_scale_context(), patch("torch.distributed.all_reduce",
                                                      side_effect=lambda t, group: t.mul_(2)) as reduce:
                    with batch_router_counts() if batched else nullcontext():
                        outputs = [gate(x, token_mask=mask)[1] for gate in gates]
                        self.assertEqual(reduce.call_count, 0 if batched else 6)
                    self.assertEqual(reduce.call_count, 1 if batched else 6)
                    monitor.sync_aux_loss_metrics()
                    task = sum(y.sum() for y in outputs)
                    bind_aux_loss_scale(task)
                    (task * .375).backward()
                result.extend([x.grad, monitor.last_mean_aux_loss])
                for gate in gates:
                    result.extend([gate.weight.grad.clone(), gate.global_tokens_per_expert.clone(),
                                   gate.ga_steps.clone(), *gate.last_aux_losses.values()])
            return result

        torch.testing.assert_close(_run(True), _run(False), rtol=0, atol=0)

    def test_checkpoint_and_distinct_axes(self) -> None:
        """Feature: Replay exclusion and separate global axes.
        Description: Checkpoint two routers with local CP and global DP x CP.
        Expectation: One count vector per bucket axis and one global update survive replay.
        """
        for reentrant in (False, True):
            gates = nn.ModuleList([_gate(), _gate()])
            for gate in gates:
                gate.dp_groups = ("dp",)
            hidden = torch.randn(2, 3, 4, requires_grad=True)

            def _route(x: torch.Tensor) -> torch.Tensor:
                return sum(gate(x.sin())[1] for gate in gates)

            with aux_loss_scale_context(), patch("torch.distributed.all_reduce") as reduce:
                with batch_router_counts():
                    weights = checkpoint(_route, hidden, use_reentrant=reentrant)
                weights.sum().backward()
            vectors = [(c.kwargs["group"], c.args[0].numel()) for c in reduce.call_args_list if c.args[0].ndim]
            self.assertEqual(vectors, [("cp", 24), ("dp", 8), ("cp", 8)])
            self.assertTrue(all(gate.ga_steps.item() == 1 for gate in gates))

    def test_abort_discards_counts(self) -> None:
        """Feature: Failed forwards.
        Description: Exit before the end of a microbatch.
        Expectation: No count collective or accumulator update takes place.
        """
        gate = _gate()
        with patch("torch.distributed.all_reduce") as reduce:
            with self.assertRaisesRegex(RuntimeError, "stop"), batch_router_counts():
                gate(torch.randn(1, 3, 4))
                raise RuntimeError("stop")
            reduce.assert_not_called()
        self.assertIsNone(active_router_counts())
        self.assertEqual(gate.ga_steps.item(), 0)
