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
"""Regression tests for per-microbatch router count reductions."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from examples.torch.module_family.config import GateConfig
from hyper_parallel.components.losses.aux_loss import aux_loss_scale_context, bind_aux_loss_scale
from hyper_parallel.components.modules import Gate
from hyper_parallel.core.activation_memory.api import checkpoint
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.callbacks.environ_meter_callback import EnvironMeterCallback
from hyper_parallel.trainer.callbacks.logging_callback import LoggingCallback
from hyper_parallel.trainer.callbacks.moe_monitor_callback import MoEMonitorCallback
from hyper_parallel.trainer.state import TrainerState


def _aux_gate(bias_rate: float = 0.0) -> nn.Module:
    """Use all three losses, including the cross-microbatch global tracker."""
    settings = SimpleNamespace(moe_router_load_balancing_type=["aux_loss", "seq_aux_loss", "global_aux_loss"],
                               moe_aux_loss_coeff=[.1, .2, .3], moe_router_bias_update_rate=bias_rate)
    gate = Gate(config=GateConfig(4, 4, 2, scoring_func="softmax", normalize_topk=False),
                context={"module_configs": (settings,)})
    gate.sequence_partition_groups = ("cp",)
    return gate


class TestRouterCounts(unittest.TestCase):
    """Check per-forward count reduction independently of FSDP gradient scaling."""

    def test_eager_training_automatically_batches_without_fsdp(self) -> None:
        """Feature: Automatic batching.
        Description: Route two eager layers without FSDP.
        Expectation: One count buffer and one metric buffer are reduced.
        """
        trainer = BaseTrainer.__new__(BaseTrainer)
        trainer.config = SimpleNamespace(
            accelerator=SimpleNamespace(loss_parallel=False), compile=SimpleNamespace(enabled=False),
            auto_offload=SimpleNamespace(enable=False),
        )
        trainer.mesh = SimpleNamespace(pp_size=1, dp_size=2, cp_size=1, tp_size=1, loss_parallel=False)
        trainer.loss_fn = nn.Identity()
        trainer.model = nn.ModuleList([_aux_gate(), _aux_gate()])
        trainer._build_training_context()
        monitor = MoEMonitorCallback(trainer.model)
        with patch("torch.distributed.all_reduce") as reduce:
            monitor.begin_microbatch()
            with trainer.model_fwd_context:
                for gate in trainer.model:
                    gate(torch.eye(4))
            reduce.assert_not_called()
            monitor.after_forward(is_last_micro_batch=False)
            self.assertEqual([call.args[0].numel() for call in reduce.call_args_list], [24, 6])
        self.assertTrue(all(gate.router_stats is None for gate in trainer.model))

    def test_bias_and_auxiliary_counts_use_separate_lifetimes(self) -> None:
        """Feature: Separate reduction lifetimes.
        Description: Enable bias and auxiliary losses on different groups.
        Expectation: Aux completes before backward and bias waits at step end.
        """
        gate = _aux_gate(bias_rate=0.1)
        gate.expert_bias_update_groups = ("bias",)
        monitor = MoEMonitorCallback(gate)
        with aux_loss_scale_context(), patch("torch.distributed.all_reduce") as reduce:
            monitor.begin_microbatch()
            weights = gate(torch.eye(4))[1]
            monitor.after_forward(is_last_micro_batch=True)
            self.assertEqual([call.kwargs for call in reduce.call_args_list],
                             [{"group": "cp"}, {"group": "cp"}, {"group": "bias", "async_op": True}])
            work = reduce.return_value
            weights.sum().backward()
            work.wait.assert_not_called()
            monitor.on_step_end()
            work.wait.assert_called_once_with()
        self.assertEqual(gate.tokens_per_expert.sum().item(), 0)

    def test_training_context_fallbacks(self) -> None:
        """Feature: Execution modes.
        Description: Prepare PP, compilation and a separate backward path.
        Expectation: No deferred router state is attached.
        """
        for pp_size, compiling, loss_fn in ((2, False, nn.Identity()), (1, True, nn.Identity()), (1, False, None)):
            trainer = BaseTrainer.__new__(BaseTrainer)
            trainer.config = SimpleNamespace(
                accelerator=SimpleNamespace(loss_parallel=False), compile=SimpleNamespace(enabled=compiling),
                auto_offload=SimpleNamespace(enable=False),
            )
            trainer.mesh = SimpleNamespace(pp_size=pp_size, dp_size=2, cp_size=1, tp_size=1, loss_parallel=False)
            trainer.model = _aux_gate()
            trainer.loss_fn = loss_fn
            trainer._build_training_context()
            with trainer.model_fwd_context:
                self.assertIsNone(trainer.model.router_stats)

    def test_batched_counts_match_reference(self) -> None:
        """Feature: Count-only aggregation across layers.
        Description: Mask two microbatches differently, including a completely masked row.
        Expectation: Fewer collectives preserve metrics, local gradients and cumulative state.
        """
        torch.manual_seed(71)
        gates = nn.ModuleList([_aux_gate(), _aux_gate()])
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
                    if batched:
                        monitor.begin_microbatch()
                    outputs = [gate(x, token_mask=mask)[1] for gate in gates]
                    self.assertEqual(reduce.call_count, 0 if batched else 6)
                    monitor.after_forward(is_last_micro_batch=False)
                    self.assertEqual(reduce.call_count, 2 if batched else 7)
                    task = sum(y.sum() for y in outputs)
                    bind_aux_loss_scale(task)
                    (task * .375).backward()
                result.extend([x.grad, monitor.last_mean_aux_loss])
                for gate in gates:
                    result.extend([gate.weight.grad.clone(), gate.global_tokens_per_expert.clone(),
                                   gate.ga_steps.clone(), *gate.last_aux_losses.values()])
            return result

        torch.testing.assert_close(_run(True), _run(False), rtol=0, atol=0)

    def test_skipped_gate_does_not_leak_last_microbatch_metrics(self) -> None:
        """Feature: Skipped layers.
        Description: Execute different gates in successive microbatches.
        Expectation: Only the current gate contributes to the layer mean, including a zero metric.
        """
        gates = nn.ModuleList([_aux_gate(), _aux_gate()])
        monitor = MoEMonitorCallback(gates)
        with patch("torch.distributed.all_reduce"):
            monitor.begin_microbatch()
            gates[0](torch.eye(4))
            monitor.after_forward(is_last_micro_batch=False)
            self.assertIsNotNone(gates[0].last_aux_loss)
            monitor.begin_microbatch()
            gates[1](torch.eye(4), token_mask=torch.zeros(4, dtype=torch.bool))
            monitor.after_forward(is_last_micro_batch=True)
        self.assertIsNone(gates[0].last_aux_loss)
        self.assertFalse(gates[0].last_aux_losses)
        torch.testing.assert_close(monitor.last_mean_aux_loss, torch.tensor(0.0))

    def test_backward_requires_completed_counts(self) -> None:
        """Feature: Premature backward.
        Description: Skip the forward-end reduction in a custom loop.
        Expectation: The missing counts cause an explicit error.
        """
        gate = _aux_gate()
        monitor = MoEMonitorCallback(gate)
        monitor.begin_microbatch()
        with patch("torch.distributed.all_reduce"), self.assertRaisesRegex(RuntimeError, "before backward"):
            gate(torch.eye(4))[1].sum().backward()
        monitor.abort_router_step()

    @patch("hyper_parallel.trainer.callbacks.environ_meter_callback.get_device_type", new=lambda: "cpu")
    @patch("hyper_parallel.trainer.callbacks.environ_meter_callback.get_world_size_safe", new=lambda: 1)
    def test_deferred_aux_reaches_terminal_unweighted(self) -> None:
        """Feature: Training log.
        Description: Use coefficient 0.125 and microbatch metrics 1.5 and zero.
        Expectation: The terminal prints 0.75 and the task loss stays unchanged.
        """
        settings = SimpleNamespace(moe_aux_loss_coeff=.125, moe_router_load_balancing_type="aux_loss")
        gate = Gate(config=GateConfig(2, 2, 1, scoring_func="softmax", normalize_topk=False),
                    context={"module_configs": (settings,)})
        with torch.no_grad():
            gate.weight.copy_(torch.eye(2))
        trainer = BaseTrainer.__new__(BaseTrainer)
        trainer.mesh = SimpleNamespace(dp_cp_mesh=None, sequence_parallel=False, dp_size=1, cp_size=1)
        trainer.model = gate
        trainer.moe_monitor = MoEMonitorCallback(gate)
        trainer.loss_fn = lambda model_output, labels: model_output
        trainer.config = SimpleNamespace(training=SimpleNamespace(logging_steps=1))
        trainer.optimizer = SimpleNamespace(param_groups=[{"lr": .001}])
        trainer.step_env_metrics = {}
        state = TrainerState(global_step=1, epoch=0)
        meter = EnvironMeterCallback(trainer)
        meter.on_step_begin(state)
        with patch("torch.distributed.all_reduce", side_effect=lambda value, group: value.mul_(2)):
            for valid in (True, False):
                trainer.moe_monitor.begin_microbatch()
                weights = gate(torch.tensor([[.75, .25]]).log(), token_mask=torch.tensor([valid]),
                               sequence_partition_groups=("cp",))[1]
                loss, metrics = trainer.postforward(
                    weights.sum(), None, current_token_counts={"foundation_tokens": torch.tensor(1)},
                )
                torch.testing.assert_close(loss, weights.sum())
                aux = metrics["router_aux_loss"]
                self.assertFalse(aux.requires_grad)
                torch.testing.assert_close(aux, torch.tensor(1.5 if valid else 0.))
                meter.on_micro_step_end(state, metrics)
                loss.backward()
        totals = {"router_aux_loss": 1.5}
        meter.on_step_end(state, loss=1.5, loss_dict=totals, grad_norm=1.)
        self.assertAlmostEqual(trainer.step_env_metrics["training/router_aux_loss"], .75, places=6)
        with patch("hyper_parallel.trainer.callbacks.logging_callback.logger.info") as log:
            LoggingCallback(trainer).on_step_end(state, loss=1.5, loss_dict=totals, grad_norm=1.)
        self.assertIn("training/router_aux_loss=0.75", log.call_args.args[1].split())

    def test_checkpoint_and_distinct_axes(self) -> None:
        """Feature: Replay exclusion and separate global axes.
        Description: Checkpoint two routers with local CP and global DP x CP.
        Expectation: One count vector per bucket axis and one global update survive replay.
        """
        for reentrant in (False, True):
            gates = nn.ModuleList([_aux_gate(), _aux_gate()])
            for gate in gates:
                gate.dp_groups = ("dp",)
            hidden = torch.randn(2, 3, 4, requires_grad=True)

            def _route(x: torch.Tensor, routers: nn.ModuleList = gates) -> torch.Tensor:
                return sum(gate(x.sin())[1] for gate in routers)

            with aux_loss_scale_context(), patch("torch.distributed.all_reduce") as reduce:
                monitor = MoEMonitorCallback(gates)
                monitor.begin_microbatch()
                weights = checkpoint(_route, hidden, use_reentrant=reentrant)
                monitor.after_forward(is_last_micro_batch=False)
                weights.sum().backward()
            vectors = [(c.kwargs["group"], c.args[0].numel()) for c in reduce.call_args_list if c.args[0].ndim]
            self.assertEqual(vectors, [("cp", 24), ("dp", 8), ("cp", 8),
                                       ("cp", 4), ("dp", 2), ("cp", 2)])
            self.assertTrue(all(gate.ga_steps.item() == 1 for gate in gates))

    def test_abort_discards_counts(self) -> None:
        """Feature: Failed forwards.
        Description: Exit before the end of a microbatch.
        Expectation: No count collective or accumulator update takes place.
        """
        gate = _aux_gate()
        with patch("torch.distributed.all_reduce") as reduce:
            monitor = MoEMonitorCallback(gate)
            monitor.begin_microbatch()
            gate(torch.randn(1, 3, 4))
            monitor.abort_router_step()
            reduce.assert_not_called()
        self.assertIsNone(gate.router_stats)
        self.assertEqual(gate.ga_steps.item(), 0)

    def test_looped_gate_rejected_before_overwriting_stats(self) -> None:
        """Feature: Shared Gate in a loop.
        Description: Route twice with one instance in a single original microbatch.
        Expectation: Reject the second call before replacing the first route, and allow the next microbatch.
        """
        gate = _aux_gate()
        monitor = MoEMonitorCallback(gate)
        with patch("torch.distributed.all_reduce") as reduce:
            monitor.begin_microbatch()
            original = gate.router_stats
            with torch.no_grad():
                gate(torch.eye(4))
            self.assertEqual(gate.ga_steps.item(), 0)
            self.assertFalse(original.called)
            reduce.reset_mock()
            gate(torch.eye(4))
            self.assertTrue(original.called)
            with self.assertRaisesRegex(RuntimeError, "one call per Gate"):
                gate(torch.eye(4))
            self.assertIs(gate.router_stats, original)
            reduce.assert_not_called()
            monitor.abort_router_step()
            monitor.begin_microbatch()
            weights = gate(torch.eye(4))[1]
            monitor.after_forward(is_last_micro_batch=True)
            weights.sum().backward()
            self.assertEqual(gate.ga_steps.item(), 1)
