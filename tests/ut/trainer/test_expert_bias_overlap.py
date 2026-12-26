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
"""Forward-end synchronization of expert loads."""

from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from examples.torch.module_family.config import GateConfig
from hyper_parallel.components.modules import Gate
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.callbacks.moe_monitor_callback import MoEMonitorCallback
from hyper_parallel.trainer.config.training import TrainingConfig


def _gate():
    settings = SimpleNamespace(moe_router_bias_update_rate=0.1)
    gate = Gate(config=GateConfig(4, 4, 1, scoring_func="softmax", normalize_topk=False),
                context={"module_configs": (settings,)})
    with torch.no_grad():
        gate.weight.copy_(torch.eye(4))
    return gate


class _Model(nn.Module):
    """Route through two gates using the Trainer forward signature."""

    def __init__(self) -> None:
        super().__init__()
        self.gates = nn.ModuleList([_gate(), _gate()])
        group = object()
        for gate in self.gates:
            gate.expert_bias_update_groups = (group,)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        """Use both sets of weights in the backward graph."""
        del use_cache
        return sum(gate(input_ids)[1].sum() for gate in self.gates)


def _trainer() -> BaseTrainer:
    """Set up the common eager path without injecting any overlap flags."""
    trainer = BaseTrainer.__new__(BaseTrainer)
    trainer.device = torch.device("cpu")
    trainer.config = SimpleNamespace(training=TrainingConfig(), compile=SimpleNamespace(enabled=False),
                                     fsdp_config=SimpleNamespace(dp_shard_size=1))
    trainer.mesh = SimpleNamespace(pp_size=1, dp_cp_mesh=None, dp_replicate_size=1,
                                   sequence_parallel=False, dp_size=1, cp_size=1)
    trainer.model = _Model()
    trainer.model_fwd_context = nullcontext()
    trainer.model_bwd_context = nullcontext()
    trainer.model_integration = Mock()
    trainer.graph_compiler = None
    trainer.moe_monitor = MoEMonitorCallback(trainer.model)
    trainer.loss_fn = lambda model_output, labels: model_output
    trainer.begin_loss_step()
    trainer.current_token_counts = {"foundation_tokens": torch.tensor(1)}
    return trainer


class TestExpertBiasOverlap(unittest.TestCase):
    """Delayed collectives preserve the post-optimizer update boundary."""

    def test_default_trainer_launches_only_after_final_forward(self) -> None:
        """One and two microsteps must use the same automatic path in all three trainers."""
        for steps in (1, 2):
            trainer = _trainer()
            with self.subTest(steps=steps), patch.object(torch.distributed, "all_reduce") as reduce:
                for step in range(steps):
                    trainer.configure_fsdp_gradient_sync(step, steps)
                    trainer.forward_backward_step({"input_ids": torch.eye(4)[[step]]})
                    self.assertEqual(reduce.call_count, int(step == steps - 1))
                self.assertTrue(reduce.call_args.kwargs["async_op"])
                self.assertEqual(reduce.call_args.args[0].sum().item(), steps * 2)
                reduce.return_value.wait.assert_not_called()
                trainer.moe_monitor.on_step_end()
                reduce.return_value.wait.assert_called_once_with()
                reduce.assert_called_once()

    def test_unsupported_context_keeps_step_end_sync(self) -> None:
        """Bypass the eager optimization for PP and compile, preserving the original update."""
        for pp, compiled in ((2, False), (1, True)):
            trainer = _trainer()
            trainer.mesh.pp_size = pp
            trainer.config.compile.enabled = compiled
            with self.subTest(pp=pp), patch.object(torch.distributed, "all_reduce") as reduce:
                trainer.configure_fsdp_gradient_sync(0, 1)
                trainer.forward_backward_step({"input_ids": torch.eye(4)})
                reduce.assert_not_called()
                trainer.moe_monitor.on_step_end()
                reduce.assert_called_once()
                self.assertFalse(reduce.call_args.kwargs.get("async_op", False))

    def test_modality_counters_skip_no_grad_routes(self) -> None:
        """Only the training route contributes to the two-row text/image counter."""
        gate = _gate()
        gate.bias_vl = nn.Parameter(torch.zeros_like(gate.bias), requires_grad=False)
        gate.tokens_per_expert = torch.zeros(2, 4, dtype=torch.int64)
        gate.expert_bias_update_groups = (object(),)
        monitor = MoEMonitorCallback(gate)
        with patch.object(torch.distributed, "all_reduce") as reduce:
            with monitor.capture_final_loads():
                with torch.no_grad():
                    gate(torch.eye(4))
                weights = gate(torch.eye(4), image_mask=torch.tensor([False, True, False, True]))[1]
            torch.testing.assert_close(reduce.call_args.args[0], torch.tensor([1, 0, 1, 0, 0, 1, 0, 1]))
            weights.sum().backward()
            monitor.on_step_end()
            reduce.assert_called_once()
            self.assertEqual(gate.tokens_per_expert.count_nonzero().item(), 0)

    def test_failed_trainer_loss_drains_pending_work(self) -> None:
        """A failure after forward must not leave a stale handle for the next step."""
        trainer = _trainer()
        trainer.postforward = Mock(side_effect=RuntimeError("loss failed"))
        trainer.configure_fsdp_gradient_sync(0, 1)
        with patch.object(torch.distributed, "all_reduce") as reduce:
            with self.assertRaisesRegex(RuntimeError, "loss failed"):
                trainer.forward_backward_step({"input_ids": torch.eye(4)})
            reduce.return_value.wait.assert_called_once_with()
            self.assertFalse(trainer.moe_monitor._pending_loads)

    def test_final_microbatch_includes_prior_loads_and_shared_gate(self) -> None:
        """Capture a reused router twice, combine layers once and consume only after backward."""
        gates = nn.ModuleList([_gate(), _gate()])
        expected = deepcopy(gates)
        group = object()
        for gate in gates:
            gate.expert_bias_update_groups = (group,)
        monitor = MoEMonitorCallback(gates)
        work = Mock()
        first = torch.eye(4)[:2]
        last = torch.eye(4)[[0, 0, 2]]
        for actual, baseline in zip(gates, expected):
            for gate in (actual, baseline):
                gate(first)[1].sum().backward()
            baseline(last)[1].sum().backward()
        expected[0](last)[1].sum().backward()
        remote = torch.tensor([0, 4, 0, 1])
        for gate in expected:
            gate.tokens_per_expert.add_(remote)
            gate.update_expert_bias()
        with patch.object(torch.distributed, "all_reduce") as reduce:
            reduce.return_value = work
            with monitor.capture_final_loads():
                result = sum(gate(last)[1].sum() for gate in (gates[0], gates[1], gates[0]))
            reduce.assert_called_once()
            self.assertEqual(reduce.call_args.kwargs, {"group": group, "async_op": True})
            packed = reduce.call_args.args[0]
            work.wait.side_effect = lambda: packed.add_(remote.repeat(2))
            result.backward()
            work.wait.assert_not_called()
            monitor.on_step_end()
            work.wait.assert_called_once_with()
            reduce.assert_called_once()
        for actual, baseline in zip(gates, expected):
            torch.testing.assert_close(actual.bias, baseline.bias)
            self.assertEqual(actual.tokens_per_expert.count_nonzero().item(), 0)

    def test_cancel_and_retry(self) -> None:
        """A failed forward submits nothing and an abandoned backward drains the work."""
        gate = _gate()
        gate.expert_bias_update_groups = (object(),)
        monitor = MoEMonitorCallback(gate)
        with patch.object(torch.distributed, "all_reduce") as reduce:
            with self.assertRaisesRegex(RuntimeError, "aborted"), monitor.capture_final_loads():
                gate(torch.eye(4))
                raise RuntimeError("aborted")
            reduce.assert_not_called()
            with monitor.capture_final_loads():
                gate(torch.eye(4))
            monitor.discard_forward_loads()
            reduce.return_value.wait.assert_called_once_with()
            self.assertEqual(gate.tokens_per_expert.count_nonzero().item(), 0)

    def test_partition_product_uses_one_world_sum(self) -> None:
        """Collapse complete DP and CP axes into a single collective."""
        gate = _gate()
        gate.expert_bias_update_groups = (object(), object())
        gate.dp_groups = gate.expert_bias_update_groups[:1]
        gate.sequence_partition_groups = gate.expert_bias_update_groups[1:]
        monitor = MoEMonitorCallback(gate)
        with (patch.object(torch.distributed, "get_world_size", side_effect=[2, 4, 8]),
              patch.object(torch.distributed, "all_reduce") as reduce):
            with monitor.capture_final_loads():
                result = gate(torch.eye(4))[1].sum()
            result.backward()
            monitor.on_step_end()
            reduce.assert_called_once()
            self.assertTrue(reduce.call_args.kwargs["async_op"])
