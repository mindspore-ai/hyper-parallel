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

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from examples.torch.module_family.config import GateConfig
from hyper_parallel.components.modules import Gate
from hyper_parallel.core.activation_memory.api import checkpoint
from hyper_parallel.core.fully_shard.hsdp_utils import GroupInfo
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.callbacks.moe_monitor_callback import MoEMonitorCallback
from hyper_parallel.trainer.config.training import TrainingConfig
from hyper_parallel.trainer.text_trainer import TextTrainer
from hyper_parallel.trainer.vlm_trainer import VLMTrainer


@contextmanager
def _last_forward(monitor):
    """Exercise the same begin/finish boundary as the trainer."""
    monitor.begin_microbatch()
    try:
        yield
        monitor.after_forward(is_last_micro_batch=True)
    except BaseException:
        monitor.abort_router_step()
        raise


def _bias_gate() -> nn.Module:
    """Use deterministic top-1 routes so each bias count identifies a token."""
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
        self.gates = nn.ModuleList([_bias_gate(), _bias_gate()])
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
    trainer.model_reshard = Mock()
    trainer.model_fwd_context = nullcontext()
    trainer.model_bwd_context = nullcontext()
    trainer.model_integration = Mock()
    trainer.graph_compiler = None
    trainer.moe_monitor = MoEMonitorCallback(trainer.model)
    trainer.loss_fn = lambda model_output, labels: model_output
    trainer.begin_loss_step()
    trainer.current_token_counts = {"foundation_tokens": torch.tensor(1)}
    return trainer


@contextmanager
def _task_step(trainer_cls, steps: int):
    """Run the task-specific loop with real forward/backward and a CPU-only optimizer boundary."""
    trainer = trainer_cls.__new__(trainer_cls)
    base = trainer.base = _trainer()
    base.state = SimpleNamespace(global_step=0)
    base.num_micro_batches = steps
    base.get_batch = next
    base.prepare_optimizer_step = Mock(return_value=(0., 0.))
    base._end_model_integration_step = Mock()
    trainer.on_step_begin = Mock()
    trainer.on_step_end = Mock()
    trainer.on_micro_step_begin = Mock()
    trainer.on_micro_step_end = Mock()
    batches = (({"input_ids": torch.eye(4)[[i]]}, {"labels": torch.tensor([[0, 1]])}) for i in range(steps))
    with (patch(f"{trainer_cls.__module__}.synchronize"),
          patch(f"{trainer_cls.__module__}.memory_profiler.step"),
          patch.object(torch.distributed, "all_reduce") as reduce):
        yield trainer, batches, reduce


class TestExpertBiasOverlap(unittest.TestCase):
    """Delayed collectives preserve the post-optimizer update boundary."""

    def test_default_trainer_launches_only_after_final_forward(self) -> None:
        """Feature: Step timing.
        Description: Use one or two microbatches in the base loop.
        Expectation: Only the final forward launches one async reduction.
        """
        for steps in (1, 2):
            trainer = _trainer()
            with self.subTest(steps=steps), patch.object(torch.distributed, "all_reduce") as reduce:
                for step in range(steps):
                    trainer.prepare_micro_step(step, steps)
                    trainer.forward_backward_step({"input_ids": torch.eye(4)[[step]]})
                    self.assertEqual(reduce.call_count, int(step == steps - 1))
                self.assertTrue(reduce.call_args.kwargs["async_op"])
                self.assertEqual(reduce.call_args.args[0].sum().item(), steps * 2)
                reduce.return_value.wait.assert_not_called()
                trainer.moe_monitor.on_step_end()
                reduce.return_value.wait.assert_called_once_with()
                reduce.assert_called_once()

    def test_text_and_vlm_train_steps_overlap_only_the_last_microbatch(self) -> None:
        """Feature: Task trainers.
        Description: Run text and VLM loops with two Gate layers.
        Expectation: Both models submit once and wait after backward.
        """
        for trainer_cls in (TextTrainer, VLMTrainer):
            with self.subTest(trainer=trainer_cls.__name__), _task_step(trainer_cls, 2) as (trainer, batches, reduce):
                trainer.base.step_optimizers_and_schedulers = trainer.base.moe_monitor.on_step_end
                trainer.train_step(batches)
                reduce.assert_called_once()
                self.assertTrue(reduce.call_args.kwargs["async_op"])
                self.assertEqual(reduce.call_args.args[0].sum().item(), 4)
                reduce.return_value.wait.assert_called_once_with()

    def test_checkpoint_counts_each_original_route_once(self) -> None:
        """Feature: Checkpoint replay.
        Description: Run both HP checkpoint modes and inspect the step counter before and after backward.
        Expectation: Both observations contain exactly the three original token assignments.
        """
        for reentrant in (False, True):
            gate = _bias_gate()
            gate.expert_bias_update_groups = (object(),)
            monitor = MoEMonitorCallback(gate)
            tokens = torch.eye(4)[[0, 0, 2]].requires_grad_()
            with self.subTest(reentrant=reentrant), patch.object(torch.distributed, "all_reduce") as reduce:
                with _last_forward(monitor):
                    weights = checkpoint(lambda x, g=gate: g(x.sin())[1], tokens, use_reentrant=reentrant)
                expected = torch.tensor([2, 0, 1, 0])
                torch.testing.assert_close(gate.tokens_per_expert, expected)
                weights.sum().backward()
                torch.testing.assert_close(gate.tokens_per_expert, expected)
                torch.testing.assert_close(reduce.call_args.args[0], expected)
                monitor.on_step_end()
                reduce.assert_called_once()

    def test_forward_assignments_do_not_depend_on_consuming_weights(self) -> None:
        """Feature: Unused weights.
        Description: Use only logits for the loss in both microbatches.
        Expectation: Both forwards count immediately and neither backward changes the counts.
        """
        gate = _bias_gate()
        gate.expert_bias_update_groups = (object(),)
        monitor = MoEMonitorCallback(gate)
        with patch.object(torch.distributed, "all_reduce") as reduce:
            for step, ids in enumerate(([0, 0], [2])):
                monitor.begin_microbatch()
                logits, weights, _ = gate(torch.eye(4)[ids])
                weights.retain_grad()
                expected = torch.tensor([2, 0, step, 0])
                torch.testing.assert_close(gate.tokens_per_expert, expected)
                monitor.after_forward(is_last_micro_batch=step == 1)
                logits.square().sum().backward()
                self.assertIsNone(weights.grad)
                torch.testing.assert_close(gate.tokens_per_expert, expected)
            reduce.assert_called_once()
            torch.testing.assert_close(reduce.call_args.args[0], torch.tensor([2, 0, 1, 0]))
            monitor.on_step_end()
            reduce.return_value.wait.assert_called_once_with()
            torch.testing.assert_close(gate.bias, torch.tensor([-.1, .1, -.1, .1]))

    def test_standalone_gate_keeps_backward_accounting(self) -> None:
        """Feature: Standalone accounting.
        Description: Drop weights on the first route and consume them on the second.
        Expectation: Only the second route updates the counter during backward.
        """
        gate = _bias_gate()
        gate(torch.eye(4)[:1])[0].sum().backward()
        weights = gate(torch.eye(4)[1:2])[1]
        self.assertEqual(gate.tokens_per_expert.count_nonzero().item(), 0)
        weights.sum().backward()
        torch.testing.assert_close(gate.tokens_per_expert, torch.tensor([0, 1, 0, 0]))

    def test_unsupported_context_keeps_step_end_sync(self) -> None:
        """Feature: Synchronous fallback.
        Description: Enable pipeline parallelism or compilation.
        Expectation: Bias counts are reduced synchronously at step end.
        """
        for pp, compiled in ((2, False), (1, True)):
            trainer = _trainer()
            trainer.mesh.pp_size = pp
            trainer.config.compile.enabled = compiled
            with self.subTest(pp=pp), patch.object(torch.distributed, "all_reduce") as reduce:
                trainer.prepare_micro_step(0, 1)
                trainer.forward_backward_step({"input_ids": torch.eye(4)})
                reduce.assert_not_called()
                trainer.moe_monitor.on_step_end()
                reduce.assert_called_once()
                self.assertFalse(reduce.call_args.kwargs.get("async_op", False))

    def test_modality_counters_skip_no_grad_routes(self) -> None:
        """Feature: Modality accounting.
        Description: Probe without gradients, then route text and image tokens.
        Expectation: Only training assignments appear in the corresponding rows.
        """
        gate = _bias_gate()
        gate.bias_vl = nn.Parameter(torch.zeros_like(gate.bias), requires_grad=False)
        gate.tokens_per_expert = torch.zeros(2, 4, dtype=torch.int64)
        gate.expert_bias_update_groups = (object(),)
        monitor = MoEMonitorCallback(gate)
        with patch.object(torch.distributed, "all_reduce") as reduce:
            with _last_forward(monitor):
                with torch.no_grad():
                    gate(torch.eye(4))
                weights = gate(torch.eye(4), image_mask=torch.tensor([False, True, False, True]))[1]
            torch.testing.assert_close(reduce.call_args.args[0], torch.tensor([1, 0, 1, 0, 0, 1, 0, 1]))
            weights.sum().backward()
            monitor.on_step_end()
            reduce.assert_called_once()
            self.assertEqual(gate.tokens_per_expert.count_nonzero().item(), 0)

    def test_custom_loop_can_abandon_an_incomplete_step(self) -> None:
        """Feature: Custom training loop.
        Description: Fail during loss calculation and explicitly abort the step.
        Expectation: All forward counts are cleared without starting communication.
        """
        trainer = _trainer()
        trainer.postforward = Mock(side_effect=RuntimeError("loss failed"))
        trainer.prepare_micro_step(0, 1)
        with patch.object(torch.distributed, "all_reduce") as reduce:
            with self.assertRaisesRegex(RuntimeError, "loss failed"):
                trainer.forward_backward_step({"input_ids": torch.eye(4)})
            trainer.moe_monitor.abort_router_step()
            reduce.assert_not_called()
            for gate in trainer.model.gates:
                self.assertIsNone(gate.router_stats)
                self.assertEqual(gate.tokens_per_expert.count_nonzero().item(), 0)

    def test_train_step_aborts_once_on_loss_failure(self) -> None:
        """Feature: Step cleanup.
        Description: Fail inside the microbatch loss while running the complete training step.
        Expectation: The trainer calls abort once.
        """
        with _task_step(TextTrainer, 1) as (trainer, batches, reduce):
            monitor = trainer.base.moe_monitor
            trainer.base.postforward = Mock(side_effect=RuntimeError("loss failed"))
            with patch.object(monitor, "abort_router_step", wraps=monitor.abort_router_step) as abort:
                with self.assertRaisesRegex(RuntimeError, "loss failed"):
                    trainer.train_step(batches)
                abort.assert_called_once_with()
            reduce.assert_not_called()
            self.assertTrue(all(g.router_stats is None for g in trainer.base.model.gates))

    def test_final_microbatch_preserves_each_layers_counts(self) -> None:
        """Feature: Bucket ordering.
        Description: Route two layers to different hot experts and add a remote contribution.
        Expectation: Reduced rows update the corresponding layers exactly once.
        """
        gates = nn.ModuleList([_bias_gate(), _bias_gate()])
        group = object()
        for gate in gates:
            gate.expert_bias_update_groups = (group,)
        monitor = MoEMonitorCallback(gates)
        tokens = torch.eye(4)
        gates[0](tokens[[0, 1]])[1].sum().backward()
        gates[1](tokens[[2, 3]])[1].sum().backward()
        with patch.object(torch.distributed, "all_reduce") as reduce:
            with _last_forward(monitor):
                loss = gates[0](tokens[[0, 0]])[1].sum() + gates[1](tokens[[3, 3]])[1].sum()
            reduce.assert_called_once()
            self.assertEqual(reduce.call_args.kwargs, {"group": group, "async_op": True})
            packed = reduce.call_args.args[0]
            torch.testing.assert_close(packed, torch.tensor([3, 1, 0, 0, 0, 0, 1, 3]))
            work = reduce.return_value
            work.wait.side_effect = lambda: packed.add_(torch.tensor([0, 2, 0, 0, 0, 0, 2, 0]))
            loss.backward()
            work.wait.assert_not_called()
            monitor.on_step_end()
            work.wait.assert_called_once_with()
            reduce.assert_called_once()
        torch.testing.assert_close(gates[0].bias, torch.tensor([-.1, -.1, .1, .1]))
        torch.testing.assert_close(gates[1].bias, torch.tensor([.1, .1, -.1, -.1]))
        for gate in gates:
            self.assertEqual(gate.tokens_per_expert.count_nonzero().item(), 0)

    def test_cancel_and_retry(self) -> None:
        """Feature: Retry.
        Description: Abandon a forward and an async reduction before running a successful step.
        Expectation: Only the successful step changes bias.
        """
        gate = _bias_gate()
        gate.expert_bias_update_groups = (object(),)
        monitor = MoEMonitorCallback(gate)
        with torch.no_grad():
            gate.bias.copy_(torch.tensor([.01, .02, .03, .04]))
        original = gate.bias.detach().clone()
        tokens = torch.eye(4)[[0, 0, 0, 1]]
        with patch.object(torch.distributed, "all_reduce") as reduce:
            with self.assertRaisesRegex(RuntimeError, "aborted"), _last_forward(monitor):
                gate(tokens)
                raise RuntimeError("aborted")
            reduce.assert_not_called()
            self.assertIsNone(gate.router_stats)
            torch.testing.assert_close(gate.bias, original)
            with _last_forward(monitor):
                gate(tokens)
            monitor.abort_router_step()
            reduce.return_value.wait.assert_called_once_with()
            torch.testing.assert_close(gate.bias, original)
            self.assertEqual(gate.tokens_per_expert.count_nonzero().item(), 0)
            with _last_forward(monitor):
                loss = gate(tokens)[1].sum()
            loss.backward()
            monitor.on_step_end()
            torch.testing.assert_close(gate.bias, original + torch.tensor([-.1, 0., .1, .1]))
            self.assertEqual(reduce.call_count, 2)

    def test_wrapped_and_absent_groups(self) -> None:
        """Feature: Group wrappers.
        Description: Exercise raw and absent groups wrapped in GroupInfo.
        Expectation: Both paths skip absent groups and reduce on the correct raw group.
        """
        raw = object()
        for overlap in (False, True):
            for group in (None, raw):
                gate = _bias_gate()
                gate.expert_bias_update_groups = (None, GroupInfo("cp", group, 2))
                monitor = MoEMonitorCallback(gate)
                with (self.subTest(overlap=overlap, group=group),
                      patch.object(torch.distributed, "all_reduce") as reduce):
                    with _last_forward(monitor) if overlap else nullcontext():
                        loss = gate(torch.eye(4)[:1])[1].sum()
                    loss.backward()
                    monitor.on_step_end()
                    if group is None:
                        reduce.assert_not_called()
                    else:
                        reduce.assert_called_once()
                        self.assertIs(reduce.call_args.kwargs["group"], raw)
                        self.assertEqual(reduce.call_args.kwargs.get("async_op", False), overlap)
                    torch.testing.assert_close(gate.bias, torch.tensor([-.1, .1, .1, .1]))

    def test_partition_product_uses_one_world_sum(self) -> None:
        """Feature: Group reuse.
        Description: Bind a Cartesian DP by CP domain that covers the world.
        Expectation: Both paths issue one world reduction.
        """
        gate = _bias_gate()
        gate.dp_groups = (object(),)
        gate.sequence_partition_groups = (object(),)
        gate.expert_bias_update_groups = (
            GroupInfo("dp", gate.dp_groups[0], 2), None, GroupInfo("cp", gate.sequence_partition_groups[0], 4),
        )
        gate.bias_group_binding = (gate.dp_groups + gate.sequence_partition_groups, tuple(range(8)))
        monitor = MoEMonitorCallback(gate)
        world = object()
        with (patch.object(torch.distributed, "group", SimpleNamespace(WORLD=world)),
              patch.object(torch.distributed, "get_world_size", return_value=8),
              patch.object(torch.distributed, "all_reduce") as reduce):
            for overlap in (False, True):
                with self.subTest(overlap=overlap):
                    reduce.reset_mock()
                    with _last_forward(monitor) if overlap else nullcontext():
                        result = gate(torch.eye(4))[1].sum()
                    result.backward()
                    monitor.on_step_end()
                    reduce.assert_called_once()
                    self.assertEqual(reduce.call_args.kwargs.get("async_op", False), overlap)
                    self.assertIs(reduce.call_args.kwargs["group"], world)

    def test_equal_size_different_ranks_do_not_collapse(self) -> None:
        """Feature: Validate membership before reusing DP x CP.
        Description: Candidate groups differ in a peer absent from both local axis slices.
        Expectation: Only the exact Cartesian domain replaces the sequential reductions.
        """
        for members in ([0, 1, 2, 4], [0, 1, 2, 3]):
            gates = nn.ModuleList([_bias_gate(), _bias_gate()])
            dp, cp, combined = object(), object(), object()
            ranks = tuple(range(4))
            for gate in gates:
                gate.expert_bias_update_groups = (dp, cp)
                gate.bias_group_binding = ((dp, cp), ranks)
            monitor = MoEMonitorCallback(gates, dp_group=GroupInfo("dp_cp", combined, 4))
            with (self.subTest(members=members),
                  patch.object(torch.distributed, "get_world_size", return_value=8) as world_size,
                  patch.object(torch.distributed, "get_process_group_ranks", return_value=members) as query,
                  patch.object(torch.distributed, "all_reduce") as reduce):
                with _last_forward(monitor):
                    loss = sum(gate(torch.eye(4))[1].sum() for gate in gates)
                loss.backward()
                monitor.on_step_end()
                world_size.assert_called_once_with()
                query.assert_called_once_with(combined)
                expected = [combined] if 3 in members else [dp, cp]
                self.assertEqual([call.kwargs["group"] for call in reduce.call_args_list], expected)
                self.assertTrue(reduce.call_args.kwargs["async_op"])

    def test_failed_bucket_prevents_all_updates(self) -> None:
        """Feature: Atomic bias update.
        Description: Fail one of three waits during the step-end update.
        Expectation: All work is drained and every bias remains unchanged.
        """
        gates = nn.ModuleList([_bias_gate() for _ in range(3)])
        for gate in gates:
            gate.expert_bias_update_groups = (object(),)
        monitor = MoEMonitorCallback(gates)
        works = [Mock() for _ in gates]
        works[1].wait.side_effect = RuntimeError("collective failed")
        with patch.object(torch.distributed, "all_reduce", side_effect=works):
            with _last_forward(monitor):
                loss = sum(gate(torch.eye(4)[:1])[1].sum() for gate in gates)
            loss.backward()
            with self.assertRaisesRegex(RuntimeError, "collective failed"):
                monitor.on_step_end()
            for gate, work in zip(gates, works):
                work.wait.assert_called_once_with()
                torch.testing.assert_close(gate.bias, torch.zeros_like(gate.bias))

    def test_optimizer_failure_drains_work(self) -> None:
        """Feature: Cleanup at the optimizer boundary.
        Description: Fail in the optimizer after a successful forward and backward.
        Expectation: The asynchronous reduction is waited exactly once without applying bias.
        """
        with _task_step(TextTrainer, 1) as (trainer, batches, reduce):
            base = trainer.base
            base.optimizer = Mock()
            base.optimizer.step.side_effect = RuntimeError("optimizer failed")
            with self.assertRaisesRegex(RuntimeError, "optimizer failed"):
                trainer.train_step(batches)
            reduce.return_value.wait.assert_called_once_with()
            self.assertFalse(base.moe_monitor._pending_loads)
            for gate in base.model.gates:
                self.assertEqual(gate.tokens_per_expert.count_nonzero().item(), 0)
                torch.testing.assert_close(gate.bias, torch.zeros_like(gate.bias))
