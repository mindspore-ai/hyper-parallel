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
"""Check streamed Indexer weighting independently of CE, checkpoint replay and CP geometry."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.utils.checkpoint import DefaultDeviceType, checkpoint

from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale, aux_loss_scale_context, bind_aux_loss_scale
from hyper_parallel.components.losses.indexer_kl import IndexerKLStep, current_indexer_kl
from hyper_parallel.core.activation_memory.recompute_state import create_recompute_contexts
from hyper_parallel.trainer.base import BaseTrainer


class _ToyAttention(nn.Module):
    """One student used by two consumer layers plus separate task and router parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.student = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.student.weight, 2.0)
        self.main = nn.Parameter(torch.tensor(3.0))
        self.router = nn.Parameter(torch.tensor(4.0))

    def indexer_kl_student(self) -> nn.Module:
        """Expose only the explicitly detached student."""
        return self.student

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        """Each row contributes its input value times a squared parameter."""
        del use_cache
        factor = input_ids.mean()
        output = aux_loss_auto_scale(self.main.square() * factor, self.router.square() * factor)
        for coeff in (0.5, 0.25):
            term = coeff * self.student.weight.square().sum() * factor
            step = current_indexer_kl()
            if step is not None:
                output = step.attach(output, term, rows=input_ids.numel(), valid=input_ids.numel())
            else:
                output = aux_loss_auto_scale(output, term)
        return output


def _trainer(policy="global_query_mean", log=True, step=1):
    trainer = BaseTrainer.__new__(BaseTrainer)
    trainer.model = _ToyAttention()
    trainer.device = torch.device("cpu")
    trainer.model_fwd_context = nullcontext()
    trainer.model_bwd_context = nullcontext()
    trainer.model_integration = Mock()
    trainer.graph_compiler = None
    trainer.state = SimpleNamespace(global_step=step)
    trainer.config = SimpleNamespace(training=SimpleNamespace(
        loss_aggregation="token_weighted", indexer_kl_normalization=policy, log_indexer_kl=log,
        logging_steps=2, empty_cache_before_backward=False,
    ))
    trainer.mesh = SimpleNamespace(dp_cp_mesh=None, sequence_parallel=False, dp_size=1, cp_size=1)
    trainer.loss_fn = lambda model_output, labels: model_output
    return trainer


def _run(trainer, batches):
    trainer.begin_loss_step()
    total = 0.0
    for queries, supervised, value in batches:
        trainer.current_token_counts = {"foundation_tokens": torch.tensor(supervised)}
        data = {"input_ids": torch.full((queries,), value)}
        loss, _ = trainer.forward_backward_step(data)
        total += loss.item()
    return trainer.loss_normalize(total, {"foundation_loss": total})


class TestIndexerKL(unittest.TestCase):
    """Validate normalization through the real Trainer loss graph."""

    def test_real_queries_survive_zero_local_ce_and_gas(self):
        """A prompt contributes to the student, while task and router keep their own denominator."""
        for policy, weight in (("legacy", 1.0), ("global_query_mean", 2.5)):
            for log, step in ((True, 1), (False, 1), (True, 0)):
                with self.subTest(policy=policy, log=log, step=step):
                    trainer = _trainer(policy, log, step)
                    loss = _run(trainer, [(3, 0, 3.0), (1, 1, 1.0)])
                    self.assertEqual(loss, 9.0)
                    self.assertEqual(trainer.model.main.grad.item(), 6.0)
                    self.assertEqual(trainer.model.router.grad.item(), 8.0)
                    self.assertEqual(trainer.model.student.weight.grad.item(), 3 * weight)
                    self.assertEqual(trainer.step_token_counts, {"foundation_tokens": 1})
                    expected = {"training/indexer_kl_loss": 3 * weight} if log and step == 1 else {}
                    self.assertEqual(trainer.step_global_metrics, expected)
                    trainer.begin_loss_step()
                    self.assertFalse(trainer.step_global_metrics)
                    self.assertIsNone(current_indexer_kl())

    def test_counts_are_one_integer_bucket_and_metrics_are_separate(self):
        """Two owners, two layers, one joint count SUM and at most one diagnostic SUM."""
        for log in (False, True):
            trainer = _trainer(log=log)
            group = object()
            trainer.mesh.cp_size = 2
            trainer.mesh.dp_cp_mesh = SimpleNamespace(size=lambda: 2, get_group=lambda: group)
            # Simulate the data-domain reduction independently of per-micro CE.
            with patch("hyper_parallel.trainer.base.all_reduce", side_effect=([4, 6], 18.0)) as reduce:
                trainer.begin_loss_step()
                trainer.loss_names = ("foundation_loss",)
                trainer.step_token_counts = {"foundation_tokens": torch.tensor(1)}
                student = trainer.model.student.weight
                with trainer.indexer_kl.microbatch():
                    term = student.square().sum()
                    out = trainer.indexer_kl.attach(torch.tensor(0.0), term, rows=3, valid=2)
                    out.backward()
                student.main_grad = torch.tensor([[30.]])
                trainer.loss_normalize(4.0, {"foundation_loss": 4.0})
                self.assertEqual(student.main_grad.item(), 5.)
                self.assertEqual(reduce.call_count, 1 + int(log))
                self.assertIs(reduce.call_args_list[0].kwargs["group"], group)
                torch.testing.assert_close(reduce.call_args_list[0].args[0], torch.tensor([1, 2]))
                if log:
                    self.assertEqual(reduce.call_args_list[1].args[0].item(), 12.)
                    self.assertEqual(trainer.step_global_metrics["training/indexer_kl_loss"], 3.)

    def test_legacy_cp_uses_backward_group_seed(self):
        """A local C of zero must retain the loss multiplied by the remote pack count."""
        step = IndexerKLStep(_ToyAttention(), global_query_mean=False, data_size=2)
        step.begin(True)
        student = torch.tensor(2., requires_grad=True)
        group = object()

        def add_remote(value, group):
            del group
            value.add_(8.)

        with step.microbatch(), aux_loss_scale_context(), patch("torch.distributed.all_reduce", add_remote):
            output = torch.tensor(0., requires_grad=True)
            for _ in range(2):
                output = step.attach(output, student / 4, rows=2, valid=2, groups=(group,))
            bind_aux_loss_scale(output)
            (output * 0.).backward()
        self.assertEqual(student.grad.item(), 4.)
        self.assertEqual(step.local_objective(student).item(), 4.)

    def test_checkpoint_records_once(self):
        """The actual backward visits the objective only once for both replay styles."""
        self.addCleanup(DefaultDeviceType.set_device_type, DefaultDeviceType.get_device_type())
        DefaultDeviceType.set_device_type("cpu")
        for reentrant in (False, True):
            step = IndexerKLStep(_ToyAttention(), global_query_mean=True, data_size=1)
            step.begin(True)
            value = torch.tensor(3., requires_grad=True)

            def layer(x):
                return current_indexer_kl().attach(x.square(), x.square(), rows=4, valid=2)

            with step.microbatch(), aux_loss_scale_context():
                out = checkpoint(layer, value, use_reentrant=reentrant)
                bind_aux_loss_scale(out)
                (out * 0).backward()
            self.assertEqual(step.queries.item(), 2)
            self.assertEqual(step.local_objective(value).item(), 36.)
            self.assertEqual(value.grad.item(), 24.)

    def test_recompute_worker_retains_policy(self):
        """Invocation resources recover the policy when the replay thread has no ContextVar."""
        step = IndexerKLStep(_ToyAttention(), global_query_mean=True, data_size=1)
        forward, replay = create_recompute_contexts()
        with step.microbatch(), forward:
            self.assertIs(current_indexer_kl(), step)
            step.attach(torch.tensor(0.), torch.tensor(0.), rows=1, valid=1)
        with replay:
            self.assertIs(current_indexer_kl(), step)
        self.assertIsNone(current_indexer_kl())

    def test_empty_queries_and_invalid_inputs(self):
        """Empty owners preserve zero edges and absent physical row metadata fails closed."""
        trainer = _trainer()
        trainer.begin_loss_step()
        step = trainer.indexer_kl
        x = trainer.model.student.weight
        trainer.loss_names = ("foundation_loss",)
        trainer.step_token_counts = {"foundation_tokens": torch.tensor(0)}
        with self.assertRaisesRegex(RuntimeError, "No Indexer KL"):
            trainer.loss_normalize(0., {"foundation_loss": 0.})
        with self.assertRaisesRegex(RuntimeError, "microbatch"), step.microbatch():
            pass
        self.assertIsNone(current_indexer_kl())
        with step.microbatch():
            with self.assertRaisesRegex(ValueError, "physical query"):
                step.attach(x, x.sum(), rows=4, valid=None)
            step.attach(x, x[:, :0].sum(), rows=0, valid=0).sum().mul(0.).backward()
        self.assertEqual(trainer.loss_normalize(0., {"foundation_loss": 0.}), 0.)
        self.assertEqual(x.grad.item(), 0.)
        self.assertFalse(trainer.step_global_metrics)
        self.assertEqual(step.local_objective(x).item(), 0.)

    def test_external_student_has_no_second_denominator(self):
        """External optimizer ownership must never bypass the KL gradient divisor."""
        trainer = _trainer()
        trainer.begin_loss_step()
        external = SimpleNamespace(parameters={"student": trainer.model.student.weight})
        with patch("hyper_parallel.trainer.base.get_model_external_state", return_value=external):
            with self.assertRaisesRegex(ValueError, "Externally normalized"):
                trainer.loss_normalize(1., {}, denominator=1.)

    def test_incompatible_modes_fail_before_forward(self):
        """A mixed parameter cannot have both the query and CE denominator."""
        trainer = _trainer()
        trainer.model.other = trainer.model.student.weight
        with self.assertRaisesRegex(ValueError, "KL-only"):
            trainer.begin_loss_step()
        with self.assertRaisesRegex(ValueError, "enabled DSA"):
            IndexerKLStep(nn.Linear(1, 1), global_query_mean=True, data_size=1)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            _trainer("unknown").begin_loss_step()
        trainer = _trainer()
        trainer.config.training.loss_aggregation = "rank_average"
        with self.assertRaisesRegex(ValueError, "token_weighted"):
            trainer.begin_loss_step()
        trainer = _trainer()
        trainer.mesh.pp_size = 2
        with self.assertRaisesRegex(ValueError, "PP=1"):
            trainer.begin_loss_step()
        with self.assertRaisesRegex(ValueError, "explicit auxiliary seed"):
            aux_loss_auto_scale(torch.ones(1), torch.ones(()), scale_reduce_groups=(object(),), backward_scale=1.)
