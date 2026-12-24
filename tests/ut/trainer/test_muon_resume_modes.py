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
"""CPU checkpoint continuation across eager and variable-shape joint graphs."""

import copy
import random
import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import patch

import torch

from hyper_parallel.compile import GraphCompiler, PassConfig
from hyper_parallel.components.checkpoint.config import CheckpointingConfig
from hyper_parallel.components.optim.lr_scheduler import MultiLRScheduler
from hyper_parallel.core.optimizer import ReplicaDedupConfig, ShardedOptimizer
from hyper_parallel.core.distributed_checkpoint import load, save
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.trainer.callbacks.checkpoint_callback import CheckpointerCallback
from hyper_parallel.trainer.state import TrainerState

_CALLBACK = "hyper_parallel.trainer.callbacks.checkpoint_callback"
_CHECKPOINTER = "hyper_parallel.components.checkpoint.dcp_checkpointer"


class _VariableBatches:
    """Persist a cursor while consuming both Python and Torch random state."""

    def __init__(self) -> None:
        self.cursor = 0

    def state_dict(self) -> dict[str, int]:
        """Return the number of consumed micro-batches."""
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict[str, int]) -> None:
        """Restore the next micro-batch position."""
        self.cursor = state["cursor"]

    def next_batch(self) -> dict[str, torch.Tensor]:
        """Change batch and sequence sizes without changing parameter dimensions."""
        batch, sequence = ((2, 5), (3, 7), (4, 3), (2, 9), (5, 6))[self.cursor % 5]
        self.cursor += 1
        return {"x": torch.randn(batch, sequence, 4) * (0.5 + random.random()),
                "y": torch.randn(batch, sequence, 4)}


def _loss(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute a loss whose reduction depends on both varying dimensions."""
    return (model(x) - y).square().mean()


class TestMuonResumeModes(unittest.TestCase):
    """Use real tracing, optimizers and DCP files with mocked communication only."""

    def setUp(self) -> None:
        """Keep the fixture CPU-only and isolate random state from other tests."""
        torch_rng, python_rng = torch.get_rng_state(), random.getstate()
        self.addCleanup(torch.set_rng_state, torch_rng)
        self.addCleanup(random.setstate, python_rng)
        for target, kwargs in (
            ("torch.distributed.get_rank", {"return_value": 0}),
            ("torch.distributed.get_world_size", {"return_value": 1}),
            ("torch.distributed.barrier", {}),
            (f"{_CALLBACK}.get_device_rng_state", {"return_value": None}),
            (f"{_CALLBACK}.empty_cache", {}),
            (f"{_CHECKPOINTER}._empty_cache", {}),
            (f"{_CHECKPOINTER}.dcp_save", {"new": partial(save, no_dist=True)}),
            (f"{_CHECKPOINTER}.dcp_load", {"new": partial(load, no_dist=True)}),
        ):
            patcher = patch(target, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def _trainer(mode: str, directory: Path, restore: Optional[Path] = None,
                 *, partial_load_mode: str = "none", sharded: bool = False) -> SimpleNamespace:
        """Construct the callback's runtime surface with real trainable components."""
        model = torch.nn.Linear(4, 4)
        optimizer = ChainedOptimizer(model, {
            "muon": Muon([model.weight], lr=0.01),
            "adamw": AdamW([model.bias], lr=0.01),
        }, flatten=True)
        compiler = None
        if mode != "eager":
            optimizer.defer_parameter_binding()
            compiler = GraphCompiler(model, _loss, pass_config=PassConfig(fsdp_enabled=False),
                                     dynamic=mode == "dynamic", device=torch.device("cpu"))
        if sharded:
            with patch.object(ReplicaDedupConfig, "bucket_size_bytes", return_value=8):
                optimizer = ShardedOptimizer(optimizer, ReplicaDedupConfig(), False)
        scheduler = MultiLRScheduler(optimizer, "linear", 6, {"lr": 0.01, "lr_warmup_steps": 1})
        checkpoint = CheckpointingConfig(checkpoint_dir=str(directory), save_epochs=0,
                                         restore_from=str(restore) if restore else None,
                                         partial_load_mode=partial_load_mode)
        trainer = SimpleNamespace(
            model=model, optimizer=optimizer, graph_compiler=compiler, mesh=None,
            config=SimpleNamespace(checkpoint=checkpoint, model_init_dtype=None),
            state=TrainerState(global_step=0, epoch=0), train_steps=6,
            train_dataloader=_VariableBatches(), lr_scheduler=scheduler.get_lr_scheduler(),
        )
        trainer.callback = CheckpointerCallback(trainer)
        trainer.callback.on_train_begin(trainer.state)
        return trainer

    @staticmethod
    def _advance(trainer: SimpleNamespace, end: int, accumulation: int) -> list[torch.Tensor]:
        """Run updates with fresh varying inputs, saving each completed second step."""
        losses = []
        for step in range(trainer.state.global_step + 1, end + 1):
            trainer.optimizer.zero_grad()
            for _ in range(accumulation):
                inputs = trainer.train_dataloader.next_batch()
                if trainer.graph_compiler is None:
                    loss = _loss(trainer.model, **inputs)
                    loss.backward()
                else:
                    for tensor in inputs.values():
                        torch._dynamo.mark_dynamic(tensor, [0, 1])
                    loss, _ = trainer.graph_compiler.forward_backward(**inputs)
                    trainer.optimizer.bind_parameter_layouts(trainer.graph_compiler.optimizer_parameter_layouts)
                losses.append(loss.detach().clone())
            trainer.optimizer.step()
            trainer.lr_scheduler.step()
            trainer.state.global_step = step
            if step % 2 == 0:
                trainer.callback._save_checkpoint(trainer.state)
        return losses

    def _assert_same(self, actual: Any, expected: Any) -> None:
        """Compare all tensor and non-tensor state recursively without tolerance."""
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self._assert_same(actual[key], expected[key])
        elif isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self._assert_same(left, right)
        else:
            self.assertEqual(actual, expected)

    def test_partial_optimizer_restore_matches_eager_and_graph(self) -> None:
        """Feature: Partial checkpoint loading across optimizer binding modes.

        Description: Restore checkpoints with no optimizer or one missing AdamW moment.
        Expectation: Existing moments restore after binding; missing moments remain zero
            in both eager and GraphCompiler. Scheduler restoration does not advance
            fresh optimizer counters, and graph logging does not claim a full restore.
        """
        for mode in ("eager", "dynamic"):
            for variant in ("absent", "partial"):
                with self.subTest(mode=mode, variant=variant), tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    source = self._trainer("eager", root / "source")
                    self._advance(source, 2, 1)
                    payload = {"model": source.model.state_dict(),
                               "extra_state": source.callback._collect_extra_state(source.state)}
                    if variant == "partial":
                        payload["optimizer"] = copy.deepcopy(source.optimizer.state_dict())
                        payload["optimizer"].pop("state.bias.exp_avg_sq")
                    save(payload, checkpoint_id=root / "partial", no_dist=True)
                    resumed = self._trainer(mode, root / "resumed", root / "partial",
                                            partial_load_mode="optimizer")
                    if mode != "eager":
                        self.assertTrue(all(not leaf.state for leaf in resumed.optimizer.chained_optimizers))
                        with self.assertLogs(_CALLBACK, level="INFO") as captured:
                            x, y = torch.ones(2, 5, 4), torch.zeros(2, 5, 4)
                            torch._dynamo.mark_dynamic(x, [0, 1])
                            torch._dynamo.mark_dynamic(y, [0, 1])
                            resumed.graph_compiler.compile(x=x, y=y)
                        messages = "\n".join(captured.output)
                        self.assertIn("Deferred optimizer restore hook finished", messages)
                        self.assertIn("configured restore_optimizer=True", messages)
                        self.assertNotIn("Partial loading is enabled", messages)
                        self.assertNotIn("Graph optimizer checkpoint load completed", messages)
                        self.assertNotIn("Graph optimizer checkpoint restored", messages)
                    restored = resumed.optimizer.state_dict()
                    for key in ("state.weight.momentum_buffer", "state.bias.exp_avg", "state.bias.exp_avg_sq"):
                        expected = (payload["optimizer"][key] if variant == "partial"
                                    and key in payload["optimizer"] else torch.zeros_like(restored[key]))
                        self._assert_same(restored[key], expected)
                    self.assertIsNone(resumed.callback._pending_optimizer_restore)
                    self.assertEqual(resumed.state.global_step, 2)
                    expected_step = 0 if variant == "absent" else 2
                    for group in resumed.optimizer.param_groups:
                        self.assertEqual(group["step"], expected_step)
                    self.assertEqual(
                        [group["lr"] for group in resumed.optimizer.param_groups],
                        [group["lr"] for group in source.optimizer.param_groups],
                    )
                    self._assert_same(resumed.lr_scheduler.state_dict(), source.lr_scheduler.state_dict())
                    self._advance(resumed, 3, 1)
                    self.assertEqual(resumed.state.global_step, 3)
                    for group in resumed.optimizer.param_groups:
                        self.assertEqual(group["step"], expected_step + 1)

    def test_sharded_resume_with_scheduler_and_accumulation(self) -> None:
        """Load the owner-local template once after graph binding and resume exact optimizer steps."""
        for mode in ("eager", "automatic"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                baseline = self._trainer(mode, root / "baseline", sharded=True)
                losses = self._advance(baseline, 4, 2)
                restored = self._trainer(mode, root / "resume", root / "baseline" / "global_step_2", sharded=True)
                actual = self._advance(restored, 4, 2)
                self._assert_same(actual, losses[4:])
                self._assert_same(restored.optimizer.state_dict(), baseline.optimizer.state_dict())
                self._assert_same(restored.lr_scheduler.state_dict(), baseline.lr_scheduler.state_dict())
                self._assert_same(restored.model.state_dict(), baseline.model.state_dict())

    def test_resume_matches_uninterrupted_for_eager_and_dynamic_graphs(self) -> None:
        """Feature: Muon continuation in eager and symbolic graph modes.

        Description: Save actual DCP files, resume twice with different first input
            shapes, and train using changing batch/sequence sizes and accumulation.
        Expectation: Losses, parameters, momentum, AdamW and extra state match exactly;
            each resumed graph compiles once and restores optimizer state only once.
        """
        for mode in ("eager", "dynamic", "marked"):
            for accumulation in (1, 2):
                with self.subTest(mode=mode, accumulation=accumulation), tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    torch.manual_seed(42)
                    random.seed(42)
                    baseline = self._trainer(mode, root / "baseline")
                    expected_losses = self._advance(baseline, 6, accumulation)
                    expected = copy.deepcopy({
                        "model": baseline.model.state_dict(), "optimizer": baseline.optimizer.state_dict(),
                        "extra": baseline.callback._collect_extra_state(baseline.state),
                    })
                    source = root / "baseline" / "global_step_2"
                    for start in (2, 4):
                        resumed = self._trainer(mode, root / f"resume_{start}", source)
                        if mode == "eager":
                            self.assertIsNone(resumed.callback._pending_optimizer_restore)
                            self.assertIsNone(resumed.optimizer.parameter_views)
                        else:
                            self.assertTrue(all(not leaf.state for leaf in resumed.optimizer.chained_optimizers))
                            patcher = patch.object(resumed.graph_compiler, "compile",
                                                   wraps=resumed.graph_compiler.compile)
                            patcher.start()
                            self.addCleanup(patcher.stop)
                        with patch.object(resumed.callback.checkpointer, "load",
                                          wraps=resumed.callback.checkpointer.load) as reads:
                            actual_losses = self._advance(resumed, 6, accumulation)
                        self.assertEqual(reads.call_count, 0 if mode == "eager" else 1)
                        if mode != "eager":
                            self.assertEqual(resumed.graph_compiler.compile.call_count, 1)
                        self._assert_same(actual_losses, expected_losses[start * accumulation:])
                        self._assert_same(resumed.model.state_dict(), expected["model"])
                        self._assert_same(resumed.optimizer.state_dict(), expected["optimizer"])
                        self._assert_same(resumed.callback._collect_extra_state(resumed.state), expected["extra"])
                        self.assertIsNone(resumed.callback._pending_optimizer_restore)
                        source = root / f"resume_{start}" / "global_step_4"
