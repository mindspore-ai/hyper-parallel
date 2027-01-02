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
"""Distributed training checks for the YAML-driven toy models."""

import math
from pathlib import Path
from typing import Any

import torch

from hyper_parallel.compile.pass_config import build_pass_config_from_trainer_config
from hyper_parallel.models.pipeline import resolve_pipeline_layers_fqn
from hyper_parallel.trainer.callbacks import Callback, TrainerState
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.runtime.device import get_device_type
from hyper_parallel.trainer.text_trainer import TextTrainer

_STEPS = 5


class _TrainingProbe(Callback):
    """Check training metrics and a local weight update on every rank."""

    def on_train_begin(self, state: TrainerState, **kwargs: Any) -> None:
        """Track local block matrices without copying the vocabulary tables.

        Args:
            state: Current trainer state.
            **kwargs: Additional callback context.
        """
        del state, kwargs
        self.steps = 0
        # Each virtual stage owns one block. Graph PP keeps the other ranks'
        # blocks on the module, but only local stages update their weights.
        mesh = self.trainer.mesh
        self.weights = {
            name: param for name, param in self.trainer.model.named_parameters()
            if name.startswith("layers.") and param.ndim == 2
            and int(name.split(".")[1]) % mesh.pp_size == mesh.pp_rank
        }
        self.initial = {name: self._local_weight(param).clone() for name, param in self.weights.items()}
        assert self.initial, "No local block weights found"

    @staticmethod
    def _local_weight(weight: torch.Tensor) -> torch.Tensor:
        """Read only the rank-local shard."""
        return (weight.to_local() if hasattr(weight, "to_local") else weight).detach()

    def on_step_end(self, state: TrainerState, loss: float, grad_norm: float, **kwargs: Any) -> None:
        """Reject non-finite metrics before a later step can mask them.

        Args:
            state: Current trainer state.
            loss: Training loss for the completed step.
            grad_norm: Gradient norm for the completed step.
            **kwargs: Additional callback context.
        """
        del kwargs
        self.steps += 1
        assert math.isfinite(loss), f"Step {state.global_step} has invalid loss {loss}"
        assert math.isfinite(grad_norm), f"Step {state.global_step} has invalid gradient norm {grad_norm}"

    def on_train_end(self, state: TrainerState, **kwargs: Any) -> None:
        """Verify the optimizer updated this rank's weights.

        Args:
            state: Current trainer state.
            **kwargs: Additional callback context.
        """
        del kwargs
        assert self.steps == state.global_step == _STEPS
        for name, param in self.weights.items():
            weight = self._local_weight(param)
            assert torch.isfinite(weight).all(), f"Non-finite weight in {name}"
            assert not torch.equal(weight, self.initial[name]), f"{name} stayed unchanged during training"


def _train(name: str, *overrides: str) -> None:
    """Run a short training job using the fixture's model, data and parallel settings."""
    # Exercise synchronous FSDP on Gloo. Accelerator runs retain the default overlap settings.
    if name == "fsdp" and get_device_type() == "cpu":
        overrides += ("--compile.fsdp_allgather_prefetch=false", "--compile.fsdp_overlap_grad_reduce=false")
    config = load_training_config(
        Path(__file__).parent / "models" / f"{name}.yaml", [f"--training.train_iters={_STEPS}", *overrides]
    )
    assert config.compile.enabled and config.compile.use_joint_graph
    passes = build_pass_config_from_trainer_config(config)
    if name == "pipeline":
        assert passes.pp_enabled and not passes.fsdp_enabled
        assert passes.pp_split_points == [1, 2, 3]
        assert passes.pp_degree == 2 and passes.pp_chunks == 2
        assert passes.pp_schedule == "interleaved_1f1b"
    else:
        assert passes.fsdp_enabled and passes.ac_mode == "full"
    trainer = TextTrainer(config)
    if name == "pipeline":
        assert resolve_pipeline_layers_fqn(trainer.base.model) == "layers"
    probe = _TrainingProbe(trainer.base)
    trainer.base._callbacks.append(probe)  # pylint: disable=protected-access
    trainer.train()
    assert trainer.base.state.global_step == _STEPS


def test_pipeline_parallel() -> None:
    """Exercise four interleaved stages on two ranks."""
    _train("pipeline")


def test_simple_model_fsdp2() -> None:
    """Keep the two-rank regression small enough for CPU runs."""
    _train(
        "fsdp",
        "--fsdp_config.dp_shard_size=2",
        "--training.global_batch_size=2",
        "--model.vocab_size=512",
        "--dataset.vocab_size=512",
    )


def test_simple_model_fsdp8() -> None:
    """Run the full eight-rank configuration."""
    _train("fsdp")
