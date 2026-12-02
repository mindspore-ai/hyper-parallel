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
"""Configuration and topology checks for standalone loss evaluation."""

from __future__ import annotations

__all__ = ["validate_eval_capabilities", "validate_run_config"]

from typing import Any

from hyper_parallel.trainer.config.tasks import EvaluationConfig


def _reject(condition: bool, message: str) -> None:
    """Raise ``ValueError`` when a validated condition does not hold."""
    if condition:
        raise ValueError(message)


def validate_run_config(config: Any) -> None:
    """Validate run-mode configuration before distributed initialization.

    This is a pure function over the resolved ``TrainerConfig``: it must not
    initialize a process group, build a model, or touch the filesystem.

    Args:
        config: Resolved Trainer configuration.

    Raises:
        ValueError: The configuration is invalid for its run mode.
    """
    run_mode = config.run_mode
    if run_mode not in ("train", "eval"):
        raise ValueError(f"run_mode must be train or eval; got {run_mode!r}")
    evaluation: EvaluationConfig = config.evaluation

    if run_mode == "train":
        _reject(
            config.optimizer is None,
            "run_mode='train' requires an 'optimizer' configuration section",
        )
        _reject(
            evaluation.mode == "generation",
            "evaluation.mode='generation' is not supported in a training run",
        )
        return

    # ---- standalone eval -------------------------------------------------
    if run_mode == "eval":
        if evaluation.mode == "generation":
            raise NotImplementedError(
                "evaluation.mode='generation' is reserved for the generation-based "
                "evaluator and is not implemented yet; configure mode='loss'"
            )
        if not evaluation.metrics:
            raise ValueError(
                "run_mode='eval' requires at least one entry in evaluation.metrics"
            )
        if config.dataset is None and evaluation.dataset is None:
            raise ValueError(
                "run_mode='eval' requires a 'dataset' section (or evaluation.dataset)"
            )
        if config.dataloader is None and evaluation.dataloader is None:
            raise ValueError(
                "run_mode='eval' requires a 'dataloader' section (or evaluation.dataloader)"
            )
        _reject(
            config.compile.enabled,
            "run_mode='eval' does not support compile.enabled; the evaluator runs "
            "in eager mode under torch.no_grad()",
        )
        _reject(
            getattr(config.activation_checkpoint, "mode", "off") not in (None, "off"),
            "run_mode='eval' does not enable activation checkpointing; there is no "
            "backward pass to recompute for",
        )
        _reject(
            getattr(getattr(config, "hyper_offload", None), "enable", False),
            "run_mode='eval' does not support hyper_offload; its schedule requires training backward passes",
        )
        availability = getattr(config, "high_availability", None)
        recovery = getattr(availability, "worker_recovery", None)
        _reject(
            getattr(recovery, "enable", False),
            "run_mode='eval' does not support high_availability.worker_recovery; recovery is training-only",
        )
        validate_eval_capabilities(getattr(config, "accelerator", None))
        # A finite Dataset split evaluated in full is a legal range: ``max_samples``
        # null means "the whole selected split". Only an unbounded source needs an
        # explicit cap, and that is decided from the resolved Dataset in
        # ``evaluate()`` where the Dataset type is known.
        return


def validate_eval_capabilities(mesh_context: Any) -> None:
    """Reject unsupported evaluation topologies, including on training Trainers.

    Check either configured parallel sizes before setup or the resolved mesh
    before evaluation, independently of the Trainer construction mode.

    Args:
        mesh_context: Resolved mesh context.

    Raises:
        NotImplementedError: The topology is not supported for this run mode.
    """
    unsupported = {
        "pp_size": getattr(mesh_context, "pp_size", 1),
        "tp_size": getattr(mesh_context, "tp_size", 1),
        "cp_size": getattr(mesh_context, "cp_size", 1),
        "ep_size": getattr(mesh_context, "ep_size", 1),
    }
    if getattr(mesh_context, "sequence_parallel", False):
        raise NotImplementedError("evaluation does not support sequence parallelism")
    enabled = {name: size for name, size in unsupported.items() if size is not None and size > 1}
    if enabled:
        raise NotImplementedError(
            "evaluation currently supports data parallelism "
            "and dense FSDP/HSDP; "
            f"got {enabled}. Loss statistics domains for TP/CP/EP/PP require "
            "their own numerical acceptance, and PP additionally needs a "
            "forward-only schedule (P2)"
        )
