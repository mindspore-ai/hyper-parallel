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
"""Shared config/state/assert helpers for the graph PP/FSDP parity ST workers."""

from __future__ import annotations

import importlib.util
import math
import sys
from typing import Any, Dict, List, Sequence

import torch
import torch.distributed as dist

# A broken NPU wheel must not make Gloo-only parity workers fail during
# Transformers import.
# pylint: disable=wrong-import-position
try:
    import torch_npu  # noqa: F401  # pylint: disable=unused-import
except ImportError:
    sys.modules["torch_npu"] = None

from hyper_parallel.trainer.config import TrainerConfig
from hyper_parallel.trainer.config.resolver import resolve_config

_VOCAB_SIZE = 128
_DIM = 32
_HIDDEN_DIM = 64
_NUM_LAYERS = 4
_SEQ_LEN = 16
_SEED = 42
_LR = 1.0e-3
_ATOL = 1.0e-5
_RTOL = 1.0e-5
_MODEL_MODULE = "hyper_parallel.compile.examples.pipeline_parallel.model"
_DATA_MODULE = "hyper_parallel.compile.examples.pipeline_parallel.data"


def _require_pipeline_example() -> None:
    """Skip cleanly when the source-only toy pipeline example is not installed."""
    for module_name in (_MODEL_MODULE, _DATA_MODULE):
        try:
            spec = importlib.util.find_spec(module_name)
        except (ImportError, ModuleNotFoundError):
            spec = None
        if spec is None or spec.origin is None:
            import pytest  # pylint: disable=import-outside-toplevel

            pytest.skip(f"{module_name} is not installed in this environment")


def _build_trainer_config(
    *, dp_shard_size: int, steps: int, pp_size: int = 1, micro_batch_size: int = 2
) -> TrainerConfig:
    """Build the graph-mode toy pipeline config for the parity workers."""
    config = {
        "model": {
            "_target_": f"{_MODEL_MODULE}.build_model",
            "vocab_size": _VOCAB_SIZE,
            "dim": _DIM,
            "hidden_dim": _HIDDEN_DIM,
            "num_layers": _NUM_LAYERS,
        },
        "optimizer": {
            "_target_": "hyper_parallel.components.optim.builders.AdamW",
            "adamw_config": {"lr": _LR, "adamw_weight_decay": 0.0},
        },
        "lr_scheduler": {
            "_target_": "hyper_parallel.components.optim.lr_scheduler.MultiLRScheduler",
            "lr_decay_style": "constant",
            "lr_config": {"lr": _LR, "lr_warmup_steps": 0},
        },
        "training": {
            "train_iters": steps,
            "global_batch_size": 8,
            "micro_batch_size": micro_batch_size,
            "backend": "nccl",
            "logging_steps": 1,
            "seed": _SEED,
        },
        "accelerator": {
            "tp_size": 1,
            "cp_size": 1,
            "ep_size": 1,
            "pp_size": pp_size,
        },
        "fsdp_config": {
            "dp_shard_size": dp_shard_size,
            "wrapper_class": ["Sequential"],
        },
        "compile": {"enabled": True, "use_joint_graph": True},
        "dataset": {
            "_target_": f"{_DATA_MODULE}.build_dataset",
            "vocab_size": _VOCAB_SIZE,
            "data_config": {"max_seq_len": _SEQ_LEN},
            "num_samples": 64,
            "seed": _SEED,
        },
        "dataloader": {
            "_target_": "hyper_parallel.data.batching.FixedBatchDataLoader",
            "sampler_type": "single",
            "collate_fn": {"_target_": f"{_DATA_MODULE}.build_collate_fn"},
            "get_batch": {
                "_target_": f"{_DATA_MODULE}.build_get_batch",
                "source_type": "offline",
            },
        },
        "checkpoint": {"save_ckpt": False},
    }
    if pp_size > 1:
        config["pipeline"] = {
            "schedule": "gpipe",
            "split_points": [_NUM_LAYERS // pp_size],
        }
    return resolve_config(config)


def _local_state(model, *, to_cpu: bool = True) -> Dict[str, torch.Tensor]:
    """Return each parameter's local storage as a float tensor."""
    state: Dict[str, torch.Tensor] = {}
    for name, parameter in model.named_parameters():
        local = parameter.to_local() if hasattr(parameter, "to_local") else parameter
        value = local.detach().float()
        state[name] = value.cpu().clone() if to_cpu else value.clone()
    return state


def _gather_full(model, group) -> Dict[str, torch.Tensor]:
    """All-gather dim-0 shards on-device within ``group`` into CPU full params."""
    world = dist.get_world_size(group)
    full: Dict[str, torch.Tensor] = {}
    for name, parameter in model.named_parameters():
        local = parameter.to_local() if hasattr(parameter, "to_local") else parameter
        shard = local.detach().float().contiguous()
        parts = [torch.empty_like(shard) for _ in range(world)]
        dist.all_gather(parts, shard, group=group)
        full[name] = torch.cat(parts, dim=0).cpu()
    return full


def _assert_states_close(
    actual: Dict[str, torch.Tensor], expected: Dict[str, torch.Tensor], context: str
) -> None:
    """Assert two ``{name: tensor}`` maps match elementwise."""
    if set(actual) != set(expected):
        missing = set(expected) - set(actual)
        extra = set(actual) - set(expected)
        raise AssertionError(
            f"{context}: parameter set mismatch (missing={missing}, extra={extra})"
        )
    for name, value in actual.items():
        reference = expected[name]
        if value.shape != reference.shape:
            raise AssertionError(
                f"{context}: parameter {name!r} shape "
                f"{tuple(value.shape)} != {tuple(reference.shape)}"
            )
        if not torch.allclose(value, reference, rtol=_RTOL, atol=_ATOL):
            max_err = float((value - reference).abs().max())
            raise AssertionError(
                f"{context}: parameter {name!r} diverges "
                f"(max_abs_err={max_err:.3e}, rtol={_RTOL}, atol={_ATOL})"
            )


def _assert_consistent_within_group(
    state: Dict[str, torch.Tensor], group, context: str
) -> None:
    """Assert every rank in ``group`` holds the same local state."""
    world = dist.get_world_size(group)
    gathered: List[Any] = [None] * world
    dist.all_gather_object(gathered, state, group=group)
    for position in range(1, world):
        _assert_states_close(
            gathered[position], gathered[0], f"{context} group_rank={position}"
        )


def _assert_distinct_inputs(fingerprints: Sequence[float], expected: int) -> None:
    """Guard that per-rank input batches differ and were actually recorded."""
    world = dist.get_world_size()
    gathered: List[Any] = [None] * world
    dist.all_gather_object(gathered, list(fingerprints))
    for position, trajectory in enumerate(gathered):
        if len(trajectory) != expected:
            raise AssertionError(
                f"rank {position} recorded {len(trajectory)} input fingerprints, "
                f"expected {expected}; on_micro_step_begin did not observe input_ids"
            )
    reference = gathered[0]
    if all(
        len(trajectory) == len(reference)
        and all(
            math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
            for a, b in zip(trajectory, reference)
        )
        for trajectory in gathered
    ):
        raise AssertionError(
            "per-rank input batches are identical; the DP sampler is not splitting "
            "data, so a missing gradient reduction would go undetected"
        )
