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
"""Worker: verify graph ``PP + FSDP`` reuses the eager per-stage mesh groups.

The compiler's ``pp``/``fsdp`` groups must match ``MeshContext.pp_mesh`` and
``fsdp_non_moe_mesh['fsdp_shard']``, with parameters physically sharded over the
same shard group. Numerical parity lives in the dedicated numeric-parity tests.
"""

from __future__ import annotations

import math
from typing import Any, Set

from tests.torch.compile._graph_pp_st_helpers import (
    _build_trainer_config,
    _require_pipeline_example,
)
from hyper_parallel.trainer.callbacks import Callback, TrainerState
from hyper_parallel.trainer.text_trainer import TextTrainer

_STEPS = 3
_PP_SIZE = 2
_FSDP_SIZE = 2


def _registered_ranks(name: str) -> Set[int]:
    """Return the global ranks of the process group registered under ``name``."""
    from torch.distributed import get_process_group_ranks  # pylint: disable=import-outside-toplevel
    from torch.distributed.distributed_c10d import (  # pylint: disable=import-outside-toplevel
        _resolve_process_group,
    )

    return set(get_process_group_ranks(_resolve_process_group(name)))


def _check_reuses_eager_mesh(trainer) -> None:
    """Assert the graph mesh, plan and sharding equal the eager ``MeshContext``."""
    compiler = trainer.graph_compiler
    assert compiler is not None, "graph mode produced no GraphCompiler"
    pass_config = compiler.pass_config
    mesh = trainer.mesh
    assert pass_config.pp_enabled and pass_config.pp_degree == _PP_SIZE
    assert pass_config.fsdp_enabled and pass_config.fsdp_degree == _FSDP_SIZE
    assert pass_config.dp_mode == "fsdp"
    assert mesh.pp_size == _PP_SIZE and mesh.dp_shard_size == _FSDP_SIZE

    eager_pp_ranks = set(mesh.pp_mesh.rank_list)
    eager_fsdp_ranks = set(mesh.fsdp_non_moe_mesh["fsdp_shard"].rank_list)
    assert _registered_ranks("pp") == eager_pp_ranks, (
        f"graph 'pp' group {_registered_ranks('pp')} != eager pp_mesh {eager_pp_ranks}"
    )
    assert _registered_ranks("fsdp") == eager_fsdp_ranks, (
        f"graph 'fsdp' group {_registered_ranks('fsdp')} != eager shard {eager_fsdp_ranks}"
    )
    joint_graph = compiler._joint_graph  # pylint: disable=protected-access
    assert joint_graph is not None, "graph mode did not capture a joint graph"
    sharded = joint_graph.graph_module.fsdp_sharded_param_names
    assert sharded, "graph PP+FSDP did not physically shard any parameter"


class _MeshAlignmentProbe(Callback):
    """Record losses and verify eager-mesh reuse while ranks are still live."""

    def __init__(self, trainer) -> None:
        """Bind the probe to the trainer and start empty loss/fingerprint traces."""
        super().__init__(trainer)
        self.losses = []
        self.fingerprints = []

    def _param_fingerprint(self) -> float:
        """Return a cheap scalar fingerprint of the first parameter's storage."""
        parameter = next(iter(self.trainer.model.parameters()))
        local = parameter.to_local() if hasattr(parameter, "to_local") else parameter
        return float(local.detach().float().abs().sum().item())

    def on_step_end(
        self, state: TrainerState, loss: float, loss_dict: dict,
        grad_norm: float, **kwargs: Any,
    ) -> None:
        """Record each step loss/fingerprint and reject non-finite losses.

        Args:
            state: Current trainer state.
            loss: Scalar loss reported for this step.
            loss_dict: Named loss components for this step.
            grad_norm: Gradient norm reported for this step.
            **kwargs: Additional hook context.
        """
        del state, loss_dict, grad_norm, kwargs
        value = float(loss)
        assert math.isfinite(value), f"non-finite graph PP+FSDP loss: {value}"
        self.losses.append(value)
        self.fingerprints.append(self._param_fingerprint())

    def on_train_end(self, state: TrainerState, **kwargs: Any) -> None:
        """Check mesh/plan alignment and that the optimizer actually stepped.

        Args:
            state: Current trainer state.
            **kwargs: Additional hook context.
        """
        del state, kwargs
        import torch.distributed as dist  # pylint: disable=import-outside-toplevel

        gathered: list = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, list(self.losses))
        step_count = len(gathered[0])
        for rank, trajectory in enumerate(gathered):
            assert len(trajectory) == step_count, (
                f"rank {rank} recorded {len(trajectory)} losses, "
                f"rank 0 recorded {step_count}"
            )
            assert all(math.isfinite(value) for value in trajectory), (
                f"rank {rank} produced a non-finite loss: {trajectory}"
            )
        assert self.fingerprints[-1] != self.fingerprints[0], (
            f"graph PP+FSDP optimizer did not update parameters: {self.fingerprints}"
        )
        _check_reuses_eager_mesh(self.trainer)


def test_pp_fsdp_graph_reuses_eager_mesh() -> None:
    """Graph ``pp=2, fsdp=2`` must register the eager mesh groups and shard."""
    _require_pipeline_example()
    trainer = TextTrainer(
        _build_trainer_config(
            dp_shard_size=_FSDP_SIZE,
            steps=_STEPS,
            pp_size=_PP_SIZE,
            micro_batch_size=4,
        )
    )
    probe = _MeshAlignmentProbe(trainer.base)
    trainer.base._callbacks.append(probe)  # pylint: disable=protected-access
    trainer.train()
    assert trainer.base.state.global_step == _STEPS, (
        f"expected {_STEPS} steps, got {trainer.base.state.global_step}"
    )
    assert len(probe.losses) == _STEPS, (
        f"expected {_STEPS} recorded losses, got {len(probe.losses)}"
    )
