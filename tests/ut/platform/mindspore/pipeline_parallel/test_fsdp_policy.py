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
"""CPU tests for the MindSpore pipeline microbatch policy."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.common.mark_utils import arg_mark
from tests.ut.platform.mindspore._ensure_mindspore_platform import ensure_mindspore_platform_default

# The platform must be selected before importing the backend-bound stage.
pytest.importorskip("mindspore")
ensure_mindspore_platform_default()

# pylint: disable=wrong-import-position
from hyper_parallel.core.fully_shard.api import HSDPModule
from hyper_parallel.core.fully_shard.hsdp_utils import FSDPSchedulerState
from hyper_parallel.platform.mindspore.fully_shard.scheduler import MindSporeHSDPSchedulerV2
from hyper_parallel.core.pipeline_parallel.scheduler import MetaStep, MetaStepType, ScheduleInterleaved1F1B
from hyper_parallel.platform.mindspore.pipeline_parallel._fsdp import PIPELINE_FORWARD
from hyper_parallel.platform.mindspore.pipeline_parallel.stage import PipelineStageBase
# pylint: enable=wrong-import-position


def _unit(isolated=False):
    """Build an HSDP module with a device-free scheduler."""
    module = HSDPModule()
    scheduler = MagicMock(isolated_backward=isolated)
    scheduler.hsdp_state.comm_fusion = False
    module.hsdp_scheduler = scheduler
    return module


def _stage(reshard):
    root, layer, indexer = _unit(), _unit(), _unit(True)
    root.cells_and_names = lambda: [("", root), ("layer", layer), ("shared", layer), ("indexer", indexer)]
    stage = object.__new__(PipelineStageBase)
    stage.submodule = root
    stage.set_fsdp_microbatch_policy(reshard_after_forward=reshard)
    return stage, root.hsdp_scheduler, layer.hsdp_scheduler, indexer.hsdp_scheduler


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("reshard", [False, True])
def test_pipeline_fsdp_microbatch_boundaries(reshard: bool) -> None:
    """Only intermediate backwards reduce in hooks. A rebuilt schedule uses its new count."""
    stage, root, layer, indexer = _stage(reshard)
    policy = stage.fsdp_policy
    for count in (3, 1, 2):
        policy.prepare(count)
        for micro in range(count):
            policy.before_backward(micro)
            for unit in (root, layer):
                unit.set_requires_grad_sync.assert_called_with(micro < count - 1)
                unit.set_requires_all_reduce.assert_called_with(micro == count - 1)
            policy.after_backward(micro)
        policy.finish_reductions()
    assert layer.hsdp_state.reduce_pending_shards.call_count == 3
    assert layer.hsdp_state.reduce_skipped_replica_grads.call_count == 3
    assert root.wait_for_pending_reductions.call_count == 3
    assert layer.hsdp_state.shard.call_count == (3 if reshard else 0)
    root.hsdp_state.shard.assert_not_called()
    indexer.set_requires_grad_sync.assert_not_called()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("same_stage", [True, False])
def test_pipeline_fsdp_overlap_releases_only_after_join(same_stage: bool) -> None:
    """A shared chunk cannot be resharded while the other thread is using it."""
    stage, _, layer, _ = _stage(True)
    schedule = object.__new__(ScheduleInterleaved1F1B)
    schedule._stage_dict = {0: stage}
    policy = stage.fsdp_policy
    policy.prepare(4)
    step = MetaStep(None, MetaStepType.OVERLAP_B_F, None, sub_steps=(
        MetaStep(0, MetaStepType.BWD, 0), MetaStep(1, MetaStepType.FWD, 0 if same_stage else 1)))

    def _callback(*_):
        with policy.forward():
            assert PIPELINE_FORWARD.get()
            policy.after_backward(0)
            if same_stage:
                layer.hsdp_state.unshard.assert_called_once_with()
                layer.hsdp_state.shard.assert_not_called()
            raise RuntimeError("test callback")

    with pytest.raises(RuntimeError, match="test callback"):
        schedule._run_custom_step(step, _callback, None)
    assert not PIPELINE_FORWARD.get()
    assert not policy.shared
    layer.hsdp_state.shard.assert_called_once_with(shard_replicate=False)
    layer.set_reshard_after_forward.assert_called_with(True)
    layer.set_reshard_after_backward.assert_called_with(True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_pipeline_fsdp_policy_validation() -> None:
    """Reject malformed controls and incompatible schedules before running any microbatch."""
    stage, _, layer, _ = _stage(False)
    layer.hsdp_state.comm_fusion = True
    with pytest.raises(ValueError, match="comm_fusion"):
        stage.set_fsdp_microbatch_policy()
    with pytest.raises(ValueError, match="bool"):
        stage.set_fsdp_microbatch_policy(reshard_after_forward=1)
    stage.submodule = SimpleNamespace()
    with pytest.raises(ValueError, match="stage root"):
        stage.set_fsdp_microbatch_policy()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_pipeline_fsdp_real_forward_during_backward() -> None:
    """A true forward in the overlap window needs its own output hook for the next backward."""
    stage, _, layer, _ = _stage(True)
    layer.scheduler_state = FSDPSchedulerState.PRE_BACKWARD
    MindSporeHSDPSchedulerV2._forward_hook(layer, "cell", (), "replay")
    layer._register_backward_pre_hook.assert_not_called()
    with stage.fsdp_policy.forward():
        MindSporeHSDPSchedulerV2._forward_hook(layer, "cell", (), "real")
    layer._register_backward_pre_hook.assert_called_once_with("real")
