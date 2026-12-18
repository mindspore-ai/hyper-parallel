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
"""Test the generic single-buffer FSDP hook contract without quantization."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.quantization.tensor.quantized_tensor import QuantizedTensor
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.core.fully_shard.extension import (
    FSDPGatherContext, fsdp_pre_all_gather, fsdp_post_all_gather, validate_fsdp_local_tensor_extension,
)
from hyper_parallel.core.fully_shard.hsdp_param import AllGatherCommCtx, HSDPParamV2
from hyper_parallel.core.fully_shard.hsdp_scheduler import HSDPSchedulerV2
from hyper_parallel.core.fully_shard.hsdp_utils import ShardedState


def extension_tensor(value: torch.Tensor) -> torch.Tensor:
    """Declare a generic extension on ordinary test storage, without quantization."""
    value._hp_fsdp_extension = True
    value.fsdp_pre_all_gather = Mock()
    value.fsdp_post_all_gather = Mock()
    return value


class TestFSDPExtension(unittest.TestCase):
    """Check hook boundaries and use the same collective for custom representations."""

    def test_pre_contract_and_opaque_metadata(self) -> None:
        """Accept one flat contiguous tensor and preserve opaque metadata."""
        source = Mock()
        context = FSDPGatherContext((4,), (2,))
        metadata = object()
        for buffer in (torch.ones(2), torch.empty(0)):
            source.fsdp_pre_all_gather.return_value = (buffer, metadata)
            result, returned_metadata = fsdp_pre_all_gather(source, context)
            self.assertIs(result, buffer)
            self.assertIs(returned_metadata, metadata)
        for result in ((None, metadata), torch.ones(2), ([], metadata), (torch.ones(2, 2), metadata),
                       (torch.ones(4)[::2], metadata)):
            source.fsdp_pre_all_gather.return_value = result
            with self.assertRaises(ValueError):
                fsdp_pre_all_gather(source, context)

    def test_post_preserves_existing_parameter_identity(self) -> None:
        """A post hook must return a Tensor and refresh an explicitly supplied out."""
        source = Mock()
        gathered, out, metadata = torch.ones(4), extension_tensor(torch.empty(4)), object()
        source.fsdp_post_all_gather.return_value = out
        self.assertIs(fsdp_post_all_gather(source, gathered, metadata, out=out), out)
        source.fsdp_post_all_gather.assert_called_once_with(gathered, metadata, out=out)
        for invalid in (None, out.clone()):
            source.fsdp_post_all_gather.return_value = invalid
            with self.assertRaises(ValueError):
                fsdp_post_all_gather(source, gathered, metadata, out=out)

    def test_gather_wait_and_rebuild(self) -> None:
        """Use one collective, retain the input until completion and skip redundant prefetch."""
        for world_size, async_op, shard_dim in ((1, False, 0), (2, False, 0), (2, True, 0)):
            with self.subTest(world_size=world_size, async_op=async_op, shard_dim=shard_dim):
                param = object.__new__(HSDPParamV2)
                source = Mock()
                local, metadata = torch.tensor([1., 2.]), object()
                source.fsdp_pre_all_gather.return_value = (local, metadata)
                param.uses_fsdp_extension = True
                param.sharded_state = ShardedState.SHARDED
                param._extension_gather_context = FSDPGatherContext((2 * world_size,), (2,))
                param._orig_size = (2 * world_size,)
                param.padded_sharded_param_size = (2,)
                param.shard_world_size = world_size
                param.device = torch.device("cpu")
                param.mesh_info = SimpleNamespace(shard_process_group=object())
                param.hsdp_placement = Shard(shard_dim)
                param.unsharded_param_buffers = []
                param.allgather_comm_ctx = AllGatherCommCtx()
                param.sharded_param = SimpleNamespace(requires_grad=True, _local_tensor=source)
                param.source_shard_info = None
                param.to_unsharded = Mock()
                events = []
                work = Mock()
                work.wait.side_effect = lambda record=events.append: record("wait")

                def gather(output, value, *, world_size=world_size, work=work, **kwargs):
                    output.copy_(value.repeat(world_size))
                    return work if kwargs["async_op"] else None

                def rebuild(output, returned_metadata, *, out, record=events.append, metadata=metadata):
                    record("post")
                    self.assertIs(returned_metadata, metadata)
                    self.assertIsNone(out)
                    return extension_tensor(output.view_as(output))

                source.fsdp_post_all_gather.side_effect = rebuild
                with patch("hyper_parallel.core.fully_shard.hsdp_param.dist.all_gather_into_tensor",
                           side_effect=gather) as collective:
                    param.unshard(async_op=async_op)
                    if async_op:
                        param.unshard(async_op=async_op)
                    self.assertIs(param._extension_gather_input_ref, local)
                    self.assertEqual(collective.call_count, int(world_size > 1))
                    param.wait_for_unshard()
                self.assertEqual(events, ["wait", "post"] if async_op else ["post"])
                torch.testing.assert_close(param.unsharded_param, local.repeat(world_size))
                self.assertIsNone(param._extension_gather_input_ref)
                self.assertIsNone(param._extension_gather_metadata)
                param.to_unsharded.assert_called_once()

    def test_single_rank_gather_can_change_payload_size(self) -> None:
        """Reallocate when backward requests both axes after a one-axis forward."""
        param = object.__new__(HSDPParamV2)
        param.uses_fsdp_extension = True
        param.shard_world_size = 1
        param.allgather_comm_ctx = AllGatherCommCtx()
        param._extension_gather_context = FSDPGatherContext((2,), (2,))
        source = Mock()
        param.sharded_param = SimpleNamespace(_local_tensor=source)
        forward = torch.tensor([1, 2], dtype=torch.uint8)
        backward = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
        param.unsharded_param_buffers = []
        source.fsdp_pre_all_gather.side_effect = [(forward, None), (backward, None)]

        param.unshard()
        torch.testing.assert_close(param.unsharded_param_buffers[0], forward)
        param.unshard()
        torch.testing.assert_close(param.unsharded_param_buffers[0], backward)

    def test_post_shape_matches_original_parameter(self) -> None:
        """The FSDP caller checks logical shape without knowing payload geometry."""
        param = object.__new__(HSDPParamV2)
        param.uses_fsdp_extension = True
        source = Mock()
        source.fsdp_post_all_gather.return_value = extension_tensor(torch.ones(3))
        param.sharded_param = SimpleNamespace(_local_tensor=source)
        param._extension_gather_metadata = None
        param.unsharded_param_buffers = [torch.ones(4)]
        param._orig_size = (4,)
        with self.assertRaisesRegex(ValueError, "shape differs"):
            param.init_unsharded_param()

    def test_extension_validation_and_cached_context(self) -> None:
        """Reject incomplete extensions and capture policy before prefetch starts."""
        ordinary = torch.ones(2)
        self.assertFalse(validate_fsdp_local_tensor_extension(ordinary))
        ordinary._hp_fsdp_extension = True
        with self.assertRaisesRegex(ValueError, "both pre/post"):
            validate_fsdp_local_tensor_extension(ordinary)
        self.assertTrue(validate_fsdp_local_tensor_extension(extension_tensor(ordinary)))
        param = object.__new__(HSDPParamV2)
        param._orig_size, param.padded_sharded_param_size = (4,), (2,)
        param.shard_world_size = 2
        param.set_all_gather_phase("backward", False)
        context = param._extension_gather_context
        self.assertEqual(context.phase, "backward")
        self.assertFalse(context.reshard_after_forward)

    def test_direction_policy_prepares_complete_phase(self) -> None:
        """Select both directions before retention or recomputation; no payload arithmetic."""
        names = ("row_data", "row_scale", "col_data", "col_scale")
        for forward in ("row", "col"):
            weight = SimpleNamespace(fsdp_payload_names=names, fsdp_forward_direction=forward)
            backward = "col" if forward == "row" else "row"
            for phase, reshard, replay, required in (
                    ("forward", True, False, forward), ("forward", True, True, forward),
                    ("forward", False, False, None), ("backward", True, False, backward),
                    ("backward", True, True, None), ("backward", True, None, None),
                    ("backward", False, False, None)):
                weight.fsdp_full_recompute = replay
                context = FSDPGatherContext((128, 64), (64, 64), phase, reshard)
                expected = names if required is None else tuple(name for name in names if name.startswith(required))
                self.assertEqual(QuantizedTensor.fsdp_gather_names(weight, context), expected)

class TestPrefetchNotification(unittest.TestCase):
    def test_notify_target_after_forward_submission_only(self):
        order = []
        target_state = Mock(module_name="target")
        target_state.prefetch.side_effect = lambda: order.append("submitted")
        notify = Mock(side_effect=lambda *args: order.append("notified"))
        target = SimpleNamespace(hsdp_state=target_state, reshard_after_forward=True,
                                 _module_prefetch_hook=lambda: notify)
        scheduler = SimpleNamespace(
            hsdp_state=Mock(module_name="source"), scheduler_state=None,
            scheduler_ctx=SimpleNamespace(root_bp_state=False), lazy_init=Mock(),
            mp_policy=SimpleNamespace(cast_forward_inputs=False), reshard_after_forward=True,
            forward_prefetch_cells=[SimpleNamespace(hsdp_scheduler=target)],
        )
        forward = HSDPSchedulerV2._hsdp_forward_pre_hook
        forward(scheduler, None, (), {})
        notify.assert_called_once_with(target_state, "forward")
        self.assertEqual(order, ["submitted", "notified"])
        notify.reset_mock()
        target_state.prefetch.side_effect = RuntimeError("submission failed")
        with self.assertRaisesRegex(RuntimeError, "submission failed"):
            forward(scheduler, None, (), {})
        notify.assert_not_called()
        target_state.prefetch.side_effect = None
        with patch("hyper_parallel.core.fully_shard.hsdp_scheduler.is_recomputing", return_value=True):
            forward(scheduler, None, (), {})
        notify.assert_not_called()
        del target._module_prefetch_hook
        forward(scheduler, None, (), {})
