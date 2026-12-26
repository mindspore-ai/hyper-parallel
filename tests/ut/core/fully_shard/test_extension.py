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
from hyper_parallel.core.fully_shard.hsdp_utils import ShardedState
from hyper_parallel.core.fully_shard.param_group import HSDPParamGroup
from hyper_parallel.core.fully_shard.utils import FSDPMeshInfo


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
        cases = [(1, False, 0, False), (2, False, 0, False), (2, True, 0, False),
                 (2, True, 1, False), (2, True, 1, True)]
        for world_size, async_op, shard_dim, fused in cases:
            with self.subTest(world_size=world_size, async_op=async_op, shard_dim=shard_dim, fused=fused):
                param = object.__new__(HSDPParamV2)
                source = Mock()
                local, metadata = torch.tensor([1., 2.]), object()
                source.fsdp_pre_all_gather.return_value = (local, metadata)
                param.uses_fsdp_extension = True
                param.sharded_state = ShardedState.SHARDED
                full_shape = (2, world_size) if shard_dim else (2 * world_size,)
                shard_shape = (2, 1) if shard_dim else (2,)
                param._extension_gather_context = FSDPGatherContext(full_shape, shard_shape)
                param._orig_size = full_shape
                param.padded_sharded_param_size = shard_shape
                param.shard_world_size = world_size
                param.device = torch.device("cpu")
                param.mesh_info = object.__new__(FSDPMeshInfo)
                param.mesh_info.shard_process_group = Mock()
                param.mesh_info.shard_process_group.size.return_value = world_size
                param.mesh_info.shard_process_group.rank.return_value = 0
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
                    for rank, row in enumerate(output.view(world_size, -1)):
                        row.copy_(value + 10 * rank)
                    return work if kwargs["async_op"] else None

                def rebuild(output, returned_metadata, *, out, record=events.append, metadata=metadata,
                            dim=shard_dim, size=world_size):
                    record("post")
                    self.assertIs(returned_metadata, metadata)
                    self.assertIsNone(out)
                    # Only the extension can turn rank-major hook outputs into logical columns.
                    restored = output.view(size, 2).t() if dim else output
                    return extension_tensor(restored)

                source.fsdp_post_all_gather.side_effect = rebuild
                target = HSDPParamGroup([param], device=param.device) if fused else param
                with patch("hyper_parallel.core.fully_shard.hsdp_param.dist.all_gather_into_tensor",
                           side_effect=gather) as collective:
                    target.unshard(async_op=async_op)
                    if async_op:
                        target.unshard(async_op=async_op)
                    self.assertIs(param._extension_gather_input_ref, local)
                    self.assertEqual(collective.call_count, int(world_size > 1))
                    target.wait_for_unshard()
                self.assertEqual(events, ["wait", "post"] if async_op else ["post"])
                source.fsdp_pre_all_gather.assert_called_once_with(param._extension_gather_context)
                expected = torch.stack([local + 10 * rank for rank in range(world_size)])
                torch.testing.assert_close(param.unsharded_param, expected.t() if shard_dim else expected.flatten())
                self.assertIsNone(param._extension_gather_input_ref)
                self.assertIsNone(param._extension_gather_metadata)
                param.to_unsharded.assert_called_once()

    def test_single_rank_uses_current_extension_buffer(self) -> None:
        """Feature: Single-rank extension unshard.

        Description: Release the previous buffer and change payload size across phases.
        Expectation: Each unshard uses the current pre-hook buffer directly.
        """
        param = object.__new__(HSDPParamV2)
        param.shard_world_size = 1
        param.uses_fsdp_extension = True
        param.unsharded_param_buffers = []
        param.allgather_comm_ctx = AllGatherCommCtx()
        source = extension_tensor(torch.ones(2))
        param.sharded_param = SimpleNamespace(_local_tensor=source)
        for phase, size in (("forward", 2), ("backward", 4), ("forward", 2)):
            param._extension_gather_context = FSDPGatherContext((2,), (2,), phase)
            packed = torch.arange(size, dtype=torch.uint8)
            source.fsdp_pre_all_gather.return_value = (packed, None)
            param.unshard()
            self.assertIs(param.unsharded_param_buffers[0], packed)
            packed.untyped_storage().resize_(0)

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
