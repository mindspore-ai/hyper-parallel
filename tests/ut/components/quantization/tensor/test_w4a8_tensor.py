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
"""Verify the byte protocol of native MXFP4 shards before FSDP communication."""

import unittest

import torch

from hyper_parallel.components.quantization.quantizers.w4a8 import W4A8Quantizer
from hyper_parallel.components.quantization.tensor.w4a8_tensor import W4A8Tensor
from hyper_parallel.core.fully_shard.extension import FSDPGatherContext


class TestW4A8Tensor(unittest.TestCase):
    """Validate transport order independently of the post-gather implementation."""

    def test_pre_gather_preserves_scale_order_and_padding(self) -> None:
        """Check the wire bytes for both weight directions and a padded last expert."""
        for reshard, recompute in ((True, False), (True, True), (False, False)):
            for phase in ("forward", "backward"):
                if not reshard and phase == "backward":
                    continue
                with self.subTest(phase=phase, reshard=reshard, recompute=recompute):
                    context = FSDPGatherContext((3, 128, 192), (2, 128, 192), phase, reshard, 2)
                    self._check_packet(context, recompute)

    def _check_packet(self, context: FSDPGatherContext, recompute: bool) -> None:
        """Check the last shard's payload order and zero padding for the current gather phase."""
        # The second rank owns one expert and must send a second slot of zero padding.
        fields = {}
        expected = {}
        generator = torch.Generator(device=torch.empty(0).device).manual_seed(719)
        for direction, rows, cols in (("row", 128, 192), ("col", 192, 128)):
            packed = torch.randint(-128, 128, (1, rows, cols // 2), generator=generator, dtype=torch.int8)
            scales = torch.randint(112, 128, (1, rows, cols // 64, 2), generator=generator, dtype=torch.uint8)
            fields[f"{direction}_data"] = packed.transpose(1, 2)
            fields[f"{direction}_scale"] = scales.transpose(1, 2)
            expected[f"{direction}_data"] = packed.transpose(1, 2).contiguous().view(torch.uint8).flatten()
            expected[f"{direction}_scale"] = scales.flatten()
        shard = W4A8Tensor((1, 128, 192), torch.bfloat16, quantizer=W4A8Quantizer(), **fields)
        shard.fsdp_full_recompute = recompute
        packet, metadata = shard.fsdp_pre_all_gather(context)
        names = tuple(expected)
        if context.reshard_after_forward and context.phase == "forward":
            names = ("row_data", "row_scale")
        elif context.reshard_after_forward and not recompute:
            names = ("col_data", "col_scale")
        self.assertEqual(metadata[0], names)
        wire = [part for name in names for part in (expected[name], torch.zeros_like(expected[name]))]
        torch.testing.assert_close(packet, torch.cat(wire), rtol=0, atol=0)
