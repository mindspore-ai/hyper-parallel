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
"""Skinny native token route preserves NF reduction semantics and references."""

import gc
import unittest
import weakref
from dataclasses import fields

import torch

from hyper_parallel.distributed.expert_parallel.moonep.routing.token_deduplication import (
    MegakernelTokenRoute,
    TokenDedup,
)


class TestNativeTokenRoute(unittest.TestCase):
    """Native keeps only its eleven consumer fields without a packet owner proxy."""

    def test_shared_reduction_and_owned_alias_survive_projection(self) -> None:
        """Partial sums and selection savings are unchanged for ragged/empty rows."""
        for dtype in (torch.float32, torch.bfloat16):
            for count in (0, 5):
                owned = torch.arange(max(1, count * 3), dtype=torch.int32)
                choices = owned[:count]
                old = TokenDedup.__new__(TokenDedup)
                object.__setattr__(old, 'width', 3)
                object.__setattr__(old, 'reduction_scales', torch.ones(4, 2))
                native = MegakernelTokenRoute(
                    forward_tokens=choices,
                    forward_send=(count,),
                    forward_recv=(count,),
                    backward_tokens=choices,
                    backward_send=(count,),
                    backward_recv=(count,),
                    source_choices=choices,
                    forward_source_members=owned,
                    backward_source_members=owned,
                    width=old.width,
                    reduction_scales=old.reduction_scales,
                )
                values = torch.randn(count, 3).to(dtype)
                lookup = torch.arange(count) % 4
                members = torch.empty(4, 2, dtype=torch.int32)
                expected = old.sum_rows(values, lookup, 4, members)
                torch.testing.assert_close(native.sum_rows(values, lookup, 4, members), expected, rtol=0, atol=0)
                old_reference, storage_reference = weakref.ref(old), weakref.ref(owned)
                del old, choices, owned
                gc.collect()
                self.assertIsNone(old_reference())
                self.assertIs(native.forward_source_members, storage_reference())
                self.assertEqual(native.saved_rows, 0)
                self.assertEqual(len(fields(native)), 11)
                self.assertNotIn('receive_lookup', native.__dict__)
