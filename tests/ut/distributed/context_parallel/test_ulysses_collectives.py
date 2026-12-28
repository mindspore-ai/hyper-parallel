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
"""Layout and gradient checks for Ulysses send buffers."""

import unittest

import torch

from hyper_parallel.distributed.context_parallel.collectives import _prepare_ulysses_send


class TestUlyssesSend(unittest.TestCase):
    """Compare packing against a split and stack reference."""

    def test_strided_send_and_gradient(self):
        """The rank axis comes first even for interleaved projections and negative dims."""
        for dim in (0, 1, -2, -1):
            data = torch.randn(2, 4, 6, 16).transpose(1, 2)[..., 1::2].requires_grad_()
            send = _prepare_ulysses_send(data, dim, 2)
            reference = torch.stack(data.chunk(2, dim))
            self.assertTrue(send.is_contiguous())
            torch.testing.assert_close(send, reference)
            upstream = torch.randn_like(send)
            torch.testing.assert_close(torch.autograd.grad(send, data, upstream)[0],
                                       torch.autograd.grad(reference, data, upstream)[0])

    def test_zero_and_uneven_lengths(self):
        """An empty local sequence is valid, an uneven split is rejected."""
        empty = _prepare_ulysses_send(torch.empty(3, 0, 8), 1, 2)
        self.assertEqual(empty.shape, (2, 3, 0, 8))
        with self.assertRaisesRegex(ValueError, "divisible"):
            _prepare_ulysses_send(torch.empty(3, 2), 0, 2)
