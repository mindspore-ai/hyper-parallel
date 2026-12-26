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
"""Row ownership, padding and gradient restoration."""

import unittest
from unittest.mock import Mock, patch

import torch

from hyper_parallel.core.fully_shard.embedding import ActiveRowsReduce, active_rows_layout
from hyper_parallel.core.fully_shard.hsdp_param import ParameterHookMigrator


class TestEmbeddingRows(unittest.TestCase):
    """Simulate two owners with different numbers of active rows."""

    def test_repeated_rows_and_padding(self):
        group = Mock()
        group.size.return_value = 2
        group.rank.return_value = 1

        def collect(output, inputs, **kwargs):
            self.assertIs(kwargs["group"], group)
            output.copy_(torch.cat([torch.tensor([0, 1, 1, 2]), inputs]))

        with patch("torch.distributed.all_gather_into_tensor", side_effect=collect):
            rows, absolute = active_rows_layout(torch.tensor([7, 7]), 4, group, 4)
        self.assertEqual(absolute.tolist(), [0, 1, 2, 7, 4, 5])
        self.assertEqual(rows.tolist(), [3, 0, 1])
        gradient = torch.arange(16).reshape(8, 2).float()
        gradient[4:7] = 0
        handle = Mock()

        def reduce(output, inputs, **kwargs):
            self.assertTrue(kwargs["async_op"])
            handle.wait.side_effect = lambda: output.copy_(inputs.chunk(2)[1] * 2)
            return handle

        with patch("torch.distributed.reduce_scatter_tensor", side_effect=reduce):
            result = ActiveRowsReduce(gradient, (rows, absolute), 0.5, torch.distributed.ReduceOp.SUM, group)
            result.wait()
        handle.wait.assert_called_once()
        torch.testing.assert_close(result.output, gradient[4:])

    def test_fast_hooks_fallback_migrates_once(self):
        migrator = ParameterHookMigrator()
        param = torch.ones(2, requires_grad=True)
        seen = []
        handle = param.register_hook(lambda grad: seen.append(True) or grad)
        migrator._save_backward_hooks(param)  # pylint: disable=W0212
        migrator._save_backward_hooks(param)  # pylint: disable=W0212
        self.assertEqual(len(migrator._orig_param_hooks), 1)
        target = torch.ones(1, requires_grad=True)
        migrator._migrate_backward_hooks(target)  # pylint: disable=W0212
        target.sum().backward()
        handle.remove()
        self.assertEqual(seen, [True])
