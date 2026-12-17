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
"""Single-pass integration into an existing AOTAutograd backend."""

import unittest

import torch
from torch._dynamo.backends.common import aot_autograd
from torch._functorch.aot_autograd import make_boxed_func
from torch._functorch.partitioners import default_partition

from hyper_parallel.auto_parallel.hyper_offload import HyperOffloadPass, OffloadConfig


class TestHyperOffloadPass(unittest.TestCase):
    """Preserve caller-owned compilation while adding static offload."""

    def tearDown(self):
        torch._dynamo.reset()

    def test_existing_partitioner_and_compilers_preserve_training(self):
        """Retain caller-owned partitioning and compilation while preserving training results."""
        partitions = []
        compiled_graphs = []

        def partition(joint, inputs, **kwargs):
            partitions.append(kwargs["num_fwd_outputs"])
            return default_partition(joint, inputs, **kwargs)

        def compiler(graph, inputs):
            del inputs
            compiled_graphs.append(graph)
            return make_boxed_func(graph.forward)

        offload_pass = HyperOffloadPass(
            OffloadConfig(max_resident_activation_mb=0), partition_fn=partition,
        )
        backend = aot_autograd(
            fw_compiler=compiler, bw_compiler=compiler, partition_fn=offload_pass,
        )

        def function(value):
            return value.sin().cos().sum()

        compiled = torch.compile(function, backend=backend, fullgraph=True, dynamic=False)
        self.assertEqual(partitions, [])
        self.assertEqual(offload_pass.plans, [])
        for _ in range(3):
            value = torch.randn(16, requires_grad=True)
            reference = value.detach().clone().requires_grad_()
            actual = compiled(value)
            expected = function(reference)
            actual.backward()
            expected.backward()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(value.grad, reference.grad)
        self.assertEqual(partitions, [1])
        self.assertEqual(len(compiled_graphs), 2)
        self.assertEqual(len(offload_pass.plans), 1)
        self.assertTrue(offload_pass.plans[0].selected)
        self.assertTrue(any(
            node.target == torch.ops.aten._to_copy.default
            for graph in compiled_graphs for node in graph.graph.nodes
        ))

    def test_invalid_partitioner_fails_at_construction(self):
        with self.assertRaisesRegex(ValueError, "partition_fn must be callable"):
            HyperOffloadPass(OffloadConfig(), partition_fn=None)
