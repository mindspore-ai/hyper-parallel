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
"""Stable planning graph schemas independent of dataclass reflection."""

import unittest
from dataclasses import dataclass

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyper_parallel.distributed.expert_parallel.moonep.routing.token_route_geometry import RoundGeometry, RouteGeometry


class TestGraphSchema(unittest.TestCase):
    """The graph ABI is an explicit ordered set of original tensor references."""

    def test_route_schema_identity_order_and_length(self) -> None:
        """An added business field cannot grow graph inputs or clone their storage."""
        tensors = tuple(torch.arange(index + 1) for index in range(11))
        route = RouteGeometry.from_graph_args(tensors)
        for actual, expected in zip(route.to_graph_args(), tensors):
            self.assertIs(actual, expected)
        self.assertEqual(len(route.to_graph_args()), 11)

        @dataclass(frozen=True)
        class ExtendedRoute(RouteGeometry):
            """Simulate a future non-graph business field."""

            diagnostic_label: str = 'outside-graph'

        self.assertEqual(len(ExtendedRoute(*tensors).to_graph_args()), 11)
        with self.assertRaises(ValueError):
            RouteGeometry.from_graph_args(tensors[:-1])
        with self.assertRaises(ValueError):
            RouteGeometry.from_graph_args(tensors + (torch.empty(0),))

    def test_round_schema_and_fx_have_no_new_operators(self) -> None:
        """Encode/decode are Python bindings, not device computations."""
        tensors = tuple(torch.arange(index + 1) for index in range(7))
        round_tables = RoundGeometry.from_graph_args(tensors)
        for actual, expected in zip(round_tables.to_graph_args(), tensors):
            self.assertIs(actual, expected)
        graph = make_fx(lambda *args: RoundGeometry.from_graph_args(args).to_graph_args())(*tensors)
        self.assertEqual([node.op for node in graph.graph.nodes], ['placeholder'] * 7 + ['output'])
        self.assertEqual(len(round_tables.to_graph_args()), 7)
        with self.assertRaises(ValueError):
            RoundGeometry.from_graph_args(tensors[:-1])
