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
"""Numerical and scheduling contracts for pair-scheduled Chunk MoE."""

from types import SimpleNamespace
from typing import Optional
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from hyper_parallel.distributed.expert_parallel.chunk_moe import (
    _exchange_batched_expert_counts,
    ep_chunked_routed_forward,
)
from hyper_parallel.distributed.expert_parallel.collectives import (
    _ep_all_to_all_async_start,
    _ep_all_to_all_async_wait,
)
from hyper_parallel.distributed.expert_parallel.experts import (
    _get_global_expert_count,
    bind_local_expert_forward,
    ep_routed_forward,
)
from hyper_parallel.models.deepseek_v41.adapter.distributed import moe_engram_expert_parallel as ep_adapter
from hyper_parallel.models.deepseek_v41.adapter.distributed.moe_engram_expert_parallel import (
    deepseek_v41_ep_compute_fn,
)
from hyper_parallel.models.qwen3_moe.adapter.distributed import expert_parallel as qwen_adapter
from tests.common.mark_utils import arg_mark


class _Group:
    """Process-group metadata without distributed initialization."""

    def __init__(self, size: int = 1) -> None:
        """Set the mocked EP size."""
        self._size = size

    def size(self) -> int:
        """Return the mocked EP size."""
        return self._size


class _Experts(nn.Module):
    """Small packed SwiGLU expert holder for the generic EP implementation."""

    def __init__(self) -> None:
        """Create four deterministic packed experts."""
        super().__init__()
        self.num_experts = 4
        self.act_fn = nn.SiLU()
        self.gate_up_proj = nn.Parameter(torch.randn(4, 12, 8) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(4, 8, 6) * 0.1)


class TestChunkMoe(unittest.TestCase):
    """Compare chunk execution with the unchanged whole-batch EP primitive."""

    def setUp(self) -> None:
        """Build one module and deterministic routes shared by each case."""
        torch.manual_seed(20261203)
        self.module = SimpleNamespace(experts=_Experts())
        bind_local_expert_forward(self.module, 1)
        self.router_weight = nn.Parameter(torch.randn(4, 8) * 0.2)
        self.hidden = torch.randn(1, 7, 8, requires_grad=True)
        self.indices = torch.arange(14).reshape(7, 2) % 4

    def _router(self, module, hidden):
        """Return fixed top-k slots with differentiable learned weights."""
        del module
        logits = hidden.reshape(-1, 8) @ self.router_weight.t()
        weights = logits.softmax(-1).gather(1, self.indices)
        return self.indices, weights

    def _run(self, chunked: bool, **chunk_options):
        """Run either path with EP=1 collectives reduced to local copies."""
        with (
            patch("hyper_parallel.distributed.expert_parallel.experts.ep_all_to_all", side_effect=lambda x, *_: x),
            patch("hyper_parallel.distributed.expert_parallel.chunk_moe.ep_all_to_all",
                  side_effect=lambda x, *_: x),
            patch("hyper_parallel.distributed.expert_parallel.experts.ep_exchange_counts",
                  side_effect=lambda counts, _: counts),
            patch("hyper_parallel.distributed.expert_parallel.chunk_moe._exchange_batched_expert_counts",
                  side_effect=lambda counts, _: counts.unsqueeze(1)),
            patch("hyper_parallel.distributed.expert_parallel.experts.dist.get_rank", return_value=0),
            patch("hyper_parallel.distributed.expert_parallel.chunk_moe.dist.get_rank", return_value=0),
            patch("hyper_parallel.distributed.expert_parallel.chunk_moe.dist.get_backend", return_value="gloo"),
            patch("hyper_parallel.distributed.expert_parallel.chunk_moe.dist.all_reduce"),
        ):
            if chunked:
                return ep_chunked_routed_forward(
                    self.module, self.hidden, router_fn=self._router, ep_group=_Group(), **chunk_options,
                )
            return ep_routed_forward(self.module, self.hidden, router_fn=self._router, ep_group=_Group())

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_grouped_experts_config_supplies_global_count(self) -> None:
        """Feature: Grouped-expert configuration.
        Description: Read the global expert count from the canonical config object.
        Expectation: The configured count is returned without a module-level fallback.
        """
        module = SimpleNamespace(experts=SimpleNamespace(config=SimpleNamespace(num_experts=16)))
        self.assertEqual(_get_global_expert_count(module), 16)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_forward_backward_and_single_router_call(self) -> None:
        """Feature: Chunked EP forward and backward.
        Description: Compare fixed-count and fixed-size chunks with whole-batch execution.
        Expectation: Outputs and all gradients match, and routing runs only once.
        """
        for options in ({"num_chunks": 1}, {"num_chunks": 2}, {"num_chunks": 4},
                        {"num_chunks": 5}, {"chunk_size": 3},
                        {"num_chunks": 2, "recompute": True}, {"num_chunks": 4, "recompute": True}):
            with self.subTest(options=options):
                if options == {"chunk_size": 3}:
                    self.module.experts.capacity_factor = 1.0
                elif hasattr(self.module.experts, "capacity_factor"):
                    del self.module.experts.capacity_factor
                self.module.experts.zero_grad()
                self.router_weight.grad = None
                self.hidden.grad = None
                expected = self._run(chunked=False)
                expected.square().mean().backward()
                expected_grads = (
                    self.hidden.grad.clone(), self.router_weight.grad.clone(),
                    self.module.experts.gate_up_proj.grad.clone(), self.module.experts.down_proj.grad.clone(),
                )

                self.module.experts.zero_grad()
                self.router_weight.grad = None
                self.hidden.grad = None
                with (
                    patch.object(self.module.experts, "forward", wraps=self.module.experts.forward) as expert_call,
                    patch.object(self, "_router", wraps=self._router) as router_call,
                ):
                    actual = self._run(chunked=True, **options)
                self.assertEqual(router_call.call_count, 1)
                self.assertEqual(expert_call.call_count, options.get("num_chunks", 3))
                with (
                    patch("hyper_parallel.distributed.expert_parallel.chunk_moe.ep_all_to_all",
                          side_effect=lambda x, *_: x),
                    patch("hyper_parallel.distributed.expert_parallel.chunk_moe.dist.get_backend",
                          return_value="gloo"),
                ):
                    actual.square().mean().backward()
                actual_grads = (
                    self.hidden.grad, self.router_weight.grad,
                    self.module.experts.gate_up_proj.grad, self.module.experts.down_proj.grad,
                )
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
                for actual_grad, expected_grad in zip(actual_grads, expected_grads):
                    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-5)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_batched_receive_counts_restore_chunk_major_order(self) -> None:
        """Feature: Batched expert-count exchange.
        Description: Restore source-major gathered counts for each token chunk.
        Expectation: Per-chunk receive counts retain chunk-major order.
        """
        received = torch.arange(8, dtype=torch.int64)

        def gather(output: torch.Tensor, _inputs: torch.Tensor, group: _Group) -> None:
            """Provide two source ranks' flattened counts in one buffer."""
            del group
            output.copy_(received)

        with patch("hyper_parallel.distributed.expert_parallel.chunk_moe.dist.all_gather_into_tensor",
                   side_effect=gather):
            actual = _exchange_batched_expert_counts(torch.zeros(2, 2, dtype=torch.int64), _Group(2))
        expected = received.reshape(2, 2, 2).permute(1, 0, 2)
        torch.testing.assert_close(actual, expected)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_pipeline_prefetches_across_pair_boundary(self) -> None:
        """Feature: Continuous chunk scheduling.
        Description: Trace four chunks across two adjacent pairs.
        Expectation: Chunk two is prefetched before chunk one's expert computation.
        """
        events = []

        def exchange(tensor: torch.Tensor, *_: object) -> torch.Tensor:
            """Record every state/index dispatch and output combine launch."""
            events.append("a2a")
            return tensor

        original_forward = self.module.experts.forward

        def experts_forward(*args: object) -> torch.Tensor:
            """Record the expert compute boundary between async launches."""
            events.append("experts")
            return original_forward(*args)

        with (
            patch("hyper_parallel.distributed.expert_parallel.chunk_moe.ep_all_to_all", side_effect=exchange),
            patch("hyper_parallel.distributed.expert_parallel.chunk_moe._exchange_batched_expert_counts",
                  side_effect=lambda counts, _: counts.unsqueeze(1)),
            patch("hyper_parallel.distributed.expert_parallel.chunk_moe.dist.get_rank", return_value=0),
            patch("hyper_parallel.distributed.expert_parallel.chunk_moe.dist.get_backend", return_value="gloo"),
            patch("hyper_parallel.distributed.expert_parallel.experts.dist.get_rank", return_value=0),
            patch("hyper_parallel.distributed.expert_parallel.chunk_moe.dist.all_reduce"),
            patch.object(self.module.experts, "forward", side_effect=experts_forward),
        ):
            ep_chunked_routed_forward(
                self.module, self.hidden, router_fn=self._router, ep_group=_Group(), num_chunks=4,
            )
        self.assertEqual(
            events[:7], ["a2a", "a2a", "experts", "a2a", "a2a", "experts", "a2a"],
        )

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_async_exchange_waits_before_returning_gradient(self) -> None:
        """Feature: Asynchronous ragged EP exchange.
        Description: Complete a forward exchange and its inverse in backward.
        Expectation: Output and gradient are ready when their consumers receive them.
        """
        states = torch.arange(12, dtype=torch.float32).reshape(4, 3).t().requires_grad_()
        work = Mock()

        def exchange(output: torch.Tensor, inputs: torch.Tensor, group: _Group, async_op: bool = False,
                     **kwargs: object) -> Optional[Mock]:
            """Complete the mocked exchange and expose a forward work handle."""
            del group, kwargs
            output.copy_(inputs)
            return work if async_op else None

        with patch("hyper_parallel.distributed.expert_parallel.collectives.dist.all_to_all_single",
                   side_effect=exchange) as all_to_all:
            work_handle, output, send_buffer = _ep_all_to_all_async_start(states, [2, 1], [1, 2], _Group(2))
            self.assertTrue(send_buffer.is_contiguous())
            actual = _ep_all_to_all_async_wait(
                work_handle, states, output, [2, 1], [1, 2], _Group(2),
            )
            actual.sum().backward()
        torch.testing.assert_close(actual, states)
        torch.testing.assert_close(states.grad, torch.ones_like(states))
        self.assertEqual(work.wait.call_count, 2)
        self.assertTrue(all_to_all.call_args_list[0].kwargs["async_op"])
        self.assertTrue(all_to_all.call_args_list[1].kwargs["async_op"])

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_invalid_chunk_options(self) -> None:
        """Feature: Chunk configuration validation.
        Description: Supply ambiguous, negative, non-integer, and boolean options.
        Expectation: Every invalid configuration raises ValueError.
        """
        cases = ({"num_chunks": 2, "chunk_size": 3}, {"num_chunks": -1},
                 {"chunk_size": -1}, {"num_chunks": 1.5}, {"chunk_size": True})
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                ep_chunked_routed_forward(
                    self.module, self.hidden, router_fn=self._router, ep_group=_Group(), **options,
                )
        with self.assertRaises(ValueError):
            ep_chunked_routed_forward(
                self.module, self.hidden, router_fn=self._router, ep_group=_Group(), recompute=1,
            )


class TestDeepseekV41ChunkMoeAdapter(unittest.TestCase):
    """Check the V4.1 adapter's Chunk-MoE configuration handoff."""

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_chunk_options_select_pair_scheduled_ep(self) -> None:
        """Feature: V4.1 Chunk-MoE adapter.
        Description: Enable two-chunk execution through the model compute factory.
        Expectation: Generic chunked EP is selected and shared experts are retained.
        """
        experts = SimpleNamespace(limit=10.0)
        module = SimpleNamespace(
            is_hash=False, gate=Mock(), experts=experts,
            shared_experts=lambda value: value + 1,
            forward=lambda hidden_states, input_ids=None: hidden_states,
        )
        mesh = Mock()
        mesh.get_group.return_value = "ep-group"
        mesh.__getitem__ = Mock(return_value=SimpleNamespace(size=lambda: 2))
        values = torch.randn(3, 4)
        with (
            patch.object(ep_adapter, "bind_local_expert_forward") as bind,
            patch.object(ep_adapter, "ep_routed_forward") as standard_route,
            patch.object(ep_adapter, "ep_chunked_routed_forward", return_value=values * 2) as chunk_route,
        ):
            compute = deepseek_v41_ep_compute_fn(
                module=module, mesh=None, tp_mesh=None, cp_mesh=None, ep_mesh=mesh,
                use_grouped_gemm=True, moe_num_chunks=2, chunk_moe_recompute=True,
            )
            result = compute(module, values)
        torch.testing.assert_close(result, values * 3 + 1)
        standard_route.assert_not_called()
        bind.assert_called_once_with(module, 2, use_grouped_gemm=True, apply_gate=None)
        self.assertEqual(chunk_route.call_args.kwargs["num_chunks"], 2)
        self.assertEqual(chunk_route.call_args.kwargs["chunk_size"], 0)
        self.assertTrue(chunk_route.call_args.kwargs["recompute"])


class TestQwenChunkMoeAdapter(unittest.TestCase):
    """Check the Qwen adapter's Chunk-MoE configuration handoff."""

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level0",
        card_mark="onecard", essential_mark="essential",
    )
    def test_chunk_options_reach_generic_builder(self) -> None:
        """Feature: Qwen Chunk-MoE adapter.
        Description: Enable four-chunk execution through the Qwen compute factory.
        Expectation: Generic builder receives the chunk count and recompute flag.
        """
        with patch.object(qwen_adapter, "build_ep_compute") as builder:
            qwen_adapter.qwen3moe_ep_compute_fn(
                module=nn.Module(), mesh=None, tp_mesh=None, cp_mesh=None, ep_mesh=object(),
                moe_num_chunks=4, chunk_moe_recompute=True,
            )
        self.assertEqual(builder.call_args.kwargs["num_chunks"], 4)
        self.assertEqual(builder.call_args.kwargs["chunk_size"], 0)
        self.assertIs(builder.call_args.kwargs["recompute"], True)


if __name__ == "__main__":
    unittest.main()
