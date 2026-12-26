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
"""Numerical and scheduling tests for the balanced Chunk MoE benchmark."""

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from hyper_parallel.models.deepseek_v41.adapter.distributed import chunk_moe as cm
from hyper_parallel.models.deepseek_v41.adapter.distributed.megamoe import DeepseekV41MegaMoeExperts
from hyper_parallel.models.deepseek_v41.adapter.distributed.moe_engram_expert_parallel import (
    deepseek_v41_megamoe_compute_fn,
)


class _Kernels:
    """CPU equivalents of the mapping and SwiGLU kernels for tiny expert matrices."""

    @staticmethod
    def moe_token_permute_from_mapping_out(tokens: torch.Tensor, mapping: torch.Tensor, probs: torch.Tensor,
                                          packed: torch.Tensor, scores: torch.Tensor) -> None:
        """Scatter source slots into transport order."""
        packed.index_copy_(0, mapping.long(), tokens.repeat_interleave(probs.size(1), dim=0))
        scores.index_copy_(0, mapping.long(), probs.flatten())

    @staticmethod
    def moe_token_permute_grad(packed: torch.Tensor, mapping: torch.Tensor, tokens: int, top_k: int) -> torch.Tensor:
        """Restore slot order and sum over Top-K."""
        return packed.index_select(0, mapping).view(tokens, top_k, -1).sum(dim=1)

    @staticmethod
    def npu_swiglu(values: torch.Tensor, dim: int) -> torch.Tensor:
        """Match the GateUp layout."""
        gate, up = values.chunk(2, dim=dim)
        return F.silu(gate) * up

    @staticmethod
    def npu_swiglu_backward(grad: torch.Tensor, values: torch.Tensor, dim: int) -> torch.Tensor:
        """Use autograd to model the fused local backward."""
        with torch.enable_grad():
            source = values.detach().requires_grad_()
            return torch.autograd.grad(_Kernels.npu_swiglu(source, dim), source, grad)[0]


def _reference(tokens, scores, gate_up, down):
    """Direct expert lookup in original slot order, independent of the chunk permutation."""
    routes = torch.arange(scores.numel()) % len(gate_up)
    expanded = tokens.repeat_interleave(scores.size(1), dim=0).unsqueeze(1)
    act = _Kernels.npu_swiglu(torch.bmm(expanded, gate_up[routes]), -1)
    weighted = (act.float() * scores.float().reshape(-1, 1, 1)).to(tokens.dtype)
    return torch.bmm(weighted, down[routes]).view(tokens.size(0), scores.size(1), -1).sum(dim=1)


class TestChunkMoE(unittest.TestCase):
    """Test the exact slot layout, delayed transfers and ordinary first-order gradients."""

    def test_ep128_mapping(self) -> None:
        """Each piece belongs to one local expert and sends the same number of rows to each peer."""
        slots = 8192 * 13
        for local, pieces in ((1, 1), (1, 2), (1, 4), (1, 8), (2, 8), (4, 8)):
            with self.subTest(local=local, pieces=pieces):
                mapping = cm._slot_mapping(slots, 128, local, pieces, "cpu")
                index = torch.arange(slots, dtype=torch.int32)
                torch.testing.assert_close(mapping.sort().values, index)
                peer = mapping // (slots // pieces // 128) % 128
                expert = mapping // (slots // local)
                torch.testing.assert_close(peer * local + expert, (index % 128) * local + index // 128 % local)
        with self.assertRaisesRegex(ValueError, "equal rows"):
            cm._slot_mapping(slots - 1, 128, 2, 8, "cpu")

    def test_forward_backward_and_checkpoint_replay(self) -> None:
        """Reused staging, asynchronous reads and replay must preserve scores and all four gradients."""
        for local, pieces in ((1, 1), (1, 2), (1, 4), (1, 8), (2, 8), (4, 8)):
            with self.subTest(local=local, pieces=pieces):
                self._run_case(local, pieces)

    def _run_case(self, local, pieces):
        generator = torch.Generator().manual_seed(1282)
        inputs = [torch.randn(shape, generator=generator, requires_grad=True)
                  for shape in ((16, 5), (16, 3), (local, 5, 8), (local, 4, 5))]
        expected = _reference(*inputs)
        grad = torch.randn(expected.shape, generator=generator)
        expected_grads = torch.autograd.grad(expected, inputs, grad)
        staging = (cm._slot_mapping(48, 1, local, pieces, "cpu"), torch.empty(48, 5), torch.empty(48, 5))
        runtime = SimpleNamespace(group=object(), top_k=3, local_experts=local, pieces=pieces,
                                  npu=_Kernels, ops=_Kernels, buffers=Mock(return_value=staging))
        waits = []

        def exchange(target: torch.Tensor, source: torch.Tensor, *, group: object, async_op: bool) -> Mock:
            """Model the data dependency of an unfinished collective."""
            self.assertIs(group, runtime.group)
            self.assertTrue(async_op)
            # Reading the source only on wait catches premature writes into a reusable slice.
            work = Mock()
            work.wait.side_effect = lambda: target.copy_(source)
            waits.append(work)
            return work

        with patch.object(cm.dist, "all_to_all_single", side_effect=exchange):
            output = checkpoint(cm._ChunkExperts.apply, *inputs, runtime, use_reentrant=False)
            torch.testing.assert_close(output, expected)
            staging[1].fill_(float("nan"))
            staging[2].fill_(float("nan"))
            grads = torch.autograd.grad(output, inputs, grad)
        self.assertEqual(len(waits), 9 * pieces)
        for work in waits:
            work.wait.assert_called_once_with()
        for actual, reference in zip(grads, expected_grads):
            torch.testing.assert_close(actual, reference)

    def test_drain_on_failure(self) -> None:
        """A failed projection still joins the outstanding sends before another use."""
        work = Mock()
        with patch.object(cm.dist, "all_to_all_single", return_value=work):
            with self.assertRaisesRegex(RuntimeError, "projection"), cm._transfers(object()) as send:
                send(torch.empty(2), torch.ones(2))
                raise RuntimeError("projection")
        work.wait.assert_called_once_with()

    def test_bf16_rounding_and_score_precision(self) -> None:
        """Compare eight chunks with one full projection per expert and FP32 probability products."""
        generator = torch.Generator().manual_seed(1277)
        tokens, gate_up, down = [
            torch.randn(shape, generator=generator, dtype=torch.bfloat16, requires_grad=True)
            for shape in ((16, 8), (2, 8, 12), (2, 6, 8))
        ]
        staging = (cm._slot_mapping(32, 1, 2, 8, "cpu"), torch.empty(32, 8, dtype=torch.bfloat16),
                   torch.empty(32, 8, dtype=torch.bfloat16))
        runtime = SimpleNamespace(group=object(), top_k=2, local_experts=2, pieces=8, npu=_Kernels,
                                  ops=_Kernels, buffers=Mock(return_value=staging))

        def exchange(dst: torch.Tensor, src: torch.Tensor, **_kwargs: object) -> Mock:
            """Copy one local segment in source order."""
            dst.copy_(src)
            return Mock()

        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype), patch.object(cm.dist, "all_to_all_single", side_effect=exchange):
                scores = torch.rand(16, 2, generator=generator, dtype=dtype, requires_grad=True)
                inputs = (tokens, scores, gate_up, down)
                rows = []
                for expert in range(2):
                    act = _Kernels.npu_swiglu(tokens @ gate_up[expert], -1)
                    weighted = (act.float() * scores[:, expert, None].float()).bfloat16()
                    rows.append(weighted @ down[expert])
                expected = rows[0] + rows[1]
                actual = cm._ChunkExperts.apply(*inputs, runtime)
                torch.testing.assert_close(actual, expected)
                grad = torch.randn(expected.shape, generator=generator, dtype=tokens.dtype)
                for value, ref in zip(torch.autograd.grad(actual, inputs, grad),
                                      torch.autograd.grad(expected, inputs, grad)):
                    torch.testing.assert_close(value, ref)

    def test_factory_and_workspace_guards(self) -> None:
        """Reject learned destinations and incompatible replay before the first collective."""
        group = object()
        mesh = MagicMock()
        mesh.get_group.return_value = group
        mesh.__getitem__.return_value.size.return_value = 128
        limit = torch.finfo(torch.bfloat16).max
        source = SimpleNamespace(num_experts=256, hidden_dim=8192, intermediate_dim=3072, limit=limit,
                                 act_fn=nn.SiLU(), gate_up_proj=torch.empty(256, 6144, 8192, device="meta"),
                                 down_proj=torch.empty(256, 8192, 3072, device="meta"))
        source.training = True
        experts = DeepseekV41MegaMoeExperts(module=source, expert_2d=True, apply_probs_before_fc2=True)
        gate = Mock(num_experts=256, top_k=13)
        shared = nn.Identity()
        shared.limit = limit
        module = SimpleNamespace(experts=experts, gate=gate, shared_experts=shared, is_hash=False,
                                 forward=shared.forward)
        args = {"module": module, "mesh": None, "tp_mesh": None, "cp_mesh": None, "ep_mesh": mesh}
        for pieces, fixed, replay in ((8, False, False), (8, True, True), (True, True, False), (3, True, False)):
            with self.subTest(pieces=pieces, fixed=fixed, replay=replay), self.assertRaises(ValueError):
                deepseek_v41_megamoe_compute_fn(**args, chunk_moe_pieces=pieces, fix_router=fixed,
                                               selective_expert_recompute=replay)
        with (patch.object(cm.dist, "get_world_size", return_value=128),
              patch.object(cm, "_ascend_kernels", return_value=(_Kernels, _Kernels))):
            with self.assertRaisesRegex(ValueError, "divisible"):
                experts.configure(group, 13, chunk_moe_pieces=1)
            compute = deepseek_v41_megamoe_compute_fn(**args, chunk_moe_pieces=8, fix_router=True)
            other = cm.ChunkMoE(group, 13, 256, 8192, 3072, 8)
        self.addCleanup(experts.close_runtime)
        states = torch.ones(1, 2, 5)
        scores = torch.rand(1, 2, 13, requires_grad=True)
        gate.return_value = (None, scores, torch.zeros_like(scores, dtype=torch.long))
        with patch.object(experts, "forward", return_value=states) as forward:
            torch.testing.assert_close(compute(module, states), states + states)
            forward.assert_called_once_with(states, None, scores)
            gate.assert_called_once()
        with self.assertRaisesRegex(ValueError, "dynamic"):
            experts(states, torch.zeros(2, 13), scores)
        with self.assertRaisesRegex(ValueError, "NPU"):
            experts(states, None, scores)
        self.assertEqual(experts.runtime_group_key(), experts.runtime_group_key())
        runtime = experts._executor
        cm.ChunkMoE.share_workspace([runtime, other])
        self.assertIs(runtime.workspace, other.workspace)
        with patch.object(torch, "npu", create=True) as npu:
            npu.current_stream.return_value = 1
            tokens = torch.ones(1024, 2)
            self.assertIs(runtime.buffers(tokens), other.buffers(tokens))
            npu.current_stream.return_value = 2
            with self.assertRaisesRegex(RuntimeError, "stream"):
                runtime.buffers(tokens)
        experts.close_runtime()
        self.assertIsNone(runtime.workspace)
