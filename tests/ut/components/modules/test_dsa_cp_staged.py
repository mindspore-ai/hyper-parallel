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
"""Order and first-order gradients of the staged DSA context-parallel path."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components import ops
from hyper_parallel.components.modules.attention.deepseek_sparse_attention import (
    DeepseekSparseAttention, cp_deepseek_sparse_attention as cp, cp_kl_overlap as joint,
)
from hyper_parallel.components.ops.impl.dsa import sparse_attention
from hyper_parallel.distributed.context_parallel import sequence_dispatch as routing


def _module(mode="greedy", **changes):
    """Build the first CP owner, whose local queries need no remote input."""
    config = SimpleNamespace(
        hidden_size=16, num_attention_heads=2, q_lora_rank=8, kv_lora_rank=8, qk_rope_head_dim=4,
        qk_nope_head_dim=4, v_head_dim=4, index_head_dim=8, index_n_heads=2, index_topk=1024,
        device="cpu", dtype=torch.float32, dsa_loss_coeff=0.25, dsa_dense_warm_up=False,
    )
    options = {"cp_comm_overlap": True, "cp_staged_overlap": True, "main_kv_comm": "all_to_all_v",
               "index_k_comm": "all_to_all_v", "indexer_load_balance": mode}
    options.update(changes)
    module = DeepseekSparseAttention(config=config, context={"cp_size": 2}, kv_cp_size=2, **options)
    module._cp_context = SimpleNamespace(size=2, rank=0, mesh=Mock())
    return module


def _index_bank(inputs):
    key = inputs.index_states[1]
    return SimpleNamespace(wait=lambda: key, wait_with_gradient=lambda: (key.detach(), key))


def _first_owner(module, inputs, events):
    """Supply local causal IDs and model a zero-gradient peer on the send-only rank."""
    ids = torch.arange(4, dtype=torch.int32).expand(4, -1).tril().masked_fill(
        torch.ones(4, 4, dtype=torch.bool).triu(1), -1)
    worker = SimpleNamespace(transfers=())
    pending = SimpleNamespace(wait=lambda: ids, consumed=False)

    def _reverse(out, _data, **kwargs):
        assert kwargs["async_op"]
        out.zero_()
        events.append("post")
        return SimpleNamespace(wait=lambda: events.append("wait"))

    def _record(fn, name):
        def _call(*args, **kwargs):
            events.append(name)
            return fn(*args, **kwargs)
        return _call

    with patch.object(module, "_launch_worker_inputs", return_value=worker), \
            patch.object(module, "_prepare_worker_queries", return_value=None), \
            patch.object(module, "_select_worker_queries", return_value=pending), \
            patch.object(module, "_owner_topk", return_value=ids.unsqueeze(1)), \
            patch.object(module, "_launch_index_bank", side_effect=_record(_index_bank, "index")), \
            patch.object(module, "_project_main", side_effect=_record(module._project_main, "expand")), \
            patch.object(module, "_absorb_query", side_effect=_record(module._absorb_query, "absorb")), \
            patch.object(module, "_launch_main_banks", side_effect=_record(module._launch_main_banks, "banks")), \
            patch.object(routing, "differentiable_all_to_all_single_async", side_effect=lambda x, *_: x[:0]), \
            patch.object(joint.dist, "all_to_all_single", side_effect=_reverse), \
            patch.object(joint, "_student_gradients", side_effect=_record(joint._student_gradients, "kl")), \
            patch.object(joint, "_absorption_backward", side_effect=_record(joint._absorption_backward, "bmm")):
        output = module(inputs, actual_seq_len=[8])[0]
        output.square().sum().backward()
    return [output.detach(), inputs.grad] + [p.grad for p in module.parameters()]


class TestStagedSparseAttention(unittest.TestCase):
    """Cover staged selection with and without redistribution of the worker queries."""

    def test_same_output_and_gradients(self) -> None:
        """Feature: Staged sparse CP gradients.

        Description: Run a causal owner with and without selection redistribution.
        Expectation: Forward and backward follow the intended order and match the original path.
        """
        for mode in ("greedy", "none"):
            with self.subTest(mode=mode):
                module = _module(mode)
                inputs = torch.randn(1, 4, 16)
                events = []
                staged = _first_owner(module, inputs.clone().requires_grad_(), events)
                module.zero_grad(set_to_none=True)
                module.cp_staged_overlap = False
                reference = _first_owner(module, inputs.clone().requires_grad_(), [])
                self.assertEqual(events[:4], ["index", "expand", "banks", "absorb"])
                self.assertEqual(events[4:9], ["post", "post", "kl", "wait", "wait"])
                self.assertEqual(events[9:], ["post", "bmm", "wait"] if mode == "greedy" else [])
                for actual, expected in zip(staged, reference):
                    self.assertIsNotNone(expected)
                    torch.testing.assert_close(actual, expected)

    def test_schedule_guards(self) -> None:
        """Feature: Staged scheduling constraints.

        Description: Vary layout options, training mode, checkpoint state and document boundaries.
        Expectation: Invalid settings raise and unsupported invocations keep the original schedule.
        """
        for options in ({"cp_staged_overlap": 1}, {"cp_comm_overlap": False}, {"index_k_comm": "all_gather"}):
            with self.assertRaisesRegex(ValueError, "cp_staged_overlap"):
                _module(**options)
        module = _module()
        metadata = module.preflight_attention(torch.randn(1, 4, 16), None, None, None, [8], {}, use_dense=False)
        self.assertTrue(module._can_stage(metadata, False))
        self.assertFalse(module._can_stage(metadata, True))
        with torch.no_grad():
            self.assertFalse(module._can_stage(metadata, False))
        checkpoint = Mock()
        checkpoint.get_resource.return_value = False
        with patch.object(cp, "get_recompute_state", return_value=checkpoint):
            self.assertFalse(module._can_stage(metadata, False))
        local = module.preflight_attention(torch.randn(1, 4, 16), None, None, None, [4, 8], {}, use_dense=False)
        self.assertFalse(module._can_stage(local, False))
        module.eval()
        self.assertFalse(module._can_stage(metadata, False))

    def test_forward_drains_outstanding_receipts(self) -> None:
        """Feature: Interrupted CP dispatch.

        Description: Drain a partial worker, Index K, main bank and TopK exchange.
        Expectation: Each outstanding request is waited on once.
        """
        transfer = Mock(consumed=False)
        index = Mock(waited=False)
        bank, topk = Mock(), Mock(consumed=False)
        pending = cp._PendingExchange(SimpleNamespace(transfers=(transfer,)), index,
                                     cp._PendingMainBanks((bank,), None), topk)
        pending.drain()
        for receipt in (transfer.work, index, bank, topk):
            receipt.wait.assert_called_once_with()

    def test_partial_main_submission_drains_first_bank(self) -> None:
        """Feature: Main KV and RoPE K submission.

        Description: Fail the second submission after posting the first one.
        Expectation: The first request is drained before propagation.
        """
        module = _module()
        first = Mock()
        plan = SimpleNamespace(main_route=object())
        meta = SimpleNamespace(batch_plan=SimpleNamespace(for_ratio=lambda _: plan))
        inputs = cp.SparseAttentionInputs((), (None,) * 4, meta, False)
        with patch.object(cp, "launch_differentiable_sequence_dispatch",
                          side_effect=(first, RuntimeError("second launch"))):
            with self.assertRaisesRegex(RuntimeError, "second launch"):
                module._launch_main_banks(inputs)
        first.wait.assert_called_once_with()

    def test_interrupted_forward_drains_index(self) -> None:
        """Feature: Early checkpoint stop.

        Description: Interrupt Q projection after submitting Index K.
        Expectation: The pending Index K exchange is consumed.
        """
        module = _module("none")
        index = Mock(waited=False)
        with patch.object(module, "_launch_index_bank", return_value=index), \
                patch.object(module, "_project_main", side_effect=RuntimeError("stop")):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                module(torch.randn(1, 4, 16), actual_seq_len=[8])
        index.wait.assert_called_once_with()

    def test_local_gradient_bypasses_exchange(self) -> None:
        """Feature: Local Index K gradients.

        Description: Dispatch a compact gradient for a wholly local route.
        Expectation: The result has independent storage and equal values.
        """
        route = SimpleNamespace(local_output_start=0, local_length=2, needs_exchange=False)
        gradient = torch.randn(2, 1, 3)
        pending = routing.launch_owner_gradient(gradient, route, None)
        result = pending.wait()
        self.assertNotEqual(gradient.data_ptr(), result.data_ptr())
        torch.testing.assert_close(gradient, result)

    def test_sfa_grad_adapter(self) -> None:
        """Feature: Absorbed sparse attention gradient adapter.

        Description: Check shapes and invoke the CANN adapter with a mock backward.
        Expectation: Padded output is rejected and the adapter returns both rotary gradients.
        """
        query = torch.randn(1, 4, 2, 4)
        key = torch.randn(1, 4, 1, 4)
        ends = torch.tensor([4], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "unpadded"):
            ops.deepseek_sparse_attention_absorbed_grad(
                query, key, query, key, ends, 1., ends, ends, key, ends, ends, query,
            )
        values = (query, key, query, key)
        with patch.object(sparse_attention, "_load_cann_absorbed"), \
                patch.object(sparse_attention, "_load_sparse_attention_grad"), \
                patch.object(sparse_attention, "_sparse_attention_backward", return_value=values):
            adapter = sparse_attention._load_cann_absorbed_grad()
            result = adapter(*values, ends, 1., ends, ends, query, ends, ends, query)
        torch.testing.assert_close(result, values)

    def test_overlap_drains_both_transfers_on_kl_failure(self) -> None:
        """Feature: Backward error handling.

        Description: Raise during KL after launching two inverse transfers.
        Expectation: Both pending requests complete before the exception escapes.
        """
        route = SimpleNamespace(local_output_start=1, local_length=2, input_splits=(1, 0), output_splits=(1, 0))
        events = []

        def _submit(*_args, **_kwargs):
            events.append("launch")
            return SimpleNamespace(wait=lambda: events.append("wait"))

        def _fail(*_args):
            events.append("kl")
            raise RuntimeError("KL failed")

        ctx = SimpleNamespace(saved_tensors=(torch.zeros(1, 3, 1, 2),) * 13, route=route, group=None,
                              kl_args=(None, None, 1., 1.))
        with patch.object(joint.dist, "all_to_all_single", side_effect=_submit), \
                patch.object(ops, "deepseek_sparse_attention_absorbed_grad", return_value=ctx.saved_tensors[:4]), \
                patch.object(joint, "_student_gradients", side_effect=_fail):
            with self.assertRaisesRegex(RuntimeError, "KL failed"):
                joint._AttentionWithReverseDispatch.backward(ctx, torch.ones(1), torch.ones(()))
        self.assertEqual(events, ["launch", "launch", "kl", "wait", "wait"])

    def test_reverse_index_key_drains_on_bmm_failure(self) -> None:
        """Feature: Index K error handling.

        Description: Raise during the Q absorption adjoint while Index dK is in flight.
        Expectation: The owner return is drained before the error propagates.
        """
        events = []
        pending = SimpleNamespace(wait=lambda: events.append("wait") or torch.ones(3, 1, 1, 2))
        ctx = SimpleNamespace(saved_tensors=(torch.zeros(1, 3, 1, 2),) * 15, group=None,
                              kl_args=(None, None, 1., 1.), index_route=object(), route=object())

        def _fail(*_args):
            events.append("bmm")
            raise RuntimeError("failed BMM")

        with patch.object(joint, "_start_inverse", return_value=(None, None)), \
                patch.object(ops, "deepseek_sparse_attention_absorbed_grad", return_value=ctx.saved_tensors[:4]), \
                patch.object(joint, "_student_gradients", return_value=ctx.saved_tensors[:3]), \
                patch.object(joint, "launch_owner_gradient", return_value=pending), \
                patch.object(joint, "_absorption_backward", side_effect=_fail):
            with self.assertRaisesRegex(RuntimeError, "failed BMM"):
                joint._AttentionWithReverseDispatch.backward(ctx, torch.ones(1), torch.ones(()))
        self.assertEqual(events, ["bmm", "wait"])
