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
"""Dispatch, cache ownership and LM-head gradient tests."""

import unittest
from unittest.mock import patch

import torch

from hyper_parallel.components.losses import ChunkedCausalLMLoss
from hyper_parallel.components.modules.common.causal_lm_head import CausalLMHeadModule
from hyper_parallel.components.ops import (
    CCEConfig,
    chunked_cross_entropy,
    ops,
    projection_cache,
)
from hyper_parallel.components.ops.chunk_loss import projection_options
from hyper_parallel.components.ops.impl.chunked_cross_entropy import _load_ascendc
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import precision_cases


class TestChunkedCrossEntropy(unittest.TestCase):
    """Validate default dispatch, memory policy and the module boundary on CPU."""

    def setUp(self) -> None:
        """Isolate the process-wide operator configuration for each test."""
        self.addCleanup(ops.set_backends, ops.get_backends(), cce=ops.get_cce_config())
        ops.set_backends({})

    def test_native_precision(self) -> None:
        """Feature: Chunked cross entropy
        Description: Check the loss, hidden gradient and weight gradient against an independent formula.
        Expectation: Loss, dX and dW agree with the reference.
        """
        for case in precision_cases("chunked_cross_entropy", torch.float32):
            with self.subTest(case=case.name):
                check_case(case)

    def test_projection_scope(self) -> None:
        """Feature: Chunked cross entropy
        Description: Nested contexts restore per-graph allowances on success and failure.
        Expectation: Exiting the inner context restores the previous policy.
        """
        with projection_cache(cache_bytes=1025, max_live_graphs=3):
            self.assertEqual(projection_options(), (341, False))
            with self.assertRaisesRegex(RuntimeError, "replay"), projection_cache(store_logits=True):
                self.assertEqual(projection_options(), (0, True))
                raise RuntimeError("replay")
            self.assertEqual(projection_options(), (341, False))
        self.assertEqual(projection_options(), (0, False))
        for kwargs in (
            {"cache_bytes": -1}, {"cache_bytes": True}, {"max_live_graphs": 0},
            {"cache_bytes": 1, "store_logits": True}, {"store_logits": 1},
        ):
            with (
                self.subTest(options=kwargs),
                self.assertRaises((TypeError, ValueError)),
                projection_cache(**kwargs),
            ):
                self.fail("Invalid policy was accepted")

    def test_policy_snapshot(self) -> None:
        """Feature: Chunked cross entropy
        Description: Switch configuration without leaking cache allowances or backend state.
        Expectation: The selector keeps the previous configuration after an invalid update.
        """
        policy = CCEConfig(cache="256MiB")
        ops.set_backends({"chunked_cross_entropy": "ascendc"}, cce=policy)
        with self.assertRaisesRegex(ValueError, "ascendc"):
            ops.set_backends({}, cce=policy)
        self.assertEqual(ops.get_cce_config(), policy)
        with patch("hyper_parallel.components.ops.impl.chunked_cross_entropy.require_package") as package:
            call = _load_ascendc()
            package.assert_called_once_with("ascendc_cce")
            tensor = torch.ones(1, 1, 1, dtype=torch.bfloat16)
            inputs = (tensor, torch.zeros(1, 1, dtype=torch.long), tensor[0])
            with projection_cache():
                call(*inputs)
                self.assertEqual(package.return_value.cut_cross_entropy.call_args.kwargs["cache_bytes"], 0)
            call(*inputs)
            options = package.return_value.cut_cross_entropy.call_args.kwargs
            self.assertEqual(options, {"cache_bytes": 256 * 2**20, "store_logits": False, "ignore_index": -100})
        ops.set_backends({})
        self.assertEqual(ops.get_cce_config(), CCEConfig())
        for name in ("extended_grid", "recompute_grid", "optimize_gemm", "stage_weights"):
            with self.subTest(name=name), self.assertRaisesRegex(TypeError, name):
                CCEConfig(**{name: "false"})

    def test_projection_units(self) -> None:
        """Feature: Chunked cross entropy
        Description: Accept explicit sizes and storage modes, rejecting ambiguous values and overflow.
        Expectation: Each valid allowance maps to the expected byte count or storage mode.
        """
        for value, expected in (("full", (0, True)), ("recompute", (0, False)),
                                ("1025B", (1025, False)), ("2GiB", (2**31, False))):
            with self.subTest(value=value):
                self.assertEqual(CCEConfig(cache=value).projection(), expected)
        for value in (True, 1, None, "", "0MiB", "-1MiB", "1MB", "256", "1.5GiB", "9223372036854775808B"):
            with self.subTest(value=value), self.assertRaisesRegex((TypeError, ValueError), "cce.cache"):
                CCEConfig(cache=value)

    def test_auto_and_native_head(self) -> None:
        """Feature: Chunked cross entropy
        Description: Compare the model loss, masked gradients, parameter update and state keys.
        Expectation: Auto and native selection preserve gradients and state keys.
        """
        gen = torch.Generator().manual_seed(514)
        weight = torch.randn((37, 16), generator=gen)
        inputs = torch.randn((2, 7, 16), generator=gen)
        labels = torch.randint(37, (2, 7), generator=gen)
        mask = labels % 3 != 0
        ref_x, ref_w = inputs.clone().requires_grad_(), weight.clone().requires_grad_()
        logits = ref_x @ ref_w.t()
        expected = torch.nn.functional.cross_entropy(logits[mask], labels[mask])
        expected.backward()
        for setting in ({}, {"chunked_cross_entropy": "native"}):
            ops.set_backends(setting)
            head = CausalLMHeadModule(module=torch.nn.Linear(16, 37, bias=False))
            head.load_state_dict({"weight": weight})
            x = inputs.clone().requires_grad_()
            output = head(x, targets=labels, loss_mask=mask, chunk_size=3)
            loss = ChunkedCausalLMLoss()(model_output=output, labels=None)
            loss.backward()
            self.assertIn(("chunked_cross_entropy", "standard", "native"), ops.used_backends())
            self.assertIsNone(output.logits)
            torch.testing.assert_close(loss, expected)
            torch.testing.assert_close(x.grad, ref_x.grad)
            torch.testing.assert_close(head.weight.grad, ref_w.grad)
            self.assertEqual(x.grad[~mask].count_nonzero().item(), 0)
            torch.optim.SGD(head.parameters(), lr=0.1, foreach=False).step()
            torch.testing.assert_close(head.state_dict(), {"weight": weight - 0.1 * ref_w.grad})

    def test_explicit_device_error(self) -> None:
        """Feature: Chunked cross entropy
        Description: An explicit accelerator request cannot silently run on CPU.
        Expectation: An explicit unsupported backend fails before execution.
        """
        ops.set_backends({"chunked_cross_entropy": "ascendc"})
        labels = torch.zeros(1, 2, dtype=torch.long)
        with self.assertRaisesRegex(RuntimeError, "ascendc"):
            chunked_cross_entropy(torch.zeros(1, 2, 4), labels, torch.ones(3, 4))

    def test_ascendc_policy_adapter(self) -> None:
        """Feature: Chunked cross entropy
        Description: Exercise the optional adapter with a mocked extension and strided inputs.
        Expectation: The adapter receives contiguous tensors and the configured cache policy.
        """
        with patch("hyper_parallel.components.ops.impl.chunked_cross_entropy.require_package") as package:
            call = _load_ascendc()
            package.assert_called_once_with("ascendc_cce")
            x = torch.ones((2, 3, 4), dtype=torch.bfloat16).transpose(0, 1)
            targets = torch.ones(2, 3, dtype=torch.long).t()
            weight = torch.ones((4, 7), dtype=torch.bfloat16).t()
            with projection_cache(cache_bytes=1000, max_live_graphs=2):
                call(x, targets, weight, ignore_index=-17)
            positional, options = package.return_value.cut_cross_entropy.call_args
            self.assertTrue(all(t.is_contiguous() for t in positional))
            self.assertEqual(options, {"cache_bytes": 500, "store_logits": False, "ignore_index": -17})
            ops.set_backends({"chunked_cross_entropy": "ascendc"}, cce=CCEConfig(cache="full"))
            call(x, targets, weight, ignore_index=-17)
            _, options = package.return_value.cut_cross_entropy.call_args
            self.assertEqual(options, {"cache_bytes": 0, "store_logits": True, "ignore_index": -17})
            with self.assertRaisesRegex(TypeError, "BF16"):
                call(x.float(), targets, weight.float())
