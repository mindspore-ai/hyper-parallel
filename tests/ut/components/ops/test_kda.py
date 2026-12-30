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

"""Native kda forward and gradient precision contracts."""

from dataclasses import replace
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo
from hyper_parallel.components.ops import kda, ops
from hyper_parallel.components.ops.catalog import builtin_registry
from hyper_parallel.components.ops.impl.kda import KDA, _native
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import precision_cases


class TestMegaKda(unittest.TestCase):
    """Exercise the optional kernel boundary without an NPU installation."""

    def test_mega_is_npu_only(self) -> None:
        """An explicit Mega request on CPU must fail without running native or loading the extension."""
        self.addCleanup(ops.set_backends, ops.get_backends())
        case = precision_cases("kda", torch.bfloat16)[0]
        ops.set_backends({"kda": "mega"})
        with patch("hyper_parallel.components.ops.impl.kda.require_package") as package:
            with self.assertRaisesRegex(RuntimeError, "not registered for this contract and device"):
                kda(*case.args, **case.kwargs)
            package.assert_not_called()
        self.assertEqual(ops.used_backends(), ())
        ops.set_backends({"kda": "auto"})
        kda(*case.args, **case.kwargs)
        self.assertEqual(ops.used_backends(), (("kda", "zero_state", "native"),))

    def test_raw_logits_and_offsets(self) -> None:
        """Forward packed boundaries and trainable gate parameters without pre-activating the logits."""
        with patch("hyper_parallel.components.ops.impl.kda.require_package") as package:
            name, operation = builtin_registry.resolve(KDA, "mega", SimpleNamespace(type="npu"))
        self.assertEqual(name, "mega")
        package.assert_called_once_with("hyper_multicore.modules.mega_kda")
        constructor = package.return_value.MegaKdaChunk
        kernel = constructor.return_value
        query, key, value, gate = (torch.randn(1, 64, 2, 128, dtype=torch.bfloat16) for _ in range(4))
        beta = torch.randn(1, 64, 2, dtype=torch.bfloat16)
        a_log = torch.zeros(1, 2, 1, requires_grad=True)
        bias = torch.ones(2, 128, requires_grad=True)
        params = {"a_log": a_log, "dt_bias": bias, "lower_bound": -3.0}
        kernel.return_value = (value, None)
        info = PackedSequenceInfo((0, 16, 64), 0, 64)
        result = operation(query, key, value, gate, beta, info=info, **params)
        self.assertIs(result, value)
        self.assertIs(kernel.call_args.args[3], gate)
        self.assertIs(kernel.call_args.args[4], beta)
        options = kernel.call_args.kwargs
        self.assertEqual(options["cu_seqlens"], info.local_offsets)
        self.assertEqual(options["layout"], "BSND")
        self.assertEqual(options["scale"], 128 ** -0.5)
        self.assertEqual(options["lower_bound"], -3.0)
        self.assertEqual(options["a_log"].shape, (2,))
        self.assertEqual(options["dt_bias"].shape, (256,))
        (options["a_log"].sum() + options["dt_bias"].sum()).backward()
        torch.testing.assert_close(a_log.grad, torch.ones_like(a_log))
        torch.testing.assert_close(bias.grad, torch.ones_like(bias))
        operation(query, key, value, gate, beta, scale=1.0, **params)
        self.assertIsNone(kernel.call_args.kwargs["cu_seqlens"])
        self.assertEqual(kernel.call_args.kwargs["scale"], 1.0)
        constructor.assert_called_once_with(2, device=query.device)
        with self.assertRaisesRegex(ValueError, "matching Q/K/V"):
            operation(query[:, :, :1], key[:, :, :1], value, gate, beta, **params)


class TestKdaPrecision(unittest.TestCase):
    """Verify every variant against independent formulas in all training dtypes."""

    def test_bfloat16_normalization_rounds_only_the_normalized_vector(self) -> None:
        """A one-token update isolates Q/K normalization from recurrent gate math."""
        generator = torch.Generator().manual_seed(0)
        query, key = (torch.randn(1, 1, 1, 128, generator=generator).to(torch.bfloat16) for _ in range(2))
        value = torch.ones_like(query)
        output = _native(
            query, key, value, torch.zeros_like(query), torch.zeros(1, 1, 1, dtype=query.dtype),
            a_log=torch.zeros(1), dt_bias=torch.zeros(128), lower_bound=-3.0, scale=1.0,
        )
        normalized = [
            (tensor.float() / (tensor.float().square().sum(-1, keepdim=True) + 1e-6).sqrt()).to(tensor.dtype).float()
            for tensor in (query, key)
        ]
        expected = ((normalized[0] * normalized[1]).sum(-1, keepdim=True) * 0.5).expand_as(value).to(value.dtype)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def test_native_forward_and_gradients(self) -> None:
        """Check outputs, all differentiable arguments, discrete metadata and input immutability."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in precision_cases("kda", dtype):
                with self.subTest(dtype=dtype, variant=case.variant, case=case.name):
                    check_case(case)

    def test_native_is_independent_of_model_integration(self) -> None:
        """The standalone contract must work before module and model migration lands."""
        with patch.dict("sys.modules", {"hyper_parallel.components.ops._linear_attention.kimi_delta_attention": None}):
            for case in precision_cases("kda", torch.float32):
                with self.subTest(case=case.name):
                    check_case(case)

    def test_native_grouped_heads_and_unbounded_gate(self) -> None:
        """Retain grouped-value, explicit scaling and negative-softplus gate semantics."""
        case = precision_cases("kda", torch.float32)[0]
        query, key, *rest = case.args
        for lower_bound in (-3.0, None):
            with self.subTest(lower_bound=lower_bound):
                check_case(replace(case, args=(query[:, :, :1], key[:, :, :1], *rest),
                                   kwargs={**case.kwargs, "lower_bound": lower_bound, "scale": 0.25}))
