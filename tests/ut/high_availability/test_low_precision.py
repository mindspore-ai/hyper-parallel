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
"""Low-precision recovery admission and persistent-weight rejection contracts."""

import unittest
from unittest.mock import patch

import torch

from hyper_parallel.components.quantization.functional.fake_w4a8_gmm_func import FakeW4A8GroupedLinear
from hyper_parallel.components.quantization.functional.hifloat8_gmm_func import HiFloat8GroupedLinear
from hyper_parallel.components.quantization.functional.hifloat8_linear_func import HiFloat8LinearStrategy
from hyper_parallel.components.quantization.functional.mxfp8_gmm_func import MXFP8GroupedLinear
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.functional.w4a8_gmm_func import W4A8GroupedLinear
from hyper_parallel.components.modules.linear import LowPrecisionLinear
from hyper_parallel.components.quantization.quantizers.hifloat8 import HiFloat8Quantizer
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.components.quantization.tensor.mxfp8_tensor import MXFP8Tensor
from hyper_parallel.high_availability.model_recovery import ModelRecoveryAdapter
from tests.ut.components.quantization.test_memory_contracts import IdentityQuantizer
from tests.ut.components.quantization.test_mxfp8_memory import IdentityMXOps


class TestLowPrecisionRecovery(unittest.TestCase):
    """Validate the recovery boundary without admitting persistent quantized storage."""

    def setUp(self) -> None:
        """Keep deterministic probes from changing other tests' RNG state."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(42)

    def test_builtin_strategies_and_family_quantizer_preserve_parameter_identity(self) -> None:
        """Feature: Inspect strategy declarations before persistent weight preparation.

        Description: Bind each built-in strategy and a directly held family quantizer.
        Expectation: Adapter creation preserves persistent parameter objects and values.
        """
        for strategy_type in (
            MXFP8LinearStrategy,
            HiFloat8LinearStrategy,
            MXFP8GroupedLinear,
            HiFloat8GroupedLinear,
            W4A8GroupedLinear,
            FakeW4A8GroupedLinear,
        ):
            with self.subTest(strategy=strategy_type.__name__):
                model = torch.nn.Linear(32, 32)
                model.strategy = strategy_type()
                original = model.weight
                expected = original.detach().clone()
                ModelRecoveryAdapter(model)
                self.assertIs(model.weight, original)
                torch.testing.assert_close(model.weight, expected, rtol=0, atol=0)
        model = torch.nn.Linear(32, 32)
        model.quantizer = MXFP8Quantizer()
        ModelRecoveryAdapter(model)

    def test_custom_quantizers_and_strategy_subclasses_fail_before_attach(self) -> None:
        """Feature: Reject unregistered quantization history before recovery starts.

        Description: Replace a strategy or its quantizer, including a directly held quantizer.
        Expectation: Construction identifies the unsupported object's module path.
        """
        class HistoryStrategy(MXFP8LinearStrategy):
            """Represent an extension with state outside registered buffers."""

        class HistoryQuantizer(MXFP8Quantizer):
            """Represent a delayed-scaling extension."""

        for strategy in (
            HistoryStrategy(),
            MXFP8LinearStrategy(HistoryQuantizer()),
            HiFloat8LinearStrategy(input_quantizer=object()),
        ):
            model = LowPrecisionLinear.from_linear(torch.nn.Linear(32, 32), strategy=strategy)
            with self.subTest(strategy=type(strategy).__name__):
                with self.assertRaisesRegex(ValueError, "<root>.strategy.*recovery adapter"):
                    ModelRecoveryAdapter(model)
        model = torch.nn.Linear(32, 32)
        model.quantizer = HistoryQuantizer()
        with self.assertRaisesRegex(ValueError, "<root>.quantizer.*recovery adapter"):
            ModelRecoveryAdapter(model)

    def test_persistent_packed_weights_and_quantized_buffers_are_rejected(self) -> None:
        """Feature: Keep quantization payloads outside the persistent repair protocol.

        Description: Bind packed integer weights or a registered quantized tensor buffer.
        Expectation: Fail before state fingerprinting or communication can begin.
        """
        model = torch.nn.Linear(32, 32)
        model.strategy = MXFP8LinearStrategy()
        model.weight = torch.nn.Parameter(torch.ones(32, 32, dtype=torch.uint8), requires_grad=False)
        with self.assertRaisesRegex(ValueError, "high-precision parameters"):
            ModelRecoveryAdapter(model)
        model = torch.nn.Linear(32, 32)
        payload = torch.ones(32, 32)
        model.register_buffer("packed", MXFP8Tensor(
            payload.shape,
            payload.dtype,
            quantizer=MXFP8Quantizer(),
            row_data=payload,
            row_scale=torch.ones_like(payload),
        ))
        with self.assertRaisesRegex(ValueError, "persistent quantized buffers"):
            ModelRecoveryAdapter(model)

    def test_prepared_weights_require_a_recovery_adapter(self) -> None:
        """Feature: Reject persistent low-precision recovery even with an FP32 main weight.

        Description: Prepare MXFP8 and HiFloat8 model weights before attaching recovery.
        Expectation: Admission fails before any repair or state transfer can begin.
        """
        for format_name in ("mxfp8", "hifloat8"):
            with self.subTest(format=format_name):
                strategy = (MXFP8LinearStrategy(MXFP8Quantizer(npu_ops=IdentityMXOps()))
                            if format_name == "mxfp8" else HiFloat8LinearStrategy())
                model = LowPrecisionLinear.from_linear(
                    torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16), strategy=strategy,
                )
                main_weight = torch.nn.Parameter(model.weight.detach().float().clone())
                quantizer = strategy.quantizer if format_name == "mxfp8" else strategy.weight_quantizer
                with patch.object(HiFloat8Quantizer, "quantize", side_effect=IdentityQuantizer().quantize):
                    model.weight = torch.nn.Parameter(quantizer.quantize_parameter(main_weight.to(torch.bfloat16)))
                model.weight.main_param = main_weight
                with self.assertRaisesRegex(ValueError, "weight: recovery requires high-precision parameters"):
                    ModelRecoveryAdapter(model)
