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
"""CPU contracts for the public Dense Linear policy replacement."""

import unittest
from unittest import mock

import torch
from torch import nn

from hyper_parallel.components.modules.linear import LowPrecisionLinear
from hyper_parallel.components.quantization.config import LowPrecisionDtypeScheme
from hyper_parallel.components.quantization.functional.base_linear_func import LinearStrategy
from hyper_parallel.components.quantization.functional.hifloat8_linear_func import (
    HiFloat8LinearStrategy,
)
from hyper_parallel.components.quantization.functional.linear_strategy_factory import (
    build_linear_strategy,
)
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import (
    MXFP8LinearStrategy,
)
from hyper_parallel.components.quantization.modules.replacement import replace_linear
from hyper_parallel.components.quantization.tensor import QuantizedTensorStorage


class _ContractStrategy(LinearStrategy):
    """Concrete strategy used to test shell construction without an accelerator."""

    def quantize_input(
        self,
        inputs: torch.Tensor,
        *,
        rowwise: bool,
        colwise: bool,
    ) -> QuantizedTensorStorage:
        """Raise if construction unexpectedly invokes input quantization."""
        raise NotImplementedError

    def quantize_weight(
        self,
        weight: torch.Tensor,
        *,
        rowwise: bool,
        colwise: bool,
    ) -> QuantizedTensorStorage:
        """Raise if construction unexpectedly invokes weight quantization."""
        raise NotImplementedError

    def quantize_grad_output(
        self,
        grad_output: torch.Tensor,
        *,
        rowwise: bool,
        colwise: bool,
    ) -> QuantizedTensorStorage:
        """Raise if construction unexpectedly invokes gradient quantization."""
        raise NotImplementedError

    def matmul(
        self,
        left: QuantizedTensorStorage,
        right: QuantizedTensorStorage,
        *,
        layout: str,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Raise if construction unexpectedly invokes matrix multiplication."""
        raise NotImplementedError


class TestLinearReplacement(unittest.TestCase):
    """The public replacement preserves source Linear state."""

    def test_replacement_reuses_parameters_and_training_state(self) -> None:
        """Feature: Dense linear replacement
        Description: Convert an evaluation layer with a mocked precision strategy.
        Expectation: The converted layer reuses both parameters and keeps evaluation mode.
        """
        source = nn.Linear(8, 4)
        source.eval()
        strategy = _ContractStrategy()
        policy = object()
        path = (
            "hyper_parallel.components.modules.linear.linear_family."
            "build_linear_strategy"
        )
        with mock.patch(path, return_value=strategy) as build:
            converted = replace_linear(
                module=source,
                module_fqn="model.proj",
                context={"low_precision": policy},
            )

        build.assert_called_once_with(policy, in_features=8, out_features=4)
        self.assertIsInstance(converted, LowPrecisionLinear)
        self.assertIs(converted.weight, source.weight)
        self.assertIs(converted.bias, source.bias)
        self.assertIs(converted.strategy, strategy)
        self.assertFalse(converted.training)

    def test_replacement_rejects_non_exact_linear_types(self) -> None:
        """Feature: Dense replacement type checks
        Description: Request replacement of a Linear subclass.
        Expectation: A TypeError identifies the required exact type.
        """
        class DerivedLinear(nn.Linear):
            pass

        with self.assertRaisesRegex(TypeError, "must be exact nn.Linear"):
            replace_linear(
                module=DerivedLinear(8, 4),
                module_fqn="model.proj",
                context={},
            )

    def test_replacement_rejects_pipeline_parallel(self) -> None:
        """Feature: Dense replacement topology
        Description: Request low-precision conversion with two pipeline stages.
        Expectation: Unsupported pipeline execution is rejected.
        """
        source = nn.Linear(8, 4)
        with self.assertRaisesRegex(NotImplementedError, "pipeline parallelism"):
            replace_linear(
                module=source,
                module_fqn="model.proj",
                context={"pp": 2},
            )

    def test_replacement_adds_target_context_to_invalid_policy(self) -> None:
        """Feature: Precision policy diagnostics
        Description: Raise an error while building a strategy for a named projection.
        Expectation: The error includes the target name and original cause.
        """
        source = nn.Linear(8, 4)
        path = (
            "hyper_parallel.components.modules.linear.linear_family."
            "build_linear_strategy"
        )
        with mock.patch(path, side_effect=ValueError("bad policy")):
            with self.assertRaisesRegex(ValueError, "model.proj.*bad policy"):
                replace_linear(
                    module=source,
                    module_fqn="model.proj",
                    context={},
                )


class TestLinearStrategyFactory(unittest.TestCase):
    """Dense policy dispatch stays independent of grouped strategy selection."""

    def test_factory_selects_mxfp8_after_alignment_gate(self) -> None:
        """Feature: MXFP8 alignment
        Description: Compare aligned and unaligned feature sizes.
        Expectation: Runtime validation runs only after alignment succeeds.
        """
        policy = LowPrecisionDtypeScheme(weight_format="mxfp8", act_format="mxfp8")
        path = (
            "hyper_parallel.components.quantization.functional."
            "linear_strategy_factory.validate_npu_runtime"
        )
        with mock.patch(path) as validate:
            strategy = build_linear_strategy(policy, in_features=64, out_features=32)

        self.assertIsInstance(strategy, MXFP8LinearStrategy)
        validate.assert_called_once_with()
        with mock.patch(path) as validate:
            with self.assertRaisesRegex(ValueError, "multiples of 32"):
                build_linear_strategy(policy, in_features=63, out_features=32)
        validate.assert_not_called()

    def test_factory_selects_hif8_without_tile_alignment(self) -> None:
        """Feature: HiFloat8 dispatch
        Description: Build a strategy with dimensions that are not multiples of 32.
        Expectation: The HiFloat8 runtime is validated and its strategy is selected.
        """
        policy = LowPrecisionDtypeScheme(weight_format="hif8", act_format="hif8")
        path = (
            "hyper_parallel.components.quantization.functional."
            "linear_strategy_factory.validate_hifloat8_runtime"
        )
        with mock.patch(path) as validate:
            strategy = build_linear_strategy(policy, in_features=17, out_features=13)

        self.assertIsInstance(strategy, HiFloat8LinearStrategy)
        validate.assert_called_once_with()

    def test_factory_rejects_fake_dense_policy(self) -> None:
        """Feature: Dense fake quantization
        Description: Pass a fake MXFP4 policy to the dense strategy factory.
        Expectation: The factory rejects the unsupported policy.
        """
        policy = LowPrecisionDtypeScheme(
            is_fake_quantize=True,
            weight_format="mxfp4",
            act_format="mxfp8",
        )
        with self.assertRaisesRegex(NotImplementedError, "not implemented"):
            build_linear_strategy(policy, in_features=64, out_features=32)


if __name__ == "__main__":
    unittest.main()
