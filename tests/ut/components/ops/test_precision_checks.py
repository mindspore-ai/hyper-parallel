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
"""Guard the numerical gate itself and audit native/backend fixture coverage."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from hyper_parallel.components.ops import ops
from tests.common.op_attention_precision import attention_module_cases, packed_dsa_case
from tests.common.op_module_precision import _module_limits
from tests.common.op_precision import Tolerance, _flatten, assert_precision, check_case
from tests.common.op_precision_suite import (
    FAMILY_BUILDERS, backend_precision_dtypes, precision_cases, registered_backends,
)


class TestPrecisionChecks(unittest.TestCase):
    """Ensure precision tests reject wrong metadata, gradients and diluted error."""

    def test_every_native_variant_has_an_independent_oracle(self) -> None:
        """Registration changes must explicitly extend the precision inventory."""
        expected = {(family, variant) for family, variant, backend, _ in registered_backends() if backend == "native"}
        actual = {(case.family, case.variant) for family in FAMILY_BUILDERS
                  for case in precision_cases(family, torch.float32)}
        self.assertEqual(actual, expected)

    def test_every_backend_variant_has_a_hardware_fixture(self) -> None:
        """Every registered accelerator variant receives a real parity case."""
        expected = {(family, variant) for family, variant, backend, _ in registered_backends() if backend != "native"}
        actual = {(case.family, case.variant) for family in FAMILY_BUILDERS
                  for case in precision_cases(family, torch.bfloat16, hardware=True)}
        self.assertEqual(actual, expected)

    def test_hardware_dtype_matrix_has_distinct_cases(self) -> None:
        """Each declared backend/dtype must have runnable, uniquely named boundaries."""
        for family, variant, backend, device in registered_backends():
            if backend == "native" or device not in ("npu", "cuda"):
                continue
            for dtype in backend_precision_dtypes(family, backend, variant):
                with self.subTest(family=family, variant=variant, backend=backend, dtype=dtype):
                    cases = [case for case in precision_cases(family, dtype, hardware=True, backend=backend)
                             if case.variant == variant]
                    self.assertTrue(cases, f"Missing cases for {family}/{variant}/{backend}/{device}/{dtype}")
                    names = [case.name for case in cases]
                    self.assertEqual(len(names), len(set(names)), f"Duplicate case names: {names}")
                    first = next(arg for arg in _flatten(cases[0].args) if isinstance(arg, torch.Tensor))
                    self.assertEqual(first.dtype, dtype)

    def test_tile_kernels_fixtures_preserve_existing_case_dimensions(self) -> None:
        """New backend dimensions must not replace native or existing fused fixtures."""
        for family, expected_width, tile_width in (("swiglu", 128, 256), ("rope", 32, 64)):
            with self.subTest(family=family):
                default = precision_cases(family, torch.bfloat16, hardware=True)
                existing = precision_cases(family, torch.bfloat16, hardware=True, backend="torch_npu")
                tile = precision_cases(family, torch.bfloat16, hardware=True, backend="tile_kernels")
                self.assertEqual([case.name for case in default], [case.name for case in existing])
                for left, right in zip(default, existing):
                    for arg, target in zip(left.args, right.args):
                        if isinstance(arg, torch.Tensor):
                            torch.testing.assert_close(arg, target, rtol=0, atol=0)
                argument = 0 if family == "swiglu" else 2
                self.assertEqual(default[0].args[argument].shape[-1], expected_width)
                self.assertEqual(tile[0].args[argument].shape[-1], tile_width)
                self.assertTrue(all(case.name.startswith("tile_kernels_") for case in tile))

    def test_pointwise_success_does_not_bypass_relative_l2(self) -> None:
        """A small systematic drift can pass allclose while exceeding the L2 budget."""
        reference = torch.ones(128)
        actual = reference + 5e-5
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-4)
        with self.assertRaisesRegex(AssertionError, "relative_l2=.*limit="):
            assert_precision(actual, reference, dtype=torch.float32)

    def test_bf16_reference_reductions_preserve_rounding_boundaries(self) -> None:
        """Wide expert and bias VJPs must avoid extra oracle-side BF16 rounding."""
        for family in ("grouped_swiglu", "causal_conv1d"):
            for case in precision_cases(family, torch.bfloat16, hardware=True):
                with self.subTest(family=family, case=case.name):
                    check_case(case)

    def test_backend_reduction_budget_is_scoped_to_the_affected_vjp(self) -> None:
        """A measured fused value-gradient difference must not relax queries or native."""
        case = next(case for case in precision_cases("attention", torch.bfloat16)
                    if case.variant == "gqa" and case.name == "causal")
        expected = torch.ones(4096, dtype=torch.bfloat16)
        expected[0] = -0.3203125
        actual = expected.clone()
        actual[0] = -0.296875
        for backend, path, accepted in (("torch_npu", "args.3", True),
                                        ("torch_npu", "args.1", False),
                                        ("native", "args.3", False)):
            with self.subTest(backend=backend, gradient=path):
                evaluations = [([], {path: expected}), ([], {path: actual})]
                with patch("tests.common.op_precision._evaluate", side_effect=evaluations), \
                        patch.object(ops, "used_backends", return_value=(("attention", "gqa", backend),)):
                    if accepted:
                        check_case(case, backend=backend)
                    else:
                        with self.assertRaisesRegex(AssertionError, "gradient"):
                            check_case(case, backend=backend)

    def test_small_situ_rounding_only_affects_the_fused_product_and_up_gradient(self) -> None:
        """Preserve the default split gate and native checks and bound absolute error near zero."""
        cases = {(c.variant, c.name): c for c in precision_cases("situ", torch.float32)}
        target = torch.full((8,), 1e-4)
        for variant, name, backend, path, accepted in (
            ("standard", "small", "ascendc", "args.1", True),
            ("packed", "small", "ascendc", "args.0", True),
            ("standard", "small", "ascendc", "args.0", False),
            ("standard", "small", "native", "args.1", False),
            ("standard", "saturation", "ascendc", "args.1", False),
        ):
            case = cases[variant, name]
            evaluations = [([], {path: target}), ([], {path: target * 1.00015})]
            with self.subTest(variant=variant, case=name, backend=backend, path=path), \
                    patch("tests.common.op_precision._evaluate", side_effect=evaluations), \
                    patch.object(ops, "used_backends", return_value=(("situ", variant, backend),)):
                if accepted:
                    check_case(case, backend=backend, device="npu:0")
                else:
                    with self.assertRaisesRegex(AssertionError, "gradient"):
                        check_case(case, backend=backend, device="npu:0")

    def test_small_situ_still_rejects_local_and_systematic_drift(self) -> None:
        """A near-zero outlier and accumulated relative error must each fail independently."""
        case = next(c for c in precision_cases("situ", torch.float32) if c.name == "small")
        target = torch.full((1024,), 1e-8)
        target[0] = 0
        local = target.clone()
        local[0] = 2e-11
        for value in (local, target * 1.0003):
            with patch("tests.common.op_precision._evaluate", side_effect=[([target], {}), ([value], {})]), \
                    patch.object(ops, "used_backends", return_value=(("situ", case.variant, "ascendc"),)):
                with self.assertRaisesRegex(AssertionError, "output"):
                    check_case(case, backend="ascendc", device="npu:0")

    def test_packed_dsa_limits_follow_the_fused_family(self) -> None:
        """Only fused KL affects the bias update and only sparse attention affects the three VJPs."""
        sparse = {"deepseek_sparse_attention": "cann"}
        kl = {"dsa_indexer_kl": "cann"}
        update = "update.layer.indexer.k_norm.bias"
        gradients = {"grad.layer.linear_qkv.weight", "grad.layer.o_proj.weight", "grad.input.0"}
        for warmup in (True, False):
            case = packed_dsa_case(warmup)
            with self.subTest(warmup=warmup):
                self.assertEqual(set(_module_limits(case, "npu", kl)), {update})
                self.assertEqual(set(_module_limits(case, "npu", sparse)), set() if warmup else gradients)
                self.assertFalse(_module_limits(case, "npu", {name: "native" for name, _ in case.variants}))
                self.assertFalse(_module_limits(case, "cpu", kl | sparse))
                self.assertFalse(_module_limits(replace(case, dtype=torch.float32), "npu", kl | sparse))
                self.assertFalse(_module_limits(replace(case, variants=()), "npu", kl | sparse))

    def test_packed_dsa_bias_update_still_rejects_drift(self) -> None:
        """A tiny bias must pass both the tighter absolute check and the relative L2 check."""
        case = packed_dsa_case(True)
        limits = _module_limits(case, "npu", {"dsa_indexer_kl": "cann"})
        tolerance = limits["update.layer.indexer.k_norm.bias"]
        ref = torch.full((128,), 3e-7, dtype=case.dtype)
        actual = ref.clone()
        actual[0] = 3.1e-7
        with self.assertRaises(AssertionError):
            assert_precision(actual, ref, dtype=case.dtype, tolerance=tolerance)
        with self.assertRaisesRegex(AssertionError, "relative_l2"):
            assert_precision(ref * 1.015625, ref, dtype=case.dtype, tolerance=tolerance)

    def test_ascendc_rounding_limits_are_local_to_the_bf16_core(self) -> None:
        """Only the AscendC core with native or AscendC convolution gets the measured budgets."""
        cases = {case.name: case for case in attention_module_cases(hardware=True)}
        for family, keys in (("gdn", {"grad.layer.A_log", "grad.layer.dt_bias"}),
                             ("kda", {"output.0", "grad.layer.k_proj.weight", "grad.layer.o_proj.weight"})):
            with self.subTest(family=family):
                case = cases[family]
                selections = {family: "ascendc", "causal_conv1d": "native"}
                self.assertEqual(set(_module_limits(case, "npu:0", selections)), keys)
                both = {family: "ascendc", "causal_conv1d": "ascendc"}
                extra = {"grad.layer.q_proj.weight", "grad.layer.v_proj.weight", "grad.layer.v_conv1d.weight"}
                self.assertEqual(set(_module_limits(case, "npu:0", both)), keys | extra if family == "kda" else keys)
                self.assertFalse(_module_limits(case, "npu", {**selections, "causal_conv1d": "triton_ascend"}))
                self.assertFalse(_module_limits(case, "cpu", selections))
                self.assertFalse(_module_limits(replace(case, dtype=torch.float32), "npu", selections))
                self.assertFalse(_module_limits(replace(case, variants=((family, "state"),)), "npu", selections))
                self.assertFalse(_module_limits(case, "npu", {family: "native", "causal_conv1d": "ascendc"}))
                for backend in ("native", "triton_ascend"):
                    self.assertFalse(_module_limits(case, "npu", {**selections, family: backend}))

    def test_ascendc_projection_rounding_still_rejects_drift(self) -> None:
        """Isolated BF16 projection errors get extra absolute headroom, never a larger L2 budget."""
        case = next(case for case in attention_module_cases(hardware=True) if case.name == "kda")
        limits = _module_limits(case, "npu", {"kda": "ascendc", "causal_conv1d": "native"})
        tolerance = limits["grad.layer.k_proj.weight"]
        ref = torch.ones(256, dtype=torch.bfloat16)
        ref[0] = 0
        actual = ref.clone()
        actual[0] = 0.012
        with self.assertRaises(AssertionError):
            assert_precision(actual, ref, dtype=case.dtype, backward=True)
        assert_precision(actual, ref, dtype=case.dtype, backward=True, tolerance=tolerance)
        actual[0] = 0.02
        with self.assertRaises(AssertionError):
            assert_precision(actual, ref, dtype=case.dtype, backward=True, tolerance=tolerance)
        with self.assertRaisesRegex(AssertionError, "relative_l2"):
            assert_precision(ref * 1.015625, ref, dtype=case.dtype, backward=True, tolerance=tolerance)

    def test_relative_l2_success_does_not_bypass_pointwise(self) -> None:
        """A large tensor must not conceal one incorrect near-zero element."""
        reference = torch.ones(2048)
        reference[0] = 0.0
        actual = reference.clone()
        actual[0] = 1e-4
        with self.assertRaisesRegex(AssertionError, "worst_flat_index=0"):
            assert_precision(actual, reference, dtype=torch.float32)
        tolerance = Tolerance(2e-4, 1e-4, 1e-5)
        assert_precision(actual, reference, dtype=torch.float32, tolerance=tolerance)
        with self.assertRaisesRegex(AssertionError, "relative_l2=.*limit="):
            assert_precision(reference + 1e-4, reference, dtype=torch.float32, tolerance=tolerance)

    def test_bf16_rejects_local_drift_near_zero(self) -> None:
        """Reject a local error that the whole-tensor BF16 budget would miss."""
        reference = torch.ones(128, dtype=torch.bfloat16)
        reference[0] = 1e-3
        for backward, perturbed in ((False, 6e-3), (True, 12e-3)):
            actual = reference.clone()
            actual[0] = perturbed
            with self.subTest(backward=backward), self.assertRaisesRegex(AssertionError, "worst_flat_index=0"):
                assert_precision(actual, reference, dtype=torch.bfloat16, backward=backward)

    def test_zero_reference_requires_exact_zero(self) -> None:
        """Masked rows and empty-expert gradients cannot pass using absolute tolerance."""
        with self.assertRaisesRegex(AssertionError, "structural zero"):
            assert_precision(torch.full((4,), 1e-9), torch.zeros(4), dtype=torch.float32)

    def test_dtype_and_discrete_values_are_contracts(self) -> None:
        """Neither casting outputs nor numerical tolerances may conceal metadata errors."""
        with self.assertRaisesRegex(AssertionError, "expected="):
            assert_precision(torch.ones(2, dtype=torch.float16), torch.ones(2), dtype=torch.float16)
        with self.assertRaisesRegex(AssertionError, "discrete"):
            assert_precision(torch.tensor([-1, 1]), torch.tensor([-1, 0]), dtype=torch.float32)
        with self.assertRaisesRegex(AssertionError, "non-finite"):
            assert_precision(torch.tensor([float("nan")]), torch.zeros(1), dtype=torch.float32)

    def test_equal_forward_with_broken_backward_fails_and_restores_config(self) -> None:
        """The gate must detect detach/zero gradients even if all output values agree."""
        case = precision_cases("rms_norm", torch.float32)[0]

        def detached_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
            """Keep identical forward values while deliberately breaking reference gradients."""
            return case.reference(x, weight, eps).detach() + x * 0.0

        previous = ops.get_backends()
        self.addCleanup(ops.set_backends, previous)
        ops.set_backends({"swiglu": "native"})
        with self.assertRaisesRegex(AssertionError, "gradient"):
            check_case(replace(case, reference=detached_reference))
        self.assertEqual(ops.get_backends(), {"swiglu": "native"})

    def test_case_does_not_change_global_random_state(self) -> None:
        """Fixtures and VJPs must be reproducible independently of test ordering."""
        state = torch.random.get_rng_state()
        check_case(precision_cases("rms_norm", torch.float32)[0])
        torch.testing.assert_close(torch.random.get_rng_state(), state, atol=0, rtol=0)

    def test_forward_failure_still_reports_all_gradients(self) -> None:
        """A failing output must not conceal parameter or input VJP errors."""
        case = precision_cases("rms_norm", torch.float32)[0]

        def scaled_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
            """Perturb the independent oracle to exercise all failure diagnostics."""
            return case.reference(x, weight, eps) * 2.0

        with self.assertRaises(AssertionError) as raised:
            check_case(replace(case, reference=scaled_reference))
        for label in ("output[0]", "gradient[args.0]", "gradient[args.1]"):
            self.assertIn(label, str(raised.exception))


    def test_bf16_relative_and_near_zero_diagnostics(self) -> None:
        """Report the relative population separately from cancellation and small gradients."""
        expected = torch.tensor([1.0, 2.0, 0.0, 1e-4], dtype=torch.bfloat16)
        actual = expected.clone()
        actual[-1] = 2e-4
        with self.assertLogs("tests.common.op_precision", level="INFO") as captured:
            assert_precision(actual, expected, dtype=torch.bfloat16)
        diagnostic = "\n".join(captured.output)
        for metric in ("bf16_relative_lt_1e-3=100.000000%", "relative_count=2",
                       "relative_passed=2", "near_zero_count=2", "near_zero_max_abs="):
            self.assertIn(metric, diagnostic)
        with self.assertLogs("tests.common.op_precision", level="INFO") as captured:
            assert_precision(torch.zeros(4), torch.zeros(4), dtype=torch.bfloat16, backward=True)
        self.assertIn("bf16_relative_lt_1e-3=n/a", "\n".join(captured.output))
