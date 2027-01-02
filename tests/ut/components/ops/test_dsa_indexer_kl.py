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

"""Native and CANN dsa_indexer_kl forward and gradient precision contracts."""

from dataclasses import replace
import math
import unittest
from unittest.mock import patch

import torch

from hyper_parallel.components.ops import ops
from hyper_parallel.components.ops.impl.dsa import indexer_kl as implementation
from tests.common.op_precision import PrecisionCase, check_case
from tests.common.op_precision_suite import precision_cases


class TestDsaIndexerKlPrecision(unittest.TestCase):
    """Verify every variant against independent formulas in all training dtypes."""

    def test_large_logits_have_distinct_scalar_contracts(self) -> None:
        """A uniform teacher sees student logits [0, 100] only on the second token."""
        query = torch.ones(2, 1, 1)
        key = torch.tensor([[[0.0]], [[100.0]]])
        weights = torch.ones(2, 1)
        teacher = torch.zeros_like(query)
        stats = torch.zeros(1, 2, 1), torch.ones(1, 2, 1)
        ends = torch.tensor([2], dtype=torch.int32)
        indices = torch.tensor([[[0, -1]], [[0, 1]]], dtype=torch.int32)
        cases = {case.variant: case for case in precision_cases("dsa_indexer_kl", torch.float32)}
        for variant in ("packed_sparse_teacher", "packed_dense_teacher"):
            case = cases[variant]
            sparse = variant == "packed_sparse_teacher"
            selection = (indices,) if sparse else ()
            args = (query, key, weights, teacher, teacher, *selection, *stats, teacher, teacher, ends, ends)
            with self.subTest(variant=variant):
                native = case.reference(*args, scale=1.0, loss_coeff=1.0)
                capped = case.backend_forward_references["cann"](*args, scale=1.0, loss_coeff=1.0)
                torch.testing.assert_close(native, torch.tensor((50 - math.log(2)) / 2))
                torch.testing.assert_close(capped, torch.tensor((-0.5 * math.log(1e-8) - math.log(2)) / 2))

    def test_cann_returns_kernel_scalar_and_student_gradients_without_rescoring(self) -> None:
        """Distinct gradient sentinels catch accidental differentiation through a clipped scalar."""
        cases = {case.variant: case for case in precision_cases("dsa_indexer_kl", torch.float32)}
        for variant, kernel, reference in (
            ("packed_sparse_teacher", "fused_packed_kl", "_native_packed_kl"),
            ("packed_dense_teacher", "dsa_dense_indexer_kl_loss", "_native_dense_kl"),
        ):
            case = cases[variant]
            students = tuple(t.detach().requires_grad_() for t in case.args[:3])
            args = (*students, *case.args[3:])
            fused = sum(t.sum() * factor for t, factor in zip(students, (2, 3, 5)))
            with self.subTest(variant=variant), patch.object(
                implementation, "require_package",
            ), patch.object(implementation, "require_symbol"), patch.object(
                implementation, "dsa_dense_indexer_lse", return_value=(),
            ), patch.object(implementation, kernel, return_value=fused) as op, patch.object(
                implementation, reference,
            ) as native:
                load = (implementation._load_cann_packed_kl if variant == "packed_sparse_teacher"
                        else implementation._load_cann_dense_kl)
                loss = load()(*args, **case.kwargs)
                op.assert_called_once()
                native.assert_not_called()
                self.assertIs(loss, fused)
                gradients = torch.autograd.grad(loss * 0.7, students)
                for grad, factor in zip(gradients, (2, 3, 5)):
                    torch.testing.assert_close(grad, torch.full_like(grad, factor * 0.7))

    def test_cann_masks_queries_before_reduction(self) -> None:
        """Exclude invalid queries from the fused loss and gradients without changing the shared key bank."""
        for case in precision_cases("dsa_indexer_kl", torch.float32):
            if case.name != "masked_queries":
                continue
            sparse = case.variant == "packed_sparse_teacher"
            operation = implementation._cann_packed_kl if sparse else implementation._cann_dense_kl
            kernel = "fused_packed_kl" if sparse else "dsa_dense_indexer_kl_loss"
            mask = case.kwargs["query_mask"]
            with self.subTest(variant=case.variant), patch.object(
                implementation, "dsa_dense_indexer_lse", return_value=(),
            ), patch.object(implementation, kernel) as fused:
                operation(*case.args, **case.kwargs)
                fused.assert_called_once()
                args = fused.call_args.args
                self.assertIs(args[1], case.args[1])
                torch.testing.assert_close(args[2], case.args[2] * mask[:, None])
                start = 6 if sparse else 5
                maximum, total = args[start:start + 2]
                for actual, original in zip((maximum, total), case.args[start:start + 2]):
                    torch.testing.assert_close(actual[:, mask], original[:, mask])
                mass = (-maximum[:, ~mask]).exp() / total[:, ~mask]
                if sparse:
                    for query in (args[3], args[8]):
                        self.assertEqual(query[~mask].count_nonzero().item(), 0)
                    counts = (args[5][~mask] >= 0).sum(-1).T.unsqueeze(-1)
                    torch.testing.assert_close(mass * counts, torch.ones_like(mass))
                else:
                    torch.testing.assert_close(mass, torch.zeros_like(mass))

    def test_cann_precision_check_preserves_output_metadata(self) -> None:
        """Run the complete forward and VJP comparison with a simulated CANN kernel on CPU."""
        for case in precision_cases("dsa_indexer_kl", torch.bfloat16, hardware=True):
            if case.variant not in ("packed_sparse_teacher", "packed_dense_teacher"):
                continue
            with self.subTest(variant=case.variant, name=case.name):
                self._check_cann_case(case)

    @staticmethod
    def _check_cann_case(case: PrecisionCase) -> None:
        """Simulate the kernel's floored scalar and independent, unclipped gradient."""
        def dispatch(*args, **kwargs):
            if ops.get_backends()[case.family] == "native":
                return case.operation(*args, **kwargs)
            value = case.backend_forward_references["cann"](*args, **kwargs)
            objective = case.reference(*args, **kwargs)
            return value.detach() + (objective - objective.detach())

        with patch.object(ops, "used_backends", return_value={(case.family, case.variant, "cann")}):
            check_case(replace(case, operation=dispatch), backend="cann", device="cpu")

    def test_native_forward_and_gradients(self) -> None:
        """Check outputs, all differentiable arguments, discrete metadata and input immutability."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in precision_cases("dsa_indexer_kl", dtype):
                with self.subTest(dtype=dtype, variant=case.variant, case=case.name):
                    check_case(case)
