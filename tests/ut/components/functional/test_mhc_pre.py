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
"""CPU coverage for the MHC CANN pre interface."""

import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.functional.mhc_pre import _import_cann_mhc_extension, mhc_pre

B, S, N, C = 2, 3, 4, 128


class TestMhcPre(unittest.TestCase):
    """Check the fused CANN operator receives the expected Sinkhorn contract."""

    def test_cann_pre_returns_square_residual_matrix(self):
        """
        Feature: CANN MHC pre Sinkhorn contract.
        Description: Invoke mhc_pre with the default CANN backend.
        Expectation: Pass fp32 projections and the stream/iteration settings,
            reshape the flattened residual matrix to [B, S, N, N], and return
            the block input, post coefficients and residual buffer.
        """
        x = torch.randn(B, S, N * C)
        phi = torch.randn(N * N + 2 * N, N * C)
        alpha = torch.randn(3)
        beta = torch.randn(N * N + 2 * N)
        hin = torch.randn(B, S, C)
        h_post = torch.randn(B, S, N)
        h_res = torch.randn(B, S, N * N)
        saved = (
            torch.randn(B, S, N),
            torch.randn(B, S, N * N + 2 * N),
            torch.randn(B, S, 1),
            torch.randn(40, B, S, N),
            torch.randn(40, B, S, N, N),
        )
        cann_mod = ModuleType("cann_ops_transformer.ops.mhc_pre_sinkhorn")
        cann_ns = Mock()
        cann_ns.mhc_pre_sinkhorn = Mock(return_value=(hin, h_post, h_res, *saved))
        with patch.dict(sys.modules, {"cann_ops_transformer.ops.mhc_pre_sinkhorn": cann_mod}), \
                patch.object(torch.ops, "cann_ops_transformer", cann_ns, create=True):
            block_input, post, residual, streams = mhc_pre(
                x, phi, alpha, beta, N, sinkhorn_iters=20, norm_eps=1e-6, hc_eps=1e-6,
            )

        self.assertIs(block_input, hin)
        self.assertIs(post, h_post)
        self.assertEqual(residual.shape, (B, S, N, N))
        self.assertEqual(streams.shape, (B, S, N * C))
        args = getattr(cann_ns, "mhc_pre_sinkhorn").call_args.args
        self.assertEqual(args[0].shape, (B, S, N, C))
        self.assertEqual(args[1].dtype, torch.float32)
        self.assertEqual(args[4:], (N, 20, 1e-6, 1e-6, True))

    def test_cann_pre_folds_gamma_into_phi(self):
        """
        Feature: CANN MHC pre gamma support.
        Description: Invoke mhc_pre with an RMS normalization scale.
        Expectation: The CANN operator receives phi scaled by gamma through
            a differentiable product that keeps phi and gamma gradients exact.
        """
        x = torch.randn(B, S, N * C)
        phi = torch.randn(N * N + 2 * N, N * C)
        gamma = torch.randn(N, C)
        hin = torch.randn(B, S, C)
        saved = (
            torch.randn(B, S, N),
            torch.randn(B, S, N * N + 2 * N),
            torch.randn(B, S, 1),
            torch.randn(40, B, S, N),
            torch.randn(40, B, S, N, N),
        )
        cann_mod = ModuleType("cann_ops_transformer.ops.mhc_pre_sinkhorn")
        cann_ns = Mock()
        cann_ns.mhc_pre_sinkhorn = Mock(
            return_value=(hin, torch.randn(B, S, N), torch.randn(B, S, N * N), *saved)
        )
        with patch.dict(sys.modules, {"cann_ops_transformer.ops.mhc_pre_sinkhorn": cann_mod}), \
                patch.object(torch.ops, "cann_ops_transformer", cann_ns, create=True):
            mhc_pre(x, phi, torch.randn(3), torch.randn(N * N + 2 * N), N, gamma=gamma)

        folded = getattr(cann_ns, "mhc_pre_sinkhorn").call_args.args[1]
        torch.testing.assert_close(folded, phi * gamma.reshape(1, -1))

    def test_omni_backend_is_deprecated(self):
        """
        Feature: Legacy omni MHC pre backend.
        Description: Invoke mhc_pre with backend='omni'.
        Expectation: Log a deprecation warning, run the legacy pre operator,
            and forward its mixing logits to the Sinkhorn interface.
        """
        x = torch.randn(B, S, N * C)
        hin = torch.randn(B, S, C)
        h_post = torch.randn(B, S, N)
        comb = torch.randn(B, S, N, N)
        inv_rms = torch.randn(B, S, 1)
        h_mix = torch.randn(B, S, N * N + 2 * N)
        h_pre = torch.randn(B, S, N)
        sink_out = torch.randn(B, S, N, N)
        omni = ModuleType("omni_training_custom_ops")
        custom = Mock()
        custom.npu_manifold_constrained_hyper_connection_pre = Mock(
            return_value=(hin, h_post, comb, inv_rms, h_mix, h_pre))
        with patch.dict(sys.modules, {"omni_training_custom_ops": omni}), \
                patch.object(torch.ops, "custom", custom, create=True), \
                patch("hyper_parallel.components.functional.mhc_pre.sinkhorn", return_value=sink_out) as normalize, \
                patch("hyper_parallel.components.functional.mhc_pre.logger") as fake_logger:
            block_input, post, residual, streams = mhc_pre(
                x, torch.randn(N * N + 2 * N, N * C), torch.randn(3), torch.randn(N * N + 2 * N), N,
                backend="omni",
            )

        fake_logger.warning.assert_called_once()
        self.assertIn("deprecated", fake_logger.warning.call_args.args[0])
        self.assertIs(block_input, hin)
        self.assertEqual(post.shape, (B, S, N))
        self.assertEqual(residual.shape, (B, S, N, N))
        self.assertEqual(streams.shape, (B, S, N * C))
        normalize.assert_called_once_with(comb, 20, 1e-6)

    def test_rejects_unknown_backend(self):
        """
        Feature: MHC pre backend validation.
        Description: Invoke mhc_pre with an unsupported backend name.
        Expectation: Raise ValueError listing the supported backends.
        """
        with self.assertRaisesRegex(ValueError, "backend must be 'cann' or 'omni'"):
            mhc_pre(
                torch.randn(B, S, N * C), torch.randn(N * N + 2 * N, N * C),
                torch.randn(3), torch.randn(N * N + 2 * N), N, backend="eager",
            )

class TestCannMhcExtensionImport(unittest.TestCase):
    """Check legacy/canonical ops-transformer module layout compatibility."""

    def test_canonical_path_fallback_when_legacy_layout_is_absent(self):
        """
        Feature: CANN mHC extension import compatibility.
        Description: Simulate a CANN 9.2.1 wheel that only exposes the canonical ops.mhc layout.
        Expectation: Legacy import is tried first, then the canonical path succeeds.
        """
        calls = []

        def fake_import(name):
            calls.append(name)
            if name == "cann_ops_transformer.ops.mhc_pre_sinkhorn":
                raise ModuleNotFoundError("No module named legacy", name=name)
            return ModuleType(name)

        with patch("hyper_parallel.components.functional.mhc_pre.importlib.import_module",
                   side_effect=fake_import):
            _import_cann_mhc_extension("mhc_pre_sinkhorn")
        self.assertEqual(calls, [
            "cann_ops_transformer.ops.mhc_pre_sinkhorn",
            "cann_ops_transformer.ops.mhc.mhc_pre_sinkhorn",
        ])

    def test_missing_extension_has_actionable_error(self):
        """
        Feature: CANN mHC extension import errors.
        Description: Simulate neither legacy nor canonical extension modules being installed.
        Expectation: Raise ImportError mentioning both layouts and the missing operator.
        """
        def fake_import(name):
            raise ModuleNotFoundError(f"No module named {name}", name=name)

        with patch("hyper_parallel.components.functional.mhc_pre.importlib.import_module",
                   side_effect=fake_import):
            with self.assertRaisesRegex(ImportError, "mhc_pre_sinkhorn_backward"):
                _import_cann_mhc_extension("mhc_pre_sinkhorn_backward")

    def test_internal_import_error_is_not_hidden(self):
        """
        Feature: CANN mHC extension import error propagation.
        Description: Simulate the legacy module failing because an internal dependency is missing.
        Expectation: Propagate the original ModuleNotFoundError instead of masking it.
        """
        def fake_import(name):
            raise ModuleNotFoundError("No module named internal_dep", name="internal_dep")

        with patch("hyper_parallel.components.functional.mhc_pre.importlib.import_module",
                   side_effect=fake_import):
            with self.assertRaises(ModuleNotFoundError):
                _import_cann_mhc_extension("mhc_pre_sinkhorn")

