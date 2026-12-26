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
"""CPU acceptance for PR01 functional, module and local CP call sites."""

from __future__ import annotations

import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.checkpoint import DefaultDeviceType, _get_device_module

from hyper_parallel.components.ops import ops
from hyper_parallel.components.modules import attention as attention_exports
from hyper_parallel.components.modules.common.rms_norm import RMSNormModule
from hyper_parallel.models.qwen3_vl_moe.adapter.distributed import context_parallel
from tests.common.op_attention_precision import attention_module_cases
from tests.common.op_module_precision import (
    check_module_case, module_precision_cases, position_precision_cases, functional_precision_cases,
)
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import registered_backends


class TestOpSelectIntegration(unittest.TestCase):
    """Compare production members to independent formulas through backward and update."""

    def setUp(self) -> None:
        """Restore process configuration even when a precision case fails."""
        self.previous = ops.get_backends()
        self.addCleanup(ops.set_backends, self.previous)

    def test_attention_module_precision(self) -> None:
        """Verify packed resets, backward, optimizer updates and strict state reload."""
        for case in attention_module_cases():
            with self.subTest(case=case.name, backend="native"):
                check_module_case(case)
            with self.subTest(case=case.name, backend="auto"):
                check_module_case(case, selections={}, expected_backends={"attention": "sdpa"}, recompute=True)
            if case.name in ("gqa", "vision"):
                with self.subTest(case=case.name, backend="sdpa"):
                    check_module_case(case, selections={"attention": "sdpa"}, compile_module=True)

    def test_native_module_precision(self) -> None:
        """Cover normalization, clamp policies and mixed-precision coefficients."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in module_precision_cases(dtype):
                with self.subTest(dtype=dtype, case=case.name):
                    check_module_case(case)

    def test_recompute_precision(self) -> None:
        """Non-reentrant recomputation preserves all input/parameter gradients and updates."""
        previous = DefaultDeviceType.get_device_type()
        self.addCleanup(DefaultDeviceType.set_device_type, previous)
        DefaultDeviceType.set_device_type("npu")

        def cpu_device_module(device_type: str) -> object:
            """Reject accelerator probing even on a host with working NPU hardware."""
            self.assertEqual(device_type, "cpu")
            return _get_device_module(device_type)

        with patch("torch.utils.checkpoint._get_device_module", side_effect=cpu_device_module):
            for case in module_precision_cases(torch.float32):
                with self.subTest(case=case.name):
                    check_module_case(case, recompute=True)
                    self.assertEqual(DefaultDeviceType.get_device_type(), "npu")

    def test_compiled_pointwise_members(self) -> None:
        """Dynamo/AOTAutograd captures selectable norm and activation calls with backward."""
        for case in module_precision_cases(torch.float32):
            if case.name in ("rms_False", "mlp_0.0_input", "situ_mlp",
                             "block_attention_residuals", "gated_residual"):
                with self.subTest(case=case.name):
                    check_module_case(case, compile_module=True)

    def test_explicit_unavailable_backend_is_not_bypassed(self) -> None:
        """A module must honor explicit selection even on CPU."""
        case = module_precision_cases(torch.float32)[0]
        with self.assertRaisesRegex((ValueError, RuntimeError), "torch_npu"):
            check_module_case(case, selections={"rms_norm": "torch_npu"})
        self.assertEqual(ops.get_backends(), self.previous)

    def test_position_adapters(self) -> None:
        """GQA/MLA use the selected RoPE for both layouts, partial widths and identity."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in position_precision_cases(dtype):
                with self.subTest(dtype=dtype, case=case.name):
                    check_case(case)

    def test_omitted_ops_configuration(self) -> None:
        """CPU auto execution records the concrete native backend for every production member."""
        for case in module_precision_cases(torch.float32):
            with self.subTest(case=case.name):
                check_module_case(case, selections={})

    def test_public_import_orders_and_standalone_pytorch(self) -> None:
        """Fresh interpreters support both import orders and a PyTorch-owned optimizer step."""
        operations = "from hyper_parallel.components.ops import ops, rms_norm, swiglu"
        modules = ("from hyper_parallel.components.modules.attention.grouped_query_attention "
                   "import GroupedQueryAttention\n"
                   "from hyper_parallel.components.modules.attention.multi_latent_attention "
                   "import MultiLatentAttention")
        exercise = """
ops.set_backends({"rms_norm": "native", "swiglu": "native"})
weight = torch.nn.Parameter(torch.ones(8))
optimizer = torch.optim.SGD([weight], lr=0.1, foreach=False, fused=False)
x = torch.linspace(-1.0, 1.0, 16).reshape(2, 8).requires_grad_()
y = swiglu(torch.cat((rms_norm(x, weight), x), -1))
y.square().sum().backward()
optimizer.step()
assert torch.isfinite(x.grad).all(), f"input gradient is not finite: {x.grad}"
assert torch.isfinite(weight.grad).all(), f"weight gradient is not finite: {weight.grad}"
assert not torch.equal(weight, torch.ones_like(weight)), f"weight did not update: {weight}"
expected_hits = {("rms_norm", "standard", "native"), ("swiglu", "standard", "native")}
assert set(ops.used_backends()) == expected_hits, f"used={ops.used_backends()}, expected={expected_hits}"
"""
        for imports in ((operations, modules), (modules, operations)):
            with self.subTest(order=imports):
                script = "import torch\n" + "\n".join(imports) + exercise
                result = subprocess.run(
                    [sys.executable, "-X", "faulthandler", "-c", script],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 0, f"returncode={result.returncode}, stderr={result.stderr}")

    def test_functional_precision(self) -> None:
        """Compatibility calls retain clipping, mask, layout and every differentiable input."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in functional_precision_cases(dtype):
                with self.subTest(dtype=dtype, case=case.name):
                    check_case(case)

    def test_async_ulysses_local_norm_and_rope(self) -> None:
        """Local ops use process configuration while Q/K/V exchange keeps its launch/wait order."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(101)
            module = SimpleNamespace(
                head_dim=4, q_proj=torch.nn.Linear(8, 8), k_proj=torch.nn.Linear(8, 4),
                v_proj=torch.nn.Linear(8, 4), o_proj=torch.nn.Linear(8, 8),
                q_norm=SimpleNamespace(weight=torch.nn.Parameter(torch.ones(4)), variance_epsilon=1e-6),
                k_norm=SimpleNamespace(weight=torch.nn.Parameter(torch.ones(4)), variance_epsilon=1e-6),
            )
        hidden = torch.linspace(-0.5, 0.5, 48).reshape(2, 3, 8).requires_grad_()
        angles = torch.linspace(0.0, 0.4, 12).reshape(1, 3, 4)
        events = []

        def launch(tensor: torch.Tensor, *_args: object) -> SimpleNamespace:
            """Record communication launch without initializing a real process group."""
            events.append("launch")

            def wait() -> torch.Tensor:
                """Record completion before handing the operand back to local computation."""
                events.append("wait")
                return tensor

            return SimpleNamespace(wait=wait)

        def attention(
            unused_module: object, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
            unused_mask: torch.Tensor | None, **_kwargs: object,
        ) -> tuple[torch.Tensor, None]:
            """Combine all exchanged operands so their gradients remain observable."""
            return (query + key + value).transpose(1, 2), None

        ops.set_backends({"rms_norm": "native", "rope": "native"})
        with patch.object(context_parallel, "async_ulysses_seq_to_head_launch", side_effect=launch), \
                patch.object(context_parallel, "ulysses_head_to_seq", side_effect=lambda tensor, *_args: tensor), \
                patch.object(context_parallel, "_run_flash_attention", side_effect=attention):
            actual, _ = context_parallel._async_ulysses_forward(  # pylint: disable=protected-access
                module, hidden, (angles.cos(), angles.sin()), None, cp_mesh=object(),
            )
        branches = []
        for projection, norm in ((module.q_proj, module.q_norm), (module.k_proj, module.k_norm)):
            values = projection(hidden).reshape(2, 3, -1, 4)
            values = values / (values.square().mean(-1, keepdim=True) + norm.variance_epsilon).sqrt() * norm.weight
            left, right = values.chunk(2, -1)
            branches.append(values * angles.cos().unsqueeze(2)
                            + torch.cat((-right, left), -1) * angles.sin().unsqueeze(2))
        expected = module.o_proj((branches[0] + branches[1]
                                  + module.v_proj(hidden).reshape(2, 3, 1, 4)).reshape(2, 3, 8))
        torch.testing.assert_close(actual, expected)
        parameters = (hidden, module.q_norm.weight, module.k_norm.weight)
        for value, reference in zip(torch.autograd.grad(actual.sum(), parameters),
                                    torch.autograd.grad(expected.sum(), parameters)):
            torch.testing.assert_close(value, reference)
        self.assertEqual(events, ["launch"] * 3 + ["wait"] * 3)
        self.assertEqual(set(ops.used_backends()), {("rms_norm", "standard", "native"), ("rope", "half", "native")})

    def test_every_pr01_variant_has_integration_coverage(self) -> None:
        """Every migrated variant must retain an executable functional or production-module fixture."""
        families = {"rms_norm", "swiglu", "rope", "mhc_post", "sinkhorn"}
        # Direct primitives have independent coverage in the operator precision inventory.
        direct_only = {
            ("swiglu", "routed"), ("swiglu", "backward"), ("swiglu", "quantized"),
            ("swiglu", "quantized_backward"), ("rope", "cached"),
        }
        expected = {(family, variant) for family, variant, _, _ in registered_backends()
                    if family in families and (family, variant) not in direct_only}
        actual = {variant for case in module_precision_cases(torch.bfloat16) for variant in case.variants}
        actual.update((case.family, case.variant) for case in position_precision_cases(torch.bfloat16))
        actual.update((case.family, case.variant) for case in functional_precision_cases(torch.bfloat16))
        self.assertEqual({pair for pair in actual if pair[0] in families}, expected)

    def test_rms_norm_rejects_non_numeric_epsilon(self) -> None:
        """Boolean and textual epsilon values must fail before parameter construction."""
        for eps in (False, "1e-6"):
            with self.subTest(eps=eps), self.assertRaisesRegex(TypeError, "real scalar"):
                RMSNormModule(hidden_size=8, eps=eps)

    def test_lazy_attention_exports_and_unknown_names(self) -> None:
        """Public attention members resolve to their owners and remain cached after loading."""
        owner = attention_exports.importlib.import_module(f"{attention_exports.__name__}.deepseek_sparse_attention")
        with patch.dict(attention_exports.__dict__):
            for name in attention_exports.__all__:
                attention_exports.__dict__.pop(name, None)
                value = getattr(attention_exports, name)
                self.assertIs(value, getattr(owner, name))
                with patch.object(attention_exports.importlib, "import_module", side_effect=AssertionError("cached")):
                    self.assertIs(getattr(attention_exports, name), value)
            with self.assertRaisesRegex(AttributeError, "has no attribute"):
                getattr(attention_exports, "unknown_attention_member")
