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
"""CPU contracts for unified ModuleFamily LowPrecisionGroupedExperts."""

import copy
import math
import os
import subprocess
import sys
import textwrap
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.modules.moe.grouped_experts.low_precision_grouped_experts import (
    LowPrecisionGroupedExperts,
    _FusedSwiGLUExecutor,
    _GroupedLinearExecutor,
)
from hyper_parallel.components.quantization.functional.fake_w4a8_gmm_func import FakeW4A8GroupedLinear
from hyper_parallel.components.quantization.functional.hifloat8_gmm_func import HiFloat8GroupedLinear
from hyper_parallel.components.quantization.functional.mxfp8_gmm_func import MXFP8GroupedLinear
from hyper_parallel.components.quantization.functional.w4a8_gmm_func import W4A8GroupedLinear
from hyper_parallel.components.quantization.ops.npu_mxfp8 import LowPrecisionCapabilityError
from hyper_parallel.trainer.config.resolver import resolve_config
from tests.common.grouped_experts_family import TinyMoE
from tests.common.qat_family import install_family, qat_config

_MODULE = "hyper_parallel.components.modules.moe.grouped_experts.low_precision_grouped_experts."
_STRATEGIES = "hyper_parallel.components.quantization.functional.strategy_factory."


def _cpu_projection(inputs, weight, counts, strategy, group_list_type):
    """Keep autograd and replace only the device projection with dense CPU matmuls."""
    del strategy, group_list_type
    return torch.cat([part @ matrix.T for part, matrix in zip(inputs.split(counts.tolist()), weight)])


def _hif8_config():
    """Select HiF8 through the real named-scheme resolver and Family rule."""
    raw = qat_config().to_dict()
    raw["training"]["low_precision"]["dtype_schemes"]["experts"] = {
        "weight_format": "hif8", "act_format": "hif8",
    }
    return resolve_config(raw)


def _unaligned_model() -> TinyMoE:
    """Use expert dimensions that native HiF8 supports without an MX block-32 gate."""
    model = TinyMoE()
    model.config.hidden_size = 31
    model.config.moe_intermediate_size = 7
    model.mlp.config = model.config
    source = model.mlp.experts
    source.hidden_size, source.intermediate_size = 31, 7
    source.gate_up_proj = nn.Parameter(torch.randn(4, 14, 31, dtype=torch.float64) * 0.1)
    source.down_proj = nn.Parameter(torch.randn(4, 31, 7, dtype=torch.float64) * 0.1)
    source.act_fn = nn.SiLU()
    return model


class TestUnifiedLowPrecisionGroupedExperts(unittest.TestCase):
    """Exercise ModuleFamily selection, before_fc2 mode, activation options, and error guards."""

    def setUp(self) -> None:
        """Keep randomness isolated and replace hardware probes only."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        for path in (
            _STRATEGIES + "validate_npu_gmm_runtime",
            _STRATEGIES + "validate_w4a8_gmm_runtime",
            _STRATEGIES + "validate_fake_w4a8_gmm_runtime",
            _STRATEGIES + "validate_hifloat8_gmm_runtime",
            _MODULE + "validate_npu_gmm_runtime",
            _MODULE + "validate_npu_swiglu_runtime",
        ):
            probe = patch(path)
            probe.start()
            self.addCleanup(probe.stop)

    def test_hif8_family_supports_unaligned_shapes_and_preserves_weights(self) -> None:
        """
        Feature: HiF8 Family construction on non-MX-aligned shapes.
        Description: Resolve non-MX-aligned experts through ModuleFamily without copying weights.
        Expectation: Retains [E, 2I, H] layout, RNG state, and matches dense CPU reference gradients.
        """
        model = _unaligned_model()
        ref_source = copy.deepcopy(model.mlp.experts)
        orig_gate_up = model.mlp.experts.gate_up_proj
        orig_down = model.mlp.experts.down_proj
        rng = torch.get_rng_state()
        family = install_family(model, _hif8_config()).mlp.experts
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)

        self.assertIs(type(family), LowPrecisionGroupedExperts)
        self.assertIs(type(family.grouped_linear), HiFloat8GroupedLinear)
        self.assertIs(family.gate_up_proj, orig_gate_up)
        self.assertIs(family.down_proj, orig_down)
        self.assertEqual(tuple(family.gate_up_proj.shape), (4, 14, 31))
        self.assertEqual(len(family.make_transforms()), 2)

        inputs = torch.randn(5, 31, dtype=torch.float64, requires_grad=True)
        family_inputs = inputs.detach().clone().requires_grad_()
        counts = torch.tensor([2, 0, 1, 2])
        projected_ref = _cpu_projection(inputs, ref_source.gate_up_proj, counts, None, 1)
        gate_ref, up_ref = projected_ref.chunk(2, dim=-1)
        ref_out = _cpu_projection(F.silu(gate_ref) * up_ref, ref_source.down_proj, counts, None, 1)

        with patch(_MODULE + "_GroupedLinearFunction.apply", side_effect=_cpu_projection):
            family_out = family.forward_expert_major(family_inputs, counts)
        torch.testing.assert_close(family_out, ref_out, rtol=1e-12, atol=1e-14)
        ref_grads = torch.autograd.grad(
            ref_out.square().sum(), (inputs, ref_source.gate_up_proj, ref_source.down_proj),
        )
        family_grads = torch.autograd.grad(
            family_out.square().sum(), (family_inputs, family.gate_up_proj, family.down_proj),
        )
        for r_grad, f_grad in zip(ref_grads, family_grads):
            torch.testing.assert_close(r_grad, f_grad, rtol=1e-12, atol=1e-14)

    def test_before_fc2_and_unfused_mxfp8_compute_modes(self) -> None:
        """
        Feature: before_fc2 routing-weight mode and unfused MXFP8 compute_experts.
        Description: Exercise before_fc2 weighting on both strategy and unfused mxfp8 paths.
        Expectation: Slot probabilities scale intermediate activations before FC2; missing weights raise.
        """
        cfg = GroupedExpertsConfig(2, 32, 32, routing_weight_mode="before_fc2", num_layers=1)
        mxfp8_expert = GroupedExperts(config=cfg, use_mxfp8=True).to(torch.float64)
        hif8_expert = GroupedExperts(
            config=cfg, weight_format="hif8", act_format="hif8",
        ).to(torch.float64)
        hif8_expert.load_state_dict(mxfp8_expert.state_dict())

        x = torch.randn(3, 32, dtype=torch.float64, requires_grad=True)
        x2 = x.detach().clone().requires_grad_()
        counts = torch.tensor([2, 1])
        weights = torch.tensor([0.2, 0.8, 0.5], dtype=torch.float64, requires_grad=True)
        w2 = weights.detach().clone().requires_grad_()
        with patch(_MODULE + "_GroupedLinearFunction.apply", side_effect=_cpu_projection):
            out1 = mxfp8_expert.compute_experts(
                x, counts, mxfp8_expert.gate_up_proj, mxfp8_expert.down_proj, weights,
            )
            out2 = hif8_expert.compute_experts(
                x2, counts, hif8_expert.gate_up_proj, hif8_expert.down_proj, w2,
            )
            with self.assertRaisesRegex(ValueError, "before_fc2 requires"):
                mxfp8_expert.compute_experts(
                    x, counts, mxfp8_expert.gate_up_proj, mxfp8_expert.down_proj, None,
                )
        torch.testing.assert_close(out1, out2, rtol=1e-12, atol=1e-14)

    def test_family_strategy_selection_and_validation_errors(self) -> None:
        """
        Feature: ModuleFamily strategy selection and input validation guards.
        Description: Exercise W8A8/W4A8/Fake-W4A8/HiF8 selectors, strategy guard, and count checks.
        Expectation: Family resolves expected strategy types; invalid counts/strategies raise clear errors.
        """
        for kwargs, expected in (
            ({"use_mxfp8": True}, MXFP8GroupedLinear),
            ({"weight_format": "mxfp8", "act_format": "mxfp8"}, MXFP8GroupedLinear),
            ({"weight_format": "mxfp4", "act_format": "mxfp8", "is_fake_quantize": False}, W4A8GroupedLinear),
            ({"weight_format": "mxfp4", "act_format": "mxfp8", "is_fake_quantize": True}, FakeW4A8GroupedLinear),
            ({"weight_format": "hif8", "act_format": "hif8"}, HiFloat8GroupedLinear),
        ):
            with self.subTest(kwargs=kwargs, expected=expected.__name__):
                expert = GroupedExperts(
                    module=TinyMoE().mlp.experts,
                    module_fqn="mlp.experts",
                    context={"num_layers": 1},
                    **kwargs,
                )
                self.assertIs(type(expert), LowPrecisionGroupedExperts)
                self.assertIs(type(expert.executor), _GroupedLinearExecutor)
                self.assertIs(type(expert.grouped_linear), expected)
                self.assertNotIn("_quantizer", vars(expert))

        fused_expert = GroupedExperts(
            module=TinyMoE().mlp.experts, module_fqn="mlp.experts", context={"num_layers": 1},
            use_mxfp8=True, fused=True,
        )
        self.assertIs(type(fused_expert.executor), _FusedSwiGLUExecutor)
        self.assertNotIn("grouped_linear", vars(fused_expert))

        cfg = GroupedExpertsConfig(2, 4, 6, routing_weight_mode="output", num_layers=1)
        hif8_expert = LowPrecisionGroupedExperts(
            config=cfg, module_fqn="experts", strategy=HiFloat8GroupedLinear(),
        )
        self.assertEqual(tuple(hif8_expert.gate_up_proj.shape), (2, 12, 4))
        self.assertEqual(tuple(hif8_expert.down_proj.shape), (2, 4, 6))
        self.assertEqual(hif8_expert.fqn, "experts")

        with self.assertRaises(TypeError):
            LowPrecisionGroupedExperts(
                config=cfg, module_fqn="experts", strategy=nn.Linear(4, 4),  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(ValueError, "counts must contain one count"):
            hif8_expert.forward_expert_major(torch.ones(2, 4), torch.tensor([2]))
        with self.assertRaisesRegex(ValueError, "counts must be integers"):
            hif8_expert.forward_expert_major(torch.ones(2, 4), torch.tensor([1.0, 1.0]))
        with self.assertRaisesRegex(ValueError, "non-negative and sum"):
            hif8_expert.forward_expert_major(torch.ones(2, 4), torch.tensor([1, 2]))
        with patch(
            _MODULE + "_GroupedLinearFunction.apply",
            side_effect=LowPrecisionCapabilityError("kernel unavailable"),
        ):
            with self.assertRaisesRegex(LowPrecisionCapabilityError, "'experts' cannot run"):
                hif8_expert.forward_expert_major(torch.ones(2, 4), torch.tensor([1, 1]))

    def test_public_family_import_keeps_low_precision_submodule_lazy(self) -> None:
        """
        Feature: Lazy low-precision submodule loading.
        Description: Import GroupedExperts and construct a BF16 member in a fresh interpreter.
        Expectation: BF16 construction does not eagerly import low_precision_grouped_experts until requested.
        """
        script = textwrap.dedent("""
            import sys
            from hyper_parallel.components.modules import GroupedExperts
            from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig

            target_mod = "hyper_parallel.components.modules.moe.grouped_experts.low_precision_grouped_experts"
            cfg = GroupedExpertsConfig(2, 4, 6, routing_weight_mode="output", num_layers=1)
            bf16_member = GroupedExperts(config=cfg)
            assert bf16_member.gate_up_proj.shape == (2, 12, 4)
            assert target_mod not in sys.modules

            from hyper_parallel.components.modules.moe.grouped_experts import LowPrecisionGroupedExperts
            assert LowPrecisionGroupedExperts.__name__ == "LowPrecisionGroupedExperts"
            assert target_mod in sys.modules
        """)
        env = {**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}
        result = subprocess.run(
            [sys.executable, "-c", script], check=False, capture_output=True, text=True, env=env,
        )
        self.assertEqual(result.returncode, 0, f"exit={result.returncode}, stderr={result.stderr}")

    def test_family_meta_random_init_and_loaded_weight_preservation(self) -> None:
        """
        Feature: ModuleFamily random initialization and loaded-weight preservation.
        Description: Materialize a meta HF-configured model after Family replacement and verify std & loaded paths.
        Expectation: Random init applies depth-scaled FC2 std; loaded weights stay intact without resetting.
        """
        from types import SimpleNamespace  # pylint: disable=import-outside-toplevel
        from hyper_parallel.models._transformers.model_builder import _initialize_model_weights  # pylint: disable=import-outside-toplevel
        from hyper_parallel.models.replacement import (  # pylint: disable=import-outside-toplevel
            apply_module_replacements, compile_module_replacements,
        )
        from hyper_parallel.trainer.config import entries_to_module_replacements  # pylint: disable=import-outside-toplevel

        cfg = resolve_config({
            "model": {"_target_": "tests.common.grouped_experts_family.TinyMoE"},
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.01},
            "training": {
                "low_precision": {"dtype_schemes": {"experts": {"weight_format": "hif8", "act_format": "hif8"}}},
            },
            "plan_overrides": [{
                "match": "experts",
                "replace": {
                    "kind": "module",
                    "implementation": {
                        "_target_": "hyper_parallel.components.modules.GroupedExperts",
                        "low_precision_dtype_scheme": "experts",
                    },
                },
            }],
        })
        specs = entries_to_module_replacements(cfg.plan_overrides, low_precision_config=cfg.training.low_precision)

        class _HFExperts(nn.Module):
            """Minimal HF-style packed experts stub."""

            def __init__(self, config_obj: object) -> None:
                super().__init__()
                self.config = config_obj
                self.gate_up_proj = nn.Parameter(torch.empty(4, 16, 8))
                self.down_proj = nn.Parameter(torch.empty(4, 8, 8))

            def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                        top_k_weights: torch.Tensor) -> torch.Tensor:
                """Stub forward preserving expert signature."""
                del top_k_index, top_k_weights
                return hidden_states

        class _HFStyleModel(nn.Module):
            """Minimal HF-style model wrapper stub."""

            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(initializer_range=0.035, num_hidden_layers=8)
                self.experts = _HFExperts(self.config)

            def initialize_weights(self) -> None:
                """Mimic PreTrainedModel.initialize_weights skipping replaced expert type."""

        with torch.device("meta"):
            model = _HFStyleModel()
        apply_module_replacements(
            model, compile_module_replacements(model, specs),
            weights_mapping=[], context={"num_layers": 8},
        )
        model.to_empty(device="cpu")
        with patch("torch.nn.init.normal_") as normal_mock:
            _initialize_model_weights(model)
        self.assertEqual(normal_mock.call_count, 2)
        self.assertAlmostEqual(normal_mock.call_args_list[0].kwargs["std"], 0.035)
        self.assertAlmostEqual(normal_mock.call_args_list[1].kwargs["std"], 0.035 / math.sqrt(16.0))

        eager = _HFStyleModel()
        nn.init.constant_(eager.experts.gate_up_proj, 0.25)
        apply_module_replacements(
            eager, compile_module_replacements(eager, specs),
            weights_mapping=[], context={"num_layers": 8},
        )
        torch.testing.assert_close(eager.experts.gate_up_proj, torch.full((4, 16, 8), 0.25), rtol=0, atol=0)

    def test_public_activation_options_and_nonfused_precision_semantics(self) -> None:
        """
        Feature: Public activation_dtype / swiglu_limit options and non-fused precision semantics.
        Description: Forward activation_dtype/swiglu_limit across Local/EP/MoonEP and compare fixed BF16 activations.
        Expectation: Family non-fused matches GroupedExpertsModule.apply_activation; fused MXFP8 rejects
            activation_dtype='float32'.
        """
        from hyper_parallel.components.modules.mlp import swiglu_activation  # pylint: disable=import-outside-toplevel

        for ep_size, moonep in ((1, False), (2, False), (2, True)):
            source = TinyMoE().mlp.experts
            built = GroupedExperts(
                module=source,
                context={"ep_size": ep_size, "num_layers": 4},
                moonep=moonep,
                use_mxfp8=True,
                activation_dtype="float32",
                swiglu_limit=6.0,
            )
            self.assertEqual(built.config.activation_dtype, "float32")
            self.assertEqual(built.config.swiglu_limit, 6.0)

        with self.assertRaisesRegex(ValueError, "activation_dtype='input'"):
            GroupedExperts(
                config=GroupedExpertsConfig(4, 32, 32, routing_weight_mode="output", num_layers=1,
                                            activation_dtype="float32"),
                use_mxfp8=True,
                fused=True,
            )

        torch.manual_seed(1234)
        projected = (torch.randn(16, 64, dtype=torch.bfloat16) * 8.0).contiguous()
        gate, up = projected.chunk(2, dim=-1)
        self.assertTrue(bool((gate > 5.0).any() and (up < -5.0).any()))

        for act_dtype, limit in (("input", None), ("float32", None), ("input", 5.0)):
            cfg = GroupedExpertsConfig(
                2, 32, 32, routing_weight_mode="output", num_layers=1,
                activation_dtype=act_dtype, swiglu_limit=limit,
            )
            low_precision_member = GroupedExperts(config=cfg, weight_format="hif8", act_format="hif8")
            bf16_member = GroupedExperts(config=cfg)
            expected_precision = "float32" if limit is not None else act_dtype
            oracle = swiglu_activation(
                gate, up, activation_dtype=expected_precision, limit=limit or 0.0,
            ).to(torch.bfloat16)
            torch.testing.assert_close(
                low_precision_member._apply_swiglu(projected),  # pylint: disable=protected-access
                oracle,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                low_precision_member._apply_swiglu(projected),  # pylint: disable=protected-access
                bf16_member.apply_activation(gate, up, torch.bfloat16),
                rtol=0, atol=0,
            )
