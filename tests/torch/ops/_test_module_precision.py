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
"""Single-device module native/backend acceptance, including real VJPs and updates."""

from dataclasses import replace
import logging

import pytest
import torch

from hyper_parallel.components.ops import ops
from tests.common.op_attention_precision import attention_module_cases, packed_dsa_case
from tests.common.op_module_precision import (
    ModulePrecisionCase, check_module_case, module_precision_cases, position_precision_cases,
    functional_precision_cases, _copy_member, _evaluate as _evaluate_module,
)
from tests.common.op_precision import PrecisionCase, check_case, assert_precision, _evaluate
from tests.common.op_precision_suite import backend_precision_dtypes, registered_backends, precision_cases
from tests.torch.ops._test_backend_precision import (
    _ASCEND_950_BACKENDS, _device, _require_implementation, _strict_npu_precision,
)

# Pytest discovers the shared autouse fixture in each precision worker.
__all__ = ["_strict_npu_precision"]


# The 910B worker shares the registry with the separately collected 950 acceptance suite.
_MODULE_BACKENDS = tuple(entry for entry in registered_backends()
                         if entry[2] != "native" and entry[2] not in _ASCEND_950_BACKENDS)


def _hardware_cases(dtype):
    """Yield module fixtures for the training dtype and BF16 attention cases."""
    yield from module_precision_cases(dtype, hardware=True)
    if dtype == torch.bfloat16:
        yield from attention_module_cases(hardware=True)


def _matrix():
    """Enumerate supported module, precision, backend and recomputation cases."""
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for case in _hardware_cases(dtype):
            if case.name == "mhc_post" and dtype == torch.float32:
                continue
            for family, variant, backend, device_type in _MODULE_BACKENDS:
                if (family, variant) not in case.variants:
                    continue
                if dtype not in backend_precision_dtypes(family, backend, variant):
                    continue
                for recompute in (False, True):
                    yield pytest.param(case, family, backend, device_type, recompute,
                                       id=f"{case.name}/{dtype}/{family}/{backend}/{device_type}/recompute_{recompute}")


@pytest.mark.parametrize("case,family,backend,device_type,recompute", list(_matrix()))
def test_module_backend_precision(
    case: ModulePrecisionCase, family: str, backend: str, device_type: str, recompute: bool,
) -> None:
    """Switch one operator family after the complete native backward and assert actual use."""
    device = _device(device_type)
    for owner, variant in case.variants:
        if owner == family:
            _require_implementation(family, variant, backend, device_type)
    selections = {owner: "native" for owner, _ in case.variants}
    selections[family] = backend
    # BF16 AscendC rounds GDN's saved A and KDA's Aqk/U before native FP32
    # would round them. Only the affected decay/projection gradients and KDA
    # output use _module_limits. SGD updates and checkpoint reload stay strict.
    check_module_case(case, selections=selections, device=device, recompute=recompute)


@pytest.mark.parametrize("case", [pytest.param(case, id=f"{case.name}/{dtype}")
                                 for dtype in (torch.float32, torch.float16, torch.bfloat16)
                                 for case in position_precision_cases(dtype)])
def test_module_position_precision(case: PrecisionCase) -> None:
    """Require the actual GQA/MLA adapters to execute fused RoPE and match native VJPs."""
    device = _device("npu")
    _require_implementation("rope", case.variant, "torch_npu", "npu")
    check_case(case, backend="torch_npu", device=device)


@pytest.mark.parametrize("case", [
    pytest.param(case, id=f"{case.name}/{dtype}")
    for dtype in (torch.float32, torch.float16, torch.bfloat16)
    for case in _hardware_cases(dtype)
    if case.variants[0][0] in ("rms_norm", "swiglu", "grouped_matmul", "moe_router", "attention", "gdn", "kda",
                                "situ", "block_attention_residuals", "gated_residual")
    and not (case.variants[0][0] == "gated_residual" and dtype == torch.float32)
])
def test_module_auto_precision(case: ModulePrecisionCase) -> None:
    """Omitted ops configuration must reach real kernels through production members."""
    device = _device("npu")
    overrides = dict.fromkeys(("gdn", "kda", "causal_conv1d", "situ", "block_attention_residuals",
                               "gated_residual"), "ascendc")
    overrides["moe_router"] = "megagate"
    expected = {family: overrides.get(family, "torch_npu") for family, _ in case.variants}
    for family, variant in case.variants:
        _require_implementation(family, variant, expected[family], "npu")
    check_module_case(case, selections={}, expected_backends=expected, device=device)


@pytest.mark.parametrize("case", [pytest.param(case, id=f"{case.name}/{dtype}")
                                 for dtype in (torch.float32, torch.float16, torch.bfloat16)
                                 for case in _hardware_cases(dtype)])
def test_module_native_precision(case: ModulePrecisionCase) -> None:
    """Check module formulas on the target device before using native as the backend oracle."""
    check_module_case(case, device=_device("npu"))


@pytest.mark.parametrize("warmup,family", [
    (True, "auto"), (True, "attention"), (True, "dsa_indexer_kl"),
    (False, "auto"), (False, "dsa_indexer"), (False, "deepseek_sparse_attention"), (False, "dsa_indexer_kl"),
])
def test_packed_dsa_backends(warmup: bool, family: str) -> None:
    """Compare packed V3.2 student gradients to native with the same initial weights and upstream."""
    case = packed_dsa_case(warmup)
    device = _device("npu")
    expected = {}
    for owner, variant in case.variants:
        backend = "torch_npu" if owner == "attention" else "cann"
        expected[owner] = backend if family in ("auto", owner) else "native"
        _require_implementation(owner, variant, expected[owner], "npu")
    check_module_case(case, device=device, selections={} if family == "auto" else expected, expected_backends=expected)


def _functional_matrix():
    """Match each NPU implementation to supported functional fixtures by variant and dtype."""
    cases_by_dtype = {dtype: functional_precision_cases(dtype, hardware=True)
                      for dtype in (torch.float32, torch.float16, torch.bfloat16)}
    for family, variant, backend, device_type in _MODULE_BACKENDS:
        if device_type != "npu":
            continue
        supported = backend_precision_dtypes(family, backend, variant)
        for dtype, cases in cases_by_dtype.items():
            if dtype not in supported:
                continue
            for case in cases:
                if (case.family, case.variant) == (family, variant):
                    yield pytest.param(case, backend, id=f"{family}/{variant}/{backend}/{dtype}/{case.name}")


@pytest.mark.parametrize("case,backend", list(_functional_matrix()))
def test_functional_backend_precision(case: PrecisionCase, backend: str) -> None:
    """Execute functional entry points through real selected kernels."""
    device = _device("npu")
    _require_implementation(case.family, case.variant, backend, "npu")
    check_case(case, backend=backend, device=device)


@pytest.mark.parametrize("case", [pytest.param(case, id=f"{case.variant}/{case.name}")
                                 for case in precision_cases("rope", torch.bfloat16, hardware=True)
                                 if ("rope", case.variant, "torch_npu", "npu") in _MODULE_BACKENDS])
def test_rope_bf16_fp32_diagnostic(case: PrecisionCase) -> None:
    """Compare both rounding paths to an independent FP32 oracle over identical quantized inputs."""
    device = _device("npu")
    _require_implementation("rope", case.variant, "torch_npu", "npu")
    previous = ops.get_backends()
    reference_args = tuple(arg.float() if isinstance(arg, torch.Tensor) and arg.is_floating_point() else arg
                           for arg in case.args)
    reference_case = replace(case, args=reference_args)
    try:
        expected, expected_gradients = _evaluate(reference_case, reference_case.reference, device)
        for backend in ("native", "torch_npu"):
            ops.set_backends({"rope": backend})
            actual, gradients = _evaluate(case, case.operation, device)
            required = ("rope", case.variant, backend)
            if required not in ops.used_backends():
                raise AssertionError(f"selected={ops.used_backends()}, expected={required}")
            for index, (value, target) in enumerate(zip(actual, expected)):
                assert_precision(value.float(), target.to(value.dtype).float(), dtype=torch.bfloat16,
                                 label=f"rope.{case.variant}/{case.name}/{backend}/fp32/output[{index}]")
            for name, target in expected_gradients.items():
                value = gradients[name]
                if target is None or value is None:
                    if value is not target:
                        raise AssertionError(f"{name}: actual={value}, expected={target}")
                    continue
                assert_precision(value.float(), target.to(value.dtype).float(), dtype=torch.bfloat16, backward=True,
                                 label=f"rope.{case.variant}/{case.name}/{backend}/fp32/gradient[{name}]")
            logging.getLogger(__name__).info("%s: selected=%s", case.name, ops.used_backends())
    finally:
        ops.set_backends(previous)


@pytest.mark.parametrize("case", [pytest.param(case, id=case.name)
                                 for case in module_precision_cases(torch.bfloat16, hardware=True)
                                 if case.name.startswith("experts_") and not case.name.endswith("True")])
def test_expert_bf16_fp32_diagnostic(case: ModulePrecisionCase) -> None:
    """Compare native and fused expert math to FP32 using the same quantized upstream gradient."""
    device = _device("npu")
    previous = ops.get_backends()
    reference_module = _copy_member(case.module).float().to(device)
    reference_args = tuple(arg.float() if arg.is_floating_point() else arg for arg in case.args)
    reference_case = replace(case, args=reference_args)

    def reference(owner: torch.nn.Module, *args: torch.Tensor) -> torch.Tensor:
        """Retain output-gradient quantization while computing independent expert math in FP32."""
        return case.reference(owner, *args).to(case.dtype)

    reference_case = replace(reference_case, reference=reference)
    try:
        expected, expected_gradients, _ = _evaluate_module(
            reference_case, reference_module, tuple(arg.to(device) for arg in reference_args), True, False,
        )
        for backend in ("native", "torch_npu"):
            for family, variant in case.variants:
                _require_implementation(family, variant, backend, "npu")
            ops.set_backends({family: backend for family, _ in case.variants})
            actual, gradients, _ = _evaluate_module(
                case, _copy_member(case.module).to(device), tuple(arg.to(device) for arg in case.args), False, False,
            )
            required = {(family, variant, backend) for family, variant in case.variants}
            if not required.issubset(set(ops.used_backends())):
                raise AssertionError(f"used={ops.used_backends()}, expected={required}")
            for index, (value, target) in enumerate(zip(actual, expected)):
                assert_precision(value, target, dtype=case.dtype, label=f"{case.name}/{backend}/fp32/output.{index}")
            for name, target in expected_gradients.items():
                value = gradients[name]
                if value is None or target is None:
                    if value is not target:
                        raise AssertionError(f"{name}: actual={value}, expected={target}")
                    continue
                target = target.to(value.dtype)
                assert_precision(value, target, dtype=case.dtype, backward=True,
                                 label=f"{case.name}/{backend}/fp32/{name}")
                if name in case.expert_parameters:
                    for expert, (left, right) in enumerate(zip(value, target)):
                        assert_precision(left, right, dtype=case.dtype, backward=True,
                                         label=f"{case.name}/{backend}/fp32/{name}/expert.{expert}")
    finally:
        ops.set_backends(previous)
