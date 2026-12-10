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
from tests.common.op_module_precision import (
    ModulePrecisionCase, check_module_case, module_precision_cases, position_precision_cases,
    functional_precision_cases,
)
from tests.common.op_precision import PrecisionCase, check_case, assert_precision, _evaluate
from tests.common.op_precision_suite import backend_precision_dtypes, registered_backends, precision_cases
from tests.torch.ops._test_backend_precision import _device, _require_implementation

_BACKENDS = {
    "rms_norm": ("torch_npu",), "swiglu": ("torch_npu",),
    "mhc_post": ("cann", "omni"), "sinkhorn": ("omni",),
}


def _matrix():
    """Enumerate supported module, precision, backend and recomputation cases."""
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for case in module_precision_cases(dtype, hardware=True):
            if case.name == "mhc_post" and dtype == torch.float32:
                continue
            for family in dict(case.variants):
                for backend in _BACKENDS[family]:
                    for recompute in (False, True):
                        yield pytest.param(case, family, backend, recompute,
                                           id=f"{case.name}/{dtype}/{family}/{backend}/recompute_{recompute}")


@pytest.mark.parametrize("case,family,backend,recompute", list(_matrix()))
def test_module_backend_precision(
    case: ModulePrecisionCase, family: str, backend: str, recompute: bool,
) -> None:
    """Switch one operator family after the complete native backward and assert actual use."""
    device = _device("npu")
    for owner, variant in case.variants:
        if owner == family:
            _require_implementation(family, variant, backend, "npu")
    selections = {owner: "native" for owner, _ in case.variants}
    selections[family] = backend
    check_module_case(case, selections=selections, device=device, recompute=recompute)


@pytest.mark.parametrize("case", [pytest.param(case, id=f"{case.name}/{dtype}")
                                 for dtype in (torch.float32, torch.float16, torch.bfloat16)
                                 for case in position_precision_cases(dtype)])
def test_module_position_precision(case: PrecisionCase) -> None:
    """Require the actual GQA/MLA adapters to execute fused RoPE and match native VJPs."""
    device = _device("npu")
    _require_implementation("rope", case.variant, "torch_npu", "npu")
    check_case(case, backend="torch_npu", device=device)


@pytest.mark.parametrize("case", [pytest.param(case, id=f"{case.name}/{dtype}")
                                 for dtype in (torch.float32, torch.float16, torch.bfloat16)
                                 for case in module_precision_cases(dtype, hardware=True)
                                 if case.variants[0][0] in ("rms_norm", "swiglu")])
def test_module_auto_precision(case: ModulePrecisionCase) -> None:
    """Omitted ops configuration must reach real kernels through production members."""
    device = _device("npu")
    family, variant = case.variants[0]
    _require_implementation(family, variant, "torch_npu", "npu")
    check_module_case(case, selections={}, expected_backends={family: "torch_npu"}, device=device)


@pytest.mark.parametrize("case", [pytest.param(case, id=f"{case.name}/{dtype}")
                                 for dtype in (torch.float32, torch.float16, torch.bfloat16)
                                 for case in module_precision_cases(dtype, hardware=True)])
def test_module_native_precision(case: ModulePrecisionCase) -> None:
    """Check module formulas on the target device before using native as the backend oracle."""
    check_module_case(case, device=_device("npu"))



def _functional_matrix():
    cases_by_dtype = {dtype: functional_precision_cases(dtype, hardware=True)
                      for dtype in (torch.float32, torch.float16, torch.bfloat16)}
    for family, variant, backend, device_type in registered_backends():
        if backend == "native" or device_type != "npu":
            continue
        for dtype in backend_precision_dtypes(family, backend):
            for case in cases_by_dtype[dtype]:
                if (case.family, case.variant) == (family, variant):
                    yield pytest.param(case, backend, id=f"{family}/{variant}/{backend}/{dtype}/{case.name}")


@pytest.mark.parametrize("case,backend", list(_functional_matrix()))
def test_functional_backend_precision(case: PrecisionCase, backend: str) -> None:
    """Execute functional entry points through real selected kernels."""
    device = _device("npu")
    _require_implementation(case.family, case.variant, backend, "npu")
    check_case(case, backend=backend, device=device)


@pytest.mark.parametrize("case", [pytest.param(case, id=f"{case.variant}/{case.name}")
                                 for case in precision_cases("rope", torch.bfloat16, hardware=True)])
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
