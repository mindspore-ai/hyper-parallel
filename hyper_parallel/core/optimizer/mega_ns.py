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
"""Expose HyperMulticore MegaNS through Muon's existing zeropower callback."""

from collections.abc import Callable
import torch

from hyper_parallel.core.optimizer.muon import _resolve_ns_coefficients


def make_megans_zeropower(max_batch: int, min_matrix_numel: int,
                         ns_variant: str = "asym5") -> Callable[..., torch.Tensor]:
    """Use PR82 MegaNS while bounding the size of each large-matrix batch."""
    if max_batch < 1 or min_matrix_numel < 1:
        raise ValueError("Muon batch and matrix bounds must be positive")
    from hyper_multicore import newton_schulz  # pylint: disable=import-outside-toplevel
    coefficients = _resolve_ns_coefficients(5, ns_variant)

    def zeropower(inputs: torch.Tensor, steps: int) -> torch.Tensor:
        selected_coefficients = coefficients[:steps]
        if (inputs.ndim == 3 and inputs.size(0) > max_batch
                and inputs.size(-2) * inputs.size(-1) >= min_matrix_numel):
            return torch.cat([
                newton_schulz(batch, coefficients=selected_coefficients, epsilon=1e-10)
                for batch in inputs.split(max_batch, dim=0)
            ])
        return newton_schulz(inputs, coefficients=selected_coefficients, epsilon=1e-10)

    return zeropower
