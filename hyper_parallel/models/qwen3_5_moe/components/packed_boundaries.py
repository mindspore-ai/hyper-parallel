# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Forward packed document boundaries to the Qwen3.5-MoE linear-attention layers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hyper_parallel.data.batching.runtime_input import RuntimeInputAdapter, RuntimeInputContext


class QwenPackedBoundaryAdapter(RuntimeInputAdapter):
    """Hand the batch's global document offsets to the model forward.

    The dataloader turns document boundaries into a four-dimensional mask for
    full attention, which the linear-attention layers cannot read. Passing the
    offsets as a model input lets GDN reset its convolution and recurrent state
    at every boundary.
    """

    def runtime_input_fields(self) -> tuple[str, ...]:
        """Declare the forward fields this adapter owns."""
        return ("cu_seq_lens", "token_valid_mask")

    def build_runtime_inputs(
            self, *, batch: Mapping[str, Any], context: RuntimeInputContext,
    ) -> Mapping[str, Any]:
        """Expose ``cu_seq_lens`` when the batch resolved document boundaries.

        Args:
            batch: Device-resident, parallel-local batch.
            context: Local geometry and parallel coordinates.

        Returns:
            The boundary field, or an empty mapping for unpacked batches.
        """
        del context
        runtime_inputs = {}
        boundaries = batch.get("cu_seq_lens")
        if boundaries is not None:
            runtime_inputs["cu_seq_lens"] = boundaries
        valid = batch.get("token_valid_mask")
        if valid is not None:
            runtime_inputs["token_valid_mask"] = valid
        return runtime_inputs
