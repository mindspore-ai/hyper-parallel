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
"""Model input identity shared by Qwen multimodal validators."""

from collections.abc import Mapping
from typing import Any


def project_input_identity(
    model_inputs: Mapping[str, Any],
    loss_inputs: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Expose replicated geometry and local targets as separate hash inputs."""
    geometry = model_inputs.get("vlm_cp_inputs")
    projected_model = dict(model_inputs)
    plan = projected_model.pop("encoder_parallel_plan", None)
    local = projected_model.pop("encoder_parallel_inputs", None)
    if plan is not None:
        items = sorted((item for bucket in plan.buckets for item in bucket), key=lambda item: item.item_id)
        projected_model["encoder_image_spans"] = tuple(
            (item.decoder_token_start, item.output_rows, item.metadata["grid"]) for item in items
        )
    if local is not None:
        projected_model["encoder_local_patches"] = local.patches
    if geometry is None:
        return projected_model, loss_inputs

    projected_model["vlm_cp_inputs"] = (geometry.input_ids, geometry.attention_mask, geometry.token_type_ids)
    projected_model["vlm_cp_targets"] = geometry.targets
    projected_loss = dict(loss_inputs)
    # Qwen CP rebuilds legacy labels with a sentinel at every shard boundary.
    # The shifted targets used by the objective have the same meaning on every layout.
    if "shift_labels" in projected_loss:
        projected_model.pop("labels", None)
        projected_loss.pop("labels", None)
    return projected_model, projected_loss
