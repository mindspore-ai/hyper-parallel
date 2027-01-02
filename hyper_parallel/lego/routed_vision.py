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
"""Stage the native EncoderParallelPlan before decoder-local visual insertion."""

from collections.abc import Callable
from dataclasses import replace
from functools import wraps

import torch

from hyper_parallel.distributed.encoder_parallel.contracts import EncoderLocalInputs, RoutedVision
from hyper_parallel.lego.lego_stage import LegoAdapter, LegoStage


def _run_group(plans, shards):
    """Pack independent segment lists, then project and route each original microbatch."""
    runtime = plans[0].runtime
    if any(plan.runtime is not runtime for plan in plans):
        raise ValueError("A LEGO vision group must use the same encoder runtime")
    if runtime.config.packed_attention:
        # Each packed CP shard has its own tail pad and global rank-major layout.
        # Concatenating those shard buffers would move padding into a real image.
        return [plan.encode_and_route(shard) for plan, shard in zip(plans, shards)]
    segments, lengths = [], []
    offset = 0
    for plan, shard in zip(plans, shards):
        segments.extend(replace(part, packed_offset=part.packed_offset + offset) for part in plan.local_segments)
        lengths.append(len(shard.patches))
        offset += lengths[-1]
    group = replace(plans[0], local_segments=tuple(segments))
    patches = EncoderLocalInputs(torch.cat([shard.patches for shard in shards]))
    hidden = group.encode_local_shard(patches)
    return [plan.project_and_route(rows) for plan, rows in zip(plans, hidden.split(lengths), strict=True)]


def _encode(batches):
    """Return only tensors to FeatureBridge. A projected row range identifies its source item."""
    outputs = [{} for _ in batches]
    plans, shards, active = [], [], []
    for index, batch in enumerate(batches):
        plan = batch.get("encoder_parallel_plan")
        if plan is None:
            raise ValueError("This LEGO adapter requires vision Encoder Parallel to be enabled")
        if not plan.active:
            continue
        shard = batch.get("encoder_parallel_inputs")
        if shard is None:
            shard = EncoderLocalInputs(plan.runtime.bridge.pack_payload(batch, plan.local_segments))
        plans.append(plan)
        shards.append(shard)
        active.append(index)
    if active:
        for index, (records, anchor) in zip(active, _run_group(plans, shards), strict=True):
            # A decoder may incorporate the anchor only in its supervised loss.
            # Empty leaves carry a valid zero derivative even for a logits-only objective.
            outputs[index]["anchor"] = anchor.reshape(1)[:0]
            for item, rows in records:
                outputs[index][f"{item.item_id}:{item.feature_row_start}"] = rows
    return outputs


def _decoder_inputs(batch, features):
    """Restore original item order and row offsets, including sharded projector slices."""
    inputs = dict(batch)
    ports = features["vision"]
    if not ports:
        return inputs
    plan = batch["encoder_parallel_plan"]
    items = {item.item_id: item for bucket in plan.buckets for item in bucket}
    records = []
    for key, tensor in ports.items():
        if key != "anchor":
            item_id, start = map(int, key.split(":"))
            records.append((replace(items[item_id], feature_row_start=start), tensor))
    inputs["encoder_parallel_inputs"] = RoutedVision(records, ports["anchor"].sum())
    return inputs


def install_stage_forward(model: torch.nn.Module, encode: Callable) -> None:
    """Use the wrapped model root so FSDP hooks also see encoder-only calls."""
    if getattr(model, "_hp_lego_vision_installed", False):
        return
    original = model.forward

    @wraps(original)
    def _forward(*args, **kwargs):
        if "lego_vision_batches" in kwargs:
            return encode(kwargs["lego_vision_batches"])
        return original(*args, **kwargs)

    model.forward = _forward
    model._hp_lego_vision_installed = True


def bind_routed_vision(
    model: torch.nn.Module, *, module_paths: tuple[str, ...] = (),
) -> LegoAdapter:
    """Reuse the model's native decoder insertion and its existing Encoder Parallel adapter."""
    install_stage_forward(model, _encode)

    def _vision(batches, _inputs):
        return model(lego_vision_batches=batches)

    stage = LegoStage("vision", _vision, module_paths=module_paths)
    return LegoAdapter((stage,), _decoder_inputs, supports_encoder_parallel=True)
