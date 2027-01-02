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
"""Compile model dependencies into a deterministic, window-local operation order."""

from collections import defaultdict
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

from hyper_parallel.lego.lego_config import LegoConfig
from hyper_parallel.lego.lego_stage import LegoAdapter


DECODER = "decoder"


@dataclass(frozen=True)
class StageOperation:
    """A grouped stage operation or one decoder microstep."""

    kind: str
    stage: str
    indices: tuple[int, ...]


@dataclass(frozen=True)
class StepPlan:
    """Ordered dependencies and the operations for one optimizer window."""

    inputs: dict[str, tuple[str, ...]]
    operations: tuple[StageOperation, ...]


def _dependencies(adapter: LegoAdapter) -> dict[str, tuple[str, ...]]:
    """List each stage's direct sources in execution order.

    For independent vision and audio stages with default decoder inputs, return
    {"vision": (), "audio": (), "decoder": ("vision", "audio")}.
    """
    inputs_by_stage = {stage.name: stage.inputs for stage in adapter.stages}
    if (not inputs_by_stage or len(inputs_by_stage) != len(adapter.stages)
            or DECODER in inputs_by_stage or not all(inputs_by_stage)):
        raise ValueError("LEGO requires unique nonempty stage names other than 'decoder'")
    upstream_stages = {name for stage_inputs in inputs_by_stage.values() for name in stage_inputs}
    terminal_stages = tuple(name for name in inputs_by_stage if name not in upstream_stages)
    inputs_by_stage[DECODER] = terminal_stages if adapter.decoder_inputs is None else adapter.decoder_inputs
    return _topological_order(inputs_by_stage, upstream_stages)


def _topological_order(inputs_by_stage, upstream_stages):
    """Validate the graph and put producers first, e.g. vision before its projector."""
    for name, stage_inputs in inputs_by_stage.items():
        invalid_input = any(source not in inputs_by_stage or source == DECODER for source in stage_inputs)
        if invalid_input or len(set(stage_inputs)) != len(stage_inputs):
            raise ValueError(f"Unknown or duplicate inputs for LEGO stage {name}: {stage_inputs}")
    try:
        stage_order = tuple(TopologicalSorter(inputs_by_stage).static_order())
    except CycleError as error:
        raise ValueError("Cycle in LEGO stage dependencies") from error
    unreachable = inputs_by_stage.keys() - upstream_stages - set(inputs_by_stage[DECODER]) - {DECODER}
    if unreachable:
        raise ValueError(f"Stages unreachable from decoder: {sorted(unreachable)}")
    return {name: inputs_by_stage[name] for name in stage_order}


def _group_microbatches(
    stage_names: list[str], config: LegoConfig, microbatch_count: int,
) -> dict[str, list[tuple[int, ...]]]:
    """Group window indices independently for each stage.

    With four microbatches and widths 2 and 4, return
    {"vision": [(0, 1), (2, 3)], "audio": [(0, 1, 2, 3)]}.
    """
    unknown_stages = config.group_size.keys() - set(stage_names)
    if unknown_stages:
        raise ValueError(f"Unknown LEGO stages: {sorted(unknown_stages)}")

    groups_by_stage = {}
    for name in stage_names:
        group_size = config.group_size.get(name, 1)
        if microbatch_count % group_size and not config.allow_partial_groups:
            raise ValueError(f"Window {microbatch_count} is not divisible by {name} group size {group_size}")
        groups_by_stage[name] = [
            tuple(range(start, min(start + group_size, microbatch_count)))
            for start in range(0, microbatch_count, group_size)
        ]
    return groups_by_stage


def _interleaved_operations(groups_by_stage, inputs_by_stage, microbatch_count, training):
    """Place each forward before its first use and backward after its last use.

    For independent vision groups (0, 1) and (2, 3), the first backward follows
    decode 1 and runs before the second group's forward.
    """
    first_decoder_use = {name: list(range(microbatch_count)) for name in groups_by_stage}
    last_decoder_use = {name: list(range(microbatch_count)) for name in groups_by_stage}
    forwards_before = defaultdict(list)
    backwards_after = defaultdict(list)
    # Propagate decoder use upstream even when adjacent stages group different microbatches.
    for stage in reversed(groups_by_stage):
        for indices in groups_by_stage[stage]:
            first_decoder = min(first_decoder_use[stage][index] for index in indices)
            last_decoder = max(last_decoder_use[stage][index] for index in indices)
            forwards_before[first_decoder].append(StageOperation("forward", stage, indices))
            if training:
                backwards_after[last_decoder].append(StageOperation("backward", stage, indices))
            for source in inputs_by_stage[stage]:
                for index in indices:
                    first_decoder_use[source][index] = min(first_decoder_use[source][index], first_decoder)
                    last_decoder_use[source][index] = max(last_decoder_use[source][index], last_decoder)

    for index in range(microbatch_count):
        # Restore producer-first order after traversing stages from the decoder upstream.
        yield from reversed(forwards_before[index])
        yield StageOperation("decode", DECODER, (index,))
        yield from backwards_after[index]


def _grouped_operations(groups_by_stage, microbatch_count, training):
    """Yield all encoder forwards, decoder steps, then encoder backwards in training.

    For vision groups (0, 1) and (2, 3), both forwards precede decode 0.
    Both backwards follow decode 3.
    """
    for stage, microbatch_groups in groups_by_stage.items():
        for indices in microbatch_groups:
            yield StageOperation("forward", stage, indices)
    for index in range(microbatch_count):
        yield StageOperation("decode", DECODER, (index,))
    if training:
        for stage in reversed(groups_by_stage):
            for indices in groups_by_stage[stage]:
                yield StageOperation("backward", stage, indices)


def compile_plan(adapter: LegoAdapter, config: LegoConfig, count: int, *, training: bool = True) -> StepPlan:
    """Schedule a validated graph in dependency order.

    Args:
        adapter: Model stages and their input dependencies.
        config: Per-stage group sizes and schedule.
        count: Decoder microbatches in this window.
        training: Include encoder backward operations when true.

    For four training microbatches, independent vision and audio stages and
    grouped_encoder with widths 2 and 4, the returned StepPlan has
    inputs["decoder"] == ("vision", "audio") and ten operations. The first
    is StageOperation("forward", "vision", (0, 1)). Three forwards and four
    decoder calls leave three encoder backwards, omitted for evaluation.
    """
    if count < 1 or config.schedule == "monolithic":
        raise ValueError("A staged schedule needs at least one decoder microbatch")

    inputs_by_stage = _dependencies(adapter)
    encoder_stage_names = [stage_name for stage_name in inputs_by_stage if stage_name != DECODER]
    groups_by_stage = _group_microbatches(encoder_stage_names, config, count)

    if config.schedule == "grouped_encoder":
        scheduled_operations = _grouped_operations(groups_by_stage, count, training)
    else:
        scheduled_operations = _interleaved_operations(groups_by_stage, inputs_by_stage, count, training)
    return StepPlan(inputs=inputs_by_stage, operations=tuple(scheduled_operations))
