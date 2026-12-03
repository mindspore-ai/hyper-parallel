# Copyright 2025-2026 Huawei Technologies Co., Ltd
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


"""Verify opt-in layer coverage preserves legacy defaults and public routing."""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.distributed import activation_checkpoint as checkpoint
from hyper_parallel.models.adapter_spec import RecomputePolicy
from hyper_parallel.models._transformers.auto_model import HyperAutoModelForCausalLM
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
def test_pretrained_routes_selection_without_leaking_to_hf() -> None:
    """Feature: llama recompute selection.
    Description: Pretrained routes selection without leaking to hf.
    Expectation: Typed coverage reaches infrastructure instead of HF configuration."""
    selection = SimpleNamespace(source="model_adapter_safe_regions", layer_count=28)
    model = torch.nn.Linear(2, 2)
    target = "hyper_parallel.models._transformers.auto_model"
    with ExitStack() as stack:
        prepare = stack.enter_context(
            patch(target + "._prepare_pretrained_build", return_value=(None, None, None, True))
        )
        build = stack.enter_context(patch.object(HyperAutoModelForCausalLM, "_build_model", return_value=model))
        result = HyperAutoModelForCausalLM.from_pretrained(
            "/weights", distributed_setup=SimpleNamespace(mesh_context=None), activation_checkpoint_selection=selection
        )
    assert result is model
    assert build.call_args.kwargs["activation_checkpoint_selection"] is selection
    assert "activation_checkpoint_selection" not in prepare.call_args.args[-2]


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
def test_default_policy_and_explicit_selection() -> None:
    """Feature: llama recompute selection.
    Description: Default policy and explicit selection.
    Expectation: Absent or opt-out providers retain full behavior; explicit regions opt in."""
    pattern = ("model.layers.*",)
    opted_out = RecomputePolicy(region_patterns=pattern, auto_apply_full=False)
    explicit = SimpleNamespace(source="model_adapter_safe_regions", layer_count=28)
    cases = [
        (None, None, False),
        (RecomputePolicy(region_patterns=pattern), None, True),
        (opted_out, None, False),
        (opted_out, explicit, True),
    ]
    for policy, selection, region_expected in cases:
        model = torch.nn.Linear(2, 2)
        target = "hyper_parallel.distributed.activation_checkpoint"
        with ExitStack() as stack:
            stack.enter_context(patch(target + "._validate_activation_checkpoint_config"))
            stack.enter_context(patch(target + "._resolve_activation_checkpoint_containers", return_value=[]))
            stack.enter_context(patch(target + "._flatten_layer_container_infos", return_value=[]))
            stack.enter_context(patch(target + "._detect_kv_sharing_and_maybe_disable_cache", return_value=False))
            stack.enter_context(patch(target + "._adapter_recompute_spec", return_value=policy))
            full = stack.enter_context(patch(target + "._apply_full_checkpointing", return_value=None))
            regions = stack.enter_context(
                patch(target + "._apply_model_adapter_regions_checkpointing", return_value=model)
            )
            result = checkpoint._apply_activation_checkpointing(model, "full", selection=selection)
        assert result is model
        assert regions.called is region_expected
        assert full.called is not region_expected
