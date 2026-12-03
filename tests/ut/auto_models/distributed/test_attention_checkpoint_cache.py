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


"""Opt-in attention checkpoint policy boundaries and parameter preservation."""

import unittest

import torch
from torch import nn

from hyper_parallel.core.activation_memory.api import CheckpointPolicy, checkpoint_wrapper
from hyper_parallel.distributed.activation_checkpoint import (
    attention_checkpoint_policy,
    configure_attention_checkpoint_cache,
)
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestAttentionCheckpointCache(unittest.TestCase):
    """Configure real CPU wrappers without distributed initialization."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_only_forward_attention_is_saved(self) -> None:
        """Feature: attention checkpoint cache.
        Description: Only forward attention is saved.
        Expectation: Backward, unrelated and unknown operators must never enter this cache."""
        saved = ["npu.npu_fusion_attention_v3.default", "aten._scaled_dot_product_flash_attention_for_cpu.default"]
        recomputed = ["npu.npu_fusion_attention_grad.default", "aten.mm.default", "unknown.attention.default"]
        for name in saved:
            self.assertIs(attention_checkpoint_policy(None, name), CheckpointPolicy.MUST_SAVE)
        for name in recomputed:
            self.assertIs(attention_checkpoint_policy(None, name), CheckpointPolicy.MUST_RECOMPUTE)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_prefix_configuration_preserves_model_and_parameters(self) -> None:
        """Feature: attention checkpoint cache.
        Description: Prefix configuration preserves model and parameters.
        Expectation: Selecting and reducing coverage only changes this policy's kwargs."""
        model = nn.Sequential(*(checkpoint_wrapper(nn.Linear(4, 4)) for _ in range(3)))
        before = {name: id(param) for name, param in model.named_parameters()}
        self.assertIs(configure_attention_checkpoint_cache(model, 2), model)
        self.assertIs(model[0].checkpoint_kwargs["policy_fn"], attention_checkpoint_policy)
        self.assertIs(model[1].checkpoint_kwargs["policy_fn"], attention_checkpoint_policy)
        self.assertNotIn("policy_fn", model[2].checkpoint_kwargs)
        configure_attention_checkpoint_cache(model, 1)
        self.assertNotIn("policy_fn", model[1].checkpoint_kwargs)
        self.assertEqual(before, {name: id(param) for name, param in model.named_parameters()})
        output = model(torch.randn(2, 4, requires_grad=True))
        output.sum().backward()
        self.assertTrue(all(param.grad is not None for param in model.parameters()))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_invalid_coverage_and_conflicts_do_not_partially_mutate(self) -> None:
        """Feature: attention checkpoint cache.
        Description: Invalid coverage and conflicts do not partially mutate.
        Expectation: Validate all selected regions before changing any of them."""
        model = nn.Sequential(*(checkpoint_wrapper(nn.Linear(4, 4)) for _ in range(2)))
        for count in (-1, 3, True, 1.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                configure_attention_checkpoint_cache(model, count)
        model[1].checkpoint_kwargs["context_fn"] = object()
        with self.assertRaisesRegex(ValueError, "existing selective"):
            configure_attention_checkpoint_cache(model, 2)
        self.assertNotIn("policy_fn", model[0].checkpoint_kwargs)
        self.assertNotIn("policy_fn", model[1].checkpoint_kwargs)
