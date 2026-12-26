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
"""Regression tests for the ported workload cost models."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch

from hyper_parallel.data.distributed import (
    BackboneFlopsConfig, CausalAttentionCostModel, DefaultCostModel, PackedCausalAttentionCostModel,
    SampleKey, SampleMetadata, WorkloadCost, packed_causal_metadata_from_offsets, packed_causal_text_metadata,
)
from hyper_parallel.data.distributed.balancing_algorithm import FeasibleLPTBalancingAlgorithm
from hyper_parallel.data.distributed.cost_model import resolve_cost_model
from hyper_parallel.data.distributed.planner import DynamicPackingPlanner


def _backbone_config() -> BackboneFlopsConfig:
    """Return a small one-layer dense backbone with explicit dimensions."""
    return BackboneFlopsConfig(
        hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16,
        mlp_layer_types=("dense",), kv_lora_rank=4, q_lora_rank=None,
        qk_nope_head_dim=2, qk_rope_head_dim=2, v_head_dim=4,
    )


class TestCostModel(unittest.TestCase):
    """Verify explicit model configuration, overrides, and backbone estimates."""

    def test_intact_causal_pack_window(self) -> None:
        """Feature: Full packed records with explicit boundaries.
        Description: Compare intact packs at equal lengths and check repeated terminal offsets.
        Expectation: Only independent causal pairs count and the gain gate rejects small gains.
        """
        cost = PackedCausalAttentionCostModel()
        ids = torch.empty(8, dtype=torch.long)
        offsets = ([0, 8], [0, 2, 4, 6, 8, 8], [0, 7, 8], [0, 4, 8])
        samples = tuple(replace(packed_causal_text_metadata({"input_ids": ids, "cu_seq_lens": bounds}),
                                key=SampleKey(i % 2, i)) for i, bounds in enumerate(offsets))
        self.assertEqual([cost(s).llm for s in samples], [36, 12, 29, 20])
        self.assertEqual([packed_causal_metadata_from_offsets(row, 8).features for row in offsets],
                         [s.features for s in samples])
        with self.assertRaisesRegex(ValueError, "record length"):
            packed_causal_metadata_from_offsets(offsets[0], 16)
        planner = DynamicPackingPlanner(data_parallel_size=2, local_batch_size=1, seq_len=8, cost_model=cost)
        reference = [(s.key,) for s in samples]
        plans = planner.plan_window(samples, reference_bins=reference, step=0)
        self.assertEqual([[cost.llm for cost in p.rank_costs] for p in plans], [[36, 29], [20, 12]])
        planner.min_balance_gain = 0.5
        rejected = planner.plan_window(samples, reference_bins=reference, step=0)
        self.assertEqual([b[0].sample_keys for p in rejected for b in p.local_batches], reference)
        for bad in ([1, 8], [0, 1, 1, 8], [0, 8, 7, 8], [0, 7], [0.0, 8.0]):
            with self.assertRaisesRegex(ValueError, "cu_seq_lens"):
                packed_causal_text_metadata({"input_ids": ids, "cu_seq_lens": bad})
        with self.assertRaisesRegex(ValueError, "causal_pairs"):
            cost(SampleMetadata(8))
        with self.assertRaisesRegex(ValueError, "full records"):
            planner.plan_window((replace(samples[0], pack_tokens=7), *samples[1:]), reference_bins=reference, step=0)

    def test_full_record_heap_matches_lpt_and_gain_gate(self) -> None:
        """Feature: Intact multi-record placement.
        Description: Replay tied costs and repeated dataset indices against constrained LPT.
        Expectation: Slot order and costs agree, and an exact gain tie preserves the original batches.
        """
        pairs = (36, 36, 8, 8, 29, 29, 12, 12)
        samples = tuple(SampleMetadata(8, features={"causal_pairs": cost}, packing_costs={"rows": 8},
                                       key=SampleKey(0, index // 2, index)) for index, cost in enumerate(pairs))
        reference = tuple((item.key,) for item in samples)
        options = {
            "data_parallel_size": 2, "local_batch_size": 2, "seq_len": 8,
            "cost_model": PackedCausalAttentionCostModel(),
        }
        planner = DynamicPackingPlanner(**options)
        constrained = DynamicPackingPlanner(**options, packing_budgets={"rows": 8})
        plans = planner.plan_window(tuple(reversed(samples)), reference_bins=reference, step=7)
        self.assertEqual(plans, constrained.plan_window(samples, reference_bins=reference, step=7))
        self.assertEqual(planner.last_balance_decision, constrained.last_balance_decision)
        self.assertEqual([p.step for p in plans], [7, 8])
        self.assertEqual([k.global_sample_position for p in plans for k in p.selected_keys], [0, 2, 1, 3, 4, 6, 5, 7])
        planner.min_balance_gain = 45 / 130
        original = planner.plan_window(samples, reference_bins=reference, step=7)
        self.assertFalse(planner.last_balance_decision["accepted"])
        self.assertEqual([k.global_sample_position for p in original for k in p.selected_keys], list(range(8)))
        with self.assertRaisesRegex(ValueError, "conserve every"):
            planner.plan_window(samples, reference_bins=reference[:-1] + reference[:1], step=0)
        with self.assertRaisesRegex(ValueError, "packing_costs"):
            constrained.plan_window((replace(samples[0], packing_costs={}), *samples[1:]),
                                    reference_bins=reference, step=0)

    def test_full_records_respect_custom_assignment(self) -> None:
        """Feature: Custom LPT policies.
        Description: Supply a policy that keeps the reference even with an available improvement.
        Expectation: Full records still follow the supplied assignment.
        """
        class KeepOrder(FeasibleLPTBalancingAlgorithm):
            """Keep the reader's order."""

            def assign(self, samples: tuple, *, reference_bins: tuple, **kwargs: object) -> tuple:
                """Return the original batches."""
                del samples, kwargs
                return reference_bins

        samples = tuple(SampleMetadata(8, features={"causal_pairs": cost}, key=SampleKey(0, index))
                        for index, cost in enumerate((36, 36, 8, 8)))
        planner = DynamicPackingPlanner(
            data_parallel_size=2, local_batch_size=2, seq_len=8,
            cost_model=PackedCausalAttentionCostModel(), balancing_algorithm=KeepOrder(),
        )
        plan = planner.plan(samples, reference_bins=[(s.key,) for s in samples], step=0)
        self.assertEqual(plan.selected_keys, tuple(s.key for s in samples))
        self.assertFalse(planner.last_balance_decision["accepted"])

    def test_causal_square_cost_and_relative_gain_exclude_linear_terms(self) -> None:
        """Feature: Normalized causal Attention cost.
        Description: Plan unequal document groups using the square-cost model.
        Expectation: Rank costs and relative gain include PAD squares and exclude linear terms.
        """
        lengths = (6, 6, 2, 2, 2, 2)
        samples = tuple(SampleMetadata(length, key=SampleKey(0, index))
                        for index, length in enumerate(lengths))
        reference = ((samples[0].key, samples[1].key), tuple(item.key for item in samples[2:]))
        planner = DynamicPackingPlanner(
            data_parallel_size=2, local_batch_size=1, seq_len=12, cost_model=CausalAttentionCostModel(),
        )
        plan = planner.plan(samples, reference_bins=reference, step=0)
        self.assertEqual([cost.llm for cost in plan.rank_costs], [48, 48])
        self.assertEqual(planner.last_balance_decision["original_objective"], 72)
        self.assertEqual(planner.last_balance_decision["accepted_objective"], 48)
        self.assertAlmostEqual(planner.last_balance_decision["relative_gain"], (72 - 48) / 72)
        with self.assertRaisesRegex(ValueError, "causal text"):
            CausalAttentionCostModel()(SampleMetadata(4, features={"P": 2, "D": 2}))

    def test_gain_gate_rejects_document_gain_that_increases_padding_cost(self) -> None:
        """Feature: Padding-aware acceptance gate.
        Description: Propose a layout with lower source cost but higher padded cost.
        Expectation: The planner rejects the layout and reports negative relative gain.
        """
        samples = tuple(SampleMetadata(length, key=SampleKey(0, index))
                        for index, length in enumerate((1, 1, 1, 1, 2)))
        reference = (tuple(item.key for item in samples[2:]), tuple(item.key for item in samples[:2]))
        candidate = ((samples[4].key,), tuple(item.key for item in samples[:4]))
        policy = SimpleNamespace(
            assign=lambda *_, **__: candidate, objective=lambda costs: max(cost.llm for cost in costs),
            objective_name="makespan",
        )
        planner = DynamicPackingPlanner(
            data_parallel_size=2, local_batch_size=1, seq_len=12,
            cost_model=CausalAttentionCostModel(), balancing_algorithm=policy,
        )
        plan = planner.plan(samples, reference_bins=reference, step=0)
        self.assertEqual(tuple(batch[0].sample_keys for batch in plan.local_batches), reference)
        self.assertEqual([cost.llm for cost in plan.rank_costs], [70, 102])
        self.assertEqual(planner.last_balance_decision["candidate_objective"], 104)
        self.assertFalse(planner.last_balance_decision["accepted"])
        self.assertAlmostEqual(planner.last_balance_decision["relative_gain"], -2 / 102)

    def test_padding_is_charged_per_pack_for_multiple_local_packs(self) -> None:
        """Feature: Rank-local multi-pack cost.
        Description: Keep two independently padded packs on each rank.
        Expectation: Each PAD segment contributes its own squared length.
        """
        samples = tuple(SampleMetadata(length, key=SampleKey(0, index))
                        for index, length in enumerate((2, 3, 4, 5)))
        reference = tuple((item.key,) for item in samples)
        policy = SimpleNamespace(
            assign=lambda *_, **__: reference, objective=lambda costs: max(cost.llm for cost in costs),
            objective_name="makespan",
        )
        planner = DynamicPackingPlanner(
            data_parallel_size=2, local_batch_size=2, seq_len=12,
            cost_model=CausalAttentionCostModel(), balancing_algorithm=policy,
        )
        plan = planner.plan(samples, reference_bins=reference, step=0)
        self.assertEqual([cost.llm for cost in plan.rank_costs], [194, 154])

    def test_default_requires_model_configuration(self) -> None:
        """Feature: Explicit default cost configuration.
        Description: Construct the FLOPs model without model dimensions.
        Expectation: Missing dimensions are rejected rather than using arbitrary costs.
        """
        with self.assertRaisesRegex(ValueError, "model_config"):
            DefaultCostModel(None)

    def test_custom_cost_model_does_not_require_model_configuration(self) -> None:
        """Feature: Custom workload model.
        Description: Resolve a metadata-based callback without backbone dimensions.
        Expectation: The callback retains the explicitly provided stage costs.
        """
        cost = WorkloadCost(io=1, encoder=2, llm=3)
        metadata = SampleMetadata(pack_tokens=4, cost=cost)

        model = resolve_cost_model(lambda sample: sample.cost, None)
        self.assertEqual(model(metadata), cost)

    def test_backbone_estimate_preserves_token_footprint(self) -> None:
        """Feature: Backbone workload estimation.
        Description: Evaluate projection, MLP and attention costs from sample dimensions.
        Expectation: Estimated cost is correct without changing the physical token footprint.
        """
        model = DefaultCostModel(_backbone_config())
        metadata = SampleMetadata(pack_tokens=4, features={"P": 2, "D": 2})

        self.assertEqual(model.forward_flops(metadata), 5184.0)
        self.assertEqual(model(metadata), WorkloadCost(llm=15552.0))
        self.assertEqual(metadata.pack_tokens, 4)

    def test_backbone_rejects_boolean_noninteger_and_nonpositive_dimensions(self) -> None:
        """Feature: Backbone configuration validation.
        Description: Supply boolean, noninteger and nonpositive hidden sizes.
        Expectation: Invalid dimensions raise a descriptive ValueError.
        """
        config = _backbone_config()
        for value in (True, False, 8.0, 0, -1):
            with self.subTest(hidden_size=value), self.assertRaisesRegex(ValueError, "hidden_size"):
                replace(config, hidden_size=value)
