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
"""Unit tests for the replacement activation-checkpoint YAML schema."""

import unittest

from hyper_parallel.trainer.config.parallelism import (
    ActivationCheckpointConfig,
    FullCheckpointConfig,
    FullExcludeRegionConfig,
    SelectiveCheckpointConfig,
)
from hyper_parallel.trainer.config.resolver import ConfigResolutionError, resolve_component


class ActivationCheckpointConfigTest(unittest.TestCase):
    """Validate normalization, mode requirements, and config-level conflicts."""

    def test_full_swap_inputs_round_trip(self) -> None:
        """Feature: Full checkpoint input swap configuration.

        Description: Resolve, serialize and reload omitted, false and true settings.
        Expectation: Only true appears in the serialized full config and every value round-trips.
        """
        for options in ({}, {"swap_inputs": False}, {"swap_inputs": True}):
            with self.subTest(options=options):
                config = resolve_component(
                    {"mode": "full", "full": {"recompute_layer": [1, 3], **options}},
                    annotation=ActivationCheckpointConfig,
                    path="$.activation_checkpoint",
                )
                enabled = options.get("swap_inputs", False)
                self.assertIs(config.full.swap_inputs, enabled)
                serialized = config.to_dict()
                expected = {"recompute_layer": [1, 3]}
                if enabled:
                    expected["swap_inputs"] = True
                self.assertEqual(serialized["full"], expected)
                restored = resolve_component(
                    serialized, annotation=ActivationCheckpointConfig, path="$.activation_checkpoint"
                )
                self.assertIs(restored.full.swap_inputs, enabled)

    def test_full_swap_inputs_requires_boolean(self) -> None:
        """Feature: Boolean validation of full checkpoint input swap.

        Description: Pass integers, strings and null to the resolver and the dataclass.
        Expectation: Both paths reject all non-boolean values.
        """
        for value in (1, 0, "true", "false", None):
            with self.subTest(value=value):
                with self.assertRaises(ConfigResolutionError):
                    resolve_component(
                        {"mode": "full", "full": {"recompute_layer": [0], "swap_inputs": value}},
                        annotation=ActivationCheckpointConfig,
                        path="$.activation_checkpoint",
                    )
                with self.assertRaisesRegex(ValueError, "swap_inputs.*bool"):
                    FullCheckpointConfig(recompute_layer=[0], swap_inputs=value)

    def test_resolver_normalizes_ranges_and_swap_options(self) -> None:
        """YAML ranges should become ordered tuples and preserve resource domains."""
        config = resolve_component(
            {
                "mode": "hybrid",
                "full": {
                    "recompute_layer": ["0-1"],
                    "exclude_region": {
                        "save": {"module_a": [0]},
                        "swap": {
                            "group_swap": False,
                            "cpu_pool": 512,
                            "module_b": ["0-1"],
                        },
                    },
                },
                "selective": {
                    "recompute": {"module_a": [2]},
                    "swap": {
                        "group_swap": True,
                        "cpu_pool": 256,
                        "module_b": [3],
                    },
                },
            },
            annotation=ActivationCheckpointConfig,
            path="$.activation_checkpoint",
        )

        self.assertEqual(config.full.recompute_layers, (0, 1))
        self.assertEqual(config.full.save_regions[0].layers, (0,))
        self.assertEqual(config.full.swap_regions[0].layers, (0, 1))
        self.assertFalse(config.full.group_swap)
        self.assertEqual(config.full.cpu_pool_mb, 512)
        self.assertTrue(config.selective.group_swap)
        self.assertEqual(config.selective.cpu_pool_mb, 256)

    def test_swap_defaults_group_swap_to_true(self) -> None:
        """Both trainer YAML swap sections should enable grouped swapping by default."""
        config = resolve_component(
            {
                "mode": "hybrid",
                "full": {
                    "recompute_layer": [0],
                    "exclude_region": {"swap": {"module_a": [0]}},
                },
                "selective": {"swap": {"module_b": [1]}},
            },
            annotation=ActivationCheckpointConfig,
            path="$.activation_checkpoint",
        )

        self.assertTrue(config.full.group_swap)
        self.assertTrue(config.selective.group_swap)
        self.assertTrue(config.to_dict()["full"]["exclude_region"]["swap"]["group_swap"])
        self.assertTrue(config.to_dict()["selective"]["swap"]["group_swap"])

    def test_resolver_normalizes_mixed_selective_recompute_targets(self) -> None:
        """Mixed lists should preserve layer and model target scopes."""
        config = resolve_component(
            {
                "mode": "hybrid",
                "full": {"recompute_layer": ["0-1"]},
                "selective": {
                    "recompute": [
                        {"mlp.gate": ["2-3"]},
                        "model.embed_tokens",
                        "lm_head",
                    ],
                },
            },
            annotation=ActivationCheckpointConfig,
            path="$.activation_checkpoint",
        )

        self.assertEqual(
            [(region.module_path, region.layers) for region in config.selective.recompute_regions],
            [("mlp.gate", (2, 3))],
        )
        self.assertEqual(
            [module.module_path for module in config.selective.recompute_modules],
            ["model.embed_tokens", "lm_head"],
        )
        self.assertEqual(
            config.to_dict()["selective"]["recompute"],
            [
                {"mlp.gate": [2, 3]},
                "model.embed_tokens",
                "lm_head",
            ],
        )
        round_trip = resolve_component(
            config.to_dict(),
            annotation=ActivationCheckpointConfig,
            path="$.activation_checkpoint",
        )
        self.assertEqual(round_trip.to_dict(), config.to_dict())

    def test_selective_recompute_mapping_shorthand_is_preserved(self) -> None:
        """Layer-only recompute mappings should retain their existing serialization."""
        config = SelectiveCheckpointConfig(recompute={"module_a": ["0-1"]})

        self.assertEqual(config.recompute_modules, ())
        self.assertEqual(config.to_dict()["recompute"], {"module_a": [0, 1]})

    def test_selective_recompute_list_rejects_invalid_or_duplicate_targets(self) -> None:
        """Mixed recompute lists should reject ambiguous and overlapping declarations."""
        invalid_values = (
            ([{"module_a": [0], "module_b": [1]}], "exactly one"),
            (["lm_head", "lm_head"], "duplicate model module path"),
            ([{"module_a": [0]}, {"module_a": [1]}], "duplicate layer-relative module path"),
            (["model", "model.embed_tokens"], "nested model targets"),
            ([123], "model module path string"),
        )
        for value, message in invalid_values:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, message):
                SelectiveCheckpointConfig(recompute=value)

    def test_off_requires_no_subconfiguration(self) -> None:
        """Off mode should be a valid standalone configuration."""
        config = ActivationCheckpointConfig(mode="off")
        self.assertEqual(config.to_dict(), {"mode": "off"})

    def test_full_defaults_to_no_subconfiguration(self) -> None:
        """Full mode should allow the runtime to discover and recompute every layer."""
        config = resolve_component(
            {"mode": "full"},
            annotation=ActivationCheckpointConfig,
            path="$.activation_checkpoint",
        )
        self.assertEqual(config.to_dict(), {"mode": "full"})

    def test_selective_and_hybrid_require_their_sections(self) -> None:
        """Selective and hybrid modes should retain their config validation."""
        with self.assertRaisesRegex(ValueError, "requires activation_checkpoint.selective"):
            ActivationCheckpointConfig(mode="selective")
        with self.assertRaisesRegex(ValueError, "requires activation_checkpoint.selective"):
            ActivationCheckpointConfig(
                mode="hybrid",
                full=FullCheckpointConfig(recompute_layer=[0]),
            )

    def test_layer_set_rejects_duplicates_and_invalid_ranges(self) -> None:
        """Duplicate, reversed, negative, boolean, and malformed layers should fail."""
        invalid_values = (
            ([0, "0-1"], "duplicate layer index 0"),
            (["3-1"], "reversed layer range"),
            ([-1], "negative layer index"),
            ([True], "boolean layer values"),
            ([""], "invalid layer range"),
        )
        for value, message in invalid_values:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, message):
                FullCheckpointConfig(recompute_layer=value)

    def test_pool_and_group_swap_types_are_strict(self) -> None:
        """Pool capacities and group flags should reject ambiguous YAML values."""
        for config in (SelectiveCheckpointConfig, FullExcludeRegionConfig):
            for value in (0, -1, True, 1.5, "512"):
                with self.subTest(config=config, cpu_pool=value), self.assertRaisesRegex(
                    ValueError, "positive integer"
                ):
                    config(swap={"cpu_pool": value, "module_a": [0]})
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "group_swap.*bool"):
                config(swap={"group_swap": 1, "module_a": [0]})

    def test_full_and_selective_conflicts_are_rejected(self) -> None:
        """Overlapping, nested, and out-of-full targets should fail early."""
        with self.assertRaisesRegex(ValueError, "outside.*recompute_layer"):
            ActivationCheckpointConfig(
                mode="full",
                full=FullCheckpointConfig(
                    recompute_layer=[0],
                    exclude_region=FullExcludeRegionConfig(save={"module_a": [1]}),
                ),
            )
        with self.assertRaisesRegex(ValueError, "save and.*swap conflict"):
            ActivationCheckpointConfig(
                mode="full",
                full=FullCheckpointConfig(
                    recompute_layer=[0],
                    exclude_region=FullExcludeRegionConfig(
                        save={"module_a": [0]},
                        swap={"module_a": [0]},
                    ),
                ),
            )
        with self.assertRaisesRegex(ValueError, "nested targets"):
            ActivationCheckpointConfig(
                mode="selective",
                selective=SelectiveCheckpointConfig(
                    recompute={"module_a": [0]},
                    swap={"module_a.child": [0]},
                ),
            )

    def test_selective_effectiveness_and_hybrid_disjointness(self) -> None:
        """Active selective targets must exist and hybrid layers must be disjoint."""
        with self.assertRaisesRegex(ValueError, "at least one"):
            ActivationCheckpointConfig(
                mode="selective",
                selective=SelectiveCheckpointConfig(swap={"cpu_pool": 512}),
            )
        with self.assertRaisesRegex(ValueError, r"overlap=\[1\]"):
            ActivationCheckpointConfig(
                mode="hybrid",
                full=FullCheckpointConfig(recompute_layer=["0-1"]),
                selective=SelectiveCheckpointConfig(recompute={"module_a": [1]}),
            )

    def test_legacy_fields_and_missing_mode_are_rejected(self) -> None:
        """The resolver should expose no compatibility layer for the old schema."""
        with self.assertRaisesRegex(ConfigResolutionError, "missing required.*mode"):
            resolve_component(
                {"full": {"recompute_layer": [0]}},
                annotation=ActivationCheckpointConfig,
                path="$.activation_checkpoint",
            )
        for legacy_field, legacy_value in (
            ("selection", {"source": "model_adapter_safe_regions", "layer_count": 1}),
            ("swap_inputs", True),
        ):
            with self.subTest(legacy_field=legacy_field), self.assertRaisesRegex(
                ConfigResolutionError,
                "unknown configuration fields",
            ):
                resolve_component(
                    {"mode": "full", legacy_field: legacy_value},
                    annotation=ActivationCheckpointConfig,
                    path="$.activation_checkpoint",
                )


if __name__ == "__main__":
    unittest.main()
