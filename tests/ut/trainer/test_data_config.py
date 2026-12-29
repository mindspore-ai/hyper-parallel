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
"""Trainer DataLoader balancing configuration and serialization contracts."""

import unittest
from types import SimpleNamespace

import torch
import yaml
from torch.utils.data import default_collate

from hyper_parallel.data.batching import FixedBatchDataLoader, OmniPackingLoader, TokenBatchLoader, build_dataloader
from hyper_parallel.data.distributed import DistributedDataLoader, WorkloadCost
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.config.data import DataLoaderConfig
from hyper_parallel.trainer.config.resolver import ConfigResolutionError, replace_override_path, resolve_component


def _resolve(suffix: str) -> DataLoaderConfig:
    """Resolve a real YAML loader section without building a Dataset."""
    node = yaml.safe_load("_target_: hyper_parallel.data.batching.FixedBatchDataLoader\n" + suffix)
    return resolve_component(node, annotation=DataLoaderConfig, path="$.dataloader")


class TestFixedTrainingLoader(unittest.TestCase):
    """Check the Trainer's choice of tail policy with real loader targets."""

    def test_drop_last_unit_config(self) -> None:
        """YAML and CLI expose two concrete policies and always serialize the selected value."""
        original = _resolve("")
        self.assertEqual(original.to_dict()["drop_last_unit"], "micro_batch")
        updated = replace_override_path(original, ["drop_last_unit"], "global_batch", path="dataloader")
        self.assertNotIn("drop_last_unit", updated.target.to_dict())
        restored = resolve_component(updated.to_dict(), annotation=DataLoaderConfig, path="$.dataloader")
        self.assertEqual(restored.drop_last_unit, "global_batch")
        for value in ("auto", "null", "true", "batch"):
            with self.subTest(value=value), self.assertRaisesRegex(ConfigResolutionError, "dataloader.drop_last_unit"):
                _resolve(f"drop_last_unit: {value}")
        with self.assertRaisesRegex(ConfigResolutionError, "drop_last_unit"):
            replace_override_path(original, ["drop_last_unit"], "auto", path="dataloader")

    def test_global_batch_rejects_incompatible_loaders(self) -> None:
        """Reject incompatible requests instead of falling back to micro-batch tails."""
        for loader, source in (
            (FixedBatchDataLoader, iter(range(12))), (TokenBatchLoader, range(12)), (OmniPackingLoader, range(12)),
        ):
            with self.subTest(loader=loader), self.assertRaisesRegex(ValueError, "drop_last_unit"):
                build_dataloader(
                    SimpleNamespace(_target_=loader, drop_last_unit="global_batch"), datasets=(source, None, None),
                    collate_fn=list, mesh_context=SimpleNamespace(dp_size=2, dp_rank=0),
                    training_config=SimpleNamespace(micro_batch_size=2, global_batch_size=8, seed=42),
                )

    def test_cyclic_finite_training(self) -> None:
        """Keep only complete training steps with either cyclic shuffle policy."""
        for sharded in ("true", "false"):
            with self.subTest(sharded=sharded):
                loaders, samplers = build_dataloader(
                    _resolve(f"drop_last_unit: global_batch\nsampler_type: cyclic\ndata_sharding: {sharded}"),
                    datasets=(range(12), range(4), range(4)), collate_fn=list,
                    mesh_context=SimpleNamespace(dp_size=2, dp_rank=0),
                    training_config=SimpleNamespace(micro_batch_size=2, global_batch_size=8, seed=42),
                )
                self.assertEqual([sampler.drop_last_unit for sampler in samplers],
                                 ["global_batch", "micro_batch", "micro_batch"])
                self.assertEqual([len(list(loader)) for loader in loaders], [2, 1, 1])

    def test_drop_last_unit_only_affects_training(self) -> None:
        """Feature: Online Mapping and Offline fixed batches.
        Description: Train with two micro-batches per step and one spare micro-batch.
        Expectation: Only an explicit global_batch selection skips the spare micro-batch.
        """
        for source, options, expected in (
            ("online", "", [8, 9]), ("offline", "", [8, 9]),
            ("online", "drop_last_unit: micro_batch", [8, 9]),
            ("online", "drop_last_unit: global_batch", [0, 1]),
            ("offline", "drop_last_unit: global_batch", None),
        ):
            with self.subTest(source=source, options=options):
                config = SimpleNamespace(
                    dataset=SimpleNamespace(data_config={"max_seq_len": 8}), dataloader=_resolve(options),
                    training=SimpleNamespace(micro_batch_size=2, global_batch_size=8, seed=42),
                )
                trainer = SimpleNamespace(
                    config=config, mesh=SimpleNamespace(dp_size=2, dp_rank=0), default_seed=42,
                    train_dataset=range(12), valid_dataset=range(4), test_dataset=range(4),
                    collate_fn=list, model_config=None, _get_data_source_type=lambda source=source: source,
                )
                BaseTrainer._build_dataloader(trainer)
                batches = iter(trainer.train_dataloader)
                self.assertEqual(next(batches), [0, 1])
                self.assertEqual(next(batches), [4, 5])
                self.assertEqual(next(batches, None), expected)
                self.assertEqual(list(trainer.valid_dataloader), [[0, 1]])
                self.assertEqual(list(trainer.test_dataloader), [[0, 1]])


class TestDataLoaderBalanceConfig(unittest.TestCase):
    """Keep optional balance blocks separate from native DataLoader arguments."""

    def test_yaml_presence_and_round_trip(self) -> None:
        """Feature: Presence-based load balancing.
        Description: Resolve omitted, empty and populated YAML blocks, then serialize and reload.
        Expectation: Empty blocks enable balancing and omitted blocks stay absent on reload.
        """
        for suffix, expected in (
            ("", None), ("load_balance: {}", {}), ("load_balance:", {}),
            ("load_balance:\n  balance_window_size: 3\n  repack_sequences: true\n  pad_token_id: 151645",
             {"balance_window_size": 3, "repack_sequences": True, "pad_token_id": 151645}),
        ):
            with self.subTest(suffix=suffix):
                config = _resolve(suffix)
                self.assertEqual(config.load_balance, expected)
                self.assertNotIn("load_balance", config.target.to_dict())
                serialized = config.to_dict()
                self.assertEqual("load_balance" in serialized, expected is not None)
                restored = resolve_component(
                    yaml.safe_load(yaml.safe_dump(serialized)), annotation=DataLoaderConfig, path="$.dataloader",
                )
                self.assertEqual(restored.load_balance, expected)

    def test_scalar_balance_blocks_are_rejected(self) -> None:
        """Feature: Balancing block validation.
        Description: Use obsolete boolean switches and other scalar values.
        Expectation: Parsing reports the load_balance path instead of silently disabling balancing.
        """
        for value in ("true", "false", "1", "yes", "[]"):
            with self.subTest(value=value), self.assertRaisesRegex(ConfigResolutionError, "dataloader.load_balance"):
                _resolve(f"load_balance: {value}")

    def test_balance_options_support_config_overrides(self) -> None:
        """Feature: DataLoader balancing overrides.
        Description: Add a balance block or update its existing window option through the CLI resolver.
        Expectation: Overrides preserve the original config and appear in the saved loader block.
        """
        original = _resolve("")
        enabled = replace_override_path(
            original, ["load_balance"], {"balance_window_size": 3}, path="dataloader",
        )
        updated = replace_override_path(
            enabled, ["load_balance", "balance_window_size"], 5, path="dataloader",
        )
        self.assertIsNone(original.load_balance)
        self.assertEqual(enabled.load_balance, {"balance_window_size": 3})
        self.assertEqual(updated.to_dict()["load_balance"], {"balance_window_size": 5})

    def test_balance_cannot_override_sampler_policy(self) -> None:
        """A nested balance setting must not create a second source for the tail policy."""
        with self.assertRaisesRegex(ValueError, "drop_last_unit"):
            build_dataloader(
                _resolve("load_balance: {drop_last_unit: global_batch}"), datasets=(range(8), None, None),
                collate_fn=list, mesh_context=SimpleNamespace(dp_size=1, dp_rank=0, device_mesh=object()),
                training_config=SimpleNamespace(micro_batch_size=1, global_batch_size=4, seed=7),
                data_config={"max_seq_len": 4},
            )

    def test_empty_balance_block_selects_collective_loader(self) -> None:
        """Feature: YAML to DataLoader integration.
        Description: Consume a dataset containing one record beyond a complete global batch.
        Expectation: An empty balance block preserves the configured training tail policy.
        """
        records = [{"input_ids": torch.full((4,), index), "labels": torch.full((4,), index + 1)}
                   for index in range(5)]
        context = SimpleNamespace(
            dp_rank=0, dp_size=1, pp_size=1,
            device_mesh=SimpleNamespace(mesh_shape=(1,), mesh_dim_names=("dp",), rank_list=(0,)),
        )
        for suffix, policy, count in (
            ("", "", 5), ("load_balance: {}", "", 5),
            ("", "drop_last_unit: global_batch", 4), ("load_balance: {}", "drop_last_unit: global_batch", 4),
        ):
            with self.subTest(suffix=suffix, policy=policy):
                config = _resolve(f"{policy}\n{suffix}")
                loaders, samplers = build_dataloader(
                    config, datasets=(records, None, None), collate_fn=default_collate, mesh_context=context,
                    training_config=SimpleNamespace(micro_batch_size=1, global_batch_size=2, seed=7),
                    data_config={"max_seq_len": 4}, cost_model=lambda item: WorkloadCost(llm=item.pack_tokens),
                )
                loader = loaders[0]
                try:
                    self.assertIsInstance(loader, DistributedDataLoader if suffix else FixedBatchDataLoader)
                    self.assertEqual(samplers[0] is None, bool(suffix))
                    self.assertEqual([batch["input_ids"][0, 0].item() for batch in loader], list(range(count)))
                finally:
                    if isinstance(loader, DistributedDataLoader):
                        loader.close()
