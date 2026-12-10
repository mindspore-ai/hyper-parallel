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
"""Builder contract: external reader resolution, option validation and single-pack collate."""

import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

from hyper_parallel.data.hulk2 import (
    DEFAULT_LOADER_TARGET,
    Hulk2PackedCollator,
    Hulk2PackedDataset,
    build_hulk2_packed_dataset,
    collate_hulk2_packed,
)

FAKE_MODULE = "hulk2_fake_reader"


class FakeOfflineReader:
    """Stand-in for the external packed reader, exposing the documented sample fields."""

    def __init__(self, manifest_path: str, batches_dir: str, **kwargs: object) -> None:
        """Record the builder inputs and serve one pack of ``seq_length`` tokens."""
        self.manifest_path = manifest_path
        self.batches_dir = batches_dir
        self.kwargs = kwargs
        seq_length = int(kwargs["seq_length"])
        tokens = torch.arange(1, seq_length + 1, dtype=torch.int64)
        labels = torch.cat((tokens[1:], torch.tensor([-100], dtype=torch.int64)))
        boundaries = torch.tensor([0, seq_length], dtype=torch.int32)
        # The trailing target is the ignored sentinel, so its source mask must be zero.
        loss_mask = torch.ones(seq_length, dtype=torch.float32)
        loss_mask[-1] = 0.0
        self.sample = {
            "tokens": tokens,
            "labels": labels,
            "loss_mask": loss_mask,
            "cu_seqlens": boundaries,
            "cu_seqlens_padded": boundaries.clone(),
            "length": torch.tensor(seq_length, dtype=torch.int64),
        }

    def __len__(self) -> int:
        """Return one packed sample."""
        return 1

    def __getitem__(self, index: int) -> dict[str, object]:
        """Return the single packed sample."""
        del index
        return self.sample


class MissingDependencyReader:
    """Emulate a reader module whose own import fails on a absent third-party package."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Raise the dependency error the builder must translate."""
        del args, kwargs
        raise ImportError("No module named 'omegaconf'", name="omegaconf")


class TestBuilderResolution(unittest.TestCase):
    """Verify how the builder imports and instantiates an external reader."""

    def setUp(self) -> None:
        """Create a dataset root with a manifest and one split directory."""
        # unittest has no scope-exit hook for setUp; addCleanup is the supported teardown,
        # so the directory is intentionally kept alive for the test body.
        self._tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        (self.root / "train.json").write_text("{}", encoding="utf-8")
        (self.root / "bsz_1_seq_8_global_shuf").mkdir()

    def _inject(self, name: str, reader: type) -> None:
        """Register a fake reader module for the duration of one test."""
        module = types.ModuleType(name)
        setattr(module, "Reader", reader)
        sys.modules[name] = module
        self.addCleanup(sys.modules.pop, name, None)

    def _config(self, **overrides: object) -> dict[str, object]:
        """Return a minimal valid builder config."""
        config: dict[str, object] = {
            "data_root": str(self.root),
            "split": "bsz_1_seq_8_global_shuf",
            "seq_length": 8,
            "vocab_size": 16,
        }
        config.update(overrides)
        return config

    def test_fake_reader_is_resolved_and_wrapped(self) -> None:
        self._inject(FAKE_MODULE, FakeOfflineReader)
        built = build_hulk2_packed_dataset(data_config=self._config(loader_target=f"{FAKE_MODULE}.Reader"))
        self.assertIsInstance(built, Hulk2PackedDataset)
        batch = built[0]
        self.assertEqual(tuple(batch["input_ids"].shape), (1, 8))
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 8])

    def test_colon_form_of_loader_target_is_accepted(self) -> None:
        self._inject(FAKE_MODULE, FakeOfflineReader)
        built = build_hulk2_packed_dataset(data_config=self._config(loader_target=f"{FAKE_MODULE}:Reader"))
        self.assertEqual(len(built), 1)

    def test_reader_receives_manifest_split_and_padding_options(self) -> None:
        self._inject(FAKE_MODULE, FakeOfflineReader)
        built = build_hulk2_packed_dataset(data_config=self._config(loader_target=f"{FAKE_MODULE}.Reader"))
        reader = built.hulk_dataset
        self.assertEqual(reader.manifest_path, str(self.root / "train.json"))
        self.assertEqual(reader.batches_dir, str(self.root / "bsz_1_seq_8_global_shuf"))
        self.assertEqual(reader.kwargs["seq_length"], 8)
        self.assertEqual(reader.kwargs["vocab_size"], 16)
        self.assertEqual(reader.kwargs["pad_id"], 0)

    def test_missing_reader_module_names_the_dependency(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot import packed reader module"):
            build_hulk2_packed_dataset(data_config=self._config(loader_target="hulk2_absent_module.Reader"))

    def test_message_mentions_pythonpath_instead_of_mutating_it(self) -> None:
        before = list(sys.path)
        with self.assertRaisesRegex(ValueError, "PYTHONPATH"):
            build_hulk2_packed_dataset(data_config=self._config(loader_target="hulk2_absent_module.Reader"))
        self.assertEqual(sys.path, before)

    def test_reader_attribute_missing_is_reported(self) -> None:
        module = types.ModuleType("hulk2_module_without_reader")
        sys.modules["hulk2_module_without_reader"] = module
        self.addCleanup(sys.modules.pop, "hulk2_module_without_reader", None)
        with self.assertRaisesRegex(ValueError, "does not define 'Reader'"):
            build_hulk2_packed_dataset(data_config=self._config(loader_target="hulk2_module_without_reader.Reader"))

    def test_reader_dependency_failure_is_not_masked(self) -> None:
        self._inject(FAKE_MODULE, MissingDependencyReader)
        with self.assertRaises(ImportError):
            build_hulk2_packed_dataset(data_config=self._config(loader_target=f"{FAKE_MODULE}.Reader"))

    def test_malformed_loader_target_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "loader_target must look like"):
            build_hulk2_packed_dataset(data_config=self._config(loader_target="nodots"))


class TestBuilderOptionValidation(unittest.TestCase):
    """Verify required options, the transform guard and the shared-geometry guard."""

    def setUp(self) -> None:
        """Create the root and register the fake reader module."""
        # Same rationale as above: addCleanup is the teardown hook unittest offers.
        self._tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        (self.root / "train.json").write_text("{}", encoding="utf-8")
        (self.root / "split").mkdir()
        module = types.ModuleType(FAKE_MODULE)
        module.Reader = FakeOfflineReader
        sys.modules[FAKE_MODULE] = module
        self.addCleanup(sys.modules.pop, FAKE_MODULE, None)

    def _config(self, **overrides: object) -> dict[str, object]:
        """Return a minimal valid builder config for this root."""
        config: dict[str, object] = {
            "data_root": str(self.root), "split": "split", "seq_length": 4, "vocab_size": 16,
            "loader_target": f"{FAKE_MODULE}.Reader",
        }
        config.update(overrides)
        return config

    def test_each_required_option_is_reported(self) -> None:
        for option in ("data_root", "split", "seq_length", "vocab_size"):
            with self.subTest(option=option):
                config = self._config()
                config.pop(option)
                with self.assertRaisesRegex(ValueError, f"requires dataset.data_config.{option}"):
                    build_hulk2_packed_dataset(data_config=config)

    def test_transform_is_rejected_not_ignored(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not accept a data transform"):
            build_hulk2_packed_dataset(data_config=self._config(), transform=object())

    def test_data_path_overrides_the_config_root(self) -> None:
        built = build_hulk2_packed_dataset(data_config=self._config(data_root="/absent/root"), data_path=self.root)
        self.assertEqual(len(built), 1)

    def test_missing_manifest_is_reported(self) -> None:
        (self.root / "train.json").unlink()
        with self.assertRaisesRegex(ValueError, "packed manifest not found"):
            build_hulk2_packed_dataset(data_config=self._config())

    def test_missing_split_directory_is_reported(self) -> None:
        with self.assertRaisesRegex(ValueError, "packed split directory not found"):
            build_hulk2_packed_dataset(data_config=self._config(split="absent_split"))

    def test_pad_to_length_below_sequence_length_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be >= seq_length"):
            build_hulk2_packed_dataset(data_config=self._config(seq_length=8, pad_to_length=4))

    def test_padding_options_reach_the_adapter(self) -> None:
        built = build_hulk2_packed_dataset(data_config=self._config(pad_to_length=8, keep_loss_mask=False))
        batch = built[0]
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 4, 8])
        self.assertNotIn("loss_mask", batch)

    def test_common_trainer_data_config_keys_are_not_rejected(self) -> None:
        config = self._config(
            max_seq_len=4,
            data_index_cache=False,
            no_shared_storage=True,
            eos_token_id=2,
            loss_mask_from_source=True,
            create_attention_mask_in_dataloader=True,
        )
        built = build_hulk2_packed_dataset(data_config=config)
        self.assertEqual(len(built), 1)

    def test_unknown_key_is_ignored_so_recipes_stay_compatible(self) -> None:
        built = build_hulk2_packed_dataset(data_config=self._config(project_specific_flag=True))
        self.assertEqual(len(built), 1)

    def test_unknown_owned_option_is_left_to_the_reader(self) -> None:
        # The builder owns only its documented keys; anything else is passed to the reader or
        # ignored, because ``data_config`` is shared with the Trainer.
        built = build_hulk2_packed_dataset(data_config=self._config(pad_to_lenght=8))
        self.assertEqual(len(built), 1)

    def test_default_loader_target_names_the_external_reader(self) -> None:
        self.assertEqual(DEFAULT_LOADER_TARGET, "offline_dataset.OfflinePretrainDataset")

    def test_reader_specific_loader_kwargs_are_forwarded(self) -> None:
        built = build_hulk2_packed_dataset(
            data_config=self._config(loader_kwargs={"masked_label_ids": [0, 2]}))
        self.assertEqual(built.hulk_dataset.kwargs["masked_label_ids"], [0, 2])

    def test_shared_geometry_keys_cannot_be_overridden_through_loader_kwargs(self) -> None:
        # seq_length / vocab_size / pad_id / source_root decide how the reader slices, masks
        # and pads the source; a second copy in loader_kwargs would let the reader and the
        # adapter disagree (e.g. a smaller reader vocab silently drops supervision).
        for key, value in (("seq_length", 8), ("vocab_size", 32), ("pad_id", 3),
                           ("source_root", "/data/source")):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, f"cannot override \\['{key}'\\]"):
                    build_hulk2_packed_dataset(data_config=self._config(loader_kwargs={key: value}))

    def test_several_shared_keys_are_reported_together(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot override"):
            build_hulk2_packed_dataset(
                data_config=self._config(loader_kwargs={"seq_length": 8, "pad_id": 1}))


class TestCollate(unittest.TestCase):
    """Verify the collate step forwards exactly one packed sample."""

    def test_single_pack_passes_through_unchanged(self) -> None:
        sample = {"input_ids": torch.zeros(1, 4, dtype=torch.int64)}
        self.assertIs(collate_hulk2_packed([sample]), sample)

    def test_multiple_samples_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires micro-batch 1 per pack"):
            collate_hulk2_packed([{"input_ids": torch.zeros(1, 4)}, {"input_ids": torch.zeros(1, 4)}])

    def test_empty_micro_batch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires micro-batch 1 per pack"):
            collate_hulk2_packed([])

    def test_collator_callable_matches_the_function(self) -> None:
        sample = {"input_ids": torch.zeros(1, 2, dtype=torch.int64)}
        self.assertIs(Hulk2PackedCollator()([sample]), sample)


if __name__ == "__main__":
    unittest.main()
