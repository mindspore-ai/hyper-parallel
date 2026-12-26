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
"""Load unpadded HF Engram tables into padded EP owner shards on CPU."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from hyper_parallel.components.checkpoint.quantized_hf_storage import QuantizedHuggingFaceStorageReader
from hyper_parallel.components.checkpoint.huggingface_checkpointer import HuggingFaceCheckpointer
from hyper_parallel.components.checkpoint import huggingface_load_planner as hf_loader
from hyper_parallel.components.checkpoint.load_groups import build_load_targets
from hyper_parallel.components.modules.engram import host_state
from hyper_parallel.components.modules.engram.host_source import allocate_owner_rows
from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.core.distributed_checkpoint.metadata import CHUNK_INFO
from hyper_parallel.models.external_state import ExternalLoadContext
from hyper_parallel.models._transformers.model_builder import _materialize_and_load_model
from tests.common.engram_family import mock_vp_group


def _owner_table(rank: int, logical_rows: int = 5) -> HostEngramTable:
    """Create one of four owner shards padded to sixteen physical rows."""
    table = HostEngramTable(
        source_weight=torch.nn.Parameter(torch.empty((16, 2), device="meta")), logical_rows=logical_rows,
    )
    table.weight = torch.nn.Parameter(torch.empty((4, 2), device="meta"))
    table.bind_planned_shard(vp_rank=rank, vp_size=4, vp_group=mock_vp_group(4, rank))
    return table


def _materialize_and_load(model, tables, context):
    """Allocate Host storage, then load all model weights through one HF checkpointer."""
    allocate_owner_rows(model, tables, context)
    payload = {"model": model}
    HuggingFaceCheckpointer(weights_mapping=context.weights_mapping).load(context.pretrained_path, payload)
    return frozenset(payload["load_report"].loaded_keys)


class TestHostSourcePadding(unittest.TestCase):
    """Preserve real rows, zero padding, and reject incompatible source shapes."""

    def test_target_collection_uses_public_state_dict_and_preserves_live_aliases(self) -> None:
        """Honor public state-dict hooks while retaining live aliases and filtering extra keys."""
        model = torch.nn.Module()
        model.embed = _owner_table(1)
        model.dense = torch.nn.Parameter(torch.ones(2, 2))
        model.alias = model.dense
        model.register_buffer("persistent", torch.ones(2))
        model.register_buffer("temporary", torch.zeros(2), persistent=False)
        allocate_owner_rows(model, {"embed": model.embed}, ExternalLoadContext(True, None, None))
        parameter = model.embed.weight

        def add_metadata(module, state_dict, prefix, metadata):
            del module, prefix, metadata
            state_dict["_extra_state"] = torch.ones(1)

        model.register_state_dict_post_hook(add_metadata)
        with patch.object(model, "state_dict", wraps=model.state_dict) as state_dict:
            targets = build_load_targets(model)
            state_dict.assert_called_once_with(keep_vars=True)
            state_dict.reset_mock()
            planner = hf_loader.HFLoadPlanner(model, weights_mapping=[])
            state_dict.assert_called_once_with(keep_vars=True)
        self.assertEqual(set(targets), {"dense", "persistent", "embed.weight", "alias"})
        self.assertIs(type(targets), dict)
        self.assertIs(targets["dense"], targets["alias"])
        self.assertIs(targets["dense"], model.dense)
        view = targets["embed.weight"]
        info = getattr(view, CHUNK_INFO)
        self.assertEqual(tuple(view.shape), (1, 2))
        self.assertEqual(tuple(info.global_shape), (5, 2))
        self.assertEqual(tuple(info.chunk.offsets), (4, 0))
        self.assertEqual(view.data_ptr(), parameter.data_ptr())
        self.assertFalse(hasattr(parameter, CHUNK_INFO))
        self.assertEqual(set(planner.state_dict_for_load()), {"dense", "persistent", "embed.weight"})

    def _check_owner_rows(self, quantized: bool, source_rows: int = 5) -> None:
        """Exercise real HF storage reads without creating a process group."""
        full = torch.arange(source_rows * 2, dtype=torch.float32).reshape(source_rows, 2)
        tensors = {"embed.weight": full.bfloat16()}
        if quantized:
            tensors = {
                "embed.weight": full.to(torch.float8_e4m3fn),
                "embed.weight_scale_inv": torch.ones(((source_rows + 1) // 2, 1)),
            }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_file(tensors, root / "model.safetensors")
            if quantized:
                (root / "config.json").write_text(json.dumps({
                    "quantization_config": {"quant_method": "fp8", "weight_block_size": [2, 2]},
                }), encoding="utf-8")
            for rank in range(4):
                with self.subTest(quantized=quantized, source_rows=source_rows, rank=rank):
                    model = torch.nn.Module()
                    model.embed = _owner_table(rank)
                    parameter = model.embed.weight
                    with patch.object(
                        QuantizedHuggingFaceStorageReader, "read_region",
                        autospec=True,
                        side_effect=QuantizedHuggingFaceStorageReader.read_region,
                    ) as read:
                        consumed = _materialize_and_load(
                            model, {"embed": model.embed}, ExternalLoadContext(True, directory, None),
                        )
                        if quantized:
                            count = max(0, min(4, 5 - rank * 4))
                            if count:
                                self.assertEqual(read.call_args.args[2:4], ((rank * 4, 0), (count, 2)))
                            else:
                                read.assert_not_called()
                    expected = torch.zeros((4, 2))
                    count = max(0, min(4, 5 - rank * 4))
                    expected[:count] = full[rank * 4:rank * 4 + count]
                    self.assertIs(model.embed.weight, parameter)
                    self.assertEqual(model.embed.weight.dtype, torch.float32)
                    self.assertEqual(model.embed.weight.device.type, "cpu")
                    self.assertEqual(consumed, frozenset({"embed.weight"}))
                    torch.testing.assert_close(model.embed.weight, expected, rtol=0, atol=0)

    def test_bf16_source_preserves_rows_and_zeros_tail(self) -> None:
        """Feature: BF16 HF loading; Description: Load every owner; Expectation: Zero padded rows."""
        self._check_owner_rows(quantized=False)

    def test_manifest_fragments_load_host_and_dense_through_the_shared_reader(self) -> None:
        """Load Host owners across fragment files without adding a Host reader or a second load."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full = torch.arange(10).float().reshape(5, 2)
            save_file({"dense": torch.full((2, 2), 9.0), "embed.weight": torch.full_like(full, -1)},
                      root / "model.safetensors")
            fragments = []
            for index, (start, stop) in enumerate(((0, 2), (2, 4), (4, 5))):
                file_name = f"part{index}.safetensors"
                save_file({"rows": full[start:stop].clone()}, root / file_name)
                fragments.append({"start": start, "rows": stop - start, "file": file_name, "key": "rows"})
            manifest = {"format_version": 1, "tables": {
                "embed.weight": {"shape": [5, 2], "fragments": fragments},
            }}
            (root / "engram_host_rows.json").write_text(json.dumps(manifest), encoding="utf-8")
            for rank in range(4):
                with self.subTest(rank=rank):
                    model = torch.nn.Module()
                    model.embed = _owner_table(rank)
                    model.dense = torch.nn.Parameter(torch.zeros((2, 2)))
                    parameter = model.embed.weight
                    allocate_owner_rows(model, {"embed": model.embed}, ExternalLoadContext(True, directory, None))
                    with (patch.object(hf_loader, "load", wraps=hf_loader.load) as load,
                          patch.object(model.embed, "set_extra_state") as extra):
                        HuggingFaceCheckpointer(loader="dcp").load(directory, {"model": model})
                    self.assertEqual(load.call_count, 1)
                    self.assertTrue(load.call_args.kwargs["no_dist"])
                    self.assertEqual(type(load.call_args.kwargs["storage_reader"]).__name__, "HuggingFaceStorageReader")
                    extra.assert_not_called()
                    self.assertIs(model.embed.weight, parameter)
                    self.assertTrue(parameter._is_hf_initialized)
                    expected = torch.zeros((4, 2))
                    rows = max(0, min(4, 5 - rank * 4))
                    expected[:rows].copy_(full[rank * 4:rank * 4 + rows])
                    torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
                    torch.testing.assert_close(model.dense, torch.full((2, 2), 9.0), rtol=0, atol=0)

    def test_quantized_source_reads_only_logical_overlap(self) -> None:
        """Feature: FP8 HF loading; Description: Read partial/empty owners; Expectation: No out-of-bounds reads."""
        self._check_owner_rows(quantized=True)

    def test_dense_and_host_share_one_reader_and_load_without_extra_state(self) -> None:
        """Load a complete model once, including an empty Host owner and quantized HF input."""
        for quantized in (False, True):
            for loader in ("dcp", "legacy"):
                for rank in (1, 3):
                    with self.subTest(quantized=quantized, loader=loader, rank=rank), \
                            tempfile.TemporaryDirectory() as directory:
                        full = torch.arange(10).float().reshape(5, 2)
                        tensors = {"dense": torch.full((2, 2), 3.0), "embed.weight": full.bfloat16()}
                        if quantized:
                            tensors["embed.weight"] = full.to(torch.float8_e4m3fn)
                            tensors["embed.weight_scale_inv"] = torch.ones((3, 1))
                            (Path(directory) / "config.json").write_text(json.dumps({
                                "quantization_config": {"quant_method": "fp8", "weight_block_size": [2, 2]},
                            }), encoding="utf-8")
                        save_file(tensors, Path(directory) / "model.safetensors")
                        model = torch.nn.Module()
                        model.embed = _owner_table(rank)
                        model.dense = torch.nn.Parameter(torch.zeros((2, 2)))
                        parameter = model.embed.weight
                        allocate_owner_rows(
                            model, {"embed": model.embed}, ExternalLoadContext(True, directory, None),
                        )
                        with patch.object(hf_loader, "load", wraps=hf_loader.load) as load, \
                                patch.object(model.embed, "set_extra_state") as extra:
                            HuggingFaceCheckpointer(loader=loader).load(directory, {"model": model})
                        self.assertEqual(load.call_count, 1)
                        self.assertEqual(set(load.call_args.args[0]), {"dense", "embed.weight"})
                        reader = load.call_args.kwargs["storage_reader"]
                        self.assertEqual(
                            isinstance(reader, QuantizedHuggingFaceStorageReader), quantized,
                        )
                        extra.assert_not_called()
                        self.assertIs(model.embed.weight, parameter)
                        self.assertTrue(parameter._is_hf_initialized)
                        expected = torch.zeros((4, 2))
                        if rank == 1:
                            expected[0].copy_(full[4])
                        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
                        torch.testing.assert_close(model.dense, torch.full((2, 2), 3.0))

    def test_incompatible_source_shape_is_rejected(self) -> None:
        """Feature: Shape validation; Description: Supply wrong rows/width; Expectation: Reject before loading."""
        for shape in ((4, 2), (6, 2), (5, 3), (16, 2)):
            with self.subTest(shape=shape), tempfile.TemporaryDirectory() as directory:
                save_file({"embed.weight": torch.zeros(shape)}, Path(directory) / "model.safetensors")
                model = torch.nn.Module()
                model.embed = _owner_table(0)
                with self.assertRaisesRegex(ValueError, "Shape mismatch.*embed.weight"):
                    _materialize_and_load(
                        model, {"embed": model.embed}, ExternalLoadContext(True, directory, None),
                    )

    def test_model_builder_loads_host_and_dense_together_and_requires_host_keys(self) -> None:
        """Exercise the real materialize/load entry without a separate Host reader or report."""
        for include_host in (True, False):
            with self.subTest(include_host=include_host), tempfile.TemporaryDirectory() as directory:
                model = torch.nn.Module()
                model.embed = _owner_table(1)
                model.dense = torch.nn.Parameter(torch.empty((2, 2), device="meta"))
                model._hp_external_state = host_state.HostEngramState(model, {"embed": model.embed}, None)
                full = torch.arange(10).float().reshape(5, 2)
                tensors = {"dense": torch.full((2, 2), 9.0)}
                if include_host:
                    tensors["embed.weight"] = full.bfloat16()
                save_file(tensors, Path(directory) / "model.safetensors")
                with patch.object(hf_loader, "load", wraps=hf_loader.load) as load:
                    if not include_host:
                        with self.assertRaisesRegex(RuntimeError, "did not load.*embed.weight"):
                            _materialize_and_load_model(
                                model, is_meta_device=True, device=torch.device("cpu"),
                                load_base_model=True, pretrained_path=directory, weights_mapping=None,
                            )
                        continue
                    result = _materialize_and_load_model(
                        model, is_meta_device=True, device=torch.device("cpu"),
                        load_base_model=True, pretrained_path=directory, weights_mapping=None,
                    )
                self.assertIs(result, model)
                self.assertEqual(load.call_count, 1)
                self.assertEqual(set(load.call_args.args[0]), {"dense", "embed.weight"})
                self.assertEqual(set(model._hp_checkpoint_load_report.loaded_keys), {"dense", "embed.weight"})
                expected = torch.zeros((4, 2))
                expected[0].copy_(full[4])
                torch.testing.assert_close(model.embed.weight, expected, rtol=0, atol=0)
                torch.testing.assert_close(model.dense, torch.full((2, 2), 9.0))



class TestHostWeightWarning(unittest.TestCase):
    """Check the advisory at the materialization entry without allocating large tables."""

    def test_warning_allows_real_owner_rows_to_materialize(self) -> None:
        """Exercise a warning followed by successful CPU allocation on a small table."""
        model = torch.nn.Module()
        model.embed = _owner_table(0)
        state = host_state.HostEngramState(model, {"embed": model.embed}, mesh_context=None)
        with (patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "1", "LOCAL_RANK": "0"}),
              patch.object(host_state, "_HOST_WEIGHT_WARNING_GIB", 0),
              self.assertLogs(host_state.logger, level="WARNING") as logs):
            state.materialize(ExternalLoadContext(False, None, None))
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(model.embed.weight.device.type, "cpu")

    def test_local_weights_warn_at_500_gib_only_on_local_rank_zero(self) -> None:
        """Check the inclusive threshold across two tables and eight workers."""
        local_workers = 8
        threshold_gib = 500
        element_bytes = torch.empty((), dtype=torch.float32).element_size()
        boundary_rows = threshold_gib * 1024**3 // (local_workers * element_bytes)
        for extra_rows, rank, expected_logs in ((-1, 0, 0), (0, 0, 1), (1, 0, 1), (0, 1, 0), (1, 1, 0)):
            with self.subTest(extra_rows=extra_rows, rank=rank):
                model = torch.nn.Module()
                for name, rows in (("first", boundary_rows // 2), ("second", boundary_rows // 2 + extra_rows)):
                    weight = torch.nn.Parameter(torch.empty((rows, 1), dtype=torch.float32, device="meta"))
                    model.add_module(name, HostEngramTable(source_weight=weight, logical_rows=rows))
                state = host_state.HostEngramState(model, dict(model.named_children()), mesh_context=None)
                env = {"LOCAL_WORLD_SIZE": str(local_workers), "LOCAL_RANK": str(rank)}
                # Stop at the allocator after observing the actual startup decision.
                with (patch.dict(os.environ, env), patch.object(host_state.logger, "warning") as warning,
                      patch.object(host_state, "allocate_owner_rows", side_effect=StopIteration) as allocate):
                    with self.assertRaises(StopIteration):
                        state.materialize(ExternalLoadContext(False, None, None))
                allocate.assert_called_once()
                self.assertEqual(warning.call_count, expected_logs)
                if expected_logs:
                    template, *args = warning.call_args.args
                    message = template % tuple(args)
                    expected_bytes = (boundary_rows + extra_rows) * local_workers * element_bytes
                    self.assertIn(f"{expected_bytes} bytes across {local_workers} local workers", message)
                    self.assertIn(f"{threshold_gib} GiB", message)
                    self.assertIn("host OOM", message)
                    self.assertIn("crash", message)
