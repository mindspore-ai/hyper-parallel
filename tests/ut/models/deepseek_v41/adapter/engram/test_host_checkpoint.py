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
"""Host DCP checkpoints restore live CPU storage and sparse optimizer state."""

import hashlib
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.components.checkpoint.dcp_checkpointer import initialize_optimizer_state, _ModelStrictLoadPlanner
from hyper_parallel.core.distributed_checkpoint.utils import flatten_state_dict
from hyper_parallel.core.fully_shard.api import HSDPModule
from hyper_parallel.core.distributed_checkpoint.consistency_check import validate_consistency_reports
from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.components.modules.engram.host_state import HostEngramState
from hyper_parallel.components.modules.engram.host_optimizer import HostSparseOptimizerCoordinator
from hyper_parallel.components.checkpoint.config import CheckpointingConfig
from hyper_parallel.core.distributed_checkpoint.filesystem_storage import FileSystemReader, FileSystemWriter
from hyper_parallel.core.distributed_checkpoint.api import load, save
from hyper_parallel.core.distributed_checkpoint.standard_planner import StandardSavePlanner
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.trainer.callbacks.checkpoint_callback import CheckpointerCallback
from hyper_parallel.trainer.state import TrainerState
from tests.common.engram_family import mock_vp_group


def _save(payload: dict, root: Path) -> None:
    """Exercise the real DCP save with only rank discovery mocked."""
    with patch("hyper_parallel.core.distributed_checkpoint.api.dist.get_rank", return_value=0), \
            patch("hyper_parallel.core.distributed_checkpoint.api.dist.get_world_size", return_value=1), \
            patch("hyper_parallel.core.distributed_checkpoint.api.dist.barrier"):
        payload = dict(payload)
        save(payload, checkpoint_id=root, planner=StandardSavePlanner())


def _state(vp_rank: int = 0, vp_size: int = 1, physical_rows: int = 16, logical_rows: int = 15,
           assets_path=None) -> HostEngramState:
    """Build a CPU owner with nonzero sparse moments and a stable Parameter."""
    model = torch.nn.Module()
    if assets_path is not None:
        model.config = SimpleNamespace(engram_assets_path=assets_path)
    model.embed = HostEngramTable(
        source_weight=torch.nn.Parameter(torch.empty((physical_rows, 2), device="meta")), logical_rows=logical_rows,
    )
    model.embed.weight = torch.nn.Parameter(torch.empty((physical_rows // vp_size, 2), device="meta"))
    model.embed.bind_planned_shard(vp_rank=vp_rank, vp_size=vp_size, vp_group=mock_vp_group(vp_size, vp_rank))
    torch.utils.swap_tensors(model.embed.weight, torch.nn.Parameter(torch.zeros((physical_rows // vp_size, 2))))
    state = HostEngramState(model, {"embed": model.embed}, None)
    state.sparse_optimizer = torch.optim.SparseAdam([model.embed.weight], lr=0.1)
    state.sparse_optimizer.state[model.embed.weight] = {
        "step": 7, "exp_avg": torch.full_like(model.embed.weight, 2),
        "exp_avg_sq": torch.full_like(model.embed.weight, 3),
    }
    model.dense = torch.nn.Parameter(torch.ones(2, 2))
    dense = ChainedOptimizer(model, {"dense": AdamW([model.dense], lr=0.01)})
    state.optimizer = HostSparseOptimizerCoordinator(dense, state.sparse_optimizer, state.tables)
    return state


def _owner_values(full, table):
    """Project logical rows into the current owner's physical storage with zero padding."""
    result = torch.zeros_like(table.weight)
    rows = max(0, min(table.rows_per_owner, table.logical_rows - table.global_row_start))
    result[:rows].copy_(full[table.global_row_start:table.global_row_start + rows].detach())
    return result


def _payload(state, root, step=7):
    """Collect model and optimizer state for a DCP checkpoint."""
    del root, step
    return {"model": state.model.state_dict(), "optimizer": state.optimizer.state_dict()}


def _restore(state, root, weights_only=False, enable_consistency_check=False):
    """Restore model and optional optimizer state through the DCP planner."""
    if not weights_only:
        initialize_optimizer_state(state.optimizer)
    payload = {"model": state.model.state_dict()}
    if not weights_only:
        payload["optimizer"] = state.optimizer.state_dict()
    load(payload, checkpoint_id=root, no_dist=True,
         planner=_ModelStrictLoadPlanner(), enable_consistency_check=enable_consistency_check)
    state.model.load_state_dict(payload["model"])
    if weights_only:
        state.optimizer.reload_model_params()
    else:
        state.optimizer.load_state_dict(payload["optimizer"])


def _save_owner_states(states, root):
    """Write real DCP shards from simulated VP owners without a process group."""
    planners, writers, plans = [], [], []
    for rank, state in enumerate(states):
        payload = {"model": state.model.state_dict(), "optimizer": state.optimizer.state_dict()}
        planner = StandardSavePlanner(enable_plan_caching=False)
        planner.configure_planner(payload, rank=rank, is_coordinator=rank == 0)
        writer = FileSystemWriter(root)
        writer.configure_writer(rank=rank, is_coordinator=rank == 0)
        plans.append(planner.build_local_plan())
        planners.append(planner)
        writers.append(writer)
    validate_consistency_reports([planner.build_consistency_report() for planner in planners])
    results = []
    for planner, writer in zip(planners, writers):
        plan, metadata = planner.build_global_plan(plans)
        results.append(writer.execute_write(plan, planner))
    writers[0].finalize_checkpoint(metadata, results)


class TestHostCheckpoint(unittest.TestCase):
    """Exercise real DCP metadata and storage without a process group."""

    def setUp(self):
        StandardSavePlanner.cached_save_result.clear()

    def test_callback_saves_and_loads_dense_and_host_in_one_dcp(self) -> None:
        """Run the complete callback lifecycle with one save, one load and one metadata file."""
        state = _state()
        state.model.dense = torch.nn.Parameter(torch.full((2, 2), 4.0))
        state.model._hp_external_state = state
        dense = ChainedOptimizer(state.model, {"dense": AdamW([state.model.dense], lr=0.01)})
        state.optimizer = HostSparseOptimizerCoordinator(dense, state.sparse_optimizer, state.tables)
        with tempfile.TemporaryDirectory() as directory:
            trainer = SimpleNamespace(
                model=state.model, optimizer=state.optimizer, mesh=SimpleNamespace(pp_size=1),
                config=SimpleNamespace(checkpoint=CheckpointingConfig(checkpoint_dir=directory),
                                       model_init_dtype="float32"),
                state=TrainerState(global_step=7, epoch=0), lr_scheduler=None,
                train_dataloader=None, data_iterator=None, train_steps=10, model_integration=None,
            )
            callback = CheckpointerCallback(trainer)
            with patch("hyper_parallel.core.distributed_checkpoint.api.dist.get_rank", return_value=0), \
                    patch("hyper_parallel.core.distributed_checkpoint.api.dist.get_world_size", return_value=1), \
                    patch("hyper_parallel.core.distributed_checkpoint.api.dist.barrier"), \
                    patch.object(callback.checkpointer, "save", wraps=callback.checkpointer.save) as saved, \
                    patch.object(callback.checkpointer, "load", wraps=callback.checkpointer.load) as loaded:
                callback._save_checkpoint(trainer.state)
                root = Path(directory) / "global_step_7"
                self.assertEqual(list(root.rglob(".metadata")), [root / ".metadata"])
                self.assertFalse((root / "engram_host").exists())
                self.assertFalse((root / "engram_host_schema.json").exists())
                metadata = FileSystemReader(root).load_metadata()
                self.assertFalse(hasattr(metadata, "extensions"))
                self.assertNotIn("model.embed._extra_state.format_version", metadata.state_dict_metadata)
                self.assertIn("model.embed._extra_state.assets_digest", metadata.state_dict_metadata)
                self.assertFalse(any(key.startswith("metadata_extensions.") for key in metadata.state_dict_metadata))
                self.assertIn("model.dense", metadata.state_dict_metadata)
                self.assertIn("model.embed.weight", metadata.state_dict_metadata)
                self.assertIn("optimizer.host_sparse.state.embed.exp_avg", metadata.state_dict_metadata)
                with torch.no_grad():
                    state.model.dense.zero_()
                    state.model.embed.weight.fill_(8)
                moments = state.sparse_optimizer.state[state.model.embed.weight]
                moments["step"] = 0
                moments["exp_avg"].zero_()
                callback._restore_from = str(root)
                callback._load_checkpoint()
                saved.assert_called_once()
                loaded.assert_called_once()
        torch.testing.assert_close(state.model.dense, torch.full((2, 2), 4.0))
        torch.testing.assert_close(state.model.embed.weight, torch.zeros(16, 2))
        self.assertEqual(moments["step"], 7)
        torch.testing.assert_close(moments["exp_avg"], _owner_values(torch.full((15, 2), 2.0), state.model.embed))

    def test_native_round_trip_preserves_parameter_and_moment_storage(self):
        """Restore a cold optimizer and later load into its existing moment storage."""
        state = _state()
        parameter = state.model.embed.weight
        expected = torch.arange(32).float().reshape(16, 2)
        with torch.no_grad():
            parameter.copy_(expected)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _save(_payload(state, root), root)
            metadata = FileSystemReader(root).load_metadata()
            self.assertIn("model.embed._extra_state.assets_digest", metadata.state_dict_metadata)
            self.assertEqual(metadata.state_dict_metadata["model.embed.weight"].size, (15, 2))
            state.sparse_optimizer.state.clear()
            with torch.no_grad():
                parameter.zero_()
            _restore(state, root)
            moments = state.sparse_optimizer.state[parameter]
            pointers = [tensor.data_ptr() for tensor in (parameter, moments["exp_avg"], moments["exp_avg_sq"])]
            state.sparse_optimizer.param_groups[0]["lr"] = 0.01
            moments["exp_avg"].zero_()
            _restore(state, root)
        self.assertIs(state.model.embed.weight, parameter)
        self.assertEqual(pointers, [tensor.data_ptr() for tensor in
                                  (parameter, moments["exp_avg"], moments["exp_avg_sq"])])
        torch.testing.assert_close(parameter, _owner_values(expected, state.model.embed))
        torch.testing.assert_close(moments["exp_avg"], _owner_values(torch.full((15, 2), 2.0), state.model.embed))
        torch.testing.assert_close(moments["exp_avg_sq"], _owner_values(torch.full((15, 2), 3.0), state.model.embed))
        self.assertEqual(moments["step"], 7)
        self.assertEqual(state.sparse_optimizer.param_groups[0]["lr"], 0.1)

    def test_save_before_first_update_is_lazy_and_weights_only_resets_optimizer(self):
        """Keep saving lazy and reset optimizer state after a weights-only restore."""
        state = _state()
        state.sparse_optimizer.state.clear()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _save(_payload(state, root), root)
            self.assertFalse(state.sparse_optimizer.state)
            _restore(state, root)
            self.assertFalse(state.optimizer.dense.optimizer.state)
            moments = state.sparse_optimizer.state[state.model.embed.weight]
            self.assertEqual(moments["step"], 0)
            moments["step"] = 3
            moments["exp_avg"].fill_(1)
            state.model.embed.pending_error = "stale gradient"
            _restore(state, root, weights_only=True)
            self.assertFalse(state.sparse_optimizer.state)
            self.assertIsNone(state.model.embed.pending_error)

    def test_missing_sparse_state_fails_before_writing_weights(self):
        """Reject missing sparse optimizer state before changing model weights."""
        for suffix in ("state.embed.step", "state.embed.exp_avg", "param_groups.0.lr"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as directory:
                state = _state()
                root = Path(directory)
                _save(_payload(state, root), root)
                metadata = FileSystemReader(root).load_metadata()
                del metadata.state_dict_metadata["optimizer.host_sparse." + suffix]
                (root / ".metadata").write_bytes(pickle.dumps(metadata))
                with torch.no_grad():
                    state.model.embed.weight.fill_(99)
                with self.assertRaisesRegex(RuntimeError, "missing|incomplete"):
                    _restore(state, root)
                torch.testing.assert_close(state.model.embed.weight, torch.full((16, 2), 99.0))

    def test_cached_save_refreshes_module_extra_state(self):
        """Refresh module extra state when the save plan is cached."""
        state = _state()
        first_digest = hashlib.sha256(b"first").hexdigest()
        second_digest = hashlib.sha256(b"second").hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "first", Path(directory) / "second"
            state.model.embed.assets_digest = first_digest
            _save(_payload(state, first), first)
            state.model.embed.assets_digest = second_digest
            with patch.object(StandardSavePlanner, "build_local_plan", side_effect=AssertionError("cache miss")):
                _save(_payload(state, second), second)
            for root, digest in ((first, first_digest), (second, second_digest)):
                restored = _state()
                restored.model.embed.assets_digest = digest
                _restore(restored, root)


    def test_two_owners_and_replicas_write_each_chunk_once(self):
        """Deduplicate replicas while persisting both owner chunks."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            planners, writers, plans = [], [], []
            for rank in range(4):
                state = _state(vp_rank=rank % 2, vp_size=2)
                owner = rank % 2
                with torch.no_grad():
                    state.model.embed.weight.fill_(owner + 1)
                payload = {"model": state.model.state_dict(), "optimizer": state.optimizer.state_dict()}
                planner = StandardSavePlanner(enable_plan_caching=False)
                planner.configure_planner(payload, rank=rank, is_coordinator=rank == 0)
                writer = FileSystemWriter(root)
                writer.configure_writer(rank=rank, is_coordinator=rank == 0)
                plans.append(writer.optimize_local_plan(planner.build_local_plan()))
                planners.append(planner)
                writers.append(writer)
            results = []
            for planner, writer in zip(planners, writers):
                plan, metadata = planner.build_global_plan(plans)
                plan = planner.finalize_plan(writer.optimize_global_plan(plan))
                results.append(writer.execute_write(plan, planner))
            writers[0].finalize_checkpoint(metadata, results)
            for key, entry in metadata.state_dict_metadata.items():
                if key == "model.embed.weight" or key.startswith("optimizer.host_sparse.state."):
                    self.assertEqual(len(entry.chunks), 1 if key.endswith(".step") else 2)
            for owner in range(2):
                state = _state(vp_rank=owner, vp_size=2)
                _restore(state, root)
                torch.testing.assert_close(state.model.embed.weight,
                                           _owner_values(torch.full((15, 2), float(owner + 1)), state.model.embed))
                self.assertEqual(state.sparse_optimizer.state[state.model.embed.weight]["step"], 7)

    def test_native_checkpoint_reshards_vp_and_continues_sparse_adam(self):
        """Split and merge owner rows while preserving moments and the next real update."""
        full_weight = torch.arange(30).float().reshape(15, 2)
        for saved_vp, restored_vp in ((1, 2), (2, 1), (2, 4), (4, 2)):
            with self.subTest(saved_vp=saved_vp, restored_vp=restored_vp), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                sources = [_state(owner, saved_vp) for owner in range(saved_vp)]
                for source in sources:
                    table = source.model.embed
                    values = _owner_values(full_weight, table)
                    with torch.no_grad():
                        table.weight.copy_(values)
                    source.sparse_optimizer.state[table.weight]["exp_avg"].copy_(_owner_values(full_weight + 1, table))
                    source.sparse_optimizer.state[table.weight]["exp_avg_sq"].copy_(
                        _owner_values(full_weight + 2, table))
                _save_owner_states(sources, root)
                reference = torch.nn.Parameter(full_weight.clone())
                optimizer = torch.optim.SparseAdam([reference], lr=0.1)
                optimizer.state[reference] = {"step": 7, "exp_avg": full_weight + 1, "exp_avg_sq": full_weight + 2}
                ids = torch.arange(restored_vp) * (16 // restored_vp)
                reference.grad = torch.sparse_coo_tensor(ids.unsqueeze(0), torch.ones(restored_vp, 2), (15, 2))
                optimizer.step()
                for owner in range(restored_vp):
                    target = _state(owner, restored_vp)
                    target.mesh_context = SimpleNamespace(pp_rank=1, tp_size=2, vp_size=restored_vp)
                    _restore(target, root)
                    table = target.model.embed
                    moments = target.sparse_optimizer.state[table.weight]
                    torch.testing.assert_close(table.weight, _owner_values(full_weight, table), rtol=0, atol=0)
                    torch.testing.assert_close(moments["exp_avg"],
                                               _owner_values(full_weight + 1, table), rtol=0, atol=0)
                    torch.testing.assert_close(moments["exp_avg_sq"],
                                               _owner_values(full_weight + 2, table), rtol=0, atol=0)
                    self.assertEqual(moments["step"], 7)
                    table.pending = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.ones(1, 2), table.weight.shape)
                    target.optimizer.state = "PREPARED"
                    target.optimizer.step()
                    torch.testing.assert_close(table.weight, _owner_values(reference, table), rtol=0, atol=0)
                    for name in ("exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(
                            moments[name], _owner_values(optimizer.state[reference][name], table), rtol=0, atol=0)
                    self.assertEqual(moments["step"], 8)

    def test_padding_changes_restore_logical_rows_and_continue(self):
        """Change padding and VP, including empty owners, without persisting padding data."""
        full = torch.arange(30).float().reshape(15, 2)
        cases = ((1, 16, 2, 32), (2, 16, 2, 32), (2, 32, 1, 16),
                 (4, 32, 2, 16), (2, 16, 4, 32), (4, 16, 2, 32))
        for source_vp, source_rows, target_vp, target_rows in cases:
            with self.subTest(layout=(source_vp, source_rows, target_vp, target_rows)), \
                    tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / "source"
                sources = [_state(owner, source_vp, source_rows) for owner in range(source_vp)]
                for source in sources:
                    table = source.model.embed
                    count = max(0, min(table.rows_per_owner, 15 - table.global_row_start))
                    with torch.no_grad():
                        table.weight.fill_(999)
                        table.weight[:count].copy_(full[table.global_row_start:table.global_row_start + count])
                    moments = source.sparse_optimizer.state[table.weight]
                    moments["step"] = 7
                    for name, values in (("exp_avg", full + 1), ("exp_avg_sq", full + 2)):
                        moments[name].fill_(888)
                        moments[name][:count].copy_(values[table.global_row_start:table.global_row_start + count])
                _save_owner_states(sources, root)
                metadata = FileSystemReader(root).load_metadata()
                for key in ("model.embed.weight", "optimizer.host_sparse.state.embed.exp_avg",
                            "optimizer.host_sparse.state.embed.exp_avg_sq"):
                    self.assertEqual(metadata.state_dict_metadata[key].size, (15, 2))
                reference = torch.nn.Parameter(full.clone())
                optimizer = torch.optim.SparseAdam([reference], lr=0.1)
                optimizer.state[reference] = {"step": 7, "exp_avg": full + 1, "exp_avg_sq": full + 2}
                ids = torch.tensor([owner * (target_rows // target_vp) for owner in range(target_vp)
                                    if owner * (target_rows // target_vp) < 15])
                reference.grad = torch.sparse_coo_tensor(ids.unsqueeze(0), torch.ones(ids.numel(), 2), (15, 2))
                optimizer.step()
                targets = []
                for owner in range(target_vp):
                    target = _state(owner, target_vp, target_rows)
                    table = target.model.embed
                    parameter = table.weight
                    with torch.no_grad():
                        parameter.fill_(-99)
                    _restore(target, root)
                    self.assertIs(table.weight, parameter)
                    moments = target.sparse_optimizer.state[parameter]
                    count = max(0, min(table.rows_per_owner, 15 - table.global_row_start))
                    self.assertEqual(moments["step"], 7)
                    torch.testing.assert_close(parameter, _owner_values(full, table), rtol=0, atol=0)
                    for name, values in (("exp_avg", full + 1), ("exp_avg_sq", full + 2)):
                        torch.testing.assert_close(moments[name], _owner_values(values, table), rtol=0, atol=0)
                    indices = torch.tensor([[0]]) if count else torch.empty((1, 0), dtype=torch.long)
                    values = torch.ones(1, 2) if count else torch.empty((0, 2))
                    table.pending = torch.sparse_coo_tensor(indices, values, parameter.shape)
                    target.optimizer.state = "PREPARED"
                    target.optimizer.step()
                    torch.testing.assert_close(parameter, _owner_values(reference, table), rtol=0, atol=0)
                    for name in ("exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(
                            moments[name], _owner_values(optimizer.state[reference][name], table), rtol=0, atol=0)
                    targets.append(target)
                saved_again = Path(directory) / "resaved"
                _save_owner_states(targets, saved_again)
                merged = _state()
                _restore(merged, saved_again)
                torch.testing.assert_close(merged.model.embed.weight, _owner_values(reference, merged.model.embed),
                                           rtol=0, atol=0)
                self.assertEqual(merged.sparse_optimizer.state[merged.model.embed.weight]["step"], 8)

    def test_divergent_steps_are_rejected_by_generic_consistency_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = [_state(owner, 2) for owner in range(2)]
            sources[1].sparse_optimizer.state[sources[1].model.embed.weight]["step"] = 8
            with self.assertRaisesRegex(ValueError, "replica contents differ: optimizer.host_sparse.state.embed.step"):
                _save_owner_states(sources, root)
            self.assertFalse((root / ".metadata").exists())

    def test_logical_shape_changes_are_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _save(_payload(_state(), root), root)
            target = _state(logical_rows=14)
            with torch.no_grad():
                target.model.embed.weight.fill_(99)
            with self.assertRaisesRegex(ValueError, "Size mismatch"):
                _restore(target, root)
            torch.testing.assert_close(target.model.embed.weight, torch.full((16, 2), 99.0))

    def test_module_extra_state_contains_only_asset_digest(self):
        state = _state(vp_rank=0, vp_size=2)
        payload = _payload(state, Path("unused"))
        self.assertNotIn("metadata_extensions", payload)
        self.assertEqual(payload["model"]["embed._extra_state"], {"assets_digest": ""})

    def test_state_dict_annotates_views_and_assign_loading_is_rejected(self):
        state = _state(vp_rank=1, vp_size=2)
        table = state.model.embed
        view = state.model.state_dict()["embed.weight"]
        self.assertEqual(view.data_ptr(), table.weight.data_ptr())
        self.assertEqual(view.chunk_info.chunk.offsets, (8, 0))
        self.assertFalse(hasattr(table.weight, "chunk_info"))
        with self.assertRaisesRegex(ValueError, "assign=False"):
            state.model.load_state_dict(state.model.state_dict(), assign=True)

    def test_fsdp_restore_honors_host_loading_and_checks_assets(self):
        """Restore logical views through FSDP without replacing live Host parameters."""
        state = _state(vp_rank=1, vp_size=2)
        table = state.model.embed
        parameter = table.weight
        payload = state.model.state_dict()
        with torch.no_grad():
            payload["embed.weight"].fill_(7)
            table.weight[-1].fill_(99)
        HSDPModule.load_state_dict(state.model, payload)
        self.assertIs(table.weight, parameter)
        self.assertIs(state.sparse_optimizer.param_groups[0]["params"][0], parameter)
        torch.testing.assert_close(table.weight[:-1], torch.full((7, 2), 7.0))
        torch.testing.assert_close(table.weight[-1], torch.zeros(2))
        payload["embed._extra_state"]["assets_digest"] = "different assets"
        with self.assertRaisesRegex(ValueError, "asset digest mismatch"):
            HSDPModule.load_state_dict(state.model, payload)
        with self.assertRaisesRegex(ValueError, "assign=False"):
            HSDPModule.load_state_dict(state.model, state.model.state_dict(), assign=True)

    def test_module_extra_state_does_not_require_version_adapters(self):
        with tempfile.TemporaryDirectory() as directory:
            source = _state()
            root = Path(directory)
            payload = _payload(source, root)
            payload["model"]["embed._extra_state"]["additional_field"] = "ignored"
            _save(payload, root)
            restored = _state()
            _restore(restored, root)
            torch.testing.assert_close(restored.model.embed.weight, torch.zeros(16, 2))

    def test_asset_identity_is_checked_during_module_loading(self):
        """Reject an asset digest mismatch during module state loading."""
        with tempfile.TemporaryDirectory() as directory:
            source = _state()
            source.model.embed.assets_digest = "saved assets"
            root = Path(directory)
            _save(_payload(source, root), root)
            target = _state()
            target.model.embed.assets_digest = "different assets"
            with torch.no_grad():
                target.model.embed.weight.fill_(99)
            with self.assertRaisesRegex(ValueError, "asset digest mismatch"):
                _restore(target, root)
            torch.testing.assert_close(target.model.embed.weight, torch.zeros(16, 2))

    def test_asset_padding_and_json_formatting_do_not_block_restore(self):
        """Accept equivalent assets despite padding or JSON formatting changes."""
        with tempfile.TemporaryDirectory() as directory:
            assets = {"token_map": [0, 1, 2], "primes": [[3, 5]], "multipliers": [1, 3],
                      "padded_num_embeddings": [16], "table_pad_multiple": 16}
            path = Path(directory) / "assets.json"
            path.write_text(json.dumps(assets, indent=2), encoding="utf-8")
            source = _state(assets_path=str(path))
            root = Path(directory) / "checkpoint"
            _save(_payload(source, root), root)
            assets.update(padded_num_embeddings=[32], table_pad_multiple=32)
            path.write_text(json.dumps(assets, sort_keys=True), encoding="utf-8")
            target = _state(physical_rows=32, assets_path=str(path))
            self.assertEqual(source.model.embed.assets_digest, target.model.embed.assets_digest)
            _restore(target, root)
            torch.testing.assert_close(target.model.embed.weight, torch.zeros(32, 2))
            assets["token_map"] = [1, 0, 2]
            path.write_text(json.dumps(assets), encoding="utf-8")
            wrong = _state(physical_rows=32, assets_path=str(path))
            with self.assertRaisesRegex(ValueError, "asset digest mismatch"):
                _restore(wrong, root)


    def test_incomplete_native_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            state = _state()
            root = Path(directory)
            _save(_payload(state, root), root)
            metadata = FileSystemReader(root).load_metadata()
            del metadata.state_dict_metadata["model.embed.weight"]
            (root / ".metadata").write_bytes(pickle.dumps(metadata))
            with self.assertRaisesRegex(RuntimeError, "missing.*model.embed.weight"):
                _restore(state, root)

    def test_missing_owner_chunk_is_rejected_before_writes(self):
        state = _state()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _save(_payload(state, root), root)
            metadata = FileSystemReader(root).load_metadata()
            metadata.state_dict_metadata["model.embed.weight"].chunks.clear()
            (root / ".metadata").write_bytes(pickle.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "coverage incomplete"):
                _restore(state, root, enable_consistency_check=True)

    def test_sparse_continuation_matches_uninterrupted_updates(self):
        """Continue ten real dense AdamW/SparseAdam updates from a fresh optimizer."""
        def step(state, index):
            ids = torch.tensor([index % 15, (index * 3) % 15, index % 15])
            rows = torch.nn.functional.embedding(ids, state.model.embed.weight, sparse=True)
            loss = (rows.sum() + state.model.dense.square().sum()) / (index + 1)
            loss.backward()
            state.model.embed.pending = state.model.embed.weight.grad.coalesce()
            state.optimizer.state = "PREPARED"
            state.optimizer.step()
            state.optimizer.zero_grad()
            return loss.detach()

        baseline = _state()
        baseline.sparse_optimizer.state.clear()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(2):
                step(baseline, index)
            _save(_payload(baseline, root, 2), root)
            resumed = _state()
            resumed.sparse_optimizer.state.clear()
            _restore(resumed, root)
            for index in range(2, 12):
                torch.testing.assert_close(step(baseline, index), step(resumed, index), rtol=0, atol=0)
                for target in ("model", "optimizer"):
                    left = baseline.model.state_dict() if target == "model" else baseline.optimizer.state_dict()
                    right = resumed.model.state_dict() if target == "model" else resumed.optimizer.state_dict()
                    flat_left, _ = flatten_state_dict(left)
                    flat_right, _ = flatten_state_dict(right)
                    self.assertEqual(flat_left.keys(), flat_right.keys())
                    for key, value in flat_left.items():
                        if isinstance(value, torch.Tensor):
                            torch.testing.assert_close(value, flat_right[key], rtol=0, atol=0)
                        else:
                            self.assertEqual(value, flat_right[key])

    def test_restore_rejects_dense_moments_absent_from_checkpoint(self):
        """Reject missing dense optimizer moments during restore planning."""
        for flatten in (False, True):
            with self.subTest(flatten=flatten), tempfile.TemporaryDirectory() as directory:
                state = _state()
                state.model.inactive = torch.nn.Parameter(torch.ones(2, 2))
                leaf = AdamW([state.model.dense, state.model.inactive], lr=0.01)
                state.optimizer = HostSparseOptimizerCoordinator(
                    ChainedOptimizer(state.model, {"dense": leaf}, flatten=flatten),
                    state.sparse_optimizer, state.tables,
                )
                state.model.dense.grad = torch.ones_like(state.model.dense)
                leaf.step()
                leaf.zero_grad()
                self.assertNotIn(state.model.inactive, leaf.state)
                root = Path(directory)
                payload = _payload(state, root)
                # Simulate an incomplete checkpoint without an explicit lazy marker.
                del payload["optimizer"]["_hp_lazy_state.inactive"]
                _save(payload, root)
                leaf.state.clear()
                before = state.model.embed.weight.detach().clone()
                with self.assertRaisesRegex(RuntimeError, "Checkpoint is incomplete.*inactive"):
                    _restore(state, root)
                torch.testing.assert_close(state.model.embed.weight, before)
