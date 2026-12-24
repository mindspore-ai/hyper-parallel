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
"""Module-independent checkpoint replica and N-D coverage consistency checks."""

from pathlib import Path
import tempfile
import pickle
import unittest
from unittest.mock import MagicMock, patch

import torch

from hyper_parallel.core.distributed_checkpoint import api, shared_storage_comm as staging, consistency_check
from hyper_parallel.core.distributed_checkpoint.async_persist import build_staged_state_dict
from hyper_parallel.core.distributed_checkpoint.consistency_check import (
    ConsistencyReport, validate_consistency_reports,
)
from hyper_parallel.core.distributed_checkpoint.metadata import (
    CHUNK_INFO, ChunkInfo, ChunkStorageMetadata, FlatChunkInfo, Metadata, TensorProperties, TensorStorageMetadata,
)
from hyper_parallel.core.distributed_checkpoint import standard_planner as planner_module


def _shard(data, shape, offsets):
    view = data.detach()
    setattr(view, CHUNK_INFO, ChunkInfo(ChunkStorageMetadata(offsets, tuple(view.shape)), shape))
    return view


def _report(state, rank=0):
    planner = planner_module.StandardSavePlanner()
    planner.configure_planner(state, rank=rank)
    return planner.build_consistency_report()


class TestCheckpointConsistency(unittest.TestCase):
    """Validate logical checkpoints without a process group or accelerator."""

    def setUp(self):
        planner_module.StandardSavePlanner.cached_save_result.clear()
        # The async staging tests reload their module and rebind its exchange enum.
        enum_patch = patch.object(api, "FileType", staging.FileType)
        enum_patch.start()
        self.addCleanup(enum_patch.stop)

    def test_optimizer_copies_follow_effective_dedup_size(self) -> None:
        """Check HSDP copies independently of additional replica axes and disk chunk coverage."""
        value = torch.ones(3)
        chunks = (ChunkStorageMetadata((0,), (3,)),)
        setattr(value, CHUNK_INFO, FlatChunkInfo(chunks, (3,), replica_axis_size=8, dedup_size=4))
        staged = build_staged_state_dict({"optimizer.moment": value})
        reports = [_report(staged, rank) for rank in range(4)]
        validate_consistency_reports(reports[:2])
        validate_consistency_reports(reports)
        validate_consistency_reports(reports[:1], require_complete=False)
        with self.assertRaisesRegex(ValueError, "replica count mismatch.*optimizer.moment.*multiple of 2"):
            validate_consistency_reports(reports[:1])
        with self.assertRaisesRegex(ValueError, "dedup_size=3"):
            _ = FlatChunkInfo(chunks, (3,), replica_axis_size=8, dedup_size=3).replica_count

    def test_replicas_compare_each_weight_moment_and_counter_independently(self):
        """Reject divergence in each replicated weight, moment, and step independently."""
        state = {"model.weight": torch.ones(2, 3),
                 "optimizer.exp_avg": torch.full((2, 3), 2.0), "optimizer.step": torch.tensor(7)}
        first = _report(state)
        validate_consistency_reports([first, _report(state, 1)])
        for key, value in state.items():
            with self.subTest(key=key):
                changed = dict(state)
                changed[key] = value + 1
                with self.assertRaisesRegex(ValueError, f"replica contents differ: {key}") as raised:
                    validate_consistency_reports([first, _report(changed, 1)])
                message = str(raised.exception)
                for detail in ("type=tensor", "reference_rank=0", "rank=1",
                               "expected_sha256=", "actual_sha256=", "offset="):
                    self.assertIn(detail, message)

    def test_parameter_group_values_also_compare_as_independent_leaves(self):
        with self.assertRaisesRegex(ValueError, "replica contents differ: optimizer.lr") as raised:
            validate_consistency_reports([_report({"optimizer.lr": 0.1}), _report({"optimizer.lr": 0.2}, 1)])
        for detail in ("type=bytes", "expected_sha256=", "actual_sha256="):
            self.assertIn(detail, str(raised.exception))

    def test_item_type_conflicts_name_both_payload_types(self):
        with self.assertRaisesRegex(ValueError, "expected_type=tensor, actual_type=bytes"):
            validate_consistency_reports([_report({"weight": torch.ones(2)}), _report({"weight": 1}, 1)])

    def test_local_payload_failures_name_the_item_type(self):
        for value, item_type in ((torch.ones(2), "tensor"), (1, "bytes")):
            with self.subTest(item_type=item_type):
                planner = planner_module.StandardSavePlanner()
                planner.configure_planner({"value": value}, rank=1)
                with patch.object(planner, "get_data", side_effect=RuntimeError("cannot read payload")):
                    report = planner.build_consistency_report()
                self.assertIn(f"type={item_type}", report.error)
                self.assertIn("fqn=value", report.error)

    def test_scalar_reports_carry_digests_and_survive_report_exchange(self):
        """Preserve scalar digests through shared-storage report exchange."""
        for value in (None, False, True, 0, 7, 0.1, "adamw", float("inf"), float("nan")):
            with self.subTest(value=value):
                first = _report({"value": value})
                second = _report({"value": value}, 1)
                self.assertIsNone(first.error)
                item, checksum = first.entries[0]
                self.assertIsNone(item.bytes_io_data)
                self.assertEqual(len(checksum), 64)
                restored = pickle.loads(pickle.dumps([first, second]))
                validate_consistency_reports(restored)

    def test_scalar_comparison_rejects_different_types_even_if_values_compare_equal(self):
        for first, second in ((True, 1), (1, 1.0), (None, "None")):
            with self.subTest(first=first, second=second):
                with self.assertRaisesRegex(ValueError, "actual_sha256="):
                    validate_consistency_reports([_report({"value": first}), _report({"value": second}, 1)])

    def test_bytes_and_complex_objects_still_use_digests(self):
        for value in (b"large payload" * 1024, complex(1, 2)):
            with self.subTest(value_type=type(value)):
                first = _report({"value": value})
                item, checksum = first.entries[0]
                self.assertIsNone(item.bytes_io_data)
                self.assertEqual(len(checksum), 64)
                validate_consistency_reports([first, _report({"value": value}, 1)])
                with self.assertRaisesRegex(ValueError, "actual_sha256="):
                    validate_consistency_reports([first, _report({"value": value * 2}, 1)])

    def test_scalar_and_complex_replica_types_cannot_be_mixed(self):
        for values in ((1, complex(1, 0)), (complex(1, 0), 1)):
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, "actual_sha256="):
                    validate_consistency_reports([_report({"value": values[0]}), _report({"value": values[1]}, 1)])

    def test_fresh_scalar_reports_do_not_mutate_cached_plan_items(self):
        """Recompute scalar digests without modifying cached write items."""
        planner = planner_module.StandardSavePlanner()
        planner.configure_planner({"step": 1})
        plan = planner.build_local_plan()
        first = planner.build_consistency_report()
        planner.state_dict["step"] = 2
        second = planner.build_consistency_report()
        self.assertIsNone(plan.items[0].bytes_io_data)
        self.assertIsNone(first.entries[0][0].bytes_io_data)
        self.assertIsNone(second.entries[0][0].bytes_io_data)
        self.assertNotEqual(first.entries[0][1], second.entries[0][1])

    def test_replica_layout_and_global_properties_must_agree(self):
        """Reject replicas with inconsistent sizes, global shapes, or dtypes."""
        cases = (
            (torch.ones(3), (4,), "replica layouts differ"),
            (torch.ones(2), (5,), "global tensor metadata differs"),
            (torch.ones(2, dtype=torch.float64), (4,), "global tensor metadata differs"),
        )
        first = _report({"weight": _shard(torch.ones(2), (4,), (0,))})
        for data, shape, expected in cases:
            with self.subTest(expected=expected):
                second = _report({"weight": _shard(data, shape, (0,))}, 1)
                with self.assertRaisesRegex(ValueError, expected):
                    validate_consistency_reports([first, second])

    def test_multidimensional_partitions_cover_the_tensor_without_a_bitmap(self):
        """Validate complete multidimensional coverage and report missing elements."""
        reports = []
        for row in (0, 2):
            for column in (0, 3):
                shard = _shard(torch.ones(2, 3), (4, 6), (row, column))
                reports.append(_report({"weight": shard}, len(reports)))
        validate_consistency_reports(reports + reports)
        with self.assertRaisesRegex(ValueError, "coverage incomplete") as raised:
            validate_consistency_reports(reports[:-1])
        for detail in ("weight", "global_shape=(4, 6)", "covered_elements=18", "expected_elements=24",
                       "missing_elements=6"):
            self.assertIn(detail, str(raised.exception))

    def test_overlap_is_detected_even_when_total_volume_matches(self):
        first = _report({"weight": _shard(torch.ones(2, 2), (2, 4), (0, 0))})
        second = _report({"weight": _shard(torch.ones(2, 2), (2, 4), (0, 1))}, 1)
        with self.assertRaisesRegex(ValueError, "chunks overlap") as raised:
            validate_consistency_reports([first, second])
        for detail in ("weight", "global_shape=(2, 4)", "sizes=(2, 2)", "ranks=(0,)", "ranks=(1,)"):
            self.assertIn(detail, str(raised.exception))

    def test_bounds_and_dimensionality_are_checked(self):
        for shape, offsets in (((2, 2), (0, 1)), ((4,), (0, 0))):
            with self.subTest(shape=shape):
                report = _report({"weight": _shard(torch.ones(2, 2), shape, offsets)})
                with self.assertRaisesRegex(ValueError, "out of bounds|dimensionality mismatch"):
                    validate_consistency_reports([report])

    def test_empty_shards_and_scalar_bfloat16_and_noncontiguous_values(self):
        full = {"weight": _shard(torch.ones(2), (2,), (0,)), "empty": torch.empty(0),
                "scalar": torch.tensor(3), "bf16": torch.ones(3, dtype=torch.bfloat16),
                "transposed": torch.ones(2, 3).t()}
        empty = dict(full, weight=_shard(torch.empty(0), (2,), (2,)))
        validate_consistency_reports([_report(full), _report(empty, 1)])

    def test_empty_replica_cannot_hide_a_size_conflict_at_the_same_offset(self):
        full = _report({"weight": _shard(torch.ones(2), (2,), (0,))})
        empty = _report({"weight": _shard(torch.empty(0), (2,), (0,))}, 1)
        with self.assertRaisesRegex(ValueError, "replica layouts differ: weight"):
            validate_consistency_reports([full, empty])

    def test_rank_local_metadata_can_intentionally_cover_only_a_subset(self):
        reports = [_report({"weight": _shard(torch.ones(2), (4,), (0,))})]
        validate_consistency_reports(reports, require_complete=False)
        with self.assertRaisesRegex(ValueError, "coverage incomplete"):
            validate_consistency_reports(reports)

    def test_local_data_failure_is_reported_after_the_exchange(self):
        planner = planner_module.StandardSavePlanner()
        planner.configure_planner({"weight": torch.ones(2)}, rank=1)
        with patch.object(planner, "get_data", side_effect=RuntimeError("unavailable tensor")):
            report = planner.build_consistency_report()
        self.assertIn("unavailable tensor", report.error)
        self.assertIn("fqn=weight", report.error)
        self.assertIn("offsets=(0,)", report.error)
        with self.assertRaisesRegex(ValueError, "failed on rank 1.*unavailable tensor"):
            validate_consistency_reports([_report({"weight": torch.ones(2)}), report])

    def _load_metadata(self, metadata, *, enabled=False, shared_metadata=True):
        """Build checkpoint metadata from the supplied tensor chunks."""
        reader = MagicMock()
        planner = planner_module.StandardLoadPlanner()
        with patch.object(api, "_open_checkpoint", return_value=(reader, metadata, shared_metadata)), \
                patch.object(planner, "configure_planner", wraps=planner.configure_planner) as configure:
            try:
                api.load({}, checkpoint_id="unused", planner=planner, no_dist=True, enable_consistency_check=enabled)
            except ValueError:
                configure.assert_not_called()
                reader.execute_read.assert_not_called()
                raise
        configure.assert_called_once()
        reader.execute_read.assert_called_once()

    def test_load_metadata_coverage_is_checked_when_enabled_for_shared_metadata(self):
        entry = TensorStorageMetadata(TensorProperties("torch.float32"), (4,),
                                      [ChunkStorageMetadata((0,), (2,))])
        metadata = Metadata({"weight": entry})
        self._load_metadata(metadata, enabled=True, shared_metadata=False)
        self._load_metadata(metadata)
        with self.assertRaisesRegex(ValueError, "coverage incomplete"):
            self._load_metadata(metadata, enabled=True)

    def test_load_metadata_bounds_and_overlap_follow_consistency_switch(self):
        """Gate checkpoint bounds and overlap validation on the consistency switch."""
        cases = (
            ([ChunkStorageMetadata((3,), (2,))], "out of bounds"),
            ([ChunkStorageMetadata((0,), (3,)), ChunkStorageMetadata((2,), (2,))], "overlap"),
        )
        for shared_metadata in (True, False):
            for chunks, reason in cases:
                with self.subTest(shared_metadata=shared_metadata, reason=reason):
                    metadata = Metadata({"weight": TensorStorageMetadata(
                        TensorProperties("torch.float32"), (4,), chunks,
                    )})
                    self._load_metadata(metadata, shared_metadata=shared_metadata)
                    with self.assertRaisesRegex(ValueError, reason):
                        self._load_metadata(metadata, enabled=True, shared_metadata=shared_metadata)

    def test_async_staging_checks_the_snapshot_instead_of_mutated_live_weights(self):
        source = {"weight": _shard(torch.ones(2), (2,), (0,))}
        staged = build_staged_state_dict(source)
        source["weight"].fill_(9)
        validate_consistency_reports([_report(staged), _report({"weight": torch.ones(2)}, 1)])

    def _save(self, state, directory, *, enabled=True, use_storage_comm=False):
        with patch.object(api.dist, "get_rank", return_value=0), \
                patch.object(api.dist, "get_world_size", return_value=1):
            return api._save_impl(  # pylint: disable=protected-access
                state, checkpoint_id=directory, use_storage_comm=use_storage_comm,
                planner=planner_module.StandardSavePlanner(), enable_consistency_check=enabled,
            )

    def test_cache_hits_still_exchange_new_digests_without_rebuilding_plans(self):
        """Exchange fresh content digests while reusing cached save plans."""
        state = {"weight": torch.ones(2)}
        with tempfile.TemporaryDirectory() as directory:
            self._save(state, Path(directory) / "first")
            state["weight"].fill_(2)
            with patch.object(planner_module.StandardSavePlanner, "build_local_plan",
                              side_effect=AssertionError("cache missed")), \
                    patch.object(planner_module.StandardSavePlanner, "build_global_plan",
                                 side_effect=AssertionError("cache missed")), \
                    patch.object(consistency_check, "validate_consistency_reports",
                                 wraps=validate_consistency_reports) as exchange:
                self._save(state, Path(directory) / "second")
            reports = [report for call in exchange.call_args_list for report in call.args[0]]
            self.assertEqual(len(reports), 1)
            self.assertNotEqual(reports[0].entries[0][1], _report({"weight": torch.ones(2)}).entries[0][1])

    def test_disabled_checks_neither_hash_nor_exchange_reports(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("hyper_parallel.core.distributed_checkpoint.consistency_check.hashlib.sha256",
                      side_effect=AssertionError("unexpected digest")), \
                patch.object(consistency_check, "all_gather_object",
                             wraps=consistency_check.all_gather_object) as exchange:
            self._save({"weight": torch.ones(2)}, directory, enabled=False)
        exchange.assert_not_called()

    def test_storage_coordination_exchanges_reports_separately_from_plans(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(staging, "gather_all_results_from_storage",
                             wraps=staging.gather_all_results_from_storage) as exchange, \
                patch.object(api, "gather_all_results_from_storage", new=exchange):
            self._save({"weight": torch.ones(2)}, directory, use_storage_comm=True)
            self.assertFalse((Path(directory) / "CONSISTENCY_0.pkl").exists())
            self.assertTrue((Path(directory) / "CONSISTENCY_RESULT_0.pkl").exists())
        self.assertEqual([call.args[-2].name for call in exchange.call_args_list],
                         ["CONSISTENCY", "LOCAL_PLAN", "STORAGE_DATA"])

    def test_failed_validation_publishes_the_error_and_cleans_rank_zero_owned_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(planner_module.StandardSavePlanner, "get_data",
                              side_effect=RuntimeError("unavailable tensor")):
                with self.assertRaisesRegex(ValueError, "unavailable tensor"):
                    self._save({"weight": torch.ones(2)}, directory, use_storage_comm=True)
            self.assertFalse((Path(directory) / "CONSISTENCY_0.pkl").exists())
            self.assertTrue((Path(directory) / "CONSISTENCY_RESULT_0.pkl").is_file())
            self.assertFalse((Path(directory) / ".metadata").exists())

    def test_different_owner_counters_are_not_mistaken_for_replicas(self):
        reports = [_report({"step": _shard(torch.tensor([owner + 5]), (2,), (owner,))}, owner)
                   for owner in range(2)]
        validate_consistency_reports(reports)

    def test_cache_hit_rejects_new_replica_divergence_before_any_write(self):
        """Reject newly divergent replicas before writing a cached save plan."""
        with tempfile.TemporaryDirectory() as directory:
            self._save({"weight": torch.ones(2)}, Path(directory) / "first")
            writer = MagicMock()
            with patch.object(api.dist, "get_rank", return_value=0), \
                    patch.object(api.dist, "get_world_size", return_value=2), \
                    patch.object(consistency_check, "all_gather_object",
                                 side_effect=lambda report, *_args: [report, _report({"weight": torch.ones(2)}, 1)]), \
                    patch.object(api.dist, "broadcast_object_list"), \
                    patch.object(planner_module.StandardSavePlanner, "build_local_plan",
                                 side_effect=AssertionError("cache missed")):
                with self.assertRaisesRegex(ValueError, "replica contents differ"):
                    api._save_impl(  # pylint: disable=protected-access
                        {"weight": torch.full((2,), 2.0)}, checkpoint_id=Path(directory) / "second",
                        storage_writer=writer,
                        planner=planner_module.StandardSavePlanner(), enable_consistency_check=True,
                    )
            writer.execute_write.assert_not_called()

    def test_non_coordinator_writes_its_report_without_reading_other_reports(self):
        from_storage = api.gather_all_results_from_storage
        with patch("hyper_parallel.core.distributed_checkpoint.shared_storage_comm.write_file"), \
                patch("hyper_parallel.core.distributed_checkpoint.shared_storage_comm.parallel_read_files",
                      return_value=["rank0", "rank1"]) as read:
            result = from_storage("unused", False, 2, ConsistencyReport(), staging.FileType.CONSISTENCY, 1)
        self.assertEqual(result, [])
        read.assert_not_called()

    def test_async_result_cache_round_trip_does_not_reuse_old_digests(self):
        """Recompute digests after restoring asynchronously cached save results."""
        planner = planner_module.StandardSavePlanner()
        planner.configure_planner({"weight": torch.ones(2)})
        planner.build_consistency_report()
        plan, metadata = planner.build_global_plan([planner.build_local_plan()])
        planner.cache_result(plan, metadata)
        restored = pickle.loads(pickle.dumps(planner_module.StandardSavePlanner.cached_save_result))
        planner_module.StandardSavePlanner.cached_save_result.clear()
        planner_module.StandardSavePlanner.cached_save_result.update(restored)
        next_planner = planner_module.StandardSavePlanner()
        next_planner.configure_planner({"weight": torch.full((2,), 2.0)})
        self.assertIsNotNone(next_planner.get_cached())
        report = next_planner.build_consistency_report()
        self.assertIsNone(report.error)
        self.assertNotEqual(report.entries[0][1], _report({"weight": torch.ones(2)}).entries[0][1])

    def test_only_rank_zero_validates_and_peers_observe_the_published_failure(self):
        """Publish coordinator validation failures to every peer rank."""
        planner = planner_module.StandardSavePlanner()
        planner.configure_planner({"weight": torch.ones(2)}, rank=1)
        decision = {"error": "replica contents differ: weight"}

        def receive(values, **_kwargs):
            values[0] = decision

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(api.dist, "get_rank", return_value=1), \
                patch.object(api.dist, "get_world_size", return_value=2), \
                patch.object(consistency_check, "all_gather_object", return_value=[None, None]) as gather, \
                patch.object(api.dist, "broadcast_object_list", side_effect=receive), \
                patch.object(consistency_check, "validate_consistency_reports",
                             side_effect=AssertionError("peer validated")):
            with self.assertRaisesRegex(ValueError, "replica contents differ"):
                api._save_impl({"weight": torch.ones(2)}, checkpoint_id=directory, planner=planner,
                               enable_consistency_check=True)
        self.assertIsInstance(gather.call_args.args[0], ConsistencyReport)
        self.assertEqual(gather.call_args.args[1:], (2, True))

    def test_storage_peer_reads_only_the_coordinator_decision(self):
        decision = {"error": None}
        with patch.object(staging, "write_file") as write, \
                patch.object(staging, "parallel_read_files", return_value=[decision]) as read:
            result = staging.exchange_consistency_result("unused", False, None)
        self.assertEqual(result, decision)
        write.assert_not_called()
        self.assertEqual(read.call_args.args[0], (0,))
        self.assertEqual(read.call_args.args[2].name, "CONSISTENCY_RESULT")

    def test_retry_cleans_only_this_ranks_stale_exchange_and_temporary_files(self):
        """Remove only this rank's stale exchange files before retrying."""
        with tempfile.TemporaryDirectory() as directory:
            own_temporary = Path(directory) / "LOCAL_PLAN_0.pkl.tmp"
            peer_temporary = Path(directory) / "LOCAL_PLAN_1.pkl.tmp"
            own_result = Path(directory) / "CONSISTENCY_RESULT_0.pkl"
            for path in (own_temporary, peer_temporary, own_result):
                path.write_bytes(b"stale")
            with patch.object(api.dist, "get_rank", return_value=0), patch.object(api.dist, "barrier") as barrier:
                api._cleanup_stale_communication_files(directory, None)
            self.assertFalse(own_temporary.exists())
            self.assertFalse(own_result.exists())
            self.assertTrue(peer_temporary.exists())
            barrier.assert_called_once_with()

    def test_collecting_all_write_results_keeps_shared_files_until_next_save(self):
        """Retain shared result files until the following save cleans them."""
        with tempfile.TemporaryDirectory() as directory:
            for rank in range(2):
                staging.write_file(directory, staging.FileType.LOCAL_PLAN, rank, {"plan": rank})
            staging.write_file(directory, staging.FileType.CONSISTENCY_RESULT, 0, {"error": None})
            staging.write_file(directory, staging.FileType.STORAGE_DATA, 1, {"rank": 1})
            untouched = Path(directory) / "unrelated.pkl"
            untouched.write_bytes(b"keep")
            temporary = Path(directory) / "LOCAL_PLAN_0.pkl.tmp"
            temporary.write_bytes(b"stale")
            result = staging.gather_all_results_from_storage(
                directory, True, 2, {"rank": 0}, staging.FileType.STORAGE_DATA, 0,
            )
            self.assertEqual(result, [{"rank": 0}, {"rank": 1}])
            self.assertEqual(
                {path.name for path in Path(directory).glob("*.pkl")},
                {"LOCAL_PLAN_0.pkl", "LOCAL_PLAN_1.pkl", "CONSISTENCY_RESULT_0.pkl", untouched.name},
            )
            self.assertTrue(temporary.exists())
