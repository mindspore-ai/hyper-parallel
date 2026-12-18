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
"""Exercise host-memory admission before Engram allocations."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.modules.engram import host_state
from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.components.modules.engram.host_state import _check_host_memory, _host_memory_report
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.models.external_state import ExternalBuildContext, ExternalLoadContext


_GIB = 1 << 30
_RESERVE = 50 * _GIB
_LOAD_CONTEXT = ExternalLoadContext(False, None, None)


def _reading(available):
    return SimpleNamespace(total=128 * _GIB, available=available)


def _state():
    model = torch.nn.Module()
    model.config = SimpleNamespace(engram_storage_backend="host", engram_sparse_adam_config={"lr": 0.001})
    model.dense = torch.nn.Parameter(torch.ones(1))
    source_weight = torch.nn.Parameter(torch.empty((50, 1), device="meta"))
    model.embed = HostEngramTable(source_weight=source_weight, logical_rows=50)
    context = ExternalBuildContext(None, None, torch.device("cpu"), torch.float32, False)
    state = host_state.build_engram_external_state(model, context)
    model._hp_external_state = state  # pylint: disable=protected-access
    return state


class TestHostMemoryAdmission(unittest.TestCase):
    """Preserve the host budget and its placement in the Engram lifecycle."""

    def test_local_budget_boundaries_and_empty_plan(self):
        """Allow one byte of excess headroom and reject the reserve boundary."""
        planned = 200
        for delta in (1, 0, -1):
            with self.subTest(delta=delta), patch.object(
                    host_state.psutil, "virtual_memory", return_value=_reading(_RESERVE + planned + delta)):
                if delta > 0:
                    _check_host_memory(planned, "weights", collective=False)
                else:
                    with self.assertRaisesRegex(MemoryError, "50 GiB reserve"):
                        _check_host_memory(planned, "weights", collective=False)
        with patch.object(host_state.psutil, "virtual_memory", return_value=_reading(_RESERVE)):
            _check_host_memory(0, "weights", collective=False)

    def test_unavailable_and_invalid_memory_reports(self):
        """Keep the host and planned bytes when a memory reading is unavailable."""
        for error in (PermissionError("denied"), RuntimeError("probe failed")):
            with self.subTest(error=error), patch.object(host_state.psutil, "virtual_memory", side_effect=error):
                self.assertEqual(
                    _host_memory_report(17, False),
                    ("localhost", 17, None, f"{type(error).__name__}: {error}"),
                )
                with patch.object(host_state.logger, "warning") as warning:
                    _check_host_memory(17, "weights", collective=False)
                    warning.assert_called_once()
        for reading in (SimpleNamespace(total=0, available=0),
                        SimpleNamespace(total=100, available=-1),
                        SimpleNamespace(total=100, available=101)):
            with self.subTest(reading=reading), patch.object(host_state.psutil, "virtual_memory", return_value=reading):
                node, size, available, error = _host_memory_report(17, False)
                self.assertEqual((node, size, available), ("localhost", 17, None))
                self.assertIn("invalid total or available RAM", error)

    def test_distributed_linux_report_uses_host_boot_id(self):
        """A host identity shared by containers groups their pending allocations."""
        with patch.object(host_state.sys, "platform", "linux"), \
                patch.object(host_state.Path, "read_text", return_value="host-boot-id\n"), \
                patch.object(host_state.psutil, "virtual_memory", return_value=_reading(_RESERVE + 42)):
            self.assertEqual(
                _host_memory_report(42, True),
                ("host-boot-id", 42, _RESERVE + 42, None),
            )

    def test_distributed_sums_same_host_when_one_probe_fails(self):
        """A peer's usable reading still checks every shard on that host."""
        reports = [
            ("host-a", 40, None, "PermissionError: denied"),
            ("host-a", 60, _RESERVE + 100, None),
            ("host-b", 10, _RESERVE + 11, None),
        ]

        def gather(output, local_report):
            self.assertIn(local_report, reports)
            output[:] = reports

        for rank in (0, 1):
            with self.subTest(rank=rank), \
                    patch.object(host_state.dist, "is_initialized", return_value=True), \
                    patch.object(host_state, "is_recovery_bootstrapping", return_value=False), \
                    patch.object(host_state.dist, "get_world_size", return_value=len(reports)), \
                    patch.object(host_state.dist, "get_rank", return_value=rank), \
                    patch.object(host_state.dist, "all_gather_object", side_effect=gather), \
                    patch.object(host_state, "_host_memory_report", return_value=reports[rank]), \
                    patch.object(host_state.logger, "warning") as warning:
                with self.assertRaisesRegex(MemoryError, "100 bytes planned"):
                    _check_host_memory(reports[rank][1], "weights", collective=True)
                self.assertEqual(warning.call_count, int(rank == 0))

    def test_distributed_hosts_have_independent_budgets(self):
        """Different hosts do not consume each other's available memory."""
        reports = [
            ("host-a", 40, _RESERVE + 41, None),
            ("host-b", 60, _RESERVE + 61, None),
        ]

        def gather(output, local_report):
            self.assertIn(local_report, reports)
            output[:] = reports

        with patch.object(host_state.dist, "is_initialized", return_value=True), \
                patch.object(host_state, "is_recovery_bootstrapping", return_value=False), \
                patch.object(host_state.dist, "get_world_size", return_value=len(reports)), \
                patch.object(host_state.dist, "all_gather_object", side_effect=gather), \
                patch.object(host_state, "_host_memory_report", return_value=reports[0]):
            _check_host_memory(40, "weights", collective=True)

    def test_unidentified_host_does_not_skip_other_hosts(self):
        """An unavailable host identity does not disable another host's check."""
        reports = [
            (None, 40, None, "PermissionError: host identity unavailable"),
            ("host-b", 60, _RESERVE + 60, None),
        ]

        def gather(output, local_report):
            self.assertIn(local_report, reports)
            output[:] = reports

        with patch.object(host_state.dist, "is_initialized", return_value=True), \
                patch.object(host_state, "is_recovery_bootstrapping", return_value=False), \
                patch.object(host_state.dist, "get_world_size", return_value=len(reports)), \
                patch.object(host_state.dist, "get_rank", return_value=0), \
                patch.object(host_state.dist, "all_gather_object", side_effect=gather), \
                patch.object(host_state, "_host_memory_report", return_value=reports[0]), \
                patch.object(host_state.logger, "warning") as warning:
            with self.assertRaisesRegex(MemoryError, "60 bytes planned"):
                _check_host_memory(40, "weights", collective=True)
            warning.assert_called_once()

    def test_recovery_bootstrap_does_not_enter_collective(self):
        """A replacement worker checks its own plan without joining the group."""
        with patch.object(host_state.dist, "is_initialized", return_value=True), \
                patch.object(host_state, "is_recovery_bootstrapping", return_value=True), \
                patch.object(host_state.psutil, "virtual_memory", return_value=_reading(_RESERVE + 2)), \
                patch.object(host_state.dist, "all_gather_object") as gather:
            _check_host_memory(1, "weights", collective=True)
            gather.assert_not_called()

    def test_weight_and_recovery_admission_precedes_allocation(self):
        """Both paths reject the exact boundary before materializing meta weights."""
        for phase in ("weights", "recovery weights"):
            for delta in (1, 0, -1):
                with self.subTest(phase=phase, delta=delta):
                    state = _state()
                    planned = state.parameters["embed.weight"].nbytes
                    if phase == "weights":
                        action = state.materialize
                        arguments = (_LOAD_CONTEXT,)
                    else:
                        action = state.materialize_for_recovery
                        arguments = ()
                    with patch.object(host_state.psutil, "virtual_memory",
                                      return_value=_reading(_RESERVE + planned + delta)):
                        if delta > 0:
                            action(*arguments)
                            self.assertEqual(state.model.embed.weight.device.type, "cpu")
                        else:
                            with self.assertRaisesRegex(MemoryError, phase):
                                action(*arguments)
                            self.assertTrue(state.model.embed.weight.is_meta)

    def test_optimizer_admission_precedes_optimizer_construction(self):
        """SparseAdam's two moment tensors are admitted before building optimizers."""
        for delta in (1, 0, -1):
            with self.subTest(delta=delta):
                state = _state()
                with patch.object(host_state.psutil, "virtual_memory", return_value=_reading(128 * _GIB)):
                    state.materialize(_LOAD_CONTEXT)
                planned = 2 * state.parameters["embed.weight"].nbytes
                config = Mock()
                config.target.build.return_value.get_optimizer.return_value = torch.optim.SGD(
                    [state.model.dense], lr=0.001
                )

                def wrap_dense(value, model=state.model):
                    return ChainedOptimizer(model, {"dense": value})

                with patch.object(host_state.psutil, "virtual_memory",
                                  return_value=_reading(_RESERVE + planned + delta)):
                    if delta > 0:
                        state.build_optimizer(config, wrap_dense=wrap_dense)
                        self.assertIsInstance(state.sparse_optimizer, torch.optim.SparseAdam)
                    else:
                        with self.assertRaisesRegex(MemoryError, "SparseAdam moments"):
                            state.build_optimizer(config, wrap_dense=wrap_dense)
                        config.target.build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
