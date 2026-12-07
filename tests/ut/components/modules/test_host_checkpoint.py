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
"""Host sidecars restore exact weights and Adam moments across EP partitions."""

from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from hyper_parallel.components.modules.engram.host_checkpoint import _restore_owner_payload, before_checkpoint_load
from hyper_parallel.models.external_state import CheckpointRuntime


class TestHostCheckpoint(unittest.TestCase):
    """Exercise real sidecar files and overlapping source/target row intervals."""

    def test_changed_mesh_preserves_dense_manifest_and_rejects_incompatible_tables(self):
        """Feature: Host checkpoint topology changes.
        Description: Repartition owners without dropping dense optimizer leaves.
        Expectation: Preserve the manifest and reject changed pipeline or table shapes.
        """
        with TemporaryDirectory() as directory:
            root = Path(directory) / "engram_host"
            root.mkdir()
            schema = {"format_version": 1, "assets_digest": "", "topology": {"pp": 1, "ep": 2},
                      "files": [], "dense_optimizer_keys": ["state.weight.exp_avg"]}
            (root / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
            state = SimpleNamespace(model=None, sparse_optimizer=None, tables={})
            runtime = CheckpointRuntime(step_dir=directory, mesh_context=None,
                                        include_optimizer=True, include_train_state=True)
            with patch("hyper_parallel.components.modules.engram.host_checkpoint._validate_dense_metadata"):
                plan = before_checkpoint_load(state, runtime)
                self.assertEqual(plan.persisted_optimizer_keys, frozenset(schema["dense_optimizer_keys"]))
                state.tables = {"embed": SimpleNamespace(logical_rows=4, width=2)}
                with self.assertRaisesRegex(RuntimeError, "table shape mismatch"):
                    before_checkpoint_load(state, runtime)
            runtime = CheckpointRuntime(step_dir=directory, mesh_context=SimpleNamespace(pp_size=2),
                                        include_optimizer=True, include_train_state=True)
            with self.assertRaisesRegex(RuntimeError, "pipeline topology mismatch"):
                before_checkpoint_load(state, runtime)

    def test_repartition_rejects_corrupt_rows_and_mixed_optimizer_steps(self):
        """Feature: Full-state Host continuation integrity.
        Description: Owner fragments may carry missing rows, wrong shapes or different steps.
        Expectation: Reject each corruption instead of accepting an incomplete restored owner.
        """
        for defect, message in (("shape", "row shape"), ("gap", "coverage"), ("step", "steps differ")):
            with self.subTest(defect=defect), TemporaryDirectory() as directory:
                root = Path(directory)
                entries = []
                for rank in range(2):
                    rows = 1 if rank and defect in ("shape", "gap") else 2
                    tensor = torch.ones(rows, 2)
                    torch.save({"weight": tensor, "exp_avg": tensor, "exp_avg_sq": tensor,
                                "step": rank + 1 if defect == "step" else 1}, root / f"{rank}.pt")
                    entries.append({"fqn": "embed", "stage": 0, "file": f"{rank}.pt", "physical_rows": 4,
                                    "start": 3 if rank and defect == "gap" else rank * 2,
                                    "rows": rows if defect == "gap" else 2})
                table = SimpleNamespace(global_row_start=0, rows_per_owner=4, width=2,
                                        weight=torch.nn.Parameter(torch.zeros(4, 2)))
                state = SimpleNamespace(sparse_optimizer=SimpleNamespace(state=defaultdict(dict)))
                runtime = CheckpointRuntime(step_dir=directory, mesh_context=None,
                                            include_optimizer=True, include_train_state=True)
                with self.assertRaisesRegex(ValueError, message):
                    _restore_owner_payload(state, runtime, root, {"files": entries}, "embed", table)

    def test_repartition_preserves_weights_moments_and_padding(self):
        """Feature: Full-state training continuation.
        Description: Expansion and contraction preserve every physical row and optimizer step.
        Expectation: Preserve state and inputs, or reject an incomplete checkpoint explicitly.
        """
        expected = torch.arange(48, dtype=torch.float32).reshape(24, 2)
        for before, after in ((2, 3), (3, 2), (1, 6), (6, 1)):
            with self.subTest(before=before, after=after), TemporaryDirectory() as directory:
                root = Path(directory)
                entries = []
                for rank in range(before):
                    start, end = rank * 24 // before, (rank + 1) * 24 // before
                    name = f"owner{rank}.pt"
                    torch.save({"weight": expected[start:end], "exp_avg": expected[start:end] / 10,
                                "exp_avg_sq": expected[start:end] / 100, "step": 7}, root / name)
                    entries.append({"fqn": "embed", "stage": 0, "ep_rank": rank, "start": start,
                                    "rows": end - start, "physical_rows": 24, "file": name})
                for rank in range(after):
                    start, end = rank * 24 // after, (rank + 1) * 24 // after
                    table = SimpleNamespace(global_row_start=start, rows_per_owner=end-start,
                                            logical_rows=23, width=2, clear_step=lambda: None,
                                            weight=torch.nn.Parameter(torch.zeros(end-start, 2)))
                    state = SimpleNamespace(sparse_optimizer=SimpleNamespace(state=defaultdict(dict)))
                    runtime = CheckpointRuntime(step_dir=directory, mesh_context=None,
                                                include_optimizer=True, include_train_state=True)
                    _restore_owner_payload(state, runtime, root, {"files": entries}, "embed", table)
                    torch.testing.assert_close(table.weight, expected[start:end], rtol=0, atol=0)
                    moments = state.sparse_optimizer.state[table.weight]
                    self.assertEqual(moments["step"], 7)
                    torch.testing.assert_close(moments["exp_avg"], expected[start:end] / 10, rtol=0, atol=0)
                    torch.testing.assert_close(moments["exp_avg_sq"], expected[start:end] / 100, rtol=0, atol=0)
