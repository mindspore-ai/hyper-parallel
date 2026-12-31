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
"""One Trainer optimizer entry for dense parameters and CPU SparseAdam."""

import json
import logging
import time
from typing import Any, Mapping

import torch

from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable, row_shard

logger = logging.getLogger(__name__)


class HostSparseOptimizerCoordinator:
    """Expose dense and owner-local sparse state through one optimizer interface."""

    def __init__(self, dense: Any, sparse: Any,
                 tables: Mapping[str, HostEngramTable]) -> None:
        """Bind dense and sparse leaves and expose one optimizer interface."""
        self.dense = dense
        self.sparse = sparse
        self.tables = tables
        self.state = "ACCUMULATING"
        self.optimizers_dict = dict(dense.optimizers_dict)
        if sparse is not None:
            if "engram_sparse" in self.optimizers_dict:
                raise ValueError("Dense optimizer already uses engram_sparse name")
            self.optimizers_dict["engram_sparse"] = sparse
        self.chained_optimizers = list(self.optimizers_dict.values())
        self.param_groups = [group for optimizer in self.chained_optimizers
                             for group in optimizer.param_groups]

    def step(self, closure: Any = None) -> Any:
        """Install sparse grads, update dense, then update CPU touched rows.

        Args:
            closure: Optional optimizer closure.
        """
        if self.state != "PREPARED":
            raise RuntimeError("Host sparse optimizer step requires PREPARED gradients")
        for table in self.tables.values():
            table.install_grad()
        result = self.dense.step(closure=closure)
        sparse_seconds = 0.0
        if self.sparse is not None:
            started = time.perf_counter()
            self.sparse.step()
            sparse_seconds = time.perf_counter() - started
        for fqn, table in self.tables.items():
            # SparseAdam creates moments lazily and keeps them when a table is
            # frozen. Read the live state without creating an entry for it.
            moments = self.sparse.state.get(table.weight, {}) if self.sparse is not None else {}
            moment_bytes = sum(moments[name].nbytes for name in ("exp_avg", "exp_avg_sq") if name in moments)
            logger.info(
                "Host Engram %s: requests=%d unique_ids=%d forward_a2a_bytes=%d "
                "host_to_device_bytes=%d cpu_weight_moments_bytes=%d max_synced_nnz=%d "
                "coalesce_ms=%.3f sparse_adam_ms=%.3f lookup_calls=%d backward_calls=%d "
                "device_to_host_bytes=%d lookup_transfers=%s",
                fqn, table.lookup_requests, table.lookup_unique_ids,
                table.forward_a2a_bytes, table.host_to_device_bytes,
                table.weight.nbytes + moment_bytes, table.max_synced_nnz,
                table.coalesce_seconds * 1000.0, sparse_seconds * 1000.0,
                table.lookup_calls, table.backward_calls, table.device_to_host_bytes,
                json.dumps(table.transfer_stats(), separators=(",", ":")) if logger.isEnabledFor(logging.INFO) else "",
            )
        self.state = "STEPPED"
        return result

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear dense and sparse gradients after a completed step.

        Args:
            set_to_none: Whether to clear gradients by assigning None.
        """
        self.dense.zero_grad(set_to_none=set_to_none)
        if self.sparse is not None:
            self.sparse.zero_grad(set_to_none=set_to_none)
        for table in self.tables.values():
            table.clear_step()
        self.state = "ACCUMULATING"

    def state_dict(self) -> dict[str, Any]:
        """Return dense state and SparseAdam's named owner shards without priming."""
        result = self.dense.state_dict()
        sparse_state = {}
        for fqn, table in self.tables.items():
            moments = self.sparse.state.get(table.weight, {})
            shape = (table.logical_rows, table.width)
            sparse_state[fqn] = {
                name: row_shard(moments[name] if name in moments else torch.zeros_like(table.weight),
                                shape, table.global_row_start)
                for name in ("exp_avg", "exp_avg_sq")
            }
            sparse_state[fqn]["step"] = torch.tensor(int(moments.get("step", 0)), dtype=torch.int64)
        groups = [{key: value for key, value in group.items() if key != "params"}
                  for group in self.sparse.param_groups] if self.sparse is not None else []
        if self.sparse is not None:
            result["host_sparse"] = {"state": sparse_state, "param_groups": groups}
        return result

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load dense optimizer state and refresh the live parameter groups.

        Args:
            state_dict: State dictionary to read or write.
        """
        dense_state = {key: value for key, value in state_dict.items() if key != "host_sparse"}
        sparse_state = (state_dict["host_sparse"] if self.sparse is not None
                        else {"state": {}, "param_groups": []})
        if len(sparse_state["param_groups"]) != (len(self.sparse.param_groups) if self.sparse else 0):
            raise ValueError("Host SparseAdam parameter-group count differs from checkpoint")
        self.dense.load_state_dict(dense_state)
        for fqn, table in self.tables.items():
            saved = sparse_state["state"][fqn]
            moments = self.sparse.state[table.weight]
            moments["step"] = int(saved["step"].item())
            for name in ("exp_avg", "exp_avg_sq"):
                if name not in moments:
                    moments[name] = torch.zeros_like(table.weight)
                rows = max(0, min(table.rows_per_owner, table.logical_rows - table.global_row_start))
                moments[name][:rows].copy_(saved[name])
                moments[name][rows:].zero_()
            table.clear_step()
        if self.sparse is not None:
            for current, saved in zip(self.sparse.param_groups, sparse_state["param_groups"]):
                current.update(saved)
        self.state = "ACCUMULATING"
        # Native optimizer loading replaces group dictionaries, invalidating the
        # aggregate references captured before checkpoint state initialization.
        self.param_groups = [group for optimizer in self.chained_optimizers for group in optimizer.param_groups]

    def reload_model_params(self) -> None:
        """Reset sparse training state after a weights-only restore."""
        reload_dense = getattr(self.dense, "reload_model_params", None)
        if reload_dense is not None:
            reload_dense()
        if self.sparse is not None:
            self.sparse.state.clear()
        for table in self.tables.values():
            table.clear_step()
        self.state = "ACCUMULATING"
