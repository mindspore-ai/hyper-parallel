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
"""Preserve model-owned validation while sharing the Host Engram lifecycle."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.components.modules.engram.host_engram import HostEngramModule
from hyper_parallel.components.modules.engram.host_state import HostEngramState
from hyper_parallel.models.deepseek_v41.adapter.engram.host_state import (
    DeepseekV41HostState,
    build_deepseek_v41_external_state,
)
from hyper_parallel.models.deepseek_v41.deepseek_v41_spec import MODEL_SPEC
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41Engram
from hyper_parallel.models.external_state import ExternalBuildContext


def _model() -> torch.nn.Module:
    """Construct the actual legacy Engram architecture with tiny hash assets."""
    config = SimpleNamespace(engram_storage_backend="device", hidden_size=4, hc_mult=2, rms_norm_eps=1e-6)
    assets = {
        "layer_ids": [0], "max_ngram_size": 2, "num_heads": 2,
        "token_map": list(range(6)), "pad_token_id": 0,
        "primes": [[[5, 7]]], "multipliers": [[1, 3]],
        "num_embeddings": [12], "padded_num_embeddings": [16], "head_dim": 2,
    }
    with torch.device("meta"):
        model = torch.nn.Module()
        model.config = config
        model.engram = DeepseekV41Engram(config, 0, assets)
    return model


class TestHostState(unittest.TestCase):
    """Exercise mixed old/new module detection through the registered provider."""

    def setUp(self) -> None:
        """Use the production meta build policy without process groups."""
        self.context = ExternalBuildContext(None, {}, torch.device("meta"), torch.float32, False)

    def test_legacy_device_module_rejected_in_host_model(self) -> None:
        """An unreplaced native device table cannot escape Host mode validation."""
        model = _model()
        model.config.engram_storage_backend = "host"
        model.host = HostEngramModule(module=model.engram)
        with self.assertRaisesRegex(ValueError, "still contains a device replacement"):
            MODEL_SPEC.external_state(model, self.context)

    def test_host_module_uses_shared_state_and_preserves_alias(self) -> None:
        """A fully replaced model builds the same state class used by recovery code."""
        model = _model()
        model.config.engram_storage_backend = "host"
        model.engram = HostEngramModule(module=model.engram)
        state = MODEL_SPEC.external_state(model, self.context)
        self.assertIs(DeepseekV41HostState, HostEngramState)
        self.assertIsInstance(state, DeepseekV41HostState)
        self.assertIs(state.tables["engram.embed"], model.engram.embed)

    @patch("hyper_parallel.components.modules.engram.host_state.stage_check", side_effect=lambda bad, mesh: bad)
    @patch("hyper_parallel.components.modules.engram.host_state.sparse_sum_same_ep")
    @patch("hyper_parallel.components.modules.engram.host_state.dist")
    def test_global_owners_route_once_and_scale_sparse_rows(self, dist, same_ep, _check) -> None:
        """Cover padding, owner identity, duplicate gradients and single-owner norm accounting."""
        model = _model()
        model.config.engram_storage_backend = "host"
        model.config.engram_global_sharding = True
        model.engram = HostEngramModule(module=model.engram)
        weight = model.engram.embed.weight
        mesh = SimpleNamespace(ep_size=1, dp_size=5, cp_size=1, pp_size=1, tp_size=1, loss_parallel=False)
        context = ExternalBuildContext(mesh, {}, torch.device("meta"), torch.bfloat16, False)
        dist.get_rank.return_value = 3
        dist.get_world_size.return_value = 5
        state = MODEL_SPEC.external_state(model, context)
        table = state.tables["engram.embed"]
        self.assertIs(weight, table.weight)
        self.assertEqual((table.physical_rows, table.rows_per_owner, table.global_row_start), (15, 3, 9))
        self.assertEqual(table.ep_size, 5)
        self.assertIs(table.ep_group, dist.group.WORLD)
        self.assertTrue(state.is_sparse_norm_representative())
        self.assertEqual(state.recovery_replica_ranks(3), {3})
        local = torch.sparse_coo_tensor([[1, 1]], torch.ones(2, table.width), (3, table.width))
        with patch.object(table, "coalesce_pending", return_value=local):
            state._prepare_sparse_rows(gradient_divisor=2.0)
        same_ep.assert_not_called()
        torch.testing.assert_close(table.pending.values(), torch.full((1, table.width), 0.2))

    @patch("hyper_parallel.components.modules.engram.host_state.dist")
    def test_global_sharding_rejects_incompatible_layout(self, dist) -> None:
        """Reject ambiguous flags, non-Host models and meshes with other parallel axes."""
        model = _model()
        model.config.engram_global_sharding = "false"
        with self.assertRaisesRegex(ValueError, "boolean"):
            MODEL_SPEC.external_state(model, self.context)
        model.config.engram_global_sharding = True
        with self.assertRaisesRegex(ValueError, "requires engram_storage_backend"):
            MODEL_SPEC.external_state(model, self.context)
        model.config.engram_storage_backend = "host"
        model.engram = HostEngramModule(module=model.engram)
        dist.get_world_size.return_value = 4
        for pp, tp, dp in ((2, 1, 2), (1, 2, 2), (1, 1, 3)):
            mesh = SimpleNamespace(ep_size=1, pp_size=pp, tp_size=tp, dp_size=dp, cp_size=1)
            context = ExternalBuildContext(mesh, {}, torch.device("meta"), torch.float32, False)
            with self.assertRaisesRegex(ValueError, "PP1"):
                MODEL_SPEC.external_state(model, context)

    def test_device_backend_keeps_native_module(self) -> None:
        """Device-only construction continues without external Host ownership."""
        self.assertIsNone(build_deepseek_v41_external_state(_model(), self.context))

    @patch("hyper_parallel.components.modules.engram.host_state.dist")
    def test_prepare_optimizer_step_uses_broadcast_norm(self, collectives) -> None:
        """Clip with the norm received from rank 0 on a stage without Host tables."""
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float32)
        model.weight.grad = torch.full_like(model.weight, 4.0)
        mesh = SimpleNamespace(device_mesh=None, dp_size=1, cp_size=1, tp_size=1, pp_size=1, loss_parallel=False)
        state = HostEngramState(model, {}, mesh)
        state.optimizer = SimpleNamespace(state="ACCUMULATING")
        rank_zero_norm = torch.tensor(8.0, dtype=torch.float32)

        def receive_norm(local_norm, src):
            self.assertEqual(src, 0)
            torch.testing.assert_close(local_norm, torch.tensor(4.0, dtype=torch.float32))
            local_norm.copy_(rank_zero_norm)

        collectives.is_initialized.return_value = True
        collectives.get_world_size.return_value = 2
        collectives.broadcast.side_effect = receive_norm

        preparation = state.prepare_optimizer_step(max_norm=2.0)

        collectives.broadcast.assert_called_once()
        torch.testing.assert_close(preparation.global_norm, rank_zero_norm)
        torch.testing.assert_close(model.weight.grad, torch.ones_like(model.weight))
