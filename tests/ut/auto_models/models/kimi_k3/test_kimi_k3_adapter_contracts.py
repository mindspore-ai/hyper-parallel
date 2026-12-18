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
"""Contract tests for Kimi K3 registration and KDA CP injection."""

import unittest
from unittest.mock import MagicMock, patch

import torch

from hyper_parallel.components.modules.attention.kimi_delta_attention import cp_kimi_delta_attention as state_cp
from hyper_parallel.models.registry import get_model_adapter


class TestKimiK3AdapterRegistration(unittest.TestCase):
    """Pin direct K3 model discovery without default replacement requests."""

    def test_top_level_spec_uses_direct_construction(self):
        """Feature: Kimi K3 model-family registration.

        Description: Inspect the registered K3 aliases and construction defaults.
        Expectation: K3 builds each family once and does not register a standalone Kimi Linear adapter.
        """
        top_spec = get_model_adapter("KimiK3ForConditionalGeneration")
        self.assertIsNotNone(top_spec)
        self.assertIs(get_model_adapter("kimi_k3"), top_spec)
        self.assertIsNone(get_model_adapter("KimiLinearForCausalLM"))
        self.assertIsNone(top_spec.context_parallel)
        self.assertIsNone(top_spec.replacements)
        self.assertIsNone(top_spec.sharding_rules)


class TestKDACombinedAdapter(unittest.TestCase):
    """Validate KDA communication groups before launching collectives."""

    def test_invalid_contracts_rejected_before_transport(self):
        """Feature: KDA state CP validation.

        Description: Pass incompatible shapes, dtypes, rank orders and options.
        Expectation: Invalid calls fail before transport is invoked.
        """
        state = torch.zeros(1, 2, 128, 128)
        protocols = [state_cp.KDAStateAllGather(None, 0, 4),
                     state_cp.KDAStateAllGatherP2P(None, None, 0, (0, 2, 4, 6), 2)]
        with patch.object(state_cp, "dist") as transport:
            for protocol in protocols:
                with self.assertRaises(ValueError):
                    protocol.forward(state, state.double())
                with self.assertRaises(ValueError):
                    protocol.backward(state, (state[..., :64],))
                for invalid in (state[:0], torch.empty_like(state, device="meta")):
                    with self.assertRaises(ValueError):
                        protocol.forward(invalid, invalid)
            transport.all_gather_into_tensor.assert_not_called()
            transport.irecv.assert_not_called()
        with self.assertRaisesRegex(ValueError, "unique"):
            state_cp.KDAStateAllGatherP2P(None, None, 0, (0, 0, 4, 6), 2)

    def test_mesh_split_preserves_world_root_and_noncontiguous_peers(self):
        """Feature: Root-preserving KDA subgroup creation.

        Description: Split an interleaved CP axis and reject a partial root or reordered peers.
        Expectation: Valid siblings share WORLD metadata; invalid meshes fail before group creation.
        """
        mesh = MagicMock()
        mesh.ndim = 1
        mesh.size.return_value = 4
        mesh.rank_list = (0, 2, 4, 6)
        mesh._get_root_mesh.return_value.size.return_value = 8
        with patch.object(state_cp.dist, "get_world_size", return_value=8), \
                patch.object(state_cp.dist, "get_process_group_ranks", return_value=[0, 2, 4, 6]):
            state_cp.split_kda_mesh(mesh, 2, ("state", "ulysses"))
            mesh._unflatten.assert_called_once_with(0, (2, 2), ("state", "ulysses"))
            mesh._unflatten.reset_mock()
            mesh._get_root_mesh.return_value.size.return_value = 4
            with self.assertRaisesRegex(ValueError, "WORLD root"):
                state_cp.split_kda_mesh(mesh, 2, ("state", "ulysses"))
            mesh.rank_list = (2, 0, 4, 6)
            with self.assertRaisesRegex(ValueError, "communication group order"):
                state_cp.split_kda_mesh(mesh, 2, ("state", "ulysses"))
            mesh._unflatten.assert_not_called()


if __name__ == "__main__":
    unittest.main()
