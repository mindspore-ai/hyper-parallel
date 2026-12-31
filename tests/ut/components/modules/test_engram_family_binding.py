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
"""Engram layout compatibility and borrowed communication ownership."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.components.modules.engram import Engram
from hyper_parallel.components.modules.engram.engram import engram_sharding, validate_engram_layout
from hyper_parallel.components.modules.module_family import FamilyShardingContext, validate_family_context
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed.module_binding import MeshBinding, ParallelBinding
from hyper_parallel.models.replacement import ModuleReplacementRequest, compile_module_replacements
from tests.common.engram_family import mock_vp_group, small_config


class TestEngramFamilyBinding(unittest.TestCase):
    """Validate effective placements and resource injection without process groups."""

    def test_direct_engram_matches_only_identical_storage(self) -> None:
        """Matching declarations reuse the owner without hiding conflicts or duplicate rules."""
        model = torch.nn.Sequential(Engram(small_config(storage_backend="host"), 0))
        same = ModuleReplacementRequest(("0",), Engram, {"config": None, "engram_storage_backend": "host"})
        conflict = ModuleReplacementRequest(("0",), Engram, {"engram_storage_backend": "device"})
        layer_only = ModuleReplacementRequest(("0",), Engram, {"layer_idx": 0})
        self.assertFalse(compile_module_replacements(model, overrides=(same,)).targets)
        for rules in ((same, same), (conflict,), (layer_only,)):
            with self.assertRaisesRegex(ValueError, "directly constructed"):
                compile_module_replacements(model, overrides=rules)

    def test_omitted_replicate_axes_keep_the_same_effective_layout(self) -> None:
        """Sparse YAML axis maps are equivalent to complete module-owned placements."""
        module = Engram(small_config(), 0)
        context = FamilyShardingContext(("tp", "cp"), {"tp": 2, "cp": 2, "ep": 4, "vp": 2}, {})
        spec = engram_sharding(module=module, module_fqn="", member=None, context=context)
        spec.params = {"q_weight": {"tp": Replicate()}, "k_weight": {"tp": Replicate()},
                       "wkv.weight": {"tp": Replicate()}, "embed.weight": {"vp": Shard(0)}}
        validate_engram_layout(module=module, sharding=spec, context=context)
        spec.params["embed.weight"] = {"ep": Shard(0)}
        with self.assertRaisesRegex(ValueError, "embed.weight"):
            validate_engram_layout(module=module, sharding=spec, context=context)
        spec.params["embed.weight"] = {"vp": Shard(0)}
        spec.params["wkv.weight"]["tp"] = Shard(0)
        with self.assertRaisesRegex(ValueError, "wkv.weight"):
            validate_engram_layout(module=module, sharding=spec, context=context)

    def test_layout_requires_every_parameter_and_balanced_table_rows(self) -> None:
        """Compatibility does not admit missing parameters or unsupported VP partitions."""
        module = Engram(small_config(), 0)
        context = FamilyShardingContext((), {"tp": 1, "cp": 1, "ep": 1, "vp": 2}, {})
        spec = engram_sharding(module=module, module_fqn="", member=None, context=context)
        del spec.params["q_weight"]
        with self.assertRaisesRegex(ValueError, "Engram parameters"):
            validate_engram_layout(module=module, sharding=spec, context=context)
        spec = engram_sharding(module=module, module_fqn="", member=None, context=context)
        module.padded_num_embeddings = 15
        with self.assertRaisesRegex(ValueError, "vp_size=2"):
            validate_engram_layout(module=module, sharding=spec, context=context)

    def test_vp_binding_borrows_existing_groups(self) -> None:
        """The family supplies job-owned VP resources to its sparse lookup stage."""
        module = Engram(small_config(), 0)
        group = mock_vp_group(2, 1)
        axis = SimpleNamespace(get_local_rank=lambda: 1, get_group=lambda: group)
        mesh = SimpleNamespace(vp_size=2, cp_size=1, tp_size=1, tp_rank=0,
                               sequence_parallel=False, vp_mesh=axis, fsdp_moe_mesh=None)
        module.bind_parallel(ParallelBinding(MeshBinding(mesh)))
        hidden = torch.randn(1, 3, 2, 4)
        ids = torch.tensor([[1, 2, 3]])
        embeddings = torch.zeros(1, 3, 2, module.embed.embedding_dim)
        with patch.object(module, "_sparse_lookup", return_value=embeddings) as stage:
            torch.testing.assert_close(module(hidden, ids), hidden)
        partition = stage.call_args.kwargs["partition"]
        self.assertIs(partition.vp_group, group)
        self.assertIs(partition.mesh_context, mesh)
        self.assertEqual(partition.vp_rank, 1)
        self.assertEqual(partition.vp_size, 2)
        self.assertEqual(partition.rows_per_owner, 8)
        self.assertEqual(partition.global_row_start, 8)

    def test_context_uses_vp_independently_of_ep(self) -> None:
        """Runtime EP may change with the Engram VP layout fixed."""
        module = Engram(small_config(), 0, context={"ep_size": 2, "vp_size": 2})
        validate_family_context(module, {"ep_size": 4, "vp_size": 2})
        with self.assertRaisesRegex(ValueError, "vp=2, job requires 1"):
            validate_family_context(module, {"ep_size": 2, "vp_size": 1})

    def test_local_binding_preserves_outputs_and_gradients(self) -> None:
        """DP-only execution uses local embedding math without world collectives."""
        module = Engram(small_config(), 0)
        hidden = torch.randn(1, 3, 2, 4, requires_grad=True)
        ids = torch.tensor([[1, 2, 3]])
        expected = module(hidden, ids)
        mesh = SimpleNamespace(vp_size=1, ep_size=4, cp_size=1, tp_size=1, sequence_parallel=False)
        module.bind_parallel(ParallelBinding(MeshBinding(mesh)))
        with patch("torch.distributed.all_gather", side_effect=AssertionError("Unexpected world collective")):
            actual = module(hidden, ids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.square().mean().backward()
        self.assertIsNotNone(hidden.grad)
        self.assertTrue(all(parameter.grad is not None for parameter in module.parameters()))
