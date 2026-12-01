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
"""CPU contracts for the GQA family CP member and Ring selector."""

import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.modules import GatedGroupedQueryAttention, GroupedQueryAttention
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.components.modules.attention.grouped_query_attention.cp_grouped_query_attention import (
    CPGroupedQueryAttentionModule,
)


class _SubMesh:
    """Minimal prebuilt-mesh stand-in exposing only CPContext's public surface."""

    ndim = 1

    def __init__(self, size, rank=0):
        self._size = size
        self._rank = rank

    def size(self):
        return self._size

    def get_local_rank(self):
        return self._rank


class _Mesh(_SubMesh):
    """One-dimensional CP mesh which can expose configured factor axes."""

    def _unflatten(self, dim, sizes, names):
        del dim
        return {name: _SubMesh(size, min(self._rank, size - 1)) for name, size in zip(names, sizes)}


class TestCPGroupedQueryAttention(unittest.TestCase):
    """Verify family selection and CP attention preparation without an NPU."""

    @staticmethod
    def _config():
        return SimpleNamespace(
            hidden_size=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            v_head_dim=4,
            attention_bias=False,
            o_proj_bias=False,
            qk_norm=False,
            rms_norm_eps=1e-6,
            dtype=torch.float32,
            sliding_window=None,
            is_causal=True,
            attention_dropout=0.0,
        )

    @classmethod
    def _config_with_cp(cls, **options):
        config = cls._config()
        for name, value in options.items():
            setattr(config, name, value)
        return config

    def test_family_selects_cp_member_for_ring_domain(self):
        """The shared GQA family passes factorized Ring controls to its CP member."""
        module = GroupedQueryAttention(
            config=self._config(), context={"cp_size": 4}, ring_cp_size=4,
        )

        self.assertEqual(type(module).__name__, "RingCPGroupedQueryAttentionModule")
        self.assertEqual(get_family_build_info(module).resolved.variant, "cp")
        self.assertEqual(module.parallel_module_spec().binding_kind, "cp")

        from hyper_parallel.components.modules.module_family import FamilyShardingContext
        from hyper_parallel.distributed._builder.family_layout import _module_parallel
        from hyper_parallel.distributed.module_binding import validate_parallel_module

        family = get_family_build_info(module).resolved
        layout_context = FamilyShardingContext(("cp",), {"cp": 4, "tp": 1, "ep": 1, "pp": 1}, {})
        sharding = family.sharding(module=module, module_fqn="self_attn", member=family,
                                   context=layout_context)
        validate_parallel_module(module, _module_parallel(module, family), sharding, layout_context)

    def test_ring_dense_and_packed_forward_contracts(self):
        """Dense and packed inputs reach Ring with the corresponding layout and options."""
        module = GroupedQueryAttention(
            config=self._config(), context={"cp_size": 4}, ring_cp_size=4,
            ring_cp_load_balance="zigzag",
        )
        module.bind_parallel(SimpleNamespace(cp_context=Mock(size=4, rank=0, mesh=_Mesh(4))))
        with patch(
            "hyper_parallel.components.modules.attention.grouped_query_attention."
            "cp_grouped_query_attention.ring_attention",
            side_effect=lambda query, key, value, *args, **kwargs: query,
        ) as ring:
            dense = torch.randn(1, 2, 16)
            dense_output, dense_weights = module(dense)
            packed = torch.randn(1, 2, 16)
            packed_output, packed_weights = module(packed, actual_seq_len=[4, 8])

        self.assertEqual(dense_output.shape, dense.shape)
        self.assertEqual(packed_output.shape, packed.shape)
        self.assertIsNone(dense_weights)
        self.assertIsNone(packed_weights)
        self.assertEqual(ring.call_args_list[0].kwargs["input_layout"], "BSND")
        self.assertEqual(ring.call_args_list[1].kwargs["input_layout"], "TND")
        self.assertEqual(ring.call_args_list[1].kwargs["document_lengths"], (4, 4))
        self.assertEqual(ring.call_args_list[1].kwargs["load_balance"], "zigzag")
        self.assertTrue(ring.call_args_list[0].kwargs["prune_documents"])
        self.assertTrue(ring.call_args_list[1].kwargs["prune_documents"])

    def test_original_hybrid_and_new_ulysses_ring_plans(self):
        """Retain Ulysses/KV AllGather and add only Ring and Ulysses+Ring."""
        ulysses_kv = GroupedQueryAttention(
            config=self._config(), context={"cp_size": 8},
            ulysses_cp_size=2, kv_cp_size=4, cp_comm_overlap=True,
        )
        self.assertEqual(ulysses_kv.ulysses_cp_size, 2)
        self.assertEqual(ulysses_kv.kv_cp_size, 4)
        self.assertEqual(ulysses_kv.kv_cp_strategy, "allgather")
        self.assertEqual(ulysses_kv.config.kv_cp_size, 4)

        ulysses_ring = GroupedQueryAttention(
            config=self._config(), context={"cp_size": 8}, ulysses_cp_size=2,
            ring_cp_size=4, cp_comm_overlap=True,
        )
        self.assertEqual(ulysses_ring.ulysses_cp_size, 2)
        self.assertEqual(ulysses_ring.ring_cp_size, 4)

        with self.assertRaisesRegex(ValueError, "combining KV AllGather with Ring"):
            GroupedQueryAttention(
                config=self._config(), context={"cp_size": 4}, kv_cp_size=2,
                ring_cp_size=2,
            )
        with self.assertRaisesRegex(ValueError, "kv_cp_strategy='allgather'"):
            GroupedQueryAttention(
                config=self._config(), context={"cp_size": 4}, kv_cp_size=4,
                kv_cp_strategy="p2p",
            )

    def test_gated_gqa_factorized_options_enable_ring_member(self):
        """Gated GQA reads CP controls already stored on its attention config."""
        parameters = inspect.signature(CPGroupedQueryAttentionModule.__init__).parameters
        self.assertNotIn("ulysses_degree", parameters)
        self.assertNotIn("overlap", parameters)
        for factory in (GroupedQueryAttention, GatedGroupedQueryAttention):
            factory_parameters = inspect.signature(factory).parameters
            self.assertNotIn("ulysses_degree", factory_parameters)
            self.assertNotIn("overlap", factory_parameters)
            for name in ("ulysses_cp_size", "kv_cp_size", "ring_cp_size", "cp_comm_overlap"):
                self.assertIn(name, factory_parameters)

        config = self._config()
        module = GatedGroupedQueryAttention(
            config=config, context={"cp_size": 4}, ulysses_cp_size=2, kv_cp_size=1,
            ring_cp_size=2, ring_cp_load_balance="zigzag", cp_comm_overlap=True,
        )

        self.assertEqual(type(module).__name__, "RingCPGatedGroupedQueryAttentionModule")
        self.assertEqual(module.ulysses_cp_size, 2)
        self.assertEqual(module.kv_cp_size, 1)
        self.assertEqual(module.ring_cp_size, 2)
        self.assertEqual(module.ring_cp_load_balance, "zigzag")
        self.assertTrue(module.cp_comm_overlap)
        self.assertEqual(module.config.ulysses_cp_size, 2)
        self.assertEqual(module.config.kv_cp_size, 1)
        self.assertEqual(module.config.ring_cp_size, 2)
        self.assertTrue(module.config.cp_comm_overlap)

    def test_gated_gqa_ring_keeps_gate_local_to_restored_output(self):
        """Ring output returns to token order before the gated projection is applied."""
        module = GatedGroupedQueryAttention(
            config=self._config(), context={"cp_size": 4}, ring_cp_size=4,
        )
        module.bind_parallel(SimpleNamespace(cp_context=Mock(size=4, rank=0, mesh=_Mesh(4))))
        hidden_states = torch.randn(1, 2, 16)
        query, _, _, gate = module.project_qkv(hidden_states, None)
        expected = module.project_output(query, gate)

        with patch(
            "hyper_parallel.components.modules.attention.grouped_query_attention."
            "cp_grouped_query_attention.ring_attention",
            side_effect=lambda query, key, value, *args, **kwargs: query,
        ) as ring:
            actual, _ = module(hidden_states)

        torch.testing.assert_close(actual, expected)
        self.assertEqual(ring.call_args.kwargs["input_layout"], "BSND")
        self.assertEqual(ring.call_args.kwargs["load_balance"], "none")
