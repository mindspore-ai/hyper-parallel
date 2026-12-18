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
"""Pooled routing boundaries and separately differentiable indexer training."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.core.activation_memory.api import checkpoint, checkpoint_exclude_wrapper

from hyper_parallel.components.modules import (
    DeepseekSparseAttention, KPoolIndexer, KPoolSparseAttention, QSAIndexer, QwenSparseAttention, prepare_mtp_inputs,
)
from hyper_parallel.components.modules.attention.deepseek_sparse_attention import (
    CPDeepseekSparseAttentionModule, DeepseekSparseAttentionModule, deepseek_sparse_attention as dsa,
)
from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_indexer import export_token_routes
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.deepseek_sparse_attention_family import (
    sparse_attention_sharding,
)
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.components.losses.aux_loss import aux_loss_scale_context, bind_aux_loss_scale
from hyper_parallel.components.ops.impl.pooled_indexer_kl import block_indexer_kl
from hyper_parallel.components.ops.impl.pooled_indexer import block_scores
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    document_ranges, document_pool_indices,
)
from hyper_parallel.components.ops import (
    pooled_attention_kl, ops, block_sparse_attention, block_sparse_mla, pooled_indexer, pooled_indexer_kl, rope,
)
from hyper_parallel.components.ops.impl.pooled_indexer_kl import sparse_block_teacher
from hyper_parallel.components.ops.impl.block_sparse_attention import sort_routing_indices
from hyper_parallel.data.batching.runtime_input import PackedAttentionRuntime
from hyper_parallel.models.glm5_3_flash.glm5_3_flash_spec import model_sharding as glm_model_sharding
from hyper_parallel.data.batching.runtime_input import RuntimeInputContext
from hyper_parallel.components.functional.sparse_flash_mla import causal_prefix_plan
from hyper_parallel.distributed.context_parallel.sequence_dispatch import QueryPrefixPartition
from tests.common.rms_norm_reference import rms_norm_reference
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import precision_cases


def _config():
    return SimpleNamespace(hidden_size=16, q_lora_rank=8, index_n_heads=4, index_head_dim=8,
                           index_topk=4, index_kpool=4, qk_rope_head_dim=0, index_kpool_always_select_tail=True,
                           indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4,
                           indexer_compress_ratio=4, rms_norm_eps=1e-6)



class TestPooledIndexer(unittest.TestCase):
    """No cross-document route; forced tails; independent score gradients and zero rows."""

    def setUp(self) -> None:
        """Use native kernels for portable module checks."""
        kernel = patch("hyper_parallel.components.modules.common.rms_norm._rms_norm",
                       side_effect=rms_norm_reference)
        kernel.start()
        self.addCleanup(kernel.stop)
        self.previous = ops.get_backends()
        ops.set_backends({"rope": "native", "rms_norm": "native"})

    def tearDown(self) -> None:
        """Restore backend choices for other tests."""
        ops.set_backends(self.previous)

    def test_trainer_runtime_boundary_contract(self):
        """Pass validated packed lengths through the Trainer runtime without a dense mask."""
        runtime = PackedAttentionRuntime()
        context = RuntimeInputContext((2, 8), {"tp": 0, "cp": 0}, {"tp": 1, "cp": 1},
                                      {"attention_mode": "compressed"})
        batch = {"cu_seq_lens": torch.tensor([0, 3, 8, 16], dtype=torch.int32)}
        result = runtime.build_runtime_inputs(batch=batch, context=context)
        self.assertEqual(result, {"cu_seq_lens_q": (0, 3, 8, 16), "cu_seq_lens_k": (0, 3, 8, 16)})
        self.assertNotIn("attention_mask", result)
        for boundaries in ([0, 0, 16], [0, 8, 15]):
            with self.assertRaises(ValueError):
                runtime.build_runtime_inputs(batch={"cu_seq_lens": boundaries}, context=context)
        context = RuntimeInputContext((1, 8), {"tp": 0, "cp": 0}, {"tp": 1, "cp": 2},
                                      {"attention_mode": "compressed"})
        self.assertEqual(runtime.build_runtime_inputs(batch=batch, context=context), result)
        # The common runtime validates global coverage; attention validates batch-local documents.
        with self.assertRaisesRegex(ValueError, "batch boundary"):
            document_ranges(2, 8, (9, 16))


    def test_packed_matches_separate_documents(self):
        """Match independently routed documents, including forced tails and batch boundaries."""
        generator = torch.Generator().manual_seed(81)
        x = torch.randn(2, 13, 16, generator=generator)
        latent = torch.randn(2, 13, 8, generator=generator)
        angle = torch.randn(2, 13, 2, generator=generator).repeat(1, 1, 2)
        positions = (angle.cos(), angle.sin())
        for module in (KPoolIndexer(config=_config()), QSAIndexer(config=_config())):
            is_glm = isinstance(module, KPoolIndexer)
            extra = latent if is_glm else positions
            route = module(x, extra, actual_seq_len=(3, 8, 13, 17, 26))
            for b, start, end in ((0, 0, 3), (0, 3, 8), (0, 8, 13), (1, 0, 4), (1, 4, 13)):
                subextra = latent[b:b+1, start:end] if is_glm else tuple(v[b:b+1, start:end] for v in positions)
                reference = module(x[b:b+1, start:end], subextra)[0]
                reference = torch.where(reference >= 0, reference + start, reference)
                torch.testing.assert_close(route[b, start:end], reference)
                for row in range(start, end):
                    selected = route[b, row][route[b, row] >= 0].tolist()
                    self.assertEqual(len(selected), len(set(selected)))
                    self.assertTrue(all(start <= token <= row for token in selected))
                    tail_start = start + ((row - start + 1) // 4) * 4
                    self.assertTrue(set(range(tail_start, row + 1)).issubset(selected))

    def test_indexer_kl_trains_parameters_not_backbone(self):
        """Keep indexer KL gradients off the detached backbone inputs."""
        generator = torch.Generator().manual_seed(82)
        for module in (KPoolIndexer(config=_config()), QSAIndexer(config=_config())):
            x = torch.randn(1, 13, 16, generator=generator, requires_grad=True)
            latent = torch.randn(1, 13, 8, generator=generator, requires_grad=True)
            if isinstance(module, KPoolIndexer):
                q, k, gate, weight = module.project(x, latent)
                pooled = module.pool(k[0], gate[0])
                weights = weight[0]
            else:
                angles = torch.randn(1, 13, 4, generator=generator)
                positions = (angles.cos(), angles.sin())
                query_key = module.project(x, positions)
                self.assertEqual(len(query_key), 2)
                q, k = query_key[:2]
                pooled = module.pool(k[0], tuple(v[0] for v in positions))
                weights = None
            logits = block_scores(q[0], pooled, weights)
            valid = (torch.arange(3)[None, :] + 1) * 4 <= torch.arange(1, 14)[:, None]
            teacher = torch.rand(logits.shape, generator=generator, requires_grad=True)
            loss = block_indexer_kl(logits, teacher, valid)
            self.assertTrue(torch.isfinite(loss).all())
            torch.testing.assert_close(loss[:3], torch.zeros(3))
            loss.sum().backward()
            self.assertIsNone(x.grad)
            self.assertIsNone(latent.grad)
            self.assertIsNone(teacher.grad)
            for name, parameter in module.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_kl_gradient_and_teacher_isolation(self):
        logits = torch.tensor([[0.2, -0.1, 1.1], [0.2, 1.2, 4.0]], requires_grad=True)
        teacher = torch.tensor([[1., 3., 2.], [0., 0., 0.]], requires_grad=True)
        valid = torch.tensor([[True, True, False], [False, False, False]])
        block_indexer_kl(logits, teacher, valid).sum().backward()
        expected = torch.zeros_like(logits)
        expected[0, :2] = logits.detach()[0, :2].softmax(-1) - torch.tensor([0.25, 0.75])
        torch.testing.assert_close(logits.grad, expected)
        self.assertIsNone(teacher.grad)

    def test_packed_causal_prefix_contract(self):
        """Query offsets and pooled bank offsets retain document ownership."""
        layout = causal_prefix_plan((4, 3), (9, 6))
        self.assertEqual(layout.query_positions('cpu').tolist(), [5, 6, 7, 8, 3, 4, 5])
        self.assertEqual(document_pool_indices(layout.k_lengths, 4, torch.device('cpu')).tolist(),
                         [[0, 1, 2, 3], [4, 5, 6, 7], [9, 10, 11, 12]])
        self.assertEqual(layout.query_key_starts('cpu', 4).tolist(), [0, 0, 0, 0, 2, 2, 2])
        self.assertEqual(layout.valid_query_count(4), 7)
        context = SimpleNamespace(size=2, rank=1)
        partition = QueryPrefixPartition.build(document_ranges(2, 10, (3, 10, 20)),
                                               5, context.size, context.rank, torch.device('cpu'))
        self.assertEqual(causal_prefix_plan(partition.q_lengths, partition.k_lengths).query_offsets, (2, 5))
        self.assertEqual(partition.query_rows.tolist(), list(range(10)))
        self.assertEqual(partition.key_rows.tolist(), list(range(3, 20)))
        with self.assertRaisesRegex(ValueError, 'cover'):
            causal_prefix_plan((5,), (3,))


class TestPooledSparseTraining(unittest.TestCase):
    """Exercise actual sparse routing, forced tails and teacher gradient isolation."""

    def test_native_operator_contracts(self) -> None:
        """Cover routing, independent/shared KV and KL with the common formula oracles."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for family in ("pooled_indexer", "block_sparse_attention", "block_sparse_mla", "pooled_indexer_kl"):
                for case in precision_cases(family, dtype):
                    with self.subTest(family=family, variant=case.variant, dtype=dtype):
                        check_case(case)

    @staticmethod
    def _sparse_routes(batch, length, pool):
        """Build sparse block IDs and their independent dense token mask."""
        ids = torch.full((batch, length, 2), -1, dtype=torch.int32)
        allowed = torch.zeros(batch, length, length, dtype=torch.bool)
        for b in range(batch):
            for row in range(length):
                complete = (row + 1) // pool
                if complete:
                    for slot in range(min(complete, 2)):
                        selected = (complete-1+b-slot) % complete
                        ids[b, row, slot] = selected
                        allowed[b, row, selected*pool:(selected+1)*pool] = True
                allowed[b, row, complete*pool:row+1] = True
        return ids, allowed

    def test_routing_sort_preserves_large_integer_ids(self):
        """FP32 sorting must not merge adjacent IDs outside its exact integer range."""
        for bound in (64, 2**24, 2**24 + 2):
            for dtype in (torch.int32, torch.int64):
                ids = torch.tensor([[bound, 0, bound - 1, 3, bound]], dtype=dtype)
                expected = torch.tensor([[0, 3, bound - 1, bound, bound]], dtype=dtype)
                torch.testing.assert_close(sort_routing_indices(ids, bound), expected, rtol=0, atol=0)

    def test_teacher_packed_prefix_matches_independent_block_mass(self):
        """Packed CP suffixes retain document-local keys and the student's block order."""
        torch.manual_seed(195)
        layout = causal_prefix_plan((3, 17, 9), (3, 23, 25))
        pool, width, heads, kv_heads, dim = 4, 3, 4, 2, 8
        query = torch.randn(1, sum(layout.q_lengths), heads, dim)
        key = torch.randn(1, sum(layout.k_lengths), kv_heads, dim)
        lse = torch.randn(1, query.shape[1], heads)
        ids = torch.full((1, query.shape[1], width), -1, dtype=torch.int32)
        expected = torch.zeros_like(ids, dtype=torch.float32)
        q_start = k_start = 0
        for q_length, k_length in zip(layout.q_lengths, layout.k_lengths):
            for row in range(q_length):
                complete = (k_length - q_length + row + 1) // pool
                selected = torch.randperm(complete)[:width]
                ids[0, q_start + row, :len(selected)] = selected
                for slot, block in enumerate(selected.tolist()):
                    keys = key[0, k_start + block * pool:k_start + (block + 1) * pool]
                    keys = keys.repeat_interleave(heads // kv_heads, dim=1)
                    scores = (query[0, q_start + row] * keys).sum(-1) * dim**-0.5
                    expected[0, q_start + row, slot] = (scores - lse[0, q_start + row]).exp().sum(0).mean()
            q_start += q_length
            k_start += k_length
        expected /= expected.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
        actual = sparse_block_teacher(query, key, lse, ids, pool_size=pool, scale=dim**-0.5,
                                      sequence_layout=layout)
        torch.testing.assert_close(actual, expected)

    def test_sparse_teacher_and_gradients_match_independent_formula(self):
        """Compare the sparse teacher and gradients against independent attention formulas."""
        torch.manual_seed(194)
        batch, length, heads, kv_heads, dim, pool = 2, 13, 4, 2, 8, 4
        ids, allowed = self._sparse_routes(batch, length, pool)
        values = [torch.randn(batch, length, h, dim) for h in (heads, kv_heads, kv_heads)]
        actual_inputs = [x.clone().requires_grad_() for x in values]
        reference_inputs = [x.clone().requires_grad_() for x in values]
        previous = ops.get_backends()
        try:
            ops.set_backends({"block_sparse_attention": "native", "pooled_indexer_kl": "native"})
            output, lse = block_sparse_attention(*actual_inputs, ids, block_size=pool, scale=dim**-0.5)
            q, k, v = reference_inputs
            k, v = (x.repeat_interleave(heads//kv_heads, dim=2).transpose(1, 2) for x in (k, v))
            scores = (q.transpose(1, 2) @ k.transpose(-1, -2)) * dim**-0.5
            scores = scores.masked_fill(~allowed[:, None], float("-inf"))
            probs = scores.softmax(-1)
            expected = (probs @ v).transpose(1, 2)
            upstream = torch.randn_like(output)
            output.backward(upstream)
            expected.backward(upstream)
            torch.testing.assert_close(output, expected)
            for actual, reference in zip(actual_inputs, reference_inputs):
                torch.testing.assert_close(actual.grad, reference.grad)
            teacher = sparse_block_teacher(q, reference_inputs[1], lse, ids,
                                            pool_size=pool, scale=dim**-0.5)
            self.assertFalse(teacher.requires_grad)
            self.assertFalse(lse.requires_grad)
            self.assertTrue(torch.equal(teacher[:, :pool-1], torch.zeros_like(teacher[:, :pool-1])))
            torch.testing.assert_close(teacher[:, pool-1:].sum(-1), torch.ones(batch, length-pool+1))
            mass = probs.detach().mean(1)[..., :length//pool*pool].unflatten(-1, (-1, pool)).sum(-1)
            expected_teacher = mass.gather(-1, ids.clamp_min(0).long()).masked_fill(ids < 0, 0)
            expected_teacher /= expected_teacher.sum(-1, keepdim=True).clamp_min(1e-20)
            torch.testing.assert_close(teacher, expected_teacher)
            # TP must combine raw block mass, not average independently normalized teachers.
            other_mass = probs.detach()[:, 2:].mean(1)[..., :length//pool*pool].unflatten(-1, (-1, pool)).sum(-1)
            other_mass = other_mass.gather(-1, ids.clamp_min(0).long()).masked_fill(ids < 0, 0)
            partitioned = sparse_block_teacher(q[:, :, :2], reference_inputs[1][:, :, :1], lse[:, :, :2], ids,
                                                pool_size=pool, scale=dim**-0.5,
                                                head_reduce=lambda value: value + other_mass)
            torch.testing.assert_close(partitioned, expected_teacher)
            # Independent row-wise student oracle also covers empty and one-class rows.
            iq = torch.randn(batch, length, 4, 8, requires_grad=True)
            ik = torch.randn(batch, length//pool, 8, requires_grad=True)
            iw = torch.randn(batch, length, 4, requires_grad=True)
            target = teacher.clone().requires_grad_()
            loss = pooled_indexer_kl(iq, ik, iw, ids, target, pool_size=pool)
            references = [t.detach().clone().requires_grad_() for t in (iq, ik, iw)]
            expected_loss = references[0].sum()*0 + references[1].sum()*0 + references[2].sum()*0
            for b in range(batch):
                for row in range(length):
                    valid = ids[b, row] >= 0
                    if valid.any():
                        selected = references[1][b, ids[b, row, valid].long()]
                        scores = (references[0][b, row] @ selected.T * 8**-0.5).relu()
                        scores = (scores * references[2][b, row, :, None]).sum(0)
                        target_row = expected_teacher[b, row, valid]
                        expected_loss += (target_row * (target_row.log() - scores.log_softmax(-1))).sum()
            loss.backward()
            expected_loss.backward()
            torch.testing.assert_close(loss, expected_loss)
            self.assertIsNone(target.grad)
            for actual, reference in zip((iq, ik, iw), references):
                torch.testing.assert_close(actual.grad, reference.grad)
        finally:
            ops.set_backends(previous)


class TestCompletePooledAttention(unittest.TestCase):
    """Complete-module math, construction and auxiliary-gradient scaling contracts."""

    def setUp(self) -> None:
        """Select portable eager operations for module comparisons."""
        kernel = patch("hyper_parallel.components.modules.common.rms_norm._rms_norm",
                       side_effect=rms_norm_reference)
        kernel.start()
        self.addCleanup(kernel.stop)
        self.previous = ops.get_backends()
        ops.set_backends(dict.fromkeys(('rope', 'rms_norm', 'pooled_indexer',
                                        'block_sparse_attention', 'block_sparse_mla', 'pooled_indexer_kl'), 'native'))
        torch.manual_seed(91)

    def tearDown(self) -> None:
        """Restore the previous process-wide operator configuration."""
        ops.set_backends(self.previous)

    @staticmethod
    def config() -> SimpleNamespace:
        """Keep a small common model with two selectable complete blocks."""
        config = _config()
        config.index_topk = config.indexer_budget = 8
        config.num_attention_heads, config.num_key_value_heads, config.head_dim = 4, 2, 8
        config.qk_nope_head_dim, config.kv_lora_rank, config.v_head_dim = 8, 16, 8
        config.attention_dropout, config.attention_bias, config.initializer_range = 0.0, False, 0.02
        return config

    @staticmethod
    def positions(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Create partial RoPE inputs matching the batch and token dimensions."""
        angles = torch.arange(x.shape[1], device=x.device).float()[:, None] * torch.tensor([0.1, 0.2])
        angles = angles.repeat(1, 2).unsqueeze(0).expand(x.shape[0], -1, -1)
        return angles.cos(), angles.sin()

    def test_dense_oracle_and_parameter_identity(self):
        """Match dense attention when the budget covers all keys and preserve adopted parameters."""
        for factory in (QwenSparseAttention, KPoolSparseAttention):
            with self.subTest(family=factory.__name__):
                model = factory(config=self.config())
                adopted = factory(module=model)
                self.assertEqual(list(model.state_dict()), list(adopted.state_dict()))
                for name, parameter in model.named_parameters():
                    self.assertIs(parameter, dict(adopted.named_parameters())[name], name)
                reference = factory(config=self.config(), indexer_loss_coeff=model.indexer_loss_coeff)
                reference.load_state_dict(model.state_dict())
                x = torch.randn(2, 13, 16, requires_grad=True)
                other = x.detach().clone().requires_grad_()
                is_qsa = factory is QwenSparseAttention
                positions = self.positions(x)
                result = model(x, positions)[0] if is_qsa else model(x)[0]
                with torch.no_grad():
                    state = (reference.prepare_attention_inputs(other, positions) if is_qsa
                             else reference.prepare_attention_inputs(other))[-1]
                if is_qsa:
                    q, gate = reference.q_proj(other).reshape(2, 13, 4, 16).chunk(2, -1)
                    key = reference.k_proj(other).reshape(2, 13, 2, 8)
                    q = rope(reference.q_norm(q), positions[0].unsqueeze(2), positions[1].unsqueeze(2))
                    key = rope(reference.k_norm(key), positions[0].unsqueeze(2), positions[1].unsqueeze(2))
                    value = reference.v_proj(other).reshape(2, 13, 2, 8)
                    key, value = key.repeat_interleave(2, 2), value.repeat_interleave(2, 2)
                else:
                    q = reference.q_b_proj(reference.q_a_layernorm(reference.q_a_proj(other))).reshape(2, 13, 4, 8)
                    bank = reference.kv_a_layernorm(reference.kv_a_proj_with_mqa(other))
                    key, value = reference.kv_b_proj(bank).reshape(2, 13, 4, 16).chunk(2, -1)
                pool = reference.indexer.pool_size
                tokens = torch.arange(13)
                blocks = tokens // pool
                selected = (state.indices[..., None] == blocks).any(-2)
                rows = torch.arange(1, 14)
                selected |= blocks[None, None] == (rows // pool)[None, :, None]
                selected &= tokens[None, None] < rows[None, :, None]
                scores = torch.einsum('bqhd,bkhd->bhqk', q, key) * reference.scaling
                probability = scores.masked_fill(~selected[:, None], float('-inf')).softmax(-1)
                expected = torch.einsum('bhqk,bkhd->bqhd', probability, value)
                if is_qsa:
                    expected = expected * gate.sigmoid()
                expected = reference.o_proj(expected.flatten(-2))
                torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-6)
                upstream = torch.randn_like(result)
                result.backward(upstream)
                expected.backward(upstream)
                torch.testing.assert_close(x.grad, other.grad, rtol=5e-5, atol=2e-6)
                for name, parameter in model.named_parameters():
                    oracle = dict(reference.named_parameters())[name]
                    if name.startswith('indexer.'):
                        self.assertIsNone(parameter.grad, name)
                    else:
                        torch.testing.assert_close(parameter.grad, oracle.grad, rtol=5e-5, atol=2e-6, msg=name)

    def test_fp32_parameters_with_autocast(self):
        """Norm and pooling outputs retain the projection dtype at fused-op boundaries."""
        for factory in (QwenSparseAttention, KPoolSparseAttention):
            with self.subTest(family=factory.__name__):
                model = factory(config=self.config(), indexer_loss_coeff=0.01)
                x = torch.randn(2, 13, 16, requires_grad=True)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    output = model(x, self.positions(x))[0] if factory is QwenSparseAttention else model(x)[0]
                    loss = output.float().square().mean()
                loss.backward()
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue(any(p.grad is not None for p in model.indexer.parameters()))

    def test_disabled_kl_keeps_cp_indexer_out_of_optimizer(self):
        """Feature: Optional indexer KL under CP.
        Description: Pack the indexer bank with main KV while KL is disabled.
        Expectation: Indexer gradients stay absent and AdamW leaves it unchanged."""
        for factory in (QwenSparseAttention, KPoolSparseAttention):
            for ratio, overlap in ((1, False), (4, False), (4, True)):
                config = self.config()
                config.index_kpool = config.indexer_compress_ratio = ratio
                model = factory(config=config, context={'cp_size': 2}, indexer_loss_coeff=0, overlap=overlap)
                # Only gradient reachability is under test; duplicate a peer payload on CPU.
                model.cp_context = SimpleNamespace(size=2, rank=0, gather_sequence=lambda tensor, dim: (
                    torch.cat((tensor, tensor), dim=dim), None),
                    launch_gather_sequence=lambda tensor, dim: SimpleNamespace(
                        wait=lambda: (torch.cat((tensor, tensor), dim=dim), None)))
                before = {name: p.detach().clone() for name, p in model.indexer.named_parameters()}
                # Automatic kernel selection can initialize NPU even for this CPU-only test.
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1,
                                              foreach=False, fused=False)
                x = torch.randn(1, 4, config.hidden_size, requires_grad=True)
                args = (self.positions(x),) if factory is QwenSparseAttention else ()
                model(x, *args)[0].sum().backward()
                for name, parameter in model.indexer.named_parameters():
                    self.assertIsNone(parameter.grad, name)
                optimizer.step()
                for name, parameter in model.indexer.named_parameters():
                    torch.testing.assert_close(parameter, before[name], rtol=0, atol=0, msg=name)

    def test_checkpoint_accumulation_matches_explicit_kl(self):
        """Feature: Auxiliary KL with checkpoint and accumulation.
        Description: Compare injected KL with an explicit auxiliary objective.
        Expectation: Main and indexer gradients match across two microbatches."""
        for factory in (QwenSparseAttention, KPoolSparseAttention):
            model = factory(config=self.config(), indexer_loss_coeff=0.1)
            reference = factory(config=self.config(), indexer_loss_coeff=0.1)
            reference.load_state_dict(model.state_dict())
            model.indexer.enable_selection_exclude()
            model.indexer.teacher = checkpoint_exclude_wrapper(model.indexer.teacher)
            for micro in range(2):
                x = torch.randn(2, 13, 16, requires_grad=True)
                inputs = (x, self.positions(x)) if factory is QwenSparseAttention else (x,)
                with patch("hyper_parallel.components.ops.impl.pooled_indexer.pooled_indexer",
                           wraps=pooled_indexer) as select, \
                        patch("hyper_parallel.components.modules.common.pooled_teacher.sparse_block_teacher",
                              wraps=sparse_block_teacher) as teacher:
                    with aux_loss_scale_context():
                        output = checkpoint(model, *inputs, use_reentrant=False)[0]
                        forward_calls = select.call_count
                        loss = output.square().mean()
                        bind_aux_loss_scale(loss)
                        (loss / 2).backward()
                    self.assertEqual(forward_calls, 2)
                    self.assertEqual(select.call_count, forward_calls)
                    self.assertEqual(teacher.call_count, 1)
                prepared = reference.prepare_attention_inputs(*inputs)
                index = prepared[-1]
                if factory is QwenSparseAttention:
                    q, k, v, gate, _ = prepared
                    out, lse = block_sparse_attention(q, k, v, index.indices, block_size=4,
                                                     scale=reference.scaling)
                    out = reference.project_output(out, gate)
                else:
                    q, k, _ = prepared
                    out, lse = block_sparse_mla(q, k, index.indices, block_size=4,
                                               scale=reference.scaling)
                    out = reference.project_output(out)
                kl_fn = pooled_attention_kl
                kl = kl_fn(q, k, lse, index, pool_size=4, scale=reference.scaling)
                ((out.square().mean() + 0.1 * kl) / 2).backward()
                self.assertTrue(torch.isfinite(kl), f'microbatch {micro}')
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[name].grad,
                                           rtol=2e-5, atol=2e-7, msg=name)
            self.assertGreater(sum(p.grad.abs().sum() for p in model.indexer.parameters()), 0)
            # With no complete pool the auxiliary graph still supplies finite zero gradients.
            model.zero_grad(set_to_none=True)
            short = torch.randn(2, 3, 16)
            result = model(short, self.positions(short))[0] if factory is QwenSparseAttention else model(short)[0]
            result.sum().backward()
            for name, parameter in model.indexer.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                torch.testing.assert_close(parameter.grad, torch.zeros_like(parameter), msg=name)

    def test_unsupported_contract_and_meta_initialization(self):
        """Feature: Model-family input and parallelism contracts.
        Description: Check unsupported inputs and meta parameter initialization.
        Expectation: Invalid combinations fail and initialized parameters are finite."""
        mixed = torch.nn.Module()
        mixed.config = SimpleNamespace(layer_types=['linear_attention', 'indexed_attention'])
        with self.assertRaisesRegex(ValueError, 'GLM CP requires an explicit linear_attention_backend'):
            glm_model_sharding(model=mixed, context=SimpleNamespace(axis_sizes={'cp': 2}))
        for factory in (QwenSparseAttention, KPoolSparseAttention):
            with self.assertRaisesRegex(ValueError, 'divisible by TP'):
                factory(config=self.config(), context={'tp_size': 3})
            cp = factory(config=self.config(), context={'cp_size': 2})
            self.assertTrue(type(cp).__name__.startswith('CP'))
            with torch.device('meta'):
                model = factory(config=self.config())
            model.to_empty(device='cpu')
            model.reset_parameters()
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
            x = torch.randn(1, 5, 16)
            inputs = (x, self.positions(x)) if factory is QwenSparseAttention else (x,)
            with self.assertRaisesRegex(ValueError, 'custom mask'):
                model(*inputs, attention_mask=torch.ones(1, 5))
            model(*inputs, input_ids=torch.zeros(1, 5, dtype=torch.long), use_cache=False)
            with self.assertRaisesRegex(ValueError, 'KV cache'):
                model(*inputs, use_cache=True)
            with self.assertRaisesRegex(ValueError, 'strictly increasing'):
                model(*inputs, actual_seq_len=(0, 5))


    def test_packed_attention_and_kl_match_document_reference(self):
        """Uneven B2 documents use token-weighted KL and never pool across a boundary."""
        ends = (3, 17, 22, 34)
        ranges = document_ranges(2, 17, ends)
        count = sum(end-start for _, start, end in ranges)
        for factory in (QwenSparseAttention, KPoolSparseAttention):
            model = factory(config=self.config(), indexer_loss_coeff=0.1)
            reference = factory(config=self.config(), indexer_loss_coeff=0.1)
            reference.load_state_dict(model.state_dict())
            for _ in range(2):
                x = torch.randn(2, 17, 16, requires_grad=True)
                other = x.detach().clone().requires_grad_()
                pos = self.positions(x)
                args = (pos,) if factory is QwenSparseAttention else ()
                with aux_loss_scale_context():
                    result = checkpoint(model, x, *args, cu_seq_lens=(0, *ends), use_reentrant=False)[0]
                    lm = result.square().mean()
                    bind_aux_loss_scale(lm)
                    (lm/2).backward()
                outputs, losses = [], []
                for b, start, end in ranges:
                    subargs = (tuple(v[b:b+1, start:end] for v in pos),) if args else ()
                    prepared = reference.prepare_attention_inputs(other[b:b+1, start:end], *subargs)
                    q, k, index = prepared[0], prepared[1], prepared[-1]
                    if args:
                        out, lse = block_sparse_attention(q, k, prepared[2], index.indices, block_size=4,
                                                         scale=reference.scaling)
                        out = reference.project_output(out, prepared[3])
                    else:
                        out, lse = block_sparse_mla(q, k, index.indices, block_size=4,
                                                   scale=reference.scaling)
                        out = reference.project_output(out)
                    outputs.append(out)
                    kl_fn = pooled_attention_kl
                    kl = kl_fn(q, k, lse, index, pool_size=4,
                                             scale=reference.scaling)
                    losses.append(kl * (end-start)/count)
                expected = torch.cat(outputs, dim=1).reshape_as(other)
                ((expected.square().mean()+0.1*sum(losses))/2).backward()
                torch.testing.assert_close(result, expected)
                torch.testing.assert_close(x.grad, other.grad)
                flatargs = (tuple(v.flatten(0, 1) for v in pos),) if args else ()
                with torch.no_grad():
                    flattened = model(x.detach().flatten(0, 1), *flatargs, actual_seq_len=ends)[0]
                torch.testing.assert_close(flattened.reshape_as(result), result)
            for name, parameter in model.named_parameters():
                torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[name].grad,
                                           rtol=2e-5, atol=2e-7, msg=name)
            self.assertGreater(sum(p.grad.abs().sum() for p in model.indexer.parameters()), 0)



    def test_glm_shared_routes_match_dense_oracle(self):
        """Shared layers keep their own MLA parameters and reuse only discrete token routes."""
        ends = (3, 17, 22, 34)
        config = self.config()
        config.indexer_types = ['full', 'shared', 'shared']
        producer = KPoolSparseAttention(config=config, layer_idx=0, indexer_loss_coeff=0.1)
        shared = KPoolSparseAttention(config=config, layer_idx=1, indexer_loss_coeff=0.1)
        last = KPoolSparseAttention(config=config, layer_idx=2)
        self.assertIsNone(shared.indexer)
        self.assertFalse(any(n.startswith('indexer.') for n, _ in shared.named_parameters()))
        x = torch.randn(2, 17, 16, requires_grad=True)
        middle, _, routes = producer(x, actual_seq_len=ends)
        result, _, forwarded = shared(middle, actual_seq_len=ends, prev_topk_indices=routes)
        torch.testing.assert_close(routes, forwarded)
        expected = torch.zeros_like(result)
        for b, start, end in document_ranges(2, 17, ends):
            local = routes[b:b+1, start:end]
            local = torch.where(local >= 0, local-start, -1)
            q, bank, _ = shared.prepare_attention_inputs(middle[b:b+1, start:end], local)
            tokens = torch.arange(end-start)
            allowed = (local.unsqueeze(-1) == tokens).any(-2)
            scores = torch.einsum('bqhd,bkhd->bhqk', q, bank.expand(-1, -1, config.num_attention_heads, -1))
            probs = (scores*shared.scaling).masked_fill(~allowed[:, None], float('-inf')).softmax(-1)
            out = torch.einsum('bhqk,bkhd->bqhd', probs, bank.expand(-1, -1, config.num_attention_heads, -1))
            expected[b:b+1, start:end] = shared.project_output(out)
        torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-6)
        final, _, no_routes = last(result, actual_seq_len=ends, prev_topk_indices=forwarded)
        self.assertIsNone(no_routes)
        final.square().mean().backward()
        for module in (producer, shared, last):
            for name, parameter in module.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        with self.assertRaisesRegex(ValueError, 'requires matching previous'):
            shared(x)

    def test_dsa_pooled_independent_and_meta(self) -> None:
        """
        Feature: Independent pooled DSA
        Description: Pass aligned MTP metadata and build a second layer on the meta device.
        Expectation: The layer preserves the ordinary DSA result, requested dtype and device.
        """
        config = self.config()
        config.num_hidden_layers = 2
        config.mtp_dsa_indexer_types = ["full", "full"]
        ids = torch.arange(16)[None]
        inputs = prepare_mtp_inputs(ids, num_depths=2, position_ids=ids)
        layer = DeepseekSparseAttention(config=config, layer_idx=2)
        self.assertIs(type(layer), DeepseekSparseAttentionModule)
        self.assertIn("linear_qkv.weight", layer.state_dict())
        context = SimpleNamespace(mesh_dim_names=("cp", "tp"), axis_sizes={"cp": 2, "tp": 2}, sequence_parallel=False)
        spec = sparse_attention_sharding(module=layer, module_fqn="", member=None, context=context)
        self.assertEqual(spec.params["q_b_proj.weight"]["tp"], Shard(0))
        for name in ("linear_qkv.weight", "indexer.index_kpool_compress_ape", "indexer.index_kpool_compress_gate"):
            self.assertEqual(spec.params[name], {"cp": Replicate(), "tp": Replicate()})
        x = torch.randn(1, 16, 16)
        output, weights = layer(x, **inputs.decoder_kwargs[0])
        self.assertIsNone(weights)
        self.assertEqual(output.shape, x.shape)
        config.device, config.dtype = "meta", "bfloat16"
        meta = DeepseekSparseAttention(config=config, layer_idx=3)
        self.assertTrue(all(p.is_meta and p.dtype == torch.bfloat16 for p in meta.parameters()))
        with self.assertRaisesRegex(ValueError, "only sparse"):
            DeepseekSparseAttention(config=config, layer_idx=3, dense_warmup=True)

    def test_dsa_pooled_routes_match_glm_and_gradients(self) -> None:
        """
        Feature: Compatibility between pooled DSA and GLM token routes
        Description: Run two packed layers with identical weights, forced tails and KL.
        Expectation: Expanded block routes, outputs and gradients match the GLM entry point.
        """
        config = self.config()
        config.indexer_types = ["full", "shared"]
        config.num_hidden_layers = 2
        config.dsa_index_share_loss = "leader"
        config.dsa_loss_coeff = 0.1
        ends = (3, 19, 25, 38)
        legacy = [KPoolSparseAttention(config=config, layer_idx=i, indexer_loss_coeff=0.1) for i in range(2)]
        layers = [DeepseekSparseAttention(config=config, layer_idx=i) for i in range(2)]
        for old, new in zip(legacy, layers):
            converted = DeepseekSparseAttention(module=old)
            self.assertIs(type(converted), DeepseekSparseAttentionModule)
            self.assertIs(converted.indexer, old.indexer)
            self.assertEqual(len(converted.make_transforms()), 1)
            new.load_state_dict(converted.state_dict(), strict=True)
        self.assertIsNone(layers[1].indexer)
        x = torch.randn(2, 19, 16, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        old, _, routes = legacy[0](x, actual_seq_len=ends)
        reference, _, _ = legacy[1](old, prev_topk_indices=routes, actual_seq_len=ends)
        new, _, state = layers[0](y, actual_seq_len=ends)
        actual, _, returned = layers[1](new, index_state=state, actual_seq_len=ends)
        self.assertIs(state, returned)
        self.assertEqual(tuple(state.topk.shape), (1, 38, 2))
        self.assertFalse(state.topk.requires_grad)
        lengths = (3, 16, 6, 13)
        layout = causal_prefix_plan(lengths, lengths)
        tokens = export_token_routes(state.topk, 4, layout)
        starts = torch.tensor([0] * 3 + [3] * 16 + [0] * 6 + [6] * 13).view(1, -1, 1)
        exported = torch.where(tokens >= 0, tokens + starts, -1).to(torch.int32)
        torch.testing.assert_close(exported.reshape_as(routes), routes)
        torch.testing.assert_close(actual, reference)
        for output in (reference, actual):
            output.square().mean().backward()
        torch.testing.assert_close(x.grad, y.grad)
        for old, new in zip(legacy, layers):
            gradients = {key: param.grad for key, param in new.named_parameters()}
            gradients["q_a_proj.weight"], gradients["kv_a_proj_with_mqa.weight"] = (
                gradients.pop("linear_qkv.weight").split((config.q_lora_rank, config.kv_lora_rank))
            )
            for name, param in old.named_parameters():
                torch.testing.assert_close(param.grad, gradients[name], msg=name)
        self.assertGreater(layers[0].indexer.index_kpool_compress_gate.grad.norm(), 0)

    @staticmethod
    def _pooled_rope_reference(layer, hidden, source, positions, indices):
        """Apply a dense token mask and unabsorbed, head-expanded K/V as an independent oracle."""
        q_dim, kv_dim, rotary = layer.q_lora_rank, layer.kv_lora_rank, layer.qk_rope_head_dim
        q = layer.linear_qkv(hidden)[..., :q_dim]
        q = layer.q_b_proj(layer.q_a_layernorm(q)).unflatten(-1, (layer.num_heads, -1))
        q, qr = q.split((layer.qk_nope_head_dim, rotary), dim=-1)
        _, latent, kr = layer.linear_qkv(source).split((q_dim, kv_dim, rotary), dim=-1)
        kv = layer.kv_b_proj(layer.kv_a_layernorm(latent)).unflatten(-1, (layer.num_heads, -1))
        key, value = kv.split((layer.qk_nope_head_dim, layer.v_head_dim), dim=-1)
        cos, sin = (item.unsqueeze(2) for item in positions)
        qr, kr = rope(qr, cos, sin), rope(kr.unsqueeze(2), cos, sin)
        scores = torch.einsum("bqhd,bkhd->bhqk", q, key) + torch.einsum("bqhd,bkhd->bhqk", qr, kr)
        routes = export_token_routes(indices, layer.index_kpool)
        visible = (routes[..., None] == torch.arange(hidden.size(1))).any(dim=-2)
        scaled = (scores * layer.scaling).masked_fill(~visible[:, None], -torch.inf)
        return layer.o_proj(torch.einsum("bhqk,bkhd->bqhd", scaled.softmax(-1), value).flatten(2))

    def test_dsa_pooled_rotary_index_share(self) -> None:
        """
        Feature: Native DSA rotary channels with pooled selection
        Description: Reuse block IDs with either current or shared rotary KV and compare to dense masked MLA.
        Expectation: Both outputs and gradients match the unabsorbed token-level reference.
        """
        for share_kv in (False, True):
            config = self.config()
            config.qk_rope_head_dim = 4
            config.rotary_interleaved = False
            config.num_hidden_layers = 2
            config.mtp_share_parameters = True
            config.mtp_dsa_indexer_types = ["full", "shared"]
            config.mtp_share_kv_cache = share_kv
            layer = DeepseekSparseAttention(config=config, layer_idx=2)
            x, y = [torch.randn(1, 19, 16, requires_grad=True) for _ in range(2)]
            positions = self.positions(x)
            full, _, state = layer(x, positions)
            output, _, reused = layer(y, positions, index_state=state, mtp_step=1)
            self.assertIs(reused, state)
            self.assertEqual(state.pool_size, 4)
            if share_kv:
                self.assertEqual(state.kv_bank[1].shape, (1, 19, 1, 4))
            full_ref = self._pooled_rope_reference(layer, x, x, positions, state.topk)
            out_ref = self._pooled_rope_reference(layer, y, x if share_kv else y, positions, state.topk)
            torch.testing.assert_close((full, output), (full_ref, out_ref))
            params = (x, y, layer.linear_qkv.weight, layer.kv_b_proj.weight)
            actual = torch.autograd.grad((full + output).square().sum(), params)
            expected = torch.autograd.grad((full_ref + out_ref).square().sum(), params)
            torch.testing.assert_close(actual, expected)

    def test_dsa_pooled_configuration_and_state(self) -> None:
        """
        Feature: Validation of pooled and token IndexShare groups
        Description: Exercise invalid budgets, mismatched pool widths and incompatible routing modes.
        Expectation: Invalid settings or cross-mode state fail before using the shared selection.
        """
        config = self.config()
        config.num_hidden_layers = 2
        config.dsa_indexer_types = ["full", "shared"]
        hidden = torch.randn(1, 15, 16)
        _, _, state = DeepseekSparseAttention(config=config, layer_idx=0)(hidden)
        for size in (1, 2, None):
            config.index_kpool = size
            consumer = DeepseekSparseAttention(config=config, layer_idx=1)
            with self.assertRaisesRegex(ValueError, "pool size"):
                consumer(hidden, index_state=state)
        for size in (True, 0, 3, -1):
            config.index_kpool = size
            with self.assertRaisesRegex(ValueError, "index_kpool"):
                DeepseekSparseAttention(config=config, layer_idx=0)

    def test_dsa_pooled_untied_teacher_gradient(self) -> None:
        """
        Feature: Pooled Indexer supervision across distinct MTP layers
        Description: Backpropagate only the Shared output with an independent KV projection.
        Expectation: The second teacher updates the first Indexer without updating its main KV.
        """
        config = self.config()
        config.num_hidden_layers = 2
        config.mtp_dsa_indexer_types = ["full", "shared"]
        config.dsa_loss_coeff = 0.1
        first, second = [DeepseekSparseAttention(config=config, layer_idx=i) for i in (2, 3)]
        self.assertIsNone(second.indexer)
        _, _, state = first(torch.randn(1, 32, 16))
        output, _, _ = second(torch.randn(1, 32, 16), index_state=state)
        output.square().mean().backward()
        self.assertGreater(first.indexer.index_kpool_compress_gate.grad.norm(), 0)
        self.assertIsNone(first.linear_qkv.weight.grad)
        self.assertGreater(second.linear_qkv.weight.grad[config.q_lora_rank:].norm(), 0)

    def test_dsa_pooled_mtp_served_and_kv(self) -> None:
        """
        Feature: Pooled MTP with served KL
        Description: Toggle KV reuse with simulated overlapped CP gathers and a recurrent decoder.
        Expectation: The shared teacher trains the first student and only the next Full refreshes routes.
        """
        for share_kv in (False, True):
            config = self.config()
            config.num_hidden_layers = 2
            config.mtp_share_parameters = True
            config.mtp_dsa_indexer_types = ["full", "shared", "full"]
            config.mtp_share_kv_cache = share_kv
            config.dsa_loss_coeff = 0.1
            source = DeepseekSparseAttention(config=config, layer_idx=2, kv_cp_size=2, cp_comm_overlap=True)
            layer, _ = prepare_model_components(source, {"cp_size": 2})
            self.assertIs(layer.indexer.wk.weight, source.indexer.wk.weight)
            calls = []

            def launch(value: torch.Tensor, dim: int) -> SimpleNamespace:
                """Mirror the local shard to emulate a two-rank gather."""
                calls.append(value.shape)
                return SimpleNamespace(wait=lambda: (torch.cat((value, value), dim=dim), None))

            self.assertIs(type(layer), CPDeepseekSparseAttentionModule)
            for name, parameter in layer.named_parameters():
                self.assertIs(parameter, dict(source.named_parameters())[name])
            layer._cp_context = SimpleNamespace(size=2, rank=0, launch_gather_sequence=launch)
            x, y = [torch.randn(1, 16, 16, requires_grad=True) for _ in range(2)]
            with self.subTest(kv=share_kv), patch.object(
                dsa, "select_block_routes", wraps=dsa.select_block_routes,
            ) as select:
                _, _, state = layer(x)
                output, _, reused = layer(y, index_state=state, mtp_step=1)
                self.assertIs(state, reused)
                self.assertEqual(len(calls), 1 if share_kv else 2)
                self.assertEqual(select.call_count, 1)
                self.assertEqual(state.kv_bank is not None, share_kv)
                output.square().mean().backward()
                # Joint CP transport backpropagates zeros through unused portions of the payload.
                if share_kv:
                    self.assertGreater(x.grad.norm(), 0)
                else:
                    torch.testing.assert_close(x.grad, torch.zeros_like(x))
                self.assertGreater(layer.indexer.wk.weight.grad.norm(), 0)
                _, _, last = layer(y, index_state=state, mtp_step=2)
                self.assertEqual(last.leader, 4)
                self.assertIsNone(last.kv_bank)
                self.assertEqual(select.call_count, 2)
