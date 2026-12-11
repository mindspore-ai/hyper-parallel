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
"""Document boundaries and packed CSA2 coordinates."""
"""Cover packed graph compression with natural document lengths."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils import _pytree as pytree

from hyper_parallel.compile import GraphCompiler, PassConfig
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressor import CSA2Compressor
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.indexer import compressed_causal_topk
from hyper_parallel.models.deepseek_v41.adapter.data.runtime import DeepseekV41Runtime


def _rope(value, cos, sin):
    """Use distinct coefficients to expose any incorrect block-start positions."""
    return value * cos.unsqueeze(1) + sin.unsqueeze(1)


def _loss(model, model_inputs):
    """Train on only the compressed keys visible to each original query."""
    hidden = model_inputs["input_ids"]
    packed = model_inputs["packed_seq_params"]
    sequence_length = hidden.shape[1]
    positions = torch.arange(sequence_length, dtype=hidden.dtype).view(1, -1, 1) / sequence_length
    embeddings = (positions + 1, positions)
    plan = packed.block_plan(2)
    if plan is not None:
        embeddings = packed.compressed_positions(plan, embeddings)
    _, key = model(hidden, embeddings, block_plan=plan)
    query = hidden.unsqueeze(2)
    weights = hidden.new_ones((1, sequence_length, 1))
    indices = compressed_causal_topk(
        query, key, weights, compress_ratio=2, sparse_count=2,
        minimum_key_indices=packed.minimum_key_indices(hidden.device, 2),
        causal_upper=packed.causal_key_upper_bounds(hidden.device, 2),
    ).long()
    gathered = key.index_select(1, indices.clamp_min(0).reshape(-1)).reshape(1, sequence_length, 2, -1)
    return gathered.masked_fill((indices < 0).unsqueeze(-1), 0).sum()


class TestGraphDocumentBlocks(unittest.TestCase):
    """Exercise the real compressor and reference selector on CPU."""

    def setUp(self):
        """Create the same adapter used by an Indexed training batch."""
        self.runtime = DeepseekV41Runtime(compress_ratios=[1, 2], allow_unaligned_graph_packing=True)
        self.device = torch.device("cpu")
        self.hidden = torch.arange(24, dtype=torch.float64).reshape(1, 12, 2) / 20

    def _inputs(self, bounds):
        return {
            "input_ids": self.hidden,
            "packed_seq_params": SharedCompressedPackedSequence(torch.tensor(bounds), 0, 12, 12),
        }

    def test_incomplete_blocks_are_excluded(self):
        """Keep only complete within-document blocks and retain original boundaries."""
        original = self._inputs([0, 3, 4, 12])
        prepared = self.runtime.prepare_graph_inputs(original)
        leaves, spec = pytree.tree_flatten(prepared)
        packed = pytree.tree_unflatten(leaves, spec)["packed_seq_params"]
        rows, starts = packed.block_plan(2).indices(self.device)
        self.assertEqual(rows.tolist(), [0, 1, 4, 5, 6, 7, 8, 9, 10, 11])
        self.assertEqual(starts.tolist(), [0, 4, 6, 8, 10])
        self.assertEqual(original["packed_seq_params"].document_boundaries(), (0, 3, 4, 12))

        query = torch.ones(1, 12, 1, 2)
        key = torch.ones(1, 5, 2)
        indices = compressed_causal_topk(
            query, key, torch.ones(1, 12, 1), compress_ratio=2, sparse_count=2,
            minimum_key_indices=packed.minimum_key_indices(self.device, 2),
            causal_upper=packed.causal_key_upper_bounds(self.device, 2),
        )
        self.assertEqual(packed.compressed_key_length(2), 5)
        self.assertEqual(indices[0, 3].tolist(), [-1, -1])

        no_complete_blocks = self.runtime.prepare_graph_inputs(self._inputs(list(range(13))))
        short = no_complete_blocks["packed_seq_params"]
        self.assertEqual(short.causal_key_upper_bounds(self.device, 2).count_nonzero().item(), 0)

    def test_same_graph_reuses_mixed_geometry(self):
        """Compare loss and gradients as odd boundaries and complete-key counts change."""
        torch.manual_seed(42)
        config = SimpleNamespace(hidden_size=2, head_dim=2, rms_norm_eps=1e-6)
        eager = CSA2Compressor(config, 2, apply_rope=_rope).double()
        compiled = deepcopy(eager)
        compiler = GraphCompiler(
            compiled, _loss, pass_config=PassConfig(fsdp_enabled=False), dynamic=True,
            dynamic_arg_dims={"model_inputs.packed_seq_params.graph_block_starts.2": [0]},
        )
        with patch.object(compiler, "compile", wraps=compiler.compile) as capture:
            for bounds in ([0, 3, 4, 12], [0, 2, 5, 8, 9, 12], [0, 4, 12]):
                with self.subTest(bounds=bounds):
                    original = self._inputs(bounds)
                    loss = _loss(eager, original)
                    loss.backward()
                    actual, _ = compiler.forward_backward(model_inputs=self.runtime.prepare_graph_inputs(original))
                    torch.testing.assert_close(actual, loss, rtol=0, atol=0)
                    for result, reference in zip(compiled.parameters(), eager.parameters()):
                        torch.testing.assert_close(result.grad, reference.grad, rtol=0, atol=1e-12)
                    eager.zero_grad()
                    compiled.zero_grad()
            self.assertEqual(capture.call_count, 1)
