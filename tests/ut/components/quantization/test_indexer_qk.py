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
"""Indexer Q/K precision-policy contracts for the CSA2 MXFP4 boundary.

The codecs import torch_npu only when an NPU operator is needed, so this module
collects without an NPU stack.
"""

import unittest
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import (
    quantized_compressed_sparse_attention2 as csa2_qat,
)
from hyper_parallel.components.quantization.quantizers.csa2 import CSA2CacheQuantizer


class TestIndexerQKPolicy(unittest.TestCase):
    """The single MXFP4 policy reshapes per head and preserves autograd."""

    def test_policy_is_concrete_and_binds_its_own_quantizer(self):
        """No protocol or factory stands between the config and the Indexer."""
        policy = csa2_qat.IndexerQATPolicy()
        self.assertIsInstance(policy._quantizer, CSA2CacheQuantizer)
        self.assertEqual(policy._quantizer.cache_format, "indexer_k")

    def test_query_qdq_and_key_single_packed_write_preserve_ste(self):
        """Full scores and Reindex cache share one Key quantization."""
        policy = csa2_qat.IndexerQATPolicy()
        query = torch.randn(2, 3, 4, 32, requires_grad=True)
        cache = Mock()
        with patch.object(
            csa2_qat,
            "indexer_qk_quantize_dequantize",
            side_effect=lambda values: values + (values.round() - values).detach(),
        ) as qdq, patch.object(
            policy._quantizer, "quantize", return_value=cache,
        ) as quantize, patch(
            "hyper_parallel.components.quantization.quantizers.csa2.csa2_cache.CSA2CacheQuantizer.dequantize",
            return_value=query + (query.round() - query).detach(),
        ) as dequantize:
            quantized_query = policy.quantize_query(query)
            quantized_key, shared_cache = policy.pack_owned_key(query)
        qdq.assert_called_once()
        quantize.assert_called_once_with(query)
        dequantize.assert_called_once_with(cache)
        self.assertIs(shared_cache, cache)
        self.assertEqual(qdq.call_args.args[0].shape, (2, 3, 4, 32))
        self.assertTrue(torch.equal(quantized_query, query.round()))
        self.assertTrue(torch.equal(quantized_key, quantized_query))
        (quantized_query + quantized_key).sum().backward()
        self.assertTrue(torch.equal(query.grad, torch.full_like(query, 2)))

    def test_invalid_width_fails_before_operator_call(self):
        """A partial head must never borrow values from the next row."""
        policy = csa2_qat.IndexerQATPolicy()
        with self.assertRaisesRegex(ValueError, "not divisible"):
            policy.quantize_query(torch.randn(1, 2, 3, 33))

    def test_empty_local_query_skips_native_operator(self):
        """An empty CP shard must not invoke a kernel with zero rows."""
        policy = csa2_qat.IndexerQATPolicy()
        query = torch.empty(1, 0, 2, 32)
        output = policy.quantize_query(query)
        self.assertEqual(output.shape, query.shape)


if __name__ == "__main__":
    unittest.main()
