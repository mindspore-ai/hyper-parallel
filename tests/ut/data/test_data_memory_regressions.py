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
"""Regression tests for dataset preparation correctness and memory use."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from numpy.random import RandomState
import pytest
import torch

from hyper_parallel.data.batching.runtime_input import AttentionRuntime
from hyper_parallel.data.offline import helpers
from hyper_parallel.data.omni.omni_transform import AutoProcessorTransform
from hyper_parallel.data.online.mapping import _OnlineBlendedMappingDataset


@pytest.mark.parametrize("build", [helpers.build_sample_index_int32, helpers.build_sample_index_int64])
def test_native_document_id_validation_follows_strides(build):
    """Both output dtypes validate the same logical IDs that sampling reads."""
    lengths = np.array([4, 6, 8], dtype=np.int32)
    for view in (np.array([0, -1, 1, -1, 2], dtype=np.int32)[::2],
                 np.array([0, 1, 2], dtype=np.int32)[::-1]):
        np.testing.assert_array_equal(
            build(lengths, view, 3, 1, 18, True, False),
            build(lengths, view.copy(), 3, 1, 18, True, False),
        )
    bad = np.array([0, 1, 9, 2], dtype=np.int32)[::2]
    with pytest.raises(ValueError, match="Document ID"):
        build(lengths, bad, 3, 1, 12, True, False)


@pytest.mark.parametrize("shuffle", [False, True])
def test_online_sample_indices_own_only_requested_entries(shuffle):
    """Trimming the allocation preserves both permutation and RNG order."""
    source_ids = np.array([1, 2, 2], dtype=np.int64)
    dataset = SimpleNamespace(source_index=source_ids, source_datasets=[None] * 3)
    lengths = [12, 10_000, 1]
    actual = _OnlineBlendedMappingDataset._build_source_shuffle_indices(dataset, lengths, 42, shuffle)
    rng = RandomState(42)
    for result, count, size in zip(actual, [0, 1, 2], lengths):
        expected = np.tile(np.arange(size, dtype=np.int64), (count + size - 1) // size)
        if shuffle:
            rng.shuffle(expected)
        np.testing.assert_array_equal(result, expected[:count])
        owner = result
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        assert owner.nbytes == count * result.itemsize


def test_oversize_omni_input_skips_prompt_encoding():
    """Reject an oversized full input before processing the prompt again."""
    processor = SimpleNamespace(apply_chat_template=lambda *_args, **_kw: {"input_ids": torch.ones((1, 8))})
    transform = AutoProcessorTransform(max_seq_len=4, processor=processor)
    with patch.object(processor, "apply_chat_template", wraps=processor.apply_chat_template) as encode:
        with pytest.raises(ValueError, match="exceeds max_seq_len"):
            transform.encode_sample({"messages": [
                {"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"},
            ]})
        encode.assert_called_once()


def test_dense_and_sliding_window_masks_match_reference():
    """Verify that optimized causal and SWA masks preserve the reference semantics."""
    args = {
        "cu_seq_lens": torch.tensor([0, 3, 4]),
        "micro_batch_size": 1,
        "seq_length": 4,
        "device": torch.device("cpu"),
    }
    settings = {"mode": "dense", "create_mask": True, "reset_mask": True, "sliding_window": 1}
    runtime = AttentionRuntime(**settings)
    mask, swa = runtime._build_dense_attention_masks(**args)
    positions = torch.arange(4)
    expected = torch.ones((4, 4), dtype=torch.bool).tril()
    expected[3, :3] = False
    torch.testing.assert_close(mask[0, 0], expected)
    torch.testing.assert_close(swa[0, 0], expected & (positions[:, None] - positions[None, :] <= 1))
