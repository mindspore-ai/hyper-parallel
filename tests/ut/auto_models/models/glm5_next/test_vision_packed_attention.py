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
"""Packed Encoder-CP vision attention must keep image boundaries.

Packed sharding cuts one concatenated bucket, so the segment in slot ``k`` of
one rank is not the image in slot ``k`` of its peers. A per-segment Ulysses
exchange therefore gathers another image's rows into this rank's attention.
These cases drive both CP ranks in one process with a deterministic all-to-all
stand-in (no real process group, no accelerator) and compare every valid row
against the per-image attention fallback.
"""

import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig

from hyper_parallel.core.utils import communication
from hyper_parallel.distributed.encoder_parallel.attention import (
    EncoderAttentionContext,
    activate_encoder_attention,
)
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderWorkItem, EncoderSegment
from hyper_parallel.distributed.encoder_parallel.planning import build_segments
from hyper_parallel.models.glm5_next.components import encoder_parallel
from hyper_parallel.models.glm5_next.components.encoder_parallel import (
    Glm5NextEncoderParallelAttention,
)
from hyper_parallel.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel

# Small config: patch=2, temporal=1, merge=2, heads=4 -> head_dim=8.
_VISION = {
    "depth": 1,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_heads": 4,
    "in_channels": 3,
    "patch_size": 2,
    "temporal_patch_size": 1,
    "spatial_merge_size": 2,
    "out_hidden_size": 16,
    "projection_intermediate_size": 32,
    "attention_bias": True,
    "rms_norm_eps": 1e-5,
    "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
}

_ROWS_PER_IMAGE = 8
# The reference falls back to the op-select vision attention and the candidate
# uses SDPA, so the two kernels agree to fp32 rounding but not bitwise. The
# mixing defect this case pins is 8e-05, three orders above this bound.
_ATOL = 1e-6
_RTOL = 1e-5


class _FakeGroup:
    """Carry the CP rank and size the mocked all-to-all needs."""

    def __init__(self, size: int, rank: int) -> None:
        self.size = size
        self.rank = rank


class _FakeMesh:
    """Minimal DeviceMesh surface used by the Ulysses helpers."""

    def __init__(self, size: int, rank: int) -> None:
        self._size = size
        self._group = _FakeGroup(size, rank)

    def size(self) -> int:
        """Return the CP degree."""
        return self._size

    def get_group(self):
        """Return the mocked process group."""
        return self._group


class _TwoRankAllToAll:
    """Deterministic in-process stand-in for an evenly split all-to-all.

    Each rank publishes its send buffer under its per-rank call index, waits for
    its peer's buffer, and assembles the received tensor the way
    ``torch.distributed.all_to_all_single`` does: rank ``dst`` receives
    ``send_source.chunk(size, dim=0)[dst]`` from every source, concatenated in
    source-rank order.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._sends: dict[tuple[int, int], torch.Tensor] = {}
        self._calls: dict[int, int] = {}
        self.calls = 0

    def __call__(self, send: torch.Tensor, output_shape, group) -> torch.Tensor:
        """Exchange one buffer across the mocked ranks."""
        assert list(output_shape) == list(send.shape), (
            f"output_shape={list(output_shape)} must equal send.shape={list(send.shape)}")
        rank, size = group.rank, group.size
        with self._condition:
            index = self._calls.get(rank, 0)
            self._calls[rank] = index + 1
            self.calls += 1
            self._sends[(index, rank)] = send
            self._condition.notify_all()
            while any((index, peer) not in self._sends for peer in range(size)):
                if not self._condition.wait(timeout=60):
                    raise RuntimeError(
                        f"mocked all-to-all timed out; index={index}; rank={rank}; "
                        f"published={sorted(self._sends)}")
            parts = [self._sends[(index, peer)] for peer in range(size)]
        return torch.cat([part.chunk(size, dim=0)[rank] for part in parts], dim=0)


def _image_items(count: int) -> tuple[EncoderWorkItem, ...]:
    """Build equal-size image jobs in bucket order."""
    return tuple(
        EncoderWorkItem(
            item_id=index, batch_index=index, sequence_length=_ROWS_PER_IMAGE,
            output_rows=_ROWS_PER_IMAGE // 4, decoder_token_start=index * 2,
            decoder_token_length=2, payload_start=0,
            payload_stop=_ROWS_PER_IMAGE, metadata={},
        )
        for index in range(count)
    )


def _local_rows(tensor: torch.Tensor, segments: tuple[EncoderSegment, ...],
                items: tuple[EncoderWorkItem, ...]) -> torch.Tensor:
    """Gather this rank's packed shard in segment order, padding with zeros."""
    offsets, cursor = {}, 0
    for item in items:
        offsets[item.item_id] = cursor
        cursor += item.sequence_length
    rows = []
    for segment in segments:
        if segment.item is None:
            rows.append(tensor.new_zeros((segment.local_padded_length, tensor.shape[1])))
            continue
        start = offsets[segment.item.item_id] + segment.local_start
        rows.append(tensor[start:start + segment.local_valid_length])
    return torch.cat(rows, dim=0)


class TestPackedAttentionBoundaries(unittest.TestCase):
    """Packed CP attention must attend each image separately on every rank."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.config = Glm5NextVisionConfig(**_VISION)
        tower = Glm5NextVisionModel(self.config).eval()
        self.module = Glm5NextEncoderParallelAttention.from_source(
            tower.blocks[0].attn, module_fqn="blocks.0.attn").eval()

    def _tensors(self, images: int):
        """Packed hidden states and rotary coefficients for equal images."""
        rows = images * _ROWS_PER_IMAGE
        generator = torch.Generator().manual_seed(7)
        hidden = torch.randn(rows, self.config.hidden_size, generator=generator)
        cosine = torch.randn(rows, self.config.hidden_size // self.config.num_heads,
                             generator=generator)
        sine = torch.randn(rows, self.config.hidden_size // self.config.num_heads,
                           generator=generator)
        return hidden, cosine, sine

    def _reference(self, hidden, cosine, sine) -> torch.Tensor:
        """Per-image attention through the inactive-context fallback."""
        boundaries = torch.tensor([0, _ROWS_PER_IMAGE], dtype=torch.int32)
        outputs = []
        for start in range(0, hidden.shape[0], _ROWS_PER_IMAGE):
            stop = start + _ROWS_PER_IMAGE
            outputs.append(self.module(hidden[start:stop], boundaries, position_embeddings=(
                cosine[start:stop], sine[start:stop])))
        return torch.cat(outputs, dim=0)

    def _run_rank(self, rank, hidden, cosine, sine, items, results) -> None:
        """Drive one mocked CP rank inside its own thread."""
        segments = build_segments(items, rank, 2, packed=True)
        context = EncoderAttentionContext(
            segments, _FakeMesh(2, rank),
            {"query": self.config.num_heads, "key": self.config.num_heads,
             "value": self.config.num_heads},
            frozenset({"blocks.0.attn"}),
            packed_sequence_lengths=tuple(item.sequence_length for item in items),
        )
        local = _local_rows(hidden, segments, items)
        boundaries = torch.tensor([0, local.shape[0]], dtype=torch.int32)
        try:
            with activate_encoder_attention(context):
                output = self.module(local, boundaries, position_embeddings=(
                    _local_rows(cosine, segments, items), _local_rows(sine, segments, items)))
            results[rank] = (output, segments)
        except BaseException as error:  # pylint: disable=broad-except
            results[rank] = error

    def _run_pair(self, images: int, hidden, cosine, sine):
        """Run both mocked ranks and return their outputs."""
        items = _image_items(images)
        exchange = _TwoRankAllToAll()
        original = communication.differentiable_all_to_all
        communication.differentiable_all_to_all = exchange
        results: dict[int, object] = {}
        try:
            threads = [
                threading.Thread(target=self._run_rank,
                                 args=(rank, hidden, cosine, sine, items, results))
                for rank in range(2)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=120)
                self.assertFalse(thread.is_alive(), "mocked CP rank did not finish")
        finally:
            communication.differentiable_all_to_all = original
        for rank in range(2):
            self.assertNotIsInstance(results.get(rank), BaseException,
                                     f"mock rank {rank} failed: {results.get(rank)!r}")
        return results, exchange

    def _assert_valid_rows_match(self, output, segments, expected) -> None:
        """Compare every non-padding row with its bucket row."""
        actual, reference = [], []
        for segment in segments:
            if segment.item is None:
                continue
            start = segment.packed_offset
            base = segment.item.item_id * _ROWS_PER_IMAGE + segment.local_start
            length = segment.local_valid_length
            actual.append(output[start:start + length])
            reference.append(expected[base:base + length])
        torch.testing.assert_close(torch.cat(actual), torch.cat(reference),
                                   rtol=_RTOL, atol=_ATOL)

    def test_plan_overrunning_local_rows_is_rejected(self):
        """A plan longer than the local shard must fail instead of shrinking a window."""
        rows = _ROWS_PER_IMAGE
        hidden = torch.zeros(rows, self.config.hidden_size)
        context = SimpleNamespace(cp_mesh=None, packed_sequence_lengths=(rows, rows))
        with mock.patch.object(encoder_parallel, "exchange_vision_qkv", return_value=(hidden, hidden, hidden)):
            with self.assertRaisesRegex(ValueError, "packed attention plan exceeds the local shard"):
                self.module._packed_forward(hidden, hidden, hidden, context, rows)

    def test_packed_tables_slot_different_images_across_ranks(self):
        """Document why per-segment exchange mixes images under packing."""
        items = _image_items(4)
        tables = [build_segments(items, rank, 2, packed=True) for rank in range(2)]
        first = [table[0].item.item_id for table in tables]
        self.assertEqual(first, [0, 2],
                         f"packed slot 0 must hold different images per rank, got {first}")
        for slot in range(2):
            lengths = [table[slot].local_padded_length for table in tables]
            self.assertEqual(lengths[0], lengths[1],
                             f"slot {slot} must keep equal local lengths for the exchange, "
                             f"got {lengths}")

    def test_packed_attention_isolates_images_per_rank(self):
        """Every row must match the per-image fallback on both ranks."""
        hidden, cosine, sine = self._tensors(4)
        results, exchange = self._run_pair(4, hidden, cosine, sine)
        expected = self._reference(hidden, cosine, sine)
        for rank in range(2):
            output, segments = results[rank]
            self._assert_valid_rows_match(output, segments, expected)
        self.assertGreaterEqual(exchange.calls, 4,
                                "packed path must exchange the shard per projection "
                                "and once for the output")

    def test_packed_attention_cuts_inside_one_image(self):
        """A shard boundary inside an image must not merge neighbours."""
        hidden, cosine, sine = self._tensors(3)
        results, _ = self._run_pair(3, hidden, cosine, sine)
        expected = self._reference(hidden, cosine, sine)
        for rank in range(2):
            output, segments = results[rank]
            self._assert_valid_rows_match(output, segments, expected)


if __name__ == "__main__":
    unittest.main()
