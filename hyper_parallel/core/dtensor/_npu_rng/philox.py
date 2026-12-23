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
"""Map logical tensor coordinates to the native Ascend 950 Philox stream."""

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from typing import Optional

import torch

from hyper_parallel.core.dtensor._npu_rng._loader import load_kernel
from hyper_parallel.core.dtensor.layout import Layout, infer_slice_area_by_layout
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard


_THREADS = 78 * 2048
_WINDOW = 4 * _THREADS
_FLOATS = (torch.float32, torch.float16, torch.bfloat16)
_MODES = ("uniform", "normal", "integer", "dropout")


def _increment(numel):
    return 4 * ((numel + _WINDOW - 1) // _WINDOW)


def _split_sizes(shape, itemsize):
    """Mirror torch_npu RandomUtil.h for a contiguous TensorIterator."""
    count = math.prod(shape)
    if count <= 2**31 - 1 and (count - 1) * itemsize < 2**31 - 1:
        yield count
        return
    # The leading non-singleton dimension has the largest byte extent.
    axis = next((i for i, size in enumerate(shape) if size > 1), 0)
    left = shape[axis] // 2
    for size in (left, shape[axis] - left):
        yield from _split_sizes((size, *shape[axis + 1:]), itemsize)


def _block_plan(shape, itemsize):
    """Return block starts, relative Philox offsets and total generator advance."""
    sizes = tuple(islice(_split_sizes(shape, itemsize), 9))
    if len(sizes) > 8:
        raise NotImplementedError("Ascend global RNG supports up to eight native split blocks")
    starts, offsets = [], []
    # The split path reserves the unsplit call first, even though it writes no values.
    advance = _increment(math.prod(shape)) if len(sizes) > 1 else 0
    start = 0
    for count in sizes:
        starts.append(start)
        offsets.append(advance)
        advance += _increment(count)
        start += count
    return starts, offsets, advance


@lru_cache(maxsize=None)
def _prepare(device):
    if not torch.npu.get_device_name(device).startswith("Ascend950"):
        raise NotImplementedError("Global Philox initialization requires Ascend 950")
    if "randomness" in os.getenv("TORCH_NPU_LEGACY_IMPL_LIST", ""):
        raise RuntimeError("Global Philox requires PyTorch-compatible CANN randomness")
    # torch_npu selects the process-wide CANN RNG mode on the first native draw.
    probe = torch.Generator(device=device).manual_seed(0)
    torch.empty(1, device=device).uniform_(generator=probe)
    if probe.get_offset() != 4:
        raise RuntimeError("Unexpected torch_npu RNG counter policy")
    load_kernel()


def _validate_integer(output, low, high):
    if output.dtype not in (*_FLOATS, torch.int32, torch.int64):
        raise TypeError(f"Unsupported randint_like dtype {output.dtype}")
    if not isinstance(low, int) or not isinstance(high, int) or not -2**31 <= low < high < 2**31:
        raise ValueError("Expected increasing int32 bounds")
    if output.dtype == torch.float16 and (low < -65504 or high > 65505):
        raise ValueError("Integer bounds exceed the float16 range")
    if high - low >= 2**28:
        raise ValueError("Expected high - low < 2**28")


def _validate(output, distribution, first, second):
    if output.device.type != "npu" or not output.is_contiguous():
        raise ValueError("Expected a contiguous NPU tensor")
    if output.ndim > 8:
        raise ValueError("Ascend global RNG supports up to eight tensor dimensions")
    if not (math.isfinite(first) and math.isfinite(second)):
        raise ValueError("Distribution parameters must be finite")
    if distribution == "integer":
        _validate_integer(output, first, second)
    elif output.dtype not in _FLOATS:
        raise TypeError(f"Unsupported Philox output dtype {output.dtype}")
    elif distribution == "normal" and second < 0:
        raise ValueError("Normal standard deviation must be nonnegative")
    elif distribution == "uniform" and (first > second or max(abs(first), abs(second), second - first)
                                        > torch.finfo(output.dtype).max):
        raise ValueError("Invalid uniform bounds for the output dtype")


@dataclass(frozen=True)
class _Slice:
    shape: tuple
    starts: tuple
    local_shape: tuple

    def fill(self, output: torch.Tensor, distribution: str, params: tuple,
             generator: Optional[torch.Generator] = None, *, coordinates: Optional[tuple] = None,
             vector_size: int = 1) -> torch.Tensor:
        """Launch either an explicit stream segment or a stateful logical draw.

        Args:
            output: Local storage to fill.
            distribution: Native transform to apply.
            params: Two parameters for the transform.
            generator: Optional per-device generator for a stateful draw.
            coordinates: Explicit seed, offset, thread and lane for a stateless draw.
            vector_size: Number of adjacent elements processed per dropout thread.
        """
        if tuple(output.shape) != self.local_shape:
            raise ValueError(f"Local tensor shape {output.shape} disagrees with layout {self.local_shape}")
        _validate(output, distribution, *params)
        if generator is not None and (generator.device.type != "npu"
                                      or generator.device.index not in (None, output.device.index)):
            raise ValueError(f"Expected a generator on {output.device}")
        if coordinates is not None:
            seed, offset, thread_idx, lane = coordinates
            blocks, offsets, increment = [0], [0], 0
        else:
            seed = offset = thread_idx = lane = 0
            if distribution == "dropout":
                blocks, offsets, increment = [0], [0], _increment(math.prod(self.shape))
            else:
                blocks, offsets, increment = _block_plan(self.shape, output.element_size())
        with torch.npu.device(output.device):
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("Global Philox requires eager execution outside graph capture")
            _prepare(output.device)
            torch.ops.hyper_parallel._npu_philox_(
                output, self.shape, self.starts, blocks, offsets, _MODES.index(distribution),
                *params, vector_size, thread_idx, lane, seed, offset, increment, generator,
            )
        torch.autograd.graph.increment_version(output)
        return output


def layout_slice(layout: Layout, shape: tuple) -> _Slice:
    """Resolve the same nested, possibly uneven slice used by distribute_tensor.

    Args:
        layout: Placement of the distributed tensor.
        shape: Global tensor shape.
    """
    if any(not isinstance(p, (Shard, Replicate)) for p in layout.placements):
        raise NotImplementedError("Global Philox requires rectangular Shard or Replicate placements")
    rank = layout.rank_list.index(layout.mesh.rank)
    bounds = infer_slice_area_by_layout(layout, rank, shape)
    return _Slice(tuple(shape), tuple(lo for lo, _ in bounds), tuple(hi - lo for lo, hi in bounds))


@torch.no_grad()
def philox_(tensor: torch.Tensor, *, seed: int, offset: int = 0, thread_idx: int = 0,
            lane: int = 0, distribution: str = "uniform", params: tuple[float, float] = (0., 1.)) -> torch.Tensor:
    """Fill a local tensor from explicit Ascend 950 Philox coordinates without advancing a generator.

    Args:
        tensor: Contiguous NPU tensor with float32, float16 or bfloat16 elements.
        seed: Unsigned 64-bit seed.
        offset: Nonnegative multiple of four in native generator units.
        thread_idx: Initial virtual thread in [0, 159744). Consecutive elements advance
            the thread first, then the lane, then the counter after four lanes.
        lane: Initial Philox component in [0, 4).
        distribution: Either "uniform" or "normal".
        params: Uniform bounds or normal mean and standard deviation.

    Returns:
        The modified tensor. Coordinates address a single stream without automatic
        large-tensor splitting. DTensor initialization handles native splits separately.
    """
    if hasattr(tensor, "to_local"):
        raise TypeError("philox_ requires a local tensor")
    if not all(isinstance(value, int) for value in (seed, offset, thread_idx, lane)):
        raise TypeError("Philox coordinates must be integers")
    if not 0 <= seed < 2**64 or not 0 <= offset < 2**63 or offset % 4:
        raise ValueError("Expected a uint64 seed and a nonnegative int64 offset divisible by four")
    if not 0 <= thread_idx < _THREADS or not 0 <= lane < 4:
        raise ValueError("Philox thread_idx or lane out of range")
    if distribution not in ("uniform", "normal") or len(params) != 2:
        raise ValueError("Expected uniform or normal with two parameters")
    if seed >= 2**63:
        seed -= 2**64
    shape = tuple(tensor.shape)
    return _Slice(shape, (0,) * len(shape), shape).fill(
        tensor, distribution, params, coordinates=(seed, offset, thread_idx, lane)
    )
