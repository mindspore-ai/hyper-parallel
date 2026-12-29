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
"""Sequence-parallel boundaries for pooled DSA with local, variable-sized pool banks."""
from typing import Any, Callable

from hyper_parallel.core.context_parallel.context_parallel import _ensure_1d
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.core.shard.ops import dsa_cp_fold as fold
from hyper_parallel.platform import get_platform

platform = get_platform()


class DSAIndexPoolContextParallel:
    """Prepare IndexPool inputs on a flattened CP x TP sequence mesh.

    Every boundary consumes local tensors. In sparse mode a single packed MLA
    key reaches both SFA and the detached teacher, including on Shared layers.
    No tensor is retained by the style between calls or checkpoint replays.
    """

    def __init__(self, mesh: DeviceMesh, layout: str, sparse: bool, load_balance: bool) -> None:
        """Bind the local sequence axis and immutable mesh metadata."""
        if layout not in ("TND", "BSND"):
            raise ValueError("IndexPool requires TND or BSND inputs.")
        mesh = _ensure_1d(mesh)
        self.rank = mesh.get_local_rank()
        self.world = mesh.size()
        self.group = mesh.get_group()
        self.layout = layout
        self.dim = 0 if layout == "TND" else 1
        self.sparse = sparse
        self.folded = load_balance

    def _gather(self, tensor: Any) -> Any:
        if self.world == 1:
            return tensor
        return platform.differentiable_all_gather_concat(tensor, self.group, self.world, self.dim)

    def _key_prefix(self, tensor: Any) -> Any:
        full = self._gather(tensor)
        if self.folded:
            return full
        return full.narrow(self.dim, 0, tensor.shape[self.dim] * (self.rank + 1))

    @fold.with_tensor_pairing
    def _blocks(self, full: Any, lengths: Any) -> tuple:
        """Return local causal prefixes and their exclusive global ends."""
        del lengths  # Consumed by the per-microbatch fold scope.
        size = full.shape[self.dim]
        if size % (2 * self.world):
            raise ValueError("IndexPool folding requires two equal chunks per sequence rank.")
        width = size // (2 * self.world)
        if self.sparse:
            keys = fold.unfold_prefix_pair(full, self.rank, self.world, self.dim)
        else:
            keys = tuple(fold.natural_prefix(full, self.rank, self.world, i, self.dim) for i in range(2))
        return tuple((key, fold.balanced_prefix_chunks(self.rank, self.world, i) * width)
                     for i, key in enumerate(keys))

    def apply_indexer(self, module: Any) -> None:
        """Gather joined K and gate before pooling, or pooled keys for aligned BSND."""
        pool_size = module.pool_size

        def _prepare(cell: Any, args: tuple, kwargs: dict) -> tuple:
            """Prepare raw or pooled sequence keys before the local selector."""
            del cell
            query, key, weights, gates, bias, lengths, prefix = args
            if prefix is not None:
                # Natural BSND pools aligned shards locally. Only selection
                # needs the remote keys here. KL gathers its own differentiable bank.
                if prefix % pool_size:
                    raise ValueError("IndexPool sequence shards must be aligned to complete pools.")
                prefix *= self.rank + 1
                if self.sparse:
                    key = self._key_prefix(key)
            else:
                # Pools may cross a rank boundary. One collective and one
                # inverse permutation suffice for both K and the matching gate.
                joined = self._key_prefix(platform.cat((key, gates), dim=-1))
                if self.folded:
                    key, gates = self._blocks(joined, lengths), None
                else:
                    width = key.shape[-1]
                    key, gates = joined[..., :width], joined[..., width:]
            return (query, key, weights, gates, bias, lengths, prefix), kwargs

        module.folded = self.folded
        platform.register_forward_pre_hook(module, _prepare, with_kwargs=True)

    def apply_attention(self, module: Any, kv_handoff: Any) -> None:
        """Replicate packed K before splitting RoPE and reuse its latent part as V."""
        def _prepare(cell: Any, args: tuple, kwargs: dict) -> tuple:
            """Gather packed MLA keys at the attention handoff."""
            del cell
            return (self._key_prefix(args[0]),), kwargs

        platform.register_forward_pre_hook(kv_handoff, _prepare, with_kwargs=True)
        module.folded = self.folded
        module.sparse_flash_attention = self._attention_kernel(module.sparse_flash_attention)

    def _attention_kernel(self, kernel: Callable) -> Callable:
        """Reuse the packed key as V before or after unfolding the causal prefixes."""
        def shared_value(query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
            """Use a single latent tensor for both attention operands."""
            del value
            return kernel(query, key, key, *args, **kwargs)

        def run(query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
            """Call the existing two-block DSA wrapper in the current microbatch scope."""
            del value
            # Do not independently unfold V. Its gradient joins K before
            # the inverse fold and the gather's reduce-scatter.
            return fold.fold_sparse_flash_attention(
                shared_value, self.rank, self.world, query, key, None, *args,
                fold_layout=self.layout, **kwargs)

        return run if self.folded else shared_value

    def apply_loss(self, module: Any) -> None:
        """Prepare dense teacher K or consume sparse K from the same layer's SFA."""
        def _prepare(cell: Any, args: tuple, kwargs: dict) -> tuple:
            """Prepare the Teacher prefix and the differentiable Student bank."""
            del cell
            query, key, q_index, bank, weights, routes, maximum, denominator, lengths = args
            if not self.sparse:
                key = self._key_prefix(key)
            if self.folded:
                key = self._blocks(key, lengths)
            elif self.layout == "BSND":
                bank = self._key_prefix(bank)
            return (query, key, q_index, bank, weights, routes, maximum, denominator, lengths), kwargs

        platform.register_forward_pre_hook(module, _prepare, with_kwargs=True)
