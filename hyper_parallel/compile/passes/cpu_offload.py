# Portions copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the BSD-3-Clause license; see
# Third_Party_Open_Source_Software_Notice.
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
"""Static-graph activation swap helper.

Consumes the ``ac_swap`` tags emitted by ``ActivationCheckpointPass`` and
implements the graph counterpart of the eager
``activation_checkpoint.*.swap`` wrappers. Selection is entirely user-driven:
only forward activations inside the configured full/selective swap regions are
candidates, and in-place-write safety / storage-alias grouping still guard the
rewrite.

1. ``cpu = ao.offload(gpu)`` launches right after the producer; the group's
   ``ao.wait_tensor`` lands at the swap group's forward boundary (the last
   forward read across the group) so the D2H copy overlaps remaining forward
   compute and the device storage is released only after every forward reader.
2. ``gpu = ao.reload(cpu, device)`` plus ``wait_tensor`` are inserted before
   the group's first backward consumer; reloads are prefetched one swap group
   earlier to mirror eager's layer-chain H2D prefetch, and every backward
   consumer (including recompute duplicates and replayed aliases) is redirected
   to the reloaded tensor.
3. The final swap group is skipped, matching eager ``SwapManager.is_last_group``.

Older torch builds (e.g. 2.12) ship narrower ``ao::reload`` / ``ao::wait_tensor``
schemas (no ``original_size``/``original_stride`` and no ``last_use_of_storage``);
the pass probes each live schema and drops the unsupported arguments, so such
builds still offload contiguous activations, at the cost of the newer stride
restore and eager storage-free behavior.

The helper runs inside ``ActivationCheckpointPass`` before ``FSDPPass``, so
reload nodes are ordinary backward consumers when FSDP inserts parameter
re-gathers. ``group_swap`` / ``cpu_pool`` are eager-only tuning options: graph
mode downgrades them to per-tensor transfers with a warning (copy fusion and a
bounded pinned pool are not implemented yet) instead of failing. Symbolic
(dynamic-shape) activations are supported: selection reads trace-time hints
without specializing, and contiguous transfer ops carry only the device so
runtime shapes/strides come from the offloaded tensor. Non-contiguous static
owners (e.g. ``channels_last`` clones) replay their concrete original stride so
the layout is restored; symbolic non-contiguous layouts stay on device.
"""

# The swap helper imports a couple of graph helpers from the checkpoint pass,
# which imports this module lazily from ``ActivationCheckpointPass.run``.
# pylint: disable=cyclic-import

from __future__ import annotations

__all__ = ["apply_swap_offload"]

import contextlib
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import fx

from hyper_parallel.core.activation_memory.wrapper import base_check_fn

from .activation_checkpoint import (
    _CheckpointScope,
    _first_container,
    _node_stack_fqns,
)
from .overlap.utils import is_view
from ..pass_config import PassConfig

try:  # Register the upstream ``ao::`` custom ops on import. Optional torch
    # import kept guarded, so it sits apart from the grouped torch imports.
    import torch._functorch._activation_offloading.offload_ops  # noqa: F401  # pylint: disable=ungrouped-imports

    _AO_OFFLOAD = torch.ops.ao.offload.default
    _AO_RELOAD = torch.ops.ao.reload.default
    _AO_WAIT = torch.ops.ao.wait_tensor.default
    _AO_OPS = frozenset((_AO_OFFLOAD, _AO_RELOAD, _AO_WAIT))
    _AO_AVAILABLE = True
except (ImportError, AttributeError):
    _AO_OFFLOAD = _AO_RELOAD = _AO_WAIT = None
    _AO_OPS = frozenset()
    _AO_AVAILABLE = False

_LOG = logging.getLogger(__name__)

_COLLECTIVE_NAMESPACES = frozenset(("_c10d_functional", "_c10d_functional_autograd"))


def _accepts_arg(op: Any, name: str) -> bool:
    """Whether ``op``'s schema declares ``name`` (assume yes if unknown).

    The upstream ``ao::`` ops gained ``reload(original_size, original_stride)``
    and ``wait_tensor(last_use_of_storage)`` in torch 2.13. Older builds (torch
    2.12) only accept the leading arguments, so the pass probes the live schema
    instead of hard-coding the newer call. A patched Python stand-in (used by
    unit tests) has no ``_schema``; treat it as the modern signature.
    """
    schema = getattr(op, "_schema", None)
    if schema is None:
        return True
    return any(argument.name == name for argument in schema.arguments)


def _is_backward(node: fx.Node) -> bool:
    """Whether ``node`` belongs to the joint graph's backward half."""
    return bool(node.meta.get("autograd_backward", False))


def _is_collective_or_wait(node: fx.Node) -> bool:
    """Whether the node is a functional collective launch or its wait.

    Both the launch namespace and the autograd-compat namespace are covered so
    a collective result is never moved to host.
    """
    namespace = getattr(node.target, "namespace", None)
    return namespace in _COLLECTIVE_NAMESPACES


def _is_dtensor(value: torch.Tensor) -> bool:
    """Recognize DTensor-like values that the ``ao::`` ops cannot transfer."""
    return hasattr(value, "device_mesh") or hasattr(value, "to_local")


def _hint_to_int(value: Any) -> Optional[int]:
    """Convert an ``int``/``SymInt`` to a plain int without installing a guard.

    Sizes only feed selection heuristics (the 1 MiB threshold and the host
    budget), so a symbolic value's trace-time hint is enough. ``int(SymInt)``
    would specialize the graph and add a shape guard; unbacked (data-dependent)
    symbols have no hint and yield ``None`` so the candidate is skipped.
    """
    try:
        if isinstance(value, torch.SymInt):
            value = value.node.hint
        return int(value)
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _tensor_bytes(value: torch.Tensor) -> Optional[int]:
    """Return a hinted byte count, or ``None`` for unsupported values."""
    try:
        nbytes = value.nelement() * value.element_size()
    except Exception:  # pylint: disable=broad-exception-caught
        return None
    return _hint_to_int(nbytes)


def _is_contiguous(value: torch.Tensor) -> bool:
    """Check contiguity without tripping over symbolic fake tensors."""
    try:
        return bool(value.is_contiguous())
    except Exception:  # pylint: disable=broad-exception-caught
        return False


def _has_symbolic_layout(value: torch.Tensor) -> bool:
    """Whether any size/stride is symbolic (so it cannot be baked as a reload arg)."""
    try:
        dims = (*value.shape, *value.stride())
    except Exception:  # pylint: disable=broad-exception-caught
        return True
    return any(isinstance(dim, torch.SymInt) for dim in dims)


def _storage_key(value: torch.Tensor) -> Optional[int]:
    """Return a stable identity for the tensor's storage, or ``None`` if unknown.

    Aliasing is a storage property, not an operator property: replay-based view
    ops carry no schema ``alias_info`` (``aten::_unsafe_view``), and some
    schema-tagged views can still be full-size. FakeTensor preserves the
    underlying storage, so grouping by the real storage (``_cdata``) detects
    aliases that ``is_view`` misses without enumerating every op.

    ``None`` means the storage identity cannot be proven. The Python object
    ``id()`` is deliberately not used as a fallback: it is not stable across
    ``untyped_storage()`` wrappers, and a mismatched identity could let an
    alias or an in-place write slip through. Returning ``None`` instead makes
    callers skip the candidate.
    """
    try:
        storage = value.untyped_storage()
    except Exception:  # pylint: disable=broad-exception-caught
        return None
    cdata = getattr(storage, "_cdata", None)
    return int(cdata) if cdata else None


def _shares_storage(left: fx.Node, right: fx.Node) -> bool:
    """Whether two nodes' values refer to the same storage (unknown => False)."""
    left_value = left.meta.get("val")
    right_value = right.meta.get("val")
    if not isinstance(left_value, torch.Tensor) or not isinstance(
        right_value, torch.Tensor
    ):
        return False
    left_key = _storage_key(left_value)
    return left_key is not None and left_key == _storage_key(right_value)


def _is_alias(user: fx.Node, producer: fx.Node) -> bool:
    """Whether ``user`` aliases ``producer``'s storage (schema view or shared)."""
    return is_view(user) or _shares_storage(user, producer)


def _is_mutable(node: fx.Node) -> bool:
    """Whether the node targets an in-place/mutating op."""
    schema = getattr(node.target, "_schema", None)
    return schema is not None and schema.is_mutable


def _iter_nodes(value: Any) -> List[fx.Node]:
    """Collect the ``fx.Node`` leaves inside an argument (``Tensor[]`` etc.)."""
    nodes: List[fx.Node] = []
    fx.map_arg(value, nodes.append)
    return nodes


def _storage_keys(nodes: List[fx.Node]) -> List[int]:
    """Resolvable storage keys of the tensor-valued ``nodes``."""
    keys: List[int] = []
    for node in nodes:
        value = node.meta.get("val")
        if isinstance(value, torch.Tensor):
            key = _storage_key(value)
            if key is not None:
                keys.append(key)
    return keys


def _tensor_argument_keys(node: fx.Node) -> List[int]:
    """Storage keys of every tensor-valued argument to ``node``.

    Conservative fallback for nodes whose write target cannot be pinned down:
    skipping an offload only costs memory, while missing a write corrupts the
    backward reload.
    """
    return _storage_keys(_iter_nodes((node.args, node.kwargs)))


def _written_storage_keys(node: fx.Node) -> List[int]:
    """Storage keys that a mutating op writes through its arguments.

    Schema ``alias_info.is_write`` marks the arguments an op modifies in place.
    A node's output value is not enough to detect this: ``aten._foreach_add_``
    returns ``()`` but still writes its ``Tensor(a!)[]`` input, so grouping only
    returned tensors misses the write and could offload a value that the forward
    changes afterwards (making the backward reload stale). Written arguments are
    resolved by name first (keyword form) and then by positional index;
    ``fx.map_arg`` walks ``Tensor[]`` and nested containers to the nodes.

    Two conservative fallbacks keep this sound when the exact write target is
    unknowable:

    * a node without a schema (``call_method`` / ``call_module`` / plain
      callable) may mutate any argument, and
    * a mutable schema whose write argument cannot be resolved (vararg layout,
      an omitted positional default, or a missing ``meta['val']``).

    Both return every tensor argument's storage instead of an empty list, so an
    unprovable write never lets a candidate be offloaded.
    """
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return _tensor_argument_keys(node)
    if not schema.is_mutable:
        return []

    keys: List[int] = []
    resolved = False
    unresolved = False
    position = 0
    for argument in schema.arguments:
        if argument.kwarg_only:
            index = None
        else:
            index = position
            position += 1
        alias_info = argument.alias_info
        if alias_info is None or not alias_info.is_write:
            continue
        if argument.name in node.kwargs:
            value = node.kwargs[argument.name]
        elif index is not None and index < len(node.args):
            value = node.args[index]
        else:
            unresolved = True
            continue
        written = _iter_nodes(value)
        if not written:
            continue
        resolved = True
        written_keys = _storage_keys(written)
        if not written_keys:
            unresolved = True
        keys.extend(written_keys)
    if unresolved or not resolved:
        return _tensor_argument_keys(node)
    return keys


def _group_storage_members(graph: fx.Graph) -> Dict[int, List[fx.Node]]:
    """Group tensor-valued nodes by the real identity of their storage."""
    members: Dict[int, List[fx.Node]] = {}
    for node in graph.nodes:
        if node.op not in ("call_function", "placeholder", "get_attr"):
            continue
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor):
            continue
        key = _storage_key(value)
        if key is not None:
            members.setdefault(key, []).append(node)
    return members


def _write_unsafe_keys(graph: fx.Graph) -> set:
    """Storage keys written in place anywhere in the graph.

    Includes mutations whose return is not a tensor (``_foreach_add_`` returns
    ``()``): such a write still changes a storage that may already have been
    offloaded. ``call_method`` / ``call_module`` nodes carry no schema; their
    tensor arguments are marked conservatively because an unseen in-place write
    would make the backward reload stale.
    """
    unsafe: set = set()
    for node in graph.nodes:
        if node.op in ("call_function", "call_method", "call_module"):
            unsafe.update(_written_storage_keys(node))
    return unsafe


def _group_is_safe(nodes: List[fx.Node]) -> bool:
    """Whether a storage group has no external, mutating, or output sharer."""
    if any(node.op != "call_function" for node in nodes):
        return False
    if any(_is_mutable(node) for node in nodes):
        return False
    if any(user.op == "output" for node in nodes for user in node.users):
        return False
    return True


@dataclass(frozen=True)
class _StorageIndex:
    """Real-storage groups used to prove a candidate can be offloaded safely.

    A storage may be offloaded only when it is owned by a single forward
    ``call_function`` node (the ``owner``), no other node in the graph shares it
    through an external (placeholder/get_attr) or mutating op, and it is not a
    graph output. Writes are detected from the schema, not only from returned
    tensors, so an in-place op with no tensor return still poisons its input
    storage. Groups that cannot be proven safe are marked ``unsafe``.
    """

    owner: Dict[int, fx.Node]
    unsafe: frozenset

    @classmethod
    def build(cls, graph: fx.Graph, order: Dict[fx.Node, int]) -> "_StorageIndex":
        """Group tensor-valued nodes by storage and validate each group."""
        members = _group_storage_members(graph)
        unsafe = _write_unsafe_keys(graph)
        owner: Dict[int, fx.Node] = {}
        for key, nodes in members.items():
            if key in unsafe:
                continue
            if not _group_is_safe(nodes):
                unsafe.add(key)
                continue
            owner[key] = min(nodes, key=lambda node: order[node])
        return cls(owner=owner, unsafe=frozenset(unsafe))


def _can_offload(node: fx.Node, storage: _StorageIndex) -> bool:
    """Whether a forward node's output is a profitable, safely-owned candidate.

    Views are skipped because they alias their base, so offloading them frees
    nothing and, for ``getitem`` of a multi-output op, could release storage a
    sibling still uses. Shared storage is detected by real identity: only the
    group owner is eligible, and ``unsafe`` groups (external or mutating
    aliases) are left on device.
    """
    if node.op != "call_function":
        return False
    if node.target in _AO_OPS:
        return False
    if is_view(node):
        return False
    if _is_collective_or_wait(node):
        return False
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor) or _is_dtensor(value):
        return False
    if not base_check_fn(value):
        return False
    # Contiguous activations reload from the host tensor's own (contiguous)
    # stride. Non-contiguous owners (e.g. ``channels_last`` clones) are allowed
    # only with a concrete layout: the reload replays the original stride as a
    # constant, which would otherwise bake a symbolic guard.
    if not _is_contiguous(value) and _has_symbolic_layout(value):
        return False
    nbytes = _tensor_bytes(value)
    if nbytes is None:
        return False
    # Offload one storage at a time. Only the group owner (the node that
    # allocated the storage) is eligible; aliases are handled by the owner's
    # view chain, and external/mutating sharers mark the group unsafe.
    key = _storage_key(value)
    if key is None or key in storage.unsafe:
        return False
    if storage.owner.get(key) is not node:
        return False
    return True


def _view_chain(
    node: fx.Node,
) -> Tuple[List[fx.Node], List[fx.Node], List[Tuple[fx.Node, fx.Node]]]:
    """Collect forward aliases of ``node`` and their backward consumers.

    Aliases are found by real storage identity as well as schema views, so
    replay ops without ``alias_info`` (``aten::_unsafe_view``) join the chain.

    Returns:
        ``(lifetime_views, replay_views, view_bwd_redirects)``. ``lifetime_views``
        are every forward alias view (needed to find the producer's true last
        forward use, so the storage is not released while a forward-only view is
        still live). ``replay_views`` is the subset that must be rebuilt on top
        of the reloaded tensor because it (or a descendant view) is read in
        backward. Each redirect pair ``(view_node, backward_user)`` must be
        repointed after replay.
    """
    children: Dict[fx.Node, List[fx.Node]] = {}
    backward_users: Dict[fx.Node, List[fx.Node]] = {}
    lifetime_views: List[fx.Node] = []
    visited: set = set()

    def collect(current: fx.Node) -> None:
        """Walk alias users and record backward readers."""
        for user in current.users:
            if user.op != "call_function":
                continue
            if _is_backward(user):
                backward_users.setdefault(current, []).append(user)
            elif _is_alias(user, current) and user not in visited:
                visited.add(user)
                children.setdefault(current, []).append(user)
                lifetime_views.append(user)
                collect(user)

    collect(node)

    needed: set = set()
    memo: Dict[fx.Node, bool] = {}

    def is_read_in_backward(current: fx.Node) -> bool:
        """Whether a view subtree has any backward reader (memoized)."""
        cached = memo.get(current)
        if cached is not None:
            return cached
        needed_here = bool(backward_users.get(current))
        for child in children.get(current, ()):
            if is_read_in_backward(child):
                needed_here = True
        memo[current] = needed_here
        if needed_here and current is not node:
            needed.add(current)
        return needed_here

    is_read_in_backward(node)
    replay_views = [view for view in lifetime_views if view in needed]
    redirects = [
        (view, user) for view in replay_views for user in backward_users.get(view, ())
    ]
    return lifetime_views, replay_views, redirects


@dataclass
class _OffloadInfo:
    """Resolved backward consumers and forward lifetime of one candidate."""

    node: fx.Node
    direct_bwd_users: List[fx.Node]
    lifetime_views: List[fx.Node]
    replay_views: List[fx.Node]
    view_bwd_redirects: List[Tuple[fx.Node, fx.Node]]
    first_bwd_consumer: fx.Node
    last_forward_use: fx.Node
    last_use_arg: fx.Node

    @property
    def all_bwd_users(self) -> List[fx.Node]:
        """Every backward consumer, direct or reached through a view."""
        return self.direct_bwd_users + [user for _, user in self.view_bwd_redirects]


def _collect_offload_info(
    node: fx.Node, order: Dict[fx.Node, int]
) -> Optional[_OffloadInfo]:
    """Resolve one candidate's backward users and its last forward use."""
    direct_bwd_users = [user for user in node.users if _is_backward(user)]
    lifetime_views, replay_views, view_bwd_redirects = _view_chain(node)
    all_bwd_users = direct_bwd_users + [user for _, user in view_bwd_redirects]
    if not all_bwd_users:
        return None

    last_forward_use = node
    last_index = order[node]
    for chain_node in (node, *lifetime_views):
        for user in chain_node.users:
            if user.op != "call_function" or _is_backward(user):
                continue
            user_index = order.get(user)
            if user_index is not None and user_index > last_index:
                last_forward_use = user
                last_index = user_index

    if last_forward_use is node:
        last_use_arg: fx.Node = node
    elif isinstance(last_forward_use.meta.get("val"), torch.Tensor):
        last_use_arg = last_forward_use
    else:
        # The forward ``ao.wait_tensor`` frees the producer's storage, so it must
        # carry a data-dependency edge on the last forward consumer
        # (``last_use_of_storage``). A tuple/list-returning consumer (split,
        # chunk, max, ...) has no single tensor value to pin that edge; skip the
        # candidate rather than risk a reordering pass hoisting the storage free
        # before its last forward read.
        return None

    return _OffloadInfo(
        node=node,
        direct_bwd_users=direct_bwd_users,
        lifetime_views=lifetime_views,
        replay_views=replay_views,
        view_bwd_redirects=view_bwd_redirects,
        first_bwd_consumer=min(all_bwd_users, key=lambda item: order[item]),
        last_forward_use=last_forward_use,
        last_use_arg=last_use_arg,
    )


def _collect_swap_candidates(
    graph_module: fx.GraphModule,
    scope: _CheckpointScope,
    order: Dict[fx.Node, int],
) -> Dict[str, List[_OffloadInfo]]:
    """Collect offload candidates grouped by configured swap group.

    Only forward nodes tagged by ``ActivationCheckpointPass`` (``ac_swap``) are
    eligible, so selection follows the user's ``activation_checkpoint.*.swap``
    regions rather than a graph-side heuristic. The eager ``base_check_fn``
    eligibility rules are enforced by ``_can_offload``.
    """
    storage = _StorageIndex.build(graph_module.graph, order)
    groups: Dict[str, List[_OffloadInfo]] = {
        group: [] for group in scope.swap_group_order
    }
    for node in list(graph_module.graph.nodes):
        if _is_backward(node):
            continue
        swap = node.meta.get("ac_swap")
        if not swap:
            continue
        if not _can_offload(node, storage):
            continue
        info = _collect_offload_info(node, order)
        if info is None:
            continue
        groups.setdefault(swap["group"], []).append(info)
    return groups


def _copy_meta(source: fx.Node) -> Dict[str, Any]:
    """Copy node metadata suitable for an inserted offload-chain node."""
    return {
        key: value
        for key, value in source.meta.items()
        if key not in ("val", "recompute")
    }


def _insert_forward_offload(
    graph_module: fx.GraphModule,
    info: _OffloadInfo,
    wait_anchor: Optional[fx.Node] = None,
) -> fx.Node:
    """Insert ``ao.offload`` and the deferred forward ``ao.wait_tensor``.

    The D2H copy launches right after the producer so it overlaps the rest of
    the forward compute. The wait (which releases the producer's device storage)
    is deferred to the swap group's forward boundary, mirroring eager's
    post-forward group offload.

    Returns:
        The wait node whose (CPU) result is the reload source.
    """
    graph = graph_module.graph
    node = info.node
    value = node.meta["val"]
    src_meta = _copy_meta(node)

    with graph.inserting_after(node):
        offload = graph.call_function(_AO_OFFLOAD, args=(node,))
    offload.meta.update(src_meta)
    cpu_value = value.to(torch.device("cpu"))
    if _accepts_arg(_AO_RELOAD, "original_stride") and not _is_contiguous(value):
        # Modern ``ao.offload`` copies the logical elements into a contiguous
        # pinned buffer, so the host meta value must not keep the device stride.
        # Older builds offload with ``empty_like`` and preserve the layout.
        cpu_value = cpu_value.contiguous()
    offload.meta["val"] = cpu_value

    if info.last_forward_use is node:
        anchor = offload
    elif wait_anchor is None or wait_anchor is node:
        anchor = info.last_forward_use
    else:
        anchor = wait_anchor

    # ``last_use_of_storage`` was added in torch 2.13; older builds only accept
    # the offloaded tensor and its keepalive.
    wait_args = (
        (offload, node, info.last_use_arg)
        if _accepts_arg(_AO_WAIT, "last_use_of_storage")
        else (offload, node)
    )
    with graph.inserting_after(anchor):
        wait = graph.call_function(_AO_WAIT, args=wait_args)
    wait.meta.update(src_meta)
    wait.meta["val"] = offload.meta["val"]
    wait.meta["autograd_backward"] = False
    return wait


def _insert_backward_reload(
    graph_module: fx.GraphModule,
    info: _OffloadInfo,
    wait_offload: fx.Node,
    order: Dict[fx.Node, int],
    reload_anchor: Optional[fx.Node] = None,
    wait_anchor: Optional[fx.Node] = None,
) -> fx.Node:
    """Insert ``ao.reload`` + ``ao.wait_tensor`` and redirect backward readers.

    ``reload_anchor`` may be earlier than ``wait_anchor`` to prefetch the H2D
    copy at the next swap group's backward boundary, matching the eager layer
    chain.
    """
    graph = graph_module.graph
    node = info.node
    value = node.meta["val"]
    src_meta = _copy_meta(node)
    first_bwd = info.first_bwd_consumer
    reload_before = reload_anchor or first_bwd
    wait_before = wait_anchor or first_bwd
    if order.get(reload_before, 0) >= order.get(wait_before, 0):
        reload_before = wait_before

    with graph.inserting_before(reload_before):
        # The host tensor carries the runtime shape; contiguous candidates reload
        # from its own (contiguous) stride. A non-contiguous candidate replays
        # its concrete original stride so the layout is restored; such candidates
        # are restricted to static shapes in ``_can_offload``, and omitting the
        # size keeps symbolic values out of the graph arguments (dynamic shapes).
        # Older torch builds (e.g. 2.12) only accept ``(tensor, device)``.
        if _accepts_arg(_AO_RELOAD, "original_stride"):
            stride_arg = None if _is_contiguous(value) else list(value.stride())
            reload_args = (wait_offload, value.device, None, stride_arg)
        else:
            reload_args = (wait_offload, value.device)
        reload = graph.call_function(_AO_RELOAD, args=reload_args)
    reload.meta.update(src_meta)
    reload.meta["val"] = value
    reload.meta["autograd_backward"] = True

    with graph.inserting_before(wait_before):
        wait = graph.call_function(_AO_WAIT, args=(reload, wait_offload))
    wait.meta.update(src_meta)
    wait.meta["val"] = value
    wait.meta["autograd_backward"] = True

    _redirect_backward(graph, info, wait, wait_before, order)
    return reload


def _redirect_backward(
    graph: fx.Graph, info: _OffloadInfo, wait: fx.Node, wait_before: fx.Node, order: Dict[fx.Node, int],
) -> None:
    """Replay only live view chains on the restored owner for either offload policy."""
    node = info.node
    for user in info.direct_bwd_users:
        user.replace_input_with(node, wait)

    if info.replay_views:
        replay_map: Dict[fx.Node, fx.Node] = {node: wait}
        for view_node in sorted(info.replay_views, key=lambda item: order[item]):
            new_args = fx.map_arg(
                view_node.args,
                lambda arg: (
                    replay_map.get(arg, arg) if isinstance(arg, fx.Node) else arg
                ),
            )
            new_kwargs = fx.map_arg(
                view_node.kwargs,
                lambda arg: (
                    replay_map.get(arg, arg) if isinstance(arg, fx.Node) else arg
                ),
            )
            with graph.inserting_before(wait_before):
                replayed = graph.call_function(
                    view_node.target, args=new_args, kwargs=new_kwargs
                )
            replayed.meta.update(
                {k: v for k, v in view_node.meta.items() if k != "recompute"}
            )
            replayed.meta["autograd_backward"] = True
            replay_map[view_node] = replayed
        for consumed, user in info.view_bwd_redirects:
            replayed = replay_map.get(consumed)
            if replayed is not None:
                user.replace_input_with(consumed, replayed)


def _group_backward_anchors(
    groups: Dict[str, List[_OffloadInfo]],
    order: Dict[fx.Node, int],
) -> Dict[str, fx.Node]:
    """Return each swap group's first backward consumer, in graph order."""
    anchors: Dict[str, fx.Node] = {}
    for group, infos in groups.items():
        if not infos:
            continue
        anchors[group] = min(
            (info.first_bwd_consumer for info in infos),
            key=lambda node: order[node],
        )
    return anchors


def _group_backward_boundaries(
    graph_module: fx.GraphModule,
    scope: _CheckpointScope,
    order: Dict[fx.Node, int],
) -> Dict[str, fx.Node]:
    """Return each swap group's earliest backward node, in graph order.

    ``_group_backward_anchors`` only covers groups that produced an offload
    candidate. Eager prefetches a group's reload at the *next forward group's*
    backward boundary even when that group has nothing to offload (most notably
    the skipped final group). Backward nodes carry ``nn_module_stack``, so map
    each one back to its swap target and record the earliest per group.

    Eager registers a full-domain group on the whole layer wrapper but a
    selective-domain group on the swap module itself, so full targets map by
    ``layer_fqn`` and selective targets by ``module_fqn`` (a nested selective
    target inside a full-swap layer contributes to both groups).
    """
    full_groups: Dict[str, str] = {}
    selective_groups: Dict[str, str] = {}
    for target in scope.swap_targets:
        if target.domain == "full":
            full_groups[target.layer_fqn] = target.group
        else:
            selective_groups[target.module_fqn] = target.group
    full_roots = frozenset(full_groups)
    selective_roots = frozenset(selective_groups)

    boundaries: Dict[str, fx.Node] = {}
    for node in graph_module.graph.nodes:
        if node.op != "call_function" or not _is_backward(node):
            continue
        fqns = _node_stack_fqns(node)
        groups: List[str] = []
        if full_roots:
            region = _first_container(fqns, full_roots)
            if region is not None:
                groups.append(full_groups[region])
        if selective_roots:
            region = _first_container(fqns, selective_roots)
            if region is not None:
                groups.append(selective_groups[region])
        for group in groups:
            current = boundaries.get(group)
            if current is None or order[node] < order[current]:
                boundaries[group] = node
    return boundaries


def _graph_shape_env(graph_module: fx.GraphModule):
    """Return the ``ShapeEnv`` backing the graph's fake tensors, if any."""
    for node in graph_module.graph.nodes:
        fake_mode = getattr(node.meta.get("val"), "fake_mode", None)
        shape_env = getattr(fake_mode, "shape_env", None)
        if shape_env is not None:
            return shape_env
    return None


def apply_swap_offload(
    graph_module: fx.GraphModule,
    pass_config: PassConfig,
    scope: _CheckpointScope,
) -> int:
    """Offload the user-configured activation-checkpoint swap regions.

    Consumes the ``ac_swap`` tags written by ``ActivationCheckpointPass`` and
    inserts the same async D2H / H2D chain the eager swap wrappers emit:
    per swap group (transformer layer for full mode, swap module for selective
    mode) the forward copy starts at the producer and the group wait lands at
    the group's forward boundary; backward reloads are prefetched one group
    earlier and waited at the consuming group. The final swap group is skipped,
    matching eager ``SwapManager.is_last_group``.

    Args:
        graph_module: The joint forward+backward FX graph.
        pass_config: Parallel configuration (swap options live on ``scope``).
        scope: Resolved ``ActivationCheckpointPass`` scope carrying the
            configured swap targets and per-domain options.

    Returns:
        Number of offloaded activation nodes.

    Raises:
        RuntimeError: When torch lacks the upstream ``ao::`` offload ops.

    ``group_swap`` / ``cpu_pool`` are eager-only tuning options. Graph mode
    downgrades both to per-tensor transfers and logs a warning instead of
    failing, so a default eager config (which sets ``group_swap=True``) still
    works.
    """
    del pass_config  # Swap selection/options are fully resolved on ``scope``.
    swap_targets = getattr(scope, "swap_targets", ())
    if not swap_targets:
        return 0
    if not _AO_AVAILABLE:
        raise RuntimeError(
            "graph-mode activation swap requires torch's "
            "torch._functorch._activation_offloading.offload_ops (ao:: "
            "offload/reload/wait ops), which is unavailable in this torch build"
        )
    _warn_downgraded_swap_options(scope)

    graph = graph_module.graph
    shape_env = _graph_shape_env(graph_module)
    suppress_guards = getattr(shape_env, "suppress_guards", None)
    context = (
        suppress_guards() if suppress_guards is not None else contextlib.nullcontext()
    )
    # Selection and rewrite only read trace-time size hints. Suppress guard
    # recording so inspecting symbolic sizes/strides (contiguity, byte counts,
    # the CPU meta value) can never specialize the dynamic graph.
    with context:
        order = {node: index for index, node in enumerate(graph.nodes)}
        groups = _collect_swap_candidates(graph_module, scope, order)
        group_order = list(scope.swap_group_order)
        if len(group_order) <= 1:
            _LOG.info(
                "activation swap: only one swap group; eager skips the final "
                "group, so nothing is offloaded"
            )
            return 0
        active_groups = [group for group in group_order[:-1] if groups.get(group)]
        if not active_groups:
            _LOG.info("activation swap: no eligible activation in swap regions")
            return 0

        forward_waits = _insert_forward_offloads(
            graph_module, active_groups, groups, order
        )
        anchors = _group_backward_anchors(groups, order)
        prefetch_anchors = _merged_prefetch_anchors(graph_module, scope, groups, order)
        next_anchor = _next_prefetch_anchors(prefetch_anchors, group_order)
        _insert_backward_reloads(
            graph_module, forward_waits, anchors, next_anchor, order
        )

    _LOG.info(
        "activation swap: offloaded %d activation(s) across %d group(s)",
        len(forward_waits),
        len(active_groups),
    )
    return len(forward_waits)


def _warn_downgraded_swap_options(scope: _CheckpointScope) -> None:
    """Warn once per domain that eager-only swap tuning is downgraded."""
    for domain, options in scope.swap_domain_options.items():
        if getattr(options, "group_swap", False):
            _LOG.warning(
                "graph-mode activation swap ignores group_swap (domain=%r): "
                "copy fusion is not implemented, transferring each activation "
                "separately",
                domain,
            )
        if getattr(options, "cpu_pool_mb", None) is not None:
            _LOG.warning(
                "graph-mode activation swap ignores cpu_pool=%s MiB "
                "(domain=%r): the ao:: transfers allocate pinned host buffers "
                "per activation instead of using a bounded pool",
                getattr(options, "cpu_pool_mb"),
                domain,
            )


def _insert_forward_offloads(
    graph_module: fx.GraphModule,
    active_groups: List[str],
    groups: Dict[str, List[_OffloadInfo]],
    order: Dict[fx.Node, int],
) -> List[Tuple[_OffloadInfo, fx.Node]]:
    """Insert the forward offload chain for every active swap group."""
    forward_waits: List[Tuple[_OffloadInfo, fx.Node]] = []
    for group in active_groups:
        infos = groups[group]
        wait_anchor = max(
            (info.last_forward_use for info in infos),
            key=lambda node: order[node],
        )
        forward_waits.extend(
            (info, _insert_forward_offload(graph_module, info, wait_anchor))
            for info in infos
        )
    return forward_waits


def _merged_prefetch_anchors(
    graph_module: fx.GraphModule,
    scope: _CheckpointScope,
    groups: Dict[str, List[_OffloadInfo]],
    order: Dict[fx.Node, int],
) -> Dict[str, fx.Node]:
    """Merge candidate anchors with module-stack backward boundaries.

    Prefetch needs the next forward group's backward boundary even when that
    group has no offload candidate (notably the skipped final group), so the
    reload still overlaps the preceding group's backward compute.
    """
    prefetch_anchors = dict(_group_backward_anchors(groups, order))
    for group, boundary in _group_backward_boundaries(
        graph_module, scope, order
    ).items():
        current = prefetch_anchors.get(group)
        if current is None or order[boundary] < order[current]:
            prefetch_anchors[group] = boundary
    return prefetch_anchors


def _next_prefetch_anchors(
    prefetch_anchors: Dict[str, fx.Node],
    group_order: List[str],
) -> Dict[str, Optional[fx.Node]]:
    """Map each group to the prefetch boundary of the next swap group."""
    ordered_groups = [group for group in group_order if group in prefetch_anchors]
    next_anchor: Dict[str, Optional[fx.Node]] = {}
    for index, group in enumerate(ordered_groups):
        next_group = (
            ordered_groups[index + 1] if index + 1 < len(ordered_groups) else None
        )
        next_anchor[group] = prefetch_anchors.get(next_group) if next_group else None
    return next_anchor


def _insert_backward_reloads(
    graph_module: fx.GraphModule,
    forward_waits: List[Tuple[_OffloadInfo, fx.Node]],
    anchors: Dict[str, fx.Node],
    next_anchor: Dict[str, Optional[fx.Node]],
    order: Dict[fx.Node, int],
) -> None:
    """Insert each group's backward reload with its prefetch and wait anchors."""
    for info, wait_offload in forward_waits:
        group = info.node.meta["ac_swap"]["group"]
        wait_anchor = anchors.get(group) or info.first_bwd_consumer
        reload_anchor = next_anchor.get(group) or wait_anchor
        _insert_backward_reload(
            graph_module,
            info,
            wait_offload,
            order,
            reload_anchor,
            wait_anchor,
        )
