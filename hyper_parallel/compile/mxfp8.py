# Copyright 2026-2027 Huawei Technologies Co., Ltd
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
"""Lower traced MXFP8 MoE and MXFP8/HiF8 Linear weights to persistent local shards."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import operator
from typing import Iterator

import torch
import torch.distributed as dist
from torch import fx, nn
from torch.distributed.distributed_c10d import _resolve_process_group

from hyper_parallel.compile.checkpoint_metadata import _copy_shard_metadata
from hyper_parallel.compile.tracer.graph_tracer import logical_parameter_shapes
from hyper_parallel.components.quantization.config import MX_BLOCK_SIZE_32, MX_SCALE_ALG_CUBALS, MX_SCALE_ALG_OCP
from hyper_parallel.components.quantization.functional.hifloat8_linear_func import HiFloat8LinearStrategy
from hyper_parallel.components.quantization.functional.mxfp8_gmm_func import MXFP8GroupedLinear
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.quantizers.base import WeightQuantizationContext
from hyper_parallel.components.quantization.quantizers.hifloat8 import HiFloat8Quantizer
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.components.quantization.tensor import MXFP8Tensor


_NAMES = MXFP8Tensor.fsdp_payload_names
_BLOCK_NAMES = ("row_data", "row_scale", "col_scale")
_HIF8 = "npu.npu_dynamic_quant.default"
_SINGLE_AXIS = "npu.npu_dynamic_mx_quant.default"
_BLOCK = "npu.npu_dynamic_block_mx_quant.default"
_DUAL_AXIS = "npu.npu_dynamic_mx_quant_with_dual_axis.default"


def _is_weight_op(node: fx.Node) -> bool:
    return node.op == "call_function" and str(node.target) in (_SINGLE_AXIS, _DUAL_AXIS, _BLOCK, _HIF8)


@dataclass
class _Shard:
    """One packed local shard shared by forward and all recomputations."""

    quantizer: MXFP8Quantizer | HiFloat8Quantizer
    context: WeightQuantizationContext | None
    buffer: torch.Tensor
    version: int
    fields: tuple
    names: tuple[str, ...]

    @classmethod
    @torch.no_grad()
    def create(cls, parameter: nn.Parameter, quantizer: MXFP8Quantizer | HiFloat8Quantizer,
               context: WeightQuantizationContext | None = None) -> "_Shard":
        """Pack physical data and scale bytes in the eager FSDP order."""
        if context is not None:
            quantizer.validate_parameter_layout(context)
        quantized = quantizer.quantize_parameter(parameter.detach(), context=context)
        if isinstance(quantizer, HiFloat8Quantizer):
            names = quantized.fsdp_payload_names
        else:
            names = _BLOCK_NAMES if quantizer.enable_2d_quantization else _NAMES
        values = [getattr(quantized, name) for name in names]
        fields = tuple((tuple(t.shape), t.dtype, t.numel() * t.element_size()) for t in values)
        buffer = torch.cat([t.contiguous().view(torch.uint8).flatten() for t in values])
        return cls(quantizer, context, buffer, parameter._version, fields, names)

    @torch.no_grad()
    def refresh(self, master: nn.Parameter, *, force: bool = False) -> None:
        """Reproduce eager rounding with a temporary BF16 input for just this shard."""
        if not force and master._version == self.version:
            return
        source = master.detach().to(torch.bfloat16)
        quantized = self.quantizer.quantize_parameter(source, context=self.context)
        offset = 0
        for name, (_, _, size) in zip(self.names, self.fields):
            value = getattr(quantized, name)
            self.buffer.narrow(0, offset, size).copy_(value.contiguous().view(torch.uint8).flatten())
            offset += size
        self.version = master._version


def _export_model_weights(module: nn.Module, state: dict, prefix: str, _metadata: dict) -> None:
    """Preserve the BF16 model checkpoint format independently of FP32 optimizer state."""
    for name, param in module.named_parameters(recurse=False, remove_duplicate=False):
        key = prefix + name
        if hasattr(param, "_graph_quantized_shard") and key in state:
            value = state[key]
            state[key] = value.detach().to(param._model_init_dtype)
            # HF export gathers the annotated tensors returned by state_dict(keep_vars=True).
            _copy_shard_metadata(value, state[key])


def _require_in_place_load(_module: nn.Module, _state: dict, _prefix: str, metadata: dict, *_args) -> None:
    """Keep the graph cache and optimizer bound to the registered FP32 masters."""
    if metadata.pop("assign_to_params_buffers", False):
        raise ValueError("Graph quantized weights require load_state_dict(assign=False) to preserve FP32 masters")


def _unpack(payload: torch.Tensor, degree: int, fields: tuple, indices: tuple, arity: int) -> tuple:
    """Restore the payloads consumed by Linear and grouped matrix multiplication."""
    result = [None] * arity
    ranks = payload.view(degree, -1)
    offset = 0
    for index, (shape, dtype, size) in zip(indices, fields):
        data = ranks.narrow(1, offset, size).contiguous()
        # HiF8 matrix shards share a single scale computed via MAX on the shard group.
        if shape == (1,) and dtype == torch.float32:
            scale = data[0]
            # A one-rank byte slice can be contiguous but start at an unaligned
            # offset after an odd-sized HiF8 matrix. Copy only that scalar.
            if scale.storage_offset() % size:
                scale = scale.clone()
            result[index] = scale.view(dtype)
        else:
            result[index] = data.view(dtype).view(degree * shape[0], *shape[1:])
        offset += size
    return tuple(result)


def _outputs(node: fx.Node, shard: _Shard) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Map actual NPU tuple positions to physical buffers without quantizing activations."""
    target = str(node.target)
    if isinstance(shard.quantizer, HiFloat8Quantizer):
        if (target != _HIF8 or node.kwargs.get("quant_mode") != "pertensor"
                or node.kwargs.get("dst_type_max") != shard.quantizer.fp8_max):
            raise ValueError("Expected per-tensor HiF8 Linear weight quantization")
        return shard.names, (0, 1)
    block = target == _BLOCK
    if target == _HIF8 or block != shard.quantizer.enable_2d_quantization:
        raise ValueError("Captured MXFP8 weight format differs from the optimizer quantizer")
    algorithm = MX_SCALE_ALG_OCP if block else MX_SCALE_ALG_CUBALS
    # FX omits default kwargs. The NPU default is OCP even on the single/dual-axis ops.
    if (node.kwargs.get("scale_alg", MX_SCALE_ALG_OCP) != algorithm
            or node.kwargs.get("block_size", MX_BLOCK_SIZE_32) != MX_BLOCK_SIZE_32):
        raise ValueError("Unsupported MXFP8 weight quantization parameters")
    names = shard.names
    if target == _SINGLE_AXIS:
        axis = node.kwargs.get("axis", -1)
        if axis not in (-1, -2):
            raise ValueError(f"Unsupported MXFP8 weight axis {axis}")
        names = _NAMES[:2] if axis == -1 else _NAMES[2:]
    return names, _live_output_indices(node, len(names))


def _live_output_indices(node: fx.Node, arity: int) -> tuple[int, ...]:
    """Keep only the MXFP8 tuple projections consumed by the graph."""
    if not node.users or any(user.target is not operator.getitem for user in node.users):
        raise ValueError("MXFP8 weight quantization requires explicit data and scale projections")
    # FX can emit a getitem even when a direction is unused (e.g. no dX).
    # Prune just these projections, preserving unrelated effectful graph nodes.
    for user in list(node.users):
        if not user.users:
            node.graph.erase_node(user)
    indices = {user.args[1] for user in node.users}
    if not indices or not indices <= set(range(arity)):
        raise ValueError(f"Unexpected MXFP8 output indices: {indices}")
    return tuple(sorted(indices))


def _select_payload(graph: fx.Graph, shard: _Shard, key: str, names: tuple) -> fx.Node:
    """Slice adjacent fields together. 2D column gathers skip the intervening row scale."""
    packed = graph.get_attr(key)
    if names == shard.names:
        return packed
    ranges = []
    offset = 0
    for name, (_, _, size) in zip(shard.names, shard.fields):
        if name in names:
            if ranges and sum(ranges[-1]) == offset:
                ranges[-1][1] += size
            else:
                ranges.append([offset, size])
        offset += size
    pieces = [graph.call_function(torch.ops.aten.narrow.default, (packed, 0, start, size))
              for start, size in ranges]
    return pieces[0] if len(pieces) == 1 else graph.call_function(torch.ops.aten.cat.default, (pieces, 0))


def _gather_outputs(node: fx.Node, shard: _Shard, key: str) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Share one unpack across all quantized consumers of a single FSDP wait."""
    wait = node.args[0]
    if set(wait.args[0].users) != {wait}:
        raise ValueError(f"Shared floating-point consumer for quantized parameter {key}")
    reads = []
    for user in list(wait.users):
        if user.meta.get("comm_type") in ("fsdp_reshard_free", "fsdp_reshard_free_backward"):
            # These frees refer to the original floating tensor. The unpacked
            # directions now have separate lifetimes governed by their FX users.
            node.graph.erase_node(user)
        elif _is_weight_op(user) and user.args[0] is wait:
            reads.append(user)
        else:
            raise ValueError(f"Shared floating-point consumer for quantized parameter {key}")
    if len(reads) == 1:
        return _outputs(node, shard)

    # With resharding disabled, recomputation and forward can share the wait.
    # A single-axis op numbers its two fields locally, even for a column read.
    indices = set()
    for read in reads:
        outputs, used = _outputs(read, shard)
        indices.update(shard.names.index(outputs[i]) for i in used)
        for projection in list(read.users):
            if projection.target is not operator.getitem:
                raise ValueError(f"Expected explicit weight projections for {key}")
            projection.args = (node, shard.names.index(outputs[projection.args[1]]))
        if read is not node:
            node.graph.erase_node(read)
    return shard.names, tuple(sorted(indices))


def _replace_weight(graph: fx.Graph, node: fx.Node, shard: _Shard, key: str, gather: fx.Node | None) -> None:
    """Reuse the original collective group and scheduling point for a byte AllGather."""
    outputs, indices = _outputs(node, shard) if gather is None else _gather_outputs(node, shard, key)
    if gather is None and outputs == _BLOCK_NAMES:
        # A local 2D weight already holds both scales. Unpack views directly instead
        # of copying the entire shared data to concatenate it with the column scale.
        indices = tuple(range(len(outputs)))
    names = tuple(outputs[i] for i in indices)
    fields = tuple(shard.fields[shard.names.index(name)] for name in names)
    size = sum(field[2] for field in fields)
    degree = 1
    with graph.inserting_before(gather if gather is not None else node):
        packed = _select_payload(graph, shard, key, names)
    if gather is not None:
        wait = node.args[0]
        degree = gather.args[1]
        previous = gather.args[0]
        gather.update_arg(0, packed)
        # FSDP can insert a local compute cast for each forward/backward gather.
        if previous.target == torch.ops.prims.convert_element_type.default and not previous.users:
            graph.erase_node(previous)
        gather.meta["fsdp_unsharded_nbytes"] = size * degree
        gather.meta["mx_payloads"] = names
        for value in (gather, wait):
            value.meta.pop("val", None)
            value.meta.pop("tensor_meta", None)
            value.meta.pop("fsdp_compute_dtype", None)
        packed = wait
    node.target = _unpack
    node.args = (packed, degree, fields, indices, len(outputs))
    node.kwargs = {}
    node.meta.pop("val", None)


def _weight_strategy(
    module: nn.Module, path: str,
) -> MXFP8GroupedLinear | MXFP8LinearStrategy | HiFloat8LinearStrategy:
    """Resolve the supported weight strategy for an expert or Linear module."""
    strategy = getattr(module, "grouped_linear", None)
    if strategy is None:
        strategy = getattr(module, "strategy", None)
    if not isinstance(strategy, (MXFP8GroupedLinear, MXFP8LinearStrategy, HiFloat8LinearStrategy)):
        raise ValueError(f"{path}: expected unfused MXFP8 experts or MXFP8/HiF8 Linear")
    return strategy


class GraphMXFP8Weights:
    """Manage persistent Linear and expert payloads outside the optimizer and checkpoint state."""

    def __init__(self, model: nn.Module) -> None:
        """Collect and validate quantized weight recipes before graph capture."""
        self.strategies = {}
        self.quantizers = {}
        self.shapes = {}
        self.shards = {}
        self._masters = {}
        self._shared_scale_groups: dict[dist.ProcessGroup, list[str]] = {}
        logical_shapes = logical_parameter_shapes(model)
        for path, module in model.named_modules():
            provider = getattr(module, "quantized_parameter_specs", None)
            if provider is None:
                continue
            strategy = _weight_strategy(module, path)
            grouped = isinstance(strategy, MXFP8GroupedLinear)
            expected = HiFloat8Quantizer if isinstance(strategy, HiFloat8LinearStrategy) else MXFP8Quantizer
            for name, quantizer, direction in provider():
                param = getattr(module, name)
                fqn = f"{path}.{name}" if path else name
                if (param.ndim != (3 if grouped else 2) or param.dtype != torch.bfloat16 or direction != "row"
                        or not isinstance(quantizer, expected)):
                    raise ValueError(f"{fqn}: incompatible graph weight recipe, shape or dtype")
                shape = logical_shapes.get(fqn, tuple(param.shape))
                if isinstance(quantizer, MXFP8Quantizer) and any(n % MX_BLOCK_SIZE_32 for n in shape[-2:]):
                    raise ValueError(f"{fqn}: expected block-aligned BF16 MXFP8 weight")
                self.strategies[fqn] = strategy
                self.quantizers[fqn] = quantizer
                self.shapes[fqn] = shape
        if not self.strategies:
            raise ValueError("Graph low precision requires at least one quantized Linear or grouped expert module")

    @contextmanager
    def trace(self) -> Iterator[None]:
        """Expose traceable weight quantization only while constructing the joint graph."""
        strategies = {s: s.trace_weight_quantization for s in self.strategies.values()}
        try:
            for strategy in strategies:
                strategy.trace_weight_quantization = True
            yield
        finally:
            for strategy, previous in strategies.items():
                strategy.trace_weight_quantization = previous

    def mark_weight_reads(self, gm: fx.GraphModule, state_fqns: list[str]) -> None:
        """Tell FSDP which quantizers become packed weight reads after partitioning."""
        placeholders = (node for node in gm.graph.nodes if node.op == "placeholder")
        for param, name in zip(placeholders, state_fqns):
            if name in self.strategies:
                for user in param.users:
                    if _is_weight_op(user) and user.args[0] is param:
                        user.meta["fsdp_weight_read"] = True

    def _create_shard(self, name: str, param: nn.Parameter, gather: fx.Node | None) -> _Shard:
        """Require equal dim-0 shards before packing any data or reducing a HiF8 scale."""
        quantizer = self.quantizers[name]
        degree = gather.args[1] if gather is not None else 1
        shape = self.shapes[name]
        if (degree * param.shape[0], *param.shape[1:]) != shape:
            raise ValueError(
                f"{name}: graph quantization requires even dim-0 shards, got {degree} x {tuple(param.shape)} "
                f"for logical shape {shape}"
            )
        group = None
        if degree > 1 and isinstance(quantizer, HiFloat8Quantizer):
            group = _resolve_process_group(gather.args[2])
        context = WeightQuantizationContext(shape, tuple(param.shape), degree, group)
        return _Shard.create(param, quantizer, context)

    def lower(self, gm: fx.GraphModule, model: nn.Module, state_fqns: list[str]) -> None:
        """Replace full-weight quantization after sharding and activation recomputation."""
        graph = gm.graph
        params = dict(model.named_parameters())
        names = dict(zip((n for n in graph.nodes if n.op == "placeholder"), state_fqns))
        keys = {}
        for node in graph.nodes:
            if not _is_weight_op(node):
                continue
            source = node.args[0]
            gather = None
            if source.target == torch.ops._c10d_functional.wait_tensor:
                gather = source.args[0]
                if gather.target != torch.ops._c10d_functional.all_gather_into_tensor:
                    continue
                name = gather.meta.get("param_name")
            else:
                name = names.get(source)
            if name not in self.strategies:
                continue
            if name not in keys:
                key = f"_quantized_weight_{len(keys)}"
                keys[name] = key
                shard = self._create_shard(name, params[name], gather)
                self.shards[name] = shard
                gm.register_buffer(key, shard.buffer, persistent=False)
            _replace_weight(graph, node, self.shards[name], keys[name], gather)
        self._validate_lowering(graph, names, keys)
        graph.lint()
        gm.recompile()
        self._promote_masters(model, params)

    def _validate_lowering(self, graph: fx.Graph, names: dict[fx.Node, str], keys: dict[str, str]) -> None:
        """Ensure all reads use packed payloads before changing parameter storage."""
        missing = self.strategies.keys() - keys.keys()
        if missing:
            raise ValueError(f"Unsupported graph layout or unused quantized weights: {sorted(missing)}")
        for node in graph.nodes:
            if (node.meta.get("comm_type") in ("fsdp_all_gather", "fsdp_all_gather_backward")
                    and node.meta.get("param_name") in keys and "mx_payloads" not in node.meta):
                raise ValueError(f"Unconverted quantized weight gather: {node.name}")
        for node, name in names.items():
            if name in keys and node.users:
                raise ValueError(f"Shared floating-point consumer for quantized parameter {name}")

    def _promote_masters(self, model: nn.Module, params: dict[str, nn.Parameter]) -> None:
        """Reuse the original parameters as FP32 masters while preserving BF16 checkpoints."""
        # Use the same FQN order on every rank for both change flags and scale reductions.
        self._shared_scale_groups.clear()
        for name, shard in sorted(self.shards.items()):
            param = params[name]
            param._model_init_dtype = param.dtype
            param.data = param.detach().float()
            param._graph_quantized_shard = shard
            self._masters[name] = param
            if shard.context.process_group is not None:
                self._shared_scale_groups.setdefault(shard.context.process_group, []).append(name)
        for module in model.modules():
            if module is model or any(hasattr(p, "_graph_quantized_shard") for p in module.parameters(recurse=False)):
                module.register_state_dict_post_hook(_export_model_weights)
                module.register_load_state_dict_pre_hook(_require_in_place_load)

    def refresh(self) -> None:
        """Handle in-place model updates, including model-only checkpoint loads."""
        for name, shard in self.shards.items():
            if shard.context.process_group is None:
                shard.refresh(self._masters[name])

        # Only sharded HiF8 uses a shared scale. Even an unchanged rank must
        # participate in the same per-matrix MAX reductions as its peers.
        for group, names in self._shared_scale_groups.items():
            changed = torch.tensor(
                [self._masters[name]._version != self.shards[name].version for name in names],
                dtype=torch.int32, device=self._masters[names[0]].device,
            )
            dist.all_reduce(changed, op=dist.ReduceOp.MAX, group=group)
            for name, dirty in zip(names, changed.tolist()):
                if dirty:
                    self.shards[name].refresh(self._masters[name], force=True)
