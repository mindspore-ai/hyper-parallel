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
"""Lower traced MXFP8 MoE and MXFP8/HiF8 Linear weights to persistent local shards."""

from contextlib import contextmanager
from dataclasses import dataclass
import operator
from typing import Iterator

import torch
from torch import fx, nn
from torch.distributed.distributed_c10d import _resolve_process_group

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
    for name, param in module.named_parameters(remove_duplicate=False):
        key = prefix + name
        if hasattr(param, "_graph_quantized_shard") and key in state:
            state[key] = state[key].detach().to(param._model_init_dtype)


def _unpack(payload: torch.Tensor, degree: int, fields: tuple, indices: tuple, arity: int) -> tuple:
    """Restore the payloads consumed by Linear and grouped matrix multiplication."""
    result = [None] * arity
    ranks = payload.view(degree, -1)
    offset = 0
    for index, (shape, dtype, size) in zip(indices, fields):
        data = ranks.narrow(1, offset, size).contiguous()
        # HiF8 matrix shards share a single scale computed via MAX on the shard group.
        if shape == (1,) and dtype == torch.float32:
            result[index] = data[0].view(dtype)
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
    if not node.users or any(user.target is not operator.getitem for user in node.users):
        raise ValueError("MXFP8 weight quantization requires explicit data and scale projections")
    # FX can emit a getitem even when a direction is unused (e.g. no dX).
    # Prune just these projections, preserving unrelated effectful graph nodes.
    for user in list(node.users):
        if not user.users:
            node.graph.erase_node(user)
    indices = {user.args[1] for user in node.users}
    if not indices or not indices <= set(range(len(names))):
        raise ValueError(f"Unexpected MXFP8 output indices: {indices}")
    return names, tuple(sorted(indices))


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


def _replace_weight(graph: fx.Graph, node: fx.Node, shard: _Shard, key: str, gather: fx.Node | None) -> None:
    """Reuse the original collective group and scheduling point for a byte AllGather."""
    outputs, indices = _outputs(node, shard)
    names = tuple(outputs[i] for i in indices)
    fields = tuple(shard.fields[shard.names.index(name)] for name in names)
    size = sum(field[2] for field in fields)
    degree = 1
    with graph.inserting_before(gather if gather is not None else node):
        packed = _select_payload(graph, shard, key, names)
    if gather is not None:
        wait = node.args[0]
        degree = gather.args[1]
        if set(gather.users) != {wait} or any(
                user is not node and user.meta.get("comm_type") not in
                ("fsdp_reshard_free", "fsdp_reshard_free_backward") for user in wait.users):
            raise ValueError(f"Shared floating-point consumer for quantized parameter {key}")
        # The original free is scheduled for a floating full weight. FX now drops the
        # packed buffer after unpacking, and each directional view owns its lifetime.
        for user in list(wait.users):
            if user is not node:
                graph.erase_node(user)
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


class GraphMXFP8Weights:
    """Manage persistent Linear and expert payloads outside the optimizer and checkpoint state."""

    def __init__(self, model: nn.Module) -> None:
        self.strategies = {}
        self.quantizers = {}
        self.shapes = {}
        self.shards = {}
        self._masters = {}
        for path, module in model.named_modules():
            provider = getattr(module, "quantized_parameter_specs", None)
            if provider is None:
                continue
            strategy = getattr(module, "grouped_linear", None)
            if strategy is None:
                strategy = getattr(module, "strategy", None)
            grouped = isinstance(strategy, MXFP8GroupedLinear)
            if not grouped and not isinstance(strategy, (MXFP8LinearStrategy, HiFloat8LinearStrategy)):
                raise ValueError(f"{path}: expected unfused MXFP8 experts or MXFP8/HiF8 Linear")
            for name, quantizer, direction in provider():
                param = getattr(module, name)
                fqn = f"{path}.{name}" if path else name
                expected = HiFloat8Quantizer if isinstance(strategy, HiFloat8LinearStrategy) else MXFP8Quantizer
                if (param.ndim != (3 if grouped else 2) or param.dtype != torch.bfloat16 or direction != "row"
                        or not isinstance(quantizer, expected)):
                    raise ValueError(f"{fqn}: incompatible graph weight recipe, shape or dtype")
                if isinstance(quantizer, MXFP8Quantizer) and any(n % MX_BLOCK_SIZE_32 for n in param.shape[-2:]):
                    raise ValueError(f"{fqn}: expected block-aligned BF16 MXFP8 weight")
                self.strategies[fqn] = strategy
                self.quantizers[fqn] = quantizer
                self.shapes[fqn] = tuple(param.shape)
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

    def lower(self, gm: fx.GraphModule, model: nn.Module, state_fqns: list[str]) -> None:
        """Replace full-weight quantization after sharding and activation recomputation."""
        graph = gm.graph
        params = dict(model.named_parameters())
        names = dict(zip((n for n in graph.nodes if n.op == "placeholder"), state_fqns))
        keys = {}
        for node in list(graph.nodes):
            if str(node.target) not in (_SINGLE_AXIS, _DUAL_AXIS, _BLOCK, _HIF8):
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
                param, quantizer = params[name], self.quantizers[name]
                degree = gather.args[1] if gather is not None else 1
                group = None
                if degree > 1 and isinstance(quantizer, HiFloat8Quantizer):
                    group = _resolve_process_group(gather.args[2])
                context = WeightQuantizationContext(self.shapes[name], tuple(param.shape), degree, group)
                shard = _Shard.create(param, quantizer, context)
                self.shards[name] = shard
                gm.register_buffer(key, shard.buffer, persistent=False)
            _replace_weight(graph, node, self.shards[name], keys[name], gather)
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
        graph.lint()
        gm.recompile()

        # The graph now reads only the packed payload. Promote the original Parameter
        # before optimizer binding so its FP32 storage becomes the optimizer master.
        for name, shard in self.shards.items():
            param = params[name]
            param._model_init_dtype = param.dtype
            param.data = param.detach().float()
            param._graph_quantized_shard = shard
            self._masters[name] = param
        model.register_state_dict_post_hook(_export_model_weights)

    def refresh(self) -> None:
        """Handle in-place model updates, including model-only checkpoint loads."""
        for name, shard in self.shards.items():
            shard.refresh(self._masters[name])
