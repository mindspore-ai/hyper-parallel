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
"""Local Gated DeltaNet training with reversible grouped QKV and convolution rows."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components.checkpoint import InterleaveQKV
from hyper_parallel.components.checkpoint.weight_conversion import WeightConverter
from hyper_parallel.components.ops import gdn
from hyper_parallel.components.functional.linear_attention_convolution import (
    validate_causal_convolution,
    run_causal_short_conv,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.layer_adapter import (
    adopt_source_parameters, copy_unbound_linear_attention, prepare_linear_attention_input,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo


class GatedDeltaNetRMSNorm(nn.Module):
    """Qwen-style per-head RMSNorm followed by SiLU, retaining its rounding order."""

    def __init__(self, width: int, eps: float = 1e-6) -> None:
        """Create a direct-scale normalization weight."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Normalize in FP32, round, scale and then apply the FP32 output gate.

        Args:
            hidden_states: Attention output with per-head channels in the last dimension.
            gate: Output-gate logits applied after RMS normalization.
        """
        dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(dtype)
        return (hidden_states * F.silu(gate.float())).to(dtype)


def _recurrent(layer, mixed, beta, decay, gate, conv, a_log, dt_bias, scale):
    """No parameter references survive a capture. All mutable data enter through graph inputs."""
    op = SimpleNamespace(weight=conv, bias=None, dilation=(1,))
    mixed = run_causal_short_conv(mixed, op)
    args = layer.prepare_core_inputs(mixed, beta, decay, a_log=a_log, dt_bias=dt_bias)
    y = layer.run_local_core(args, None)
    norm = SimpleNamespace(variance_epsilon=layer.norm.variance_epsilon, weight=scale)
    h = GatedDeltaNetRMSNorm.forward(norm, y.reshape(-1, layer.head_v_dim), gate.reshape(-1, layer.head_v_dim))
    return h.view(*mixed.shape[:2], layer.value_dim)


def _core(layer, h, qkv, z, b, a, conv, a_log, dt_bias, scale, out):
    mixed = F.linear(h, qkv)
    gate = F.linear(h, z).view(1, -1, layer.num_v_heads, layer.head_v_dim)
    beta, decay = F.linear(h, b), F.linear(h, a)
    y = _recurrent(layer, mixed, beta, decay, gate, conv, a_log, dt_bias, scale)
    return F.linear(y, out)


class _TrainingGraphs:
    """A pair of graphs with a private pool per shape and no persistent FSDP weight addresses."""

    def __init__(self, layer, xs, stream):
        self.xs = tuple(t.detach().contiguous().clone().requires_grad_() for t in xs)
        self.dy = torch.ones_like(xs[0])
        self.fwd, self.bwd = torch.npu.NPUGraph(), torch.npu.NPUGraph()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream), torch.enable_grad():
            y = _core(layer, *self.xs)
            ref = torch.autograd.grad(y, self.xs, self.dy)
            stream.synchronize()
            self.fwd.capture_begin()
            try:
                self.y = _core(layer, *self.xs)
            finally:
                self.fwd.capture_end()
            self.bwd.capture_begin()
            try:
                self.dx = torch.autograd.grad(self.y, self.xs, self.dy)
            finally:
                self.bwd.capture_end()
            self.fwd.replay()
            self.bwd.replay()
            for a, b in zip((self.y, *self.dx), (y, *ref)):
                torch.testing.assert_close(a.detach(), b.detach(), atol=0, rtol=0)
            stream.synchronize()

    def run(self, xs):
        for dst, src in zip(self.xs, xs, strict=True):
            if dst.shape != src.shape or dst.dtype != src.dtype:
                raise RuntimeError("GDN graph input changed")
            dst.copy_(src)
        self.fwd.replay()


class _ReplayTrainingGraphs(torch.autograd.Function):
    """Clone outputs before the next layer uses the graph's static buffers."""

    @staticmethod
    def forward(ctx, graph, *xs):
        ctx.graph = graph
        ctx.save_for_backward(*xs)
        graph.run(xs)
        return graph.y.detach().clone()

    @staticmethod
    def backward(ctx, dy):
        graph = ctx.graph
        graph.run(ctx.saved_tensors)
        graph.dy.copy_(dy)
        graph.bwd.replay()
        return (None, *(t.detach().clone() for t in graph.dx))


class GatedDeltaNetModule(nn.Module):
    """Local GDN projections, convolution, GVA, gates, recurrence and output."""

    def __init__(self, *, config: Any = None, module: nn.Module | None = None,
                 chunk_size: int = 64, input_layout: str = "BSH") -> None:
        """Construct local parameters or convert source QKV rows, retaining checkpoint names."""
        super().__init__()
        if (config is None) == (module is None):
            raise ValueError("GDN requires exactly one of config or module")
        self.config = config if module is None else getattr(module, "config", None)
        self.chunk_size, self.input_layout = chunk_size, input_layout
        self._training_graphs: dict[int, _TrainingGraphs] = {}
        self._config_initialization = module is None or getattr(module, "_config_initialization", False)
        if module is None:
            self._initialize_parameters(config)
        else:
            self._adopt_source(module)
        validate_causal_convolution(self.conv1d)
        if self.num_v_heads % self.num_k_heads:
            raise ValueError("GDN value heads must be divisible by query heads")
        self._configure_qkv_layout(module)
        if self.activation not in ("silu", "swish"):
            raise NotImplementedError("GDN family implements SiLU/Swish convolution")

    @staticmethod
    def prepare_training_graphs(layers: list[GatedDeltaNetModule], lengths: range) -> None:
        """Share forward and recomputing backward graphs across matching dense NPU layers.

        Args:
            layers: Sequential GDN layers of one model on the current device.
            lengths: Single-sample sequence lengths to capture. Other inputs use the eager pipeline.
        """
        if not layers:
            raise ValueError("GDN graph capture requires at least one layer")
        first = layers[0]
        for layer in layers:
            if (layer.conv1d.bias is not None or hasattr(layer, "out_proj_input")
                    or layer._graph_signature() != first._graph_signature()):
                raise ValueError("GDN training graphs require matching bias-free local layers")
        stream = torch.npu.Stream()
        graphs = {}

        def data(*shape):
            n = torch.Size(shape).numel()
            values = torch.arange(n, device="npu", dtype=torch.int32) % 257 - 128
            return (values.float() / 512).bfloat16().view(shape)

        # Use global dimensions. The live parameters can still be sharded during capture.
        hidden, heads, width = first.hidden_size, first.num_v_heads, first.value_dim
        for tokens in lengths:
            fixtures = (
                data(1, tokens, hidden), data(first.conv_dim, hidden), data(width, hidden),
                data(heads, hidden), data(heads, hidden), data(first.conv_dim, 1, first.conv_kernel_size),
                data(heads), data(heads), data(first.head_v_dim), data(hidden, width),
            )
            graphs[tokens] = _TrainingGraphs(first, fixtures, stream)
            del fixtures
        for layer in layers:
            layer._training_graphs = graphs

    def _graph_signature(self) -> tuple:
        return (
            self.hidden_size, self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim,
            self.conv_kernel_size, self.chunk_size, self.norm.variance_epsilon, self.input_layout,
        )

    def __deepcopy__(self, memo: dict) -> nn.Module:
        """Retain pre-binding model-copy behavior without copying process groups."""
        return copy_unbound_linear_attention(self, memo)

    def _initialize_parameters(self, config: Any) -> None:
        """Create source-compatible projections, gates, convolution and output norm."""
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = getattr(config, "linear_conv_kernel_dim", 4)
        self.activation = getattr(config, "hidden_act", "silu")
        self.layer_idx = getattr(config, "layer_idx", 0)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, self.conv_kernel_size,
                               padding=self.conv_kernel_size - 1, groups=self.conv_dim, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        # A_log is the source model checkpoint key.
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads).uniform_(0, 16).log())  # pylint: disable=invalid-name
        self.norm = GatedDeltaNetRMSNorm(self.head_v_dim, getattr(config, "rms_norm_eps", 1e-6))
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def _adopt_source(self, module: nn.Module) -> None:
        """Adopt source parameters and dimensions without changing checkpoint keys."""
        owners = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "conv1d", "A_log", "dt_bias",
                  "norm", "out_proj", "out_proj_input")
        dimensions = ("num_k_heads", "num_v_heads", "head_k_dim", "head_v_dim", "key_dim", "value_dim", "conv_dim")
        missing = [name for name in owners[:-1] + dimensions if not hasattr(module, name)]
        if missing:
            raise TypeError(f"GDN source is missing {missing}")
        adopt_source_parameters(self, module, owners)
        for name in dimensions:
            setattr(self, name, getattr(module, name))
        self.hidden_size = self.in_proj_qkv.in_features
        self.layer_idx = getattr(module, "layer_idx", None)
        self.activation = getattr(module, "activation", "silu")
        self.conv_kernel_size = self.conv1d.kernel_size[0]

    def _configure_qkv_layout(self, module: nn.Module | None) -> None:
        """Keep global conversion dimensions when a grouped local member becomes CP."""
        self.num_value_groups = self.num_v_heads // self.num_k_heads
        self.qkv_group_width = 2 * self.head_k_dim + self.num_value_groups * self.head_v_dim
        self._source_qkv_heads = getattr(module, "_source_qkv_heads", self.num_k_heads)
        self._convert_source_qkv = module is not None and getattr(module, "_convert_source_qkv", True)
        if module is not None and not isinstance(module, GatedDeltaNetModule):
            self._group_source_parameters()

    def _qkv_conversion(self) -> InterleaveQKV:
        """Group one Q/K head with all value heads sharing that key."""
        return InterleaveQKV(self._source_qkv_heads, 1, self.head_k_dim,
                             self.num_value_groups * self.head_v_dim, source_is_fused=True)

    def _group_source_parameters(self) -> None:
        """Convert loaded source rows without mutating the original projection or convolution."""
        conversion = self._qkv_conversion()
        for name in ("in_proj_qkv", "conv1d"):
            child = deepcopy(getattr(self, name))
            for suffix in ("weight", "bias"):
                parameter = getattr(child, suffix, None)
                if parameter is not None:
                    grouped = conversion.convert({suffix: parameter}, [suffix], [suffix])[suffix]
                    with torch.no_grad():
                        parameter.copy_(grouped)
            setattr(self, name, child)

    def make_transforms(self) -> list[WeightConverter]:
        """Declare reversible source-QKV and depthwise-convolution row conversion.

        Returns:
            Source-checkpoint transforms; native construction already uses grouped rows.
        """
        if not self._convert_source_qkv:
            return []
        names = [f"{owner}.{suffix}" for owner in ("in_proj_qkv", "conv1d")
                 for suffix in ("weight", "bias") if getattr(getattr(self, owner), suffix, None) is not None]
        return [WeightConverter(source_patterns=name, target_patterns=name,
                                operations=[self._qkv_conversion()]) for name in names]

    def reset_parameters(self) -> None:
        """Initialize direct/meta parameters without resetting converted sources."""
        if not self._config_initialization:
            return
        for child in self.children():
            if isinstance(child, (nn.Linear, nn.Conv1d)):
                child.reset_parameters()
        with torch.no_grad():
            self.A_log.uniform_(0, 16).log_()
            self.dt_bias.fill_(1)
            self.norm.weight.fill_(1)

    def project_inputs(self, hidden_states: torch.Tensor) -> tuple:
        """Keep output-gate tokens local while producing raw recurrence operands.

        Args:
            hidden_states: Local hidden activations in BSH or flat TH layout.
        """
        mixed_qkv = self.in_proj_qkv(hidden_states)
        gate = self.in_proj_z(hidden_states).reshape(*hidden_states.shape[:2], self.num_v_heads, self.head_v_dim)
        return (mixed_qkv, self.in_proj_b(hidden_states), self.in_proj_a(hidden_states)), gate

    def prepare_core_inputs(self, mixed_qkv: torch.Tensor, beta_logits: torch.Tensor,
                            decay_logits: torch.Tensor, degree: int = 1,
                            a_log: torch.Tensor | None = None, dt_bias: torch.Tensor | None = None) -> tuple:
        """Apply GVA and source gate arithmetic after convolution/layout exchange.

        Args:
            mixed_qkv: Packed query, key and value projection output.
            beta_logits: Raw delta-rule update logits.
            decay_logits: Raw decay projection output.
            degree: Number of ranks participating in the head/sequence exchange.
            a_log: Log decay-rate parameter.
            dt_bias: Per-key time-step bias.
        """
        grouped = mixed_qkv.unflatten(-1, (self.num_k_heads // degree, self.qkv_group_width))
        query, key, value = grouped.split((self.head_k_dim, self.head_k_dim,
                                          self.num_value_groups * self.head_v_dim), dim=-1)
        batch, tokens = mixed_qkv.shape[:2]
        query = query.reshape(batch, tokens, self.num_k_heads // degree, self.head_k_dim)
        key = key.reshape_as(query)
        value = value.reshape(batch, tokens, self.num_v_heads // degree, self.head_v_dim)
        a_log = self.A_log if a_log is None else a_log
        dt_bias = self.dt_bias if dt_bias is None else dt_bias
        beta = beta_logits.sigmoid()
        decay = -a_log.float().exp() * F.softplus(decay_logits.float() + dt_bias)
        return query, key, value, decay, beta

    def run_local_core(self, operands: tuple, info: PackedSequenceInfo | None) -> torch.Tensor:
        """Call the local operator with immutable document metadata.

        Args:
            operands: Projected inputs consumed by this attention stage.
            info: Immutable packed-sequence metadata, or None for dense input.
        """
        return gdn(*operands, chunk_size=self.chunk_size, normalize_qk=True, info=info)

    def execute_attention_pipeline(self, operands: tuple, info: PackedSequenceInfo | None) -> torch.Tensor:
        """Execute the local convolution and state recurrence.

        Args:
            operands: Projected inputs consumed by this attention stage.
            info: Immutable packed-sequence metadata, or None for dense input.
        """
        mixed, beta, decay = operands
        mixed = run_causal_short_conv(mixed, self.conv1d, sequence_info=info)
        return self.run_local_core(self.prepare_core_inputs(mixed, beta, decay), info)

    def project_output(self, output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Preserve the source norm and optional output-input adapter.

        Args:
            output: Local attention output before its final projection.
            gate: Output-gate logits applied after normalization.
        """
        batch, tokens = output.shape[:2]
        output = self.norm(output.reshape(-1, self.head_v_dim), gate.reshape(-1, self.head_v_dim))
        output = output.reshape(batch, tokens, self.value_dim)
        if hasattr(self, "out_proj_input"):
            output = self.out_proj_input(output)
        return self.out_proj(output)

    def prepare_input(self, hidden_states: torch.Tensor, options: dict) -> tuple:
        """Adapt local dense/flat input; CP members resolve their own token interval.

        Args:
            hidden_states: Local dense or flat hidden activations.
            options: Explicit backend options or invocation document metadata.
        """
        return prepare_linear_attention_input(hidden_states, options)

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Accept the source model's decorated positional and keyword call contract.

        Args:
            *args: Hidden states, optional cache and optional padding mask.
            **kwargs: Named inputs and per-invocation packed metadata.
        """
        # HF's accelerate wrapper exposes only (*args, **kwargs). The typed
        # training implementation still rejects missing or extra arguments.
        return self._forward_training(*args, **kwargs)

    def _forward_training(self, hidden_states: torch.Tensor, cache_params: Any = None,
                          attention_mask: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        """Run training GDN on dense or flat packed tokens.

        Args:
            hidden_states: Local hidden activations in BSH or flat TH layout.
            cache_params: Inference cache; training-family execution requires None.
            attention_mask: Optional source-model mask; packed boundaries carry document resets.
        """
        if cache_params is not None or kwargs.get("use_cache", False):
            raise NotImplementedError("GDN family supports training without recurrent cache")
        hidden_states, info, is_flat_input = self.prepare_input(hidden_states, kwargs)
        if attention_mask is not None:
            if attention_mask.ndim != 2 or tuple(attention_mask.shape) != tuple(hidden_states.shape[:2]):
                raise ValueError("GDN expects a local two-dimensional padding mask")
            hidden_states = hidden_states * attention_mask[:, :, None].to(hidden_states.dtype)
        if self._training_graphs and self.training and torch.is_grad_enabled():
            graph = self._training_graphs.get(hidden_states.size(1))
            if graph is not None and info is None and not is_flat_input and hidden_states.size(0) == 1:
                return _ReplayTrainingGraphs.apply(
                    graph, hidden_states, self.in_proj_qkv.weight, self.in_proj_z.weight,
                    self.in_proj_b.weight, self.in_proj_a.weight, self.conv1d.weight,
                    self.A_log, self.dt_bias, self.norm.weight, self.out_proj.weight,
                )
        operands, gate = self.project_inputs(hidden_states)
        del hidden_states
        output = self.execute_attention_pipeline(operands, info)
        del operands
        output = self.project_output(output, gate)
        return output.squeeze(0) if is_flat_input else output
