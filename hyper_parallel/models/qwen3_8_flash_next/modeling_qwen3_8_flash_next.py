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
"""Qwen3.8-Flash-Next text training with the native HF Qwen4Exp identity."""

from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForCausalLM as HFQwen4ExpForCausalLM, Qwen4ExpPreTrainedModel,
    Qwen4ExpTextModel as HFQwen4ExpTextModel, Qwen4ExpTextPLELayer,
)

from hyper_parallel.components.modules.attention.gated_delta_net.gated_delta_net import GatedDeltaNetModule
from hyper_parallel.components.modules.attention.qwen_sparse_attention.qwen_sparse_attention import (
    QwenSparseAttentionModule,
)
from hyper_parallel.components.modules.module_family import (
    ModuleFamily, VariantRule, build_family, register_module_family,
)
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.core.utils.communication import differentiable_all_gather_concat
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.replacement import module_replacement


class Qwen4ExpTextModel(HFQwen4ExpTextModel):
    """Keep the HF decoder and forward document boundaries to the attention family."""

    def __init__(self, config: Any) -> None:
        """Give source residual mixers the model config used by their common family."""
        super().__init__(config)
        # HF mixers do not retain config. Attach it during model construction,
        # before replacement, rather than introducing a second backend selector.
        self.hyper_connection_mixer.config = config
        for layer in self.layers:
            layer.attn_hyper_connection.config = config
            layer.mlp_hyper_connection.config = config

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize recurrent decay in place, including after FSDP materialization."""
        if isinstance(module, GatedDeltaNetModule) or type(module).__name__ == "Qwen4ExpTextGatedDeltaNet":
            # Keep layout-aware random initialization, then apply the elementwise
            # transform locally: Hyper DTensor does not dispatch log_ yet.
            module.dt_bias.fill_(1)
            module.A_log.uniform_(0.01, 16)
            decay = module.A_log.to_local() if hasattr(module.A_log, "to_local") else module.A_log
            decay.log_()
            return
        super()._init_weights(module)

    def forward(self, *args: Any, attention_mask: Any = None, **kwargs: Any) -> Any:
        """Bypass dense mask construction only for the integrated sparse text path."""
        packed = any(kwargs.get(name) is not None for name in ("actual_seq_len", "cu_seq_lens_q", "cu_seq_lens_k"))
        indexed = [layer for layer in self.layers if hasattr(layer, "self_attn")]
        sparse = bool(indexed) and all(isinstance(layer.self_attn, QwenSparseAttentionModule) for layer in indexed)
        if packed and (not sparse or len(indexed) != len(self.layers)):
            raise ValueError("Packed recurrent-layer reset has not been integrated")
        if packed and getattr(self.config, "ple_layer_ids", None):
            raise ValueError("Packed PLE history reset has not been integrated")
        if sparse:
            if attention_mask is not None:
                raise ValueError("Sparse training uses cumulative document boundaries, not custom masks")
            if kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
                raise ValueError("Sparse training does not support KV cache")
            attention_mask = {"indexed_attention": None, "linear_attention": None}
        # These belong to the enclosing HF LM loss, not attention or its kernels.
        kwargs.pop("shift_labels", None)
        kwargs.pop("num_items_in_batch", None)
        return super().forward(*args, attention_mask=attention_mask, **kwargs)


class Qwen4ExpForCausalLM(HFQwen4ExpForCausalLM):
    """Compose the text decoder directly; retain the HF LM forward and loss."""

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> Any:
        """Use the HF construction lifecycle through the framework's native-model API."""
        return cls._from_config(config, **kwargs)

    def __init__(self, config: Any) -> None:
        """Use the original HF parameter names and initialization lifecycle."""
        # Construct the decoder once instead of allocating the stock text tree first.
        Qwen4ExpPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.model = Qwen4ExpTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.post_init()


def _ple_sharding(*, module: nn.Module, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """Keep PLE parameters replicated and its external tokens sequence-sharded."""
    del module_fqn, member
    replica = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    tokens = dict(replica)
    if context.axis_sizes.get("cp", 1) > 1:
        tokens["cp"] = Shard(1)
    return ModuleShardingSpec(params={name: dict(replica) for name, _ in module.named_parameters()},
                              in_src={"hidden_states": tokens}, in_dst={"hidden_states": tokens},
                              out_src={"output": tokens}, out_dst={"output": tokens}, out_names=("output",),
                              is_boundary=True)


def _validate_ple_layout(*, module: nn.Module, sharding: Any, context: Any) -> None:
    """Reject TP or changed ownership until PLE has a tensor-parallel implementation."""
    if context.axis_sizes.get("tp", 1) != 1:
        raise ValueError("Qwen PLE currently requires TP=1")
    expected = _ple_sharding(module=module, module_fqn="", member=None, context=context)
    if sharding != expected:
        raise ValueError("Qwen PLE requires replicated weights and contiguous CP token shards")


class CPQwenPLE(Qwen4ExpTextPLELayer):
    """Exchange only the left halo needed by n-gram lookup and dilated convolution."""

    def __init__(self, *, module: Qwen4ExpTextPLELayer, **kwargs: Any) -> None:
        """Keep the source PLE parameter owners and finite-history dimensions."""
        nn.Module.__init__(self)  # pylint: disable=non-parent-init-called
        del kwargs
        for name, child in module.named_children():
            self.add_module(name, child)
        for name in ("layer_idx", "hidden_size", "hc_count", "short_conv_state_len"):
            setattr(self, name, getattr(module, name))
        self.cp_context = None

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Declare the halo boundary for the common CP resource binder."""
        return ParallelModuleSpec(
            "qwen3_8_flash_next.ple.cp", "cp", {"forward": ("hidden_states", "input_ids", "cache")},
            validate=_validate_ple_layout)

    def bind_parallel(self, binding: Any) -> None:
        """Borrow the model's sequence-ordered CP mesh."""
        self.cp_context = binding.cp_context
        if self.cp_context is None:
            raise ValueError("PLE requires CP resources before execution")

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, cache: Any = None,
                conv_mask: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        """Run the unchanged HF equations over the required causal neighborhood."""
        if cache is not None or conv_mask is not None:
            raise ValueError("PLE CP currently supports unpadded training without cache")
        context = self.cp_context
        if context is None:
            raise RuntimeError("Bind PLE CP resources before forward")
        length = hidden_states.shape[1]
        # The convolution reads preceding gate values, whose n-gram features
        # require an additional n-1 IDs. Prepend both neighborhoods once.
        width = self.short_conv_state_len + self.ple_embedding.context_len
        if length < width:
            raise ValueError("PLE local sequence must be at least its n-gram plus convolution halo")
        group = context.mesh.get_group()
        halo = differentiable_all_gather_concat(hidden_states[:, -width:].contiguous(), group, context.size, 1)
        id_parts = [torch.empty_like(input_ids[:, -width:]) for _ in range(context.size)]
        dist.all_gather(id_parts, input_ids[:, -width:].contiguous(), group=group)
        if context.rank:
            hidden_states = torch.cat((halo.narrow(1, (context.rank - 1) * width, width), hidden_states), dim=1)
            input_ids = torch.cat((id_parts[context.rank - 1], input_ids), dim=1)
        output = super().forward(hidden_states, input_ids, None, **kwargs)[:, -length:]
        # Rank zero still participates in the halo adjoint even though it has
        # no predecessor; an empty sum adds no numerical dependence.
        return output + halo[:, :0].sum()


def _local_ple(*, module: nn.Module, **kwargs: Any) -> nn.Module:
    """Keep the original HF member when no CP boundary is needed."""
    del kwargs
    return module


@module_replacement
def build_qwen_ple(*, module: nn.Module, config: Any = None, module_fqn: str = "",
                   context: Any = None, mesh: Any = None) -> nn.Module:
    """Select the original PLE or its finite-history CP member."""
    return build_family(build_qwen_ple, module=module, config=config, module_fqn=module_fqn,
                        context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="qwen3_8_flash_next_ple", baseline=build_qwen_ple, parallel_axis="cp", default_variant="local",
    variants={"local": "hyper_parallel.models.qwen3_8_flash_next.modeling_qwen3_8_flash_next._local_ple",
              "cp": "hyper_parallel.models.qwen3_8_flash_next.modeling_qwen3_8_flash_next.CPQwenPLE"},
    variant_rules=(VariantRule({"parallel": True}, "cp"),), sharding=_ple_sharding,
))
